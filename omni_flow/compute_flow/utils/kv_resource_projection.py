"""Compute-side projection of registered distributed KV layouts.

Pure startup/request geometry only: no MM IO, allocations, lifecycle owners or
transport dispatch. Data Flow consumes the resulting native resource bindings.
"""


class KvResourceProjection:
    @staticmethod
    def replica_memberships(manifests):
        """Return explicit complete deployment groups, preserving declaration order."""
        if not any(manifest.get('replica') is not None for manifest in manifests):
            return ()
        groups = []
        for manifest in manifests:
            declaration = manifest.get('replica')
            if not isinstance(declaration, dict) or set(declaration) != {'participants'}:
                raise ValueError('replica manifests require complete explicit membership')
            members = declaration['participants']
            if (not isinstance(members, list) or not 1 <= len(members) <= 64
                    or any(type(member) is not int or not 0 <= member < 2**32 for member in members)
                    or len(set(members)) != len(members)):
                raise ValueError('replica selection requires a complete unique participant list')
            group = tuple(members)
            if group not in groups:
                groups.append(group)
        return tuple(groups)

    @staticmethod
    def select_replica_manifests(manifests, participants=None):
        """Project one explicit immutable deployment group; Rust retains grants.

        Participant order is replica-local TP order, not discovery order. Never
        turn all discovered replicas into one allocation/publication group.
        """
        groups = KvResourceProjection.replica_memberships(manifests)
        if not groups:
            if participants is not None:
                raise ValueError('KV replica selection requires registered replica membership')
            return list(manifests)
        if participants is None:
            if len(groups) != 1:
                raise ValueError('multiple KV replicas require explicit request selection')
            participants = groups[0]
        members = list(participants)
        if (not members or len(members) > 64 or
                any(type(member) is not int or not 0 <= member < 2**32 for member in members) or
                len(set(members)) != len(members)):
            raise ValueError("replica selection requires a complete unique participant list")
        selected = [manifest for manifest in manifests
                    if manifest.get("replica") == {"participants": members}]
        ranks = [manifest["rank"] for manifest in selected]
        if (len(ranks) != len(members) or any(type(rank) is not int for rank in ranks) or
                sorted(ranks) != list(range(len(members)))):
            raise ValueError("selected replica has incomplete or ambiguous local TP coverage")
        KvResourceProjection._validate_replica_manifests(selected)
        return sorted(selected, key=lambda manifest: manifest["rank"])

    @staticmethod
    def canonical_page_size(manifests):
        groups = KvResourceProjection.replica_memberships(manifests)
        selected = ([KvResourceProjection.select_replica_manifests(manifests, members)
                     for members in groups] if groups else [manifests])
        sizes = {KvResourceProjection.kv_config_from_manifests(group)[1] for group in selected}
        if len(sizes) != 1:
            raise ValueError('history-only preparation requires canonical KV page geometry')
        return sizes.pop()

    @staticmethod
    def _validate_replica_manifests(manifests):
        """Validate one DP replica and its complete optional stage projection.

        This only validates exported startup declarations before parameter
        conversion; native allocation and publication retain all ownership.
        """
        dp_ranks = [manifest.get("data_parallel_rank") for manifest in manifests]
        if any(rank is not None for rank in dp_ranks):
            if (any(type(rank) is not int or not 0 <= rank < 2**32 for rank in dp_ranks)
                    or len(set(dp_ranks)) != 1):
                raise ValueError("KV manifests require one consistent explicit data parallel rank")
        declarations = [manifest.get("pipeline") for manifest in manifests]
        if not any(item is not None for item in declarations):
            return
        if not all(isinstance(item, dict) and set(item) == {"stage", "stages"}
                   for item in declarations):
            raise ValueError("pipeline manifests require complete explicit topology")
        stages = declarations[0]["stages"]
        if (not isinstance(stages, list) or not 2 <= len(stages) <= 64 or
                any(not isinstance(stage, list) or not stage for stage in stages)):
            raise ValueError("pipeline stages must declare nonempty TP membership")
        members = [member for stage in stages for member in stage]
        if (len(members) > 64 or any(type(member) is not int or not 0 <= member < 2**32 for member in members)
                or len(set(members)) != len(members) or
                len({len(stage) for stage in stages}) != 1):
            raise ValueError("pipeline participant coverage is inconsistent")
        expected = [(stage, local_rank) for stage, group in enumerate(stages)
                    for local_rank in range(len(group))]
        seen = set()
        component_stages = {}
        for manifest, declaration in zip(manifests, declarations):
            rank = manifest["rank"]
            if (type(rank) is not int or rank < 0 or rank >= len(expected) or rank in seen
                    or declaration["stages"] != stages
                    or manifest.get("replica") != {"participants": members}):
                raise ValueError("pipeline manifests disagree on replica participants")
            seen.add(rank)
            stage, local_rank = expected[rank]
            coverage = manifest["resource"]["layout_coverage"]["declarations"]
            if (type(declaration["stage"]) is not int or declaration["stage"] != stage
                    or sorted(row["rank"] for row in coverage) != list(range(len(stages[stage])))):
                raise ValueError("pipeline stage does not match local TP coverage")
            actual = next(row for row in coverage if row["rank"] == local_rank)
            if actual["component_layouts"] != manifest["resource"]["component_layouts"]:
                raise ValueError("pipeline worker differs from registered stage layout")
            for component in actual["canonical_component_layouts"]:
                previous = component_stages.setdefault(component, stage)
                if previous != stage:
                    raise ValueError("pipeline stages overlap canonical components")
        if seen != set(range(len(members))):
            raise ValueError("pipeline is incomplete; every declared stage must be registered")

    @staticmethod
    def kv_config_from_manifests(manifests):
        if not manifests:
            raise ValueError('KV manifests require a nonempty worker set')
        if any(type(manifest.get('rank')) is not int or not 0 <= manifest['rank'] < 2**32
               for manifest in manifests):
            raise ValueError('KV manifest worker rank must be an explicit u32 integer')
        KvResourceProjection._validate_replica_manifests(manifests)
        # Rank 0 supplies the parent-facing slot IDs and producer tickets.
        # Resource names encode local layouts and have no topology ordering.
        # Preserve declared worker identities regardless of discovery order.
        manifests = sorted(manifests, key=lambda manifest: manifest["rank"])
        ranks = [manifest["rank"] for manifest in manifests]
        if len(set(ranks)) != len(ranks):
            raise ValueError("KV manifests require an unambiguous worker binding per rank")
        components = []
        for manifest in manifests:
            for index, item in enumerate(manifest["components"]):
                row = dict(component=item["component"], pool=item["pool"], resource=manifest["resource"]["name"],
                           rank=dict(rank=manifest["rank"], component=index))
                if item.get("page_stripe") is not None:
                    row["page_stripe"] = item["page_stripe"]
                components.append(row)
        # Publication follows native storage groups across the complete DP
        # domain. PP stages describe byte placement, not independent handoff.
        kv_config = dict(resource=manifests[0]["resource"]["name"], component=components[0]["component"],
                         pool=None, rank=None, components=components)
        if any('resource_group' not in item for manifest in manifests for item in manifest['components']):
            raise ValueError('KV resource-group declarations must cover every component')
        declared = [item["resource_group"]
                    for manifest in manifests for item in manifest["components"]]
        groups = {}
        alignment = {}
        kinds = {"token_pages", "window_pages", "state_slots", "workspace_slots", "arena_slots"}
        for index, declaration in enumerate(declared):
            if (not isinstance(declaration, dict) or set(declaration) != {'group_id', 'kind', 'same_slots'}):
                raise ValueError("KV resource group requires explicit group_id, kind and same_slots")
            group_id, kind = declaration["group_id"], declaration["kind"]
            same_slots = declaration['same_slots']
            if type(same_slots) is not bool:
                raise ValueError('KV resource group slot alignment must be boolean')
            if not isinstance(group_id, str) or not group_id or not isinstance(kind, str) or kind not in kinds:
                raise ValueError("KV resource group has invalid identity or kind")
            group = groups.setdefault(group_id, dict(group_id=group_id, kind=kind, components=[]))
            if group["kind"] != kind:
                raise ValueError("KV resource group kind differs across components or ranks")
            if alignment.setdefault(group_id, same_slots) != same_slots:
                raise ValueError('KV resource group slot alignment differs across components or ranks')
            group["components"].append(index)
        kv_config["resource_groups"] = list(groups.values())
        # A single full-attention domain retains the existing aligned
        # sequence path, including multiple layers/ranks and PP stages.
        if len(groups) != 1 or next(iter(groups.values()))["kind"] != "token_pages":
            kv_config["independent_groups"] = True
        all_items = [item for manifest in manifests for item in manifest["components"]]
        token_groups = [group for group in kv_config["resource_groups"] if group["kind"] == "token_pages"]
        if token_groups:
            token_sizes = {
                all_items[index]["layout"]["tensor"]["page_size"]
                for group in token_groups
                for index in group["components"]
            }
            if len(token_sizes) != 1:
                raise ValueError("token_pages resource group has inconsistent page sizes")
            page_size = token_sizes.pop()
        else:
            page_size = all_items[0]["layout"]["tensor"]["page_size"]
        return kv_config, page_size, [item["rank"] for item in components]

    @staticmethod
    def resource_layouts_from_manifests(manifests, config):
        """Preserve actual group geometry outside NativeKvComponent's wire schema.

        Storage-group kinds are explicit startup declarations. In particular,
        neither a page size of one nor a physical slot-group hash implies state
        attention; an arena may contain several different logical cache types.
        """
        from copy import deepcopy
        physical = [dict(index=index, rank=int(manifest["rank"]),
                         component=item["component"], pool=item["pool"],
                         layout=deepcopy(item["layout"]), slots=item.get("slots"),
                         slot_group=item.get("slot_group"))
                    for index, (manifest, item) in enumerate(
                        (manifest, item)
                        for manifest in sorted(manifests, key=lambda m: int(m["rank"]))
                        for item in manifest["components"])]
        return tuple(dict(group_id=group["group_id"], kind=group["kind"],
                          components=[physical[index] for index in group["components"]])
                     for group in config.get("resource_groups", ()))
