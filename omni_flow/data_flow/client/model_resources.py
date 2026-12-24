"""Shared model-pool schema and thin native resource adapters.

Both startup managers and immutable candidate views reuse this translation.
Ownership, registration, capacity and retirement remain native.
"""
import itertools
import json
import logging
import os
import time

from omni_flow.utils.native_runtime.calls import run, run_async, native_call
from .resources import _DTYPES, _device, _tensor

_LOGGER = logging.getLogger(__name__)


class ModelPoolResources:
    def _parameter_tiers(self, parameter, default=()):
        policies = self.config.get("global_param_tiers", {})
        # Exact logical names take precedence over graph capability aliases.
        name = parameter.removeprefix(f"{self.model}:")
        if name in policies:
            return policies[name]
        capability = next((key for key, value in self._equivalents.items() if value == name), name)
        return policies.get(capability, default)

    def parameter_name(self, capability):
        return f"{self.model}:{self._equivalents.get(capability, capability)}"

    def _capacity_group(self, name):
        # One logical paged parameter shares its slot count across all local
        # device replicas. The GPU ordinal identifies a physical binding, not
        # a separate quorum; the MM endpoint already scopes this identity.
        return json.dumps([self.model, self.revision, self._equivalents.get(name, name)], separators=(",", ":"))

    def sync_global_params_page_count(self, *, name, page_size, device,
                                      proposed_page_count, expected_member_count,
                                      member_id, wait_timeout=None):
        # Client framing is bounded, but capacity quorum has no business
        # timeout; explicit cancellation/owner exit ends the canonical scope.
        # Validate the caller's device, but do not split the shared logical
        # page-count vote by physical GPU. Prefill and Decode on separate GPUs
        # must contribute to the same resource quorum.
        _device(device)
        key = self._capacity_group(name)
        _LOGGER.info("capacity proposal group=%s page_size=%s pages=%s expected=%s member=%s",
                     key, page_size, proposed_page_count, expected_member_count, member_id)
        return json.loads(self._native_client.negotiate_capacity(
            self._capacity_request, key, page_size, proposed_page_count,
            expected_member_count, member_id))

    def model_pool_device_ordinals(self):
        """Project validated consumer accelerator ordinals into this MM's ordinals."""
        return {str(int(device.split(":")[1])): self._mm_ordinals.get(int(device.split(":")[1]),
                                                                  int(device.split(":")[1]))
                for device in self._resource_pools if device.startswith(("cuda:", "npu:"))}

    def model_pool_slot_member(self, device, *, rank):
        """Pure startup projection of the actual consumer device into its MM."""
        target = _device(device)
        ordinal = int(target.split(":")[1]) if target.startswith(("cuda:", "npu:")) else None
        physical = self._mm_ordinals.get(ordinal, ordinal)
        return json.loads(self._native_client.model_slot_member(rank=rank, device=physical))

    def model_pool_configuration(self, name):
        """Pure startup declaration shared with external engine workers.

        This describes the same graph binding; only ModelPools registration
        creates native ownership. Exporting it does not allocate another pool.
        """
        templates = self.config.get("global_resources", {})
        capability = next((key for key, value in self._equivalents.items() if value == name), name)
        declaration = dict(templates.get(capability, dict(name=name, schema="native-paged-v2",
                           layout="native-global", components=[])))
        declaration.update(parameter=self.parameter_name(name), revision=self.revision)
        declaration["name"] = declaration["parameter"]
        declaration["layout"] = f"{self.model}:{declaration['layout']}"
        capacity_groups = [self._capacity_group(name)]
        configuration = dict(resource=declaration,
                    tiers=self._parameter_tiers(declaration["parameter"], self.config.get("tiers", [])),
                    watermark_enabled=self.config.get("watermark_enabled", True),
                    watermark_batch_pages=self.config.get("watermark_batch_pages", 32),
                    tp_size=self._tp_size, capacity_groups=capacity_groups)
        slot_domain = getattr(self, '_model_slot_domain', None)
        if slot_domain is not None:
            configuration['slot_domain'] = slot_domain
        cold_slot_domain = getattr(self, '_model_cold_slot_domain', None)
        if cold_slot_domain is not None:
            configuration['cold_slot_domain'] = cold_slot_domain
        parallel_strategy = getattr(self, '_model_parallel_strategy', None)
        if parallel_strategy is not None:
            configuration['parallel_strategy'] = dict(parallel_strategy)
        dp_rank = getattr(self, '_model_data_parallel_rank', None)
        if dp_rank is not None:
            configuration['data_parallel_rank'] = dp_rank
        participants = getattr(self, '_model_replica_participants', None)
        if participants is not None:
            configuration['replica'] = dict(participants=list(participants))
        pipeline = getattr(self, '_model_pipeline', None)
        if pipeline is not None:
            stage, stages = pipeline
            configuration['pipeline'] = dict(stage=stage, stages=[list(members) for members in stages])
        return configuration

    def _model_pools(self, name):
        # Factory creation only allocates local native identity; registration IO
        # starts in add_component. Serialize this local cache to avoid creating
        # and synchronously closing a losing registration during async setup.
        with self._model_lock:
            handle = self._models.get(name)
            if handle is None:
                handle = self._native_client.model_pools(json.dumps(self.model_pool_configuration(name)))
                self._models[name] = handle
            return handle

    def configure_model_layout(self, tp_size, canonical_slice_names_list, *,
                               replica_participants=None, pipeline=None, data_parallel_rank=None,
                               slot_domain=None, cold_slot_domain=None, parallel_strategy=None):
        if self._models:
            raise RuntimeError("canonical layout must be declared before model allocation")
        if not isinstance(tp_size, int) or isinstance(tp_size, bool) or tp_size < 1:
            raise ValueError("model TP size must be positive")
        if data_parallel_rank is not None and (type(data_parallel_rank) is not int or not 0 <= data_parallel_rank < 2**32):
            raise ValueError('model data parallel rank must be a nonnegative u32')
        participants, placement = self._model_placement(tp_size, replica_participants, pipeline)
        self._model_slot_domain = None if slot_domain is None else list(slot_domain)
        self._model_cold_slot_domain = None if cold_slot_domain is None else list(cold_slot_domain)
        self._model_parallel_strategy = None if parallel_strategy is None else dict(parallel_strategy)
        self._model_data_parallel_rank = data_parallel_rank
        self._tp_size = tp_size
        self._model_replica_participants = participants
        self._model_pipeline = placement
        self._canonical_slice_names_list = [[str(value) for value in axis]
                                            for axis in canonical_slice_names_list]

    @staticmethod
    def _model_placement(tp_size, replica_participants, pipeline):
        """Translate startup placement; native ModelPools validates ownership."""
        participants = None if replica_participants is None else tuple(replica_participants)
        placement = None
        if pipeline is not None:
            if not isinstance(pipeline, dict) or set(pipeline) != {'stage', 'stages'}:
                raise ValueError('model pipeline requires stage and stages')
            stage, stages = pipeline['stage'], tuple(tuple(members) for members in pipeline['stages'])
            members = tuple(member for group in stages for member in group)
            if (type(stage) is not int or not 2 <= len(stages) <= 64
                    or not 0 <= stage < len(stages) or len(members) > 64
                    or any(len(group) != tp_size for group in stages)
                    or participants != members):
                raise ValueError('model pipeline requires complete ordered stage/TP membership')
            placement = (stage, stages)
        width = tp_size if placement is None else sum(map(len, placement[1]))
        if participants is not None and (
                len(participants) != width or
                any(type(member) is not int or not 0 <= member < 2**32 for member in participants) or
                len(set(participants)) != width):
            raise ValueError('model replica must declare one unique u32 participant per TP rank')
        return participants, placement

    def alloc_global_params(self, name, **geometry):
        """Map one labelled component tensor; never reshape multiple pools."""
        return self._allocate_global_params(name, named_views=False, **geometry)

    def alloc_global_param_views(self, name, **geometry):
        """Map a native batch as ``{sub-name tuple: tensor}, page_count``.

        Each view has its own real component pool in the same aligned slot
        group. The native layer expands sub axes and validates the batch.
        """
        return self._allocate_global_params(name, named_views=True, **geometry)

    async def alloc_global_params_async(self, name, **geometry):
        import omni_flow_data_flow_v2_native as native
        return await run_async(self._allocate_global_params_steps(name, named_views=False, **geometry), native)

    async def alloc_global_param_views_async(self, name, **geometry):
        import omni_flow_data_flow_v2_native as native
        return await run_async(self._allocate_global_params_steps(name, named_views=True, **geometry), native)

    def _allocate_global_params(self, name, **geometry):
        return run(self._allocate_global_params_steps(name, **geometry))

    def _allocate_global_params_steps(self, name, *, named_views, sub_names_list, page_count, page_size,
                            mid_shape, slice_names_list, post_shape, dtype, device,
                            first_n_token_for_dummy_output=0, sliding_window_size=None,
                            reuse=True, slot_group=None, canonical_slice_names_list=None, resource_group,
                            page_stripe=None, opaque_page_layout=False):
        if slot_group is not None and (not isinstance(slot_group, str) or not slot_group or len(slot_group.encode()) > 128):
            raise ValueError("model slot group must be nonempty and bounded")
        if (not isinstance(resource_group, dict)
                or set(resource_group) != {'group_id', 'kind', 'same_slots'}
                or type(resource_group['same_slots']) is not bool):
            raise ValueError('model resource group requires explicit group_id, kind and same_slots')
        normalized_stripe = None
        if page_stripe is not None:
            if (not isinstance(page_stripe, dict) or set(page_stripe) != {'stride', 'first'}
                    or type(page_stripe['stride']) is not int or type(page_stripe['first']) is not int
                    or not 1 <= page_stripe['stride'] <= 64
                    or not 0 <= page_stripe['first'] < page_stripe['stride']):
                raise ValueError(f"invalid page_stripe: {page_stripe!r}")
            if page_stripe['stride'] > 1:
                normalized_stripe = {'stride': page_stripe['stride'], 'first': page_stripe['first']}
        if dtype not in _DTYPES:
            raise TypeError(f"unsupported native model dtype: {dtype}")
        target = _device(device)
        dtype_name = _DTYPES[dtype]
        dtype_name = {"float8_e4m3fn": "f8_e4m3fn", "float8_e5m2": "f8_e5m2"}.get(dtype_name, dtype_name)
        codec = dict(kind="opaque_block" if opaque_page_layout else "l1_block")
        layout = dict(version=2, sub_axes=[[str(v) for v in axis] for axis in sub_names_list],
                      slice_axes=[[str(v) for v in axis] for axis in slice_names_list],
                      tensor=dict(page_size=page_size, mid_shape=list(mid_shape), post_shape=list(post_shape),
                                  dtype=dtype_name, dummy_prefix_rows=first_n_token_for_dummy_output or 0,
                                  sliding_window=None if sliding_window_size in (None, -1) else sliding_window_size),
                      codec=codec)
        if self._canonical_slice_names_list is None:
            raise RuntimeError("declare the model's full canonical slice axes before allocation")
        canonical_axes = (self._canonical_slice_names_list if canonical_slice_names_list is None
                          else [[str(value) for value in axis] for axis in canonical_slice_names_list])
        canonical = dict(layout, slice_axes=canonical_axes, codec=codec)
        from .forward._accelerator import accelerator_kind_wire, is_accelerator_device
        ordinal = int(target.split(":")[1]) if is_accelerator_device(target) else None
        physical = self._mm_ordinals.get(ordinal, ordinal)
        restored = self._restored_model_manifests.get((name, physical))
        if restored is not None:
            # Changed geometry must not turn capacity recovery into a second
            # physical allocation. Check the exact sealed local and canonical
            # component layouts before entering native add-component.
            for names in itertools.product(*layout["sub_axes"]):
                axes = [[value] for value in names]
                local = dict(layout, sub_axes=axes)
                full = dict(canonical, sub_axes=axes)
                component = json.dumps(names, separators=(",", ":"))
                matches = [manifest for manifest in restored
                           if any(item["component"] == component and item["device"] == physical
                                  and item["layout"] == local
                                  and item["resource_group"] == resource_group
                                  and item.get("page_stripe") == normalized_stripe
                                  and item["slots"] == page_count + first_n_token_for_dummy_output // page_size
                                  for item in manifest["components"])
                           and any(decl["canonical_component_layouts"].get(component) == full
                                   for decl in manifest["resource"]["layout_coverage"]["declarations"])]
                if not matches:
                    raise RuntimeError("restarted model pool layout differs from finalized physical binding")
        device_kind = accelerator_kind_wire(target)
        payload = dict(
            layout=layout, canonical_layout=canonical, page_count=page_count,
            device=self._mm_ordinals.get(ordinal, ordinal), consumer_device=ordinal, device_kind=device_kind, slot_group=slot_group, resource_group=resource_group)
        if normalized_stripe is not None:
            payload['page_stripe'] = normalized_stripe
        description = json.dumps(payload)
        pools = self._model_pools(name)
        handles = yield native_call(pools, 'add_named_components' if named_views else 'add_component',
                                    config_json=description)
        if not named_views:
            handles = [handles]
        tensors = [_tensor(handle) for handle in handles]
        with self._model_lock:
            self._model_tensors.setdefault(name, []).extend(handles)
        if named_views:
            return {tuple(json.loads(handle.component)): tensor
                    for handle, tensor in zip(handles, tensors)}, handles[0].page_count
        return tensors[0], handles[0].page_count

    def global_params_declarations(self, *, rank=0):
        with self._model_lock:
            models = list(self._models.items())
        return {name: json.loads(handle.declaration_json(rank)) for name, handle in models}

    def register_local_global_params_management(self, *, coverage, rank=0):
        """Freeze complete placement with one MM per DP resource domain.

        Independent DP domains may be on different machines. Native assembly
        supplies each domain's sole endpoint as its explicit master and rejects
        a domain spanning MMs until remote slot ownership is available.
        """
        return run(self._register_local_global_params_management_steps(coverage=coverage, rank=rank))

    def _register_local_global_params_management_steps(self, *, coverage, rank):
        import omni_flow_data_flow_v2_native as native
        with self._model_lock:
            models = list(self._models.items())
        declarations = [(name, handle, native.assemble_local_model_deployment(
            json.dumps([item[name] for item in coverage]))) for name, handle in models]
        return (yield from self._register_management_declarations_steps(declarations, rank))

    def register_global_params_management(self, *, coverage, masters, expected_machines,
                                          master_endpoint, rank=0):
        """One-time startup: register complete placement on original model owners.

        Coverage is the complete compute collective, including every attention
        DP and pipeline stage. ``masters`` contains explicit (DP, MM endpoint)
        pairs. Native code validates it; this does not activate remote slots.
        """
        return run(self._register_global_params_management_steps(
            coverage=coverage, masters=masters, expected_machines=expected_machines,
            master_endpoint=master_endpoint, rank=rank))

    def _register_global_params_management_steps(self, *, coverage, masters,
            expected_machines, master_endpoint, rank):
        import omni_flow_data_flow_v2_native as native
        with self._model_lock:
            models = list(self._models.items())
        # Compile all resources before mutating any original registration.
        declarations = [(name, handle, native.assemble_model_deployment(
            json.dumps([item[name] for item in coverage]), json.dumps(masters),
            expected_machines, master_endpoint)) for name, handle in models]
        return (yield from self._register_management_declarations_steps(declarations, rank))

    def _register_management_declarations_steps(self, declarations, rank):
        """Original owners all register before any deployment freeze wait."""
        receipts = {}
        for name, handle, declaration in declarations:
            raw = yield native_call(handle, 'register_management',
                                    deployment_json=declaration, rank=rank)
            receipts[name] = json.loads(raw)
        # Register every local resource first; waiting before the next local
        # registration could strand its peer's deployment freeze.
        for name, handle, _ in declarations:
            yield native_call(handle, 'freeze_management',
                              deployment_id=receipts[name]['deployment_id'])
        return receipts

    def global_params_final_handle(self, *, rank=0, coverage=None, defer_activation=False):
        return run(self._global_params_final_handle_steps(rank=rank, coverage=coverage, defer_activation=defer_activation))

    async def global_params_final_handle_async(self, *, rank=0, coverage=None, defer_activation=False):
        import omni_flow_data_flow_v2_native as native
        return await run_async(self._global_params_final_handle_steps(rank=rank, coverage=coverage, defer_activation=defer_activation), native)

    def _global_params_final_handle_steps(self, *, rank, coverage, defer_activation):
        with self._model_lock:
            models = list(self._models.items())
        manifests = {}
        for name, handle in models:
            raw = yield native_call(handle, 'seal', rank=rank,
                coverage_json=None if coverage is None else json.dumps([item[name] for item in coverage]))
            manifests[name] = json.loads(raw)
        self.model_manifests.update(manifests)
        if not defer_activation:
            yield from self._activate_global_params_steps()
        return manifests

    def activate_global_params(self):
        """One-time startup only; native joins actual initializer streams."""
        return run(self._activate_global_params_steps())

    def _activate_global_params_steps(self):
        with self._model_lock:
            models = list(self._models.values())
        streams = self._streams()
        for handle in models:
            yield native_call(handle, 'activate', streams_json=streams)

    def discover_model(self, name, *, visible_only=True):
        result = json.loads(self._native_client.call_json(json.dumps(dict(
            method="describe_models", parameter=self.parameter_name(name), revision=self.revision))))
        return self._discovered_model(name, result, visible_only=visible_only)

    async def discover_model_async(self, name, *, visible_only=True):
        result = await self.request_async("describe_models", parameter=self.parameter_name(name),
                                          revision=self.revision)
        return self._discovered_model(name, result, visible_only=visible_only)

    def _discovered_model(self, name, result, *, visible_only=True):
        allowed = set(self._mm_ordinals.values()) if visible_only else set()
        manifests = [manifest for manifest in result["models"]
                     if all(item["device"] is None or not allowed or item["device"] in allowed
                            for item in manifest["components"])]
        if not manifests:
            raise RuntimeError(
                f"model component declaration is not complete: {name}; "
                f"parameter={self.parameter_name(name)!r}, revision={self.revision!r}, "
                f"visible_devices={sorted(allowed)}, "
                f"declared_models={[(item['rank'], [component['device'] for component in item['components']]) for item in result['models']]}"
            )
        self.model_manifests[name] = manifests
        return manifests

    def model_page_count(self, name, *, include_reserved=False, resource_kind=None):
        """Capacity of aligned components, optionally scoped by declared semantics.

        Token pages, state slots and window pages have independent units. The
        caller chooses its capacity domain; unspecified queries remain strict.
        """
        result = json.loads(self._native_client.call_json(json.dumps(dict(
            method="describe_model_registrations", parameter=self.parameter_name(name), revision=self.revision))))
        manifests = self._discovered_model(name, result, visible_only=True)
        if resource_kind is not None and (not isinstance(resource_kind, str) or not resource_kind):
            raise ValueError("capacity resource kind must be a nonempty string")
        counts = {component["slots"] - (0 if include_reserved else component["layout"]["tensor"]["dummy_prefix_rows"] // component["layout"]["tensor"]["page_size"])
                  for manifest in manifests for component in manifest["components"]
                  if resource_kind is None or component["resource_group"]["kind"] == resource_kind}
        if len(counts) != 1 or next(iter(counts)) <= 0:
            raise RuntimeError("model components do not have one positive aligned page capacity")
        return counts.pop()

    def get_page_count(self, name, *, include_reserved=False):
        """Usable pages by default; physical slot extent includes reserved pages.

        Physical page IDs index the full mapped tensor. Admission capacity must
        continue excluding its reserved prefix.
        """
        return self.model_page_count(name, include_reserved=include_reserved)

    def finalized_global_params_page_count(
        self, *, name, page_size, device, rank, tp_size,
        max_token_slots=None, expected_token_slots=None,
        has_state_slots=None, expected_state_slots=None,
    ):
        """Read capacity from sealed physical bindings, never from a new vote.

        A restarted compute role has not attached its tensors yet. The later
        add-component/seal operations still validate its complete layout before
        exposing any view; this query cannot authorize an allocation or access.
        """
        active_incompatible = self.reconcile_model_registrations(
            name=name, page_size=page_size, device=device, rank=rank, tp_size=tp_size,
            max_token_slots=max_token_slots, expected_token_slots=expected_token_slots,
            has_state_slots=has_state_slots, expected_state_slots=expected_state_slots,
        )
        result = json.loads(self._native_client.call_json(json.dumps(dict(
            method="describe_model_registrations", parameter=self.parameter_name(name), revision=self.revision))))
        return self._finalized_global_params_page_count(result, name=name, page_size=page_size,
                                                        device=device, rank=rank, tp_size=tp_size,
                                                        active_incompatible_pools=active_incompatible)

    async def finalized_global_params_page_count_async(
        self, *, name, page_size, device, rank, tp_size,
        max_token_slots=None, expected_token_slots=None,
        has_state_slots=None, expected_state_slots=None,
    ):
        active_incompatible = await self.reconcile_model_registrations_async(
            name=name, page_size=page_size, device=device, rank=rank, tp_size=tp_size,
            max_token_slots=max_token_slots, expected_token_slots=expected_token_slots,
            has_state_slots=has_state_slots, expected_state_slots=expected_state_slots,
        )
        result = await self.request_async("describe_model_registrations", parameter=self.parameter_name(name),
                                          revision=self.revision)
        return self._finalized_global_params_page_count(result, name=name, page_size=page_size,
                                                        device=device, rank=rank, tp_size=tp_size,
                                                        active_incompatible_pools=active_incompatible)

    def _build_reconcile_model_spec(
        self, *, name, page_size, device, rank, tp_size,
        max_token_slots=None, expected_token_slots=None,
        has_state_slots=None, expected_state_slots=None,
    ):
        slot_domain = getattr(self, '_model_slot_domain', None)
        if slot_domain is None:
            return None
        target = _device(device)
        placement = getattr(self, '_model_pipeline', None)
        pipeline = None if placement is None else dict(
            stage=placement[0], stages=[list(members) for members in placement[1]])
        manifest_rank = rank if placement is None else rank + sum(
            len(members) for members in placement[1][:placement[0]])
        participants = getattr(self, '_model_replica_participants', None)
        replica = None if participants is None else dict(participants=list(participants))
        devices = []
        include_host = False
        if target.startswith(("cuda:", "npu:")):
            local = int(target.split(":")[1])
            ordinal = int(self._mm_ordinals.get(local, local))
            device_set = {ordinal}
            local_endpoint = None
            for member in slot_domain:
                if not isinstance(member, dict):
                    continue
                if member.get("rank") == manifest_rank:
                    local_endpoint = member.get("mm_endpoint")
                    if local_endpoint is None:
                        local_endpoint = member.get("node")
                    break
            if local_endpoint is None:
                for member in slot_domain:
                    if not isinstance(member, dict):
                        continue
                    if member.get("device") == ordinal:
                        local_endpoint = member.get("mm_endpoint")
                        if local_endpoint is None:
                            local_endpoint = member.get("node")
                        break
            if local_endpoint is not None:
                for member in slot_domain:
                    if not isinstance(member, dict):
                        continue
                    member_ep = member.get("mm_endpoint")
                    if member_ep is None:
                        member_ep = member.get("node")
                    if member_ep != local_endpoint:
                        continue
                    mdev = member.get("device")
                    if isinstance(mdev, int) and not isinstance(mdev, bool):
                        device_set.add(int(mdev))
                    elif isinstance(mdev, str) and mdev.startswith(("cuda:", "npu:")):
                        m_local = int(mdev.split(":")[1])
                        device_set.add(int(self._mm_ordinals.get(m_local, m_local)))
            devices = sorted(device_set)
        elif target == "cpu":
            include_host = True
        else:
            raise ValueError(f"unsupported finalized pool device: {target}")
        spec = {
            "parameter": self.parameter_name(name),
            "revision": self.revision,
            "devices": devices,
            "include_host": include_host,
            "slot_domain": slot_domain,
            "data_parallel_rank": getattr(self, '_model_data_parallel_rank', None),
            "pipeline": pipeline,
            "replica": replica,
            "parallel_strategy": getattr(self, '_model_parallel_strategy', None),
            "tp_size": int(tp_size),
            "page_size": int(page_size),
            "rank": int(manifest_rank),
            "retire_other_parameters": self._should_retire_other_parameters_on_device(devices),
        }
        if max_token_slots is not None:
            spec["max_token_slots"] = int(max_token_slots)
        if expected_token_slots is not None:
            spec["expected_token_slots"] = int(expected_token_slots)
        if has_state_slots is not None:
            spec["has_state_slots"] = bool(has_state_slots)
        if expected_state_slots is not None:
            spec["expected_state_slots"] = int(expected_state_slots)
        return spec

    @staticmethod
    def _should_retire_other_parameters_on_device(devices):
        if not devices:
            return False
        # Keep sibling/co-located models (e.g. multi-role co-location barrier or
        # speculative draft models) untouched while they restart concurrently.
        barriers = str(os.environ.get("OMNI_FLOW_KV_BARRIERS", "") or "").strip()
        if barriers:
            for piece in barriers.split(";"):
                piece = piece.strip()
                if not piece or ":" not in piece:
                    continue
                try:
                    _, expected_str = piece.rsplit(":", 1)
                    if int(expected_str) > 1:
                        return False
                except ValueError:
                    return False
        return True

    def reconcile_model_registrations(
        self, *, name, page_size, device, rank, tp_size,
        max_token_slots=None, expected_token_slots=None,
        has_state_slots=None, expected_state_slots=None,
        busy_timeout_s=15.0, busy_interval_s=0.05,
    ):
        spec = self._build_reconcile_model_spec(
            name=name, page_size=page_size, device=device, rank=rank, tp_size=tp_size,
            max_token_slots=max_token_slots, expected_token_slots=expected_token_slots,
            has_state_slots=has_state_slots, expected_state_slots=expected_state_slots,
        )
        if spec is None:
            return frozenset()
        payload = json.dumps({"method": "reconcile_model_registrations", "spec": spec})
        deadline = time.monotonic() + max(0.0, float(busy_timeout_s))
        while True:
            try:
                reply = json.loads(self._native_client.call_json(payload))
                if reply.get("retired_pools"):
                    _LOGGER.info(
                        "reconcile_model_registrations: parameter=%s devices=%s retired_pools=%d kept_compatible=%d active_incompatible=%d",
                        spec["parameter"], spec["devices"], int(reply.get("retired_pools", 0)),
                        int(reply.get("kept_compatible", 0)),
                        len(reply.get("active_incompatible_pools") or ()),
                    )
                return frozenset(reply.get("active_incompatible_pools") or ())
            except Exception as exc:
                msg = str(exc).lower()
                if "unknown variant" in msg and "reconcile_model_registrations" in msg:
                    _LOGGER.warning("MM daemon lacks reconcile_model_registrations; skipping in-place KV reconciliation")
                    return frozenset()
                if ("busy" in msg or "retiring" in msg or "drain" in msg) and time.monotonic() < deadline:
                    time.sleep(busy_interval_s)
                    continue
                raise

    async def reconcile_model_registrations_async(
        self, *, name, page_size, device, rank, tp_size,
        max_token_slots=None, expected_token_slots=None,
        has_state_slots=None, expected_state_slots=None,
        busy_timeout_s=15.0, busy_interval_s=0.05,
    ):
        import asyncio
        spec = self._build_reconcile_model_spec(
            name=name, page_size=page_size, device=device, rank=rank, tp_size=tp_size,
            max_token_slots=max_token_slots, expected_token_slots=expected_token_slots,
            has_state_slots=has_state_slots, expected_state_slots=expected_state_slots,
        )
        if spec is None:
            return frozenset()
        deadline = time.monotonic() + max(0.0, float(busy_timeout_s))
        while True:
            try:
                reply = await self.request_async("reconcile_model_registrations", spec=spec)
                if reply.get("retired_pools"):
                    _LOGGER.info(
                        "reconcile_model_registrations: parameter=%s devices=%s retired_pools=%d kept_compatible=%d active_incompatible=%d",
                        spec["parameter"], spec["devices"], int(reply.get("retired_pools", 0)),
                        int(reply.get("kept_compatible", 0)),
                        len(reply.get("active_incompatible_pools") or ()),
                    )
                return frozenset(reply.get("active_incompatible_pools") or ())
            except Exception as exc:
                msg = str(exc).lower()
                if "unknown variant" in msg and "reconcile_model_registrations" in msg:
                    _LOGGER.warning("MM daemon lacks reconcile_model_registrations; skipping in-place KV reconciliation")
                    return frozenset()
                if ("busy" in msg or "retiring" in msg or "drain" in msg) and time.monotonic() < deadline:
                    await asyncio.sleep(busy_interval_s)
                    continue
                raise

    @staticmethod
    def _slot_member_device_key(member):
        host = member.get("mm_endpoint")
        if host is None:
            host = member.get("node")
        return (host, member.get("device"))

    def _finalized_global_params_page_count(self, result, *, name, page_size, device, rank, tp_size,
                                            active_incompatible_pools=frozenset()):
        target = _device(device)
        ordinal = None
        if target.startswith(("cuda:", "npu:")):
            local = int(target.split(":")[1])
            ordinal = self._mm_ordinals.get(local, local)
        elif target != "cpu":
            raise ValueError(f"unsupported finalized pool device: {target}")
        parameter = self.parameter_name(name)
        manifests = result["models"]
        if not manifests:
            return None
        if type(rank) is not int or not 0 <= rank < tp_size:
            raise RuntimeError('finalized model pool does not cover the requested stage-local TP rank')
        placement = getattr(self, '_model_pipeline', None)
        pipeline = None if placement is None else dict(
            stage=placement[0], stages=[list(members) for members in placement[1]])
        manifest_rank = rank if placement is None else rank + sum(
            len(members) for members in placement[1][:placement[0]])
        dp_rank = getattr(self, '_model_data_parallel_rank', None)
        participants = getattr(self, '_model_replica_participants', None)
        slot_domain = getattr(self, '_model_slot_domain', None)
        parallel_strategy = getattr(self, '_model_parallel_strategy', None)
        if slot_domain is not None:
            own_devices = {
                self._slot_member_device_key(member)
                for member in slot_domain
                if isinstance(member, dict)
            }
            overlapping = [
                item for item in manifests
                if not item.get("slot_domain")
                or any(
                    isinstance(member, dict)
                    and self._slot_member_device_key(member) in own_devices
                    for member in item.get("slot_domain", ())
                )
            ]
            if active_incompatible_pools:
                # Live co-located roles with a distinct slot_domain/dp_rank (e.g.
                # single-node PD running different parallelism on shared GPUs)
                # remain active in their own pool scopes; do not treat them as a
                # corrupt binding for this role's distinct scope.
                overlapping = [
                    item for item in overlapping
                    if not (
                        item.get("components")
                        and all(c.get("pool") in active_incompatible_pools for c in item["components"])
                        and (item.get("slot_domain") != slot_domain or item.get("data_parallel_rank") != dp_rank)
                    )
                ]
            if not overlapping:
                return None
            manifests = overlapping
        selected = [item for item in manifests if item["rank"] == manifest_rank
                    and item.get('slot_domain') == slot_domain
                    and item.get('data_parallel_rank') == dp_rank
                    and item.get('pipeline') == pipeline
                    and item.get('parallel_strategy') == parallel_strategy
                    and (participants is None or
                         item.get('replica', {}).get('participants') == list(participants))
                    and all(decl["tp_size"] == tp_size for decl in
                            item["resource"]["layout_coverage"]["declarations"])]
        if not selected:
            raise RuntimeError("finalized model pool does not cover the requested rank")
        counts = set()
        for manifest in selected:
            resource = manifest["resource"]
            if resource["parameter"] != parameter or resource["revision"] != self.revision:
                raise RuntimeError("finalized model pool identity mismatch")
            components = [item for item in manifest["components"] if item["device"] == ordinal]
            if not components:
                raise RuntimeError("finalized model pool does not cover the requested device")
            for component in components:
                group = component["resource_group"]
                if group["kind"] != "token_pages":
                    continue
                tensor = component["layout"]["tensor"]
                if tensor["page_size"] != page_size or tensor["dummy_prefix_rows"] % page_size:
                    raise RuntimeError("finalized model pool page layout mismatch")
                counts.add(component["slots"] - tensor["dummy_prefix_rows"] // page_size)
        if len(counts) != 1 or next(iter(counts)) <= 0:
            raise RuntimeError("finalized model pool capacity is inconsistent")
        self._restored_model_manifests[(name, ordinal)] = selected
        return counts.pop()

    def restored_global_params_resource_capacities(self, *, name, device):
        """Pure projection of the sealed manifests selected by the startup query.

        These counts describe existing physical storage; they grant no request
        access and do not create another capacity/lifecycle authority.
        """
        target = _device(device)
        ordinal = None if target == 'cpu' else self._mm_ordinals.get(
            int(target.split(':')[1]), int(target.split(':')[1]))
        manifests = self._restored_model_manifests.get((name, ordinal))
        if manifests is None:
            raise RuntimeError('sealed model capacity must be queried before projecting resource groups')
        groups = {}
        for manifest in manifests:
            for component in manifest['components']:
                if component['device'] != ordinal:
                    continue
                group = component['resource_group']
                tensor = component['layout']['tensor']
                page_size = tensor['page_size']
                if page_size <= 0 or tensor['dummy_prefix_rows'] % page_size:
                    raise RuntimeError('sealed resource group has invalid slot geometry')
                value = {'group_id': group['group_id'], 'kind': group['kind'],
                         'page_size': page_size,
                         'slots': component['slots'] - tensor['dummy_prefix_rows'] // page_size}
                if value['slots'] <= 0 or (group['group_id'] in groups and groups[group['group_id']] != value):
                    raise RuntimeError('sealed resource group capacity is inconsistent')
                groups[group['group_id']] = value
        return tuple(groups.values())

    def free_global_params(self, name, tensor_list):
        # SGLang still holds the passed tensors during this call. Retirement
        # forbids new exports, then waits for actual aliases and a CUDA fence.
        # It does not free request slots or fabricate completion on GC.
        with self._model_lock:
            handles = tuple(self._model_tensors.get(name, ()))
        for handle in handles:
            handle.retire()
        with self._model_lock:
            model = self._models.get(name)
        if model is None:
            return True
        if not model.retire():
            return False  # Real aliases/fences still own backing; caller retries.
        with self._model_lock:
            self._models.pop(name, None)
            self._model_tensors.pop(name, None)
            self.model_manifests.pop(name, None)
            for key in tuple(self._restored_model_manifests):
                if key[0] == name:
                    self._restored_model_manifests.pop(key)
        model.close()
        return True
