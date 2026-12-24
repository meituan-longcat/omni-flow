"""Read-only adaptation of native component placement receipts.

Slot numbers are local to a pool, not a shared physical address space. This
module neither allocates resources nor derives window/state semantics from
token positions. The live native worker guard remains the authority.
"""
import json
from dataclasses import dataclass


@dataclass(frozen=True)
class ComponentPlacement:
    component_index: int
    pool: str
    rank: int
    slots: tuple[int, ...]
    canonical_positions: tuple[int, ...]
    position_space: str
    resource_group: str | None = None
    resource_kind: str | None = None
    slot_roles: tuple[str, ...] | None = None
    slot_access: tuple[str, ...] | None = None
    registered_component: str | None = None


def parse_component_placements(payload, *, pools, rank):
    """Keep native identity and order; require exact worker pool coverage."""
    expected = tuple(pools)
    if len(set(expected)) != len(expected) or any(not isinstance(p, str) or not p for p in expected):
        raise ValueError("worker pools must have unique nonempty identities")
    if type(rank) is not int or rank < 0:
        raise ValueError("worker rank must be a nonnegative integer")
    value = json.loads(payload)
    if not isinstance(value, dict) or set(value) != {"components"}:
        raise ValueError("invalid native component placement fields")
    rows = value.get("components")
    if not isinstance(rows, list):
        raise ValueError("native component placements must be a list")
    result, seen, identities = [], set(), set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("invalid native component placement")
        pool, index = row.get("pool"), row.get("component_index")
        if not isinstance(pool, str) or pool not in expected or pool in seen:
            raise ValueError("native component pool does not match worker registration")
        if type(index) is not int or index < 0 or index in identities:
            raise ValueError("native component identity must be unique")
        if type(row.get("rank")) is not int or row["rank"] != rank:
            raise ValueError("native component rank does not match worker registration")
        slots, positions = row.get("slots"), row.get("canonical_positions")
        for items in (slots, positions):
            if not isinstance(items, list) or any(type(i) is not int or i < 0 for i in items):
                raise ValueError("native slots and positions must be nonnegative integers")
            if len(set(items)) != len(items):
                raise ValueError("native slots and positions must be unique within a component")
        if len(slots) != len(positions):
            raise ValueError("native slots and canonical positions differ in length")
        space = row.get("position_space")
        if space not in ("logical", "writable"):
            raise ValueError("unsupported native component position space")
        declaration, roles = row.get("resource_group"), row.get("slot_roles")
        group, kind = None, None
        if declaration is not None:
            if not isinstance(declaration, dict) or set(declaration) != {"group_id", "kind"}:
                raise ValueError("invalid native resource group descriptor")
            group, kind = declaration["group_id"], declaration["kind"]
            if not isinstance(group, str) or not group or len(group) > 128 or kind not in (
                "token_pages", "window_pages", "state_slots", "workspace_slots", "arena_slots"
            ):
                raise ValueError("invalid native resource group identity or kind")
        if roles is not None:
            if group is None or not isinstance(roles, list) or len(roles) != len(slots) or any(
                role not in ("resident", "workspace") for role in roles
            ):
                raise ValueError("native slot roles must cover the declared resource group slots")
            roles = tuple(roles)
        access = row.get("slot_access")
        if access is not None:
            if not isinstance(access, list) or len(access) != len(slots) or any(
                mode not in ("read", "write") for mode in access
            ):
                raise ValueError("native slot access must cover original assignment slots")
            access = tuple(access)
        component = row.get('registered_component')
        if component is not None and (not isinstance(component, str) or not component):
            raise ValueError('invalid registered component identity')
        result.append(ComponentPlacement(index, pool, rank, tuple(slots), tuple(positions), space,
                                         group, kind, roles, access, component))
        seen.add(pool)
        identities.add(index)
    if seen != set(expected):
        raise ValueError("native component placements do not cover worker pools")
    return tuple(result)
