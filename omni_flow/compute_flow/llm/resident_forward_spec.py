# SPDX-License-Identifier: Apache-2.0
"""Numerical forward declarations and layout validation, without resource IO."""
from __future__ import annotations
import dataclasses
import math
from typing import Any, Dict, List, Optional, Sequence
import torch

FLOW_EULER_SIGMAS_KEY = "_omni_flow_flow_euler_sigmas"
FLOW_EULER_DELTAS_KEY = "_omni_flow_flow_euler_deltas"
FLOW_EULER_STATE_KEY = "_omni_flow_flow_euler_state"
FLOW_EULER_MODEL_INPUT_KEY = "_omni_flow_flow_euler_model_input"
FLOW_EULER_MODEL_TIMESTEP_KEY = "_omni_flow_flow_euler_model_timestep"


def build_flow_euler_extras(
    extras: Dict[str, Any],
    *,
    state: torch.Tensor,
    model_input_key: str,
    model_timestep_key: str = "timesteps",
    sigmas: Sequence[Sequence[float]],
    deltas: Sequence[Sequence[float]],
) -> Dict[str, Any]:
    """Attach a model-neutral resident flow-Euler loop to forward extras.

    The state may be actions, image latents, or video latents with any
    ``[batch, ...]`` shape. ``model_input_key`` is the only model mapping: the
    compute worker installs the evolving state and schedule value under the
    supplied model keys before each forward and writes the final state to the
    ordinary output buffer.
    """

    if not torch.is_tensor(state) or state.ndim < 1 or int(state.shape[0]) < 1:
        raise ValueError("flow-Euler state must be a non-empty [batch, ...] tensor")
    if not isinstance(model_input_key, str) or not model_input_key.strip():
        raise ValueError("flow-Euler model_input_key must be non-empty")
    if not isinstance(model_timestep_key, str) or not model_timestep_key.strip():
        raise ValueError("flow-Euler model_timestep_key must be non-empty")
    reserved = {
        FLOW_EULER_SIGMAS_KEY,
        FLOW_EULER_DELTAS_KEY,
        FLOW_EULER_STATE_KEY,
        FLOW_EULER_MODEL_INPUT_KEY,
        FLOW_EULER_MODEL_TIMESTEP_KEY,
    }
    if model_input_key in reserved or model_timestep_key in reserved:
        raise ValueError("flow-Euler model keys must not be reserved keys")
    if model_input_key == model_timestep_key:
        raise ValueError("flow-Euler model input and timestep keys must differ")
    model_collision = {model_input_key, model_timestep_key}.intersection(extras)
    if model_collision:
        raise ValueError(
            f"flow-Euler extras contain model-owned keys: {sorted(model_collision)}"
        )
    collision = reserved.intersection(extras)
    if collision:
        raise ValueError(
            f"flow-Euler extras contain reserved keys: {sorted(collision)}"
        )
    try:
        sigma_rows = [list(map(float, row)) for row in sigmas]
        delta_rows = [list(map(float, row)) for row in deltas]
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "flow-Euler sigmas/deltas must be finite [steps, batch] matrices"
        ) from exc
    batch_size = int(state.shape[0])
    if (
        not sigma_rows
        or len(sigma_rows) != len(delta_rows)
        or any(len(row) != batch_size for row in sigma_rows)
        or any(len(row) != batch_size for row in delta_rows)
        or not all(
            math.isfinite(value)
            for rows in (sigma_rows, delta_rows)
            for row in rows
            for value in row
        )
    ):
        raise ValueError(
            "flow-Euler sigmas/deltas must be finite [steps, batch] matrices"
        )
    result = dict(extras)
    result.update(
        {
            FLOW_EULER_SIGMAS_KEY: sigma_rows,
            FLOW_EULER_DELTAS_KEY: delta_rows,
            FLOW_EULER_STATE_KEY: state,
            FLOW_EULER_MODEL_INPUT_KEY: model_input_key,
            FLOW_EULER_MODEL_TIMESTEP_KEY: model_timestep_key,
        }
    )
    return result


# ═════════════════════════════════════════════════════════════════════
# ForwardSpec — Numerical payload (parent → compute processes)
# ═════════════════════════════════════════════════════════════════════


@dataclasses.dataclass
class ForwardSpec:
    """Per-step forward request.

    Core fields describe the logical sequence layout for engine lowering. Tensor I/O is
    carried as native Tmp capability payloads:
      ``input_ids_meta``     — input_ids tensor on cuda
      ``slot_ids_meta``      — KV-pool slot indices
      ``output_meta``        — pre-allocated hidden_states buffer
      ``model_extras``       — external-forward extras; tensor values
                               must be native grant metadata, scalars pass through
      ``input_embeds_meta``  — optional pre-computed input_embeds
                               (text_emb output from llm.get_embedding,
                               含 vision Role 替换好的 image_embeds 行).
                               When set, ``model.forward`` skips its own
                               ``embed_tokens(input_ids)`` step. ``input_ids``
                               itself stays required because ``_dit_pre_forward``
                               needs it to find ``<img>`` placeholder
                               positions for cond image / DiT patch
                               scatter logic.
      ``prefix_slot_ids_meta`` — optional flat KV-pool slot indices of the
                               already-resident prefix tokens, concatenated
                               per row (length == sum(extend_prefix_lens)).
                               Present only when prefix KV reuse is active
                               (some ``extend_prefix_lens[i] > 0``); the
                               worker writes ``req_to_token`` from it +
                               ``out_cache_loc`` so the attention kernel can
                               gather prefix KV. ``None`` → legacy
                               recompute-from-scratch path (req_to_token
                               untouched).
    """
    input_ids_meta: Dict[str, Any]
    output_meta: Dict[str, Any]
    slot_ids_meta: Dict[str, Any]
    forward_mode: str  # "extend" | "decode"
    batch_size: int
    seq_lens: List[int]
    extend_seq_lens: List[int]
    extend_prefix_lens: List[int]
    req_pool_indices: List[int]  # Logical rows; engine adapters add their reserved-row offset.
    capture_hidden_mode: str = "all"  # "all" | "last"
    model_extras: Dict[str, Any] = dataclasses.field(default_factory=dict)
    rid: str = ""
    input_embeds_meta: Optional[Dict[str, Any]] = None
    prefix_slot_ids_meta: Optional[Dict[str, Any]] = None
    output_rank: int = 0
    native_kv_capabilities: List[Dict[str, Any]] = dataclasses.field(default_factory=list)
    native_kv_retained: bool = False
    native_kv_workspaces: Optional[List[Dict[str, Any]]] = None
    native_kv_slot_bindings: Optional[Dict[str, Any]] = None
    prepared_layout_index: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    def to_wire(self) -> Dict[str, Any]:
        """Borrow this call's owned metadata until collective RPC completion.

        The packet and lists remain owned by the suspended forward. Remote
        workers receive independent pickle values; no mutable tensor payload
        or caller-owned container is borrowed across the completion boundary.
        """
        result = {field.name: getattr(self, field.name) for field in dataclasses.fields(self)}
        if self.prepared_layout_index is not None:
            for name in (*FORWARD_LAYOUT_FIELDS, "native_kv_slot_bindings"):
                result.pop(name)
        return result

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "ForwardSpec":
        known = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in payload.items() if k in known})

    def validate(self) -> None:
        if self.prepared_layout_index is not None and (
            type(self.prepared_layout_index) is not int or self.prepared_layout_index < 0
            or not self.native_kv_workspaces
        ):
            raise ValueError("prepared layout requires a non-negative index and original workspace")
        if type(self.native_kv_retained) is not bool:
            raise ValueError("native KV retention must be a boolean")
        if self.native_kv_retained and not self.native_kv_capabilities and not self.native_kv_workspaces:
            raise ValueError("retained native KV requires original capabilities")
        if self.native_kv_workspaces is not None:
            if not self.native_kv_workspaces or not self.native_kv_retained or self.native_kv_capabilities:
                raise ValueError("prepared native KV requires exclusive retained workspace references")
        if self.native_kv_capabilities and self.native_kv_slot_bindings is None:
            raise ValueError("native KV forward requires per-rank slot bindings")
        if self.forward_mode not in ("extend", "decode"):
            raise ValueError(f"forward_mode must be 'extend'|'decode': {self.forward_mode!r}")
        if self.capture_hidden_mode not in ("all", "last"):
            raise ValueError(f"capture_hidden_mode must be 'all'|'last': {self.capture_hidden_mode!r}")
        if (
            isinstance(self.output_rank, bool)
            or not isinstance(self.output_rank, int)
            or self.output_rank < 0
        ):
            raise ValueError("output_rank must be a non-negative integer")
        bs = self.batch_size
        if isinstance(bs, bool) or not isinstance(bs, int) or bs <= 0:
            raise ValueError("batch_size must be a positive integer")
        for k in ("seq_lens", "extend_seq_lens", "extend_prefix_lens", "req_pool_indices"):
            v = getattr(self, k)
            if len(v) != bs:
                raise ValueError(f"len({k})={len(v)} != batch_size={bs}")
            if any(isinstance(item, bool) or not isinstance(item, int) for item in v):
                raise ValueError(f"{k} must contain integers")
        if any(item < 0 for item in self.req_pool_indices):
            raise ValueError("req_pool_indices must be non-negative")
        if len(set(self.req_pool_indices)) != bs:
            raise ValueError("req_pool_indices must be unique within a batch")
        for i, (sl, pl, el) in enumerate(zip(
            self.seq_lens, self.extend_prefix_lens, self.extend_seq_lens,
        )):
            if sl <= 0 or pl < 0 or el <= 0:
                raise ValueError(
                    f"row {i}: seq_len and extend_len must be positive and "
                    "prefix_len must be non-negative"
                )
            if sl != pl + el:
                raise ValueError(
                    f"row {i}: seq_lens({sl}) != extend_prefix_lens({pl}) + extend_seq_lens({el})"
                )
        if self.forward_mode == "decode":
            for i, el in enumerate(self.extend_seq_lens):
                if el != 1:
                    raise ValueError(f"decode mode: extend_seq_lens[{i}]={el} (must be 1)")
        # When prefix slots are supplied, at least one row must claim a
        # prefix; conversely a non-zero total prefix without slots means
        # the worker has nothing to write into req_to_token → attention
        # would read stale/garbage prefix KV. Catch both mismatches early.
        total_prefix = sum(int(x) for x in self.extend_prefix_lens)
        if self.prefix_slot_ids_meta is not None and total_prefix == 0:
            raise ValueError(
                "prefix_slot_ids_meta supplied but sum(extend_prefix_lens)==0"
            )
        if self.prefix_slot_ids_meta is None and total_prefix > 0:
            raise ValueError(
                "sum(extend_prefix_lens)>0 but prefix_slot_ids_meta is missing"
            )


from omni_flow.compute_flow.defaults import FORWARD_LAYOUT_FIELDS


def prepared_layout_index(wire):
    """Validate a frozen-layout reference before resolving worker resources."""
    index = wire.get("prepared_layout_index")
    if index is not None:
        if type(index) is not int or index < 0:
            raise ValueError("prepared forward layout index must be a non-negative integer")
        if any(name in wire for name in (*FORWARD_LAYOUT_FIELDS, "native_kv_slot_bindings")):
            raise ValueError("prepared forward cannot override its declared layout")
        if not wire.get("native_kv_workspaces") or not wire.get("native_kv_retained"):
            raise ValueError("prepared forward requires original retained workspace")
    return index


def forward_layout(spec):
    return {name: getattr(spec, name) for name in FORWARD_LAYOUT_FIELDS}


def forward_layout_key(layout):
    return tuple(tuple(layout[name]) if isinstance(layout[name], (tuple, list)) else layout[name]
                 for name in FORWARD_LAYOUT_FIELDS)


def slot_binding_key(bindings):
    if bindings is None:
        return None
    # An immutable schema snapshot detects accidental mutation of the adapter
    # dictionaries without introducing an authorization or lifetime cache.
    return (bindings["page_size"], tuple(bindings["canonical"]),
            tuple(sorted((rank, tuple(slots)) for rank, slots in bindings["by_rank"].items())))


def normalize_forward_layouts(layouts):
    """Validate a finite set of layouts before the iterative program starts."""
    result = []
    for layout in layouts or ():
        if set(layout) != set(FORWARD_LAYOUT_FIELDS):
            raise ValueError("prepared forward layout fields must be explicit and complete")
        spec = ForwardSpec(input_ids_meta={}, output_meta={}, slot_ids_meta={},
            prefix_slot_ids_meta={} if any(layout["extend_prefix_lens"]) else None, **layout)
        spec.validate()
        # Detach caller lists. These are schema values, not runtime state.
        value = {name: list(item) if isinstance(item, (tuple, list)) else item
                 for name, item in forward_layout(spec).items()}
        if value in result:
            raise ValueError("duplicate prepared forward layout")
        result.append(value)
    return result


def _prepare_batch_tensors(layout, device):
    # Only independently owned numerical preparation tensors are retained.
    # ForwardBatch and all MM/DLPack views remain local to each forward frame.
    tensors = {}
    for name in ("seq_lens", "extend_seq_lens", "extend_prefix_lens"):
        cpu = torch.tensor(layout[name], dtype=torch.int32)
        tensors[name + "_cpu"] = cpu
        tensors[name] = cpu.to(device, non_blocking=True)
    tensors["req_pool_indices"] = torch.tensor(layout["req_pool_indices"], dtype=torch.int32, device=device)
    chunks = [torch.arange(prefix, prefix + length, dtype=torch.int64)
              for prefix, length in zip(layout["extend_prefix_lens"], layout["extend_seq_lens"], strict=True)]
    tensors["positions"] = torch.cat(chunks).to(device, non_blocking=True)
    return tensors
