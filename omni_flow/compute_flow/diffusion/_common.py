# SPDX-License-Identifier: Apache-2.0
"""Shared helpers for diffusion split-pipeline roles and encoder hooks.

Only functions used by 2 or 3 backends live here. Single-consumer helpers
live next to their caller:

  * paged-KV / RequestCache singleton  → ``sglang_backend``
  * PNG save                           → ``decoder/vae_decoder``
  * user-request JSON parsing          → ``sglang_backend``

Categories kept here:
    * ServerArgs construction helpers
    * distributed init
    * model_index.json driven module loading
    * PipelineShim (duck-typed pipeline)
    * tensor publish / consume helpers (cross-role transport via
      ``MemoryManagerClient.create_output`` + ``wrap_output_for_return``)
    * handle / upstream-tensor helpers (decoder + diffusion)
"""

from __future__ import annotations

import dataclasses as _dc
import json
import logging
import os
import socket
from typing import Any, Dict, List, Tuple

import torch

logger = logging.getLogger(__name__)


# ---- ServerArgs ----------------------------------------------------------

# Keys that belong to sglang.srt (LLM) ServerArgs and must be stripped from
# multimodal_gen ServerArgs construction. They are kept around to build the
# srt-shim that RequestCache reads (only diffusion needs that shim — see
# ``sglang_backend._build_srt_args_shim``).
_SRT_ONLY_KEYS = frozenset({
    "request_cache_config",
    "enable_request_cache",
    "chunked_prefill_size",
    "max_running_requests",
})

# Keys consumed by omni_flow's diffusion glue (not by sglang's DiffServerArgs
# nor sglang.srt). These are stripped from ``backend_params`` before
# constructing DiffServerArgs and re-attached as plain attributes on the
# resulting server_args so downstream helpers (e.g. ``load_required_modules``)
# can read them via ``getattr(server_args, key, default)``.
#
# Adding new switches here is the recommended way to expose YAML-level toggles
# without touching upstream sglang ``ServerArgs`` schema.
_OMNI_FLOW_BACKEND_KEYS = frozenset({
    # ckpt with no diffusers-style ``model_index.json`` (e.g. HunyuanImage-3
    # ships a single-repo HF transformers layout). Setting this to True
    # skips ``force_diffusers_model`` verification + the model_index.json
    # driven multi-component loader path in ``load_required_modules`` and
    # falls back to per-module HF ``from_pretrained`` against the repo root.
    "skip_diffusers_layout_check",
})


def split_backend_params(backend_params: Dict) -> Tuple[Dict, Dict, Dict]:
    """Return ``(diff_kwargs, srt_kwargs, omni_flow_kwargs)``.

    ``diff_kwargs`` are the fields multimodal_gen ``ServerArgs`` accepts;
    keys in :data:`_SRT_ONLY_KEYS` go to ``srt_kwargs``; keys in
    :data:`_OMNI_FLOW_BACKEND_KEYS` go to ``omni_flow_kwargs`` (the caller
    is expected to setattr them onto the constructed server_args). Aliases
    (``tensor_parallel_size`` -> ``tp_size``, ``nnodes`` dropped) are
    normalised in place.
    """
    bp = dict(backend_params)
    if "tensor_parallel_size" in bp:
        bp.setdefault("tp_size", bp.pop("tensor_parallel_size"))
    bp.pop("nnodes", None)

    srt_kwargs = {k: bp.pop(k) for k in list(bp) if k in _SRT_ONLY_KEYS}
    omni_flow_kwargs = {k: bp.pop(k) for k in list(bp) if k in _OMNI_FLOW_BACKEND_KEYS}

    from sglang.multimodal_gen.runtime.server_args import (
        ServerArgs as DiffServerArgs,
    )
    diff_fields = {f.name for f in _dc.fields(DiffServerArgs)}
    diff_kwargs = {k: v for k, v in bp.items() if k in diff_fields}
    dropped = {k: v for k, v in bp.items() if k not in diff_fields}
    if dropped:
        logger.info(
            "[diffusion._common] dropping non-multimodal ServerArgs keys: %s",
            sorted(dropped),
        )
    return diff_kwargs, srt_kwargs, omni_flow_kwargs


def build_diff_server_args(
    diff_kwargs: Dict, *, resolve_pipeline_config: bool = True,
):
    from sglang.multimodal_gen.runtime.server_args import (
        ServerArgs as DiffServerArgs,
    )
    if not resolve_pipeline_config:
        # Some split roles only use multimodal_gen's ServerArgs/stage
        # contracts and construct their model components themselves.  Calling
        # ``from_kwargs`` for those roles would ask the diffusion registry to
        # resolve their checkpoint as a complete pipeline and require a
        # diffusers-style model_index.json.  A minimal PipelineConfig keeps the
        # ServerArgs invariants without performing that irrelevant lookup.
        from sglang.multimodal_gen.configs.pipeline_configs.base import (
            PipelineConfig,
        )

        model_path = str(diff_kwargs.get("model_path") or "")
        return DiffServerArgs(
            **diff_kwargs,
            pipeline_config=PipelineConfig(model_path=model_path),
        )
    return DiffServerArgs.from_kwargs(**diff_kwargs)


def set_global_server_args(server_args) -> None:
    from sglang.multimodal_gen.runtime.server_args import (
        set_global_server_args as _set,
    )
    _set(server_args)


# ---- distributed init ----------------------------------------------------


def maybe_init_distributed(server_args, owner_label: str) -> None:
    """Initialise sglang TP/SP/CFG global parallel groups for this process.

    Diffusion models call ``get_tp_group()`` from inside their ``__init__``
    (CLIPText / T5 / FluxTransformer all do). That global is normally set
    up by ``GPUWorker.init_device_and_model``; we never go through GPUWorker,
    so initialise it ourselves with single-rank, single-GPU defaults.
    """
    from sglang.multimodal_gen.runtime.distributed import (
        maybe_init_distributed_environment_and_model_parallel,
        model_parallel_is_initialized,
    )
    if model_parallel_is_initialized():
        return

    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    os.environ.setdefault("LOCAL_RANK", os.environ.get("LOCAL_RANK", "0"))

    os.environ["MASTER_ADDR"] = "127.0.0.1"

    tp_size = int(getattr(server_args, "tp_size", 1) or 1)
    sp_size = int(getattr(server_args, "sp_degree", 1) or 1)
    ulysses = int(getattr(server_args, "ulysses_degree", 1) or 1)
    ring = int(getattr(server_args, "ring_degree", 1) or 1)
    dp = int(getattr(server_args, "dp_size", 1) or 1)
    enable_cfg = bool(getattr(server_args, "enable_cfg_parallel", False))

    # Selecting an ephemeral port necessarily closes the probe socket before
    # torch.distributed binds it.  On busy shared hosts another process can
    # claim the port in that small TOCTOU window.  Retry only that exact bind
    # failure; every other distributed-init error remains fail-closed.
    for attempt in range(1, 6):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            free_port = s.getsockname()[1]

        os.environ["MASTER_PORT"] = str(free_port)
        logger.info(
            "[%s] init parallel groups tp=%d sp=%d ulysses=%d ring=%d dp=%d "
            "cfg=%s init=tcp://127.0.0.1:%d attempt=%d/5",
            owner_label, tp_size, sp_size, ulysses, ring, dp, enable_cfg,
            free_port, attempt,
        )
        try:
            maybe_init_distributed_environment_and_model_parallel(
                tp_size=tp_size,
                sp_size=sp_size,
                enable_cfg_parallel=enable_cfg,
                ulysses_degree=ulysses,
                ring_degree=ring,
                dp_size=dp,
                distributed_init_method=f"tcp://127.0.0.1:{free_port}",
            )
            return
        except RuntimeError as exc:
            message = str(exc).lower()
            address_in_use = (
                "eaddrinuse" in message or "address already in use" in message
            )
            if not address_in_use or attempt == 5:
                raise
            logger.warning(
                "[%s] distributed init port %d was claimed before bind; "
                "retrying (%d/5)",
                owner_label, free_port, attempt,
            )


# ---- module loading ------------------------------------------------------


def load_required_modules(
    server_args,
    required: List[str],
    owner_label: str,
) -> Dict[str, Any]:
    """Load named modules from a checkpoint.

    Two layouts are supported:

    1. **diffusers multi-component (default)**: requires a
       ``model_index.json`` at the repo root; each entry maps a module
       name to ``[transformers_or_diffusers, ClassName]`` and lives in a
       same-named subdirectory. This is the standard sglang
       ``ComposedPipelineBase.load_modules`` path; we just skip stage
       construction.

    2. **HF transformers single-repo (opt-in)**: set
       ``server_args.skip_diffusers_layout_check = True`` (configured
       via ``backend_params.skip_diffusers_layout_check`` in the role's
       YAML). Used for checkpoints like HunyuanImage-3 that ship as a
       single HF repo with safetensors directly under the root and no
       ``model_index.json``. In this mode the caller is responsible for
       constructing modules outside this helper — we just resolve
       ``model_path`` (no diffusers verification) and return an empty
       dict, leaving module materialisation to the role's
       ``_build_stages`` / ``_ensure_vae`` overrides.

    Mutates ``server_args.model_path`` to the resolved local path so
    downstream callers (e.g. the LLM-backbone Engine) see the right path.
    """
    from sglang.multimodal_gen.runtime.utils.hf_diffusers_utils import (
        maybe_download_model,
        verify_model_config_and_directory,
    )
    from sglang.multimodal_gen.runtime.loader.component_loaders.component_loader import (
        PipelineComponentLoader,
    )

    if not required:
        raise ValueError(f"{owner_label}: required modules list is empty")

    skip_layout_check = bool(getattr(server_args, "skip_diffusers_layout_check", False))

    if skip_layout_check:
        # Don't pass force_diffusers_model — that flag triggers the
        # ``_verify_diffusers_model_complete`` fall-through that
        # incorrectly tries to snapshot_download a local absolute path.
        # Just check os.path.exists and use it.
        local = server_args.model_path
        if os.path.exists(local):
            server_args.model_path = local
            logger.info(
                "[%s] skip_diffusers_layout_check=True; using local "
                "ckpt at %s. Caller must materialise modules %s "
                "(load_required_modules returning empty dict).",
                owner_label, local, required,
            )
            return {}
        # Local path missing — let maybe_download handle the HF case
        # without forcing a diffusers verify.
        model_path = maybe_download_model(local, force_diffusers_model=False)
        server_args.model_path = model_path
        return {}

    model_path = maybe_download_model(
        server_args.model_path, force_diffusers_model=True
    )
    server_args.model_path = model_path
    index = verify_model_config_and_directory(model_path)
    for k in ("_class_name", "_diffusers_version", "boundary_ratio"):
        index.pop(k, None)

    modules: Dict[str, Any] = {}
    for name in required:
        entry = index.get(name)
        if entry is None:
            logger.warning(
                "[%s] model_index.json has no entry for %r; skipping",
                owner_label, name,
            )
            continue
        transformers_or_diffusers, _arch = entry
        comp_path = os.path.join(model_path, name)
        logger.info(
            "[%s] loading %s from %s (%s)",
            owner_label, name, comp_path, transformers_or_diffusers,
        )
        module, _mem = PipelineComponentLoader.load_component(
            component_name=name,
            component_model_path=comp_path,
            transformers_or_diffusers=transformers_or_diffusers,
            server_args=server_args,
        )
        modules[name] = module
    return modules


def finalize_pipeline_config(server_args) -> None:
    """Run subconfig ``post_init`` hooks that sglang normally calls from the
    matching component loader (``vae_loader.post_init``, etc). When a role
    skips loading that module we still need the config-derived fields
    (e.g. ``vae_scale_factor`` consumed by ``prepare_mu``).
    """
    pc = getattr(server_args, "pipeline_config", None)
    if pc is None:
        return
    for sub_name in ("vae_config", "video_vae_config", "audio_vae_config"):
        sub = getattr(pc, sub_name, None)
        post_init = getattr(sub, "post_init", None)
        if callable(post_init):
            try:
                post_init()
            except Exception as e:
                logger.debug(
                    "[diffusion._common] %s.post_init failed (non-fatal): %s",
                    sub_name, e,
                )


class PipelineShim:
    """Duck-typed pipeline: just enough surface for paged-KV init and
    downstream stage forward to find their modules. Used by every role so
    that sglang's components can call ``pipeline.get_module(...)``.
    """

    def __init__(self, modules: Dict[str, Any], server_args):
        self.modules = modules
        self.server_args = server_args
        self.kv_pool = None

    def get_module(self, name: str, default=None):
        return self.modules.get(name, default)

    def add_module(self, name: str, module) -> None:
        self.modules[name] = module


# ---- transport helpers ---------------------------------------------------


def publish_outputs(
    memory_manager,
    *,
    session_id: str,
    rid: str,
    outputs: Dict[str, torch.Tensor],
) -> Tuple[Dict[str, torch.Tensor], Dict[str, List[int]]]:
    """Copy each tensor into a shared 2-D buffer allocated via
    ``memory_manager.create_output(key, ...)`` and return
    ``(shared_tensors, original_shapes)``.

    Cross-role tmp-buffer pools are 2-D ``(N, last_dim)``; the original
    shape is returned so the consumer can ``reshape`` back.

    Caller MUST use the same ``memory_manager`` instance for the
    subsequent ``wrap_output_for_return`` call — both methods walk
    ``local_mem_pool_dict`` to find the shared-pool data_ptr, so the
    create + wrap pair has to share a client view.
    """
    shared_tensors: Dict[str, torch.Tensor] = {}
    original_shapes: Dict[str, List[int]] = {}
    for key, tensor in outputs.items():
        if tensor is None or not isinstance(tensor, torch.Tensor):
            continue
        tensor = tensor.detach().contiguous()
        orig_shape = tuple(tensor.shape)
        flat = tensor.reshape(-1, tensor.shape[-1] if tensor.dim() >= 1 else 1)
        shared = memory_manager.create_output(
            key,
            req_id=rid,
            session_id=session_id,
            shape=tuple(flat.shape),
            dtype=tensor.dtype,
            device="cpu",
        )
        shared.copy_(flat.to(shared.device))
        shared_tensors[key] = shared
        original_shapes[key] = list(orig_shape)
    return shared_tensors, original_shapes


def consume_inputs(
    memory_manager,
    *,
    keys: List[str],
    upstream_outputs: Dict[str, Any],
    upstream_shapes: Dict[str, List[int]],
    run_device: str,
) -> Dict[str, torch.Tensor]:
    """Resolve incoming cross-role tensors and reshape to original shapes.

    ``upstream_outputs[key]`` may already be a real ``torch.Tensor`` (when
    the caller went through ``memory_manager.get_real_tensor`` on the input
    params) or an AllocationInfo / TensorMeta needing a fetch.
    """
    resolved: Dict[str, torch.Tensor] = {}
    for key in keys:
        v = upstream_outputs.get(key)
        if v is None:
            continue
        if isinstance(v, torch.Tensor):
            t = v
        else:
            t = memory_manager.get_real_tensor({"_": [v]})["_"]
            if isinstance(t, list):
                t = t[0]
        orig_shape = upstream_shapes.get(key)
        if orig_shape:
            t = t.reshape(*orig_shape)
        resolved[key] = t.to(run_device)
    return resolved


# ---- handle helpers (decoder + diffusion) -------------------------------


def decode_handle(handle: Any) -> Dict:
    """Robust JSON-or-dict decoder for the handle scalars passed between
    roles (``prompt_handle``, ``latent_handle``).
    """
    if isinstance(handle, str):
        try:
            return json.loads(handle)
        except json.JSONDecodeError:
            return {}
    if isinstance(handle, dict):
        return handle
    return {}


def collect_upstream_tensors(
    input_params: Dict, handle: Dict
) -> Dict[str, Any]:
    """Pull the named upstream tensors out of ``input_params``, keyed by
    ``handle["upstream_keys"]``.
    """
    out: Dict[str, Any] = {}
    for key in handle.get("upstream_keys", []) or []:
        v = input_params.get(key)
        if v is not None:
            out[key] = v
    return out
