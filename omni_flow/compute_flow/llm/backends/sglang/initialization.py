# SPDX-License-Identifier: Apache-2.0
"""SGLang configuration, model metadata and startup for Omni Flow callers.

Engine imports stay lazy until explicit bootstrap. LLM orchestration and
resident workers share ServerArgs construction and modality policy here;
per-request MM ownership and IO remain outside this startup boundary.
"""
from __future__ import annotations

import json
import os
import socket
from contextlib import ExitStack
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional, Tuple

if TYPE_CHECKING:
    from sglang.srt.server_args import ServerArgs

from omni_flow.utils import logging
from omni_flow.utils.config_utils import dict_to_cli_args
from omni_flow.compute_flow.utils.device import (
    default_accelerator_type,
    get_device_backend,
)
from omni_flow.compute_flow.llm.backends.common import (
    BaseEngineStartup,
    apply_replica_dist_init_addr,
    canonicalize_backend_param_keys,
    load_model_config_json,
    validate_and_apply_launch_placement,
)

logger = logging.getLogger(__name__)

_NATIVE_RPC_ADAPTER = "omni_flow.compute_flow.llm.backends.sglang.async_rpc:NATIVE_ASYNC_RPC_ADAPTER"


def _normalize_cli_env_values(argv, parser):
    """Interpret environment scalars only where the official CLI declares them.

    YAML environment replacement preserves strings. A store-true flag cannot
    accept a literal ``false``; an optional enum cannot accept ``null``.
    Ordinary string arguments (including paths named false/null) stay literal.
    """
    import argparse

    result = []
    index = 0
    while index < len(argv):
        option = argv[index]
        action = parser._option_string_actions.get(option)
        value = argv[index + 1] if index + 1 < len(argv) else None
        if isinstance(value, str) and action is not None:
            scalar = value.lower()
            if isinstance(action, argparse._StoreTrueAction) and scalar in ("true", "false"):
                if scalar == "true":
                    result.append(option)
                index += 2
                continue
            if (scalar == "null" and action.default is None
                    and action.choices is not None and value not in action.choices):
                index += 2
                continue
        result.append(option)
        index += 1
    return result


def prepare_server_args(argv):
    """Load SGLang only when its adapter is explicitly initialized."""
    import argparse
    from omni_flow.compute_flow.llm.backends.sglang.plugin import register_sglang_extensions

    register_sglang_extensions()
    from sglang.srt.server_args import ServerArgs, prepare_server_args as prepare
    parser = argparse.ArgumentParser(add_help=False)
    ServerArgs.add_cli_args(parser)
    return prepare(_normalize_cli_env_values(argv, parser))


def refresh_single_node_dist_init_addr(
    server_args: ServerArgs,
    *,
    host: str = "127.0.0.1",
) -> Optional[str]:
    """Choose a fresh actor-local rendezvous address immediately before Engine.

    The deployment launcher discovers its replica port in a short-lived Ray
    task, before the target actor imports the model.  Large models can spend
    minutes between that probe and ``torch.distributed`` binding the port, so
    another process may legitimately claim it in the meantime.  A single-node
    embedded Engine has no cross-node consumer of that early port: all TP
    subprocesses are children of the current actor.  Refresh it at the last
    responsible moment and keep the launcher-owned address only for true
    multi-node engines.

    The probe socket is necessarily closed before torch binds.  Keeping this
    interval immediately adjacent to Engine construction removes the long
    model-import/load race; callers must not perform blocking work between
    this helper and ``Engine(...)``.
    """

    from sglang.srt.arg_groups.overrides import resolving_view
    from sglang.srt.arg_groups.model_override_base import ep_joiner_of
    from sglang.srt.runtime_context import attn_dp_enabled_of

    config = resolving_view(server_args)
    # A joiner participates in an externally coordinated rendezvous even
    # when its own node count is one. It must retain that group's address.
    if config.nnodes != 1 or ep_joiner_of(config):
        return None
    attention_dp = attn_dp_enabled_of(config)
    if config.dp_size > 1 and not attention_dp:
        # Independent DP replicas each create their own distributed WORLD.
        # The native DP controller reserves a distinct nccl_port per replica;
        # a shared dist_init_addr overrides those ports in SRT bootstrap and
        # makes all rank-zero workers bind the same TCPStore address.
        server_args.dist_init_addr = None
        logger.info("Using SGLang DP controller's per-replica rendezvous ports")
        return None
    # SRT attention-DP derives six TCP endpoints immediately above the
    # rendezvous port. Probe the whole block, holding every probe until the
    # check finishes; the base alone says nothing about its RPC endpoint.
    port_count = 7 if attention_dp else 1

    def probe_ports(port):
        if not 0 < port <= 65536 - port_count:
            raise ValueError("rendezvous port block exceeds TCP port range")
        with ExitStack() as probes:
            for current in range(port, port + port_count):
                probe = probes.enter_context(socket.socket(socket.AF_INET, socket.SOCK_STREAM))
                probe.bind(("", current))

    configured = getattr(server_args, "dist_init_addr", None)
    if configured:
        try:
            configured_host, configured_port_text = configured.rsplit(":", 1)
            configured_port = int(configured_port_text)
            probe_ports(configured_port)
        except (OSError, TypeError, ValueError):
            logger.warning(
                "Single-node SGLang rendezvous address is unavailable; "
                "refreshing it: %s",
                configured,
            )
        else:
            # The launcher allocates a different rendezvous port per role.
            # Keeping that free port prevents concurrently starting embedded
            # engines from probing the same ephemeral port before either one
            # has bound it.
            logger.info(
                "Keeping available launcher-owned SGLang rendezvous address: %s",
                configured,
            )
            return configured

    if port_count > 1:
        from sglang.srt.utils.network import get_free_port_below_ephemeral
        for _ in range(64):
            port = get_free_port_below_ephemeral()
            try:
                probe_ports(port)
            except (OSError, ValueError):
                continue
            break
        else:
            raise RuntimeError("No available SGLang rendezvous and derived TCP port block")
    else:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.bind(("", 0))
            port = int(probe.getsockname()[1])
    address = f"{host}:{port}"
    server_args.dist_init_addr = address
    logger.info("Refreshed single-node SGLang rendezvous address: %s", address)
    return address


def build_server_args_from_backend_params(
    backend_params: Dict[str, Any],
) -> Tuple[ServerArgs, Dict[str, Any]]:
    """Build ``ServerArgs`` from a backend_params dict.

    Provides the configuration step used by ``SglangStartup``:

      * normalise ``json_model_override_args`` (dict → JSON string)
      * validate flat launch-owned ``nnodes`` / ``node_rank`` / rendezvous
      * convert dict to CLI args + run ``prepare_server_args`` to get
        a fully-validated ``ServerArgs``
      * read the model directory's ``config.json``

    The caller's ``backend_params`` is not mutated (a shallow copy is
    used internally).

    LLM-specific keys consumed elsewhere (``request_cache_config``,
    ``trigger_token_map``) are intentionally
    **not** popped here — the LLM role's __init__ pops them on its
    copy before calling us; the backbone simply doesn't put them in
    its backend_params.

    Returns
    -------
    server_args:
        Validated ``ServerArgs``; ``request_cache_config`` /
        ``enable_request_cache`` are left at their default (caller
        sets them if needed).
    model_config:
        Parsed ``config.json`` from the model directory.
    """
    bp = canonicalize_backend_param_keys(backend_params)
    # Before .21 these flags selected decode graph capacity; .21 names
    # prefill and decode separately. Preserve the old decode-only meaning.
    for old, new in (("cuda_graph_max_bs", "cuda_graph_max_bs_decode"),
                     ("cuda_graph_bs", "cuda_graph_bs_decode")):
        if old in bp:
            value = bp.pop(old)
            if new in bp and bp[new] != value:
                raise ValueError(f"{old} conflicts with {new}")
            bp[new] = value

    # Omni Flow owns encoder execution, batching, feature transport, and MM
    # cache management. Never forward SGLang's native EPD/MM switches: in
    # particular, its --language-only flag requires --encoder-urls and starts
    # an incompatible encoder-disaggregation receiver at runtime.
    removed_native_mm_args = strip_sglang_native_mm_args(bp)
    if removed_native_mm_args:
        logger.info(
            "Ignore SGLang-native EPD/MM backend params under Omni Flow: "
            f"{list(removed_native_mm_args)}"
        )

    if os.environ.get("OMNI_FLOW_SGLANG_TTFT_DIAGNOSTICS") == "1":
        bp["enable_request_time_stats_logging"] = True

    # Legacy integration flags were integer switches before .21 adopted
    # store_true. Preserve their declared boolean meaning at this boundary.
    for key in ("enable_request_cache", "enable_omni_kv_cache"):
        if type(bp.get(key)) is int and bp[key] in (0, 1):
            bp[key] = bool(bp[key])
    if "disable_piecewise_cuda_graph" in bp:
        disabled = bp.pop("disable_piecewise_cuda_graph")
        if disabled is None or disabled is True or disabled == 1:
            configured = bp.get("cuda_graph_backend_prefill")
            if configured not in (None, "disabled"):
                raise ValueError("disable_piecewise_cuda_graph conflicts with prefill graph backend")
            bp["cuda_graph_backend_prefill"] = "disabled"
        elif disabled is not False and disabled != 0:
            raise ValueError("disable_piecewise_cuda_graph must be a boolean")
    if "disable_cuda_graph" in bp:
        disabled = bp.pop("disable_cuda_graph")
        if disabled is None or disabled is True or disabled == 1:
            for key, phase_backend in (
                ("disable_decode_cuda_graph", "cuda_graph_backend_decode"),
                ("disable_prefill_cuda_graph", "cuda_graph_backend_prefill"),
            ):
                configured_backend = bp.get(phase_backend)
                if configured_backend not in (None, "disabled"):
                    raise ValueError(f"disable_cuda_graph conflicts with {phase_backend}")
                configured_flag = bp.get(key)
                if configured_flag is False or configured_flag == 0:
                    raise ValueError(f"disable_cuda_graph conflicts with {key}")
                bp[key] = True
        elif disabled is not False and disabled != 0:
            raise ValueError("disable_cuda_graph must be a boolean")

    # Normalize hardware-incompatible example settings via DeviceBackend so
    # model configs remain portable across GPU/NPU without example branching.
    resolved_device = str(
        bp.get("device") or default_accelerator_type() or "cuda"
    ).strip().lower()
    if "device" not in bp and resolved_device != "cuda":
        bp["device"] = resolved_device
    device_backend = get_device_backend(resolved_device)
    configured_attn = bp.get("attention_backend")
    if (
        isinstance(configured_attn, str)
        and configured_attn.strip().lower()
        in device_backend.unsupported_llm_attention_backends("sglang")
    ):
        fallback_attn = device_backend.default_llm_attention_backend("sglang")
        if fallback_attn:
            logger.info(
                "Mapping unsupported attention_backend=%r on device=%r -> %r",
                configured_attn,
                resolved_device,
                fallback_attn,
            )
            bp["attention_backend"] = fallback_attn
        else:
            bp.pop("attention_backend", None)
    if not device_backend.supports_llm_prefill_graph("sglang"):
        prefill_graph = bp.get("cuda_graph_backend_prefill")
        if prefill_graph not in (None, "disabled"):
            logger.info(
                "Disabling prefill device graph (%r) on device=%r",
                prefill_graph,
                resolved_device,
            )
            bp["cuda_graph_backend_prefill"] = "disabled"
        bp.pop("cuda_graph_bs_prefill", None)
        rc_cfg = bp.get("request_cache_config")
        if isinstance(rc_cfg, dict) and rc_cfg.get("prefill_cuda_graph"):
            rc_copy = dict(rc_cfg)
            rc_copy["prefill_cuda_graph"] = False
            bp["request_cache_config"] = rc_copy
    if not device_backend.supports_llm_decode_graph("sglang"):
        if (
            not bp.get("disable_decode_cuda_graph")
            and bp.get("cuda_graph_backend_decode") not in ("disabled",)
        ):
            bp["cuda_graph_backend_decode"] = "disabled"
    if (
        bp.get("ple_offload_embedding")
        and not device_backend.supports_host_sync_in_graph()
        and not bp.get("disable_decode_cuda_graph")
        and bp.get("cuda_graph_backend_decode") not in ("disabled",)
    ):
        logger.info(
            "Disabling decode device graph because host-offloaded embedding requires synchronous host operations on device=%r",
            resolved_device,
        )
        bp["cuda_graph_backend_decode"] = "disabled"
    if "enable_dp_attention" in bp:
        enabled = bp.pop("enable_dp_attention")
        if enabled is None or enabled is True or enabled == 1:
            dp_size = bp.pop("dp_size", None)
            if dp_size is not None:
                configured_attn_dp = bp.get("attn_dp_size")
                if configured_attn_dp is not None and configured_attn_dp != dp_size:
                    raise ValueError("enable_dp_attention/dp_size conflicts with attn_dp_size")
                bp["attn_dp_size"] = dp_size
        elif enabled is not False and enabled != 0:
            raise ValueError("enable_dp_attention must be a boolean")
    if "disable_fast_image_processor" in bp:
        disabled = bp.pop("disable_fast_image_processor")
        if disabled is None or disabled is True or disabled == 1:
            bp.setdefault("image_processor_backend", "pil")
    for retired_noop in ("disable_outlines_disk_cache", "show_time_cost", "triton_attention_reduce_in_fp32"):
        bp.pop(retired_noop, None)

    native_intake_ready_wait_ms = None
    if "native_intake_ready_wait_ms" in bp:
        raw_wait = bp.pop("native_intake_ready_wait_ms")
        if raw_wait is not None:
            if isinstance(raw_wait, bool) or not isinstance(raw_wait, int) or not (0 <= raw_wait <= 100):
                raise ValueError(
                    f"native_intake_ready_wait_ms must be an integer in 0..=100, got {raw_wait!r}"
                )
            native_intake_ready_wait_ms = raw_wait

    prefill_batch_max_wait_ms = None
    if "prefill_batch_max_wait_ms" in bp:
        raw_pb_wait = bp.pop("prefill_batch_max_wait_ms")
        if raw_pb_wait is not None:
            if isinstance(raw_pb_wait, bool) or not isinstance(raw_pb_wait, int) or not (0 <= raw_pb_wait <= 200):
                raise ValueError(
                    f"prefill_batch_max_wait_ms must be an integer in 0..=200, got {raw_pb_wait!r}"
                )
            prefill_batch_max_wait_ms = raw_pb_wait

    prefill_batch_min_tokens = None
    if "prefill_batch_min_tokens" in bp:
        raw_pb_tokens = bp.pop("prefill_batch_min_tokens")
        if raw_pb_tokens is not None:
            if isinstance(raw_pb_tokens, bool) or not isinstance(raw_pb_tokens, int) or raw_pb_tokens < 1:
                raise ValueError(
                    f"prefill_batch_min_tokens must be a positive integer, got {raw_pb_tokens!r}"
                )
            prefill_batch_min_tokens = raw_pb_tokens

    # ── bool normalisation ──────────────────────────────────────────
    # ``dict_to_cli_args`` treats ``None`` as a store_true flag (emits
    # ``--name`` with no value), but stringifies ``True`` / ``False``
    # — which sglang's argparse rejects for store_true flags (it
    # surfaces as ``unrecognized arguments: True``). Convert here so
    # callers can use either YAML-style ``key:`` (None) or Python-style
    # ``True`` and not have to remember the distinction.
    for k in list(bp.keys()):
        v = bp[k]
        if v is True:
            bp[k] = None        # emit as flag
        elif v is False:
            bp.pop(k)           # omit entirely

    # ── json_model_override_args normalisation ───────────────────────
    if "json_model_override_args" in bp:
        json_config = bp["json_model_override_args"]
        if isinstance(json_config, dict):
            if "omni_architectures" in json_config:
                # ``single.yaml`` stores ``omni_architectures: ${ENV}``
                # which substitutes to a bare string; sglang expects a
                # list. Diffusion role's ``_maybe_build_llm_backbone``
                # already passes a list. Normalise both to list-of-str
                # without wrapping an existing list.
                v = json_config["omni_architectures"]
                if isinstance(v, str):
                    json_config["omni_architectures"] = [v]
                elif not isinstance(v, list):
                    raise TypeError(
                        f"json_model_override_args.omni_architectures must "
                        f"be str or list, got {type(v).__name__}"
                    )
            bp["json_model_override_args"] = json.dumps(json_config)

    # Physical node identity comes from launch placement. IP lookup cannot
    # determine PP/TP ownership, and admission capacity must not be rounded
    # according to the number of machines.
    if "multinode_params" in bp:
        raise ValueError("use flat launch topology; multinode_params is not supported")
    nnodes, node_rank = bp.get("nnodes", 1), bp.get("node_rank", 0)
    if (type(nnodes) is not int or nnodes < 1 or type(node_rank) is not int
            or not 0 <= node_rank < nnodes):
        raise ValueError("invalid launch node coordinates")
    if nnodes > 1 and ("node_rank" not in bp or not bp.get("dist_init_addr")):
        raise ValueError("multinode deployment requires node_rank and dist_init_addr")
    cli_args = dict_to_cli_args(bp)
    logger.info("SGLang launch node %s/%s", node_rank, nnodes)

    # Every Omni Flow engine needs the original native duplex transport for
    # resource preflight and final drain, including a single pipeline stage.
    # Bind before SGLang creates sockets; explicit bindings remain validated.
    if not bp.get("async_rpc_adapter"):
        cli_args.extend(["--async-rpc-adapter", _NATIVE_RPC_ADAPTER])
    server_args: ServerArgs = prepare_server_args(cli_args)
    configure_omni_language_only(server_args)
    if (
        getattr(server_args, "nnodes", 1) == 1
        and getattr(server_args, "tp_size", 1) > 1
        and not getattr(server_args, "sleep_on_idle", False)
    ):
        os.environ.setdefault("SGLANG_OPT_SCHEDULER_SHM_SYNC", "1")
    if native_intake_ready_wait_ms is not None:
        server_args.omni_native_intake_ready_wait_ms = native_intake_ready_wait_ms
    if prefill_batch_max_wait_ms is not None:
        server_args.prefill_batch_max_wait_ms = prefill_batch_max_wait_ms
    if prefill_batch_min_tokens is not None:
        server_args.prefill_batch_min_tokens = prefill_batch_min_tokens

    # ── parse model config (both call sites need hidden_size / dtype) ─
    # Keep this lookup identical to SGLang's ``ModelConfig``: when
    # ``decrypted_config_file`` is supplied it is forwarded as Transformers'
    # ``_configuration_file`` and resolved relative to ``model_path``.  Some
    # native checkpoints (for example Lance) deliberately ship a
    # ``llm_config.json`` instead of duplicating it as ``config.json``.
    model_config = load_model_config_json(
        server_args.model_path,
        config_file=getattr(server_args, "decrypted_config_file", None),
        override_args=bp.get("json_model_override_args"),
    )
    logger.info(f"{model_config=} {server_args=}")

    return server_args, model_config


from collections.abc import Mapping

from typing import Any, Dict, Tuple

SGLANG_NATIVE_MM_ARGS = frozenset(
    {
        "encoder_only",
        "language_only",
        "encoder_transfer_backend",
        "encoder_urls",
        "enable_adaptive_dispatch_to_encoder",
        "enable_broadcast_mm_inputs_process",
        "enable_prefix_mm_cache",
        "mm_enable_dp_encoder",
        "mm_process_config",
        "limit_mm_data_per_request",
        "enable_mm_global_cache",
        "keep_mm_feature_on_device",
        "mm_attention_backend",
        "enable_multimodal",
    }
)

def strip_sglang_native_mm_args(params: Dict[str, Any]) -> Tuple[str, ...]:
    """Remove SGLang-native EPD/MM arguments from an Omni Flow runner config."""

    removed = tuple(sorted(SGLANG_NATIVE_MM_ARGS.intersection(params)))
    for name in removed:
        params.pop(name, None)
    return removed

def configure_omni_language_only(server_args: Any) -> Any:
    """Disable native modality preparation through the declared .21 option.

    enable_multimodal is consumed by ModelConfig.from_server_args in every
    worker. language_model_only is a different upstream architecture-specific
    mode and must not be enabled for arbitrary external-input models.
    """

    server_args.enable_multimodal = False
    server_args.encoder_only = False
    server_args.language_only = False
    server_args.encoder_urls = []
    server_args.enable_adaptive_dispatch_to_encoder = False
    server_args.enable_broadcast_mm_inputs_process = False
    server_args.enable_prefix_mm_cache = False
    server_args.mm_enable_dp_encoder = False
    server_args.mm_process_config = None
    server_args.limit_mm_data_per_request = None
    server_args.enable_mm_global_cache = False
    server_args.keep_mm_feature_on_device = False
    server_args.mm_attention_backend = None

    server_args.language_model_only = False
    return model_config_from_args(server_args)

def model_config_from_args(server_args):
    """Construct target-version model metadata via its public factory."""
    from sglang.srt.configs.model_config import ModelConfig
    return ModelConfig.from_server_args(server_args)

__all__ = [
    "SGLANG_NATIVE_MM_ARGS",
    "configure_omni_language_only",
    "strip_sglang_native_mm_args",
    "decode_graph_batch_sizes",
]

def decode_graph_batch_sizes(server_args):
    """Return decode request buckets, never prefill token buckets.

    The resolved phase configuration incorporates both convenience flags and
    explicit JSON overrides. An unset list leaves the caller's capacity-based
    default intact; an explicitly empty list disables auxiliary captures.
    """
    config = getattr(server_args, 'cuda_graph_config', None)
    phase = config.get('decode') if isinstance(config, Mapping) else getattr(config, 'decode', None)
    sizes = phase.get('bs') if isinstance(phase, Mapping) else getattr(phase, 'bs', None)
    if phase is None:
        sizes = getattr(server_args, 'cuda_graph_bs_decode', None)
    return None if sizes is None else tuple(int(size) for size in sizes)


from typing import Any, Dict, Optional

from omni_flow.utils import logging

def runtime_model_metadata(server_args, raw_model_config: Dict[str, Any]):
    """Return SGLang-normalized text-model metadata and enrich the raw config.

    Hugging Face multimodal checkpoints commonly store decoder fields under a
    nested text config. SGLang's ``ModelConfig`` already resolves that layout as
    ``hf_text_config``; reading the raw top-level JSON here loses hidden size and
    dtype for models such as Qwen3-ASR.
    """

    from omni_flow.compute_flow.llm.backends.sglang.initialization import model_config_from_args
    runtime_model_config = model_config_from_args(server_args)
    hidden_size = int(runtime_model_config.hidden_size)
    dtype = str(runtime_model_config.dtype)
    if dtype.startswith("torch."):
        dtype = dtype[len("torch.") :]

    raw_model_config["hidden_size"] = hidden_size
    raw_model_config["dtype"] = dtype
    context_len = getattr(runtime_model_config, "context_len", None)
    if context_len is not None:
        raw_model_config.setdefault("max_position_embeddings", int(context_len))
    return runtime_model_config, hidden_size, dtype

class SglangStartup(BaseEngineStartup):
    name = "sglang"

    @staticmethod
    def routing_parallel_size(server_args):
        from sglang.srt.arg_groups.overrides import resolving_view
        from sglang.srt.runtime_context import num_dp_ranks_of
        return int(num_dp_ranks_of(resolving_view(server_args)))

    @staticmethod
    def local_dp_ranks(server_args):
        from sglang.srt.arg_groups.overrides import resolving_view
        from sglang.srt.runtime_context import num_dp_ranks_of
        args = resolving_view(server_args)
        if args.nnodes == 1 and args.node_rank == 0:
            return tuple(range(num_dp_ranks_of(args)))
        from sglang.srt.integration.external_frontend import local_frontend_dp_ranks
        return local_frontend_dp_ranks(args)

    def __init__(self):
        from omni_flow.compute_flow.llm.backends.sglang.engine import load_runtime
        self.bootstrap, self.engine_cls, self.parse_cache_name_dtype_dim = load_runtime()

    @staticmethod
    def prepare_backend_params(backend_params, *, master_addr, master_port,
                               node_rank=None, node_world_size=None):
        # Placement is authoritative for rank and rendezvous. A static local
        # address in an example must not split one multi-host engine into
        # independent rendezvous domains on each machine.
        validate_and_apply_launch_placement(
            backend_params,
            master_addr=master_addr,
            master_port=master_port,
            node_rank=node_rank,
            node_world_size=node_world_size,
        )
        if node_world_size is not None and node_world_size > 1:
            backend_params.setdefault('enable_dp_attention_local_control_broadcast', True)
        backend_params.setdefault("stream_interval", 4)

    @staticmethod
    def build_configuration(backend_params):
        from .initialization import build_server_args_from_backend_params
        return build_server_args_from_backend_params(backend_params)

    model_metadata = staticmethod(runtime_model_metadata)

    @staticmethod
    def supports_forward_only_hidden_states(server_args) -> bool:
        return bool(
            getattr(server_args, "enable_return_hidden_states", False)
            and not getattr(server_args, "speculative_algorithm", None)
        )

    def validate_configuration(self, server_args):
        from omni_flow.compute_flow.llm.backends.sglang.runtime_contract import validate_sglang_runtime_contract
        enabled = bool(server_args.enable_request_cache)
        origins = validate_sglang_runtime_contract(
            self.bootstrap,
            server_args=server_args,
            engine_cls=self.engine_cls,
            require_request_cache=enabled,
            require_external_kv=bool(server_args.enable_omni_kv_cache),
            required_request_cache_methods=(
                ("init_buffer", "create_scheduler_bridge", "prepare_request_cache_inputs",
                 "resolve_request_cache_futures", "store_request_cache_futures",
                 "finish_forward", "record_request_cache_input_stream",
                 "standard_sample_outputs")
                if enabled else ()
            ),
        )
        logger.info("Verified Omni SGLang runtime: origins=%s request_cache=%r external_kv=%r",
                    origins, enabled, bool(server_args.enable_omni_kv_cache))

    @staticmethod
    def bind_resources(server_args, memory_manager, *, has_kv):
        # SGLang registers through its existing worker initialization hook.
        from sglang.srt.arg_groups.overrides import resolving_view
        config = resolving_view(server_args)
        if not getattr(config, "async_rpc_adapter", None):
            server_args.async_rpc_adapter = _NATIVE_RPC_ADAPTER
        if has_kv:
            dcp_size = int(getattr(config, "dcp_size", 1) or 1)
            raw_interleave = getattr(config, "dcp_interleave_size", None)
            resolved_page = getattr(config, "page_size", None)
            if (
                dcp_size > 1
                and raw_interleave is None
                and isinstance(resolved_page, int)
                and not isinstance(resolved_page, bool)
                and resolved_page > 0
            ):
                server_args.dcp_interleave_size = resolved_page

    @staticmethod
    def create_engine(server_args, *, generate_admission=None, generate_capacity=None):
        from omni_flow.compute_flow.llm.backends.sglang.engine import SglangEngineAdapter
        from .initialization import refresh_single_node_dist_init_addr
        tp_size = int(getattr(server_args, "tp_size", 1) or 1)
        if tp_size < 4:
            os.environ.setdefault("TORCH_SYMM_MEM_DISABLE_MULTICAST", "1")
        refresh_single_node_dist_init_addr(server_args)
        return SglangEngineAdapter.create(server_args=server_args,
            generate_admission=generate_admission, generate_capacity=generate_capacity)
