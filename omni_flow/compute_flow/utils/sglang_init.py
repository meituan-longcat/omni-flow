# SPDX-License-Identifier: Apache-2.0
"""Shared sglang.srt ``ServerArgs`` builder.

Both the LLM serving role (``SglangBackend``) and the diffusion-side
LLM-backbone (``SrtModelRunnerBackbone``) need an identical sglang.srt
``ServerArgs`` construction path: same backend_params dict shape, same
multinode logic, same ``json_model_override_args`` normalisation.

This module only handles the **generic** parts of that construction.
LLM-specific bits (``request_cache_config`` / ``HISTORY_INPUT_*`` /
``trigger_token_map`` / ``emit_recompute_frame`` / RequestCache wiring)
stay in ``omni_flow.compute_flow.llm.sglang_backend.SglangBackend`` —
the diffusion backbone neither needs them nor should pay their cost.

Usage::

    from omni_flow.compute_flow.llm.sglang_init import (
        build_server_args_from_backend_params,
    )

    server_args, model_config, host_ip = (
        build_server_args_from_backend_params(backend_params)
    )

The returned ``host_ip`` is set when ``backend_params`` carried
multinode info, otherwise ``None``.
"""
from __future__ import annotations

import json
import socket
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from sglang.srt.server_args import ServerArgs, prepare_server_args

from omni_flow.utils import logging
from omni_flow.utils.config_utils import dict_to_cli_args
from omni_flow.utils.zmq_server import _get_local_ip
from omni_flow.compute_flow.utils.sglang_policy import (
    configure_omni_language_only,
    strip_sglang_native_mm_args,
)

logger = logging.getLogger(__name__)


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

    if int(getattr(server_args, "nnodes", 1) or 1) != 1:
        return None
    configured = getattr(server_args, "dist_init_addr", None)
    if configured:
        try:
            configured_host, configured_port_text = configured.rsplit(":", 1)
            configured_port = int(configured_port_text)
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
                # TCPStore may listen on a wildcard address even when its
                # rendezvous URI names one interface.  Probing only that
                # interface misses a listener on loopback (Ray commonly owns
                # ephemeral localhost ports), after which TCPStore fails with
                # EADDRINUSE while trying "any local network address".
                probe.bind(("", configured_port))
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

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        # Allocate against the same wildcard namespace TCPStore binds.
        probe.bind(("", 0))
        port = int(probe.getsockname()[1])
    address = f"{host}:{port}"
    server_args.dist_init_addr = address
    logger.info("Refreshed single-node SGLang rendezvous address: %s", address)
    return address


def build_server_args_from_backend_params(
    backend_params: Dict[str, Any],
) -> Tuple[ServerArgs, Dict[str, Any], Optional[str]]:
    """Build ``ServerArgs`` from a backend_params dict.

    Mirrors the generic part of ``SglangBackend.__init__``:

      * normalise ``json_model_override_args`` (dict → JSON string)
      * resolve ``multinode_params`` (single-node vs multi-node, fill
        ``node_rank`` / ``dist_init_addr`` / ``load_balance_method`` /
        SPMD flag, balance ``max_running_requests`` across DP ranks)
      * convert dict to CLI args + run ``prepare_server_args`` to get
        a fully-validated ``ServerArgs``
      * read the model directory's ``config.json``

    The caller's ``backend_params`` is not mutated (a shallow copy is
    used internally).

    LLM-specific keys consumed elsewhere (``request_cache_config``,
    ``trigger_token_map``, ``emit_recompute_frame``) are intentionally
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
    host_ip:
        Local node IP if ``multinode_params`` was non-empty, else ``None``.
    """
    bp = dict(backend_params)  # shallow copy — don't mutate caller's dict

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

    # ── multinode handling ───────────────────────────────────────────
    multinode_params = bp.pop("multinode_params", {}) or {}
    host_ip: Optional[str] = None

    if not multinode_params:
        cli_args = dict_to_cli_args(bp)
        logger.info(f"\033[35m[============单机启动: {cli_args=}============]\033[0m")
    else:
        logger.info("\033[35m[============多机启动============]\033[0m")
        node_config = multinode_params.pop("node_config")
        bp.update(multinode_params)
        host_ip = _get_local_ip()
        if host_ip in node_config:
            bp.update(node_config[host_ip])

        if bp.get("nnodes", 1) > 1:
            bp["node_rank"] = node_config["node_rank"]
            bp["dist_init_addr"] = node_config["dist_init_addr"]
        else:
            bp["node_rank"] = 0

        if "load_balance_method" not in bp:
            bp["load_balance_method"] = "round_robin"
        nnodes = int(bp.get("nnodes", 1))
        dp_size = int(bp.get("dp_size", 1))
        max_running_requests = bp["max_running_requests"] // dp_size * dp_size
        bp["max_running_requests"] = max_running_requests // nnodes * nnodes
        if nnodes > 1 and dp_size > 1:
            bp["dp_spmd_mode"] = None

        cli_args = dict_to_cli_args(bp)
        logger.info(f"\033[35m[============{host_ip} {cli_args=}============]\033[0m")

    server_args: ServerArgs = prepare_server_args(cli_args)
    configure_omni_language_only(server_args)

    # ── parse model config (both call sites need hidden_size / dtype) ─
    # Keep this lookup identical to SGLang's ``ModelConfig``: when
    # ``decrypted_config_file`` is supplied it is forwarded as Transformers'
    # ``_configuration_file`` and resolved relative to ``model_path``.  Some
    # native checkpoints (for example Lance) deliberately ship a
    # ``llm_config.json`` instead of duplicating it as ``config.json``.
    config_name = getattr(server_args, "decrypted_config_file", None) or "config.json"
    config_path = Path(config_name)
    if not config_path.is_absolute():
        config_path = Path(server_args.model_path) / config_path
    with config_path.open("r", encoding="utf-8") as fh:
        model_config = json.load(fh)
    # Apply ``json_model_override_args`` so omni_flow's model_config reflects
    # the same overrides sglang's ModelConfig would apply (e.g. torch_dtype,
    # omni_architectures). Without this, fields only present in the override
    # (not in config.json on disk) are invisible to sglang_backend.py, which
    # reads dtype/torch_dtype/hidden_size directly from this dict.
    override_args = bp.get("json_model_override_args")
    if override_args:
        if isinstance(override_args, str):
            override_args = json.loads(override_args)
        if isinstance(override_args, dict):
            model_config.update(override_args)
    logger.info(f"{model_config=} {server_args=}")

    return server_args, model_config, host_ip
