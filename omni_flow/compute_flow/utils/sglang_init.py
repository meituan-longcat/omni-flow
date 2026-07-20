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
from typing import Any, Dict, Optional, Tuple

from sglang.srt.server_args import ServerArgs, prepare_server_args

from omni_flow.utils import logging
from omni_flow.utils.config_utils import dict_to_cli_args
from omni_flow.utils.zmq_server import _get_local_ip

logger = logging.getLogger(__name__)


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

    # ── parse model config (both call sites need hidden_size / dtype) ─
    with open(server_args.model_path + "/config.json", "r", encoding="utf-8") as fh:
        model_config = json.load(fh)
    logger.info(f"{model_config=} {server_args=}")

    return server_args, model_config, host_ip
