# SPDX-License-Identifier: Apache-2.0
"""LlmStageRole — minimum-viable LLM-stage host that just drives a
:class:`SrtModelRunnerBackbone` from inside the omni_flow Role framework.

Purpose
-------
A bare-bones alternative to the diffusion-role's ``DiffusionSglangBackend``
for step-by-step bring-up: this role does *only* what's needed to expose
a single ``forward(meta, input_params)`` graph method that

  1. takes pre-tokenised ``input_ids`` (and optional DiT-mode extras
     like ``timesteps`` / ``images`` / scalars) out of ``input_params``,
  2. calls ``self.backbone.forward(...)`` (one round-trip to the embedded
     sglang Engine via ``Engine.collective_rpc``),
  3. yields a small dict containing the resulting ``hidden_states``
     shape / dtype / a sha256 digest. (The real tensor isn't shipped
     back over graph_call — the caller can either re-publish it through
     RequestCache or just inspect the summary for smoke tests.)

It intentionally skips:

  * ``PreprocessMixin`` / multi-round step protocol
  * KV-pool slot allocation (no ``GlobalParameters`` declared)
  * History persistence
  * Stages / cancel / CFG repaint

so the bring-up surface is minimal: load model → call backbone →
return shape. Use this to validate the LLM-backbone path end-to-end
before plugging into the full diffusion pipeline.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
from typing import Any, Dict, List

import torch

from omni_flow.compute_flow.diffusion.llm_backbone import SrtModelRunnerBackbone
from omni_flow.control_flow.roles.role import RequestMeta, RoleImpl

logger = logging.getLogger(__name__)


class LlmStageRole(RoleImpl):
    """Single-method LLM-stage role hosting a SrtModelRunnerBackbone."""

    def __init__(self, name: str, graph_path: str, config: Dict, **kwargs) -> None:
        # Quiet the noisy framework loggers (mirrors DiffusionSglangBackend).
        for noisy in (
            "omni_flow.data_flow.memory_manager_client",
            "omni_flow.data_flow.global_params_memory_pool.meta_manager",
            "omni_flow.utils.zmq_server",
        ):
            logging.getLogger(noisy).setLevel(logging.WARNING)

        backend_params = dict(config.get("backend_params", {}) or {})
        backbone_backend_params = dict(config.get("backbone_backend_params", {}) or {})

        dp_size = int(backend_params.get("dp_size", 1) or 1)

        super().__init__(
            name=name,
            graph_path=graph_path,
            config=config,
            dp_size=dp_size,
            only_master_serve=False,
            **kwargs,
        )

        # ── build backbone ────────────────────────────────────────────
        # ``backend_params`` (for *this* role) carries the same shape as
        # the diffusion role's: model_path, tp_size, mem_fraction_static,
        # attention_backend, etc. ``backbone_backend_params`` overrides
        # values that should differ between role-self and the inner
        # sglang Engine — typically TP/EP.
        merged: Dict[str, Any] = {
            "model_path": backend_params.get("model_path"),
            "trust_remote_code": True,
            "skip_tokenizer_init": True,
            "tp_size": int(backend_params.get("tp_size", 1) or 1),
            "max_running_requests": int(backend_params.get("max_running_requests", 4) or 4),
            "mem_fraction_static": float(backend_params.get("mem_fraction_static", 0.6) or 0.6),
            "chunked_prefill_size": int(backend_params.get("chunked_prefill_size", 512) or 512),
            "page_size": int(backend_params.get("page_size", 64) or 64),
            "attention_backend": backend_params.get("attention_backend") or "triton",
            "host": "127.0.0.1",
            "port": int(os.environ.get("OMNI_FLOW_LLM_BACKBONE_PORT", "31000")),
            # Disable both full and piecewise cuda graph capture. Piecewise
            # cuda graph eagerly traces a few warmup batches at init time
            # and trips ``copy_(None)`` on extras-driven model classes
            # (the DiT model class' forward branches on extras presence).
            "disable_cuda_graph": True,
            "disable_piecewise_cuda_graph": True,
            "enable_request_cache": int(backend_params.get("enable_request_cache", 2) or 2),
            "request_cache_config": backend_params.get(
                "request_cache_config",
                json.dumps({
                    "request_cache_name_dtype_dim": [
                        f"hidden_states,bfloat16,"
                        f"{int(backend_params.get('hidden_size', 4096))}",
                    ],
                    "request_cache_input_names": [],
                    "request_cache_output_names": ["hidden_states"],
                    "request_cache_server_output_names": [],
                }),
            ),
        }
        if backbone_backend_params:
            merged.update(backbone_backend_params)

        # Inject arch name via json_model_override_args.omni_architectures
        # (sglang's get_config merges into hf_config; ModelRegistry
        # resolves through that). Same mechanism the diffusion role uses.
        arch_dotted = config.get(
            "model_class",
        )
        arch_name = arch_dotted.rpartition(".")[2] or arch_dotted
        override_args = dict(merged.get("json_model_override_args") or {})
        override_args.setdefault("omni_architectures", [arch_name])
        merged["json_model_override_args"] = override_args

        logger.info(
            "[LlmStageRole] building backbone arch=%s tp=%d model_path=%s",
            arch_name, merged["tp_size"], merged["model_path"],
        )
        self.backbone = SrtModelRunnerBackbone(backend_params=merged)
        self.backbone.load_model()
        logger.info("[LlmStageRole] backbone ready")

        self.start()

    def is_alive(self) -> bool:
        # 先走框架级检查（http_server / GC 线程），再校验 sglang Engine 子进程。
        if not super().is_alive():
            return False
        backbone = getattr(self, "backbone", None)
        if backbone is not None and not backbone.is_healthy():
            return False
        return True

    # ── graph entry method: forward ────────────────────────────────────
    #
    # Signature matches the omni_flow Role async-generator contract: yields
    # one dict, framework wraps it for the caller's graph_call.
    async def forward(self, meta: RequestMeta, input_params: Dict[str, Any]):
        """One pass through the backbone.

        ``input_params`` schema (entry's responsibility to populate):

            {
              "input_ids":        List[int]     (required)        # 1-D token stream
              "seq_lens":         List[int]     (optional, default=[len(input_ids)])
              "extend_prefix_lens": List[int]   (optional, default=[0])
              "extend_seq_lens":  List[int]     (optional, default=[len(input_ids)])
              "slot_ids":         List[int]     (optional, default=[0..n_tokens-1])
              "req_pool_indices": List[int]     (optional, default=[0])

              # DiT extras (all optional, only used when running in DiT mode)
              "timesteps":        List[float]   → cuda tensor[float32]
              "images":           Nested list  → cuda tensor[bfloat16]   # (B, C, H, W) noisy latent
              "first_step":       bool          → scalar
              "guidance":         List[float]   → cuda tensor[bfloat16]
            }

        Returns (yielded once) a dict of ``{ shape, dtype, mean, std,
        sha256 }`` summarising hidden_states.
        """
        # input_params may have been json-stringified by the entry; normalise.
        input_params = self.memory_manager.get_real_tensor(input_params, flatten=True)
        ip: Dict[str, Any] = {}
        for k, v in input_params.items():
            if isinstance(v, str):
                try:
                    ip[k] = json.loads(v)
                    continue
                except Exception:
                    pass
            ip[k] = v

        device = f"cuda:{int(os.environ.get('LOCAL_RANK', '0'))}"

        raw_input_ids = ip.get("input_ids")
        if raw_input_ids is None:
            raise ValueError(
                "[LlmStageRole.forward] input_params missing required 'input_ids'"
            )
        input_ids = torch.tensor(raw_input_ids, dtype=torch.int32, device=device)
        if input_ids.dim() != 1:
            input_ids = input_ids.flatten()
        n_tokens = int(input_ids.shape[0])

        seq_lens = list(ip.get("seq_lens") or [n_tokens])
        extend_prefix_lens = list(ip.get("extend_prefix_lens") or [0])
        extend_seq_lens = list(ip.get("extend_seq_lens") or [n_tokens])
        req_pool_indices = list(ip.get("req_pool_indices") or [0])
        slot_ids_list = ip.get("slot_ids")
        if slot_ids_list is None:
            slot_ids_list = list(range(n_tokens))
        slot_ids = torch.tensor(slot_ids_list, dtype=torch.int32, device=device)

        # ── DiT-mode extras (optional) ─────────────────────────────────
        # ``input_params`` always carries all 5 keys (graph.py declares
        # 5 placeholders so analyze_downstream's full-match trigger
        # routes the request to llm.forward); empty / falsy values mean
        # "no DiT extras", same semantic as the key being absent.
        def _present(key: str) -> bool:
            v = ip.get(key)
            if v is None:
                return False
            if isinstance(v, (list, tuple)) and len(v) == 0:
                return False
            return True

        extras: Dict[str, Any] = {}
        if _present("timesteps"):
            ts = ip["timesteps"]
            if isinstance(ts, (int, float)):
                ts = [float(ts)]
            extras["timesteps"] = torch.tensor(
                ts, dtype=torch.float32, device=device,
            )
        if _present("images"):
            extras["images"] = torch.tensor(
                ip["images"], dtype=torch.bfloat16, device=device,
            )
        if "first_step" in ip:
            extras["first_step"] = bool(ip["first_step"])
        if _present("guidance"):
            g = ip["guidance"]
            if isinstance(g, (int, float)):
                g = [float(g)]
            extras["guidance"] = torch.tensor(
                g, dtype=torch.bfloat16, device=device,
            )

        logger.info(
            "[LlmStageRole.forward] n_tokens=%d seq_lens=%s extras=%s rid=%s",
            n_tokens, seq_lens, sorted(extras.keys()),
            getattr(meta, "rid", ""),
        )

        # Output buffer shape:
        # * Text-only (no DiT extras): hidden_states ends with shape
        #   (n_tokens, hidden_size) from the LLM logits processor.
        # * DiT mode: HunyuanImage3ForCausalLM._dit_post_forward returns
        #   ``hidden_states = (latent_channels * H * W, 1)`` (flat
        #   prediction; the diffusion stage normally reshapes back to
        #   (B, C, H, W)). Compute it from the same image_h / image_w
        #   the entry sent so the IPC buffer matches.
        output_shape = None
        if "images" in extras:
            img = extras["images"]
            if img.dim() == 4:
                bsz, ch, h, w = img.shape
            elif img.dim() == 5:  # (B, n_imgs_per_sample, C, H, W) — rare
                bsz, _, ch, h, w = img.shape
            else:
                raise RuntimeError(
                    f"[LlmStageRole.forward] DiT 'images' must be 4-D "
                    f"or 5-D, got {img.dim()}-D shape={tuple(img.shape)}"
                )
            output_shape = [bsz * ch * h * w, 1]
            logger.info(
                "[LlmStageRole.forward] DiT mode output_shape=%s "
                "(B=%d C=%d H=%d W=%d)",
                output_shape, bsz, ch, h, w,
            )

        with torch.no_grad():
            hidden = self.backbone.forward(
                input_ids=input_ids,
                seq_lens=seq_lens,
                extend_prefix_lens=extend_prefix_lens,
                extend_seq_lens=extend_seq_lens,
                slot_ids=slot_ids,
                req_pool_indices=req_pool_indices,
                forward_mode="extend",
                capture_hidden_mode="all",
                output_num_tokens=n_tokens,
                output_dtype=torch.bfloat16,
                output_shape=output_shape,
                extras=extras or None,
                rid=str(getattr(meta, "rid", "")),
            )

        # Summarise on CPU; can't ship a giant tensor through graph_call
        # without a RequestCache channel, and the smoke-test caller only
        # needs to see "yes the forward ran, this is the shape it
        # produced".
        h_cpu = hidden.detach().to(torch.float32).cpu()
        digest = hashlib.sha256(h_cpu.numpy().tobytes()).hexdigest()[:16]
        summary = {
            "shape": list(hidden.shape),
            "dtype": str(hidden.dtype),
            "mean": float(h_cpu.mean()),
            "std": float(h_cpu.std()),
            "abs_max": float(h_cpu.abs().max()),
            "sha256_16": digest,
        }
        logger.info("[LlmStageRole.forward] done %s", summary)
        del hidden, h_cpu

        yield self.memory_manager.wrap_output_for_return({
            "hidden_summary": json.dumps(summary, ensure_ascii=False),
        })

    def stop(self) -> None:
        if getattr(self, "backbone", None) is not None:
            try:
                self.backbone.unload()
            except Exception as e:
                logger.warning("[LlmStageRole.stop] backbone.unload failed: %s", e)
            self.backbone = None
        super().stop()
