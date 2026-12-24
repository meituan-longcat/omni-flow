# SPDX-License-Identifier: Apache-2.0
"""Fixed Resident tensor arithmetic; native endpoints own all resource IO.

This class receives actual Tensors and scalar batch geometry only. It cannot
resolve capabilities, create resource sessions, submit RPC, or release grants.
"""
from types import SimpleNamespace
import torch
from omni_flow.compute_flow.llm.backends.sglang.direct_forward_common import (
    pop_and_validate_flow_euler,
    run_flow_euler_loop,
)
from omni_flow.compute_flow.llm.backends.sglang.forward_batch import _build_forward_batch, _write_req_to_token
from omni_flow.compute_flow.utils.paged_kv_slots import remap_prepared_token_locations


class ResidentNumerics:
    def __init__(self, provider):
        self.provider = provider
        self.rank = provider.tp_rank
        self.device = torch.device(provider.device)

    @torch.inference_mode()
    def compute(self, inputs, prepared, scope):
        try:
            self._compute(inputs, prepared, scope)
        finally:
            # Numerical engine metadata can retain Tensor aliases. Clear it on
            # this same compute thread before the native endpoint records its
            # actual stream and joins the original physical completion receipt.
            attn_backend = self.provider.attn_backend
            attn_backend.forward_metadata = None
            if hasattr(attn_backend, "_external_extend_plan"):
                attn_backend._external_extend_plan = None

    def _compute(self, inputs, prepared, scope):
        prepared_tensors, mapping = prepared
        spec = SimpleNamespace(**inputs["geometry"])
        def remap(value):
            return remap_prepared_token_locations(value, mapping) if mapping is not None else value
        input_ids, slots = inputs["input_ids"], inputs["slot_ids"]
        expected = sum(spec.extend_seq_lens)
        if input_ids.ndim != 1 or input_ids.numel() != expected or slots.ndim != 1 or slots.numel() != expected:
            raise ValueError("packed input and slot count differ from extend lengths")
        extras = dict(inputs["model_extras"])
        flow = pop_and_validate_flow_euler(extras, error_cls=ValueError)
        batch = _build_forward_batch(spec, input_ids, remap(slots), self.provider,
                                     self.device, prepared_tensors)
        batch.extra = batch.request_cache_input = extras
        batch._omni_external_forward = True
        batch._omni_native_endpoint_scope = scope
        if inputs["input_embeds"] is not None:
            batch.input_embeds = inputs["input_embeds"]
            if batch.input_embeds.ndim < 1 or batch.input_embeds.shape[0] != expected:
                raise ValueError('input embedding rows differ from extend lengths')
        if sum(spec.extend_prefix_lens):
            prefix = inputs["prefix_slot_ids"]
            _write_req_to_token(spec, batch, remap(prefix) if prefix is not None else None, self.provider)
            attn_backend = getattr(self.provider, "attn_backend", None)
            notify_fn = getattr(attn_backend, "notify_req_to_token_updated", None)
            if callable(notify_fn):
                notify_fn()
        def predict():
            output = self.provider.forward(batch)
            hidden = getattr(output, 'hidden_states', None)
            if hidden is None:
                raise RuntimeError('resident model did not return hidden states')
            return hidden
        if flow is None:
            extras.pop("fa3_prefix_cache_id", None)
            hidden = predict()
        else:
            sigmas, deltas, state, _input_key, _timestep_key = flow
            attn_backend = getattr(self.provider, "attn_backend", None)
            fused_runner = getattr(getattr(self.provider, "model", None), "run_fused_flow_euler", None)
            try:
                if callable(fused_runner) and attn_backend is not None:
                    for sigma_row, delta_row in zip(sigmas, deltas, strict=True):
                        if (
                            not isinstance(sigma_row, list)
                            or not isinstance(delta_row, list)
                            or len(sigma_row) != state.shape[0]
                            or len(delta_row) != state.shape[0]
                        ):
                            raise ValueError("flow-Euler batch dimensions differ")
                    from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
                    with forward_context(ForwardContext(attn_backend=attn_backend)):
                        hidden = fused_runner(batch, state, sigmas, deltas)
                else:
                    hidden = run_flow_euler_loop(
                        flow=flow, extras=extras, device=self.device,
                        predict=predict, error_cls=ValueError,
                    )
            finally:
                clear_fn = getattr(attn_backend, "clear_ephemeral_kv_cache", None)
                if callable(clear_fn):
                    clear_fn()
        output = inputs["output"]
        if output is not None:
            if flow is not None:
                hidden = hidden.reshape_as(output)
            if output.shape != hidden.shape:
                raise ValueError('resident output shape differs from declared buffer')
            output.copy_(hidden.to(output.dtype))
