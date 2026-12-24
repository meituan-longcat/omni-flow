"""Standalone GPU integration check; no downloaded model weights required.

Run with python -m omni_flow.examples.qwen3_asr.tests.sglang_aligner_smoke.
Set OMNI_FLOW_V2_DAEMON and REDIS_SERVER_BIN to the native test dependencies.
Uses a tiny random HF Qwen3 only as a numerical reference for SGLang serving.
Must run in a fresh process because SRT's request-cache adapter is process-global.
"""

import asyncio
import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace
from contextlib import contextmanager, ExitStack

# Use the real native MM in both producer and spawned SGLang workers. Model
# weights and KV remain SGLang-local; tensor transport uses original MM grants.
from omni_flow.compute_flow.llm.backends.sglang.external_forward import SglangExternalForwardRuntime
from omni_flow.compute_flow.llm.shared_kv_and_weight import SharedKVAndWeightManager

os.environ["OMNI_FLOW_SHARED_WEIGHT"] = "0"

def _native_test_memory(self):
    import omni_flow_data_flow_v2_native as native
    self.params_manager = SimpleNamespace(
        _native_client=native.Client(os.environ["OMNI_ALIGNER_TEST_SOCKET"]))

SharedKVAndWeightManager.__init__ = _native_test_memory

# Capture raw time logits in this test only, before argmax discards numerical
# information. BF16 backend differences can flip classes that are near ties.
from omni_flow.examples.qwen3_asr.role_impl.modeling.qwen3_forced_aligner import Qwen3ForcedAlignerForClassification

_original_forward = Qwen3ForcedAlignerForClassification.forward

def _probe_forward(self, *args, **kwargs):
    captured = []
    handle = self.lm_head.register_forward_hook(lambda module, inputs, output: captured.append(output))
    try:
        result = _original_forward(self, *args, **kwargs)
        result.hidden_states = captured[0]
        return result
    finally:
        handle.remove()

Qwen3ForcedAlignerForClassification.forward = _probe_forward


@contextmanager
def native_resources():
    import sys
    import omni_flow_data_flow_v2_native as native
    support = Path(__file__).resolve().parents[3] / "data_flow/tests/native_python"
    sys.path.append(str(support))
    import test_native_client as harness
    from test_native_grants import configure
    from test_native_resources import Resources
    harness.native = native
    harness.daemon_binary = Path(os.environ["OMNI_FLOW_V2_DAEMON"])
    harness.cuda = True
    def pools(config):
        configure(config)
        for pool in config["pools"]:
            if config["pool_domains"].get(pool["name"]) == "tmp":
                pool.update(slots=128, page_bytes=4096)
    with harness.kv_fixture(device=True, configure=pools) as (client, config):
        os.environ["OMNI_ALIGNER_TEST_SOCKET"] = config["socket"]
        resources = Resources(client, {"cpu": dict(weight="weights", tmp="cpu"),
            "cuda:0": dict(weight="gpu_weights", tmp="gpu")},
            model="tiny-aligner", revision="numerical-reference")
        request = client.begin_request("alignment", "smoke")
        try:
            yield resources, request
        finally:
            client.end_request_named("alignment", "smoke")
            resources.close_resources()
            os.environ.pop("OMNI_ALIGNER_TEST_SOCKET", None)


def main():
    from omni_flow.compute_flow.llm.backends.sglang.external_forward import SglangExternalForwardRuntime
    from omni_flow.examples.qwen3_asr.role_impl.modeling import configuration_qwen3_asr  # noqa: F401
    from omni_flow.examples.qwen3_asr.role_impl.forced_aligner_runtime import runtime_params
    import torch
    from safetensors.torch import save_file
    from sglang.srt.models.registry import ModelRegistry
    from transformers import Qwen3Config, Qwen3Model

    package = "omni_flow.examples.qwen3_asr.role_impl.modeling"
    os.environ["SGLANG_EXTERNAL_MODEL_PACKAGE"] = package
    ModelRegistry.register(package, overwrite=True)
    torch.manual_seed(42)
    config = Qwen3Config(
        vocab_size=64, hidden_size=64, intermediate_size=128,
        num_hidden_layers=1, num_attention_heads=1, num_key_value_heads=1,
        head_dim=128, max_position_embeddings=128, tie_word_embeddings=False,
        rope_theta=1000000,
        rope_scaling={"rope_type": "default", "mrope_section": [24, 20, 20],
                      "interleaved": True, "mrope_interleaved": True},
    )
    reference = Qwen3Model(config).eval().to(device="cuda", dtype=torch.bfloat16)
    head = torch.nn.Linear(64, 16, bias=False).eval().to(device="cuda", dtype=torch.bfloat16)
    raw = {
        "model_type": "qwen3_asr", "architectures": ["Qwen3ASRForConditionalGeneration"],
        "timestamp_token_id": 31, "timestamp_segment_time": 80,
        "thinker_config": {
            "model_type": "qwen3_forced_aligner", "classify_num": 16,
            "audio_token_id": 30, "audio_start_token_id": 29, "audio_end_token_id": 28,
            "text_config": config.to_dict(), "audio_config": {},
        },
    }
    ids = torch.tensor([29, 30, 30, 28, 7, 31, 31, 8, 31, 31], device="cuda")
    runtime = None
    with ExitStack() as stack:
        # Engine.shutdown terminates its process subtree. Retire fixture MM
        # resources first, while the fixture daemon is still alive.
        stack.callback(lambda: runtime.unload() if runtime is not None else None)
        context = stack.enter_context(native_resources())
        root = stack.enter_context(tempfile.TemporaryDirectory(prefix="qwen-aligner-smoke-"))
        Path(root, "config.json").write_text(json.dumps(raw))
        weights = {"thinker.model." + name: tensor.cpu().contiguous() for name, tensor in reference.state_dict().items()}
        weights["thinker.lm_head.weight"] = head.weight.detach().cpu().contiguous()
        save_file(weights, str(Path(root, "model.safetensors")))
        params = runtime_params(root, raw, torch.device("cuda:0"), torch.bfloat16, {
            "max_total_tokens": 128, "context_length": 128,
            "chunked_prefill_size": 128, "mem_fraction_static": 0.08,
        })
        runtime = SglangExternalForwardRuntime(backend_params=params)
        workspace = None
        try:
            runtime.load_model()
            layout = dict(forward_mode="extend", batch_size=1, seq_lens=[len(ids)],
                extend_seq_lens=[len(ids)], extend_prefix_lens=[0],
                req_pool_indices=[0], capture_hidden_mode="all")
            for layouts in (None, [layout]):
                workspace = asyncio.run(runtime.prepare_workspace_async(
                    context, 4096, 128, [], forward_layouts=layouts))
                for scale in (1.0, 3.0):
                    audio = torch.randn(2, 64, device="cuda", dtype=torch.bfloat16) * scale
                    with torch.inference_mode():
                        embeds = reference.embed_tokens(ids)
                        embeds[ids == 30] = audio
                        hidden = reference(inputs_embeds=embeds.unsqueeze(0), use_cache=False).last_hidden_state[0]
                        expected = head(hidden[ids == 31])
                        actual = asyncio.run(runtime.forward_async(
                            input_ids=ids, seq_lens=[len(ids)], extend_prefix_lens=[0],
                            extend_seq_lens=[len(ids)], slot_ids=torch.arange(len(ids), device="cuda", dtype=torch.int32),
                            req_pool_indices=[0], output_shape=[4, 16], output_dtype=torch.bfloat16,
                            extras={"alignment_audio_embeds": audio}, prepared_workspace=workspace, native_kv_retained=True,
                        ))
                    difference = (actual.float() - expected.float()).abs()
                    print("logits max_abs_diff=", difference.max().item(), "actual classes=", actual.argmax(-1).tolist(), "reference classes=", expected.argmax(-1).tolist(), flush=True)
                    torch.testing.assert_close(actual.float(), expected.float(), rtol=0.02, atol=0.02)
                asyncio.run(runtime.release_workspace_async(workspace))
                workspace = None
            print("PASS: SGLang time-slot logits match the tiny causal Qwen3 reference within BF16 tolerance on dynamic and declared layouts")
        finally:
            if workspace is not None:
                asyncio.run(runtime.release_workspace_async(workspace))


if __name__ == "__main__":
    main()
