"""Real-checkpoint smoke test for one audio encoder compile region."""

from __future__ import annotations

import argparse
import importlib
import json

import torch

from omni_flow.compute_flow.encoder.audio_encoder.audio_io import load_audio
from omni_flow.compute_flow.encoder.audio_encoder.compile import AudioEncoderCompileRunner


HOOKS = {
    "personaplex": "omni_flow.examples.personaplex.role_impl.mimi.PersonaPlexMimiEncoderHook",
    "whisper": "omni_flow.examples.whisper_asr.role_impl.audio_encoder.WhisperAudioEncoderHook",
    "qwen3_asr": "omni_flow.examples.qwen3_asr.role_impl.audio_encoder.Qwen3ASRAudioEncoderHook",
    "qwen3_omni": "omni_flow.examples.qwen3_omni.role_impl.encoders.Qwen3OmniAudioEncoderHook",
    "minicpmo": "omni_flow.examples.minicpmo_4_5.role_impl.encoders.MiniCPMO45AudioEncoderHook",
    "longcat_lion": "omni_flow.examples.longcat_lion.role_impl.audio_encoder.LongcatLionAudioEncoderHook",
    "longcat_next": "omni_flow.examples.longcat_next.role_impl.audio_encoder.LongcatNextAudioEncoderHook",
    "llama_moe_asr": "omni_flow.examples.llama_moe_asr.role_impl.audio_encoder.LlamaMoEASRAudioEncoderHook",
    "fish": "omni_flow.examples.fish_speech_s2_pro.role_impl.reference_encoder_hook.FishSpeechReferenceEncoderHook",
}


def _load_class(path: str):
    module, _, name = path.rpartition(".")
    return getattr(importlib.import_module(module), name)


def _summary(value):
    if isinstance(value, torch.Tensor):
        return {"shape": list(value.shape), "dtype": str(value.dtype)}
    if hasattr(value, "tensors"):
        return {"type": type(value).__name__, "tensors": _summary(value.tensors)}
    if hasattr(value, "embedding"):
        return {
            "type": type(value).__name__,
            "embedding": _summary(value.embedding),
            "token_count": int(value.token_count),
        }
    if isinstance(value, dict):
        return {str(k): _summary(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_summary(item) for item in value]
    return str(type(value).__name__)


def _tensor_map(value, prefix="output"):
    if isinstance(value, torch.Tensor):
        return {prefix: value.detach().cpu()}
    if hasattr(value, "tensors"):
        return _tensor_map(value.tensors, prefix)
    if hasattr(value, "embedding"):
        result = _tensor_map(value.embedding, f"{prefix}.embedding")
        for name, tensor in getattr(value, "auxiliary", {}).items():
            result.update(_tensor_map(tensor, f"{prefix}.auxiliary.{name}"))
        artifact = getattr(value, "reference_artifact", None)
        if artifact is not None:
            result.update(_tensor_map(artifact, f"{prefix}.reference_artifact"))
        return result
    if isinstance(value, dict):
        result = {}
        for name, item in value.items():
            result.update(_tensor_map(item, f"{prefix}.{name}"))
        return result
    if isinstance(value, (list, tuple)):
        result = {}
        for index, item in enumerate(value):
            result.update(_tensor_map(item, f"{prefix}[{index}]"))
        return result
    return {}


def _compare_outputs(eager, compiled):
    eager_tensors = _tensor_map(eager)
    compiled_tensors = _tensor_map(compiled)
    comparisons = {}
    for name in sorted(set(eager_tensors) | set(compiled_tensors)):
        left = eager_tensors.get(name)
        right = compiled_tensors.get(name)
        if left is None or right is None:
            comparisons[name] = {"present_in_both": False}
            continue
        item = {
            "present_in_both": True,
            "shape_equal": list(left.shape) == list(right.shape),
            "dtype": str(left.dtype),
        }
        if item["shape_equal"]:
            if left.is_floating_point() or right.is_floating_point():
                delta = (left.float() - right.float()).abs()
                left_float = left.float()
                right_float = right.float()
                relative_l2 = delta.norm() / right_float.norm().clamp_min(1e-12)
                cosine = torch.nn.functional.cosine_similarity(
                    left_float.flatten(), right_float.flatten(), dim=0
                )
                item.update(
                    exact=bool(torch.equal(left, right)),
                    close=bool(torch.allclose(left.float(), right.float(), rtol=1e-2, atol=1e-2)),
                    max_abs=float(delta.max()) if delta.numel() else 0.0,
                    mean_abs=float(delta.mean()) if delta.numel() else 0.0,
                    relative_l2=float(relative_l2),
                    cosine=float(cosine),
                )
            else:
                equal = left == right
                item.update(
                    exact=bool(equal.all()),
                    mismatch_count=int((~equal).sum()),
                    element_count=left.numel(),
                )
        comparisons[name] = item
    return comparisons


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=sorted(HOOKS))
    parser.add_argument("model_path")
    parser.add_argument("audio")
    parser.add_argument("--device", default="cuda:4")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument(
        "--compare-eager",
        action="store_true",
        help="run the same real input before and after compile and compare tensors",
    )
    args = parser.parse_args()

    device = torch.device(args.device)
    dtype = getattr(torch, args.dtype)
    config = {"attention_backend": "sdpa"}
    options = {}
    payload = args.audio
    if args.model == "personaplex":
        payload = load_audio(args.audio, sample_rate=24000)[:1920]
        options = {"stream_id": "compile-smoke", "sequence_no": 0, "operation": "open"}
    elif args.model == "longcat_lion":
        options = {"hash_id": 1}
    elif args.model == "fish":
        options = {"ref_text": "What day is it today?"}

    hook = _load_class(HOOKS[args.model])(
        args.model_path, device=device, dtype=dtype, config=config
    )
    specs = tuple(hook.compile_specs())
    runner = AudioEncoderCompileRunner(
        device,
        {
            "enabled": True,
            "fullgraph": args.model == "personaplex",
            "dynamic": args.model != "personaplex",
            "options": {
                "triton.cudagraphs": False,
                "force_same_precision": bool(args.compare_eager),
            },
        },
    )
    compiled = runner.compile_all(specs)
    prepared = hook.prepare(payload, options)
    batch = hook.collate([prepared])
    with torch.inference_mode():
        output = hook.forward(batch)
    results = hook.split(output, batch)
    eager_results = None
    eager_repeat_comparison = None
    if args.compare_eager:
        for spec in specs:
            spec.install(spec.target)
        eager_options = dict(options)
        if args.model == "personaplex":
            eager_options["stream_id"] = "compile-smoke-eager"
        eager_prepared = hook.prepare(payload, eager_options)
        eager_batch = hook.collate([eager_prepared])
        with torch.inference_mode():
            eager_output = hook.forward(eager_batch)
        eager_results = hook.split(eager_output, eager_batch)
        repeat_options = dict(eager_options)
        if args.model == "personaplex":
            repeat_options["stream_id"] = "compile-smoke-eager-repeat"
        repeat_prepared = hook.prepare(payload, repeat_options)
        repeat_batch = hook.collate([repeat_prepared])
        with torch.inference_mode():
            repeat_output = hook.forward(repeat_batch)
        repeat_results = hook.split(repeat_output, repeat_batch)
        eager_repeat_comparison = _compare_outputs(eager_results, repeat_results)
    print(
        json.dumps(
            {
                "model": args.model,
                "specs": [spec.name for spec in specs],
                "compiled": compiled,
                "compile_results": [result.__dict__ for result in runner.results],
                "outputs": _summary(results),
                "eager_outputs": _summary(eager_results) if eager_results is not None else None,
                "eager_comparison": (
                    _compare_outputs(eager_results, results)
                    if eager_results is not None
                    else None
                ),
                "eager_repeat_comparison": eager_repeat_comparison,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
