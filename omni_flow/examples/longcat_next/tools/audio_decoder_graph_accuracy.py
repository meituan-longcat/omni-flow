"""Measure eager/CUDA-Graph accuracy at LongCat audio-decoder boundaries."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import torch
import torch.nn.functional as F

from omni_flow.compute_flow.decoder.graph import (
    DecoderGraphBucket,
    StaticDecoderGraphRunner,
)
from omni_flow.compute_flow.utils.modeling import TensorParallelContext
from omni_flow.examples.longcat_next.decoder.audio_tokenizer import (
    LongcatAudioDecoderTokenizer,
    load_longcat_audio_decoder_weights,
)
from omni_flow.examples.longcat_next.encoder.configuration_omni import OmniConfig


def cosine(left: torch.Tensor, right: torch.Tensor) -> float:
    return float(
        F.cosine_similarity(
            left.detach().float().reshape(1, -1),
            right.detach().float().reshape(1, -1),
        ).item()
    )


def report(name: str, eager: torch.Tensor, candidate: torch.Tensor) -> dict:
    delta = eager.detach().float() - candidate.detach().float()
    result = {
        "cosine": cosine(eager, candidate),
        "max_abs": float(delta.abs().max()),
        "mean_abs": float(delta.abs().mean()),
        "shape": list(eager.shape),
    }
    print(
        f"{name}: cosine={result['cosine']:.9f} "
        f"max_abs={result['max_abs']:.7g} "
        f"mean_abs={result['mean_abs']:.7g} "
        f"shape={tuple(eager.shape)}"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model_path")
    parser.add_argument("--frames", type=int, default=25)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="bfloat16")
    parser.add_argument("--capture-mel", action="store_true")
    parser.add_argument("--min-cosine", type=float, default=0.999)
    parser.add_argument("--output")
    args = parser.parse_args()

    device = torch.device(args.device)
    dtype = getattr(torch, args.dtype)
    config_path = f"{args.model_path}/nmm_infer"
    config = OmniConfig.from_pretrained(config_path)
    model = LongcatAudioDecoderTokenizer(
        config,
        context=TensorParallelContext.from_torch_distributed(),
    )
    started = time.perf_counter()
    load_longcat_audio_decoder_weights(model, args.model_path)
    model.to(device=device, dtype=dtype).eval()
    model_loaded_s = time.perf_counter() - started
    print(f"model_loaded_s={model_loaded_s:.3f}")

    generator = torch.Generator(device=device).manual_seed(1234)
    sizes = config.audio_config.vq_config.codebook_sizes
    columns = [
        torch.randint(size, (args.frames,), generator=generator, device=device)
        for size in sizes
    ]
    codes = torch.stack(columns, dim=-1)
    lengths = torch.tensor([args.frames], dtype=torch.long, device=device)
    runner = StaticDecoderGraphRunner(device, enabled=True, warmup_steps=2)
    comparisons = {}

    bridge = model.audio_bridge_model
    with torch.inference_mode():
        vq_eager = bridge.decode(codes)
        vq_inputs = {"codes": codes}
        vq_forward = lambda values: bridge.decode(values["codes"])
        vq_bucket = DecoderGraphBucket("longcat_next", "vq_decode", 1, args.frames)
        print("vq_capture=", runner.capture(vq_bucket, vq_inputs, vq_forward))
        vq_graph = runner.run(vq_bucket, vq_inputs, vq_forward)
        comparisons["vq_eager_vs_graph"] = report(
            "vq_eager_vs_graph", vq_eager, vq_graph
        )

        decoder = model.audio_decoder
        decoder_inputs = {"embedding": vq_eager, "lengths": lengths}

        def decoder_forward(values):
            output = decoder(values["embedding"], values["lengths"])
            return (
                output.refined_mel,
                output.coarse_mel,
                output.mel_length,
                output.hidden_states_before_dconv2,
                output.output_length_before_dconv2,
            )

        decoder_eager = decoder_forward(decoder_inputs)
        decoder_bucket = DecoderGraphBucket(
            "longcat_next", "mel_decoder", 1, args.frames
        )
        if args.capture_mel:
            mel_attention_length = model._mel_attention_length(vq_eager)
            decoder_inputs = runner.prepare_packed_sequence_inputs(
                decoder_bucket,
                decoder_inputs,
                (mel_attention_length,),
            )
            print(
                "mel_decoder_capture=",
                runner.capture(decoder_bucket, decoder_inputs, decoder_forward),
            )
            decoder_graph = runner.run(decoder_bucket, decoder_inputs, decoder_forward)
            comparisons["refined_mel_eager_vs_graph"] = report(
                "refined_mel_eager_vs_graph", decoder_eager[0], decoder_graph[0]
            )
            comparisons["coarse_mel_eager_vs_graph"] = report(
                "coarse_mel_eager_vs_graph", decoder_eager[1], decoder_graph[1]
            )

        flow = model.audio_flow_matching_decoder
        if flow.config.use_hidden_states_before_dconv2:
            flow_input, flow_length = flow.unpack_hidden_states(
                decoder_eager[3], decoder_eager[4]
            )
        else:
            flow_input = decoder_eager[0]
            flow_length = decoder_eager[2]
        output_frames = int(flow.prenet.compute_output_length(flow_length).max())
        noise = torch.randn(
            (1, flow.in_channels, output_frames),
            generator=generator,
            device=device,
            dtype=flow_input.dtype,
        )
        flow_random_a = flow(flow_input, flow_length).flow_matching_mel
        flow_random_b = flow(flow_input, flow_length).flow_matching_mel
        comparisons["flow_two_random_eager_calls"] = report(
            "flow_two_random_eager_calls", flow_random_a, flow_random_b
        )
        flow_fixed_a = flow(flow_input, flow_length, noise=noise).flow_matching_mel
        flow_fixed_b = flow(flow_input, flow_length, noise=noise).flow_matching_mel
        comparisons["flow_two_fixed_noise_eager_calls"] = report(
            "flow_two_fixed_noise_eager_calls", flow_fixed_a, flow_fixed_b
        )

        flow_inputs = {
            "mel": flow_input,
            "lengths": flow_length,
            "noise": noise,
        }

        def flow_forward(values):
            output = flow(
                values["mel"], values["lengths"], noise=values["noise"]
            )
            return output.flow_matching_mel, output.flow_matching_mel_lengths

        flow_bucket = DecoderGraphBucket(
            "longcat_next", "flow_matching", 1, args.frames
        )
        flow_inputs = runner.prepare_packed_sequence_inputs(
            flow_bucket,
            flow_inputs,
            (output_frames,),
        )
        print("flow_capture=", runner.capture(flow_bucket, flow_inputs, flow_forward))
        flow_graph = runner.run(flow_bucket, flow_inputs, flow_forward)
        comparisons["flow_fixed_noise_eager_vs_graph"] = report(
            "flow_fixed_noise_eager_vs_graph", flow_fixed_a, flow_graph[0]
        )

        eager_full = model.decode(
            codes, lengths, flow_matching_noise=noise
        ).flow_matching_mel
        model.enable_cuda_graph(warmup_steps=2, max_shapes=2)
        graph_full = model.decode(
            codes, lengths, flow_matching_noise=noise
        ).flow_matching_mel
        comparisons["integrated_decoder_eager_vs_graph"] = report(
            "integrated_decoder_eager_vs_graph", eager_full, graph_full
        )

    blocking_names = [
        name
        for name in comparisons
        if name != "flow_two_random_eager_calls"
    ]
    min_cosine = min(comparisons[name]["cosine"] for name in blocking_names)
    payload = {
        "schema_version": "1.0",
        "passed": min_cosine >= args.min_cosine,
        "minimum_required_cosine": args.min_cosine,
        "min_cosine": min_cosine,
        "blocking_comparisons": blocking_names,
        "comparisons": comparisons,
        "model_loaded_s": model_loaded_s,
    }
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    if not payload["passed"]:
        raise SystemExit(
            f"decoder eager/CUDA Graph cosine {min_cosine:.9f} is below "
            f"{args.min_cosine:.9f}"
        )


if __name__ == "__main__":
    main()
