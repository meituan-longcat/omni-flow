"""Decoder-only LongCat audio tokenizer and checkpoint mapping."""

from __future__ import annotations

import torch

from omni_flow.compute_flow.decoder.graph import (
    DecoderGraphBucket,
    StaticDecoderGraphRunner,
)
from omni_flow.compute_flow.utils.modeling import (
    TensorParallelContext,
    load_parameter,
    load_parameter_part,
    load_safetensor_state_dict,
)
from omni_flow.examples.longcat_next.encoder.audio_modeling_omni import (
    LongcatAudioTokenizer,
    OmniAudioDecoderOutput,
    OmniAudioFlowMatchingDecoderOutput,
)


class LongcatAudioDecoderTokenizer(LongcatAudioTokenizer):
    """VQ decode bridge and mel decoders without the Whisper audio encoder."""

    def __init__(self, config, *, context: TensorParallelContext | None = None):
        super().__init__(config, context=context, decoder_only=True)
        self._decoder_graph_runner = None
        self._decoder_graph_lengths: set[int] = set()
        self._decoder_graph_max_shapes = 0

    def enable_cuda_graph(self, *, warmup_steps: int = 2, max_shapes: int = 4) -> None:
        """Enable exact-length graphs for the deterministic decoder regions."""

        device = next(self.parameters()).device
        self._decoder_graph_runner = StaticDecoderGraphRunner(
            device,
            enabled=device.type == "cuda",
            warmup_steps=warmup_steps,
        )
        self._decoder_graph_max_shapes = max(1, int(max_shapes))

    def _run_graph(
        self,
        task,
        length,
        tensors,
        forward,
        *,
        packed_sequence_lengths=None,
    ):
        runner = self._decoder_graph_runner
        if runner is None:
            return forward(tensors)
        bucket = DecoderGraphBucket(
            family="longcat_next",
            task=task,
            batch_size=1,
            variant=int(length),
        )
        if not runner.is_captured(bucket):
            if (
                length not in self._decoder_graph_lengths
                and len(self._decoder_graph_lengths) >= self._decoder_graph_max_shapes
            ):
                return forward(tensors)
        if packed_sequence_lengths is not None:
            tensors = runner.prepare_packed_sequence_inputs(
                bucket,
                tensors,
                packed_sequence_lengths,
            )
        if not runner.is_captured(bucket):
            if not runner.capture(bucket, tensors, forward):
                return forward(tensors)
        return runner.run(bucket, tensors, forward)

    def _mel_attention_length(self, embedding: torch.Tensor) -> int:
        """Return the static token count produced by the first deconvolution."""

        conv = self.audio_decoder.dconv1.conv
        input_length = int(embedding.shape[-2])
        output_length = (
            (input_length - 1) * conv.stride[0]
            - 2 * conv.padding[0]
            + conv.dilation[0] * (conv.kernel_size[0] - 1)
            + conv.output_padding[0]
            + 1
        )
        return output_length - max(0, conv.kernel_size[0] - conv.stride[0])

    @torch.no_grad()
    def decode(self, audio_code_ids, bridge_length=None, flow_matching_noise=None):
        runner = self._decoder_graph_runner
        if (
            runner is None
            or audio_code_ids.ndim != 2
            or (
                bridge_length is not None
                and torch.as_tensor(bridge_length).numel() != 1
            )
        ):
            return super().decode(
                audio_code_ids,
                bridge_length,
                flow_matching_noise=flow_matching_noise,
            )
        token_length = int(audio_code_ids.shape[0])
        if bridge_length is None:
            bridge_length = torch.tensor(
                [token_length], device=audio_code_ids.device, dtype=torch.long
            )

        bridge_inputs = {"codes": audio_code_ids}
        audio_emb = self._run_graph(
            "vq_decode",
            token_length,
            bridge_inputs,
            lambda values: self.audio_bridge_model.decode(values["codes"]),
        )

        decoder_inputs = {"embedding": audio_emb, "lengths": bridge_length}

        def decoder_forward(values):
            output = self.audio_decoder(values["embedding"], values["lengths"])
            return (
                output.refined_mel,
                output.coarse_mel,
                output.mel_length,
                output.hidden_states_before_dconv2,
                output.output_length_before_dconv2,
            )

        mel_attention_length = self._mel_attention_length(audio_emb)
        decoded = self._run_graph(
            "mel_decoder",
            token_length,
            decoder_inputs,
            decoder_forward,
            packed_sequence_lengths=(mel_attention_length,),
        )
        flow = getattr(self, "audio_flow_matching_decoder", None)
        if flow is None:
            return OmniAudioDecoderOutput(
                refined_mel=decoded[0],
                coarse_mel=decoded[1],
                mel_length=decoded[2],
                hidden_states_before_dconv2=decoded[3],
                output_length_before_dconv2=decoded[4],
            )
        if flow.config.use_hidden_states_before_dconv2:
            flow_input, flow_length = flow.unpack_hidden_states(decoded[3], decoded[4])
        else:
            flow_input, flow_length = decoded[0], decoded[2]
        output_frames = round(
            flow_input.shape[1] * flow.prenet.target_mel_length_scale_ratio
        )
        noise = flow_matching_noise
        if noise is None:
            noise = torch.randn(
                (1, flow.in_channels, output_frames),
                device=flow_input.device,
                dtype=flow_input.dtype,
            )
        flow_inputs = {"mel": flow_input, "lengths": flow_length, "noise": noise}

        def flow_forward(values):
            output = flow(
                values["mel"], values["lengths"], noise=values["noise"]
            )
            return output.flow_matching_mel, output.flow_matching_mel_lengths

        flow_output = self._run_graph(
            "flow_matching",
            token_length,
            flow_inputs,
            flow_forward,
            packed_sequence_lengths=(output_frames,),
        )
        self._decoder_graph_lengths.add(token_length)
        return OmniAudioFlowMatchingDecoderOutput(
            flow_matching_mel=flow_output[0],
            flow_matching_mel_lengths=flow_output[1],
        )


def load_longcat_audio_decoder_weights(model, checkpoint: str) -> None:
    state = load_safetensor_state_dict(
        checkpoint, prefix="model.audio_tokenizer."
    )
    targets = dict(model.named_parameters(remove_duplicate=False))
    buffers = dict(model.named_buffers(remove_duplicate=False))
    loaded: set[str] = set()
    packed: dict[str, set[int]] = {}
    ignored_encoder_prefixes = (
        "audio_model.",
        "audio_bridge_model.gate_proj.",
        "audio_bridge_model.up_proj.",
        "audio_bridge_model.down_proj.",
        "audio_bridge_model.layer_norm.",
    )

    for source_name, value in state.items():
        name = source_name
        part = None
        for source, index in (("q_proj", 0), ("k_proj", 1), ("v_proj", 2)):
            marker = f".self_attn.{source}."
            if marker in name:
                name = name.replace(marker, ".self_attn.qkv.")
                part = index
                break
        name = name.replace(".self_attn.out_proj.", ".self_attn.proj.")
        target = targets.get(name)
        if target is None:
            buffer = buffers.get(name)
            if buffer is not None:
                if tuple(buffer.shape) != tuple(value.shape):
                    raise ValueError(
                        f"LongCat audio buffer shape mismatch for {name}: "
                        f"{tuple(value.shape)} != {tuple(buffer.shape)}"
                    )
                buffer.copy_(value.to(device=buffer.device, dtype=buffer.dtype))
                continue
            if source_name.startswith(ignored_encoder_prefixes):
                continue
            raise KeyError(f"unexpected LongCat decoder weight {source_name!r}")
        if part is None:
            load_parameter(target, value)
            loaded.add(name)
        else:
            load_parameter_part(target, value, part_index=part)
            pieces = packed.setdefault(name, set())
            pieces.add(part)
            required = {0, 2} if name.endswith("qkv.bias") else {0, 1, 2}
            if pieces == required:
                loaded.add(name)

    missing = sorted(set(targets) - loaded)
    if missing:
        raise KeyError(f"LongCat audio decoder is missing weights: {missing}")


__all__ = [
    "LongcatAudioDecoderTokenizer",
    "load_longcat_audio_decoder_weights",
]
