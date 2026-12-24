"""Request-owned streaming StepAudio2 Token2Wav hook for MiniCPM-o 4.5."""

from __future__ import annotations

import importlib
import tempfile
import threading
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from types import MethodType
from typing import Any, Mapping, Sequence

import soundfile as sf
import torch

from omni_flow.compute_flow.decoder.audio_decoder import (
    AudioDecoderBatch,
    AudioDecoderHook,
    AudioDecoderResult,
    CodecChunk,
    register_audio_decoder_hook,
)
from omni_flow.compute_flow.encoder.audio_encoder.audio_io import load_audio
from omni_flow.utils.logging import getLogger


logger = getLogger(__name__)


@dataclass
class _DecoderState:
    prompt_cache: Any
    stream_cache: Any
    hift_cache_dict: Any
    prompt_path: str
    token_buffer: list[int]
    temporary_dir: tempfile.TemporaryDirectory | None = None


@register_audio_decoder_hook("minicpmo_4_5", "minicpmo-4.5")
class MiniCPMO45AudioDecoderHook(AudioDecoderHook):
    model_family = "minicpmo_4_5"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        try:
            from stepaudio2 import Token2wav
            import s3tokenizer
        except ImportError as exc:
            raise ImportError(
                "MiniCPM-o Token2Wav requires the MiniCPM-compatible "
                "stepaudio2-minicpmo package"
            ) from exc

        # torchaudio 2.9 routes load() through TorchCodec, whose binary wheel
        # may be ABI-incompatible with the serving image's PyTorch. Token2Wav
        # only needs a mono float waveform here, so bind its public loader to
        # Omni Flow's SoundFile/soxr path and leave codec/model math unchanged.
        def _load_prompt_audio(path, sr=16000):
            waveform = load_audio(path, sample_rate=int(sr))
            return torch.as_tensor(waveform, dtype=torch.float32)

        s3tokenizer.load_audio = _load_prompt_audio
        token2wav_module = importlib.import_module(Token2wav.__module__)

        def _torchaudio_load_prompt(path, *args, **kwargs):
            del args, kwargs
            waveform = _load_prompt_audio(path, sr=16000)
            return waveform.unsqueeze(0), 16000

        # MiniCPM's Token2Wav reads the same prompt a second time for speaker
        # features. Its explicit backend='soundfile' is ignored by torchaudio
        # 2.9, so adapt that module-local call as well.
        token2wav_module.torchaudio.load = _torchaudio_load_prompt

        self.sample_rate = int(self.config.get("sample_rate", 24000))
        self.prompt_sample_rate = int(self.config.get("prompt_sample_rate", 16000))
        self.max_prompt_seconds = float(self.config.get("max_prompt_seconds", 10.0))
        if self.max_prompt_seconds <= 0:
            raise ValueError("MiniCPM Token2Wav max_prompt_seconds must be positive")
        # MiniCPM-o's official Token2Wav contract decodes 25 committed codec
        # tokens with three tokens of right lookahead.  The first window is
        # left-padded by the same three silence tokens as the reference code.
        self.chunk_size = int(self.config.get("chunk_size", 25))
        self.pre_lookahead = int(self.config.get("pre_lookahead", 3))
        self.silence_token_id = int(self.config.get("silence_token_id", 4218))
        if self.chunk_size <= 0 or self.pre_lookahead < 0:
            raise ValueError("MiniCPM Token2Wav chunk/lookahead settings are invalid")
        self.default_prompt = str(
            self.config.get("prompt_wav")
            or Path(self.model_path) / "assets" / "HT_ref_audio.wav"
        )
        token2wav_path = str(Path(self.model_path) / "assets" / "token2wav")
        from omni_flow.examples.minicpmo_4_5.decoder.token2wav import (
            MiniCPMToken2WavModules,
            load_token2wav_weights,
            prepare_token2wav_modules,
            wrap_token2wav_runtime,
        )

        use_float16 = self.dtype == torch.float16
        n_timesteps = int(self.config.get("n_timesteps", 10))
        modules = self.load_managed_model(
            build_model=lambda: MiniCPMToken2WavModules(token2wav_path),
            load_weights=lambda model: load_token2wav_weights(
                model, token2wav_path
            ),
            postprocess=lambda model: prepare_token2wav_modules(
                model, device=self.device, use_float16=use_float16
            ),
            weight_root=f"{token2wav_path}::minicpmo_token2wav",
            target_device=self.device,
        )
        self.token2wav = wrap_token2wav_runtime(
            modules,
            token2wav_path,
            device=self.device,
            use_float16=use_float16,
            n_timesteps=n_timesteps,
        )
        # Token2wav exposes request caches as mutable attributes on one shared
        # model facade. The role queues initialization on the decoder worker,
        # but direct engine.begin callers can still initialize from another
        # thread. Keep cache swapping atomic for those callers as well.
        self._runtime_lock = threading.RLock()
        self._default_conditioning = None

    async def materialize_context_media(self, context: Mapping[str, Any]) -> Mapping[str, Any]:
        from omni_flow.data_flow.client.media import is_media_uri, read_media_bytes_async
        prepared = dict(context)
        reference = prepared.get("reference_audio")
        source = reference.get("url") if isinstance(reference, Mapping) else reference
        if is_media_uri(source):
            prepared["reference_audio"] = await read_media_bytes_async(source)
        return prepared

    def create_state(self, context: Mapping[str, Any]) -> _DecoderState:
        reference = context.get("reference_audio")
        temp = None
        prompt_path = self.default_prompt
        try:
            if reference is not None:
                temp = tempfile.TemporaryDirectory(prefix="minicpmo45-ref-")
                prompt_path = str(Path(temp.name) / "reference.wav")
                waveform = load_audio(reference, sample_rate=self.prompt_sample_rate)
                max_prompt_samples = round(
                    self.max_prompt_seconds * self.prompt_sample_rate
                )
                if len(waveform) > max_prompt_samples:
                    logger.warning(
                        "MiniCPM reference audio is %.2fs; trimming to %.2fs for "
                        "Token2Wav's fixed prompt cache",
                        len(waveform) / self.prompt_sample_rate,
                        self.max_prompt_seconds,
                    )
                    waveform = waveform[:max_prompt_samples]
                sf.write(
                    prompt_path,
                    torch.as_tensor(waveform).cpu().numpy(),
                    self.prompt_sample_rate,
                )
            prompt_cache, stream_cache, hift_cache = self._initial_conditioning(
                prompt_path, use_default=reference is None,
            )
        except BaseException:
            if temp is not None:
                temp.cleanup()
            raise
        return _DecoderState(
            prompt_cache=prompt_cache,
            stream_cache=stream_cache,
            hift_cache_dict=hift_cache,
            prompt_path=prompt_path,
            token_buffer=[self.silence_token_id] * self.pre_lookahead,
            temporary_dir=temp,
        )

    @staticmethod
    def _clone_conditioning(conditioning):
        prompt, stream, hift = conditioning
        return (
            tuple(value.detach().clone() for value in prompt),
            {name: value.detach().clone() for name, value in stream.items()},
            {name: value.detach().clone() for name, value in hift.items()},
        )

    def _initial_conditioning(self, prompt_path, *, use_default):
        with self._runtime_lock:
            if use_default and self._default_conditioning is not None:
                return self._clone_conditioning(self._default_conditioning)
            previous_stream = getattr(self.token2wav, "stream_cache", None)
            previous_hift = getattr(self.token2wav, "hift_cache_dict", None)
            previous_prompt = getattr(self.token2wav, "cache", None)
            try:
                stream_cache, hift_cache = self.token2wav.set_stream_cache(prompt_path)
                # The vendor's estimator caches alias its shared scratch
                # buffers. Snapshot them before another stream initializes.
                conditioning = self._clone_conditioning(
                    (self.token2wav.cache, stream_cache, hift_cache)
                )
                if use_default:
                    # The configured reference and model rand_noise are fixed.
                    # Retain only this initial speaker conditioning, with no
                    # generated audio/history. Every request gets private copies.
                    self._default_conditioning = conditioning
                    return self._clone_conditioning(conditioning)
                return conditioning
            finally:
                self.token2wav.cache = previous_prompt
                self.token2wav.stream_cache = previous_stream
                self.token2wav.hift_cache_dict = previous_hift

    def batch_key(self, chunk: CodecChunk, state: _DecoderState):
        plan, _ = self._window_plan(state, chunk)
        return (
            self.model_family,
            str(self.dtype),
            tuple((len(tokens), last) for tokens, last in plan),
            self._cache_signature(state.stream_cache),
            self._cache_signature(state.hift_cache_dict),
            tuple(
                tuple(value.shape)
                for value in state.prompt_cache
                if hasattr(value, "shape")
            ),
        )

    def _window_plan(
        self, state: _DecoderState, chunk: CodecChunk
    ) -> tuple[list[tuple[list[int], bool]], list[int]]:
        incoming = torch.as_tensor(chunk.codes, dtype=torch.long).reshape(-1).tolist()
        buffered = [*state.token_buffer, *incoming]
        plan: list[tuple[list[int], bool]] = []
        window_size = self.chunk_size + self.pre_lookahead
        while len(buffered) >= window_size:
            plan.append((buffered[:window_size], False))
            del buffered[: self.chunk_size]
        if chunk.is_final and buffered:
            plan.append((list(buffered), True))
            buffered.clear()
        return plan, buffered

    @staticmethod
    def _cache_signature(cache: Any):
        if not isinstance(cache, Mapping):
            return type(cache).__name__
        return tuple(
            (name, tuple(value.shape), str(value.dtype))
            for name, value in sorted(cache.items())
            if isinstance(value, torch.Tensor)
        )

    def collate(
        self, chunks: Sequence[CodecChunk], states: Sequence[_DecoderState]
    ) -> AudioDecoderBatch:
        lengths = torch.tensor(
            [torch.as_tensor(chunk.codes).numel() for chunk in chunks]
        )
        plans_and_remainders = [
            self._window_plan(state, chunk)
            for state, chunk in zip(states, chunks)
        ]
        return AudioDecoderBatch(
            tensors={"lengths": lengths.to(self.device)},
            size=len(chunks),
            metadata={
                "chunks": list(chunks),
                "states": list(states),
                "plans": [value[0] for value in plans_and_remainders],
                "remainders": [value[1] for value in plans_and_remainders],
            },
        )

    def decode_batch(self, batch: AudioDecoderBatch) -> list[torch.Tensor]:
        with self._runtime_lock:
            states = batch.metadata["states"]
            if "plans" not in batch.metadata:
                planned = [
                    self._window_plan(state, chunk)
                    for state, chunk in zip(states, batch.metadata["chunks"])
                ]
                batch.metadata["plans"] = [value[0] for value in planned]
                batch.metadata["remainders"] = [value[1] for value in planned]
            plans = batch.metadata["plans"]
            outputs: list[list[torch.Tensor]] = [[] for _ in states]
            if plans and plans[0]:
                for step in range(len(plans[0])):
                    windows = [plan[step][0] for plan in plans]
                    last_chunk = bool(plans[0][step][1])
                    pcm_rows = self._decode_window_batch(
                        windows, states, last_chunk=last_chunk
                    )
                    for request_index, pcm in enumerate(pcm_rows):
                        outputs[request_index].append(pcm)
            for state, remainder in zip(states, batch.metadata["remainders"]):
                state.token_buffer = list(remainder)
            return [
                torch.cat(parts) if parts else torch.empty(0, dtype=torch.float32)
                for parts in outputs
            ]

    @staticmethod
    def _merge_stream_caches(caches: Sequence[Mapping[str, torch.Tensor]]):
        return {
            "conformer_cnn_cache": torch.cat(
                [cache["conformer_cnn_cache"] for cache in caches], dim=0
            ),
            "conformer_att_cache": torch.cat(
                [cache["conformer_att_cache"] for cache in caches], dim=1
            ),
            # Estimator rows are CFG ordered: all conditional rows followed by
            # all unconditional rows, rather than request-interleaved pairs.
            "estimator_cnn_cache": torch.cat(
                [cache["estimator_cnn_cache"][:, :, :1] for cache in caches]
                + [cache["estimator_cnn_cache"][:, :, 1:] for cache in caches],
                dim=2,
            ),
            "estimator_att_cache": torch.cat(
                [cache["estimator_att_cache"][:, :, :1] for cache in caches]
                + [cache["estimator_att_cache"][:, :, 1:] for cache in caches],
                dim=2,
            ),
        }

    @staticmethod
    def _split_stream_cache(cache: Mapping[str, torch.Tensor], batch_size: int):
        outputs = []
        for index in range(batch_size):
            outputs.append(
                {
                    "conformer_cnn_cache": cache["conformer_cnn_cache"][
                        index : index + 1
                    ].clone(),
                    "conformer_att_cache": cache["conformer_att_cache"][
                        :, index : index + 1
                    ].clone(),
                    "estimator_cnn_cache": torch.cat(
                        [
                            cache["estimator_cnn_cache"][:, :, index : index + 1],
                            cache["estimator_cnn_cache"][
                                :, :, batch_size + index : batch_size + index + 1
                            ],
                        ],
                        dim=2,
                    ),
                    "estimator_att_cache": torch.cat(
                        [
                            cache["estimator_att_cache"][:, :, index : index + 1],
                            cache["estimator_att_cache"][
                                :, :, batch_size + index : batch_size + index + 1
                            ],
                        ],
                        dim=2,
                    ),
                }
            )
        return outputs

    @contextmanager
    def _batch_flow_buffers(self, batch_size: int):
        """Resize third-party B=1 scratch buffers for one real model batch."""

        decoder = self.token2wav.flow.decoder
        estimator = decoder.estimator
        saved = {
            "noise": decoder.rand_noise,
            "solve": decoder.solve_euler_chunk,
            "cfm_cnn": decoder.cnn_cache_buffer,
            "cfm_att": decoder.att_cache_buffer,
            "dit_cnn": estimator.cnn_cache_buffer,
            "dit_att": estimator.att_cache_buffer,
        }
        try:
            def solve_euler_chunk(
                owner,
                x,
                t_span,
                mu,
                spks,
                cond,
                cnn_cache=None,
                att_cache=None,
            ):
                """Batch-correct form of StepAudio2's B=1 Euler loop."""

                del owner
                timestep = t_span[0].expand(x.shape[0]).clone()
                dt = t_span[1] - t_span[0]
                if cnn_cache is None:
                    cnn_cache = [None for _ in range(len(t_span) - 1)]
                if att_cache is None:
                    att_cache = [None for _ in range(len(t_span) - 1)]
                previous_length = (
                    int(att_cache.shape[4])
                    if isinstance(att_cache, torch.Tensor)
                    else 0
                )
                # Every returned element is overwritten below. Size scratch
                # for this window and its actual Euler steps, not the vendor's
                # B=1, 16-step, 1000-frame capacity; no zero-fill is needed.
                end = previous_length + x.shape[2]
                steps = len(t_span) - 1
                for buffer_owner, name, key, batch_axis in (
                    (decoder, "cnn_cache_buffer", "cfm_cnn", 2),
                    (decoder, "att_cache_buffer", "cfm_att", 2),
                    (estimator, "cnn_cache_buffer", "dit_cnn", 1),
                    (estimator, "att_cache_buffer", "dit_att", 1),
                ):
                    shape = list(saved[key].shape)
                    shape[batch_axis] = 2 * batch_size
                    if buffer_owner is decoder:
                        shape[0] = steps
                    if name == "att_cache_buffer":
                        shape[-2] = end
                    setattr(buffer_owner, name, saved[key].new_empty(shape))
                mu_cfg = torch.cat([mu, torch.zeros_like(mu)], dim=0)
                spks_cfg = torch.cat([spks, torch.zeros_like(spks)], dim=0)
                cond_cfg = torch.cat([cond, torch.zeros_like(cond)], dim=0)
                for step in range(1, len(t_span)):
                    derivative, next_cnn, next_att = estimator.forward_chunk(
                        x=x.repeat(2, 1, 1),
                        mu=mu_cfg,
                        t=timestep.repeat(2),
                        spks=spks_cfg,
                        cond=cond_cfg,
                        cnn_cache=cnn_cache[step - 1],
                        att_cache=att_cache[step - 1],
                    )
                    conditional, unconditional = derivative.chunk(2, dim=0)
                    derivative = (
                        (1.0 + decoder.inference_cfg_rate) * conditional
                        - decoder.inference_cfg_rate * unconditional
                    )
                    x = x + dt * derivative
                    timestep = timestep + dt
                    if step < len(t_span) - 1:
                        dt = t_span[step + 1] - timestep[0]
                    decoder.cnn_cache_buffer[step - 1].copy_(next_cnn)
                    decoder.att_cache_buffer[step - 1, ..., :end, :].copy_(
                        next_att
                    )
                return (
                    x,
                    decoder.cnn_cache_buffer,
                    decoder.att_cache_buffer[..., : previous_length + x.shape[2], :],
                )

            decoder.solve_euler_chunk = MethodType(solve_euler_chunk, decoder)
            decoder.rand_noise = saved["noise"].expand(batch_size, -1, -1)
            yield
        finally:
            decoder.solve_euler_chunk = saved["solve"]
            decoder.rand_noise = saved["noise"]
            decoder.cnn_cache_buffer = saved["cfm_cnn"]
            decoder.att_cache_buffer = saved["cfm_att"]
            estimator.cnn_cache_buffer = saved["dit_cnn"]
            estimator.att_cache_buffer = saved["dit_att"]

    def _decode_window_batch(
        self,
        windows: Sequence[Sequence[int]],
        states: Sequence[_DecoderState],
        *,
        last_chunk: bool,
    ) -> list[torch.Tensor]:
        if not hasattr(self.token2wav, "flow"):
            if len(states) != 1:
                raise RuntimeError("legacy Token2Wav test facade cannot batch")
            return [self._legacy_decode_window(windows[0], states[0], last_chunk)]

        runtime = self.token2wav
        batch_size = len(states)
        tokens = torch.tensor(windows, dtype=torch.int32, device=self.device)
        prompts = [state.prompt_cache for state in states]
        speaker = torch.cat([prompt[2] for prompt in prompts], dim=0)
        stream_cache = self._merge_stream_caches(
            [state.stream_cache for state in states]
        )
        autocast_dtype = torch.float16 if runtime.float16 else torch.float32
        amp_context = (
            torch.amp.autocast(self.device.type, dtype=autocast_dtype)
            if autocast_dtype != torch.float32
            else nullcontext()
        )
        with self._batch_flow_buffers(batch_size), amp_context:
            chunk_mel, new_stream_cache = runtime.flow.inference_chunk(
                token=tokens,
                spk=speaker,
                cache=stream_cache,
                last_chunk=last_chunk,
                n_timesteps=runtime.n_timesteps,
            )

        prompt_frames = int(prompts[0][3].shape[1])
        if new_stream_cache["estimator_att_cache"].shape[4] > prompt_frames + 100:
            new_stream_cache["estimator_att_cache"] = torch.cat(
                [
                    new_stream_cache["estimator_att_cache"][..., :prompt_frames, :],
                    new_stream_cache["estimator_att_cache"][..., -100:, :],
                ],
                dim=4,
            )
        if new_stream_cache["conformer_att_cache"].shape[3] > prompt_frames + 100:
            new_stream_cache["conformer_att_cache"] = torch.cat(
                [
                    new_stream_cache["conformer_att_cache"][:, :, :, :prompt_frames],
                    new_stream_cache["conformer_att_cache"][:, :, :, -100:],
                ],
                dim=3,
            )

        hift = {
            name: torch.cat([state.hift_cache_dict[name] for state in states], dim=0)
            for name in ("mel", "source", "speech")
        }
        mel = torch.cat([hift["mel"], chunk_mel], dim=2)
        speech, source = runtime.hift(mel, hift["source"])
        if hift["speech"].shape[-1] > 0:
            from stepaudio2.token2wav import fade_in_out

            speech = fade_in_out(speech, hift["speech"], runtime.speech_window)
        next_hift = {
            "mel": mel[..., -runtime.mel_cache_len :].detach(),
            "source": source[..., -runtime.source_cache_len :].detach(),
            "speech": speech[..., -runtime.source_cache_len :].detach(),
        }
        published = speech if last_chunk else speech[:, : -runtime.source_cache_len]

        split_stream = self._split_stream_cache(new_stream_cache, batch_size)
        for index, state in enumerate(states):
            state.stream_cache = split_stream[index]
            state.hift_cache_dict = {
                name: value[index : index + 1].clone()
                for name, value in next_hift.items()
            }
        # One device-to-host transfer for the batch; request-owned GPU caches
        # above still take independent snapshots before the next decode.
        published = published.detach().float().cpu()
        return [published[index].reshape(-1) for index in range(batch_size)]

    def _legacy_decode_window(
        self, tokens: Sequence[int], state: _DecoderState, last_chunk: bool
    ) -> torch.Tensor:
        previous_stream = getattr(self.token2wav, "stream_cache", None)
        previous_hift = getattr(self.token2wav, "hift_cache_dict", None)
        previous_prompt = getattr(self.token2wav, "cache", None)
        try:
            self.token2wav.cache = state.prompt_cache
            self.token2wav.stream_cache = state.stream_cache
            self.token2wav.hift_cache_dict = state.hift_cache_dict
            pcm = self.token2wav.stream(
                tokens, None, last_chunk=last_chunk, return_waveform=True
            )
            state.prompt_cache = self.token2wav.cache
            state.stream_cache = self.token2wav.stream_cache
            state.hift_cache_dict = self.token2wav.hift_cache_dict
        finally:
            self.token2wav.cache = previous_prompt
            self.token2wav.stream_cache = previous_stream
            self.token2wav.hift_cache_dict = previous_hift
        return torch.as_tensor(pcm).detach().float().cpu().reshape(-1)

    def split(
        self, output: list[torch.Tensor], batch: AudioDecoderBatch
    ) -> list[AudioDecoderResult]:
        return [
            AudioDecoderResult(
                pcm=pcm,
                sample_rate=self.sample_rate,
                metadata={
                    "codec_frames": int(batch.tensors["lengths"][index]),
                    **dict(batch.metadata["chunks"][index].metadata),
                },
            )
            for index, pcm in enumerate(output)
        ]

    def abort(self, state: _DecoderState) -> None:
        if state.temporary_dir is not None:
            state.temporary_dir.cleanup()

    def finalize(self, state: _DecoderState) -> AudioDecoderResult | None:
        if state.temporary_dir is not None:
            state.temporary_dir.cleanup()
            state.temporary_dir = None
        return None


__all__ = ["MiniCPMO45AudioDecoderHook"]
