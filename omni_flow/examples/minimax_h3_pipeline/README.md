# MiniMax H3 diffusion V2 example

This example is the sole owner of MiniMax-H3-specific code. The generic
contracts, scheduler, Program compiler, GlobalParameter/page-KV integration
and execution ABI remain under `omni_flow/compute_flow/diffusion`; that
package contains no H3 model, checkpoint or pipeline implementation.

`graph_generate.py` follows the same boundary as the BAGEL graph:

```text
parse request
  -> context owner (Qwen encode + optional keyframe VAE)
  -> diffusion.generate (packed joint video/audio Program)
  -> context owner (video VAE + audio VAE decode)
  -> A/V mux
  -> terminal response
```

The deployment graph keeps OmniFlow `Role` stages for placement and lifecycle.
Inside the diffusion Role there are no mutable model `PipelineStage` objects;
the algorithm is declared by an immutable diffusion V2 Program and mutable
latents/schedule/abort state remain request-local.
The default profile places the context owner and a TP=1 DiT on separate GPUs;
the TP=2 profile co-locates the context owner on TP rank 0 and reserves both
GPUs as one diffusion placement bundle. Qwen and both VAEs are loaded once in
the context process.

## Executable FL2VA and Ref2VA partitions

- T2VA and first/last-frame FL2VA HTTP request normalization;
- real Qwen3-VL layer-50 condition encoding;
- real keyframe VideoVAE encode;
- exact modular-checkpoint inventory and TP schema audit;
- native packed joint 33B DiT leaf with exact checkpoint parameter names;
- real two-rank tensor parallel attention/MLP/AdaLN execution with rank-local
  MemoryManager weight pages and abort-safe collectives;
- shard-streamed mixed BF16/F32 loading through the existing MemoryManager
  shared-weight entry point;
- video/audio token transforms and dual Euler schedule;
- request-scoped abort at denoise safe points and bounded forward admission;
- real VideoVAE and AudioVAE decode, channel/layout normalization, and MP4 mux;
- ordered Ref2VA image/video/audio inputs, PyAV 24-fps/32-kHz normalization,
  heterogeneous VAE anchors, Qwen timestamped video presentation, and the
  separate Ref2VA DiT;
- bounded, content-addressed Ref2VA condition caching with serialized Qwen/VAE
  ownership, byte/entry LRU limits, and cache telemetry;
- request-local reuse of invariant text refinement, rotary tensors, and pinned
  media projections across denoise steps;
- padding-free variable-layout continuous step batching with stable row order,
  document-isolated text/joint attention, independent request RNG/solver state,
  and current-token/batch-wait budgets in local and distributed deployments;
- selectable packed attention (`sdpa`, `flashinfer`, `triton`, or `auto`),
  regional `torch.compile`, bounded exact-shape CUDA Graph capture, TP, SP, and
  orthogonal TP×SP process groups;
- final-weight INT8/FP8 weight-only or dynamic-activation quantization for
  ordinary and TP linear shards, including MemoryManager sharing of packed
  data/scale/zero-point leaves without retaining the dense owner copy, plus
  module/layer CPU offload with resident-layer,
  pinned-memory, prefetch-depth and stream/event overlap controls;
- generalized semantic-chunk sessions; H3 uses prior clean latent video/audio
  anchors as causal carry while each new chunk remains bidirectional internally;
- opt-in independent CUDA streams for video/audio VAE decode;
- optional request-local DBCache-style Cache-DiT with warmup, threshold,
  consecutive-skip cap, forced refresh, final-step full compute, and telemetry;
- a graph that passes OmniFlow parsing and static compilation.

The supplied checkpoint has a separate Ref2VA DiT. Deployments select one
partition at startup; the two 33B DiTs are never confused or silently
co-resident. Ref2VA reference rows are immutable while target video/audio rows
follow independent schedules. TP=2, SP=2 and TP=2×SP=2 are available. H3 is
CFG-distilled and has no MoE, so CFG parallel and EP are not applicable to this
checkpoint; those remain public execution-domain capabilities for models that
declare branches or experts.
See [PERFORMANCE.md](PERFORMANCE.md) for measured results and unmeasured gates.

Start the two-GPU graph and submit T2VA:

```bash
omni_flow/examples/minimax_h3_pipeline/start.sh
omni_flow/examples/minimax_h3_pipeline/request.py \
  --prompt "A red panda plays a tiny piano."
```

The client uses the OpenAI Chat Completions endpoint and carries task-specific
model input through extension fields for the `generate_video` graph. Use `--output-path` to
give an integration run a stable artifact name.

For FL2VA, pass one first-frame image or a first/last pair. The target geometry
is explicit and must match the keyframe preprocessing geometry:

```bash
omni_flow/examples/minimax_h3_pipeline/request.py --task fl2va \
  --image first.png --image last.png --height 768 --width 1344 \
  --prompt "The scene comes alive with synchronized sound."
```

Start the Ref2VA partition and pass ordered references. Standalone audio may
be included only when an image or video reference is also present:

```bash
OMNI_FLOW_H3_VARIANT=ref2va \
  omni_flow/examples/minimax_h3_pipeline/start.sh
omni_flow/examples/minimax_h3_pipeline/request.py --task ref2va \
  --reference image=portrait.png \
  --reference audio=voice.wav \
  --height 768 --width 1344 \
  --prompt "The subject speaks naturally with synchronized sound."
```

To run the real two-rank DiT instead of the default single-rank reference:

```bash
OMNI_FLOW_H3_VARIANT=ref2va OMNI_FLOW_H3_TP_SIZE=2 \
  omni_flow/examples/minimax_h3_pipeline/start.sh
```

The launcher selects the two-GPU placement and TP config together and rejects
unsupported sizes at startup. Each rank loads only its checkpoint shard through
MemoryManager; rank 0 returns the completed latent to the graph.

Opt-in profiles exercise the new performance paths while the validated
default remains conservative. They are selected through explicit launcher
overrides:

```bash
# Local compatible-request step batching + auto attention + regional compile.
OMNI_FLOW_H3_VARIANT=ref2va \
OMNI_FLOW_H3_CONFIG_PATH=omni_flow/examples/minimax_h3_pipeline/config_ref2va_optimized.yaml \
  omni_flow/examples/minimax_h3_pipeline/start.sh

# Replicated-weight SP=2, using the same two-GPU placement as TP=2.
OMNI_FLOW_H3_VARIANT=ref2va \
OMNI_FLOW_H3_CONFIG_PATH=omni_flow/examples/minimax_h3_pipeline/config_ref2va_sp2.yaml \
OMNI_FLOW_H3_RESOURCE_PATH=omni_flow/examples/minimax_h3_pipeline/resource_tp2.yaml \
  omni_flow/examples/minimax_h3_pipeline/start.sh

# Orthogonal TP=2 x SP=2 with distributed variable-layout step batching.
OMNI_FLOW_H3_VARIANT=ref2va \
OMNI_FLOW_H3_CONFIG_PATH=omni_flow/examples/minimax_h3_pipeline/config_ref2va_tp2_sp2.yaml \
OMNI_FLOW_H3_RESOURCE_PATH=omni_flow/examples/minimax_h3_pipeline/resource_tp2_sp2.yaml \
  omni_flow/examples/minimax_h3_pipeline/start.sh

# Exact-shape bounded CUDA Graph buckets.
OMNI_FLOW_H3_VARIANT=ref2va \
OMNI_FLOW_H3_CONFIG_PATH=omni_flow/examples/minimax_h3_pipeline/config_ref2va_cuda_graph.yaml \
  omni_flow/examples/minimax_h3_pipeline/start.sh

# INT8 weight-only plus layer CPU offload (shared owner intentionally disabled).
OMNI_FLOW_H3_VARIANT=ref2va \
OMNI_FLOW_H3_CONFIG_PATH=omni_flow/examples/minimax_h3_pipeline/config_ref2va_int8_offload.yaml \
  omni_flow/examples/minimax_h3_pipeline/start.sh

# INT8 packed leaves owned and shared by MemoryManager (FP8 config also supplied).
OMNI_FLOW_H3_VARIANT=ref2va \
OMNI_FLOW_H3_CONFIG_PATH=omni_flow/examples/minimax_h3_pipeline/config_ref2va_int8_shared.yaml \
  omni_flow/examples/minimax_h3_pipeline/start.sh
```

Use `config_ref2va_fp8_shared.yaml` for the equivalent FP8 profile. Quantized
shared profiles intentionally disable offload; shared offload still requires a
MemoryManager residency lease.

Quality validation requires 50 sigma points (49 denoise forwards). Runs using
`--steps 2 --allow-low-step-smoke` deliberately execute only one forward and
normally decode as noisy video and audio; those artifacts validate plumbing
only and must not be used to judge BF16, INT8 or FP8 generation quality.

SP has two physical implementations. The default `ulysses` path exchanges head
shards with sequence shards by all-to-all; `ring` streams K/V blocks through an
online-softmax reduction and is opt-in via `sequence_parallel_mode: ring`.
`all_gather` remains available as the numerical reference. Residual and MLP
tensors remain replicated, so SP targets long-sequence attention workspace,
not weight memory. TP shards model weights and is therefore the preferred H3
two-GPU throughput profile. TP and SP form orthogonal axes and can be enabled
together; the product determines the distributed world size. Ulysses also
requires the TP-local attention-head count to be divisible by the SP size; an
incompatible custom/test architecture is rejected instead of silently falling
back to another implementation.

H3 semantic chunks use the public chunk session and graph stream. Each chunk is
bidirectional internally; a committed clean latent is a causal anchor for the
next chunk. The graph decodes and muxes each committed chunk immediately:

```bash
omni_flow/examples/minimax_h3_pipeline/request.py --task t2va \
  --duration 8 --max-chunks 2 --height 256 --width 448 \
  --prompt-file omni_flow/examples/minimax_h3_pipeline/prompts/t2va_stream_timed_speech.txt
```

The response paths end in `.chunk-0000.mp4`, `.chunk-0001.mp4`, and so on.
An explicit `--output-path` is treated as the base name. Each H3 chunk must be
at least four seconds because that is the checkpoint's supported temporal
window, not a scheduler restriction.

For T2VA/FL2VA, the released checkpoint carries only the final clean video
plane into the next chunk; each chunk's audio is generated independently.
Responses therefore report `semantic_chunk_causal_modalities=["video"]` and
must not be interpreted as causal audio continuity. Ref2VA reports
`["video","audio"]` because its typed reference block carries both clean
latents. Dialogue prompts should prescribe a start, end, and normal delivery
pace; a weak phrase such as “says hello naturally” can be stretched by the
model even when the AudioVAE and mux timebases are correct.

`start.sh` keeps remote graph consumers alive for up to 1800 seconds while the
next chunk is denoising. This matches the distributed H3 request timeout and
prevents a valid 50-step chunk from crossing the control-flow default idle
window. Override it with `OMNI_FLOW_H3_REMOTE_CONTEXT_IDLE_TTL_SEC` only when
the deployment has a stricter request deadline.

`--reference video=clip.mp4` retains input provenance and, when available,
uses the video's embedded audio as the paired reference anchor. Execution
canonicalizes conditions to image, video, then standalone-audio order, while
an embedded video track is labelled immediately before its video. Convenience
`--image`, `--video`, and `--audio` flags are also available when interleaving
does not matter. Each timed reference must be 2–15 seconds; aggregate video
duration and aggregate audio duration are each capped at 15 seconds after
decoding. Image inputs accept JPG/JPEG/PNG/WEBP/HEIC/HEIF up to 30 MiB, video
accepts MP4/MOV up to 50 MiB, and standalone audio accepts WAV/MP3 up to
15 MiB. Local descriptors are rejected by the parser before any model work;
remote bodies are additionally bounded while downloading.

`max_total_tokens` is the per-request count of physical current/extend rows,
including H3 text and reference rows but excluding immutable cached history.
`max_batch_total_tokens` is the primary cross-request packing budget;
`max_model_batch_rows` is an independent physical-row cap and `batch_wait_ms`
is a bounded coalescing delay. The parser rejects a target whose generated rows
alone cannot fit; the context owner repeats exact admission after conditioning,
and the DiT Role verifies it after graph transport. H3 has no prefix KV today,
so its causal chunk carry is a typed clean-latent anchor rather than page KV.
Semantic streaming charges only that chunk's extend rows; committed history is
visible to attention but is never charged again as current work.

Local and distributed step batching combine requests with the same task even
when their sigma step or packed layout differs. Per-token timesteps preserve
each solver state, rows are concatenated without padding, document lengths
isolate attention, and outputs split by stable request identity. A
rank-converged abort vector removes only its request at the next safe point.
Cache-DiT can be configured with batching: rows owning mutable cache state use
the exact serialized path, while cache-free rows remain eligible for fusion.

Cache-DiT is approximate and disabled by default. A deliberately opt-in policy
looks like this under `diffusion.backend_params`; its threshold requires a
model/shape-specific quality gate before production use:

```yaml
cache_dit:
  profile: dbcache
  warmup_steps: 2
  threshold: 0.02
  max_continuous_skips: 1
  force_refresh_steps: []
```

The accepted TP2/H20 profile uses `config_tp2_cache_dit.yaml`. With a fixed
50-sigma-point request it skipped 7 of 49 transformer suffix executions,
reduced end-to-end latency from 41.616 s to 36.810 s (11.5%), and measured
28.42 dB video PSNR / 0.905 SSIM against cache-off. This remains an optional
approximation: the default `config_tp2.yaml` keeps Cache-DiT disabled. A 0.05
threshold was rejected because its 21 skips changed content materially; a
0.01 threshold produced byte-identical MP4/WAV but no skips or speedup.

Ref2VA's Base DiT consumes a structured Context-IR rather than an unconstrained
one-line prompt. A complete prompt containing `subject_definitions:`,
`summary:`, `retention_analysis:`, `detailed_description:`, and
`overall_soundscape:` is passed through after its condition labels are
validated. A plain prompt is wrapped into a conservative Context-IR with the
exact `<Picture N>`, `<Video N>`, and `<Audio N>` labels. For dialogue or
editing quality, provide a full task-specific Context-IR with explicit `<d>`
dialogue and retention instructions.

For a repeatable full-chain check, use `validate_e2e.py`. It submits the graph
request, requires exactly one terminal event, verifies the H.264/AAC container,
frame count, geometry, 24-fps timebase, 32-kHz audio and decoded numerical
health, then records per-step and end-to-end timing:

```bash
python3 omni_flow/examples/minimax_h3_pipeline/validate_e2e.py \
  --task t2va --prompt "A red panda plays a tiny piano." \
  --duration 4 --height 256 --width 448 --steps 50 \
  --output-path output/h3-t2va.mp4 --report output/h3-t2va.json
```

Use `--task ref2va --reference image=portrait.png` for the Ref2VA service. New
reports include condition preparation, packed-row admission, denoise, decode,
mux, and end-to-end timings. Repeating the same local Ref2VA prompt and media
within one deployment reuses the exact Qwen/video-VAE/audio-VAE condition.
Change in prompt, media bytes, reference type, or canonical order produces a
full-condition miss. A second prompt over identical local media can still
reuse the exact VideoVAE/AudioVAE reference latents from the smaller media
cache. For cached video latents, reference decoding directly produces Qwen's
2-fps view instead of rebuilding the unused 24-fps VAE frame tensor. Remote
URIs bypass both caches because their content can change outside the process.
Configure the bounded LRUs with `condition_cache_entries` /
`condition_cache_bytes` and `reference_cache_entries` /
`reference_cache_bytes` on the context Role.

For a quality-oriented image-plus-audio check, use a non-conflicting visual
reference and the complete sample Context-IR. A voice-timbre reference should
contain 2–15 seconds of clear speech at the delivery pace you want; an
intentionally stretched source can transfer that slow delivery even when its
words are not copied:

```bash
python3 omni_flow/examples/minimax_h3_pipeline/validate_e2e.py \
  --task ref2va \
  --reference image=face.png --reference audio=voice.wav \
  --prompt-file omni_flow/examples/minimax_h3_pipeline/prompts/ref2va_red_panda_audio_sync.txt \
  --duration 4 --height 256 --width 448 --steps 50 \
  --output-path output/ref2va-image-audio.mp4
```

The checked normal-speech artifact is
`output/graph_e2e/h3_ref2va_tp1_normal_speech_final_50steps_256x448.mp4`.
Whisper word-token alignment recognizes `What a beautiful day!` and measures
1.48 seconds of actual speech (2.16–3.64 seconds in the 4-second request).

The current checked TP=2 result from the final runtime is
`output/graph_e2e/h3_ref2va_tp2_50steps_256x448.mp4`. Manual five-frame review
shows a stable subject with continuous eye/mouth motion and no mosaic, flashing,
piano, or keyboard. TP reduction order is not bit-exact with TP=1, so the TP=1
exact-reuse artifact remains the numerical factoring baseline. Files whose name
contains `smoke` validate only tensor/container plumbing and must not be used
for visual acceptance.

Use `--inspect-only path/to/result.mp4` to validate an existing artifact. The
structural report deliberately says `semantic_review_required=true`: generic
pixel statistics cannot prove prompt adherence or detect every visually bad
model result. Checkpoint-exact spatial/temporal RoPE and conditioning recipes
are covered separately by numerical regression tests.

Dialogue results can additionally be checked with a local Whisper checkpoint.
This uses word-token alignment rather than the much wider segment timestamp,
so leading room tone is not mistaken for slow speech:

```bash
python3 omni_flow/examples/minimax_h3_pipeline/validate_e2e.py \
  --inspect-only output/ref2va-image-audio.mp4 \
  --asr-model /path/to/whisper-large-v3-turbo --asr-device cuda:0 \
  --expected-transcript "What a beautiful day!" \
  --max-speech-duration 2.0
```

Cancellation is request-scoped. Start generation with `--session-id
h3-validation`, then send the control call from another terminal:

```bash
python3 omni_flow/examples/minimax_h3_pipeline/abort.py \
  --session-id h3-validation --require-match
```

The active client receives one terminal `error: cancelled`; the diffusion Role
observes its abort token at the next denoise safe point and does not decode or
mux a partial result. A raw TCP disconnect alone is not an abort signal for a
non-streaming request, so callers must use this explicit control operation.

Run the tests against the local checkpoint:

```bash
OMNI_FLOW_H3_MODEL_PATH=/mnt/dolphinfs/ssd_pool/docker/user/hadoop-hldy-nlp/IA/xiaobin14/models/MiniMaxAI/MiniMax-H3 \
python3 -m pytest -q omni_flow/examples/minimax_h3_pipeline/tests/test_adapter.py
```

Run the lightweight benchmark:

```bash
python3 -m omni_flow.examples.minimax_h3_pipeline.role_impl.minimax_h3.benchmark \
  --model-path /path/to/MiniMax-H3 --iterations 20 --audit-tp-size 2
```

Run a standalone real-checkpoint TP=2 FL2VA forward/generation smoke:

```bash
python3 -m omni_flow.examples.minimax_h3_pipeline.tp_validate \
  --model-path /path/to/MiniMax-H3 --device-ids 0,1
```

Add `--real-transformer fl2va --real-transformer-device 0` to load all 33B
DiT weights and run the deliberately minimal three-row correctness leaf. Add
`--real-transformer-shape` to time one packed denoise step at the requested
duration and resolution; it is a real inference measurement, but not a
multi-step quality or end-to-end benchmark.

Do not use a one-forward smoke output to judge generation quality. The
released FL2VA checkpoint defaults to 50 sigma points (49 DiT forwards); a
two-point/one-forward request decodes latent noise and is expected to look like
flashing mosaic. The checked reference run uses the checkpoint-exact 3D RoPE
layout, including aspect-ratio-aware spatial interpolation and the causal-VAE
`[1,4,4,4,4] * 5/3` temporal coordinate pattern.

`validate_e2e.py` rejects fewer than 50 sigma points by default. Plumbing or
performance tests must opt in with `--allow-low-step-smoke`; their reports are
marked `quality_eligible=false` and `structural_smoke_not_for_quality` even if
the MP4 container is structurally healthy.
