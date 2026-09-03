# MiniMax-H3 performance baseline

Measured on 2026-08-22 with two NVIDIA H20-3e GPUs (143,771 MiB each) and the
local checkpoint named in `start.sh`. These are eager BF16/FP32 reference-path
measurements. Rows explicitly marked TP=2 use the native two-rank lowering.
SP, TP×SP, variable-layout distributed batching, regional compilation, CUDA
Graph, quantization, CPU offload, semantic chunk streaming, optimized packed
attention and Cache-DiT are implemented but have not all been benchmarked on
the full model; no speedup is claimed for an unmeasured profile here.

An execution-primitive smoke on 2026-08-23 used the second H20 without loading
H3: one exact 64×64 CUDA Graph bucket captured once and replayed four times
(32,768 resident bytes); two BF16 64-wide layers completed pinned asynchronous
prefetch/evict with overlap effective; two INT8 weight-only layers completed
layer offload through the correct pageable fallback. This proves execution and
ordering, not H3 end-to-end performance.

The Ref2VA INT8 and FP8 shared-weight profiles were loaded through the real
MemoryManager/CUDA-IPC path on 2026-08-23. Both profiles published all 638 DiT
Parameters by representing wrapper-subclass storage as ordinary packed leaves:
INT8 shares packed data, scale and zero point; FP8 shares packed data and scale.
Device residency fell from approximately 64.6 GiB during BF16 loading to 32.95
GiB for INT8 and 32.89 GiB for FP8 after publication, proving that the dense
owner copies were released. INT8 owner load, quantization and publication took
about 80 seconds; the FP8 publication phase finished about 15 seconds after the
diffusion actor acquired ownership in the measured run. The first structural
request exposed an unrelated Context default-placement bug in
``parallel_decode``; the corrected INT8 and FP8 reruns both passed. Two-point
artifacts remain structural smoke tests and are not quality evidence.
The common owner/follower regression additionally covers INT8 and FP8 dynamic
activation wrappers. Dynamic activation adds no persistent weight allocation;
its nested packed weight leaves share identically, while callable/layout
metadata is encoded without process-local addresses.

Full 50-point quality candidates were subsequently generated for both shared
weight-only profiles with the same image, prompt, seed and 256x448 target.
INT8 completed 49 forwards in 133.57 seconds (2.726 seconds mean) and 160.26
seconds E2E; FP8 completed them in 137.42 seconds (2.804 seconds mean) and
164.18 seconds E2E. Five evenly spaced frames from each output retained a
clear, stable subject with continuous mouth motion. Whisper large-v3-turbo
found aligned speech rather than noise in both outputs: INT8 speech started at
0.30 seconds and lasted 3.02 seconds; FP8 started at 0.28 seconds and lasted
3.32 seconds. The prompt did not prescribe an exact transcript, so transcript
faithfulness is not claimed. These checks show that the earlier one-forward
artifacts were under-denoised plumbing smokes, not quantization-quality results.

| Scope | Shape | Result |
|---|---:|---:|
| DiT warm minimal correctness leaf | 3 packed rows | 27.5 ms |
| DiT one denoise step | 4 s, 256×448, 3,956 used rows | 1.56–1.67 s |
| DiT one denoise step | 4 s, 768×1344, 32,628 used rows | 27.04 s |
| DiT peak allocated | 4 s, 768×1344 | 72,368,208,384 bytes |
| Qwen text encode | 8 tokens | 0.30–0.37 s |
| VideoVAE decode | 107 frames, 256×448 | 1.83 s |
| AudioVAE decode | stereo, 142,400 samples | 0.61 s |
| MP4 mux | 107 frames + stereo audio | 0.59 s |
| Real one-step end-to-end, warm execution portions | 4 s, 256×448 | 4.99 s |
| Real one-step end-to-end including cold loads | 4 s, 256×448 | 66.69 s |
| Real FL2VA one-step warm generate | 1 keyframe, 4 s, 256×448 | 7.06 s |
| Real FL2VA one-step including cold loads | 1 keyframe, 4 s, 256×448 | 66.89 s |
| Corrected full T2VA, 50 sigma points / 49 forwards | 4 s, 256×448 | 144.96 s cold E2E |
| Corrected full FL2VA, 50 sigma points / 49 forwards | 1 keyframe, 4 s, 256×448 | 144.49 s cold E2E |
| OmniFlow graph T2VA denoise | 4 s, 256×448 | ~1.49 s/hot forward |
| OmniFlow graph FL2VA denoise | 1 keyframe, 4 s, 256×448 | 78.12 s / 49 forwards |
| OmniFlow graph FL2VA warm E2E | 1 keyframe, 4 s, 256×448 | 84.95 s |
| Managed DiT owner load + MM publish | 638 parameters | ~13 s |
| Ref2VA native DiT owner load (direct) | 638 parameters / 61.72 GiB logical | 78.38 s |
| Ref2VA Qwen image presentation | 1 image, 1,023 rows | 22.75 s |
| Ref2VA image VAE encode | 1344×768, 1,008 rows | 1.08 s |
| Ref2VA audio VAE encode | stereo 2 s, 160 rows | 1.11 s |
| Ref2VA graph denoise | 1 image, 4 s, 256×448 | 119.61 s / 49 forwards |
| Ref2VA graph warm E2E | 1 image, 4 s, 256×448 | 146.67 s |
| Ref2VA video-reference condition prepare | 4 s video+audio ref | 165.84 s |
| Ref2VA graph video-reference smoke | 41,657 packed rows, 4 s target, 256×448 | 26.00 s / 1 forward; 208.48 s E2E |
| Ref2VA image+standalone-audio smoke | 6,343 packed rows, 4 s target, 256×448 | 1.67 s / 1 forward; 27.67 s E2E |
| Ref2VA image+audio Context-IR quality run | 6,663 packed rows, 50 points, 256×448 | 137.76 s / 49 forwards; 165.72 s E2E |
| Final Ref2VA image+audio quality run | 6,663 packed rows, 50 points, 256×448 | 139.07 s / 49 forwards; 166.13 s E2E |
| Ref2VA exact request-local text reuse | same quality workload | 138.10 s denoise + 0.13 s refine; 164.84 s E2E |
| Native TP=2 real FL2VA standalone | 3,948 rows, 2 forwards | 2.083 s generate; 33,202,772,992 local weight bytes/rank |
| Ref2VA TP=2 quality run | 6,663 packed rows, 50 points, 256×448 | 72.09 s / 49 forwards; 74.29 s E2E |
| Ref2VA TP=2 request-scoped abort | active 50-point request | one `cancelled` terminal; no artifact; subsequent request passed |
| Ref2VA image+audio condition cache miss | 6,663 packed rows | 24.84 s; 13.66 MiB resident |
| Ref2VA image+audio condition cache hit | same local prompt/media | 1.55 ms condition; 4.80 s one-forward E2E |
| Ref2VA CUDA-event denoise/workspace | 6,663 packed rows, 1 forward | 3.182 s; 1,237,442,560 incremental bytes |
| Ref2VA request-scoped abort | image ref, 50-point request | terminal error at 33.79 s; no artifact |
| Ref2VA INT8+MM structural smoke | 6,059 rows, 1 forward, 256x448 | 3.180 s denoise; 30.501 s E2E; 32.95 GiB DiT residency |
| Ref2VA FP8+MM structural smoke | 6,059 rows, 1 forward, 256x448 | 3.272 s denoise; 29.954 s E2E; 32.89 GiB DiT residency |
| Ref2VA INT8+MM quality candidate | 6,059 rows, 49 forwards, 256x448 | 133.57 s denoise; 160.26 s E2E; visual+ASR review passed |
| Ref2VA FP8+MM quality candidate | 6,059 rows, 49 forwards, 256x448 | 137.42 s denoise; 164.18 s E2E; visual+ASR review passed |

The corrected full run produced `output/h3_t2va_50steps_256x448.mp4` (244,957
bytes). Visual inspection at frames 0, 30, 60, and 100 shows a coherent red
panda playing a piano, with no flashing mosaic. Its 49 hot DiT forwards were
approximately 1.49 seconds each. The run also exposed and fixed a correctness
bug in the initial example implementation: its spatial RoPE coordinates were
missing the checkpoint's factor-32 interpolation and its temporal coordinate
used a constant stride instead of the released causal-VAE
`[1,4,4,4,4] * 5/3` pattern.

The earlier one-forward files only established tensor plumbing and finite
decode. They are intentionally retained under
`output/debug_smoke_do_not_use/`; they decode near-noise and must not be used
as quality outputs. The old 50-point bad-RoPE reproduction is retained there
as well for regression diagnosis.

The corrected FL2VA run used the first frame of the T2VA result as its anchor,
applied the fixed 0.999 condition-noise/timestep contract, and produced
`output/h3_fl2va_50steps_256x448.mp4` (263,825 bytes). Frames 0, 30, 60, and
100 preserve the scene and show coherent motion rather than mosaic. Its 49 hot
DiT forwards were approximately 1.60 seconds each; the 144 Qwen presentation
rows and 112 VAE condition rows account for the increase over T2VA.

The graph-level measurements use the actual five-Role deployment rather than
the direct in-process reference runner. The managed loader derives its
construction dtype from checkpoint byte volume; this removed an earlier FP32
construction peak that reached about 139.2 GiB and failed before loading. The
successful owner settles around 64.3 GiB after publishing all 638 Parameters
to MemoryManager. The FL2VA graph artifact is
`output/graph_e2e/h3_graph_fl2va_50steps_256x448.mp4`; its machine-readable
container and timing report is adjacent as `h3_graph_fl2va_report.json`.

The Ref2VA graph was also validated through the same public endpoint with the
separate `transformer_ref` checkpoint. Its 49 forwards averaged about 2.44
seconds (the first was 1.56 seconds, subsequent forwards approximately 2.46
seconds) because the packed sequence contains 1,044 Qwen rows and 1,008
reference-visual rows in addition to the target. The output
`output/graph_e2e/h3_graph_ref2va_50steps_256x448.mp4` contains 107 coherent
H.264 frames plus AAC stereo at 32 kHz; visual review across five evenly spaced
frames shows stable subject identity and continuous expression changes, not
flashing mosaic. The 2-step Ref2VA artifact is only a plumbing smoke test and
is not a quality result.

The ordered video-reference path was separately exercised with that coherent
Ref2VA output as a four-second H.264/AAC condition. It produced
`output/graph_e2e/h3_graph_ref2va_video_smoke_2steps_256x448.mp4` with 107
frames and stereo AAC. Five-frame inspection shows stable red-panda identity
and smooth expression changes. This two-sigma-point run validates the full
video/Qwen/video-VAE/embedded-audio/Ref2VA/decode/mux path, not final sampling
quality. The instrumented rerun contained 5,101 text/vision-presentation rows,
32,256 video-condition rows, 360 audio-condition rows, and 3,940 target rows.
Reference preparation took 165.84 seconds, the warm 41,657-row DiT forward
took 26.00 seconds, decode took 1.38 seconds, mux took 0.54 seconds, and total
latency was 208.48 seconds. The implemented bounded condition LRU now removes
that repeated work for identical local prompt/media content. Optimized packed
attention and SP are implemented but still require the real-model gates below.

An image followed by a standalone audio reference was also accepted and
preserved as separate pinned blocks (1,008 visual rows and 360 audio rows).
That old two-point artifact used a piano-playing source image and a plain
one-line prompt, so it is only a tensor/audio transport regression and is not
evidence of correct visual instruction following. Ref2VA now canonicalizes
condition labels and requires or constructs the checkpoint's Context-IR form.
The corrected run uses a piano-free close-up reference, a complete Context-IR,
and 49 forwards. The output
`output/graph_e2e/h3_graph_ref2va_image_audio_context_ir_50steps_256x448.mp4`
contains no piano or keyboard in five evenly spaced inspected frames; it keeps
the red-panda face stable while its eyes and mouth visibly change over time.
The same image/audio/Context-IR was then issued twice to one deployment. The
first request spent 24.84 seconds preparing condition rows and retained
14,319,192 bytes; the second reported `condition_cache_hit=true` and prepared
the condition in 1.55 ms. For the one-forward smoke shape, E2E fell from
30.69 seconds to 4.80 seconds. Reports and structurally validated artifacts are
`output/graph_e2e/h3_ref2va_cache_{miss,hit}_report.json` and the adjacent MP4s.
The cache is now layered so a new prompt over unchanged local reference media
can reuse only the prompt-independent VideoVAE/AudioVAE latents while Qwen is
recomputed. An image plus 2.04-second audio test reported
`reference_cache_hit=true`, retained 408,064 bytes, and preserved the expected
1,008 visual plus 164 audio rows. Its 24.51-second preparation time was within
noise of the 24.57-second cold request because Qwen dominates this small case;
no speedup is claimed from that pair. Repeating the complete prompt then hit
the full condition cache in 1.54 ms and completed in 4.77 seconds. The reports
are `h3_ref2va_layered_cache_exact_{cold,media_hit,full_hit}_report.json` in the
same directory. Cached video references additionally decode only the exact
2-fps Qwen view instead of reconstructing the unused 24-fps VAE input; the
Qwen frames and timestamps have an exact regression test. A long-video runtime
benchmark remains necessary before publishing a speedup for that path.
The final lifecycle rerun measures each CUDA step with device events and waits
at the declared abort safe point. Its one-forward time was 3.182 seconds and
the actor-local incremental allocator peak was 1,237,442,560 bytes. Shared DiT
weight pages are owned by MemoryManager and therefore are not included in
`torch.cuda.memory_allocated`; this field measures the denoise actor's request
workspace, not total device residency. The report is
`output/graph_e2e/h3_ref2va_cuda_event_report.json`.
That one-forward CUDA-event artifact is deliberately marked
`quality_eligible=false`; it is not a viewable quality result. The same final
runtime was subsequently validated with 50 sigma points. The quality artifact
is `output/graph_e2e/h3_ref2va_final_quality_50steps_256x448.mp4`, with report
`h3_ref2va_final_quality_report.json`. Its 49 device-measured forwards took
139.07 seconds, E2E took 166.13 seconds, and request workspace peaked at
1,239,501,824 incremental bytes. Visual inspection at frames 0, 26, 53, 80,
and 106 shows stable identity and continuous eye/mouth motion without flashing,
mosaic, piano, or keyboard.

The text projection and two token-refiner blocks consume only the invariant
Qwen condition, so the runtime now computes them once per request and passes
the exact refined tensor to all denoise forwards. This is deterministic model
factoring, not approximate Cache-DiT, and the tensor never crosses a request or
weight generation. The equivalent quality run avoided 48 refinements: its
device-measured denoise took 138.10 seconds plus 0.13 seconds for the one-time
refine, and E2E took 164.84 seconds. Compared with the immediately preceding
baseline, fair denoise-plus-refine time fell from 139.07 to 138.23 seconds
(0.60%) and E2E fell by 1.29 seconds (0.78%). Decoding both H.264 outputs gave
107/107 pixel-identical frames (MAE 0, maximum absolute error 0); audio/container
metrics and the 1,239,501,824-byte incremental workspace peak were unchanged.
The optimized artifact and report are
`output/graph_e2e/h3_ref2va_exact_text_cache_50steps_256x448.mp4` and
`h3_ref2va_exact_text_cache_report.json`.

The native TP=2 graph shards attention heads, MLP projections, AdaLN, and the
output modulation across two long-lived NCCL workers. Both ranks resolve their
local shard through MemoryManager, while the request-local packed layout and
schedule are replicated to keep collectives symmetric. On the same 50-point
Ref2VA workload, 49 device-measured forwards took 72.09 seconds (1.471 seconds
mean), versus 138.10 seconds on TP=1: a measured 1.916× denoise speedup. E2E was
74.29 seconds, with a warm condition-cache hit. The artifact and report are
`output/graph_e2e/h3_ref2va_tp2_50steps_256x448.mp4` and
`h3_ref2va_tp2_50steps_report.json`. Five-frame manual review accepted it as a
quality candidate with stable identity and continuous eye/mouth motion; it is
not claimed pixel-identical to TP=1 because BF16 collective reduction changes
rounding order. A mid-denoise abort returned exactly one `cancelled` terminal,
wrote no output, and a post-abort graph request succeeded on the same workers.

Finally, a 50-point image-reference request was cancelled through the public
session control endpoint while denoising. It returned exactly one `cancelled`
error and did not create the requested MP4, confirming request-local abort at a
denoise safe point.

Reproduce the real packed DiT measurement:

```bash
python3 -m omni_flow.examples.minimax_h3_pipeline.role_impl.minimax_h3.benchmark \
  --model-path "$OMNI_FLOW_MODEL_ROOT" \
  --real-transformer fl2va --real-transformer-device 0 \
  --real-transformer-iterations 1 --real-transformer-shape \
  --duration-seconds 4 --height 768 --width 1344 --iterations 1
```

The 768×1344 result makes the optimization priority unambiguous: eager
single-GPU SDPA is a correctness fallback. The implementation now includes the
following opt-in paths, all preserving the example-owned H3 scheduler and
model code:

| Feature | Implemented contract | Remaining performance/quality gate |
|---|---|---|
| optimized attention | generic packed backend selection; `auto` prefers an available accelerated backend | full-shape numerical and latency comparison |
| TP=2 | rank-local sharded weights/heads/MLP/AdaLN | already quality/performance validated above |
| SP=2 | local-query bidirectional attention with K/V and output collectives | full-checkpoint memory/latency run |
| TP=2×SP=2 | orthogonal process mesh with rank-symmetric fused dispatch | four-GPU full-checkpoint quality/throughput run |
| regional compile | post-load per-block compilation with explicit fallback policy | cold compile, warm latency, and graph-break report |
| CUDA Graph | bounded exact tensor/layout buckets with capture/replay telemetry | full-model bucket hit-rate and memory report |
| step batching | padding-free variable-layout rows fused by current-token budget, locally and across ranks | concurrent real-model throughput/abort soak |
| INT8/FP8 | post-load ordinary/TP linear quantization plus packed-leaf MemoryManager sharing | 50-point quality and sustained-concurrency throughput report; one-forward memory/E2E smoke passed |
| module/layer offload | pinned backing, bounded GPU residency and stream/event prefetch where tensor type permits | full-model PCIe overlap and latency report |
| semantic chunk stream | current-extend admission, ordered commit, incremental graph decode/mux; FL2VA video-only carry, Ref2VA video+audio carry | multi-chunk 50-step Ref2VA A/V continuity report |
| Cache-DiT | request-local DBCache residual, forced final refresh, TP/SP statistic reduction | threshold-by-shape quality calibration |
| static factoring | text refinement, RoPE, and pinned media projections prepared once per request | full-quality parity report for the newly added RoPE/media paths |
| parallel decode | video/audio VAE decode on independent CUDA streams | context-GPU peak-memory and E2E comparison |

The optimized profiles are intentionally not promoted to default until these
gates have measured reports. In particular, SP replicates the 33B weights and
only reduces attention-score workspace; Cache-DiT is approximate; and
quantization/offload change numerical or transfer behavior. A 50-step latency
number must not be extrapolated and published as measured end-to-end
performance.
