# Omni-Flow CI

`omni_flow/ci` only owns the shared CI flow. Model-specific deployments,
datasets, commands, profile parameters, assertions, and baselines belong to
`omni_flow/examples/<example>/ci/ci.yaml`.

## Main workflows

```bash
bash omni_flow/ci/run_ci.sh release [run-id]
bash omni_flow/ci/run_ci.sh tests [pipeline options]
bash omni_flow/ci/run_ci.sh device --backend npu --artifact-dir /absolute/new/artifact-dir --soak
bash omni_flow/ci/run_ci.sh device --backend cuda --artifact-dir /absolute/new/artifact-dir --soak --stress-seconds 60
```

Public CI runs only the full `release` workload. The launcher, examples pipeline,
and manifest-level CLI reject `quick`. Historical manifest budgets remain
validated for compatibility. An explicit `--suite` can select a functional or
stability suite outside the default task set.

`device` runs the native CUDA or Ascend NPU Data Flow gate through the same
entry point. `--soak` adds the hardware-agnostic 3-Tier CPU/SSD, RDMA,
Layerwise, and low-capacity/timeout chaos suites. `--stress-seconds` implies
`--soak` and sets the duration of each sustained phase and the chaos phase;
the Ascend gate also runs its native multi-topology stress phases. CUDA
requires an explicit `OMNI_FLOW_V2_CUDA_DEVICE`; NPU uses
`OMNI_FLOW_V2_NPU_DEVICE` (default `0`). The artifact directory must be
absolute and must not already exist.
Set `OMNI_FLOW_V2_SKIP_CARGO=1` to run either device gate against prebuilt
native overlays on GPU/NPU runners without invoking `cargo test`.
Multi-node 3-tier CPU/SSD + layerwise PD stress topologies (`pp2_to_tp2`,
`dpa2_to_cp2`, `cp2_to_dpa2`) are declaratively registered
under `omni_flow/examples/llm_only/ci/ci.yaml` as `remote_pd_3tier_layerwise_*`.

The main example flow is:

```text
discovery -> coverage -> preflight -> deployment -> functional/accuracy runs
          -> accuracy + performance evaluation -> report -> cleanup
```

Performance is an orthogonal measurement contract, not a reason to launch the
same model request twice. Attach `performance:` to the accuracy run whenever
the benchmark client can emit timing/throughput data from that measured batch.
Keep a standalone performance workload only when it is a real load/stress case
that cannot share the accuracy request set. Basic functional runs validate
protocols, media decoding, lifecycle, concurrency, and cleanup without claiming
model accuracy. Pure functional suites stay outside default evaluation and remain
available through an explicit suite selector. Every measured workload has an
independent, excluded warmup; diffusion commands may use a smaller warmup-only
step count without changing the measured generation contract.

For cache-sensitive latency checks, declare an exact warmup contract with
`expected_successes` and `expected_concurrency`, not only a minimum. The command
and dataset clients support `--warmup-concurrency` and drain each fixed-size
wave before starting the next. Warmup requests never enter measured statistics;
any failed wave stops the workload. Qwen3-TTS and GPU Llama-MoE ASR use 16
requests in two waves of 8 and run quality/performance tasks in order. ASR uses
`--warmup-samples prefix` to replay a fixed input prefix before measurement.
This is a warm-input/KV-cache workload, not cold-input latency. Captured baseline
dimensions record `warmup_policy`; changing it requires a protocol alignment
with preserved old results and complete quality validation. A deferred judge or
a capture without baseline comparison is not evidence of an ordinary CI pass.

The raw pipeline remains available for targeted development:

```bash
bash omni_flow/ci/run_ci.sh examples \
  --model qwen3_vl --suite benchmark_performance --run-id qwen3-vl-dev
python3 -m omni_flow.ci examples --preflight-only --model qwen3_vl
```

Distributed examples reuse that pipeline and inject only their physical
machine inventory:

```bash
python3 -m omni_flow.ci.pipeline examples \
  --model deepseek_v2_llm_only \
  --deployment-strategy distributed \
  --resource-inventory omni_flow/examples/deepseek_v2_llm_only/ci/resources/remote_pd.json
```

## Ownership

Shared code may define only generic behavior:

- manifest loading and validation;
- discovery, planning, lifecycle, execution, cleanup, and reporting;
- generic protocol/media/quality/performance evaluators;
- reusable special comparisons under `comparisons/` (topology consistency,
  action tensors, and image/video/audio pairwise judging);
- baseline comparison and promotion mechanics;
- release workload validation.

An example manifest owns all differentiated values:

- service commands, topology, resources, ports, and environment requirements;
- datasets, prompts, request commands, sample counts, and concurrency;
- release request and generation budgets;
- quality evaluators, performance fields/tolerances, and checked-in baselines.

Local and SSH commands run in noninteractive Bash without profile, rc, or
`BASH_ENV` startup files. Declare required environment in the manifest or source
an explicit setup script in the command; an SSH-launched CI driver must not
silently replace candidate library paths with user shell defaults.

Every example uses the same small directory envelope:

```text
ci/
├── ci.yaml          # manifest and release parameters
├── cases/           # prompts, cases, references, and seeds
├── tools/           # optional example-only helpers
├── resources/       # optional machine/environment inventory
├── baselines/       # current, pairwise, promoted, and reference values
└── README.md         # optional example notes
```

Capture, promotion, decision, and finalization transaction files are runtime
artifacts. Keep them below the run artifact root, not in an example source tree.

Do not add model names, checkpoint defaults, dataset checksums, or suite lists to
`run_ci.sh`, `pipeline*.yaml`, or Python modules under this directory.

## Profiles

Every discovered example declares:

```yaml
profiles:
  quick:
    concurrency: 4
    text_requests: 8
    audio_requests: 8
    image_requests: 6
    video_requests: 4
    diffusion_steps: 8
    image_height: 1024
    image_width: 1024
    video_height: 256
    video_width: 448
    video_frames: 61
  release:
    # Same fields, with values greater than or equal to quick.
```

Run-specific exceptions such as a native resolution, fixed pairwise sample set,
or minimum diffusion steps stay beside that run in the same example manifest.
Profiles transform parameters only; discovery never reads a profile exclusion.

## Artifacts and baselines

Run output is written below `artifacts/ci/<run-id>/`. Checked-in authoritative
baselines live below the owning example's `ci/baselines/` directory. Paths and
semantic task IDs are the public identity; routine source or media content
hashes must not be used to create new task names or baseline keys.

For mixed batches, set `execution.batch_performance.scope_by_suite_selection`
after migrating the example's existing batch baselines. Scoped keys distinguish
the complete deployment, the profile's suite selection, and explicitly selected
subsets. Each capture also records the exact suite/run composition, sample
counts, parallel streams, and service queue. Comparison and update reject a
different batch contract, including changes inside a named profile. Examples
that have not migrated retain their existing baseline lookup.

Internal digests are allowed only where they protect an atomic resume,
transaction, or deferred-judge hand-off. They are implementation details and
must not be copied into example parameters or user-facing task identities.

Generated-output comparison code is centralized in `comparisons/`. Video frame
sampling remains in `media.py`, so ordinary video validation and pairwise video
judging use the same bounded decoder. One-off scripts that copy historical
baselines are intentionally excluded; capture and promotion use the standard
CI transaction flow.

When running `omni_flow/ci/benchmark/run_deferred_judges.py`, use a
different `--tag` for each `--kind` (for example, `release-vision` and
`release-asr`). Finalize with a repeated `--judge-tag` for every tag belonging
to the candidate. Reusing one result path for different evaluator sets is
rejected so a later judge cannot discard earlier results.

## Validation

```bash
pytest -q omni_flow/ci
bash omni_flow/ci/run_ci.sh --help
```

### Background shutdown ownership

Background nodes retain a unique owner nonce and the actual private session/process-group identity. Shutdown waits for all live members of that group, including after the shell leader exits. Authentication or physical-exit failures retain the original handle for retry; legacy handles without a nonce are refused. This does not cover descendants that deliberately detach into another session.

`background_shutdown_signal` defaults to `TERM`. Foreground launchers that require the interrupt shutdown protocol explicitly declare `INT`. `deployment.cleanup_timeout_s` bounds the group drain before an authenticated KILL fallback; the termination result records `escalated`. A successful process exit alone does not establish application-level Role/MM drain.
