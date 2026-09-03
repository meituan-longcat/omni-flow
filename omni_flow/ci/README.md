# Omni-Flow CI

`omni_flow/ci` only owns the shared CI flow. Model-specific deployments,
datasets, commands, profile parameters, assertions, and baselines belong to
`omni_flow/examples/<example>/ci/ci.yaml`.

## Main workflows

```bash
bash omni_flow/ci/run_ci.sh quick [run-id]
bash omni_flow/ci/run_ci.sh release [run-id]
bash omni_flow/ci/run_ci.sh tests [pipeline options]
```

`quick` and `release` select exactly the same local task set. `quick` is the
parameter-bounded subset of `release`: it may reduce samples, concurrency,
generation steps, frames, or resolution, but it cannot add or remove a suite.
Each example declares both budgets in its own manifest, and manifest validation
rejects a quick value larger than its release value.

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
model accuracy. Pure functional suites stay outside quick/release and remain
available through an explicit suite selector. Every measured workload has an
independent, excluded warmup; diffusion commands may use a smaller warmup-only
step count without changing the measured generation contract.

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
- quick/release invariants.

An example manifest owns all differentiated values:

- service commands, topology, resources, ports, and environment requirements;
- datasets, prompts, request commands, sample counts, and concurrency;
- quick/release request and generation budgets;
- quality evaluators, performance fields/tolerances, and checked-in baselines.

Every example uses the same small directory envelope:

```text
ci/
├── ci.yaml          # manifest and quick/release parameters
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

Internal digests are allowed only where they protect an atomic resume,
transaction, or deferred-judge hand-off. They are implementation details and
must not be copied into example parameters or user-facing task identities.

Generated-output comparison code is centralized in `comparisons/`. Video frame
sampling remains in `media.py`, so ordinary video validation and pairwise video
judging use the same bounded decoder. One-off scripts that copy historical
baselines are intentionally excluded; capture and promotion use the standard
CI transaction flow.

## Validation

```bash
pytest -q omni_flow/ci
bash omni_flow/ci/run_ci.sh --help
```
