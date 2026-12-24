# SmolVLA, OpenVLA, and Cosmos3 benchmark alignment

This note records which upstream benchmark and performance contracts are safe
to reuse in OmniFlow CI. It intentionally separates a comparable workload from
a comparable score: checkpoint, action head, simulator version, GPU, precision,
and serving engine must all match before an upstream number becomes a CI gate.

## Pinned reference revisions

The analysis used the locally downloaded repositories at these commits:

| Repository | Revision | Primary reference |
| --- | --- | --- |
| `lerobot/` | `713a409faedd73bb5597481b8885f17fbee23330` | `docs/source/libero.mdx`, `docs/source/vlabench.mdx`, `scripts/ci/parse_eval_metrics.py` |
| `openvla/` | `c8f03f48af692657d3060c19588038c7220e9af9` | `experiments/robot/libero/run_libero_eval.py`, `experiments/robot/bridge/run_bridgev2_eval.py` |
| `cosmos/` | `8ef19d3504fe9f690ee0298dab46cb2324bf9e27` | `inference_benchmarks.md`, `evaluation/cosmos3/` |
| `vllm-omni/` | `c588208cc6132b08f5066420468e047ca581fbdc` | `tests/dfx/perf/tests/test_cosmos3_vllm_omni.json` |

## Benchmark crosswalk

| OmniFlow path | Upstream benchmark | Main metric | CI integration |
| --- | --- | --- | --- |
| SmolVLA policy | LeRobot LIBERO Spatial/Object/Goal/Long | `pc_success`; also retain `avg_sum_reward`, `avg_max_reward`, episode count, and `eval_s` | Accuracy remains planned until a task-finetuned checkpoint and simulator rollout adapter are pinned. Fixed three-camera inference performance is executable. |
| SmolVLA policy | LeRobot VLABench, 21 primitive and 22 composite tasks | episode success rate, normally 10 episodes per task | Candidate follow-up benchmark; the current `smolvla_base` service is not the released VLABench policy. |
| OpenVLA vanilla | BridgeData V2 WidowX evaluation | 50-episode task success at the upstream 5 Hz control loop | Accuracy remains planned because hardware rollouts and boundary-parity evaluation are not available in CI. Fixed Bridge-shaped inference performance is executable. |
| OpenVLA-OFT | LIBERO Goal | success rate over 50 trials per task in the OpenVLA evaluator | Accuracy remains planned until LIBERO rollouts are integrated. The fixed two-camera, 8-state, 8x7 action-chunk performance path is executable. |
| Cosmos3 Reasoner | RealWorldQA and MMMU | rule accuracy | Enabled for Edge and Nano with 100-sample defaults through the native `reason` graph. |
| Cosmos3 Reasoner | VideoMME | rule accuracy | Declared but planned: the pinned payload is about 389 GB and requires explicit license/storage review. |
| Cosmos3 generator | VBench; UniGenBench/RBench/Physics-IQ/PAI-Bench in the Cosmos tree | generated-video quality dimensions | VBench remains planned until a compatible batch driver and evaluator are integrated. Existing visual judges continue to audit generated samples. |
| Cosmos3 Nano generator | vLLM-Omni fixed t2v/i2v performance cases | request latency, QPS, peak memory | CI uses the same two-GPU, BF16, batch-1, 1280x720, 189-frame, 24-fps, four-step, seed-42 workload shape. |

LeRobot's LIBERO protocol uses the four standard suites, 10 episodes per task
(400 episodes for one full evaluation), a hard simulator reset, and recommends
three seeds. The checked-in LeRobot parser treats `pc_success`, episode count,
reward aggregates, and evaluation time as the stable report fields. These are
the fields a future rollout adapter should publish.

## Published numbers and their limits

- SmolVLA reports task success improvements for task-finetuned SO100 and LIBERO
  policies. Those values do not apply to the `smolvla_base` checkpoint currently
  selected by `SMOLVLA_CI_MODEL_ROOT`.
- The OpenVLA project reports a 76.5% average for base OpenVLA on LIBERO. The
  OpenVLA-OFT project reports 97.1% and 26x action-generation throughput for its
  optimized fine-tuning and serving stack. These are useful external reference
  points, not interchangeable thresholds for the vanilla Bridge service or the
  checked-in OFT Goal action-chunk service.
- In the pinned vLLM-Omni Cosmos3 Nano JSON, the two-H100, four-step cases report
  approximately 36.68 s / 0.027 QPS for t2v and 36.97 s / 0.027 QPS for i2v.
  Cosmos also publishes wider hardware and concurrency tables for generator
  latency and Reasoner TTFT, request latency, requests/s, and tokens/s. Engine
  and topology differences mean OmniFlow first records its own baseline on the
  same workload shape.

## CI policy

Performance runs always exclude warmup requests and record request throughput,
duration percentiles, plus an output-evidence metric:

- VLA runs record `action_values`, guarding against a fast empty action result.
- Cosmos generator runs copy each MP4 into the run artifact and record
  `generated_media_bytes`.
- Cosmos Reasoner runs use strict NDJSON accounting for `output_tokens`, TTFT,
  TPOT, and output token throughput.

New performance cases use `missing_baseline: record`. After a representative
GPU topology produces stable results, record and review the baseline, add it to
the example baseline catalog, then change the coverage tier from `planned` to
`covered`. Never promote an upstream engine's numeric result as an OmniFlow
baseline without a local measurement.

Example commands:

```bash
python3 -m omni_flow.ci --manifest omni_flow/examples/smolvla/ci/ci.yaml --level perf --suite policy_perf
python3 -m omni_flow.ci --manifest omni_flow/examples/openvla/ci/ci.yaml --level perf --suite vanilla_perf
python3 -m omni_flow.ci --manifest omni_flow/examples/cosmos3/ci/ci.yaml --level quality --suite edge_reasoner_quality
python3 -m omni_flow.ci --manifest omni_flow/examples/cosmos3/ci/ci.yaml --level perf --suite nano_generator_perf
```

The dataset manager entries in `sources.yaml` are the source of truth for data
revision, expected layout, license review, and download size.
