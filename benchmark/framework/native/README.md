# Native numerical mask over production generate

This deployment uses the production Entry, parser, physical input tensors,
`LlmBackend._install_native_generate`, native preparation, KV/history resources,
output consumption, publication receipts and final drain. An explicitly supplied
startup adapter substitutes only numerical execution with the original native
compute owner and its Rust mock. No SGLang Engine, Req or scheduler is started;
checkpoint JSON/tokenizer assets declare geometry/codec, and no weights load.

Current supported boundary: one CUDA worker, BF16 full-attention token pages.
Unsupported resource layouts, optional model hooks and parallel topology fail.
Generated IDs are 1..256 with asynchronous 10 ms per decode in Rust. Admission,
MM waiting and cleanup retain their original owners. The old independent
`control_flow_minimal` KV driver is not used.

Prepare from a frozen production plan (its existing random 60K-prefix/4K-tail
payloads and Rust clients remain usable):

```bash
python benchmark/framework/native/prepare_config.py \
  --source "$N" --base-plan /tmp/omni-production-runs-v27n/kv-c128-off/config/plan.json \
  --checkpoint "$OMNI_FLOW_MODEL_ROOT" --output /tmp/omni-native-kv-config
export OMNI_FLOW_SOURCE_DIR="$N" NATIVE_PLAN_DIR=/tmp/omni-native-kv-config
export PRODUCTION_ENV=/absolute/matching/env-integrated.sh
export PRODUCTION_LOG=/tmp/omni-native-kv-launch.log
export OMNI_FLOW_SHM_PREFIX=/dev/shm/omni_native_kv
bash benchmark/framework/native/run.sh
```

For history, provide the corresponding frozen history plan, including its real
parse dense-input declaration and input payloads. The graph is copied byte for
byte. Existing production payload/client/correctness utilities are reused;
seed requests remain separate from measured requests. A new deployment must
seed its own original KV cache, even when reusing payload files.

CPU/SSD KV overflow tiers are disabled. History retains the production Host
primary and CUDA compute bindings: this is not an all-GPU storage benchmark.
Mock sampled fields use owned host bytes copied through the original native
transfer path. KV values are unspecified; this run measures resource lifecycle,
not model accuracy. The configured random input hidden rows remain real inputs.
Input construction declared by the base production plan remains included in
client TTFT; server-side preparation and copies are not masked.

Validation: KV C128 (512 measured) and history 4K append + KV 64K C1
(32 measured) completed with zero request/lifecycle errors. Integration tests
cover resource/held/checkpoint/transport cancellation and failure; this is not
full-model accuracy or a claim that every GPU cancellation mode is covered.
See [plan history](../../../.agents/plans/history.md) (original `runtime-review-20261125.md` at `fa91ebf0`) for actual
latencies, failures repaired during validation, and remaining Python boundaries.
Do not use old SGLang-plugin measurements to certify this numerical boundary.

## Generate resource mask (diagnostic only)

`prepare_config.py --stage-mask kv_resources` retains the original graph, Entry,
input tensor transfers, native generate owner, 10ms numerical steps, streaming
ACK and final drain. At startup it freezes the native factory's optional KV
bindings to empty and binds the compute adapter with KV disabled. No accepted
resource work is discarded; the omitted matching/allocation/handoff/publication
work receives no synthetic receipts. Pool registration and ordinary framework
background services remain present.

The default is `--stage-mask none`. Both variants must use the same native build,
payloads, seed/warmup/measured schedule and concurrency. Report the masked work
and actual operations separately: the difference includes contention effects,
not an additive exclusive allocation duration. KV cache hit rates are undefined
for the masked variant. This is not a complete KV performance result.

The current mask rejects history providers, append, checkpoint and KV-dependent
page/capacity exports; their coupled contracts require distinct diagnostics.
Only startup configuration is Python; every request uses the existing Rust
factory/compute/consumer and resource owners.

### Generate cumulative diagnostic stages

Set `OMNI_FLOW_BENCHMARK_GENERATE_STAGE` in the LLM actor startup environment
(`graph`, `inputs`, `kv`, `mock`, or `full`). This enables the benchmark-only
Rust graph adapter; production builds cannot enable it. Requests can override
the selected stage with `input_extra_infos.benchmark_generate_stage`. Use
`full` for real prefix seeding before any cutoff measurement. Stage selection
never depends on request/model identity. Unsupported history, retained sessions,
hooks and KV exports are rejected at startup. Stage diagnostics cannot be
combined with `--stage-mask kv_resources`, so a KV stage cannot silently omit KV.

| Stage | Work restored inside generate | Diagnostic outputs |
| --- | --- | --- |
| graph | Graph/admission/output protocol only; no production generate capture | IDs 1..N, no sleep |
| inputs | Production input resolution and preparation, no KV binding | IDs 1..N, no sleep |
| kv | Production KV matching/allocation/authorization and input preparation | IDs 1..N, no sleep |
| mock | Same preparation as kv, then async sleep between outputs; no compute IO proofs | IDs 1..N, sleep |
| full | Original native compute owner, real completion/publication/final receipts | Original numerical mock |

`OMNI_FLOW_BENCHMARK_STAGE_DELAY_MS` defaults to 10 and applies to `mock`.
`OMNI_FLOW_BENCHMARK_CUTOFF_DELAY_MS` defaults to 0; set it to 10 to pace
`graph`, `inputs` and `kv` between outputs. All synthetic cutoffs and the
control-only empty graph emit the first token without an artificial sleep;
with 256 outputs and a 10ms delay, there are 255 paced gaps. TTFT remains the
actual client measurement, with no duration subtracted. This does not change
`full` or the original numerical mock; account for their different first-output
compute semantics when comparing stages. All stages
retain graph ACK/Join/Retire and real cleanup. The preparation cutoffs cancel
unused writers through the original lifecycle; synthetic IDs never authorize
KV publication. Resource cleanup cannot be disabled or deferred beyond Join.

The main payload and output count can stay identical, but the first stages omit
decode waits, so arrival/competition differs. Compare TTFT/EOF and throughput;
do not sum inter-stage differences as exclusive costs. Full-stage cleanup can
be measured separately with the existing lifecycle diagnostics;
`benchmark_stage_prepare` and `benchmark_stage_cleanup` are nested observations,
not additional end-to-end costs. Normal runs keep these probes off.
