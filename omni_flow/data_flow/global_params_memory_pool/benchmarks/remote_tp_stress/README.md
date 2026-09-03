# Remote TP stress benchmark

The default mode drives the complete production two-phase requester/provider
`REMOTE_COPY_TO` lifecycle. It verifies placement selection, provider-side
sender permutation, receiver permutation, fixed staging, token binding and
cleanup with an in-process CPU loopback transport.

```bash
bash omni_flow/data_flow/global_params_memory_pool/benchmarks/remote_tp_stress/run.sh \
  --iterations 500 \
  --concurrency 16 \
  --device cpu \
  --wave-interval-ms 5 \
  --output /tmp/remote_tp_stress.json
```

The default cases are `tp1_to_1`, `tp1_to_2`, `tp2_to_1`, `tp2_reorder`,
`tp2_to_4` and `tp4_to_2`. Every operation validates all semantic sub-name and
slice-label atoms. A successful exit also requires:

- no target tensor or staging lease before scheduler admission;
- no fixed-staging lease or quarantine after the wave;
- no live scheduler worker after shutdown;
- no failed data-correctness checks.

The default JSON reports `transport=full_two_phase_loopback` and records the
executed placement per TP case. Expected defaults are direct for TP1→1,
sender-side for TP1→2 and TP2→4, and receiver-side for TP2→1, TP2 reorder and
TP4→2. The result is gated on fixed-staging leases/quarantine, provider slot
pins, admission tokens, provider metadata locks and scheduler workers all
draining to zero.

This is still a local `ctypes.memmove`, not NIC/RDMA. To pressure only the
fixed-staging/runtime permutation path on CUDA, select it explicitly:

```bash
bash omni_flow/data_flow/global_params_memory_pool/benchmarks/remote_tp_stress/run.sh \
  --transport loopback_staging_copy \
  --device cuda:0 \
  --iterations 500 \
  --concurrency 16
```

That mode reports `transport=loopback_staging_copy`; use the multi-host service
benchmark for real transport throughput.
