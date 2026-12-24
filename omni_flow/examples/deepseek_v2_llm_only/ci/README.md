# PD CI selection

For an existing Redis resource service shared by the P/D resource groups, set
`OMNI_FLOW_PD_REDIS_SERVICE`, `OMNI_FLOW_PD_REDIS_PORT`,
`OMNI_FLOW_PD_REDIS_SENTINEL_PORT`, `OMNI_FLOW_PD_REDIS_STATE_DIR` and
`OMNI_FLOW_PD_REDIS_PASSWORD` to the provisioned service's settings on both hosts.
The launcher uses the shared Redis manager to verify synchronized membership and
replica-acknowledged writes, then supplies Sentinel discovery to model workers.
Topology port offsets do not change that service's port. Stopping an individual
model deployment leaves the independently owned Redis service running.

The regular manifest selects nine representative topologies instead of the full
28-entry launcher catalog. This reduces repeated deployment and four-run workloads;
it does not assert equivalent exhaustive coverage or change any quality/performance gate.

| Topology | Distinct risk |
| --- | --- |
| p2dpa2_x2 | Two single-GPU P replicas, one per host; one attention-DP2 D group spanning both hosts, one GPU per host |
| p1d1 | Basic P/D transfer and state lifecycle |
| p1d2, p2d1 | Service-replica fan-out/fan-in (not TP widths) |
| pp2_to_pp2 | Pipeline stages at both ends; known numerical failure retained |
| pp2_to_dpa2, dpa2_to_pp2 | Pipeline ownership versus selected attention-DP replica, both directions |
| dpa2_to_cp2, cp2_to_dpa2 | Replica selection versus token partitioning, both directions |

PP suites remain `preflight_only`: their declarations are not runtime qualification.
Every retained suite preserves the original accuracy, state, stress and performance
assertions. DP/CP partition the TP launch width; GPU counts must not multiply these axes again.

PP↔CP, DP↔DP and CP↔CP are removed from the regular manifest, not from the launcher.
The original 27 catalog entries retain their port offsets; the cross-node DP case is appended. Use `run_pd.sh`'s topology option
for focused investigations, including TP1↔TP2/TP2↔TP2, single↔PP2 and single→DCP2.
Re-run relevant omitted directions when layout projection, rank routing, transfer or
physical-completion contracts change. This reduced matrix does not certify those directions.

Historical numerical failures (single→PP2, PP2→single, PP2→PP2, single→DCP2)
remain open; see [.agents/plans/ci-status.md](../../../../.agents/plans/ci-status.md).
Do not treat removing a regular suite as fixing a failure. The cross-node DP suite explicitly exercises independent attention-DP domains on separate MMs.
Its runtime qualification remains pending until physical placement, KV receipts, quality and cleanup gates pass.
The mixed-host layout keeps a 4 GiB Tmp budget per host by assigning 2 GiB to each
of its two MMs; other topologies retain 4 GiB per MM. Global CPU cache ratios,
canonical page size and measured workload remain the same.

## Cross-host Data Flow qualification

Run the selected remote PD suite with `OMNI_FLOW_VERIFY_REMOTE_BYTES=1` set before
deployment starts. The KV state case preserves `pd_transfer_integrity.json`
alongside its own state report, including when the model output check fails.
Passing requires a real remote read, content verification for every observed
successful remote publication, and a Host reference check for any layout
reordering. Repeat with verification disabled to compare performance with the
existing baseline. See [PD deployment](../../../deploy/launch/PD_DEPLOYMENT.md#pd-传输完整性验收).
