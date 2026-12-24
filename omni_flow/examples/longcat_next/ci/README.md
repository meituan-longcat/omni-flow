# LongCat-Next CI

LongCat-Next uses the shared OmniFlow CI pipeline with two workload profiles:
`quick` and `release` (the default). Both profiles use bounded workloads and
exclude the smoke, functional, and decoder-graph stability suites by default.
Select those suites explicitly with `--suite` when needed; the selected profile
still controls their workload budgets.

## Release run

Judge services are managed centrally by `omni_flow/ci/pipeline.yaml`. Examples
do not configure judge endpoints, protocols, models, or revisions separately.

```bash
python3 -m omni_flow.ci.pipeline examples \
  --config omni_flow/ci/pipeline.yaml \
  --run-id longcat-next-inline-001 \
  --model longcat_next --tier manual \
  --workload-profile release --baseline-mode compare \
  --continue-on-failure --defer-judges
```

The pipeline normally runs managed judges automatically. To resume a retained
candidate run explicitly, use the same run id:

```bash
export NEXT_CI_RUN_ID=longcat-next-inline-001
python3 -m omni_flow.ci.managed_judges \
  --config omni_flow/ci/pipeline.yaml \
  --run-root "artifacts/ci/$NEXT_CI_RUN_ID"
```

The final report is `artifacts/ci/$NEXT_CI_RUN_ID/summary.md`.
