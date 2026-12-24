# Hunyuan CI fixtures

The T2I-CompBench workload retains 12 samples by default, using the official
dataset's category-balanced order with one explicit replacement:

| Removed sample | Replacement sample |
|---|---|
| `t2i-compbench-shape-0001`: a pentagonal stop sign and a spherical traffic light | `t2i-compbench-shape-0004`: a cubic block and a cylindrical bottle |

The traffic-light fixture produced unstable shape judgments across environments:
a spherical rear housing and rectangular front panels make the expected shape
ambiguous. The replacement keeps shape recognition coverage with clearer object
boundaries. Its original dataset ID, source row, and ID-derived seed are retained.
The removed sample is excluded, and the replacement occurs only once even when
requesting a larger subset. Other benchmark consumers retain the official order
unless they explicitly pass `--replace-sample`.

Generation settings, concurrency, sample limit, and judge thresholds are unchanged.
Historical artifacts and baselines still describe their original sample selection;
they must not be relabeled as results for the replacement fixture.
