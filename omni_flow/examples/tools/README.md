# Example tools

## ASR concurrent request client

`asr_request_concurrent.py` sends independent requests concurrently to any
OmniFlow ASR `/request` endpoint and reports throughput plus p50/p95 latency.
It also fails when any response has an empty transcript, so it can be used as
a batching/concurrency smoke test.

```bash
python omni_flow/examples/tools/asr_request_concurrent.py \
  --audio sglang-omni/tests/data/query_to_cars.wav \
  --requests 32 \
  --concurrency 8
```
