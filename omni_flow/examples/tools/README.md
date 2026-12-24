# Example tools

## ASR concurrent request client

`asr_request_concurrent.py` sends independent requests concurrently to any
OpenAI Audio Transcriptions endpoint and reports throughput plus p50/p95 latency.
It also fails when any response has an empty transcript, so it can be used as
a batching/concurrency smoke test.

```bash
python omni_flow/examples/tools/asr_request_concurrent.py \
  --audio sglang-omni/tests/data/query_to_cars.wav \
  --requests 32 \
  --concurrency 8
```

### OpenAI media response files

`openai_chat_client.iter_native_frames` materializes inline image/video data URLs
as uniquely named files. Set `OMNI_FLOW_RESPONSE_MEDIA_DIR` to retain these files
under a caller-owned output directory; the client creates the directory when
needed. Without this setting, Python's temporary directory is used. The caller
owns removal of materialized files. CI supplies a per-case directory under
`outputs/client_media`, so its existing response-path ownership checks remain
applicable without trusting arbitrary files under `/tmp`.
