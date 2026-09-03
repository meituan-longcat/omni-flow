# LlamaMoE-ASR

This example runs the shared batched audio encoder role with the LlamaMoE-ASR
decoder. Use `start.sh` for the GPU profile or `start_npu.sh` for the Ascend NPU
profile. `ASR_GRAPH_MODE=history` selects the history-aware graph; the default
is stateless.

```bash
bash omni_flow/examples/llama_moe_asr/start.sh
bash omni_flow/examples/llama_moe_asr/request.sh /data/sample.wav
```

## Web UI

After the ASR service is ready, start the shared UI:

```bash
bash omni_flow/deploy/webui/start.sh
```

The example-owned `webui/model.yaml` declares two tabs:

- **Chat** transcribes one uploaded or recorded clip.
- **Realtime (VAD)** records continuously and queues a complete WAV whenever
  browser VAD detects a pause.

Realtime currently performs one encoder/decoder request per VAD segment. Its
thresholds and maximum segment duration are controlled by `webui/model.yaml`.
See `MIGRATION.md` for implementation and migration details.
