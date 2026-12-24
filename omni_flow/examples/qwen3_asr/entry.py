"""ASR startup declarations; result retention and decoding execute in Rust."""
from omni_flow.compute_flow.entry import AsrEntry, build_asr_output_protocols


class Entry(AsrEntry):
    OUTPUT_PROTOCOLS = build_asr_output_protocols(
        timestamp_json_prefix="qwen3-asr-timestamps-json:",
        allow_unprefixed_timestamps=False,
        timestamp_constants={"timestamp_unit": "ms"},
    )
    MODEL_IDS = ("qwen3-asr-chat", "qwen3-asr-realtime")
