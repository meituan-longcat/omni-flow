"""Names shared by Qwen3-Omni join, RequestCache and model hooks."""

DEEPSTACK_EMBEDS_KEY = "input_deepstack_embeds"


def deepstack_layer_keys(count):
    if type(count) is not int or count < 0:
        raise ValueError("deepstack layer count must be non-negative")
    return tuple(f"{DEEPSTACK_EMBEDS_KEY}.layer.{index}" for index in range(count))


TALKER_KV_CACHE = "talker_kv_cache"

MROPE_POSITIONS_KEY = "qwen3_omni_mrope_positions"
MROPE_DECODE_BASE_KEY = "qwen3_omni_mrope_decode_base"
THINKER_ACCEPT_HIDDEN_KEY = "qwen3_omni_thinker_accept_hidden"
TALKER_MROPE_POSITIONS_KEY = "qwen3_omni_talker_mrope_positions"
TALKER_MROPE_DECODE_BASE_KEY = "qwen3_omni_talker_mrope_decode_base"
TALKER_THINKER_TOKEN_IDS_KEY = "qwen3_omni_talker_thinker_token_ids"
TALKER_THINKER_HIDDEN_KEY = "qwen3_omni_talker_thinker_hidden"
TALKER_THINKER_HIDDEN_RAW_KEY = "qwen3_omni_talker_thinker_hidden_raw"
TALKER_HIDDEN_ROW_IDX_KEY = "qwen3_omni_talker_hidden_row_idx"
TALKER_CODEC_TOKEN_IDS_KEY = "qwen3_omni_talker_codec_token_ids"
TALKER_INPUT_MODE_KEY = "qwen3_omni_talker_input_mode"

# Token-aligned Talker history modes. Prompt rows retain their original
# conditioning and are projected inside model.forward; sampled rows retain the
# already-combined autoregressive feedback embedding.
TALKER_INPUT_TEXT = 0
TALKER_INPUT_HIDDEN = 1
TALKER_INPUT_TEXT_CODEC = 2
TALKER_INPUT_FEEDBACK = 3

__all__ = [
    "DEEPSTACK_EMBEDS_KEY",
    "MROPE_DECODE_BASE_KEY",
    "MROPE_POSITIONS_KEY",
    "THINKER_ACCEPT_HIDDEN_KEY",
    "TALKER_MROPE_DECODE_BASE_KEY",
    "TALKER_MROPE_POSITIONS_KEY",
    "TALKER_THINKER_TOKEN_IDS_KEY",
    "TALKER_THINKER_HIDDEN_KEY",
    "TALKER_THINKER_HIDDEN_RAW_KEY",
    "TALKER_HIDDEN_ROW_IDX_KEY",
    "TALKER_CODEC_TOKEN_IDS_KEY",
    "TALKER_INPUT_MODE_KEY",
    "TALKER_INPUT_TEXT",
    "TALKER_INPUT_HIDDEN",
    "TALKER_INPUT_TEXT_CODEC",
    "TALKER_INPUT_FEEDBACK",
]
