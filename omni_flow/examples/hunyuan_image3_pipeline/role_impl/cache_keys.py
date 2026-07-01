"""HunyuanImage-3-specific ``history_info`` side-channel axis keys.

These two ``request_cache`` axes are written by HunyuanImage-3's
``prefix_matching`` and read back by the model forward path / attention
backend. They are NOT generic (text-only LLMs and other multimodal models
never register them), so they live here next to the HunyuanImage-3 role
implementation rather than in the shared
``omni_flow.compute_flow.utils.gen_page_ids`` (which keeps only the
universal ``history_input_ids`` / ``history_input_hash_ids`` /
``history_input_embs`` axes).

This module is a **leaf** — it imports nothing from omni_flow — so both the
LLM backend (``hunyuan_image3_llm.py``) and the modeling forward path
(``modeling/hunyuan_image3.py``) can import the keys without creating a
backend↔modeling cycle.
"""

# Per-token mRoPE positions (t, h, w) for HunyuanImage-3 2D rotary.
# Text / audio tokens use the trivial 1-D layout (t = h = w = global
# token index); image-region tokens use the 2-D grid coords (y, x)
# centered inside the region. prefix_matching builds the final ints
# at write time so the model's forward path can treat positions as a
# read-only side channel — no per-forward recomputation, no
# chat-template-side global parameter for region (h, w). Layout: 3
# int32 per token = [t, h, w]. Optional axis: only LLM Roles that opt
# in via emit_recompute_frame register it.
HISTORY_INPUT_POSITIONS_KEY = "history_input_positions"

# Per-token image-block id (1 int32 per token) for HunyuanImage-3
# ``joint_full`` attention. text / audio / decode tokens get ``-1``;
# tokens belonging to a cond-image block (vae + vit segments of the same
# image) share a non-negative id so the attention backend can promote
# intra-block attention to full / bidirectional while keeping causal
# everywhere else. prefix_matching writes it at page time alongside
# ``history_input_positions``; the triton extend backend reads it from
# ``forward_batch.request_cache_input`` (via the extend_custom_mask
# registry) to build a custom_mask. Optional axis: only LLM Roles that
# opt in via emit_recompute_frame register it.
HISTORY_IMAGE_BLOCK_ID_KEY = "history_image_block_id"
