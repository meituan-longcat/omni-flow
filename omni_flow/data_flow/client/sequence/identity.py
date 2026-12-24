from omni_flow.utils.hashing import hash_to_int
from omni_flow_data_flow_v2_native import derive_page_ids as _derive_page_ids

SEQUENCE_INPUT_IDS_KEY = "sequence_input_ids"
SEQUENCE_INPUT_HASH_IDS_KEY = "sequence_hash_ids"
SEQUENCE_INPUT_EMBS_KEY = "input_embs"

def gen_page_id(pre_page_id, input_ids):
    page_ids = _derive_page_ids(list(input_ids), max(1, len(input_ids)), pre_page_id)
    if not page_ids:
        raise ValueError("a content page cannot be derived from an empty row set")
    return int(page_ids[0])

def gen_page_ids(input_ids, page_size, pre_page_id=None):
    """Derive the canonical chained page IDs in the shared Rust core.

    Normalize to a list of Python integers at this boundary so LLM and both
    diffusion implementations cannot accidentally diverge on tuple/list string
    formatting. The versioned native binary identity intentionally starts a new
    cache namespace and releases the GIL for long histories.
    """
    return list(_derive_page_ids(list(input_ids), page_size, pre_page_id))

def get_hash_id(id_info, low = None, high = None):
    if low is None:
        low = 0
    if high is None:
        high = (1 << 64) - 1
    key = str(id_info)
    hash_id = hash_to_int(key, "uint64")
    hash_id = hash_id % (high - low + 1) + low
    return hash_id
