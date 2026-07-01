from omni_flow.utils.utils import hash_to_int

HISTORY_INPUT_IDS_KEY = "history_input_ids"
HISTORY_INPUT_HASH_IDS_KEY = "history_input_hash_ids"
HISTORY_INPUT_EMBS_KEY = "history_input_embs"

def gen_page_id(pre_page_id, input_ids):
    key = f"{pre_page_id}-{input_ids}"
    return hash_to_int(key, "uint64")

def gen_page_ids(input_ids, page_size, pre_page_id=None):
    page_ids = []
    for i in range(0, len(input_ids), page_size):
        page_ids.append(gen_page_id(page_ids[-1] if len(page_ids) > 0 else pre_page_id, input_ids[i:i+page_size]))
    return page_ids

def get_hash_id(id_info, low = None, high = None):
    if low is None:
        low = 0
    if high is None:
        high = (1 << 64) - 1
    key = str(id_info)
    hash_id = hash_to_int(key, "uint64")
    hash_id = hash_id % (high - low + 1) + low
    return hash_id