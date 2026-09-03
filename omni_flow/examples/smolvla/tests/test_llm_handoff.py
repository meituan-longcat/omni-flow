import json

import torch

from omni_flow.examples.smolvla.role_impl.llm import (
    _snapshot_diffusion_handoff,
)


def test_diffusion_handoff_does_not_alias_temporary_graph_inputs():
    hashes = torch.tensor([11, 22, 33], dtype=torch.int64)
    valid = torch.tensor([True, False, True], dtype=torch.bool)
    params = {
        "joined_hash_ids": hashes,
        "smolvla_prefix_pad_mask": valid,
        "prefill_len": 3,
        "decode_context": "context",
        "action_seed": 7,
        "diffusion_params": '{"num_steps":2}',
    }

    handoff = _snapshot_diffusion_handoff(
        params,
        prefix_hash_ids=(11, 22, 33),
    )
    hashes.fill_(99)
    valid.logical_not_()

    assert json.loads(handoff["prefix_hash_ids"]) == [11, 22, 33]
    assert json.loads(handoff["prefix_valid_mask"]) == [True, False, True]
    assert handoff["kv_prefix_len"] == 3
