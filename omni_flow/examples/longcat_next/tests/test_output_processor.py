from pathlib import Path
from types import SimpleNamespace

import torch

from omni_flow.examples.longcat_next.longcat_next_modules.context import (
    LongcatOOverEmbContext,
)
from omni_flow.examples.longcat_next.longcat_next_modules.output_processor import (
    LongcatOOverEmbOutputProcessor,
)
from omni_flow.examples.longcat_next.longcat_next_modules.state_machine import (
    StateEnum,
)


def test_repetition_penalty_ignores_control_ids_outside_codebook():
    processor = LongcatOOverEmbOutputProcessor.__new__(
        LongcatOOverEmbOutputProcessor
    )
    scores = torch.tensor([[2.0, -4.0, 6.0, 8.0]])
    # Includes duplicates, negative sentinels, and shared-vocabulary control ids.
    history = torch.tensor([[1, 1, -999997, 131108]])

    result = processor.process_repetition_penalty(
        history, scores, torch.tensor([[2.0]])
    )

    assert torch.equal(result, torch.tensor([[2.0, -8.0, 6.0, 8.0]]))


def test_cached_intermediate_frame_lazily_initializes_state_machine_once():
    context = LongcatOOverEmbContext.__new__(LongcatOOverEmbContext)
    context.sm_dict = {}
    request = SimpleNamespace(
        rid="cached-request",
        input_extra_infos={"gen_image": False, "gen_audio": False},
    )
    batch = SimpleNamespace(reqs=[request])

    # A request-cache hit can skip the normal extend-model callback. Sampling
    # must still initialize the model-specific state instead of crashing.
    assert context.check_text_generation_only_in_batch(batch) is True
    first = context.sm_dict[request.rid]
    assert first.get_state() is StateEnum.GEN_TEXT_STAGE

    # A later materialized extend/decode frame reuses, rather than resets, it.
    assert context.check_text_generation_only_in_batch(batch) is True
    assert context.sm_dict[request.rid] is first


def _sampling_request(rid, *, seed=None, output_count=0):
    return SimpleNamespace(
        rid=rid,
        output_ids=[1] * output_count,
        sampling_params=SimpleNamespace(
            top_k=1024,
            top_p=0.75,
            temperature=0.5,
            repetition_penalty=1.0,
            sampling_seed=seed,
        ),
        input_extra_infos={},
    )


def test_multimodal_sampling_seed_and_position_are_request_local():
    processor = LongcatOOverEmbOutputProcessor.__new__(
        LongcatOOverEmbOutputProcessor
    )
    processor.codebook_sizes = [8192] * 8
    first = _sampling_request("request-a", seed=1234, output_count=7)
    second = _sampling_request("request-b", seed=5678, output_count=3)

    values = processor.process_forward_batch_requests(
        SimpleNamespace(reqs=[first, second]), torch.device("cpu")
    )
    reordered = processor.process_forward_batch_requests(
        SimpleNamespace(reqs=[second, first]), torch.device("cpu")
    )

    assert values[-2].tolist() == [1234, 5678]
    assert values[-1].tolist() == [56, 24]
    assert reordered[-2].tolist() == [5678, 1234]
    assert reordered[-1].tolist() == [24, 56]


def test_multimodal_sampling_without_explicit_seed_is_stable_per_rid():
    processor = LongcatOOverEmbOutputProcessor.__new__(
        LongcatOOverEmbOutputProcessor
    )
    processor.codebook_sizes = [8192] * 8
    request = _sampling_request("stable-request")

    first = processor.process_forward_batch_requests(
        SimpleNamespace(reqs=[request]), torch.device("cpu")
    )[-2]
    second = processor.process_forward_batch_requests(
        SimpleNamespace(reqs=[request]), torch.device("cpu")
    )[-2]

    assert first.tolist() == second.tolist()
    assert 0 <= first.item() < 2**63


def test_image_ci_request_passes_a_sample_specific_seed():
    script = (
        Path(__file__).resolve().parents[1] / "request" / "request_img_gen.sh"
    ).read_text(encoding="utf-8")

    assert 'LONGCAT_NEXT_SAMPLING_SEED:-$((424242 + REQUEST_ID))' in script
    assert '"sampling_seed": ${SAMPLING_SEED}' in script


def test_tts_ci_request_uses_the_reviewed_sample_seed_catalog():
    root = Path(__file__).resolve().parents[1]
    script = (root / "request" / "request_aud_tts.sh").read_text(
        encoding="utf-8"
    )
    seeds = [
        int(line)
        for line in (root / "ci" / "cases" / "tts_sampling_seeds.txt")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]

    assert len(seeds) == 16
    assert len(set(seeds)) == 16
    assert all(0 <= seed < 2**63 for seed in seeds)
    assert "LONGCAT_NEXT_TTS_SEED_CATALOG" in script
    assert '"sampling_seed": ${SAMPLING_SEED}' in script


def test_text_sampling_preserves_framework_publication_receipts():
    processor = LongcatOOverEmbOutputProcessor.__new__(LongcatOOverEmbOutputProcessor)
    processor.codebook_sizes = [8] * 8
    processor.ctx = SimpleNamespace(check_text_generation_only_in_batch=lambda batch: True)
    receipts = {
        "native_prefill_end": 64,
        "native_prefill_publications": [31],
        "native_sequence_producer": "retained-request-writer",
        "native_sequence_slots": [5],
        "native_sequence_end": 65,
    }
    req = SimpleNamespace(output_extra_info=receipts)
    batch = SimpleNamespace(reqs=[req], batch_size=1)
    logits = SimpleNamespace(hidden_states=torch.ones(1, 4))
    ids = torch.tensor([3])

    assert processor.forward(forward_batch=batch, text_logits_output=logits,
                             sample_func=lambda *_: ids) is logits
    assert req.output_extra_info is receipts
    assert receipts["native_prefill_publications"] == [31]
    assert receipts["native_sequence_producer"] == "retained-request-writer"
    assert batch.next_token_ids is ids
