"""Indivisible attention ranges use token boundaries, independently of KV pages."""
from types import SimpleNamespace

import pytest

from sglang.srt.integration.prefill_ranges import align_chunk, parse_atomic_ranges


@pytest.mark.parametrize('raw', [[(3, 3)], [(-1, 3)], [(True, 3)], [(0, 4), (3, 8)], [(4, 8), (0, 3)], [(0, 1, 2)]])
def test_rejects_invalid_attention_ranges(raw):
    with pytest.raises(ValueError):
        parse_atomic_ranges({'prefill_atomic_ranges': raw})


@pytest.mark.parametrize('prefix,proposed,available,expected', [
    (0, 7, 12, 4),  # Stop before the atomic block.
    (4, 3, 8, 6),   # Beginning at a block must include the entire block.
    (4, 3, 5, 0),   # Insufficient shared budget defers, never splits.
    (10, 2, 2, 2),
    (0, 10, 10, 10),
])
def test_chunk_boundaries_respect_atomic_attention(prefix, proposed, available, expected):
    req = SimpleNamespace(prefill_atomic_ranges=((4, 10),))
    assert align_chunk(req, prefix, proposed, available) == expected


def test_cached_prefix_inside_atomic_range_is_rejected():
    req = SimpleNamespace(prefill_atomic_ranges=((4, 10),))
    with pytest.raises(ValueError, match='cached prefix'):
        align_chunk(req, 5, 10, 10)


def test_chunk_alignment_conflict_is_not_silently_rounded_into_atomic_range():
    req = SimpleNamespace(prefill_atomic_ranges=((3, 10),))
    with pytest.raises(ValueError, match='alignment'):
        align_chunk(req, 0, 8, 8, alignment=4)


@pytest.mark.parametrize('configured,is_multimodal,transformers,rejected', [
    (-1, False, False, False),
    (0, False, False, False),
    (None, False, False, False),
    (2048, False, False, True),
    (4096, False, False, False),
    (2048, True, True, False),
])
def test_atomic_admission_uses_effective_scheduler_chunk_capacity(
    configured, is_multimodal, transformers, rejected
):
    # Execute the real initializer and admission methods: the former may
    # disable chunking, so raw ServerArgs is not the runtime capacity.
    import ast
    from contextlib import ExitStack
    from pathlib import Path
    import sglang
    from sglang.srt.managers.scheduler import MultimodalInputs, MultimodalProcessorOutput
    from sglang.srt.managers.scheduler_components.request_list import IndexedReqList, ListKind
    source = Path(sglang.__file__).parent / 'srt/managers/scheduler.py'
    tree = ast.parse(source.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Scheduler')
    methods = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in
               ('init_chunked_prefill', 'handle_generate_request', '_handle_generate_request')]
    schedule = SimpleNamespace(chunked_prefill_size=configured,
                               prefill_decode_interval=None,
                               prefill_decode_interval_min_bs=0,
                               enable_mixed_chunk=False)
    namespace = dict(ExitStack=ExitStack, MultimodalInputs=MultimodalInputs,
                     MultimodalProcessorOutput=MultimodalProcessorOutput,
                     IndexedReqList=IndexedReqList, ListKind=ListKind,
                     get_schedule=lambda: schedule,
                     get_resolved_model_impl=lambda _: 'transformers' if transformers else 'native',
                     ModelImpl=SimpleNamespace(TRANSFORMERS='transformers'),
                     logger=SimpleNamespace(warning=lambda _: None))
    module = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0), *methods], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(source), 'exec'), namespace)
    errors, admitted = [], []
    scheduler = SimpleNamespace(model_config=SimpleNamespace(is_multimodal=is_multimodal),
        _abort_chunked=lambda *args, **kwargs: None,
        _reject_prepared_request=lambda *args: errors.append(args),
        request_bridge=SimpleNamespace(admit=lambda req: admitted.append(req) or False))
    namespace['init_chunked_prefill'](scheduler)
    scheduler._handle_generate_request = namespace['_handle_generate_request'].__get__(scheduler)
    req = SimpleNamespace(input_extra_infos={'prefill_atomic_ranges': [(1, 2656)]},
                          session_params=None, session_id=None, mm_inputs=None)
    namespace['handle_generate_request'](scheduler, req)
    assert bool(errors) is rejected
    assert bool(admitted) is not rejected
    if rejected:
        assert errors[0][2] == 400
        assert 'atomic range exceeds' in errors[0][1]


@pytest.mark.parametrize('prefix,budget,expected_end', [
    (6429, 8192, 10530),
    (10530, 8192, 15651),
    (10530, 4096, None),
])
def test_continuing_prefill_preserves_atomic_block_and_budget(prefix, budget, expected_end):
    from sglang.srt.managers.schedule_policy import PrefillAdder

    class Request(SimpleNamespace):
        @property
        def extend_len(self):
            return self.extend_end - self.prefix_len

    req = Request(prefix_len=prefix, full_untruncated_fill_ids=list(range(15651)),
                  prefill_atomic_ranges=((10530, 15651),), extend_end=None,
                  sampling_params=SimpleNamespace(max_new_tokens=32), retracted_stain=False,
                  beam_group=None)
    charges = []
    adder = SimpleNamespace(
        dllm_config=None, rem_chunk_tokens=budget, kv_shard_granule=0,
        prefill_delayer_single_pass=None, chunked_req_limit=None,
        memory_budget=SimpleNamespace(available_chunk_tokens=lambda limit: limit,
                                      fit_chunk=lambda req, **kw: kw['chunk_limit']),
        _swa_new_tokens=lambda req: 0,
        _request_slot_reserve_for_req=lambda req, **kw: 0,
        _request_rows_for_req=lambda req: 1,
        _kv_shard_reserve_scratch=lambda **kw: True,
        _mamba_gap_budget_for_req=lambda req: 0,
        _state_slots_for_req=lambda req: 0,
        mamba_chunk_grid=1,
        _update_prefill_budget=lambda *args, **kw: charges.append((args, kw)),
        grid_continuation_limit=lambda limit, remaining: limit,
        floor_chunked_tokens=lambda tokens, remaining: tokens,
        can_run_list=[], exact_chunk_fill=False, chunked_req_waits=False,
    )
    adder._add_chunked_req = PrefillAdder._add_chunked_req.__get__(adder)
    result = PrefillAdder.add_chunked_req(adder, req)
    assert req.extend_end == expected_end
    if expected_end is None:
        assert result is req and not charges and not adder.can_run_list
    else:
        assert adder.can_run_list == [req]
        assert charges[0][0][1] == expected_end - prefix <= budget
        assert (result is req) == (expected_end < len(req.full_untruncated_fill_ids))
