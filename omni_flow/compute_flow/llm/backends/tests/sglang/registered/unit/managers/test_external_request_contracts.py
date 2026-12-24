"""Real .21 configuration declarations, CLI and serialization boundaries."""

import argparse
import pickle
import pytest
from sglang.srt.server_args import ServerArgs
from sglang.srt.integration.request_bridge import validate_request_bridge_args
from types import SimpleNamespace
from unittest.mock import Mock
from sglang.srt.integration.request_groups import propagate_group_finish, retraction_unit
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.runtime_context import publish, reset_context
import msgspec
from sglang.srt.managers.io_struct import (
    BatchTokenIDOutput, BatchStrOutput, wrap_as_pickle, unwrap_from_pickle,
)
from sglang.srt.managers.multi_tokenizer_mixin import _handle_output_by_index

def test_external_fields_use_real_msgspec_and_survive_spawn_serialization():
    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    args = ServerArgs.from_cli_args(parser.parse_args([
        '--model-path', 'dummy', '--enable-request-cache',
        '--request-cache-config', '{"fields": ["hidden"]}',
        '--kv-pool-token-share', '0.5']))
    validate_request_bridge_args(args)
    decoded = pickle.loads(pickle.dumps(args))
    assert decoded.enable_request_cache
    assert decoded.request_cache_config == args.request_cache_config
    assert decoded.kv_pool_token_share == 0.5
    assert 'enable_request_cache' in ServerArgs.__struct_fields__


@pytest.mark.parametrize('share', [-1, 0, float('inf'), float('nan')])
def test_invalid_capacity_share_fails_before_engine_start(share):
    with pytest.raises(ValueError, match='positive and finite'):
        validate_request_bridge_args(ServerArgs(model_path='dummy', kv_pool_token_share=share))


def test_external_pipeline_parallel_requires_an_implemented_protocol():
    with pytest.raises(ValueError, match='explicit async_rpc_adapter'):
        validate_request_bridge_args(ServerArgs(model_path='dummy', enable_request_cache=True, pp_size=2))
    validate_request_bridge_args(ServerArgs(model_path='dummy', pp_size=2))


def test_array_is_not_an_adapter_configuration():
    with pytest.raises(ValueError, match='JSON object'):
        validate_request_bridge_args(ServerArgs(model_path='dummy', request_cache_config='[]'))


def test_invalid_explicit_adapter_is_not_a_silent_fallback(monkeypatch):
    from sglang.srt.mem_cache.request_cache import _import_request_cache
    monkeypatch.setenv('REQUEST_CACHE_MODULE_PATH', 'missing_external_adapter_for_test')
    with pytest.raises(RuntimeError, match='Cannot load configured RequestCache'):
        _import_request_cache()


def test_default_runtime_does_not_install_external_resource_owner(monkeypatch):
    from sglang.srt.mem_cache.request_cache import _import_request_cache
    monkeypatch.delenv('REQUEST_CACHE_MODULE_PATH', raising=False)
    assert _import_request_cache() is None


def test_legacy_dp_spmd_cli_preserves_no_op_configuration_contract():
    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    plain = ServerArgs.from_cli_args(parser.parse_args(['--model-path', 'dummy']))
    flagged = ServerArgs.from_cli_args(parser.parse_args(['--model-path', 'dummy', '--dp-spmd-mode']))
    assert 'dp_spmd_mode' not in ServerArgs.__struct_fields__
    assert flagged.dp_size == plain.dp_size
    assert flagged.attn_dp_size == plain.attn_dp_size


# CFG terminal and retraction contracts across the .21 request API.


def request(name, key=None, reason=None):
    req = SimpleNamespace(
        rid=name, finished_reason=reason, to_finish=None, output_ids=[1, 2],
        finished_len=None, grammar=None, beam_group=None,
        sampling_params=SimpleNamespace(max_new_tokens=10),
        get_group_specs=lambda: (key, 2 if key else None),
    )
    req.finished = lambda: req.finished_reason is not None
    req.request_finish = lambda finish_reason: setattr(req, 'to_finish', finish_reason)
    return req


def test_terminal_propagates_after_each_members_output_is_consumed():
    reason = object()
    a, b, unrelated = request('a', ('s', 'g'), reason), request('b', ('s', 'g')), request('c')
    b.grammar = SimpleNamespace(finished=False)
    propagate_group_finish([a, b, unrelated])
    assert b.finished_reason is reason and b.finished_len == 2
    assert b.grammar.finished and not unrelated.finished()
    b.output_ids.append(3)  # An overlap overshoot cannot change committed length.
    propagate_group_finish([a, b])
    assert b.finished_len == 2


def test_retraction_units_respect_scope_and_keep_queue_order():
    reqs = [request('a', ('s1', 'g')), request('b', ('s2', 'g')), request('c', ('s1', 'g'))]
    indices = [0, 1, 2]
    assert retraction_unit(indices, reqs) == [2, 0]
    assert indices == [1]


def test_actual_retraction_does_not_leave_half_group():
    publish(ServerArgs(model_path='dummy'), role='test')
    try:
        reqs = [request('a', ('s', 'g')), request('b', ('s', 'g')), request('c')]
        batch = SimpleNamespace(reqs=reqs)
        batch._get_decode_retraction_order = lambda _: [2, 0, 1]
        batch.check_decode_mem = lambda **_: True
        batch.release_req = Mock(return_value=True)
        retirer = SimpleNamespace()
        batch.filter_batch = lambda keep_indices: setattr(batch, 'reqs', [reqs[i] for i in keep_indices])
        retracted, _, aborted = ScheduleBatch.retract_decode(batch, retirer)
        assert {r.rid for r in retracted} == {'a', 'b'}
        assert [r.rid for r in batch.reqs] == ['c'] and not aborted
        assert batch.release_req.call_count == 2
    finally:
        reset_context()


def test_group_backup_failure_aborts_every_member_and_discards_successful_backup():
    from unittest.mock import patch

    publish(ServerArgs(model_path='dummy'), role='test')
    try:
        reqs = [request('a', ('s', 'g')), request('b', ('s', 'g')), request('c')]
        batch = SimpleNamespace(reqs=reqs, tree_cache=object())
        batch._get_decode_retraction_order = lambda _: [2, 0, 1]
        batch.check_decode_mem = lambda **_: True
        batch.release_req = Mock(side_effect=[True, False])
        retirer = SimpleNamespace()
        batch.filter_batch = lambda keep_indices: setattr(batch, 'reqs', [reqs[i] for i in keep_indices])
        with patch('sglang.srt.mem_cache.common.discard_kv_cache_backup') as discard:
            retracted, _, aborted = ScheduleBatch.retract_decode(batch, retirer)
        assert not retracted and [r.rid for r in batch.reqs] == ['c']
        assert {r.rid for r in aborted} == {'a', 'b'}
        assert all(r.to_finish is not None for r in aborted)
        assert discard.call_count == 2
    finally:
        reset_context()


def test_final_group_oom_aborts_instead_of_requeue_loop():
    publish(ServerArgs(model_path='dummy'), role='test')
    try:
        reqs = [request('a', ('s', 'g')), request('b', ('s', 'g'))]
        batch = SimpleNamespace(reqs=reqs)
        batch._get_decode_retraction_order = lambda _: [0, 1]
        batch.check_decode_mem = lambda **_: False
        batch.release_req = Mock(return_value=True)
        retirer = SimpleNamespace()
        batch.filter_batch = lambda keep_indices: setattr(batch, 'reqs', [reqs[i] for i in keep_indices])
        retracted, _, aborted = ScheduleBatch.retract_decode(batch, retirer)
        assert not retracted and not batch.reqs
        assert {r.rid for r in aborted} == {'a', 'b'}
        assert batch.release_req.call_count == 2
        assert all(call.kwargs == {'offload_kv': False} for call in batch.release_req.call_args_list)
    finally:
        reset_context()


# External result metadata survives actual .21 tokenizer row splitting.


@pytest.mark.parametrize('pickle_ipc', [False, True])
@pytest.mark.parametrize('output_type', [BatchTokenIDOutput, BatchStrOutput])
@pytest.mark.parametrize('payload', [None, [{'native': 'left'}, {'native': 'right'}],
                                   {'native': ['left', 'right']}])
def test_actual_output_split_preserves_external_rows(output_type, payload, pickle_ipc, monkeypatch):
    import sglang.srt.managers.io_struct as io_struct
    monkeypatch.setattr(io_struct, "_USE_PICKLE_IPC", pickle_ipc)
    kwargs = {field.name: [None, None] for field in msgspec.structs.fields(output_type)
              if field.default is msgspec.NODEFAULT and field.default_factory is msgspec.NODEFAULT}
    if 'output_ids_flat' in kwargs:
        kwargs['output_ids_flat'] = [1, 2]
    if 'output_ids_offsets' in kwargs:
        kwargs['output_ids_offsets'] = [0, 1, 2]
    wrapped = wrap_as_pickle(payload)
    output = output_type(**kwargs, rids=['left', 'right'], output_extra_infos=wrapped)
    for index in (0, 1):
        row = _handle_output_by_index(output, index)
        actual = unwrap_from_pickle(row.output_extra_infos)
        expected = (None if payload is None else {key: [value[index]] for key,value in payload.items()}
                    if isinstance(payload,dict) else [payload[index]])
        assert actual == expected
        assert row.rids == [output.rids[index]]
