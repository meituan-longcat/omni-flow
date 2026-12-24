"""Compare native emission against the pre-migration Python reference block.

The fixture is verbatim from e70784971e7ca0dc55abf91b4453f3209b42bac0,
llm_backend.py::_generate_admitted, _finish_merged through native_pd_bootstrap.
Only the frame assembly boundary is exercised: these are not MM fence/model CI.
"""
import hashlib
import itertools
import textwrap
from pathlib import Path
from types import MethodType, SimpleNamespace
from typing import Any, Dict, Optional

import pytest
import torch
import omni_flow_data_flow_v2_native as native
from omni_flow.compute_flow.llm import llm_backend

BASE = Path(__file__).parent / 'fixtures/python_generate_emission_e7078497.txt'
REFERENCE = BASE.read_text()
assert hashlib.sha256(REFERENCE.encode()).hexdigest() == 'f5636ffc6b5a7973f6cd4c06d0b3467af4eed7fa0d1e6159d4cd54fda377c971'
REFERENCE = compile(REFERENCE, str(BASE), 'exec')


def backend(triggers, custom):
    be = object.__new__(llm_backend.SglangBackend)
    be._trigger_token_map = triggers
    be._trigger_finish_reason_prefix = 'trigger_'
    # The old default hook belongs to this frozen reference, not the migrated
    # production backend. Rust emission below performs the actual new mapping.
    def default_hook(self, token, frame, inputs, all_tokens):
        field = self._trigger_token_map.get(token)
        if field is not None:
            frame[field] = token
        return field
    be._on_trigger_token = MethodType(default_hook, be)
    if custom:
        def hook(self, token, frame, inputs, all_tokens):
            field = self._trigger_token_map.get(token)
            if field is not None:
                # A genuine business override sees compute fields and the full
                # accepted batch before terminal fields are inserted.
                frame[field] = {'token': token, 'all': list(all_tokens),
                                'finish_before': frame.get('finish'),
                                'compute_before': frame.get('payload').tolist()}
            return field
        be._on_trigger_token = MethodType(hook, be)
    return be


def comparable(value):
    if isinstance(value, torch.Tensor):
        return (str(value.dtype), value.tolist(), getattr(value, '__data_flow_v2_completed_output__', False))
    if isinstance(value, dict):
        return {key: comparable(item) for key, item in value.items() if key != 'kv_prefix_len'}
    if isinstance(value, list):
        return [comparable(item) for item in value]
    return value


@pytest.mark.parametrize('prefill,intermediate,suppress', list(itertools.product([False,True],repeat=3)))
@pytest.mark.parametrize('budget', [-1,0,1,5])
@pytest.mark.parametrize('trigger_field,custom', [(None,False),('handoff',False),('finish',False),('output_tokens',False),('step',False)])
def test_production_output_frames_match_python_baseline(prefill,intermediate,suppress,budget,trigger_field,custom):
    triggers = {7: trigger_field} if trigger_field is not None else {}
    policy = SimpleNamespace(prefill_len=9, max_new_tokens=budget,
        is_prefill_role=prefill, is_intermediate_frame=intermediate, suppress_fake_token=suppress)
    common = dict(Optional=Optional,Dict=Dict,Any=Any,p=policy,input_params={},
        decode_start_step=9,_tl_output_tokens=0,_tl_on=False,_trigger_fired_field=None)
    old = dict(common, self=backend(triggers,custom), full_output_tokens_acc=[])
    new = dict(common, self=backend(triggers,custom),_native_default_trigger=not custom,
        output_emission=native.NativeGenerationEmission(9,budget,prefill,intermediate,suppress,triggers if not custom else None))
    previous = ''
    for ids, text, finished in [([2,3],'你🙂',False),([], '你🙂好',False),([4],None,False),([7,8],'你🙂好！',True)]:
        ids = [] if suppress else ids
        for env in (old,new):
            env.update(output_ids=ids,output_len=len(ids), output={'text':text},
                finish_type='length' if finished else '', output_list=[],
                server_tensor={'payload':torch.arange(len(ids)).reshape(-1,1)})
        old['text_delta'] = (text if isinstance(text,str) else previous)[len(previous):]
        new['output_step_end'] = new['decode_start_step'] + len(ids)
        exec(REFERENCE,old)
        frame, _, step, merged, trigger, completion = new['output_emission'].observe(
            ids, new['output_step_end'], text, finished)
        new['decode_start_step'] = step
        new['_finish_merged'] = merged
        if frame is not None:
            if ids:
                for name, tensor in new['server_tensor'].items():
                    completed = tensor[:len(ids)]
                    completed.__data_flow_v2_completed_output__ = True
                    frame[name] = completed
            if trigger is not None:
                field, token = trigger
                frame[field] = token
                new['_trigger_fired_field'] = field
                if not new['finish_type']:
                    new['finish_type'] = new['self']._trigger_finish_reason_prefix + field
            if completion is not None:
                frame.update(completion)
            new['output_list'].append(frame)
        for field in ('output_list','decode_start_step','_trigger_fired_field','_finish_merged','finish_type'):
            assert comparable(new[field]) == comparable(old[field]), field
        assert new['output_emission'].tokens() == old['full_output_tokens_acc']
        previous = text if isinstance(text,str) else previous
        if old['finish_type']:
            break


@pytest.mark.parametrize("bound", [False, True])
def test_adapter_cannot_fall_back_to_python_generate_or_cancel(bound):
    from omni_flow.compute_flow.llm.backends.sglang.engine import SglangEngineAdapter
    class ForbiddenEngine:
        _native_rpc_transport = None
        def __getattr__(self, name):
            raise AssertionError(f"legacy Python engine accessed: {name}")
    adapter = SglangEngineAdapter(ForbiddenEngine(), generate_admission=object() if bound else None)
    for name in ("generate", "abort_request", "external_forward", "embedding_lookup", "prepare_held_writers",
                 "drain_request", "request_state", "forget_finished_request"):
        assert not hasattr(adapter, name)
