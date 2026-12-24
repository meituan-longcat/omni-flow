"""Compare actual Rust-backed initialization with the fixed Python production baseline.

This is local cursor arithmetic parity, not model/IO completion validation.
"""
import hashlib
import os
from pathlib import Path
import threading
from types import SimpleNamespace
from unittest.mock import Mock
import pytest
from omni_flow_data_flow_v2_native import NativeGenerationBookkeeping
from omni_flow.data_flow.client.protocol.allocation import PageSlotAssignment

FIXTURE = Path(__file__).parent / 'fixtures/python_allocation_init_e7078497.txt'
SOURCE = FIXTURE.read_text()
assert hashlib.sha256(SOURCE.encode()).hexdigest() == '340e69b7fb873aa2bdbf3d1e9f32d4540dd3586c4ef44fd7f1caacfc0041be67'
ns = dict(threading=threading, os=os, logger=Mock())
exec(compile(SOURCE, str(FIXTURE), 'exec'), ns)
Reference = ns['Reference']
ROWS = ('slots', 'all_full_paged_hash_ids', 'last_hash_ids', 'pending_prefill_pages', 'unmatch_slots')
SCALARS = ('match_full_pages', 'last_page_id', 'next_unmatch_idx', 'prefill_hash_prefix_len',
    'kv_session_offset', 'history_write_cursor', '_verified_kv_len', '_expected_history_end',
    '_expected_kv_end', 'pending_history_hash', '_terminal_publication_submitted')

@pytest.mark.parametrize('page_size,total,read,cow', [
    (size,total,read,cow) for size in (1,4,16) for total in (0,1,4,5,16,19)
    for read in sorted(set((0,total//size))) for cow in (False,True)])
def test_allocation_initialization_matches_original_python(page_size,total,read,cow):
    # Both read-only aligned prefixes and writable COW/private suffixes use the
    # same admitted slot order; IDs may span the unsigned 64-bit domain.
    assignment=PageSlotAssignment(tuple(range(read)), 100 if cow else None, (101,102,103))
    prepared=SimpleNamespace(assignment=assignment,
        content_page_ids=[2**63+i for i in range(total//page_size+1)],
        slots_by_rank={'0':list(assignment.position_slots)},
        slots_by_pool={'pool':list(assignment.position_slots)},
        hash_ids=list(range(total)),kv_hit_len=read*page_size)
    plan=SimpleNamespace(prefill_len=total,enable_kv_publish=True,enable_history_append=True,
        prepared_sequence=prepared,hash_tail=list(range(total-total%page_size,total)),prefix_len=read*page_size)
    backend=SimpleNamespace(kv_page_size=page_size,memory_manager=SimpleNamespace(backend_version='v2'),
        _engine_adapter=SimpleNamespace(kv_content_lookahead=1))
    old=Reference(backend,plan,'session','request')
    new=NativeGenerationBookkeeping.from_allocation(
        prefill=total, page_size=page_size,
        assignment=(list(assignment.read_slots),assignment.cow_slot,list(assignment.private_slots)),
        page_ids=prepared.content_page_ids, tail=plan.hash_tail, dependencies=prepared.hash_ids,
        ranks=prepared.slots_by_rank, pools=prepared.slots_by_pool)
    for name in ROWS:
        assert list(new.get(name)) == getattr(old,name), name
    for name in SCALARS:
        assert new.get(name) == getattr(old,name), name
    assert list(new.get('_dependency_hash_rows')) == old._dependency_hash_rows
    assert new.get('rank_slots_by_rank') == old.rank_slots_by_rank
    assert new.get('slots_by_pool') == old.slots_by_pool

@pytest.mark.parametrize('layout', ['opaque_slots','unallocated'])
def test_non_token_page_layout_matches_original_python(layout):
    prepared=SimpleNamespace(allocation_layout=layout,slots_by_pool={'arena':[4]})
    plan=SimpleNamespace(prefill_len=7,enable_kv_publish=False,enable_history_append=True,prepared_sequence=prepared)
    backend=SimpleNamespace(kv_page_size=4,memory_manager=SimpleNamespace(backend_version='v2'))
    old=Reference(backend,plan,'session','request')
    new=NativeGenerationBookkeeping.from_allocation(
        prefill=plan.prefill_len, page_size=backend.kv_page_size, assignment=None,
        page_ids=[], tail=[], dependencies=None,
        pools=prepared.slots_by_pool if layout=='opaque_slots' else None)
    for name in ROWS:
        assert list(new.get(name)) == getattr(old,name), name
    for name in SCALARS:
        assert new.get(name) == getattr(old,name), name
    assert new.get('slots_by_pool') == old.slots_by_pool
