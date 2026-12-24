"""Native reservation ownership across SDK waiter cancellation and handoff."""
from test_python_roles import BLOCK_OLD, run_python


def test_owned_admission_cancellation_releases_only_its_reserved_generation():
    run_python(BLOCK_OLD + '''
import asyncio, json
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.protocol import RequestKey
async def main():
    admission=native().RoleAdmission(1,-1,True)
    first=RequestKey('session','first'); second=RequestKey('session','second')
    first_future=admission.admit_owned(first,'graph')
    first_grant=(await asyncio.wrap_future(first_future))
    admission.commit_context(first,first_grant['generation'])
    pending=admission.admit_owned(second,'graph')
    assert not pending.done() and admission.pending_count==1
    duplicate=admission.admit_owned(second,'graph')
    try: await asyncio.wrap_future(duplicate)
    except RuntimeError as error: assert 'duplicate' in str(error)
    else: raise AssertionError('duplicate reservation accepted')
    assert admission.retained_count==2 and admission.pending_count==1
    pending.cancel()
    assert admission.retained_count==1 and admission.pending_count==0
    assert admission.active_request_count==1
    assert admission.release(first,first_grant['generation'])
    assert admission.retained_count==admission.active_request_count==0
asyncio.run(main())
''')


def test_owned_ready_admission_is_retired_if_no_context_accepts_handoff():
    run_python(BLOCK_OLD + '''
import asyncio, gc, json
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.protocol import RequestKey
async def main():
    admission=native().RoleAdmission(1,-1,True)
    request=RequestKey('session','unaccepted')
    reservation=admission.admit_owned(request,'graph')
    grant=(reservation.result())
    assert admission.retained_count==admission.active_request_count==1
    del reservation
    gc.collect()
    assert admission.retained_count==admission.active_request_count==0
    replacement=admission.admit_owned(request,'graph')
    fresh=(replacement.result())
    assert fresh['generation']!=grant['generation']
    assert admission.abort_uncommitted(request)
asyncio.run(main())
''')


def test_committed_context_keeps_native_admission_after_sdk_future_collection():
    run_python(BLOCK_OLD + '''
import asyncio, gc, json
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.protocol import RequestKey
async def main():
    admission=native().RoleAdmission(1,-1,True)
    request=RequestKey('session','accepted')
    reservation=admission.admit_owned(request,'graph')
    grant=(reservation.result())
    admission.commit_context(request,grant['generation'])
    del reservation
    gc.collect()
    assert admission.retained_count==admission.active_request_count==1
    assert admission.release(request,grant['generation'])
    assert admission.retained_count==admission.active_request_count==0
asyncio.run(main())
''')
