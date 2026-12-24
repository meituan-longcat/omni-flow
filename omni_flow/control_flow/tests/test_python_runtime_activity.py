"""Original idle-wait races run against the native await-resumption adapter."""
from test_python_roles import BLOCK_OLD, run_python


def test_original_activity_waiter_cancellation_and_readmission_assertions():
    run_python(BLOCK_OLD + '''
import ast,asyncio
from pathlib import Path
import pytest
from omni_flow.control_flow.tests.runtime_diagnostics import ActivityLedger
path=Path('omni_flow/control_flow/tests/fixtures/reference_cases/test_runtime_ledgers.py')
names={'test_activity_without_waiters_needs_no_notification_event',
       'test_activity_first_waiter_cancellation_allows_later_waiters',
       'test_activity_waiters_recheck_idle_after_new_admission'}
nodes=[node for node in ast.parse(path.read_text()).body
       if isinstance(node,ast.FunctionDef) and node.name in names]
exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),globals())
for name in sorted(names): globals()[name]()
''')


def test_original_gc_admission_fast_path_fifo_and_cross_loop_assertions():
    run_python(BLOCK_OLD + '''
import ast,asyncio,threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pytest
from omni_flow.control_flow.tests.runtime_diagnostics import GCScheduler
path=Path('omni_flow/control_flow/tests/fixtures/reference_cases/test_execution_lifecycle.py')
names={'test_uncontended_admission_does_not_yield',
       'test_fifo_admission_survives_queued_cancellation',
       'test_admission_can_be_released_from_another_loop'}
nodes=[node for node in ast.parse(path.read_text()).body
       if isinstance(node,ast.FunctionDef) and node.name in names]
exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),globals())
test_uncontended_admission_does_not_yield()
test_fifo_admission_survives_queued_cancellation(False)
test_fifo_admission_survives_queued_cancellation(True)
test_admission_can_be_released_from_another_loop()
''')
