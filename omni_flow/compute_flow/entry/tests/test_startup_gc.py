"""Real cyclic-GC semantics run in a child to keep pytest's heap unchanged."""
import os
import subprocess
import sys

import pytest

from omni_flow.utils.startup import startup_gc_enabled


@pytest.mark.parametrize("value", [None, 0, 1, "false", "true"])
def test_startup_gc_requires_boolean(value):
    with pytest.raises(ValueError, match="freeze_gc_on_start must be a boolean"):
        startup_gc_enabled({"freeze_gc_on_start": value})


def test_frozen_startup_does_not_disable_collection_of_new_request_cycles():
    code = '''
import gc, weakref
from omni_flow.utils.startup import freeze_startup_heap
class Request: pass
assert gc.isenabled()
before = gc.get_freeze_count()
assert freeze_startup_heap(False) is None
assert gc.get_freeze_count() == before
static = Request()
static.self = static
static_ref = weakref.ref(static)
counts = freeze_startup_heap(True)
assert counts[1] > counts[0]
assert gc.isenabled()
del static
request = Request()
request.self = request
request_ref = weakref.ref(request)
del request
gc.collect()
assert request_ref() is None
assert static_ref() is not None
gc.disable()
freeze_startup_heap(True)
assert not gc.isenabled()
'''
    subprocess.run([sys.executable, "-c", code], env=dict(os.environ), check=True)
