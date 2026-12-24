"""Metadata copy isolation on the scheduler bridge."""


def test_metadata_copy_memo_does_not_pin_native_leaf_until_cyclic_gc():
    import gc
    import weakref
    from sglang.srt.integration.metadata import copy_metadata

    class View:
        pass

    enabled = gc.isenabled()
    gc.disable()
    try:
        view = View()
        reference = weakref.ref(view)
        source = {'runtime': {'views': [view]}}
        result = copy_metadata(source)
        del view, source, result
        assert reference() is None
    finally:
        if enabled:
            gc.enable()
