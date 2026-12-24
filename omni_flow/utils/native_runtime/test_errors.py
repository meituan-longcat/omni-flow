"""Native exception snapshots must not retain completed caller frames."""
import gc
import weakref

import pytest

from omni_flow.utils.native_runtime.errors import detached_error, clear_completed_frames


class SlotError(Exception):
    __slots__ = ('code',)

    def __setstate__(self, state):
        values, slots = state
        self.__dict__.update(values)
        self.code = slots['code']

    def __reduce_ex__(self, protocol):
        return type(self), self.args, (self.__dict__, {'code': self.code})


class StatefulError(Exception):
    def __setstate__(self, state):
        self.code = state['code'] + 1

    def __reduce_ex__(self, protocol):
        return type(self), self.args, {'code': self.code}


class CopyError(Exception):
    def __copy__(self):
        return type(self)('copied')


@pytest.mark.parametrize('kind', [ValueError, OSError, SlotError, StatefulError, CopyError])
def test_snapshot_preserves_exception_protocol(kind):
    source = kind('detail')
    source.code = 7
    source.add_note('diagnostic')
    result = detached_error(source)
    assert type(result) is kind and result is not source
    if kind is CopyError:
        assert result.args == ('copied',)
    else:
        assert result.args == source.args
        assert result.code == (8 if kind is StatefulError else 7)
        if kind is not StatefulError:
            assert result.__notes__ == ['diagnostic']
    assert result.__traceback__ is result.__cause__ is result.__context__ is None


def test_nested_group_detaches_children_and_preserves_source():
    try:
        raise ValueError('child')
    except ValueError as child:
        source = ExceptionGroup('outer', [ExceptionGroup('inner', [child])])
        source.add_note('group diagnostic')
        source.code = 9
        result = detached_error(source)
        assert result.__notes__ == ['group diagnostic'] and result.code == 9
        copied = result.exceptions[0].exceptions[0]
        assert isinstance(copied, ValueError) and copied.args == child.args
        assert child.__traceback__ is not None
        assert copied.__traceback__ is None


def test_clear_completed_frames_handles_cycles_and_live_frames():
    class Payload:
        pass

    def failed():
        payload = Payload()
        reference = weakref.ref(payload)
        try:
            raise RuntimeError('failure')
        except RuntimeError as error:
            return error, reference

    error, reference = failed()
    error.__cause__ = error
    group = ExceptionGroup('group', [error, error])
    clear_completed_frames(group)
    gc.collect()
    assert reference() is None
    assert error.__traceback__ is not None
    try:
        raise error
    except RuntimeError:
        clear_completed_frames(error)  # This executing frame must remain valid.
    assert error.args == ('failure',)


def test_stored_snapshot_does_not_hold_callers_local_objects():
    class Payload:
        pass

    def failed():
        payload = Payload()
        reference = weakref.ref(payload)
        try:
            raise RuntimeError('failure')
        except RuntimeError as error:
            return detached_error(error), reference

    error, reference = failed()
    gc.collect()
    assert reference() is None
    assert error.args == ('failure',)
