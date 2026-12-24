"""Terminal ownership survives publication races and releases consumer cycles."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Barrier
import gc
import weakref

import pytest

from ..events import EventContractError, TerminalEvent, TerminalKind, TerminalMailbox
from .test_reference_interpreter import _generation


def _event(generation, sequence=0):
    return TerminalEvent(generation, sequence, TerminalKind.FINISHED, "finished", 1)


def test_wrong_generation_does_not_consume_native_terminal():
    generation = _generation(generation=2**80)
    mailbox = TerminalMailbox(generation)
    with pytest.raises(EventContractError, match="different request"):
        mailbox.publish(_event(replace(generation, generation=generation.generation + 1)))
    assert mailbox.event is None
    event = _event(generation)
    mailbox.publish(event)
    assert mailbox.event is event
    with pytest.raises(EventContractError, match="already contains"):
        mailbox.publish(event)


def test_concurrent_terminal_publish_preserves_the_winning_event():
    generation = _generation()
    mailbox = TerminalMailbox(generation)
    barrier = Barrier(8)
    events = [_event(generation, index) for index in range(8)]

    def publish(event):
        barrier.wait()
        try:
            mailbox.publish(event)
            return event
        except EventContractError as error:
            assert "already contains" in str(error)
            return None

    with ThreadPoolExecutor(max_workers=8) as workers:
        winners = [event for event in workers.map(publish, events) if event is not None]
    assert len(winners) == 1
    assert mailbox.event is winners[0]


def test_native_terminal_releases_python_consumer_cycle():
    class ConsumerEvent(TerminalEvent):
        pass

    generation = _generation()
    mailbox = TerminalMailbox(generation)
    event = ConsumerEvent(generation, 0, TerminalKind.FINISHED, "finished", 1)
    # A consumer DTO may retain its owner. The native payload must participate
    # in GC without retaining a second Python event cache in the wrapper.
    object.__setattr__(event, "consumer", mailbox)
    mailbox.publish(event)
    owner_ref, event_ref = weakref.ref(mailbox), weakref.ref(event)
    del mailbox, event
    gc.collect()
    assert owner_ref() is None
    assert event_ref() is None
