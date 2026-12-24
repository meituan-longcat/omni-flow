"""Attach cleanup diagnostics while preserving the original exception."""

import logging


def add_exception_note(error, note):
    add_note = getattr(error, "add_note", None)
    if add_note is not None:
        add_note(note)
        return
    # Python 3.10 does not render __notes__ in tracebacks.
    error.__notes__ = [*getattr(error, "__notes__", ()), note]
    logging.getLogger(__name__).warning("%s", note)
