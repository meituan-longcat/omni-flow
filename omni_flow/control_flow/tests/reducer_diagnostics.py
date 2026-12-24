"""Test observation of native reducer diagnostics."""
from __future__ import annotations

from omni_flow.control_flow import native
from omni_flow.utils import logging
logger = logging.getLogger(__name__)

def runtime_diagnostics_enabled(): return native().runtime_diagnostics_enabled()
def bounded(values, limit=16): return native().diagnostic_bounded(values, limit)
def runtime_diagnostic(message, *args):
    if runtime_diagnostics_enabled(): logger.info(message, *args)
def _drain(owner):
    for message in native().runtime_drain_diagnostics(owner): logger.info(message)
