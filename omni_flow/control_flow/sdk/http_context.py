"""Only the Python route adapter carries this optional native trace handle."""
from contextvars import ContextVar

current_http_exchange = ContextVar('omni_flow_http_exchange', default=None)
