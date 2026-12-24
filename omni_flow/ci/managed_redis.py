"""Compatibility import for CI callers; lifecycle implementation is shared."""
import sys
from omni_flow.utils.redis_management import owned
sys.modules[__name__] = owned
