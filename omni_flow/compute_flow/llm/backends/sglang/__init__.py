"""SGLang initialization and execution adapters, loaded only by callers."""

import os

# The native frontend speaks MessagePack. Set the default before adapter
# submodules import SGLang, whose IPC configuration is captured at import time.
# Explicit incompatible settings remain subject to SGLang's startup validation.
os.environ.setdefault("SGLANG_USE_PICKLE_IPC", "0")
