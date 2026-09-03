# SPDX-License-Identifier: Apache-2.0
"""OmniFlow's next-generation diffusion runtime foundation.

The executable engine is intentionally not exported while it is being built.
Contracts are available from their explicit submodules; importing this package
must not initialize PyTorch, SGLang, vLLM-Omni, devices, or process groups.
"""

__all__: tuple[str, ...] = ()
