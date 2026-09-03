"""PersonaPlex role implementations.

Runtime-heavy modules are intentionally not imported here.  Ray workers load
the concrete role or codec hook named by ``resource.yaml``/``config.yaml``.
"""

