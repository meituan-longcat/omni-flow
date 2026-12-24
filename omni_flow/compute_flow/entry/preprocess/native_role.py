"""Startup-only adapter for a standalone Rust request-parser graph role."""
from omni_flow.control_flow.sdk.role import RoleImpl


class NativeRequestRole(RoleImpl):
    REQUEST_IMPLEMENTATION = None

    def native_request_config(self):
        return {}

    def __init__(self, name, graph_path, config, **kwargs):
        if getattr(self, "parse_request", None) is not None:
            raise TypeError("native request role cannot bypass a custom parse_request")
        super().__init__(name=name, graph_path=graph_path, config=config, **kwargs)
        self.parse_request = self.bind_rust_implementation(
            self.REQUEST_IMPLEMENTATION, self.native_request_config())
        self.start()
