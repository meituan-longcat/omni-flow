"""Historical injected profiler and worker observations for tests only."""
from omni_flow.control_flow import native

class ProcessProfiler:
    def __init__(self):
        self._native = None
        self._profile_input = None
        self._session = None
        self._result = {"success": True, "running": False}

    def close(self):
        # A stopped/expired native profiler may already have retired its worker.
        if self._native is not None:
            self._native.close()

    @property
    def _profile(self):
        return self._profile_input if self._profile_input is not None else (self._native.profile() if self._native else None)

    @_profile.setter
    def _profile(self, profile):
        self._profile_input = profile

    @property
    def _executor(self):
        if self._native is None or not self._native.worker_started:
            return None
        controller = self
        class OwnerThread:
            def shutdown(self, wait=True, *, cancel_futures=False):
                controller._native.close()
        return OwnerThread()

    def control(self, body, role):
        self._prepare()
        return self._native.control(body, role)

    def control_async(self, *args, **kwargs):
        self._prepare()
        return self._native.control_async(*args, **kwargs)

    def _prepare(self):
        if self._native is None:
            self._native = native().NativeProcessProfiler()
        if self._profile_input is not None:
            self._native.seed(self._profile_input, self._session, self._result)
            self._profile_input = None
