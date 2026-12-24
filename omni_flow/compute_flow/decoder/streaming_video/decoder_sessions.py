"""Bounded incremental-video decoder session ownership and expiration."""

from threading import Event, RLock, Thread
from time import monotonic


class DecoderSessionMixin:
    """Maintain decoder sessions across committed video chunks."""

    def _configure_decoder_sessions(self, params, *, thread_name):
        self.sessions = {}
        self.leased = set()
        self.session_lock = RLock()
        self.session_ttl = float(params.get("session_ttl_seconds", 1800))
        self.max_sessions = int(params.get("max_sessions", 8))
        if self.session_ttl <= 0 or self.max_sessions < 1:
            raise ValueError("decoder session limits must be positive")
        self.sweeper_stop = Event()
        self.sweeper = Thread(target=self._sweep, name=thread_name, daemon=True)
        self.sweeper.start()

    def _discard(self, predicate):
        closing = []
        with self.session_lock:
            for key, session in list(self.sessions.items()):
                if key not in self.leased and predicate(key, session):
                    self.sessions.pop(key)
                    closing.append(session)
        for session in closing:
            session.close()

    def _sweep(self):
        while not self.sweeper_stop.wait(min(5., self.session_ttl)):
            self._discard(lambda key, state: monotonic() - state.last_access > self.session_ttl)

    def _stop_decoder_sweeper(self):
        self.sweeper_stop.set()
        self.sweeper.join()
