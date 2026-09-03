"""Two-phase logical admission for provider-side REMOTE_COPY_TO.

Phase one carries only page/schema information and waits until the provider's
remote lane admits the task.  Only then does the worker resolve and pin a
physical source slot.  Phase two attaches requester addresses to the admitted
token and starts the synchronous transfer.  Consequently a queued task never
captures a GPU slot, tensor, raw pointer, or source I/O lease.
"""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, Optional


@dataclass
class RemoteCopyAdmission:
    name: str
    requester: str
    search_info: Dict[int, Dict[str, Any]]
    deadline: float
    token: str = field(default_factory=lambda: uuid.uuid4().hex)
    admitted: threading.Event = field(default_factory=threading.Event, repr=False)
    descriptor_ready: threading.Event = field(
        default_factory=threading.Event, repr=False)
    finished: threading.Event = field(default_factory=threading.Event, repr=False)
    future: Any = field(default=None, repr=False)
    source_tensor_map: Optional[Dict] = field(default=None, repr=False)
    source_level_slots: Optional[Dict] = field(default=None, repr=False)
    source_task_id: Optional[str] = None
    descriptor: Optional[Dict[str, Any]] = field(default=None, repr=False)
    source_completion_unknown: bool = False
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @property
    def page_ids(self) -> tuple[int, ...]:
        return tuple(sorted(int(page_id) for page_id in self.search_info))

    def remaining(self) -> float:
        return max(0.0, float(self.deadline) - time.monotonic())

    def publish_source(
        self,
        tensor_map: Dict,
        level_slots: Dict,
        task_id: str,
    ) -> None:
        with self._lock:
            self.source_tensor_map = tensor_map
            self.source_level_slots = level_slots
            self.source_task_id = task_id
            self.admitted.set()

    def attach_descriptor(self, descriptor: Dict[str, Any]) -> None:
        with self._lock:
            if self.finished.is_set():
                raise RuntimeError("remote copy admission is already finished")
            if self.descriptor is not None:
                raise RuntimeError("remote copy admission token was already consumed")
            self.descriptor = descriptor
            self.descriptor_ready.set()


class RemoteCopyAdmissionRegistry:
    """Process-local, one-shot admission token registry."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._admissions: Dict[str, RemoteCopyAdmission] = {}

    def add(self, admission: RemoteCopyAdmission) -> None:
        with self._lock:
            if admission.token in self._admissions:
                raise RuntimeError("duplicate remote copy admission token")
            self._admissions[admission.token] = admission

    def get(
        self,
        token: str,
        *,
        name: Optional[str] = None,
        requester: Optional[str] = None,
    ) -> RemoteCopyAdmission:
        with self._lock:
            admission = self._admissions.get(str(token))
        if admission is None:
            raise RuntimeError("unknown or expired remote copy admission token")
        if name is not None and admission.name != name:
            raise RuntimeError("remote copy admission name mismatch")
        if requester is not None and admission.requester != requester:
            raise RuntimeError("remote copy admission requester mismatch")
        return admission

    def discard(self, token: str) -> None:
        with self._lock:
            self._admissions.pop(str(token), None)

    def snapshot(self) -> Dict[str, int]:
        with self._lock:
            values = tuple(self._admissions.values())
        return {
            "total": len(values),
            "queued": sum(not item.admitted.is_set() for item in values),
            "admitted": sum(
                item.admitted.is_set() and not item.finished.is_set()
                for item in values
            ),
            "finished": sum(item.finished.is_set() for item in values),
        }
