"""Shared offline adapter types, independent of the executable module name."""
from dataclasses import dataclass
from pathlib import Path
from typing import Callable


@dataclass
class Prepared:
    requests: list[dict] | list[list[dict]]
    warmup: list[dict] | list[list[dict]]
    evaluate: Callable[[dict, Path], dict]
    close: Callable[[], None] = lambda: None
    protocol: str = "http"
    # For http_sequences, distinct from the total logical-session timeout.
    http_request_timeout_s: float | None = None
