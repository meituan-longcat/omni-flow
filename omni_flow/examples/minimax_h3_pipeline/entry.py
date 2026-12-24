"""MiniMax H3 HTTP entry using the common graph-NDJSON adapter."""

from omni_flow.compute_flow.entry import VideoEntry


class Entry(VideoEntry):
    """MiniMax H3 HTTP entry backed by Compute Flow's shared VideoEntry."""


__all__ = ("Entry",)
