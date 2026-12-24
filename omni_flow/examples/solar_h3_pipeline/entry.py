"""Reuse the native NDJSON entry, with small explicit terminal summaries."""


from omni_flow.compute_flow.entry import StreamingVideoEntry


class Entry(StreamingVideoEntry):
    """Solar H3 streaming video entry backed by Compute Flow's StreamingVideoEntry."""
