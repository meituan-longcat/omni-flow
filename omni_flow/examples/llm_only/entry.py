"""Unified text HTTP entry for LLM-only Data Flow + SGLang verification."""
from omni_flow.compute_flow.entry import EntryImpl


class Entry(EntryImpl):
    GRAPH_RESULTS = {"send_request": {"decode_text": True}}
    OUTPUT_PROTOCOLS = {
        "send_request": {
            "kind": "tokens",
            "tools": True,
            "tool_protocol": {
                "kind": "tagged_json",
                "start": "<tool_call>\n",
                "end": "\n</tool_call>",
            },
        }
    }
