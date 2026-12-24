"""Startup bindings only; native tensor IO has separate real-MM gates."""
from types import SimpleNamespace
import pytest
from omni_flow.compute_flow.entry.preprocess import native_graph


def entry(configs):
    definition = SimpleNamespace(key=("parser", "source"))
    return SimpleNamespace(
        name="entry", plans={str(i): SimpleNamespace(
            config_for=lambda node, config=config: config,
            interface_nodes={"entry.interface.parse_request"}) for i, config in enumerate(configs)},
        _request_parser_for=lambda _: definition,
        _inline_request_parsers={definition.key: object()},
        _engine_forward_fns={}, _forward_fns={}, _forward_legacy={})


def config(seed=None):
    parser = {"implementation": "entry.parse_text_request"}
    if seed is not None:
        parser["random_dense_input"] = dict(dtype="bf16", width=5, max_rows=65536,
                                           max_bytes=655360, content_seed=seed)
    return dict(join_mode=True, request_parser=parser)


def test_distinct_dense_declarations_never_share_a_startup_binding(monkeypatch):
    seen = []
    def bind(host, parser, implementation, *, random_dense_input=None):
        result = object()
        seen.append((random_dense_input, result))
        return result
    monkeypatch.setattr(native_graph, "_bind_parser", bind)
    host = entry([config(1), config(2), config(1), config()])
    native_graph.bind_request_parser(host)
    assert len(seen) == 3
    node = "entry.interface.parse_request"
    assert host._engine_forward_fns[("0", node)] is host._engine_forward_fns[("2", node)]
    assert host._engine_forward_fns[("0", node)] is not host._engine_forward_fns[("1", node)]
    assert seen[-1][0] is None


def test_dense_option_cannot_be_silently_applied_to_another_policy():
    custom = config(1)
    custom["request_parser"]["implementation"] = "entry.parse_multimodal_request"
    with pytest.raises(ValueError, match="native text parser"):
        native_graph.bind_request_parser(entry([custom]))
