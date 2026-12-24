from __future__ import annotations

from omni_flow.control_flow.protocol import ResultKind, TerminalStatus

from ._harness import ROOT, dependency, execute, interface, make_plan, node, run


async def _mapping_and_passthrough() -> None:
    generate = interface(
        "generate",
        [dependency(ROOT, "request_id", "request_id")],
        name_map_pairs=("request_id->paired_request:pair_raw->pair_output",),
        input_name_map={"paired_request": "trace_id"},
        output_name_map={
            "pair_output": "mapped_pair",
            "trace_id": "echoed_id",
            "missing": "optional",
        },
        passthrough_keys={
            "trace_id": {},
            "missing": {"return_none_if_missing": True},
        },
    )
    collect = interface(
        "collect",
        [
            dependency(node("generate"), "mapped_pair", "mapped_pair"),
            dependency(node("generate"), "echoed_id", "echoed_id"),
            dependency(node("generate"), "optional", "optional"),
        ],
    )
    plan = make_plan(
        generate,
        collect,
        input_fields=("request_id",),
        waits=([dependency(node("collect"), "answer", "answer")],),
    )
    forwarded = []
    collected = []

    def generate_forward(value):
        forwarded.append(dict(value))
        return ({"pair_raw": 1}, {"pair_raw": 2})

    def collect_forward(value):
        collected.append(dict(value))
        return {"answer": value["mapped_pair"]}

    _, _, results = await execute(
        plan,
        {
            node("generate"): generate_forward,
            node("collect"): collect_forward,
        },
        inputs={"request_id": "req-1"},
    )

    assert forwarded == [{"trace_id": "req-1"}]
    assert collected == [
        {"mapped_pair": 1, "echoed_id": "req-1", "optional": None},
        {"mapped_pair": 2, "echoed_id": "req-1", "optional": None},
    ]
    assert [item.data for item in results if item.kind is ResultKind.WAIT] == [
        {"answer": 1},
        {"answer": 2},
    ]
    assert results[-1].kind is ResultKind.SYSTEM_FINISH
    assert results[-1].terminal_status is TerminalStatus.SUCCEEDED


def test_pair_mapping_precedes_unconditional_maps_and_passthrough_spans_yields():
    run(_mapping_and_passthrough())


async def _untriggered_pair() -> None:
    generate = interface(
        "generate",
        [dependency(ROOT, "other", "other")],
        name_map_pairs=("request_id->input_id:raw->renamed",),
    )
    sink = interface(
        "sink",
        [dependency(node("generate"), "raw", "raw")],
    )
    plan = make_plan(
        generate,
        sink,
        input_fields=("other",),
        waits=([dependency(node("sink"), "answer", "answer")],),
    )
    seen = []
    _, _, results = await execute(
        plan,
        {
            node("generate"): lambda value: seen.append(value) or {"raw": 7},
            node("sink"): lambda value: {"answer": value["raw"]},
        },
        inputs={"other": 3},
    )
    assert seen == [{"other": 3}]
    assert results[0].data == {"answer": 7}


def test_pair_output_map_is_not_applied_when_input_source_was_absent():
    run(_untriggered_pair())


async def _passthrough_conflict() -> None:
    generate = interface(
        "generate",
        [dependency(ROOT, "trace_id", "trace_id")],
        passthrough_keys={"trace_id": {}},
    )
    plan = make_plan(generate, input_fields=("trace_id",))
    _, _, results = await execute(
        plan,
        {node("generate"): lambda _: {"trace_id": "from-forward"}},
        inputs={"trace_id": "from-input"},
    )
    assert results[-1].kind is ResultKind.ERROR
    assert not any(item.kind is ResultKind.SYSTEM_FINISH for item in results)
    assert "passthrough key 'trace_id' conflict" in (results[-1].error or "")


def test_passthrough_cannot_silently_overwrite_forward_output():
    run(_passthrough_conflict())
