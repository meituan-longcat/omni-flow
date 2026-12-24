"""Exercise deployed unified LLM-only Graph (Dense / Linear / SWA), streaming, multi-turn, and cancel."""
import argparse
import base64
import json
from pathlib import Path
import uuid

from omni_flow.utils.client.batch import (
    discover_model,
    http_spec,
    openai_result,
    run_sequences,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8181")
    parser.add_argument("--model")
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    result_path = args.output / "http.json"
    result_path.unlink(missing_ok=True)
    base = args.url.rstrip("/")
    model = args.model or discover_model(base + "/v1/chat/completions")
    session = "llm-only-ci-" + uuid.uuid4().hex
    prompt = [{"role": "user", "content": "What is 2 + 2? Answer with only the number."}]

    def get(route):
        return dict(url=base + route, method="GET", headers={}, body=b"", framing="json", terminal=None)

    def chat(messages, *, stream=False, disconnect=False, identity=session):
        payload = dict(
            model=model,
            messages=messages,
            session_id=identity,
            temperature=0,
            max_tokens=1024 if disconnect else 128,
            stream=stream,
        )
        if args.disable_thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        spec = http_spec(base + "/v1/chat/completions", payload)
        if not stream:
            spec.update(framing="json", terminal=None, output_json_pointers=["/choices/0/message/content"])
        if disconnect:
            spec["disconnect_after_output"] = True
        return spec

    first = chat(prompt)
    first["output_contract"] = dict(json_pointer="/choices/0/message/content", remove_whitespace=True, equals="4")
    history = prompt + [
        {"role": "assistant", "content": ""},
        {"role": "user", "content": "Add one to your previous answer. Answer with only the number."},
    ]
    continuation = chat(history)
    continuation["response_bindings"] = [
        dict(
            source_request=0,
            source_json_pointer="/choices/0/message/content",
            destination_json_pointer="/messages/1/content",
        )
    ]
    sequences = [[first, chat(prompt, stream=True), continuation]]
    sequences.extend([[chat(prompt, identity=f"{session}-{i}")] for i in range(4)])
    sequences.append(
        [
            chat(
                [{"role": "user", "content": "Count from 1 to 500, one number per line."}],
                stream=True,
                disconnect=True,
                identity=session + "-cancel",
            ),
            chat(prompt, identity=session + "-cancel"),
        ]
    )
    native = run_sequences(
        sequences,
        [[get("/health"), get("/webui/config"), get("/v1/models")]],
        concurrency=2,
        warmup_concurrency=1,
        timeout_s=180,
        sequence_stages=[[0], [1, 2, 3, 4], [5]],
        directory=args.output / ("native-" + uuid.uuid4().hex),
    )

    def response(row):
        if row.get("error"):
            raise RuntimeError(row["error"])
        return json.loads(b"".join(base64.b64decode(event["data_base64"]) for event in row["events"]))

    warmup = sorted(native["warmup"], key=lambda row: int(row["id"].rsplit("-", 1)[1]))
    assert len(warmup) == 3 and response(warmup[0])["status"] == "healthy"
    catalog = response(warmup[1])
    assert any(row["id"] == model for row in catalog["models"])
    assert any(row["id"] == model for row in response(warmup[2])["data"])
    records = []
    rows = {int(row["id"].rsplit("-", 1)[1]): row for row in native["requests"]}
    assert native["passed"] and len(rows) == 9, native
    for index in range(9):
        row = rows[index]
        stream = index in (1, 7)
        disconnect = index == 7
        if stream:
            value = openai_result(row)
            assert value["ok"], value
            text = value["text"]
        else:
            text = response(row)["choices"][0]["message"]["content"]
        assert isinstance(text, str) and text.strip(), text
        records.append(
            dict(
                text=text,
                stream=stream,
                disconnected=disconnect,
                elapsed_s=(row["drained_ns"] - row["start_ns"]) / 1e9,
            )
        )
    assert records[0]["text"].strip() == "4", records[0]
    assert records[1]["text"] == records[0]["text"], records[:2]
    assert records[2]["text"].strip() == "5", records[2]
    assert all(row["text"] == records[0]["text"] for row in records[3:7]), records[3:7]
    assert records[8]["text"] == records[0]["text"], records[8]
    result_path.write_text(
        json.dumps(
            dict(
                passed=True,
                model=model,
                records=records,
                catalog=catalog,
                native_events=native["raw_events_file"],
                timing_identity=native["timing_identity"],
            ),
            indent=2,
        )
        + "\n"
    )
    print(f"PASS llm_only ({model}): catalog, Graph HTTP, SSE, multi-turn, concurrent repeat and disconnect/recovery")


if __name__ == "__main__":
    main()
