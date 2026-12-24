"""Opt-in live OpenAI disconnect/drain/recovery gate for an idle V2 service.

Run only against a disposable, owned model deployment. This intentionally
disconnects requests after actual output. It is not a performance benchmark.
"""

import argparse
import json
import sys
from pathlib import Path
import time
import uuid

import base64

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[3]))

from omni_flow.utils.client.batch import http_spec,run_batch,openai_result


COUNTERS = (
    "global_held_references", "global_private_reserved_pages",
    "global_private_quarantined_pages", "tmp_used_bytes",
    "transfer_quarantined_bytes",
)


def process_identity(pid):
    # PID reuse and a zombie are not recovery of the original participant.
    fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    if fields[0] in {"Z", "X"}:
        raise RuntimeError(f"model participant exited: {pid}")
    return fields[19]


def health(client, participants=None, mm_epoch=None):
    for pid, identity in (participants or {}).items():
        if process_identity(pid) != identity:
            raise RuntimeError(f"model participant changed: {pid}")
    value = json.loads(client.call_json('{"method":"health"}'))
    if not value.get("ready") or value.get("stopping"):
        raise RuntimeError("native MM is not ready")
    if not value.get("epoch"):
        raise RuntimeError("native MM identity is missing")
    if mm_epoch is not None and value["epoch"] != mm_epoch:
        raise RuntimeError("native MM participant changed")
    for key in COUNTERS:
        if type(value.get(key)) is not int:
            raise RuntimeError(f"missing native lifecycle counter: {key}")
    return value


def drain(client, timeout, participants=None, mm_epoch=None):
    deadline = time.monotonic() + timeout
    while True:
        value = health(client, participants, mm_epoch)
        if all(value[key] == 0 for key in COUNTERS):
            return value
        if time.monotonic() >= deadline:
            raise RuntimeError(f"native resources did not drain: {value}")
        time.sleep(0.05)


def output_event(line):
    if not line.startswith("data:") or line[5:].strip() == "[DONE]":
        return False
    payload = json.loads(line[5:])
    if "error" in payload:
        raise RuntimeError(f"model error: {payload['error']}")
    return any(choice.get("delta", {}).get("content") for choice in payload.get("choices", []))


def request_input(url,model,disconnect):
    session=f"dfv2-disconnect-{uuid.uuid4().hex}"
    payload=dict(model=model,stream=True,session_id=session,
        messages=[dict(role="user",content="List the positive integers in order.")],
        max_tokens=4096 if disconnect else 16,temperature=0,
        extra_body=dict(sampling_params=dict(ignore_eos=True)))
    spec=http_spec(url,payload)
    spec["output_json_pointers"]=["/choices/0/delta/content"]
    if disconnect:spec["disconnect_after_output"]=True
    return session,spec


def run_requests(url,model,disconnect,count,timeout,directory):
    """Rust owns the complete HTTP phase; local diagnostics remain independent."""
    prepared=[request_input(url,model,disconnect) for _ in range(count)]
    native=run_batch([spec for _,spec in prepared],[],concurrency=count,warmup_concurrency=1,
        timeout_s=timeout,directory=directory)
    results=[]
    for row in sorted(native["requests"],key=lambda row:int(row["id"].rsplit("-",1)[1])):
        session=prepared[int(row["id"].rsplit("-",1)[1])][0]
        value=openai_result(row)
        if not value["ok"]:raise RuntimeError(f"model request failed {session}: {value['error']}")
        lines=[base64.b64decode(event["data_base64"]).decode() for event in row["events"]]
        outputs=sum(bool(output_event("data:"+line)) for line in lines)
        terminal="[DONE]" in lines
        if not outputs or (not disconnect and not terminal):
            raise RuntimeError(f"request had no valid output or terminal event: {session}")
        results.append(dict(session=session,outputs=outputs,disconnected=disconnect,terminal=terminal,
            arrival={key:row[key] for key in ("start_ns","headers_ns","terminal_ns","drained_ns")},
            raw_events_file=native["raw_events_file"],timing_identity=native["timing_identity"]))
    if not native["passed"] or len(results)!=count:
        raise RuntimeError(f"native HTTP phase failed: {native['errors']}; not_started={native['not_started_request_count']}")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--socket", required=True)
    parser.add_argument("--model-pid", type=int, action="append", required=True,
                        help="actual local model actor PID; repeat for multiple participants")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.concurrency < 1 or args.timeout <= 0 or args.output.exists() or any(pid <= 0 for pid in args.model_pid):
        parser.error("positive concurrency/timeout and a new output path are required")
    from omni_flow_data_flow_v2_native import Client
    client = Client(args.socket)
    report = dict(success=False, http_owner="rust",
        diagnostic_scope="Python only observes participant PID, native MM epoch/counters and physical drain; no MM state authority")
    try:
        participants = {pid: process_identity(pid) for pid in args.model_pid}
        report["participants"] = participants
        report["before"] = health(client, participants)
        if any(report["before"][key] != 0 for key in COUNTERS):
            raise RuntimeError("service has live or quarantined resources; require an idle deployment")
        report["disconnections"]=run_requests(args.url,args.model,True,args.concurrency,args.timeout,
            args.output.with_suffix(".disconnect-native"))
        epoch = report["before"]["epoch"]
        report["after_disconnect"] = drain(client, args.timeout, participants, epoch)
        report["recovery"] = run_requests(args.url,args.model,False,1,args.timeout,
            args.output.with_suffix(".recovery-native"))[0]
        report["after_recovery"] = drain(client, args.timeout, participants, epoch)
        report["success"] = True
    except BaseException as error:
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        client.close()
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
