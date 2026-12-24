"""Offline preparation and analysis for the single Rust benchmark client.

No sockets, per-request processes, Python scheduling or clock sampling here.
Rust owns the whole warmup/measured batch and returns immutable event clocks.
"""
from __future__ import annotations

import base64
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any
import urllib.parse
import uuid

from omni_flow.compute_flow.entry.stream_protocol import TimedTokenAccumulator
from omni_flow.utils.client.tokens import TokenCounter

TIMING_IDENTITY = "rust-client-send-to-drain-v1"
_AUTO_REPEAT_SUFFIX_POINTERS = (
    "/session_id",
    "/request_id",
    "/user",
    "/metadata/session_id",
    "/metadata/request_id",
    "/extra_body/session_id",
    "/extra_body/request_id",
    "/input_params/session_id",
    "/input_params/request_id",
    "/input_request/session_id",
    "/input_request/request_id",
)
TIMING_BOUNDARIES = {
    "request_duration_ms": "Rust first business send to protocol response drain or joined transport cancellation",
    "e2e_ms": "same as request_duration_ms; includes the declared terminal-to-drain tail",
    "ttft_ms": "Rust first business send to first effective output frame arrival; excludes ACK/heartbeat",
    "tpot_ms": "last minus first output arrival / tokens after the entire first batch",
    "wall_time_s": "Rust measured batch admission to all measured requests drained; excludes initialization/warmup/cleanup/evaluation",
    "transport_scope": "client transport drain; server resource completion requires a separate protocol acknowledgement",
}


def executable() -> str:
    configured = os.environ.get("OMNI_FLOW_BENCHMARK_CLIENT")
    if configured:
        path = Path(configured).expanduser().resolve()
        if not path.is_file() or not os.access(path, os.X_OK):
            raise RuntimeError(f"invalid OMNI_FLOW_BENCHMARK_CLIENT: {path}")
        return str(path)
    installed = shutil.which("omni-benchmark-client")
    if installed:
        return installed
    root = Path(__file__).resolve().parents[3]
    target = Path(os.environ.get("CARGO_TARGET_DIR", root / "target"))
    for profile in ("release", "daemon-release"):
        candidate = target / profile / "omni-benchmark-client"
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate.resolve())
    raise RuntimeError("Rust benchmark client is missing; build cargo build --release -p omni-benchmark-client before CI")


def invocation_directory(root: Path) -> Path:
    """Retain previous native evidence when a dataset resumes partial work."""
    return root if not root.exists() else root.with_name(root.name + "-invocation-" + uuid.uuid4().hex)



def artifact_directory(path: Path | None = None, *, prefix: str = "batch") -> Path:
    """Allocate one durable invocation directory without replacing earlier evidence."""
    if path is None:
        base=Path(os.environ["OMNI_CI_OUTPUT_DIR"]) if os.environ.get("OMNI_CI_OUTPUT_DIR") else Path.cwd()/"artifacts"/"native-client"
        path=base/prefix
    base=Path(path).expanduser().resolve()
    directory=invocation_directory(base)
    while True:
        try:
            directory.mkdir(parents=True,exist_ok=False)
            break
        except FileExistsError:
            if not directory.exists(): raise
            directory=base.with_name(base.name+"-invocation-"+uuid.uuid4().hex)
    print(f"[native-evidence] {directory}",file=sys.stderr,flush=True)
    return directory


@dataclass(frozen=True)
class NativePlanLaunch:
    plan_path: Path
    env: dict
    pass_fds: tuple[int, ...]


@contextmanager
def private_plan_launch(plan: dict, directory: Path):
    """Retain a redacted audit plan; pass all header values by anonymous FD.

    All headers use the private channel, including custom credential headers.
    No name heuristic can accidentally persist a new authentication scheme.
    The parent closes its descriptor after spawn; Rust closes the inherited
    descriptor while reading its immutable startup configuration.
    """
    values=[]
    slots={}
    bindings=[]
    def escape(key): return str(key).replace("~","~0").replace("/","~1")
    def copy(value,pointer=""):
        if isinstance(value,dict):
            result={}
            for key,item in value.items():
                target=pointer+"/"+escape(key)
                transport=pointer.split("/")[1:]
                is_transport=len(transport)==2 and transport[0] in ("requests","warmup","sessions") and transport[1].isdigit()
                if key=="headers" and is_transport:
                    if not isinstance(item,dict): raise ValueError("request headers must be an object")
                    headers={}
                    for name,header in item.items():
                        if not isinstance(header,str): raise ValueError("request header values must be strings")
                        if header not in slots:
                            slots[header]=len(values);values.append(header)
                        bindings.append(dict(pointer=target+"/"+escape(name),slot=slots[header]))
                        headers[name]="[REDACTED]"
                    result[key]=headers
                else: result[key]=copy(item,target)
            return result
        if isinstance(value,list): return [copy(item,pointer+"/"+str(index)) for index,item in enumerate(value)]
        return value
    if "_private_headers" in plan: raise ValueError("private header metadata is owned by the launch adapter")
    public=copy(plan)
    environment=dict(os.environ,OMNI_BENCHMARK_PARENT_PID=str(os.getpid()))
    environment.pop("OMNI_BENCHMARK_PRIVATE_HEADERS_FD",None)
    directory.mkdir(parents=True,exist_ok=True)
    plan_path=directory/"plan.json"
    if not values:
        plan_path.write_text(json.dumps(public,ensure_ascii=False)+"\n")
        yield NativePlanLaunch(plan_path,environment,())
        return
    public["_private_headers"]={"version":1,"bindings":bindings}
    # TemporaryFile is anonymous/unlinked and mode 0600. Even SIGKILL/startup
    # rejection cannot leave a named credentials file behind in an artifact.
    with tempfile.TemporaryFile(mode="w+b") as credentials:
        os.fchmod(credentials.fileno(),0o600)
        credentials.write(json.dumps({"version":1,"values":values},ensure_ascii=False).encode())
        credentials.flush();credentials.seek(0)
        environment["OMNI_BENCHMARK_PRIVATE_HEADERS_FD"]=str(credentials.fileno())
        plan_path.write_text(json.dumps(public,ensure_ascii=False)+"\n")
        yield NativePlanLaunch(plan_path,environment,(credentials.fileno(),))


def _persist_client_identity(directory, binary, binary_hash):
    boot=Path("/proc/sys/kernel/random/boot_id")
    identity=dict(client_executable=binary,client_sha256=binary_hash,timing_identity=TIMING_IDENTITY,
        client_host=os.uname().nodename,clock_domain_id=boot.read_text().strip() if boot.is_file() else None)
    _write_identity(directory,identity)


def _write_identity(directory,identity):
    target=directory/"client.json"
    temporary=directory/"client.json.tmp"
    temporary.write_text(json.dumps(identity,ensure_ascii=False)+"\n")
    temporary.replace(target)


def _persist_child_state(directory,process):
    target=directory/"client.json"
    identity=json.loads(target.read_text())
    identity.update(client_pid=process.pid,native_exit_code=process.returncode)
    _write_identity(directory,identity)


def recover_native_report(directory: Path, *, wrapper_error: BaseException) -> dict:
    """Offline recovery only after the shared launch owner has physically joined."""
    output=directory/"events.json"
    report=json.loads(output.read_text())
    if report.get("timing_identity")!=TIMING_IDENTITY:
        raise RuntimeError("unexpected native benchmark timing contract")
    identity=json.loads((directory/"client.json").read_text())
    report.update(identity,raw_events_file=str(output),timing_boundaries=TIMING_BOUNDARIES)
    report["native_report_passed"]=report.get("passed",False)
    report["passed"]=False
    report["wrapper_error"]=type(wrapper_error).__name__
    report["errors"]=[*report.get("errors",[]),"client wrapper interrupted: "+type(wrapper_error).__name__]
    (directory/"report.json").write_text(json.dumps(report,ensure_ascii=False)+"\n")
    return report


def http_spec(url: str, payload: dict, *, audio: bool = False, headers: dict | None = None,
              audio_fields: tuple[str, ...] = ("model", "language")) -> dict:
    """Encode immutable inputs once, outside every measured request window."""
    if not audio:
        return dict(url=url, body=json.dumps(payload, ensure_ascii=False).encode(),
                    headers={"content-type": "application/json", **(headers or {})},
                    framing="sse", terminal="[DONE]",
                    output_json_pointers=["/choices/0/delta/content", "/choices/0/delta/reasoning_content"])
    source = next((part["audio_url"]["url"]
                   for message in payload.get("messages", [])
                   for part in message.get("content", []) if isinstance(part, dict)
                   and part.get("type") == "audio_url"), "")
    if source.startswith("data:"):
        audio_bytes = base64.b64decode(source.split(",", 1)[1], validate=True)
    elif source.startswith("file://"):
        audio_bytes = Path(urllib.parse.unquote(urllib.parse.urlsplit(source).path)).read_bytes()
    else:
        raise ValueError("audio benchmark requires a data: or file: audio_url")
    boundary = "omni-benchmark-" + uuid.uuid4().hex
    body = bytearray()
    for name in audio_fields:
        if payload.get(name) is not None and payload.get(name) != "":
            body.extend(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{payload[name]}\r\n'.encode())
    body.extend(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="audio.wav"\r\nContent-Type: audio/wav\r\n\r\n'.encode())
    body.extend(audio_bytes)
    body.extend(f"\r\n--{boundary}--\r\n".encode())
    return dict(url=url, body=bytes(body), framing="json", terminal=None,
                headers={"content-type": f"multipart/form-data; boundary={boundary}", **(headers or {})},
                output_json_pointers=["/text"])


def route_request_url(url: str, *, method: str = "POST") -> str:
    """Bind deployment POST traffic to the declared FIFO admission owner.

    The queue's GET endpoints describe the queue itself. Service readiness,
    catalog and other observation methods keep their original service origin.
    The routing rule follows the queue's HTTP method capability contract.
    """
    if method.upper() != "POST":
        return url
    upstream = os.environ.get("OMNI_CI_SERVICE_UPSTREAM_URL")
    proxy = os.environ.get("OMNI_CI_SERVICE_BASE_URL")
    if not upstream or not proxy:
        return url
    source, target, destination = map(urllib.parse.urlsplit, (upstream, url, proxy))
    origin = lambda u: (u.scheme.lower(), u.hostname, u.port or (443 if u.scheme == "https" else 80))
    if origin(source) != origin(target):
        return url
    return urllib.parse.urlunsplit((destination.scheme, destination.netloc, target.path, target.query, target.fragment))


def _detect_repeat_suffix_pointers(body: bytes, headers: dict[str, Any]) -> list[str]:
    content_type = ""
    for key, val in (headers or {}).items():
        if str(key).lower() == "content-type":
            content_type = str(val).lower()
            break
    if "json" not in content_type:
        return []
    try:
        parsed = json.loads(body.decode("utf-8"))
    except Exception:
        return []
    if not isinstance(parsed, dict):
        return []
    matched: list[str] = []
    for pointer in _AUTO_REPEAT_SUFFIX_POINTERS:
        current: Any = parsed
        ok = True
        for token in pointer.lstrip("/").split("/"):
            if isinstance(current, dict) and token in current:
                current = current[token]
            else:
                ok = False
                break
        if ok and isinstance(current, str) and current:
            matched.append(pointer)
    return matched


def prepare_batch_plan(requests: list[dict], warmup: list[dict], *, concurrency: int,
              warmup_concurrency: int, timeout_s: float, directory: Path, start_barrier: dict | None = None,
              fail_fast: bool = False, failure_log: dict | None = None, failure_drain_grace_s: float = 10.0,
              min_duration_s: float | None = None) -> dict:
    """Materialize immutable assets and a plan, outside native timing windows.

    No fallback to Python IO. A nonzero native exit retains raw partial records
    and failure information for postprocessing. Signal delivery goes directly
    to the child as well as Python in the CI process group.
    """
    directory.mkdir(parents=True, exist_ok=True)
    # Offline adapters may already own conditioning snapshots in this directory.
    # A native plan can still be installed only once; never overwrite an old run.
    with (directory / ".native-plan-owner").open("x") as marker:
        marker.write(str(os.getpid()) + "\n")
    plan = dict(version=1, concurrency=concurrency, warmup_concurrency=warmup_concurrency,
                timeout_s=timeout_s, warmup=[], requests=[])
    if fail_fast: plan["fail_fast"] = True
    if failure_log is not None: plan["failure_log"] = failure_log
    if failure_drain_grace_s != 10.0: plan["failure_drain_grace_s"] = failure_drain_grace_s
    if min_duration_s is not None:
        if not isinstance(min_duration_s, (int, float)) or isinstance(min_duration_s, bool) or float(min_duration_s) <= 0:
            raise ValueError("min_duration_s must be a positive number")
        plan["min_duration_s"] = float(min_duration_s)
    for phase, specs in (("warmup", warmup), ("requests", requests)):
        for index, spec in enumerate(specs):
            item = dict(spec)
            item["url"] = route_request_url(item["url"],method=item.get("method","POST"))
            body = item.pop("body")
            filename = f"{phase}-{index:06d}.body"
            (directory / filename).write_bytes(body)
            if phase == "requests" and min_duration_s is not None and not item.get("repeat_suffix_json_pointers"):
                detected = _detect_repeat_suffix_pointers(body, item.get("headers") or {})
                if detected:
                    item["repeat_suffix_json_pointers"] = detected
            for name in ("retry_bodies", "empty_output_retry_bodies"):
                files = []
                for retry_index, retry_body in enumerate(item.pop(name, [])):
                    retry_filename = f"{phase}-{index:06d}-{name}-{retry_index}.body"
                    (directory / retry_filename).write_bytes(retry_body)
                    files.append(retry_filename)
                item[name.replace("bodies", "body_files")] = files
            plan[phase].append(dict(item, id=f"{phase}-{index}", body_file=filename))
    if start_barrier is not None:
        plan["start_barrier"] = start_barrier
    return plan


def run_batch(requests: list[dict], warmup: list[dict], *, concurrency: int,
              warmup_concurrency: int, timeout_s: float, directory: Path,
              fail_fast: bool = False, failure_log: dict | None = None, failure_drain_grace_s: float = 10.0,
              min_duration_s: float | None = None) -> dict:
    plan = prepare_batch_plan(requests,warmup,concurrency=concurrency,
        warmup_concurrency=warmup_concurrency,timeout_s=timeout_s,directory=directory,
        fail_fast=fail_fast,failure_log=failure_log,failure_drain_grace_s=failure_drain_grace_s,
        min_duration_s=min_duration_s)
    report = run_native_plan(plan,directory=directory)
    executed = len(report["requests"])
    expected = executed if (min_duration_s is not None and executed >= len(requests)) else len(requests)
    report.update(requested_count=expected,template_request_count=len(requests),
        min_duration_s=float(min_duration_s) if min_duration_s is not None else None,
        not_started_request_count=max(0, expected-executed),
        warmup_not_started_count=len(warmup)-len(report["warmup"]))
    return report


def run_sequences(sequences: list[list[dict]], warmup_sequences: list[list[dict]], *,
                  concurrency: int, warmup_concurrency: int, timeout_s: float, directory: Path,
                  sequence_stages: list[list[int]] | None = None,
                  sequence_timeout_s: float | None = None,
                  min_duration_s: float | None = None) -> dict:
    """Prepare causal chains; the native owner schedules chains and joins all IO.

    Each sequence is admitted as one work item. A failed predecessor prevents
    later sends in that sequence; no Python request scheduling takes place.
    sequence_timeout_s optionally caps all turns/retries from native admission;
    timeout_s retains its existing independent per-HTTP-attempt meaning.
    """
    def flatten(groups):
        specs, indices = [], []
        for group in groups:
            if not group:
                raise ValueError("empty request sequence")
            indices.append(list(range(len(specs), len(specs) + len(group))))
            specs.extend(group)
        return specs, indices
    requests, groups = flatten(sequences)
    warmup, warmup_groups = flatten(warmup_sequences)
    plan = prepare_batch_plan(requests, warmup, concurrency=concurrency,
        warmup_concurrency=warmup_concurrency, timeout_s=timeout_s, directory=directory,
        min_duration_s=min_duration_s)
    plan.update(sequences=groups, warmup_sequences=warmup_groups)
    if sequence_timeout_s is not None: plan["sequence_timeout_s"] = sequence_timeout_s
    if sequence_stages is not None: plan["sequence_stages"] = sequence_stages
    report = run_native_plan(plan, directory=directory)
    executed = len(report["requests"])
    expected = executed if (min_duration_s is not None and executed >= len(requests)) else len(requests)
    report.update(requested_count=expected, template_request_count=len(requests),
        min_duration_s=float(min_duration_s) if min_duration_s is not None else None,
        not_started_request_count=max(0, expected-executed),
        warmup_not_started_count=len(warmup)-len(report["warmup"]))
    return report


def run_native_plan(plan: dict, *, directory: Path, flag: str = "--plan") -> dict:
    return run_native_plans([(plan,directory,flag)])[0]


def run_native_plans(plans, *, binary=None):
    """Launch prepared native owners; Python never coordinates request IO."""
    binary = binary or executable()
    binary_hash = hashlib.sha256(Path(binary).read_bytes()).hexdigest()
    children = []
    try:
        for plan,directory,flag in plans:
            output = directory / "events.json"
            _persist_client_identity(directory,binary,binary_hash)
            log = (directory / "native.log").open("wb")
            try:
                with private_plan_launch(plan,directory) as launch:
                    process = subprocess.Popen([binary,flag,str(launch.plan_path),"--output",str(output)],stdout=log,stderr=log,
                        env=launch.env,pass_fds=launch.pass_fds)
            except BaseException:
                log.close()
                raise
            children.append((process,log,directory,output))
            _persist_child_state(directory,process)
        for process,_,_,_ in children:
            process.wait()
    finally:
        # Interrupt ALL owners before joining ANY owner. Native futures drain
        # sockets and barriers, including a partial group startup failure.
        for process,_,_,_ in children:
            if process.poll() is None: process.terminate()
        identity_errors=[]
        for process,log,directory,_ in children:
            process.wait()
            log.close()
            try: _persist_child_state(directory,process)
            except Exception as error: identity_errors.append(error)
        if identity_errors:
            primary=sys.exception()
            if primary is None: raise identity_errors[0]
            for error in identity_errors:
                primary.add_note("native child identity persistence failed: "+type(error).__name__)
    reports=[]
    for process,_,directory,output in children:
        reports.append(_completed_native_report(process, directory, output, binary, binary_hash))
    return reports


def _completed_native_report(process, directory, output, binary, binary_hash):
    code = process.returncode
    if not output.is_file():
        raise RuntimeError(f"native client exited {code} without a report; see {directory/'native.log'}")
    report = json.loads(output.read_text())
    if report.get("timing_identity") != TIMING_IDENTITY:
        raise RuntimeError("unexpected native benchmark timing contract")
    if code and report.get("passed"):
        raise RuntimeError("native client exit status disagrees with its report")
    boot=Path("/proc/sys/kernel/random/boot_id")
    report.update(client_host=os.uname().nodename,clock_domain_id=boot.read_text().strip() if boot.is_file() else None,
        native_exit_code=code,client_executable=binary,client_sha256=binary_hash,client_pid=process.pid,
        raw_events_file=str(output),timing_boundaries=TIMING_BOUNDARIES)
    (directory/"report.json").write_text(json.dumps(report,ensure_ascii=False)+"\n")
    return report


async def async_run_batch(requests: list[dict], warmup: list[dict], *, concurrency: int,
                          warmup_concurrency: int, timeout_s: float, directory: Path,
                          fail_fast: bool = False, failure_drain_grace_s: float = 10.0) -> dict:
    """Await a native process owner while independent diagnostic RPCs continue.

    This only adapts process completion/cancellation. Rust still owns every
    request, network operation, deadline, timestamp and joined transport fence.
    """
    import asyncio
    plan = prepare_batch_plan(requests,warmup,concurrency=concurrency,
        warmup_concurrency=warmup_concurrency,timeout_s=timeout_s,directory=directory,
        fail_fast=fail_fast,failure_drain_grace_s=failure_drain_grace_s)
    output = directory/"events.json"
    binary=executable(); binary_hash=hashlib.sha256(Path(binary).read_bytes()).hexdigest()
    _persist_client_identity(directory,binary,binary_hash)
    with (directory/"native.log").open("wb") as log, private_plan_launch(plan,directory) as private:
        launch=asyncio.create_task(asyncio.create_subprocess_exec(binary,"--plan",str(private.plan_path),"--output",str(output),
            stdout=log,stderr=log,env=private.env,pass_fds=private.pass_fds))
        try:
            process=await asyncio.shield(launch)
        except BaseException:
            # Cancellation during process creation cannot orphan the native owner.
            while not launch.done():
                try: await asyncio.shield(launch)
                except asyncio.CancelledError: continue
            process=launch.result()
            if process.returncode is None:
                try: process.terminate()
                except ProcessLookupError: pass
            waiter=asyncio.create_task(process.wait())
            while not waiter.done():
                try: await asyncio.shield(waiter)
                except asyncio.CancelledError: continue
            waiter.result()
            _persist_child_state(directory,process)
            raise
        _persist_child_state(directory,process)
        try:
            await process.wait()
        finally:
            if process.returncode is None:
                try: process.terminate()
                except ProcessLookupError: pass
            # A second diagnostic cancellation still cannot detach native IO.
            waiter=asyncio.create_task(process.wait())
            while not waiter.done():
                try: await asyncio.shield(waiter)
                except asyncio.CancelledError: continue
            waiter.result()
            _persist_child_state(directory,process)
    report=_completed_native_report(process,directory,output,binary,binary_hash)
    report.update(requested_count=len(requests),not_started_request_count=len(requests)-len(report["requests"]),
        warmup_not_started_count=len(warmup)-len(report["warmup"]))
    return report


def run_sessions(sessions: list[dict], *, concurrency: int, warmup_concurrency: int,
                 timeout_s: float, directory: Path, fixed_requests: int | None = None,
                 fixed_warmup: int | None = None, fail_fast: bool = False,
                 min_duration_s: float | None = None) -> dict:
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".native-plan-owner").open("x") as marker:
        marker.write(str(os.getpid()) + "\n")
    plan = dict(version=1, concurrency=concurrency, warmup_concurrency=warmup_concurrency,
                timeout_s=timeout_s, sessions=sessions)
    if fail_fast:
        plan["fail_fast"] = True
    if min_duration_s is not None:
        if not isinstance(min_duration_s, (int, float)) or isinstance(min_duration_s, bool) or float(min_duration_s) <= 0:
            raise ValueError("min_duration_s must be a positive number")
        plan["min_duration_s"] = float(min_duration_s)
    report = run_native_plan(plan, directory=directory, flag="--ws-plan")
    executed = len(report["requests"])
    expected = executed if (min_duration_s is not None and fixed_requests is not None and executed >= fixed_requests) else fixed_requests
    report["requested_count"] = expected
    report["template_request_count"] = fixed_requests
    report["min_duration_s"] = float(min_duration_s) if min_duration_s is not None else None
    report["not_started_request_count"] = max(0, expected-executed) if expected is not None else 0
    report["warmup_not_started_count"] = max(0, fixed_warmup-len(report["warmup"])) if fixed_warmup is not None else 0
    report["load_kind"] = "duration-based" if (min_duration_s is not None or fixed_requests is None) else "fixed-count"
    return report


def discover_model(url: str) -> str:
    """One startup Rust GET, outside the load-generator process/window."""
    from omni_flow.utils.client.catalog import first_model_id, models_url
    directory=artifact_directory(prefix="model-discovery")
    spec = dict(url=models_url(url), method="GET", headers={}, body=b"", framing="json", terminal=None)
    report = run_batch([spec], [], concurrency=1, warmup_concurrency=1, timeout_s=30,directory=directory)
    if not report["passed"]:
        raise RuntimeError(f"Rust model discovery failed: {report}")
    raw = b"".join(base64.b64decode(event["data_base64"]) for event in report["requests"][0]["events"])
    return first_model_id(json.loads(raw))


def openai_result(row: dict, *, audio: bool = False, require_text: bool = True) -> dict[str, Any]:
    """Evaluate protocol content using Rust arrival clocks, never Python time.

    Terminal usage is accepted for total tokens, never for output-aligned TPOT.
    SSE chunk count is never a token estimate. Nonstream ASR has no TTFT/TPOT.
    """
    counter, timing = TokenCounter(), TimedTokenAccumulator()
    text, reasoning, arrivals = [], [], []
    first = None
    aligned = True
    error = row.get("error")
    initial = []
    try:
        for event in row["events"]:
            raw = base64.b64decode(event["data_base64"], validate=True).decode("utf-8")
            if len(initial) < 6:
                initial.append(raw[:512])
            if raw == "[DONE]":
                continue
            frame = json.loads(raw)
            if not isinstance(frame,dict):
                raise TypeError("response frame must be a JSON object")
            if frame.get("error") is not None:
                raise ValueError(str(frame["error"]))
            if audio:
                text.append(str(frame.get("text") or ""))
                counter.observe(frame, has_output=True, terminal=True)
                continue
            choices = frame.get("choices") or []
            if len(choices) > 1:
                raise ValueError("benchmark requires a single output choice")
            choice = choices[0] if choices else {}
            delta = choice.get("delta") or {}
            raw_content = delta.get("content") or ""
            text_delta_declared = isinstance(raw_content, str)
            content = raw_content
            if isinstance(raw_content, list):
                pieces = []
                for part in raw_content:
                    if not isinstance(part, dict):
                        raise TypeError("OpenAI content parts must be objects")
                    kind = part.get("type")
                    if kind == "text":
                        if not isinstance(part.get("text"), str):
                            raise TypeError("OpenAI text parts must contain strings")
                        pieces.append(part["text"])
                        text_delta_declared = True
                    elif kind == "omni_event":
                        if part.get("name") == "__system_finish__" and part.get("data") != []:
                            raise ValueError("invalid physical SYSTEM_FINISH marker")
                    elif kind not in {"image_url", "video_url", "action"}:
                        raise TypeError("unsupported OpenAI content part")
                content = "".join(pieces)
            thought = delta.get("reasoning_content") or ""
            if not isinstance(content, str) or not isinstance(thought, str):
                raise TypeError("OpenAI text deltas must be strings")
            text_output = bool(content or thought)
            # A generated special token may decode to an empty string. The
            # declared delta and an explicit positive token count still carry
            # its arrival. A usage-only/finish record never supplies that clock.
            output_delta = text_output or (
                (("content" in delta and text_delta_declared) or "reasoning_content" in delta)
                and choice.get("finish_reason") in (None, "")
            )
            count = counter.observe(frame, has_output=text_output, terminal=not output_delta)
            has_output = text_output or (output_delta and count is not None and count > 0)
            if has_output:
                observed = event["observed_ns"]
                first = observed if first is None else first
                arrivals.append(dict(observed_ns=observed, token_delta=count))
                if count is None:
                    aligned = False
                elif count > 0:
                    timing.record(count, observed / 1e9)
            text.append(content)
            reasoning.append(thought)
            if choice.get("finish_reason") == "error":
                raise ValueError("server finish_reason=error")
        if require_text and not ("".join(text).strip() or "".join(reasoning).strip()):
            raise ValueError("no generated text received")
    except (ValueError, TypeError, KeyError) as failure:
        error = error or f"{type(failure).__name__}: {failure}"
    duration = (row["drained_ns"] - row["start_ns"]) / 1e6
    total = counter.total
    tpot = timing.tpot_ms if not audio and aligned and total == timing.total else None
    return dict(ok=error is None, passed=error is None, completed=row.get("error") is None and row.get("terminal_ns") is not None,
                prediction="".join(text).strip(), text="".join(text), reasoning="".join(reasoning),
                status=row["status"], error=error or "", e2e_ms=duration, request_duration_ms=duration,
                ttft_ms=(first-row["start_ns"])/1e6 if first is not None and not audio else None,
                tpot_ms=tpot, output_tokens=total, output_events=len(arrivals),
                output_events_timing=arrivals, first_batch_tokens=timing.first_batch_count,
                decode_tokens=timing.decode_tokens, decode_throughput_tokens_s=timing.decode_throughput_tokens_s,
                output_throughput_tokens_s=total*1000/duration if total is not None and duration > 0 else None,
                initial_frames=initial, timing_identity=TIMING_IDENTITY)


def measured_wall_s(report: dict) -> float:
    return (report["measured_drained_ns"]-report["measured_started_ns"])/1e9


def native_frames(row: dict, directory: Path) -> list[dict]:
    """Reuse the shared semantic decoder over already received native frames."""
    from omni_flow.utils.client.openai import iter_native_frames
    if row.get("error"):
        raise ValueError(row["error"])
    lines = (b"data: " + base64.b64decode(event["data_base64"], validate=True) + b"\n"
             for event in row["events"])
    return [json.loads(frame) for frame in iter_native_frames(lines, media_dir=str(directory))]


def sglang_result(row: dict) -> dict:
    """Offline conversion of cumulative generate text/counts; same Rust clock."""
    previous = ""
    events = []
    try:
        for event in row["events"]:
            raw = base64.b64decode(event["data_base64"], validate=True)
            if raw != b"[DONE]":
                value = json.loads(raw)
                if not isinstance(value, dict):
                    raise TypeError("generate response must be a JSON object")
                text = value.get("text") or ""
                if not isinstance(text, str) or not text.startswith(previous):
                    raise ValueError("nonmonotonic cumulative text")
                meta = value.get("meta_info") or {}
                if not isinstance(meta, dict):
                    raise TypeError("generate meta_info must be a JSON object")
                choice = {"delta": {"content": text[len(previous):]}}
                if meta.get("finish_reason") is not None:
                    choice["finish_reason"] = meta["finish_reason"]
                converted = {"choices": [choice]}
                if meta.get("completion_tokens") is not None:
                    converted["usage"] = {"completion_tokens": meta["completion_tokens"]}
                raw = json.dumps(converted).encode()
                previous = text
            events.append(dict(event, data_base64=base64.b64encode(raw).decode()))
    except (ValueError, TypeError, KeyError) as error:
        return dict(openai_result(dict(row, events=events)), ok=False, passed=False,
                    error=row.get("error") or f"invalid generate response: {type(error).__name__}: {error}")
    return openai_result(dict(row, events=events))
