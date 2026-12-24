"""Existing command CLI as a PREPARATION description for the Rust batch owner.

The command is never executed. Explicit adapters parse its input arguments and
evaluate outputs after Rust drains the batch. No per-request Python processes.
"""
from contextlib import contextmanager
import importlib
import json
import os
import base64
from pathlib import Path
from argparse import Namespace
from omni_flow.ci.benchmark import command_stress, native_benchmark


@contextmanager
def _environment(values, directory):
    previous = {key: os.environ.get(key) for key in values}
    old_directory = Path.cwd()
    try:
        os.environ.update(values)
        os.chdir(directory)
        yield
    finally:
        os.chdir(old_directory)
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def run(args):
    command = command_stress.normalize_command(args.command)
    options = json.loads(args.prepare_options)
    if not isinstance(options, dict):
        raise TypeError("--prepare-options must be an object")
    options.update(argv=command, warmup_argv=command_stress.warmup_command(command, args.warmup_override))
    options["configured_environment"] = command_stress.parse_environment(args.env)
    # All input/output adaptation is offline. Required files retain their exact
    # assertion semantics even though no Python client subprocess creates them.
    options["required_files"] = args.require_file
    options["minimum_file_bytes"] = args.minimum_file_bytes
    common = Namespace(prepare=args.prepare, client_options=options, requests=args.requests,
        concurrency=args.concurrency, warmup=args.warmup, warmup_concurrency=args.warmup_concurrency,
        request_timeout_s=args.command_timeout_s, metric=args.metric, output=args.output.resolve(),
        validation=args, allow_partial_metrics=args.allow_partial_metrics,
        min_duration_s=getattr(args, "min_duration_s", None))
    with _environment(command_stress.parse_environment(args.env), args.working_directory.resolve()):
        report = native_benchmark.run(common)
    # The native wire decoder validates framing/terminal/EOF; stdout assertions
    # on a removed process cannot be treated as protocol validation evidence.
    report["client_command_description"] = command
    command_stress.atomic_write_json(args.output, report)
    print(json.dumps(command_stress.stdout_summary(report, args.output)))
    return 0 if report["passed"] else 1


def input_cases(options, requests, warmup, directory):
    """Prepare indexed argument sets and optional catalog input snapshots.

    A catalog adapter is declared explicitly by capability. Nothing selects an
    algorithm by executable/model name, checkpoint, role or CI case identity.
    """
    for phase, count in (("warmup", warmup), ("requests", requests)):
        for index in range(count):
            path = directory / f"{'warmup' if phase == 'warmup' else 'measured'}-{index:06d}"
            argv = list(options.get("warmup_argv", options["argv"]) if phase == "warmup" else options["argv"])
            replacements = {"request_dir": str(path.resolve()), "request_id": str(index), "phase": "warmup" if phase == "warmup" else "measured"}
            for key, value in replacements.items():
                argv = [part.replace("{"+key+"}", value) for part in argv]
            if options.get("catalog"):
                from omni_flow.ci.benchmark import catalog_command
                parsed = catalog_command.parse_args(argv[2:])
                argv = catalog_command.render_command(command=parsed.command, prompt_catalog=parsed.prompt_catalog,
                    reference_catalog=parsed.reference_catalog, media_catalog=parsed.media_catalog,
                    request_id=index, request_dir=path, prompt_record_catalog=parsed.prompt_record_catalog,
                    reference_record_catalog=parsed.reference_record_catalog, retain_conditioning_media=parsed.retain_conditioning_media)
            if options.get("argument_adapter"):
                module, name = options["argument_adapter"].split(":", 1)
                argv = getattr(importlib.import_module(module), name)(argv, index, path)
            yield f"{phase}-{index}", path, argv if options.get("keep_command") else argv[2:]


def validate_files(options, path):
    for template in options.get("required_files", []):
        value = Path(template.replace("{request_dir}", str(path)))
        if not value.is_file() or value.stat().st_size < options.get("minimum_file_bytes", 1):
            raise ValueError(f"required artifact missing or too small: {value}")


def validate_result(args, row, path, value):
    index = row["id"].rsplit("-", 1)[1]
    phase = "warmup" if row["id"].startswith("warmup-") else "measured"
    def render(template):
        return template.replace("{request_dir}", str(path)).replace("{request_id}", index).replace("{phase}", phase)
    for template in args.require_file:
        artifact = Path(render(template))
        if not artifact.is_file() or artifact.stat().st_size < args.minimum_file_bytes:
            raise ValueError(f"required artifact missing or too small: {artifact}")
    ok, error = value["ok"], value.get("error", "")
    if args.metrics_file:
        payload = json.loads(Path(render(args.metrics_file)).read_text())
        if not isinstance(payload, dict):
            raise ValueError("metrics file must contain an object")
        if payload.get("passed") is False:
            ok, error = False, error or "output validation reported failure"
        value = dict(value, **payload)
        value.update(ok=ok, error=error)
    for location, expected in command_stress.parse_json_contains(args.expect_json_field_contains):
        if expected.casefold() not in str(command_stress.nested_value(value, location)).casefold():
            raise ValueError(f"JSON content assertion failed at {location}")
    if args.require_stdout and not row["events"]:
        raise ValueError("empty application protocol response")
    if args.expect_stdout_contains:
        content = "\n".join(base64.b64decode(event["data_base64"]).decode("utf-8", errors="replace") for event in row["events"])
        content += json.dumps(value, ensure_ascii=False)
        for expected in args.expect_stdout_contains:
            if expected.casefold() not in content.casefold():
                raise ValueError(f"response content assertion failed: {expected}")
    return value
