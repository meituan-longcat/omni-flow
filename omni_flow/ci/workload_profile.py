"""Bounded workload profiles for the shared-deployment examples pipeline."""

from __future__ import annotations

import re

from .manifest import Manifest, RunSpec, WorkloadBudgetSpec


WORKLOAD_PROFILES = ("quick", "release")
# The public CI entry points accept only the full acceptance workload.
CI_WORKLOAD_PROFILES = ("release",)


# Target-model CI keeps one deployment resident and submits every selected
# benchmark stream together.  Per-model manifests still provide the hard cap,
# while the model runtime separately limits resident GPU work.
_MIXED_STREAM_LIMITS = {"quick": 16, "release": 16}


def apply_workload_profile(
    manifest: Manifest,
    profile: str,
    *,
    suite_ids: list[str] | None = None,
) -> Manifest:
    """Cap commands without changing suite coverage, assertions, or baselines.

    Explicit benchmark selection remains manifest-owned.  Profiles only bound
    request volume and generated-media cost.  A load command that declares
    both requests/limit and concurrency retains at least two measured
    requests per worker so concurrency coverage is not reduced to a smoke test.

    Mixed execution already bounds the number of simultaneously active
    benchmark streams through ``execution.max_parallel_runs``.  Do not divide
    each benchmark's declared concurrency by that stream count: doing so turns
    a C8 performance contract into several unrelated C1 smoke streams and
    makes its baseline incomparable with the manifest.
    """
    if profile not in WORKLOAD_PROFILES:
        raise ValueError(f"unknown workload profile: {profile!r}")
    if manifest.profiles is None:
        raise ValueError(
            f"manifest {manifest.name!r} must declare example-owned quick/release profiles"
        )
    if profile == "quick" and not manifest.profiles.quick_enabled:
        raise ValueError(f"quick workload profile is disabled for {manifest.name!r}")
    if profile == "quick" and manifest.profiles.quick is None:
        raise ValueError(f"quick workload profile is not declared for {manifest.name!r}")
    budget = getattr(manifest.profiles, profile)

    selected = set(suite_ids or ())
    deployment_run_counts: dict[str, int] = {}
    for suite in manifest.suites:
        if (not selected or suite.id in selected) and suite.restart_policy != "per_run":
            deployment_run_counts[suite.deployment] = (
                deployment_run_counts.get(suite.deployment, 0) + len(suite.runs)
            )
    for suite in manifest.suites:
        if selected and suite.id not in selected:
            continue
        for run in suite.runs:
            # quick/release measure one deployment-wide mixed batch.  That
            # aggregate owns the blocking wall-time/throughput regression;
            # individual performance runs remain useful diagnostics but must
            # not independently fail on stale or missing legacy baselines.
            # A nonblocking batch cannot replace an explicit workload gate.
            # Per-run restarts never produce that aggregate: each independent
            # deployment retains its own blocking comparison.
            if (
                manifest.execution.batch_performance is not None
                and manifest.execution.batch_performance.blocking
                and manifest.execution.schedule == "mixed"
                and manifest.execution.max_parallel_runs > 1
                and suite.restart_policy != "per_run"
                and deployment_run_counts[suite.deployment] > 1
                and run.performance
            ):
                run.performance.blocking = False
                run.performance.missing_baseline = "record"
            explicit_quick_requests = (
                run.profile_quick_requests if profile == "quick" else None
            )
            preserve_candidate_workload = (
                _preserve_candidate_workload(run)
                and explicit_quick_requests is None
            ) or (
                profile == "release" and run.profile_preserve_release_workload
            )
            request_budget = explicit_quick_requests or _request_budget(run, budget)
            if explicit_quick_requests is not None:
                per_run_concurrency = min(
                    run.profile_quick_concurrency or explicit_quick_requests,
                    explicit_quick_requests,
                    budget.concurrency,
                )
            else:
                per_run_concurrency = min(
                    budget.concurrency,
                    max(1, request_budget // 2),
                )
            if run.concurrency is not None and not preserve_candidate_workload:
                run.concurrency.concurrency = min(
                    run.concurrency.concurrency, per_run_concurrency
                )
                run.concurrency.requests = max(
                    min(run.concurrency.requests, request_budget),
                    2 * run.concurrency.concurrency,
                )
            if run.command and not preserve_candidate_workload:
                run.command = _profile_command(
                    run.command,
                    run,
                    budget,
                    concurrency_limit=per_run_concurrency,
                    request_limit=request_budget,
                    strip_min_duration=(profile == "quick"),
                )
            elif run.command and profile == "quick":
                run.command = _strip_min_duration_flag(run.command)
            for evaluator in run.assertions.evaluators:
                evaluator.concurrency = min(
                    evaluator.concurrency, budget.concurrency
                )
                if (
                    explicit_quick_requests is not None
                    and evaluator.kind
                    in {"vision_pairwise_judge", "asr_pairwise_judge"}
                ):
                    evaluator.pairwise_sample_count = min(
                        evaluator.pairwise_sample_count,
                        explicit_quick_requests,
                    )
    return manifest


def _preserve_candidate_workload(run: RunSpec) -> bool:
    """Keep fixed candidate/baseline contracts bit-for-bit comparable.

    The protected Cosmos helper validates an intentional N4/C4 envelope.  A
    generated-media pairwise run whose declared request count already fits in
    the retained baseline sample set likewise owns its sampling, concurrency,
    and inference parameters.  Rewriting either command changes the candidate
    being compared and can manufacture an A/B regression.
    """

    command = run.command or ""
    if "omni_flow/examples/cosmos3/ci/tools/run_c4_workload.py" in command:
        return True
    # Action-tensor A/B baselines are sample-aligned rather than aggregate
    # score baselines.  Their checked-in candidate IDs and concurrency are an
    # immutable part of the comparison contract, so quick/release may reuse a
    # small fixed baseline but must not manufacture additional request IDs.
    if "-m omni_flow.ci.comparisons.action" in command:
        return True
    if run.case_type == "accuracy" and set(run.output_modalities) & {
        "audio",
        "image",
        "video",
    }:
        return True
    pairwise_count = max(
        (
            evaluator.pairwise_sample_count
            for evaluator in run.assertions.evaluators
            if evaluator.kind
            in {"vision_pairwise_judge", "asr_pairwise_judge"}
        ),
        default=0,
    )
    if not pairwise_count:
        return False
    declared_count = _numeric_flag(command, "requests")
    if declared_count is None and run.concurrency is not None:
        declared_count = run.concurrency.requests
    return declared_count is not None and declared_count <= pairwise_count


def profile_parallelism(profile: str) -> int:
    """Return the global mixed-stream budget for one deployment."""
    try:
        return _MIXED_STREAM_LIMITS[profile]
    except KeyError as error:
        raise ValueError(f"unknown workload profile: {profile!r}") from error


def _profile_command(
    command: str,
    run: RunSpec,
    budget: WorkloadBudgetSpec,
    *,
    concurrency_limit: int,
    request_limit: int | None = None,
    strip_min_duration: bool = False,
) -> str:
    if strip_min_duration:
        command = _strip_min_duration_flag(command)
    explicit_request_limit = request_limit is not None
    request_budget = request_limit or _request_budget(run, budget)
    generated_media = bool(
        set(run.output_modalities) & {"audio", "image", "video"}
    )
    protected_segments: list[tuple[str, str]] = []
    if "command_stress.py" in command:
        def _protect_stress_child(match: re.Match[str]) -> str:
            placeholder = f"__OMNI_CI_STRESS_CHILD_{len(protected_segments)}__"
            protected_segments.append((placeholder, match.group(2)))
            return f"{match.group(1)}{placeholder}"

        command = re.sub(
            r"(command_stress\.py\b[\s\S]*?\s--\s+)((?:\\\n|[^\n;])*)",
            _protect_stress_child,
            command,
        )

    concurrency = _numeric_flag(command, "concurrency")
    if concurrency is not None:
        concurrency = min(concurrency, concurrency_limit)
        command = _replace_numeric_flag(command, "concurrency", concurrency)
    else:
        concurrency = _numeric_assignment(command, "measured_concurrency")
        if concurrency is not None:
            concurrency = min(concurrency, concurrency_limit)
            command = _replace_numeric_assignment(
                command, "measured_concurrency", concurrency
            )

    for flag in ("requests", "num-requests", "limit", "sessions", "cycles"):
        current = _numeric_flag(command, flag)
        if current is None:
            continue
        target = min(current, request_budget)
        if (
            concurrency is not None
            and not generated_media
            and not explicit_request_limit
            and flag in {"requests", "num-requests", "limit", "sessions"}
        ):
            target = max(target, 2 * concurrency)
        command = _replace_numeric_flag(command, flag, target)

    measured_requests = _numeric_assignment(command, "measured_requests")
    if measured_requests is not None:
        target = min(measured_requests, request_budget)
        if (
            concurrency is not None
            and not generated_media
            and not explicit_request_limit
        ):
            target = max(target, 2 * concurrency)
        command = _replace_numeric_assignment(command, "measured_requests", target)

    for placeholder, original in protected_segments:
        command = command.replace(placeholder, original, 1)

    if set(run.output_modalities) & {"image", "video"}:
        steps = _numeric_flag(command, "steps")
        if steps is not None:
            profiled_steps = min(steps, budget.diffusion_steps)
            if run.profile_min_diffusion_steps is not None:
                profiled_steps = min(
                    steps,
                    max(profiled_steps, run.profile_min_diffusion_steps),
                )
            command = _replace_numeric_flag(
                command, "steps", profiled_steps
            )

    if "video" in run.output_modalities:
        if not run.profile_preserve_generation_dimensions:
            command = _cap_flag(command, "height", budget.video_height)
            command = _cap_flag(command, "width", budget.video_width)
            command = _cap_flag(command, "frames", budget.video_frames)
            command = _cap_flag(command, "num-frames", budget.video_frames)
        if (
            run.assertions.video_min_frames is not None
            and not run.profile_preserve_generation_dimensions
            and (
                _numeric_flag(command, "frames") is not None
                or _numeric_flag(command, "num-frames") is not None
            )
        ):
            run.assertions.video_min_frames = min(
                run.assertions.video_min_frames, budget.video_frames
            )
        profiled_frames = (
            _numeric_flag(command, "frames")
            or _numeric_flag(command, "num-frames")
        )
        fps = _numeric_flag(command, "fps")
        if (
            run.assertions.video_min_duration_s is not None
            and profiled_frames is not None
            and fps is not None
            and fps > 0
        ):
            # A profile may shorten a video while preserving its FPS. Keep
            # the duration assertion consistent with the transformed command;
            # one frame of slack matches the frame-count tolerance.
            profiled_min_duration_s = max(
                1.0 / fps, (profiled_frames - 1) / fps
            )
            run.assertions.video_min_duration_s = min(
                run.assertions.video_min_duration_s,
                profiled_min_duration_s,
            )
    elif "image" in run.output_modalities:
        if not run.profile_preserve_generation_dimensions:
            command = _cap_flag(command, "height", budget.image_height)
            command = _cap_flag(command, "width", budget.image_width)
    return command


def _request_budget(run: RunSpec, budget: WorkloadBudgetSpec) -> int:
    modalities = set(run.input_modalities) | set(run.output_modalities)
    if "video" in modalities:
        selected = budget.video_requests
    elif "image" in modalities:
        selected = budget.image_requests
    elif "audio" in modalities:
        selected = budget.audio_requests
    else:
        selected = budget.text_requests
    pairwise_count = max(
        (
            evaluator.pairwise_sample_count
            for evaluator in run.assertions.evaluators
            if evaluator.kind
            in {"vision_pairwise_judge", "asr_pairwise_judge"}
        ),
        default=0,
    )
    return max(selected, pairwise_count)


def _numeric_flag(command: str, flag: str) -> int | None:
    match = _numeric_flag_pattern(flag).search(command)
    if not match:
        return None
    return int(match.group("default") or match.group("literal"))


def _replace_numeric_flag(command: str, flag: str, value: int) -> str:
    return _numeric_flag_pattern(flag).sub(
        lambda match: (
            f"{match.group('prefix')}{match.group('quote')}"
            f"{value}{match.group('quote')}"
        ),
        command,
    )


def _numeric_flag_pattern(flag: str) -> re.Pattern[str]:
    return re.compile(
        rf"(?<!\S)(?P<prefix>--{re.escape(flag)}\s+)"
        rf"(?P<quote>[\"']?)"
        rf"(?:\$\{{[A-Za-z_][A-Za-z0-9_]*:-(?P<default>\d+)\}}|"
        rf"(?P<literal>\d+))(?P=quote)"
    )


def _strip_min_duration_flag(command: str) -> str:
    return re.sub(
        r"(?<!\S)--min-duration-s\s+[\"']?(?:\$\{[A-Za-z_][A-Za-z0-9_]*:-[0-9.]+\}|[0-9.]+)[\"']?\s*",
        "",
        command,
    )


def _numeric_assignment(command: str, name: str) -> int | None:
    match = _numeric_assignment_pattern(name).search(command)
    if not match:
        return None
    return int(match.group("default") or match.group("literal"))


def _replace_numeric_assignment(command: str, name: str, value: int) -> str:
    return _numeric_assignment_pattern(name).sub(
        lambda match: (
            f"{match.group('prefix')}{match.group('quote')}"
            f"{value}{match.group('quote')}"
        ),
        command,
    )


def _numeric_assignment_pattern(name: str) -> re.Pattern[str]:
    return re.compile(
        rf"(?<![A-Za-z0-9_])(?P<prefix>{re.escape(name)}\s*=\s*)"
        rf"(?P<quote>[\"']?)"
        rf"(?:\$\{{[A-Za-z_][A-Za-z0-9_]*:-(?P<default>\d+)\}}|"
        rf"(?P<literal>\d+))(?P=quote)"
    )


def _cap_flag(command: str, flag: str, maximum: int) -> str:
    # A compound shell workload can invoke multiple programs with the same
    # option (for example, fixture ``--frames 17`` followed by model
    # ``--frames 1``).  Cap each occurrence independently; copying the first
    # value onto every match silently changes request semantics.
    return _numeric_flag_pattern(flag).sub(
        lambda match: (
            f"{match.group('prefix')}{match.group('quote')}"
            f"{min(int(match.group('default') or match.group('literal')), maximum)}"
            f"{match.group('quote')}"
        ),
        command,
    )
