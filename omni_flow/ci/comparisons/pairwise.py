"""Deferred, order-balanced pairwise judging for retained CI artifacts.

Candidate model processes are intentionally not involved here.  A candidate
run first writes an immutable artifact manifest, releases its accelerators,
and this module then compares the retained candidate artifacts with an
immutable baseline using a separately started vision or ASR judge.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import math
import os
import re
import tempfile
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from PIL import Image
import yaml

from ..evaluators import (_judge_request_spec, _audio_request_spec,
    _judge_response_text, _audio_response_text)
from omni_flow.utils.client.batch import (run_sequences, invocation_directory,
    measured_wall_s, TIMING_IDENTITY, executable)
from ..manifest import EvaluatorSpec
from ..media import sample_video_frames


Decision = Literal["A", "B", "A==B"]
PhysicalDecision = Literal["baseline", "candidate", "equal"]
_PAIRWISE_KINDS = {"vision_pairwise_judge", "asr_pairwise_judge"}
_DECISION_RE = re.compile(r"(?<![A-Z])(?:A\s*==\s*B|A|B)(?![A-Z])", re.I)
_ALLOWED_DECISIONS = ("A", "B", "A==B")
_DEFAULT_PROMPT_CONFIG = Path(__file__).with_name("prompts.yaml")


@dataclass(frozen=True)
class ArtifactSample:
    sample_id: str
    path: Path
    sha256: str
    reference: str
    prompt: str


@dataclass(frozen=True)
class PairwisePrompt:
    profile: str
    kind: str
    decision_policy: str
    allowed_decisions: tuple[str, ...]
    prompt: str
    template_sha256: str
    config_path: str | None
    config_sha256: str | None


def run_pairwise_judge(
    *,
    spec: EvaluatorSpec,
    baseline_manifest: Path,
    candidate_manifest: Path,
    output_path: Path,
    prerequisite_summary: Path | None = None,
    prompt_config: Path | None = None,
) -> dict[str, Any]:
    """Compare the declared matching sample prefix and atomically write a report."""

    if spec.kind not in _PAIRWISE_KINDS:
        raise ValueError(f"unsupported deferred pairwise kind: {spec.kind}")
    if prerequisite_summary is not None:
        _require_candidate_prerequisite(prerequisite_summary)

    prompt_contract = load_pairwise_prompt(
        kind=spec.kind,
        profile=spec.prompt_profile,
        inline_prompt=spec.prompt,
        config_path=prompt_config,
    )
    effective_spec = spec.model_copy(update={"prompt": prompt_contract.prompt})

    baseline = _load_artifact_manifest(baseline_manifest)
    candidate = _load_artifact_manifest(candidate_manifest)
    if baseline["modality"] != candidate["modality"]:
        raise ValueError("baseline and candidate modalities differ")
    expected_modality = "audio" if spec.kind == "asr_pairwise_judge" else "vision"
    actual_modality = baseline["modality"]
    if expected_modality == "audio" and actual_modality != "audio":
        raise ValueError("ASR pairwise judge requires audio manifests")
    if expected_modality == "vision" and actual_modality not in {"image", "video"}:
        raise ValueError("vision pairwise judge requires image or video manifests")

    baseline_samples = {item.sample_id: item for item in baseline["samples"]}
    candidate_samples = {item.sample_id: item for item in candidate["samples"]}
    if len(baseline_samples) < spec.pairwise_sample_count:
        raise ValueError(
            f"pairwise judge requires at least {spec.pairwise_sample_count} "
            f"baseline samples, found {len(baseline_samples)}"
        )
    if len(candidate_samples) < spec.pairwise_sample_count:
        raise ValueError(
            f"pairwise judge requires at least {spec.pairwise_sample_count} "
            f"candidate samples, found {len(candidate_samples)}"
        )
    # Quick may capture only the shared prefix, while release may retain extra
    # measured samples for absolute judging and performance. Keep the promoted
    # baseline authoritative for the declared pairwise prefix; arbitrary
    # candidate subsets and reordered prefixes remain invalid.
    sample_ids = [
        item.sample_id
        for item in baseline["samples"][: spec.pairwise_sample_count]
    ]
    expected_ids = set(sample_ids)
    candidate_prefix_ids = {
        item.sample_id
        for item in candidate["samples"][: spec.pairwise_sample_count]
    }
    if expected_ids != candidate_prefix_ids:
        missing_candidate = sorted(expected_ids - candidate_prefix_ids)
        missing_baseline = sorted(candidate_prefix_ids - expected_ids)
        raise ValueError(
            "pairwise sample IDs differ: "
            f"missing_candidate={missing_candidate}, missing_baseline={missing_baseline}"
        )
    prompts: list[str] = []
    for sample_id in sample_ids:
        baseline_prompt = baseline_samples[sample_id].prompt.strip()
        candidate_prompt = candidate_samples[sample_id].prompt.strip()
        if not baseline_prompt or not candidate_prompt:
            raise ValueError(
                f"pairwise sample {sample_id!r} requires a non-empty "
                "generation prompt"
            )
        if baseline_prompt != candidate_prompt:
            raise ValueError(
                f"sample {sample_id!r} has different immutable generation prompts"
            )
        prompts.append(baseline_prompt)
    normalized_prompts = {prompt.casefold() for prompt in prompts}
    if len(normalized_prompts) != len(prompts):
        raise ValueError(
            "pairwise generation prompts must be distinct for every sample: "
            f"found {len(normalized_prompts)} unique prompts for "
            f"{len(prompts)} samples"
        )

    results: list[dict[str, Any] | None] = [None] * len(sample_ids)
    workers = min(spec.concurrency, len(sample_ids))
    worker_cap = os.environ.get("OMNI_CI_MEDIA_JUDGE_MAX_WORKERS")
    if worker_cap is not None:
        try:
            parsed_cap = int(worker_cap)
        except ValueError as error:
            raise ValueError(
                "OMNI_CI_MEDIA_JUDGE_MAX_WORKERS must be a positive integer"
            ) from error
        if parsed_cap < 1:
            raise ValueError(
                "OMNI_CI_MEDIA_JUDGE_MAX_WORKERS must be a positive integer"
            )
        workers = min(workers, parsed_cap)
    prepared = []
    for sequence,sample_id in enumerate(sample_ids):
        base,test=baseline_samples[sample_id],candidate_samples[sample_id]
        common=dict(sequence=sequence,sample_id=sample_id,reference=base.reference,
            baseline=_sample_identity(base,baseline_manifest),candidate=_sample_identity(test,candidate_manifest))
        try:
            if base.reference != test.reference:
                raise ValueError(f"sample {sample_id!r} has different immutable references")
            if base.sha256==test.sha256:
                value=(_judge_vision_pair(effective_spec,base,test) if spec.kind=="vision_pairwise_judge"
                    else _judge_asr_pair(effective_spec,base,test))
                results[sequence]=dict(common,duration_ms=0.0,duration_boundary="content identity; no judge IO",**value)
                continue
            if spec.kind=="vision_pairwise_judge":
                context,requests=_vision_pair_inputs(effective_spec,base,test)
            else:
                _asr_metric(effective_spec,base)
                context=None
                requests=[_audio_request_spec(effective_spec,sample.path) for sample in (base,test)]
            prepared.append(dict(sequence=sequence,common=common,baseline=base,candidate=test,
                context=context,requests=requests))
        except Exception as error:
            results[sequence]=dict(common,passed=False,error=str(error),error_type=type(error).__name__)
    native=None
    evidence_directory=None
    launch_failure=None
    if prepared:
        evidence_directory=invocation_directory(output_path.with_suffix(".native"))
        evidence_directory.mkdir(parents=True,exist_ok=True)
        lineage=dict(requested_count=sum(len(pair["requests"]) for pair in prepared),concurrency=workers,
            timing_identity=TIMING_IDENTITY,executable=None,sha256=None)
        try:
            binary=executable()
            lineage.update(executable=binary,sha256=hashlib.sha256(Path(binary).read_bytes()).hexdigest())
        except Exception as error:
            lineage["resolution_error"]=f"{type(error).__name__}: {error}"
        _atomic_json(evidence_directory/"preparation.json",lineage)
        try:
            # One native owner schedules all pairs; each pair retains its causal
            # two-request chain. Python evaluates only after every IO owner joins.
            native=run_sequences([pair["requests"] for pair in prepared],[],concurrency=workers,
                warmup_concurrency=1,timeout_s=spec.timeout_s,
                directory=evidence_directory)
            rows={int(row["id"].rsplit("-",1)[1]):row for row in native["requests"]}
        except Exception as error:
            launch_failure=f"{type(error).__name__}: {error}"
            log=evidence_directory/"native.log"
            if not log.exists():log.write_text("Native launch facade failed before the child produced a log: "+launch_failure+"\n")
            for pair in prepared:
                results[pair["sequence"]]=dict(pair["common"],passed=False,error=str(error),error_type=type(error).__name__)
        else:
            for index,pair in enumerate(prepared):
                try:
                    pair_rows=[rows.get(index*2+offset) for offset in range(2)]
                    if any(row is None for row in pair_rows):
                        failure=next((row["error"] for row in pair_rows if row and row.get("error")),None)
                        raise RuntimeError(failure or "native pair chain did not start every request")
                    responses=[]
                    for row in pair_rows:
                        if row.get("error"):raise RuntimeError(row["error"])
                        value=json.loads(b"".join(base64.b64decode(event["data_base64"],validate=True) for event in row["events"]))
                        responses.append((_judge_response_text if spec.kind=="vision_pairwise_judge" else _audio_response_text)(value))
                    value=(_judge_vision_pair(effective_spec,pair["baseline"],pair["candidate"],responses,pair["context"])
                        if spec.kind=="vision_pairwise_judge" else _judge_asr_pair(effective_spec,pair["baseline"],pair["candidate"],responses))
                    duration=(pair_rows[-1]["drained_ns"]-pair_rows[0]["start_ns"])/1e6
                    results[pair["sequence"]]=dict(pair["common"],duration_ms=duration,
                        duration_boundary="Rust pair first send to final response drain",timing_identity=TIMING_IDENTITY,
                        native_arrivals=[{key:row[key] for key in ("id","lane","start_ns","headers_ns","terminal_ns","drained_ns")} for row in pair_rows],**value)
                except Exception as error:
                    results[pair["sequence"]]=dict(pair["common"],passed=False,error=str(error),error_type=type(error).__name__)
    completed = [item for item in results if item is not None]
    report = _aggregate(spec, completed)
    report["client_runtime"]="rust" if native is not None else "offline"
    if evidence_directory is not None:report["native_evidence_directory"]=str(evidence_directory)
    if launch_failure is not None:report["native_launch_failure"]=launch_failure
    report["native_request_count"]=sum(len(pair["requests"]) for pair in prepared)
    if native is not None:
        report["native"]={key:native[key] for key in ("timing_identity","clock","arrival_schedule","client_sha256",
            "raw_events_file","errors","not_started_request_count")}
        report["native"]["wall_time_s"]=measured_wall_s(native)
        report["passed"]=report["passed"] and native["passed"]
    report.update(
        {
            "schema_version": "1.0",
            "kind": spec.kind,
            "judge": {
                "model": spec.model,
                "model_revision": spec.model_revision,
                "endpoint": spec.endpoint,
                "protocol": spec.protocol,
                "prompt_contract": {
                    "profile": prompt_contract.profile,
                    "decision_policy": prompt_contract.decision_policy,
                    "allowed_decisions": list(prompt_contract.allowed_decisions),
                    "template_sha256": prompt_contract.template_sha256,
                    "config_path": prompt_contract.config_path,
                    "config_sha256": prompt_contract.config_sha256,
                },
            },
            "baseline_manifest": _manifest_identity(baseline_manifest),
            "candidate_manifest": _manifest_identity(candidate_manifest),
            "prerequisite_summary": (
                _manifest_identity(prerequisite_summary)
                if prerequisite_summary is not None
                else None
            ),
            "samples": completed,
        }
    )
    _atomic_json(output_path, report)
    return report


def _judge_vision_pair(
    spec: EvaluatorSpec,
    baseline: ArtifactSample,
    candidate: ArtifactSample,
    responses: list[str] | None = None,
    prepared: tuple | None = None,
) -> dict[str, Any]:
    """Pure scoring over completed replies; never initiates request IO."""
    reference = baseline.reference
    if baseline.prompt.strip() != reference.strip():
        # Joint media can retain a transcript separately from the generation
        # request. Visual alignment must include that immutable request too.
        reference = f"Generation prompt: {baseline.prompt}\nReference: {reference}"
    prompt = (spec.prompt or "").replace("{reference}", reference)

    # A probabilistic vision model must not manufacture a preference between
    # byte-identical retained artifacts. Besides being logically exact, this
    # content-addressed fast path makes initial baseline self-comparison
    # deterministic while every changed candidate still uses the real judge.
    if baseline.sha256 == candidate.sha256:
        def identical(
            order: Literal["baseline_candidate", "candidate_baseline"],
        ) -> dict[str, Any]:
            first_sample, second_sample = (
                (baseline, candidate)
                if order == "baseline_candidate"
                else (candidate, baseline)
            )
            return {
                "order": order,
                "request": {
                    "prompt": prompt,
                    "first_sha256": first_sample.sha256,
                    "second_sha256": second_sample.sha256,
                    "first_content_items": 0,
                    "second_content_items": 0,
                },
                "response": json.dumps(
                    {
                        "decision": "A==B",
                        "reason": "byte-identical retained artifacts",
                    },
                    separators=(",", ":"),
                ),
                "parsed_response": {
                    "decision": "A==B",
                    "reason": "byte-identical retained artifacts",
                },
                "decision": "A==B",
                "physical_decision": "equal",
                "identity_short_circuit": True,
            }

        result = _pair_result(
            identical("baseline_candidate"),
            identical("candidate_baseline"),
        )
        result["identity_short_circuit"] = True
        return result

    if prepared is None or responses is None or len(responses)!=2:
        raise ValueError("changed vision pair requires prepared media and two completed replies")
    prompt,base_content,test_content=prepared
    replies=iter(responses)

    def invoke(
        *,
        order: Literal["baseline_candidate", "candidate_baseline"],
    ) -> dict[str, Any]:
        first, second = (
            (base_content, test_content)
            if order == "baseline_candidate"
            else (test_content, base_content)
        )
        text = prompt
        raw = next(replies)
        decision, parsed = _parse_decision(raw)
        first_sample, second_sample = (
            (baseline, candidate)
            if order == "baseline_candidate"
            else (candidate, baseline)
        )
        return {
            "order": order,
            # The retained media are already content-addressed by the parent
            # sample record. Repeating base64 pixels here would make a
            # A 32-pair audit several times larger without adding evidence.
            "request": {
                "prompt": text,
                "first_sha256": first_sample.sha256,
                "second_sha256": second_sample.sha256,
                "first_content_items": len(first),
                "second_content_items": len(second),
            },
            "response": raw,
            "parsed_response": parsed,
            "decision": decision,
            "physical_decision": _physical_decision(decision, order),
        }

    forward = invoke(order="baseline_candidate")
    reverse = invoke(order="candidate_baseline")
    return _pair_result(forward, reverse)


def _vision_pair_inputs(spec,baseline,candidate):
    reference=baseline.reference
    if baseline.prompt.strip()!=reference.strip():
        reference=f"Generation prompt: {baseline.prompt}\nReference: {reference}"
    prompt=(spec.prompt or "").replace("{reference}",reference)
    base=_vision_content(baseline.path,sample_size=spec.sample_size)
    test=_vision_content(candidate.path,sample_size=spec.sample_size)
    requests=[]
    for first,second in ((base,test),(test,base)):
        content=[{"type":"text","text":prompt},{"type":"text","text":"Output A:"},*first,
            {"type":"text","text":"Output B:"},*second]
        requests.append(_judge_request_spec(spec,[{"role":"user","content":content}]))
    return (prompt,base,test),requests


def load_pairwise_prompt(
    *,
    kind: str,
    profile: str | None = None,
    inline_prompt: str | None = None,
    config_path: Path | None = None,
) -> PairwisePrompt:
    """Load and validate the immutable A/B judge instruction contract."""

    if kind not in _PAIRWISE_KINDS:
        raise ValueError(f"unsupported deferred pairwise kind: {kind}")
    if inline_prompt is not None:
        prompt = inline_prompt.strip()
        if not prompt:
            raise ValueError("inline pairwise prompt cannot be empty")
        policy = (
            "model_choice"
            if kind == "vision_pairwise_judge"
            else "reference_error_rate"
        )
        return PairwisePrompt(
            profile="inline",
            kind=kind,
            decision_policy=policy,
            allowed_decisions=_ALLOWED_DECISIONS,
            prompt=prompt,
            template_sha256=_sha256_text(prompt),
            config_path=None,
            config_sha256=None,
        )

    requested_source = config_path or _DEFAULT_PROMPT_CONFIG
    if requested_source.is_symlink():
        raise ValueError(
            f"pairwise prompt config must not be a symlink: {requested_source}"
        )
    source = requested_source.resolve(strict=True)
    if not source.is_file():
        raise ValueError(f"pairwise prompt config must be a regular file: {source}")
    raw = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or raw.get("schema_version") != "1.0":
        raise ValueError("pairwise prompt config requires schema_version 1.0")
    defaults = raw.get("defaults")
    profiles = raw.get("profiles")
    if not isinstance(defaults, dict) or not isinstance(profiles, dict):
        raise ValueError(
            "pairwise prompt config requires defaults and profiles mappings"
        )
    selected = profile or defaults.get(kind)
    if not isinstance(selected, str) or not selected.strip():
        raise ValueError(f"no pairwise prompt profile configured for {kind}")
    value = profiles.get(selected)
    if not isinstance(value, dict):
        raise ValueError(f"unknown pairwise prompt profile: {selected}")
    if value.get("kind") != kind:
        raise ValueError(f"pairwise prompt profile {selected} has the wrong kind")
    decisions = value.get("allowed_decisions")
    if decisions != list(_ALLOWED_DECISIONS):
        raise ValueError(
            f"pairwise prompt profile {selected} must allow exactly A, B, and A==B"
        )
    expected_policy = (
        "model_choice" if kind == "vision_pairwise_judge" else "reference_error_rate"
    )
    if value.get("decision_policy") != expected_policy:
        raise ValueError(
            f"pairwise prompt profile {selected} requires decision_policy={expected_policy}"
        )
    prompt = value.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError(f"pairwise prompt profile {selected} has an empty prompt")
    prompt = prompt.strip()
    if kind == "vision_pairwise_judge" and "{reference}" not in prompt:
        raise ValueError(
            f"vision pairwise prompt profile {selected} needs {{reference}}"
        )
    return PairwisePrompt(
        profile=selected,
        kind=kind,
        decision_policy=expected_policy,
        allowed_decisions=_ALLOWED_DECISIONS,
        prompt=prompt,
        template_sha256=_sha256_text(prompt),
        config_path=str(source),
        config_sha256=_sha256_file(source),
    )


def _asr_metric(spec,baseline):
    if spec.protocol!="openai_audio":raise ValueError("ASR pairwise judge requires openai_audio")
    metric=spec.metric or "wer"
    if metric not in {"wer","cer"}:raise ValueError("ASR pairwise judge metric must be wer or cer")
    if not baseline.reference.strip():
        raise ValueError("ASR pairwise judge requires an immutable transcript reference")
    return metric


def _judge_asr_pair(
    spec: EvaluatorSpec,
    baseline: ArtifactSample,
    candidate: ArtifactSample,
    responses: list[str] | None = None,
) -> dict[str, Any]:
    """Pure ASR scoring; each completed artifact transcript is reused twice."""
    metric=_asr_metric(spec,baseline)

    # Byte-identical content is an exact tie. Re-transcribing the same WAV
    # four times can otherwise turn decoder nondeterminism into a fabricated
    # preference and position bias during initial baseline self-comparison.
    if baseline.sha256 == candidate.sha256:
        def identical(
            order: Literal["baseline_candidate", "candidate_baseline"],
        ) -> dict[str, Any]:
            first, second = (
                (baseline, candidate)
                if order == "baseline_candidate"
                else (candidate, baseline)
            )
            return {
                "order": order,
                "request": {
                    "first_sha256": first.sha256,
                    "second_sha256": second.sha256,
                    "reference": baseline.reference,
                    "metric": metric,
                },
                "response": {
                    "first_transcript": baseline.reference,
                    "second_transcript": baseline.reference,
                    "first_error_rate": 0.0,
                    "second_error_rate": 0.0,
                },
                "decision": "A==B",
                "physical_decision": "equal",
                "identity_short_circuit": True,
            }

        result = _pair_result(
            identical("baseline_candidate"),
            identical("candidate_baseline"),
        )
        result["identity_short_circuit"] = True
        return result

    if responses is None or len(responses)!=2:
        raise ValueError("changed ASR pair requires two completed transcripts")

    from ..quality import character_error_rate, word_error_rate

    def cer_ignoring_punctuation(reference: str, hypothesis: str) -> float:
        def normalize(value: str) -> str:
            return "".join(
                character
                for character in value
                if not unicodedata.category(character).startswith("P")
            )

        return character_error_rate(normalize(reference), normalize(hypothesis))

    # TTS intelligibility should not change solely because the ASR judge emits
    # different punctuation for the same spoken content. Keep this normalization
    # local to pairwise CER so existing standalone accuracy baselines are stable.
    distance = word_error_rate if metric == "wer" else cer_ignoring_punctuation

    # ASR is a scorer for each individual artifact, not an order-sensitive
    # pairwise model.  Transcribe each immutable WAV exactly once and reuse the
    # result in both presentations.  Reissuing the same audio in the reverse
    # pass lets decode/batching nondeterminism fabricate an order inconsistency.
    baseline_text,candidate_text = responses
    baseline_error = float(distance(baseline.reference, baseline_text))
    candidate_error = float(distance(baseline.reference, candidate_text))

    def invoke(
        *,
        order: Literal["baseline_candidate", "candidate_baseline"],
    ) -> dict[str, Any]:
        first, second = (
            (baseline, candidate)
            if order == "baseline_candidate"
            else (candidate, baseline)
        )
        first_text, second_text = (
            (baseline_text, candidate_text)
            if order == "baseline_candidate"
            else (candidate_text, baseline_text)
        )
        first_error, second_error = (
            (baseline_error, candidate_error)
            if order == "baseline_candidate"
            else (candidate_error, baseline_error)
        )
        if math.isclose(first_error, second_error, rel_tol=0.0, abs_tol=1e-12):
            decision: Decision = "A==B"
        elif first_error < second_error:
            decision = "A"
        else:
            decision = "B"
        return {
            "order": order,
            "request": {
                "first_sha256": first.sha256,
                "second_sha256": second.sha256,
                "reference": baseline.reference,
                "metric": metric,
            },
            "response": {
                "first_transcript": first_text,
                "second_transcript": second_text,
                "first_error_rate": first_error,
                "second_error_rate": second_error,
            },
            "decision": decision,
            "physical_decision": _physical_decision(decision, order),
        }

    forward = invoke(order="baseline_candidate")
    reverse = invoke(order="candidate_baseline")
    return _pair_result(forward, reverse)


def _pair_result(forward: dict[str, Any], reverse: dict[str, Any]) -> dict[str, Any]:
    consistent = forward["physical_decision"] == reverse["physical_decision"]
    physical = forward["physical_decision"] if consistent else None
    return {
        "passed": consistent,
        "order_consistent": consistent,
        "physical_decision": physical,
        "forward": forward,
        "reverse": reverse,
    }


def _aggregate(spec: EvaluatorSpec, results: list[dict[str, Any]]) -> dict[str, Any]:
    complete = len(results) == spec.pairwise_sample_count
    successful = [item for item in results if "forward" in item and "reverse" in item]
    consistent = [item for item in successful if item.get("order_consistent") is True]
    consistency_rate = len(consistent) / len(results) if results else 0.0
    counts = {"baseline": 0, "candidate": 0, "equal": 0, "inconsistent": 0}
    vote_counts = {"baseline": 0, "candidate": 0, "equal": 0}
    first_choices = 0
    non_tie_calls = 0
    for item in successful:
        if item.get("order_consistent"):
            counts[str(item["physical_decision"])] += 1
        else:
            counts["inconsistent"] += 1
        for order in ("forward", "reverse"):
            call = item[order]
            decision = call["decision"]
            physical = call.get("physical_decision")
            if physical is None:
                physical = _physical_decision(
                    decision,
                    (
                        "baseline_candidate"
                        if order == "forward"
                        else "candidate_baseline"
                    ),
                )
            vote_counts[str(physical)] += 1
            if decision != "A==B":
                non_tie_calls += 1
                first_choices += int(decision == "A")
    first_position_rate = first_choices / non_tie_calls if non_tie_calls else 0.5
    position_bias = abs(first_position_rate - 0.5)
    total_votes = sum(vote_counts.values())
    candidate_vote_score = vote_counts["candidate"] + 0.5 * vote_counts["equal"]
    candidate_win_rate = candidate_vote_score / total_votes if total_votes else 0.0
    candidate_loss_rate = vote_counts["baseline"] / total_votes if total_votes else 1.0
    all_votes_equal = bool(total_votes) and vote_counts["equal"] == total_votes
    configured_win_floor = spec.pairwise_min_candidate_win_rate
    candidate_vote_passed = (
        all_votes_equal or candidate_win_rate > 0.5
        if configured_win_floor is None
        else candidate_win_rate >= configured_win_floor
    )
    checks = {
        "complete": complete and len(successful) == len(results),
        # A==B-only self comparisons are an explicit no-regression result.
        # Otherwise the candidate must win a strict majority after combining
        # both AB and BA votes; ties contribute half a vote to each side.  A
        # stochastic generator may opt into an explicit reviewed
        # non-inferiority floor without changing the repository default.
        "candidate_vote_majority": candidate_vote_passed,
    }
    diagnostics = {
        "order_consistency": consistency_rate >= spec.pairwise_min_order_consistency,
        "position_bias": position_bias <= spec.pairwise_max_position_bias,
        "candidate_loss_rate": candidate_loss_rate
        <= spec.pairwise_max_candidate_loss_rate,
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "diagnostics": diagnostics,
        "sample_count": len(results),
        "successful_sample_count": len(successful),
        "decision_counts": counts,
        "vote_counts": vote_counts,
        "order_consistency_rate": consistency_rate,
        "first_position_selection_rate": first_position_rate,
        "position_bias": position_bias,
        "candidate_win_rate": candidate_win_rate,
        "candidate_loss_rate": candidate_loss_rate,
        "thresholds": {
            "sample_count": spec.pairwise_sample_count,
            "candidate_win_rate": (
                ">0.5 (or all A==B)"
                if configured_win_floor is None
                else f">={configured_win_floor:g}"
            ),
        },
        "diagnostic_thresholds": {
            "min_order_consistency": spec.pairwise_min_order_consistency,
            "max_position_bias": spec.pairwise_max_position_bias,
            "max_candidate_loss_rate": spec.pairwise_max_candidate_loss_rate,
        },
    }


def _load_artifact_manifest(path: Path) -> dict[str, Any]:
    source = path.resolve(strict=True)
    value = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or value.get("schema_version") != "1.0":
        raise ValueError(f"unsupported artifact manifest: {source}")
    modality = value.get("modality")
    if modality not in {"image", "video", "audio"}:
        raise ValueError(f"artifact manifest has invalid modality: {modality!r}")
    raw_samples = value.get("samples")
    if not isinstance(raw_samples, list) or not raw_samples:
        raise ValueError("artifact manifest requires non-empty samples")
    samples: list[ArtifactSample] = []
    seen: set[str] = set()
    for raw in raw_samples:
        if not isinstance(raw, dict):
            raise ValueError("artifact sample must be an object")
        sample_id = str(raw.get("sample_id", "")).strip()
        if not sample_id or sample_id in seen:
            raise ValueError(
                f"artifact sample_id is empty or duplicated: {sample_id!r}"
            )
        seen.add(sample_id)
        relative = Path(str(raw.get("path", "")))
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or str(relative) in {"", "."}
        ):
            raise ValueError(f"artifact sample path is unsafe: {relative}")
        candidate = source.parent / relative
        if candidate.is_symlink():
            raise ValueError(f"artifact sample must not be a symlink: {relative}")
        resolved = candidate.resolve(strict=True)
        resolved.relative_to(source.parent)
        if not resolved.is_file():
            raise ValueError(f"artifact sample is not a regular file: {relative}")
        expected_hash = str(raw.get("sha256", ""))
        actual_hash = _sha256_file(resolved)
        if expected_hash != actual_hash:
            raise ValueError(f"artifact sample hash mismatch: {relative}")
        samples.append(
            ArtifactSample(
                sample_id=sample_id,
                path=resolved,
                sha256=actual_hash,
                reference=str(raw.get("reference", "")),
                prompt=str(raw.get("prompt", "")),
            )
        )
    return {"modality": modality, "samples": samples}


def _require_candidate_prerequisite(path: Path) -> None:
    value = json.loads(path.read_text(encoding="utf-8"))
    verdict = value.get("verdict", value.get("pipeline_verdict"))
    if verdict == "passed":
        return
    judge_phase = value.get("judge_phase")
    suites = value.get("suites")
    cleanup = value.get("cleanup")
    infrastructure = [
        value.get("managed_redis", {}),
        value.get("owned_shm", {}),
        value.get("owned_ray_tmp", {}),
    ]
    deferred_candidate_passed = (
        verdict == "planned"
        and not value.get("failure")
        and isinstance(judge_phase, dict)
        and judge_phase.get("mode") == "deferred_candidate"
        and judge_phase.get("pending") is True
        and isinstance(suites, list)
        and bool(suites)
        and all(
            isinstance(suite, dict)
            and suite.get("verdict") == "passed"
            and all(
                isinstance(run, dict) and run.get("verdict") == "passed"
                for run in suite.get("runs", [])
            )
            for suite in suites
        )
        and isinstance(cleanup, dict)
        and cleanup.get("passed") is True
        and all(
            isinstance(report, dict)
            and (
                not report.get("enabled")
                or report.get("status")
                in {"stopped", "not_required", "not_started"}
            )
            for report in infrastructure
        )
    )
    if deferred_candidate_passed:
        return
    raise ValueError(
        f"candidate no-judge prerequisite did not pass: {path}: {verdict!r}"
    )


def _vision_content(path: Path, *, sample_size: int) -> list[dict[str, Any]]:
    if path.suffix.casefold() in {".png", ".jpg", ".jpeg", ".webp"}:
        mime = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}.get(
            path.suffix.casefold(), "image/png"
        )
        return [_image_content(path.read_bytes(), mime)]
    sampled = sample_video_frames(path, sample_size=sample_size)
    content: list[dict[str, Any]] = []
    for frame_index, frame in sampled.frames:
        last_frame = max(0, sampled.frame_count - 1)
        progress = 0.0 if last_frame == 0 else frame_index / last_frame
        buffer = io.BytesIO()
        Image.fromarray(frame).convert("RGB").save(buffer, format="PNG")
        content.append(
            {
                "type": "text",
                "text": (
                    f"Frame {frame_index}/{last_frame} "
                    f"({progress:.1%} elapsed):"
                ),
            }
        )
        content.append(_image_content(buffer.getvalue(), "image/png"))
    return content


def _image_content(data: bytes, mime: str) -> dict[str, Any]:
    encoded = base64.b64encode(data).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}}


def _parse_decision(text: str) -> tuple[Decision, Any]:
    parsed: Any = None
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            parsed = json.loads(match.group(0))
    raw = parsed.get("decision") if isinstance(parsed, dict) else None
    if not isinstance(raw, str):
        # A non-JSON compatibility response is accepted only when its entire
        # content is one of the three allowed decisions.  Picking the first
        # token from prose such as "maybe A or B" would silently manufacture
        # a preference.
        collapsed = text.strip()
        match = _DECISION_RE.fullmatch(collapsed)
        raw = match.group(0) if match else None
    normalized = re.sub(r"\s+", "", raw.upper()) if isinstance(raw, str) else ""
    if normalized not in {"A", "B", "A==B"}:
        raise ValueError("judge response must choose exactly A, B, or A==B")
    return normalized, parsed


def _physical_decision(
    decision: Decision,
    order: Literal["baseline_candidate", "candidate_baseline"],
) -> PhysicalDecision:
    if decision == "A==B":
        return "equal"
    if order == "baseline_candidate":
        return "baseline" if decision == "A" else "candidate"
    return "candidate" if decision == "A" else "baseline"


def _sample_identity(sample: ArtifactSample, manifest: Path) -> dict[str, Any]:
    return {
        "path": sample.path.relative_to(manifest.resolve().parent).as_posix(),
        "sha256": sample.sha256,
    }


def _manifest_identity(path: Path) -> dict[str, Any]:
    resolved = path.resolve(strict=True)
    return {"path": str(resolved), "sha256": _sha256_file(resolved)}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=sorted(_PAIRWISE_KINDS), required=True)
    parser.add_argument("--baseline-manifest", type=Path, required=True)
    parser.add_argument("--candidate-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidate-summary", type=Path)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument(
        "--protocol",
        choices=("openai_chat", "openai_audio"),
        required=True,
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--sample-count", type=int, default=32)
    parser.add_argument("--sample-size", type=int, default=8)
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--timeout-s", type=int, default=600)
    parser.add_argument("--metric", choices=("wer", "cer"))
    parser.add_argument("--prompt")
    parser.add_argument("--prompt-profile")
    parser.add_argument("--prompt-config", type=Path)
    parser.add_argument("--max-position-bias", type=float, default=0.05)
    parser.add_argument("--min-order-consistency", type=float, default=0.95)
    parser.add_argument("--max-candidate-loss-rate", type=float, default=0.05)
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    spec = EvaluatorSpec(
        id="deferred_pairwise",
        kind=arguments.kind,
        endpoint=arguments.endpoint,
        protocol=arguments.protocol,
        model=arguments.model,
        model_revision=arguments.model_revision,
        metric=arguments.metric,
        prompt=arguments.prompt,
        prompt_profile=arguments.prompt_profile,
        baseline_manifest=str(arguments.baseline_manifest),
        pairwise_sample_count=arguments.sample_count,
        pairwise_max_position_bias=arguments.max_position_bias,
        pairwise_min_order_consistency=arguments.min_order_consistency,
        pairwise_max_candidate_loss_rate=arguments.max_candidate_loss_rate,
        sample_size=arguments.sample_size,
        all_media=True,
        concurrency=arguments.concurrency,
        timeout_s=arguments.timeout_s,
        blocking=True,
    )
    report = run_pairwise_judge(
        spec=spec,
        baseline_manifest=arguments.baseline_manifest,
        candidate_manifest=arguments.candidate_manifest,
        output_path=arguments.output,
        prerequisite_summary=arguments.candidate_summary,
        prompt_config=arguments.prompt_config,
    )
    print(
        json.dumps(
            {
                "passed": report["passed"],
                "output": str(arguments.output.resolve()),
                "decision_counts": report["decision_counts"],
                "order_consistency_rate": report["order_consistency_rate"],
                "first_position_selection_rate": report[
                    "first_position_selection_rate"
                ],
                "candidate_win_rate": report["candidate_win_rate"],
                "candidate_loss_rate": report["candidate_loss_rate"],
            },
            ensure_ascii=False,
        )
    )
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
