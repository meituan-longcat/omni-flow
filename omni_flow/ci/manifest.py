"""Pydantic models for the example CI manifest."""

from __future__ import annotations

import os
import re
import hashlib
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .context import validate_id


Modality = Literal["text", "image", "audio", "video", "state", "action"]
StructuredModality = Literal["state", "action"]


class ManifestError(ValueError):
    pass


class StrictModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid", populate_by_name=True, allow_inf_nan=False
    )


class ResourceRequirement(StrictModel):
    accelerator_type: Literal["gpu", "npu", "cpu"]
    accelerator_count: int = Field(default=0, ge=0)
    accelerator_model: str | None = None
    memory_gb_per_accelerator: float | None = Field(default=None, gt=0)
    cpu_count: int = Field(default=0, ge=0)
    # Runtime capacity required from the host's real /dev/shm filesystem.
    # This is deliberately separate from accelerator/host inventory metadata:
    # free shared memory is volatile and must be checked immediately before a
    # selected local deployment starts.
    shared_memory_gb: float = Field(default=0.0, ge=0)
    node_count: int = Field(default=1, ge=1)
    labels: dict[str, str] = Field(default_factory=dict)
    exclusive: bool = True
    distinct_machines: bool = True

    @model_validator(mode="after")
    def validate_accelerators(self) -> "ResourceRequirement":
        if self.accelerator_type == "cpu" and self.accelerator_count != 0:
            raise ValueError("CPU requirements cannot request accelerators")
        if self.accelerator_type != "cpu" and self.accelerator_count < 1:
            raise ValueError(
                "GPU/NPU requirements must request at least one accelerator"
            )
        return self


class NodeSpec(StrictModel):
    id: str
    role: str | None = None
    selector: dict[str, str] = Field(default_factory=dict)
    depends_on: list[str] = Field(default_factory=list)
    start: str | None = None
    stop: str | None = None
    ready: str | None = None
    order: int = 0
    env: dict[str, str] = Field(default_factory=dict)
    background: bool = False
    # Signal understood by this foreground service's shutdown protocol. Ray
    # infrastructure blocks INT; TERM sent to the whole group kills its GCS
    # before the launcher can drain actors. External services retain TERM.
    background_shutdown_signal: Literal["TERM", "INT"] = "TERM"
    working_directory: str | None = None
    resources: ResourceRequirement | None = None
    service_ports: list[int] = Field(default_factory=list)
    lifecycle: Literal["command", "resource_only"] = "command"

    @model_validator(mode="after")
    def validate_service_ports(self) -> "NodeSpec":
        if len(self.service_ports) != len(set(self.service_ports)):
            raise ValueError("node service_ports must be unique")
        if any(port < 1 or port > 65535 for port in self.service_ports):
            raise ValueError("node service_ports must be between 1 and 65535")
        if self.lifecycle == "command" and not self.start:
            raise ValueError("command lifecycle nodes require a start command")
        if self.lifecycle == "resource_only" and any(
            (self.stop, self.ready, self.background)
        ):
            raise ValueError(
                "resource_only nodes cannot define stop/ready or background execution"
            )
        return self


class EnvironmentRequirementSpec(StrictModel):
    """An environment gate checked before any deployment command is run."""

    name: str
    kind: Literal["value", "file", "directory", "infiniband_device"] = "value"
    pattern: str | None = None
    max_length: int | None = Field(default=None, ge=1, le=4096)
    description: str | None = None
    required_files: list[str] = Field(default_factory=list)
    # Opt in only for values that materially define the evaluated workload
    # (for example a curated ASR recording/transcript).  Credentials and
    # machine-local paths remain runtime gates and must not perturb baselines.
    baseline_identity: bool = False
    expected_sha256_environment: str | None = None

    @model_validator(mode="after")
    def validate_requirement(self) -> "EnvironmentRequirementSpec":
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", self.name):
            raise ValueError(f"invalid environment variable name: {self.name!r}")
        if self.pattern:
            try:
                re.compile(self.pattern)
            except re.error as error:
                raise ValueError(
                    f"invalid environment pattern for {self.name}: {error}"
                ) from error
        if self.required_files and self.kind != "directory":
            raise ValueError("required_files is valid only for directory requirements")
        if self.expected_sha256_environment is not None:
            if self.kind != "file":
                raise ValueError("expected_sha256_environment is valid only for file requirements")
            if not re.fullmatch(
                r"[A-Za-z_][A-Za-z0-9_]*", self.expected_sha256_environment
            ):
                raise ValueError("expected_sha256_environment must name an environment variable")
        if len(self.required_files) != len(set(self.required_files)):
            raise ValueError("required_files entries must be unique")
        for value in self.required_files:
            path = Path(value)
            if path.is_absolute() or ".." in path.parts or value in {"", "."}:
                raise ValueError(
                    f"required_files entries must be safe relative paths: {value!r}"
                )
        return self


class LogRuleSpec(StrictModel):
    """One manifest-configurable, line-oriented log signature."""

    id: str
    pattern: str
    allowed_count: int | None = Field(default=None, ge=0)
    fatal: bool = True
    ignore_case: bool = True

    @model_validator(mode="after")
    def validate_rule(self) -> "LogRuleSpec":
        validate_id(self.id, "log_analysis.rules.id")
        try:
            re.compile(self.pattern)
        except re.error as error:
            raise ValueError(f"invalid log rule {self.id!r}: {error}") from error
        return self


class LogAnalysisSpec(StrictModel):
    """Policy for scanning logs explicitly owned by the current CI run."""

    enabled: bool = True
    # Empty keeps the scanner's curated defaults.  Disable the policy instead
    # of using an empty rule set when a suite intentionally needs no scan.
    rules: list[LogRuleSpec] = Field(default_factory=list)
    ignore_patterns: list[str] = Field(default_factory=list)
    allowed_count: int = Field(default=0, ge=0)
    fatal_blocking: bool = True
    max_file_bytes: int = Field(default=16 * 1024 * 1024, gt=0)
    truncation_policy: Literal["fail", "skip", "scan_head", "scan_tail"] = "fail"
    binary_policy: Literal["fail", "skip"] = "fail"
    missing_policy: Literal["fail", "skip"] = "fail"
    excerpt_chars: int = Field(default=320, gt=0)
    binary_probe_bytes: int = Field(default=8192, gt=0)
    files: list[str] = Field(default_factory=list)
    directories: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_patterns(self) -> "LogAnalysisSpec":
        ids = [rule.id for rule in self.rules]
        if len(ids) != len(set(ids)):
            raise ValueError("log_analysis rule ids must be unique")
        for pattern in self.ignore_patterns:
            try:
                re.compile(pattern)
            except re.error as error:
                raise ValueError(
                    f"invalid log_analysis ignore pattern {pattern!r}: {error}"
                ) from error
        for label, paths in (("files", self.files), ("directories", self.directories)):
            if len(paths) != len(set(paths)):
                raise ValueError(f"log_analysis {label} must be unique")
            if any(not path.strip() for path in paths):
                raise ValueError(f"log_analysis {label} cannot contain empty paths")
        return self


class DeploymentSpec(StrictModel):
    strategy: Literal["local", "distributed"] = "local"
    # Distinct lifecycle IDs may still represent the same physical baseline
    # topology.  This is useful when one harness must restart for mutually
    # exclusive runtime modes (for example P1D1, P1D2 and P2D1) while keeping
    # their established suite-scoped baseline keys.
    baseline_topology: str | None = None
    # ``None`` keeps manifests concise while making the policy topology-aware:
    # local model processes get a run-owned Redis by default, whereas a remote
    # harness must opt in explicitly (and normally owns its own Redis).
    managed_redis: bool | None = None
    ready_timeout_s: int = Field(default=600, gt=0)
    # A launcher can exit before its child supervisor releases the HTTP/RPC
    # listeners.  Cleanup must not report success until every declared local
    # service port satisfies the same bind probe used by preflight.
    cleanup_timeout_s: float = Field(default=60.0, gt=0)
    ready_failure_patterns: list[str] = Field(
        default_factory=lambda: [
            r"Traceback \(most recent call last\):",
            r"ActorDiedError",
            r"RayActorError",
            r"CUDA out of memory",
            r"OutOfMemoryError",
            r"NCCL (?:error|failure)",
            r"RuntimeError:",
        ]
    )
    # Files whose contents define this deployment's baseline identity.  Keep
    # these next to the deployment because one accelerator platform may have
    # several materially different graph/config/resource/start topologies.
    identity_files: list[str] = Field(default_factory=list)
    nodes: list[NodeSpec]
    required_environment: list[EnvironmentRequirementSpec] = Field(default_factory=list)
    log_analysis: LogAnalysisSpec | None = None

    @model_validator(mode="after")
    def validate_nodes(self) -> "DeploymentSpec":
        if self.baseline_topology is not None:
            validate_id(self.baseline_topology, "deployment.baseline_topology")
        ids = [node.id for node in self.nodes]
        if not ids:
            raise ValueError("deployment must define at least one node")
        if len(ids) != len(set(ids)):
            raise ValueError("deployment node ids must be unique")
        if len(self.identity_files) != len(set(self.identity_files)):
            raise ValueError("deployment identity_files must be unique")
        if any(not value.strip() for value in self.identity_files):
            raise ValueError("deployment identity_files cannot contain empty paths")
        if any(not value.strip() for value in self.ready_failure_patterns):
            raise ValueError("ready_failure_patterns cannot contain empty patterns")
        for pattern in self.ready_failure_patterns:
            try:
                re.compile(pattern)
            except re.error as error:
                raise ValueError(
                    f"invalid ready failure pattern {pattern!r}: {error}"
                ) from error
        known = set(ids)
        for node in self.nodes:
            validate_id(node.id, "node.id")
            unknown = set(node.depends_on) - known
            if unknown:
                raise ValueError(
                    f"node {node.id!r} has unknown dependencies: {sorted(unknown)}"
                )
            if node.id in node.depends_on:
                raise ValueError(f"node {node.id!r} cannot depend on itself")
        required_names = [item.name for item in self.required_environment]
        if len(required_names) != len(set(required_names)):
            raise ValueError("deployment required_environment names must be unique")
        return self

    def uses_managed_redis(self) -> bool:
        if self.managed_redis is not None:
            return self.managed_redis
        return self.strategy == "local"


class ShardSpec(StrictModel):
    count: int = Field(default=1, ge=1)
    strategy: Literal["hash"] = "hash"


class DatasetSpec(StrictModel):
    uri: str
    format: Literal["jsonl", "json", "parquet", "directory"] = "jsonl"
    split: str | None = None
    revision: str | None = None
    checksum: str | None = None
    # A dataset-manager v2 receipt pins every file in a large external
    # dataset without repeating the complete shard hash list in each example.
    # The path is relative to ``uri`` and is verified during preflight.
    receipt: str | None = None
    # Command-backed benchmarks often span multiple immutable shards.  Keep
    # their payloads external while pinning each repository-relative file by
    # digest so the baseline identity cannot silently follow mutable data.
    content_files: dict[str, str] = Field(default_factory=dict)
    id_field: str = "sample_id"
    shard: ShardSpec = Field(default_factory=ShardSpec)
    limit: int | None = Field(default=None, gt=0)
    progress_interval: int = Field(default=10, gt=0)
    checkpoint_interval: int = Field(default=50, gt=0)
    resume: bool = True

    @model_validator(mode="before")
    @classmethod
    def resolve_profile(cls, data: Any) -> Any:
        if isinstance(data, dict) and "use_profile" in data:
            profile_name = data.get("use_profile")
            if not isinstance(profile_name, str) or not profile_name.strip():
                raise ValueError("dataset use_profile must be a non-empty string")
            profiles = _load_dataset_profiles()
            if profile_name not in profiles:
                raise ValueError(f"dataset references unknown dataset profile {profile_name!r}")
            merged = dict(profiles[profile_name])
            for key, value in data.items():
                if key == "use_profile":
                    continue
                if (
                    key == "content_files"
                    and isinstance(value, dict)
                    and isinstance(merged.get("content_files"), dict)
                ):
                    combined = dict(merged["content_files"])
                    combined.update(value)
                    merged["content_files"] = combined
                else:
                    merged[key] = value
            return _expand_environment(merged)
        return data

    @model_validator(mode="after")
    def validate_receipt(self) -> "DatasetSpec":
        if self.receipt is not None:
            path = Path(self.receipt)
            if path.is_absolute() or ".." in path.parts or path in {Path(""), Path(".")}:
                raise ValueError("dataset receipt must be a safe relative file path")
            if self.checksum or self.content_files:
                raise ValueError(
                    "dataset receipt cannot be combined with checksum or content_files"
                )
        return self


class QualityMetricSpec(StrictModel):
    name: Literal["wer", "ssim", "clip", "speaker_sim"]
    reference: str | None = None
    prompt: str | None = None
    threshold: float = Field(ge=0)
    blocking: bool = True


class AccuracyToleranceSpec(StrictModel):
    """Accuracy gates, all optional so report-only judges stay non-blocking."""

    direction: Literal["higher", "lower"] = "higher"
    absolute_floor: float | None = None
    absolute_ceiling: float | None = None
    max_absolute_drop_pp: float | None = Field(default=None, ge=0)
    max_relative_regression: float | None = Field(default=None, ge=0)


class AccuracyConsistencySpec(StrictModel):
    """Bootstrap-time agreement gate for equivalent deployment topologies.

    The first protected baseline for one model must not silently bless a
    topology-specific accuracy change.  Every listed run evaluates the same
    immutable sample IDs and this gate compares their per-sample results before
    any baseline capture/update is allowed.  Once every topology has its own
    promoted baseline, ordinary runs compare against those independent
    baselines and the bootstrap gate is no longer required.
    """

    id: str
    runs: list[str]
    result_path: str
    sample_id_field: str = "sample_id"
    reference_field: str = "reference"
    value_fields: list[str] = Field(
        default_factory=lambda: ["parsed_prediction", "correct"]
    )
    minimum_samples: int = Field(default=100, ge=1)
    comparison_mode: Literal["per_sample", "aggregate_score"] = "per_sample"
    max_disagreement_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    aggregate_score_field: str = "correct"
    max_score_spread: float = Field(default=0.0, ge=0.0, le=1.0)
    bootstrap_only: bool = True

    @model_validator(mode="after")
    def validate_consistency(self) -> "AccuracyConsistencySpec":
        validate_id(self.id, "accuracy_consistency.id")
        if len(self.runs) < 2 or len(self.runs) != len(set(self.runs)):
            raise ValueError(
                "accuracy_consistency.runs requires at least two unique runs"
            )
        path = Path(self.result_path)
        if path.is_absolute() or ".." in path.parts or path in {Path(""), Path(".")}:
            raise ValueError(
                "accuracy_consistency.result_path must be a safe relative path"
            )
        for field_name, value in (
            ("sample_id_field", self.sample_id_field),
            ("reference_field", self.reference_field),
        ):
            if not value.strip():
                raise ValueError(f"accuracy_consistency.{field_name} cannot be empty")
        if not self.value_fields or len(self.value_fields) != len(
            set(self.value_fields)
        ):
            raise ValueError("accuracy_consistency.value_fields requires unique fields")
        if any(not value.strip() for value in self.value_fields):
            raise ValueError("accuracy_consistency.value_fields cannot be empty")
        if not self.aggregate_score_field.strip():
            raise ValueError(
                "accuracy_consistency.aggregate_score_field cannot be empty"
            )
        return self


class EvaluatorSpec(StrictModel):
    """Configuration passed to a registered evaluator plugin.

    Built-in kinds are ``direct_score``, ``vision_judge``, ``asr_judge``,
    ``vision_pairwise_judge`` and ``asr_pairwise_judge``.
    Third-party kinds become available by listing their import module in
    ``runtime.evaluator_plugins`` and registering them at import time.
    """

    id: str
    kind: str
    endpoint: str | None = None
    protocol: Literal["openai_chat", "openai_audio"] = (
        "openai_chat"
    )
    model: str | None = None
    # Judge identity is separate from the model under test.  A mutable model
    # alias is not sufficient for a protected accuracy baseline, so selected
    # blocking judge stages must provide an immutable revision in preflight.
    model_revision: str | None = None
    # Speech judges may require an explicit language token. Keep this on the
    # evaluator so a suite does not depend on process-wide CI environment.
    asr_language: str | None = None
    metric: str | None = None
    reference: str | None = None
    # Multi-sample generated-audio workloads bind each retained WAV to its
    # own immutable transcript instead of reusing one evaluator-wide string.
    reference_mode: Literal["static", "per_media"] = "static"
    # Open-ended speech systems generate the transcript and waveform together.
    # Their intelligibility reference must therefore come from the retained
    # artifact record for that same request, rather than a different run's
    # response text.
    asr_reference_mode: Literal["evaluator", "artifact"] = "evaluator"
    acceptable_answers: list[str] = Field(default_factory=list)
    prompt: str | None = None
    # Pairwise judges normally use a versioned prompt profile from
    # ``ci/comparisons/prompts.yaml``. An inline prompt remains available for an
    # explicitly reviewed one-off model, but the two forms cannot be mixed.
    prompt_profile: str | None = None
    result_path: str | None = None
    baseline: str | None = None
    # Pairwise generated-media regression compares exactly the same sample IDs
    # from a retained baseline artifact set and the current run.  Vision sends
    # each pair twice with A/B order reversed.  ASR transcribes both orders and
    # ranks the transcripts against the immutable reference.  Every AB and BA
    # decision is mapped back to the physical candidate/baseline, and the
    # candidate must win the combined vote.  Position rate, candidate loss,
    # and per-pair order consistency are retained as non-blocking diagnostics
    # because the AB/BA votes themselves are already combined by the gate.
    baseline_manifest: str | None = None
    # The repository default for generated-media A/B is N=32/C=32. Explicitly
    # reviewed heavyweight diffusion-v2 suites may pin a smaller identity such
    # as N=4/C=4; manifests always spell out the value for code review.
    pairwise_sample_count: int = Field(default=32, ge=1)
    pairwise_max_position_bias: float = Field(default=0.05, ge=0.0, le=0.5)
    pairwise_min_order_consistency: float = Field(default=0.95, ge=0.0, le=1.0)
    pairwise_max_candidate_loss_rate: float = Field(default=0.05, ge=0.0, le=1.0)
    # Keep strict-majority behavior unless a stochastic generator explicitly
    # declares a reviewed non-inferiority floor.  This avoids silently
    # weakening deterministic or high-sample pairwise gates globally.
    pairwise_min_candidate_win_rate: float | None = Field(
        default=None, ge=0.0, le=1.0
    )
    score_field: str = "score"
    sample_size: int = Field(default=8, ge=1)
    # Model judges operate outside the measured request interval.  ``all_media``
    # makes every canonical generated artifact a required judge input, while
    # ``concurrency`` bounds the independent judge requests.  The evaluator
    # preserves source order regardless of completion order.
    all_media: bool = False
    concurrency: int = Field(default=1, ge=1, le=64)
    # Generated media is stochastic even when request identities are stable.
    # Keep the fail-closed defaults, while allowing an explicitly reviewed
    # multi-sample suite to tolerate a bounded number of low-quality outliers
    # and record a robust lower-tail score instead of the single worst sample.
    media_min_pass_rate: float = Field(default=1.0, ge=0.0, le=1.0)
    media_score_quantile: float = Field(default=0.0, ge=0.0, le=1.0)
    timeout_s: int = Field(default=600, gt=0)
    blocking: bool = False
    # Offline evaluators are captured with the deferred contract and run only
    # after the candidate service has released its accelerator.
    deferred: bool = False
    weights_path: str | None = None
    weights_sha256: str | None = None
    device: str = "cpu"
    expected_sample_rate_hz: int | None = Field(default=None, gt=0)
    expected_channels: int | None = Field(default=None, gt=0)
    min_duration_s: float | None = Field(default=None, gt=0)
    max_duration_s: float | None = Field(default=None, gt=0)
    max_silence_ratio: float = Field(default=0.98, ge=0.0, le=1.0)
    max_clipping_ratio: float = Field(default=0.05, ge=0.0, le=1.0)
    # A first real run may establish provisional evidence before a promoted
    # accuracy baseline exists.  Keep fail as the protected default; examples
    # that explicitly opt into record preserve the aggregate without treating
    # baseline absence itself as a model regression.
    missing_baseline: Literal["fail", "record"] = "fail"
    # Optional v1.1 quality contract.  Legacy judges remain loadable, while
    # the strict coverage auditor can distinguish prompt alignment from edit
    # fidelity, temporal consistency, speaker identity, and naturalness.
    quality_dimensions: list[
        Literal[
            "prompt_alignment",
            "visual_quality",
            "edit_fidelity",
            "content_preservation",
            "temporal_consistency",
            "intelligibility",
            "speaker_similarity",
            "naturalness",
        ]
    ] = Field(default_factory=list)
    # Repo-relative source media shown to a judge alongside generated output.
    # This is required by strict edit-accuracy coverage: a judge that sees
    # only the result cannot verify that the requested source was preserved.
    conditioning_media: list[str] = Field(default_factory=list)
    tolerance: AccuracyToleranceSpec = Field(default_factory=AccuracyToleranceSpec)

    @model_validator(mode="after")
    def validate_evaluator(self) -> "EvaluatorSpec":
        validate_id(self.id, "evaluator.id")
        validate_id(self.kind, "evaluator.kind")
        if self.kind in {"vision_pairwise_judge", "asr_pairwise_judge"}:
            if not self.baseline_manifest:
                raise ValueError(f"{self.kind} requires baseline_manifest")
            if not self.all_media:
                raise ValueError(f"{self.kind} requires all_media=true")
        if self.asr_reference_mode == "artifact" and self.kind != "asr_judge":
            raise ValueError(
                "asr_reference_mode=artifact is supported only by asr_judge"
            )
        if self.prompt_profile:
            validate_id(self.prompt_profile, "evaluator.prompt_profile")
        if self.prompt and self.prompt_profile:
            raise ValueError(
                "evaluator prompt and prompt_profile are mutually exclusive"
            )
        if len(self.acceptable_answers) != len(set(self.acceptable_answers)):
            raise ValueError("evaluator acceptable_answers must be unique")
        if any(not value.strip() for value in self.acceptable_answers):
            raise ValueError("evaluator acceptable_answers cannot contain empty values")
        if self.metric == "classification" and not (
            self.acceptable_answers or self.reference
        ):
            raise ValueError(
                "classification evaluator requires reference or acceptable_answers"
            )
        if len(self.quality_dimensions) != len(set(self.quality_dimensions)):
            raise ValueError("evaluator quality_dimensions must be unique")
        if self.reference_mode == "per_media" and self.kind not in {
            "asr_judge",
            "asr_pairwise_judge",
        }:
            raise ValueError("reference_mode=per_media is supported only by ASR judges")
        if self.weights_sha256 is not None and not re.fullmatch(
            r"[0-9a-f]{64}", self.weights_sha256
        ):
            raise ValueError("evaluator weights_sha256 must be lowercase SHA256")
        if (self.weights_path is None) != (self.weights_sha256 is None):
            raise ValueError("evaluator weights_path and weights_sha256 must be paired")
        if (
            self.min_duration_s is not None
            and self.max_duration_s is not None
            and self.max_duration_s <= self.min_duration_s
        ):
            raise ValueError("evaluator max_duration_s must exceed min_duration_s")
        if len(self.conditioning_media) != len(set(self.conditioning_media)):
            raise ValueError("evaluator conditioning_media must be unique")
        for value in self.conditioning_media:
            path = Path(value)
            if path.is_absolute() or ".." in path.parts or value in {"", "."}:
                raise ValueError(
                    "evaluator conditioning_media must contain safe repo-relative "
                    f"paths: {value!r}"
                )
        return self


class AssertionSpec(StrictModel):
    protocol: bool = True
    # Ordinary command clients may print non-protocol JSON/text.  Set this
    # only when a command must emit an OmniFlow NDJSON stream; it then rejects
    # HTTP-200 HTML/text, empty streams, error frames and missing finish.
    protocol_required: bool = False
    output_modalities: list[Literal["text", "image", "audio", "video"]] = Field(
        default_factory=list
    )
    text_nonempty: bool = False
    image_openable: bool = False
    image_reject_blank: bool = False
    audio_decodable: bool = False
    audio_min_duration_s: float | None = Field(default=None, gt=0)
    video_decodable: bool = False
    video_min_frames: int | None = Field(default=None, ge=1)
    video_min_duration_s: float | None = Field(default=None, gt=0)
    quality: list[QualityMetricSpec] = Field(default_factory=list)
    evaluators: list[EvaluatorSpec] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_protocol_policy(self) -> "AssertionSpec":
        if self.protocol_required and not self.protocol:
            raise ValueError("protocol_required=true requires protocol=true")
        if (
            self.video_min_frames is not None or self.video_min_duration_s is not None
        ) and not self.video_decodable:
            raise ValueError("video minimums require video_decodable=true")
        return self


class ConcurrencySpec(StrictModel):
    requests: int = Field(default=1, ge=1)
    concurrency: int = Field(default=1, ge=1)
    session_isolation: bool = True
    deterministic: bool = False
    deterministic_repeats: int = Field(default=2, ge=2)
    mixed_timeout_requests: int = Field(default=0, ge=0)
    recovery_probe: bool = False


class LatencyIncreaseSpec(StrictModel):
    p50: float = Field(default=0.10, ge=0)
    p95: float = Field(default=0.15, ge=0)
    p99: float = Field(default=0.20, ge=0)


class PerformanceMetricSpec(StrictModel):
    """Map one model/client-specific result into the generic metric contract.

    CI deliberately does not know concepts such as interrupt, rollback, RTF or
    generated frames.  The request client publishes a JSON value and the
    example manifest describes where it lives, whether higher/lower is better,
    and any absolute functional guard.  This keeps specialized behavior with
    the example while sharing capture/comparison/reporting code.
    """

    path: str | None = None
    direction: Literal["lower", "higher", "neutral"] = "neutral"
    required: bool = True
    unit: str | None = None
    statistic: Literal["value", "mean", "p50", "p95", "p99"] = "p50"
    percentiles: list[Literal["p50", "p95", "p99"]] | None = None
    max_regression_ratio: float | None = Field(default=None, ge=0)
    absolute_slack: float | None = Field(default=None, ge=0)
    minimum: float | None = None
    maximum: float | None = None

    @model_validator(mode="after")
    def validate_metric(self) -> "PerformanceMetricSpec":
        if self.path is not None and not self.path.strip():
            raise ValueError("performance metric path cannot be empty")
        if self.percentiles is not None:
            if not self.percentiles:
                raise ValueError("performance metric percentiles cannot be empty")
            if len(self.percentiles) != len(set(self.percentiles)):
                raise ValueError("performance metric percentiles must be unique")
        if (
            self.minimum is not None
            and self.maximum is not None
            and self.minimum > self.maximum
        ):
            raise ValueError("performance metric minimum cannot exceed maximum")
        return self


class WarmupContractSpec(StrictModel):
    """Locate generic warmup evidence in an example-owned result artifact."""

    minimum_successes: int = Field(default=1, ge=1)
    expected_successes: int | None = Field(default=None, ge=1)
    expected_concurrency: int | None = Field(default=None, ge=1)
    concurrency_path: str = "warmup_concurrency"
    success_path: str = "warmup_success_count"
    failure_path: str = "warmup_failure_count"
    excluded_path: str = "measurement_policy.warmup_excluded_from_samples"

    @model_validator(mode="after")
    def validate_paths(self) -> "WarmupContractSpec":
        for field_name in ("success_path", "failure_path", "excluded_path", "concurrency_path"):
            if not getattr(self, field_name).strip():
                raise ValueError(f"performance warmup {field_name} cannot be empty")
        if self.expected_successes is not None and self.expected_successes < self.minimum_successes:
            raise ValueError("expected warmup successes cannot be below minimum")
        return self


class PerformanceSpec(StrictModel):
    baseline: str | None = None
    # Explicit measured-boundary contract. Absence preserves historical CLI
    # reports; an opt-in boundary must match both result and baseline metadata.
    timing_identity: str | None = Field(default=None, min_length=1)
    max_regression_ratio: float = Field(default=0.15, gt=0)
    blocking: bool = False
    missing_baseline: Literal["fail", "record"] = "fail"
    max_throughput_drop_ratio: float | None = Field(default=None, ge=0)
    max_p50_increase_ratio: float | None = Field(default=None, ge=0)
    max_p95_increase_ratio: float | None = Field(default=None, ge=0)
    max_p99_increase_ratio: float | None = Field(default=None, ge=0)
    absolute_slack: dict[str, float] = Field(default_factory=dict)
    throughput_max_drop: float | None = Field(default=None, ge=0)
    latency_max_increase: LatencyIncreaseSpec | None = None
    absolute_slack_ms: float | dict[str, float] | None = None
    result_path: str | None = None
    field_map: dict[str, str] = Field(default_factory=dict)
    metrics: dict[str, PerformanceMetricSpec] = Field(default_factory=dict)
    warmup: WarmupContractSpec | None = None

    @model_validator(mode="after")
    def validate_metric_mappings(self) -> "PerformanceSpec":
        if self.timing_identity is not None and not self.timing_identity.strip():
            raise ValueError("performance timing_identity cannot be blank")
        overlap = sorted(set(self.field_map) & set(self.metrics))
        if overlap:
            raise ValueError(
                "performance field_map and metrics define the same names: "
                + ", ".join(overlap)
            )
        for name in self.metrics:
            if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_.-]*", name):
                raise ValueError(f"invalid performance metric name: {name!r}")
        return self

    def result_fields(self) -> dict[str, str]:
        fields = dict(self.field_map)
        fields.update({name: spec.path or name for name, spec in self.metrics.items()})
        return fields

    def resolved_throughput_drop(self) -> float:
        return (
            self.throughput_max_drop
            if self.throughput_max_drop is not None
            else (
                self.max_throughput_drop_ratio
                if self.max_throughput_drop_ratio is not None
                else self.max_regression_ratio
            )
        )

    def resolved_latency_increase(self, percentile: str) -> float:
        if self.latency_max_increase is not None:
            return float(getattr(self.latency_max_increase, percentile))
        legacy = getattr(self, f"max_{percentile}_increase_ratio")
        return legacy if legacy is not None else self.max_regression_ratio

    def resolved_absolute_slack(self) -> dict[str, float]:
        if isinstance(self.absolute_slack_ms, (int, float)):
            return {
                "request_duration_ms": float(self.absolute_slack_ms),
                "ttft_ms": float(self.absolute_slack_ms),
                "tpot_ms": float(self.absolute_slack_ms),
            }
        return dict(self.absolute_slack_ms or self.absolute_slack)


class RunSpec(StrictModel):
    id: str
    command: str | None = None
    request_template: str | None = None
    repeat: int = Field(default=1, ge=1)
    dataset: str | None = None
    env: dict[str, str] = Field(default_factory=dict)
    required_environment: list[EnvironmentRequirementSpec] = Field(default_factory=list)
    timeout_s: int | None = Field(default=None, gt=0)
    assertions: AssertionSpec = Field(default_factory=AssertionSpec)
    concurrency: ConcurrencySpec | None = None
    performance: PerformanceSpec | None = None
    retries: int = Field(default=0, ge=0, le=2)
    node: str | None = None
    input_modalities: list[Modality] = Field(default_factory=list)
    # v1.1 input evidence.  The cardinality is the concrete count exercised by
    # this run; the task signature may admit a bounded range.  Both remain
    # optional while legacy manifests migrate, but a covered v1.1 tier must
    # declare them explicitly.
    input_cardinality: dict[Modality, int] | None = None
    # State/action are structured tensors rather than countable media blobs.
    # Keep their concrete request shape beside cardinality so a benchmark for
    # a 6-DoF state or an 8x7 action chunk cannot satisfy a different policy.
    input_shapes: dict[StructuredModality, list[int]] = Field(default_factory=dict)
    input_transport: Literal["raw", "precomputed_embedding", "mixed"] | None = None
    # v1.1 declares the complete externally-observable result explicitly.
    # It remains optional for legacy manifests; the coverage report may infer
    # a display-only value from assertions, but strict auditing never accepts
    # that inference as proof of output coverage.
    output_modalities: list[Modality] = Field(default_factory=list)
    output_cardinality: dict[Modality, int] | None = None
    output_shapes: dict[StructuredModality, list[int]] = Field(default_factory=dict)
    # Performance commands may prove an output through a model-specific metric
    # rather than protocol assertions (for example output_tokens or
    # text_length_chars).  Map each such modality to the declared performance
    # metric instead of teaching core every metric name. For structured state
    # output this names the measured response count: the runner still requires
    # real finite state_response/state_responses tensors and validates each
    # against output_shapes and per-response output_cardinality.
    output_evidence_metrics: dict[Modality, str] = Field(default_factory=dict)
    case_type: Literal["accuracy", "functional", "performance"] = "functional"
    synthetic: bool = False
    # Some generators accept only a discrete native resolution group.  A
    # workload profile must not rewrite an exact benchmark request to an
    # unsupported size and then compare the snapped model output against the
    # rewritten request.
    profile_preserve_generation_dimensions: bool = False
    # Some functional media contracts have a validated minimum denoising
    # budget.  Quick/release may still cap a larger command, but must not push
    # it below the declared floor merely to satisfy the generic profile cap.
    profile_min_diffusion_steps: int | None = Field(default=None, ge=1)
    # Individual expensive media runs may opt into a smaller quick sample
    # count while release retains the manifest/default cardinality.  This is
    # explicit because pairwise accuracy workloads are otherwise immutable.
    profile_quick_requests: int | None = Field(default=None, ge=1)
    profile_quick_concurrency: int | None = Field(default=None, ge=1)
    # Release accuracy candidates must use the same dataset cardinality as
    # their promoted release baseline.  Quick still applies its bounded
    # workload so it remains a separate, inexpensive comparison key.
    profile_preserve_release_workload: bool = False

    @model_validator(mode="after")
    def validate_runner(self) -> "RunSpec":
        if bool(self.command) == bool(self.request_template):
            raise ValueError(
                "run must define exactly one of command or request_template"
            )
        if self.synthetic and self.case_type == "accuracy":
            raise ValueError("synthetic cases cannot be classified as accuracy")
        if self.case_type == "accuracy" and not (
            self.assertions.quality or self.assertions.evaluators
        ):
            raise ValueError("accuracy cases require a quality metric or evaluator")
        if self.case_type == "performance" and self.performance is None:
            raise ValueError("performance cases require a performance contract")
        if self.performance is not None and self.performance.warmup is None:
            raise ValueError(
                "runs with a performance contract require an explicit warmup contract"
            )
        required_names = [item.name for item in self.required_environment]
        if len(required_names) != len(set(required_names)):
            raise ValueError("run required_environment names must be unique")
        for label, values in (
            ("input_modalities", self.input_modalities),
            ("output_modalities", self.output_modalities),
        ):
            if len(values) != len(set(values)):
                raise ValueError(f"run {label} must be unique")
        if self.input_cardinality is not None:
            if set(self.input_cardinality) != set(self.input_modalities):
                raise ValueError(
                    "run input_cardinality keys must exactly match input_modalities"
                )
            if any(count < 1 for count in self.input_cardinality.values()):
                raise ValueError("run input_cardinality values must be at least 1")
        expected_input_shapes = set(self.input_modalities) & {"state", "action"}
        if set(self.input_shapes) != expected_input_shapes:
            raise ValueError(
                "run input_shapes keys must exactly match structured input "
                f"modalities; expected {sorted(expected_input_shapes)}"
            )
        if any(
            not dimensions or any(dimension < 1 for dimension in dimensions)
            for dimensions in self.input_shapes.values()
        ):
            raise ValueError("run input_shapes dimensions must be positive")
        if self.output_modalities:
            asserted_outputs = set(self.assertions.output_modalities)
            if self.assertions.text_nonempty:
                asserted_outputs.add("text")
            if not asserted_outputs <= set(self.output_modalities):
                raise ValueError(
                    "run assertion evidence must be a subset of output_modalities; "
                    f"declared {sorted(self.output_modalities)}, asserted "
                    f"{sorted(asserted_outputs)}"
                )
        if self.output_cardinality is not None:
            if set(self.output_cardinality) != set(self.output_modalities):
                raise ValueError(
                    "run output_cardinality keys must exactly match "
                    "output_modalities"
                )
            if any(count < 1 for count in self.output_cardinality.values()):
                raise ValueError("run output_cardinality values must be at least 1")
        expected_output_shapes = set(self.output_modalities) & {"state", "action"}
        if set(self.output_shapes) != expected_output_shapes:
            raise ValueError(
                "run output_shapes keys must exactly match structured output "
                f"modalities; expected {sorted(expected_output_shapes)}"
            )
        if any(
            not dimensions or any(dimension < 1 for dimension in dimensions)
            for dimensions in self.output_shapes.values()
        ):
            raise ValueError("run output_shapes dimensions must be positive")
        if not set(self.output_evidence_metrics) <= set(self.output_modalities):
            raise ValueError(
                "run output_evidence_metrics keys must be declared output modalities"
            )
        if any(not value.strip() for value in self.output_evidence_metrics.values()):
            raise ValueError("run output_evidence_metrics values cannot be empty")
        return self


class SuiteSpec(StrictModel):
    id: str
    trigger: Literal["pr", "merge", "nightly", "weekly", "release"]
    level: Literal["unit", "smoke", "concurrency", "perf", "quality", "stability"]
    deployment: str
    restart_policy: Literal["once", "per_run", "never"] = "once"
    runs: list[RunSpec]
    serial: bool = True
    log_analysis: LogAnalysisSpec | None = None
    execution_mode: Literal["run", "preflight_only"] = "run"
    reason: str | None = None

    @model_validator(mode="after")
    def validate_runs(self) -> "SuiteSpec":
        validate_id(self.id, "suite.id")
        validate_id(self.level, "suite.level")
        ids = [run.id for run in self.runs]
        if not ids:
            raise ValueError("suite must define at least one run")
        if len(ids) != len(set(ids)):
            raise ValueError(f"suite {self.id!r} run ids must be unique")
        for run in self.runs:
            validate_id(run.id, "run.id")
        if self.level == "stability":
            accuracy_runs = [run.id for run in self.runs if run.case_type == "accuracy"]
            if accuracy_runs:
                raise ValueError(
                    f"stability suite {self.id!r} cannot contribute accuracy runs: "
                    f"{accuracy_runs}"
                )
        if self.execution_mode == "preflight_only" and not self.reason:
            raise ValueError(f"suite {self.id!r} preflight_only mode requires a reason")
        return self


class EndpointSpec(StrictModel):
    url: str
    protocol: Literal["openai_chat", "openai_audio"] | None = None
    timeout_s: int = Field(default=600, gt=0)

    @model_validator(mode="after")
    def derive_openai_protocol(self) -> "EndpointSpec":
        if self.url.rstrip("/").endswith("/v1/chat/completions"):
            expected = "openai_chat"
        elif self.url.rstrip("/").endswith("/v1/audio/transcriptions"):
            expected = "openai_audio"
        else:
            raise ValueError("CI endpoint must use a standard OpenAI inference route")
        if self.protocol is not None and self.protocol != expected:
            raise ValueError(
                f"endpoint protocol {self.protocol!r} does not match {self.url!r}"
            )
        object.__setattr__(self, "protocol", expected)
        return self


class RuntimeSpec(StrictModel):
    setup: str | None = None
    cleanup: str | None = None
    accelerator_cleanup: bool = True
    cleanup_patterns: list[str] = Field(
        # ShellRole launchers can exit before their external inference server.
        # cleanup_runtime additionally requires the exact run marker and checks
        # process start time; these patterns never authorize a global kill.
        default_factory=lambda: [
            "omni_flow", "sglang", "vllm", "ray::",
            "tritonserver", "triton_python_backend_stub",
        ]
    )
    cleanup_shm: bool = True
    model_revision: str | None = None
    model_ready_checks: list[str] = Field(default_factory=list)
    evaluator_plugins: list[str] = Field(default_factory=list)
    log_analysis: LogAnalysisSpec = Field(default_factory=LogAnalysisSpec)


class PlatformCapabilitySpec(StrictModel):
    status: Literal["supported", "planned", "unsupported"]
    reason: str | None = None
    deployments: list[str] = Field(default_factory=list)
    config: str | None = None
    resource: str | None = None
    labels: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_status(self) -> "PlatformCapabilitySpec":
        if self.status in {"planned", "unsupported"} and not self.reason:
            raise ValueError(f"platform status {self.status!r} requires a reason")
        return self


class ModalityCardinalitySpec(StrictModel):
    """Cardinality of one modality in an exact public input signature."""

    # Zero expresses an optional modality in a heterogeneous batch envelope;
    # for example, one run may mix T2I with 1/2/3-image TI2I rows.
    minimum: int = Field(default=1, ge=0)
    maximum: int | None = Field(default=1, ge=1)

    @model_validator(mode="after")
    def validate_range(self) -> "ModalityCardinalitySpec":
        if self.maximum is not None and self.maximum < self.minimum:
            raise ValueError("modality cardinality maximum must be >= minimum")
        return self


class ShapeDimensionSpec(StrictModel):
    """One bounded dimension in a state/action tensor contract."""

    minimum: int = Field(default=1, ge=1)
    maximum: int | None = Field(default=1, ge=1)
    label: str | None = None

    @model_validator(mode="after")
    def validate_dimension(self) -> "ShapeDimensionSpec":
        if self.maximum is not None and self.maximum < self.minimum:
            raise ValueError("shape dimension maximum must be >= minimum")
        if self.label is not None and not re.fullmatch(
            r"[A-Za-z][A-Za-z0-9_]{0,31}", self.label
        ):
            raise ValueError("shape dimension label must be a safe identifier")
        return self

    def contains(self, value: int) -> bool:
        return value >= self.minimum and (self.maximum is None or value <= self.maximum)


class ModalityShapeSpec(StrictModel):
    """Rank and per-dimension bounds for one structured modality."""

    dimensions: list[ShapeDimensionSpec] = Field(min_length=1)

    def contains(self, shape: list[int]) -> bool:
        return len(shape) == len(self.dimensions) and all(
            dimension.contains(value)
            for dimension, value in zip(self.dimensions, shape, strict=True)
        )


class InputSignatureSpec(StrictModel):
    """Exact user-visible input combination for one capability row."""

    modalities: list[Modality]
    cardinality: dict[Modality, ModalityCardinalitySpec] = Field(default_factory=dict)
    shapes: dict[StructuredModality, ModalityShapeSpec] = Field(default_factory=dict)
    transport: Literal["raw", "precomputed_embedding", "mixed"] = "raw"

    @model_validator(mode="after")
    def validate_signature(self) -> "InputSignatureSpec":
        if not self.modalities:
            raise ValueError("input_signature.modalities cannot be empty")
        if len(self.modalities) != len(set(self.modalities)):
            raise ValueError("input_signature.modalities must be unique")
        unknown = sorted(set(self.cardinality) - set(self.modalities))
        if unknown:
            raise ValueError(
                "input_signature.cardinality references absent modalities: "
                + ", ".join(unknown)
            )
        expected_shapes = set(self.modalities) & {"state", "action"}
        if set(self.shapes) != expected_shapes:
            raise ValueError(
                "input_signature.shapes keys must exactly match structured "
                f"modalities; expected {sorted(expected_shapes)}"
            )
        return self

    def cardinality_for(self, modality: str) -> ModalityCardinalitySpec:
        return self.cardinality.get(modality, ModalityCardinalitySpec())


class CoverageTierSpec(StrictModel):
    """Coverage state for exactly one validation tier."""

    status: Literal["covered", "planned", "not_applicable"]
    runs: list[str] = Field(default_factory=list)
    # Existing executable cases that are relevant to a planned tier but do not
    # satisfy its evidence contract.  They remain visible/assigned without
    # being counted as coverage.
    candidate_runs: list[str] = Field(default_factory=list)
    evidence: (
        Literal[
            "dataset",
            "curated_fixture",
            "synthetic_workload",
            "reference_parity",
            "model_judge",
        ]
        | None
    ) = None
    data_sources: list[str] = Field(default_factory=list)
    reason: str | None = None
    blocked_by: (
        Literal[
            "missing_dataset",
            "missing_labels",
            "missing_request_case",
            "missing_reference",
            "missing_provenance",
            "license_review",
            "missing_baseline",
            "missing_evaluator",
            "missing_judge",
            "uncertified_path",
            "unsupported_task",
            "other",
        ]
        | None
    ) = None

    @model_validator(mode="after")
    def validate_tier(self) -> "CoverageTierSpec":
        if len(self.runs) != len(set(self.runs)):
            raise ValueError("coverage tier runs must be unique")
        if len(self.candidate_runs) != len(set(self.candidate_runs)):
            raise ValueError("coverage tier candidate_runs must be unique")
        if set(self.runs) & set(self.candidate_runs):
            raise ValueError("coverage tier runs and candidate_runs must be disjoint")
        if len(self.data_sources) != len(set(self.data_sources)):
            raise ValueError("coverage tier data_sources must be unique")
        for value in self.data_sources:
            prefix, separator, source_id = value.partition(":")
            if separator != ":" or prefix not in {
                "dataset",
                "asset",
                "external",
                "reference",
            }:
                raise ValueError(
                    "coverage tier data_sources must use dataset:, asset:, "
                    f"external:, or reference: references: {value!r}"
                )
            if prefix in {"asset", "reference"}:
                if (
                    not re.fullmatch(r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*", source_id)
                    or ".." in Path(source_id).parts
                ):
                    raise ValueError(
                        "coverage tier asset/reference ids must be safe "
                        f"repository-style identifiers: {source_id!r}"
                    )
            else:
                validate_id(source_id, "coverage tier data_sources id")
        if self.status == "covered":
            if not self.runs:
                raise ValueError("covered coverage tier requires at least one run")
            if self.blocked_by is not None:
                raise ValueError("covered coverage tier cannot define blocked_by")
            if self.candidate_runs:
                raise ValueError("covered coverage tier cannot define candidate_runs")
        else:
            if self.runs:
                raise ValueError(
                    f"coverage tier status {self.status!r} cannot reference runs"
                )
            if not self.reason:
                raise ValueError(
                    f"coverage tier status {self.status!r} requires a reason"
                )
            if self.status == "planned" and self.blocked_by is None:
                raise ValueError("planned coverage tier requires blocked_by")
            if self.status == "not_applicable" and any(
                (
                    self.blocked_by is not None,
                    self.evidence is not None,
                    self.data_sources,
                    self.candidate_runs,
                )
            ):
                raise ValueError(
                    "not_applicable coverage tier cannot define blocked_by, "
                    "evidence, data_sources, or candidate_runs"
                )
        return self


class CoverageTiersSpec(StrictModel):
    accuracy: CoverageTierSpec
    functional: CoverageTierSpec
    performance: CoverageTierSpec

    @model_validator(mode="after")
    def validate_evidence(self) -> "CoverageTiersSpec":
        if self.accuracy.status == "covered":
            if self.accuracy.evidence is None:
                raise ValueError("covered accuracy tier requires evidence")
            if not self.accuracy.data_sources:
                raise ValueError("covered accuracy tier requires data_sources")
        if self.performance.status == "covered" and (
            self.performance.evidence is None or not self.performance.data_sources
        ):
            raise ValueError(
                "covered performance tier requires evidence and data_sources"
            )
        return self

    def items(self):
        return (
            ("accuracy", self.accuracy),
            ("functional", self.functional),
            ("performance", self.performance),
        )


class CoverageTaskSpec(StrictModel):
    """One example-owned declaration of a model/task CI chain.

    The core never contains model names.  Each example declares its own task
    surface and points at the runs that exercise it; planned/unsupported gaps
    remain explicit in the aggregate report instead of becoming fake passes.
    """

    id: str
    # Legacy v1.0 declaration.  Keep it loadable until manifests migrate, but
    # coverage.py marks it deprecated and strict auditing rejects inferred
    # tier/output evidence.
    status: Literal["covered", "planned", "unsupported", "expected_failure"] | None = (
        None
    )
    runs: list[str] = Field(default_factory=list)
    input_modalities: list[Modality] = Field(default_factory=list)
    output_modalities: list[Modality] = Field(default_factory=list)
    output_cardinality: dict[Modality, int] = Field(default_factory=dict)
    output_shapes: dict[StructuredModality, ModalityShapeSpec] = Field(
        default_factory=dict
    )
    case_types: list[Literal["accuracy", "functional", "performance"]] = Field(
        default_factory=list
    )
    required_metrics: list[str] = Field(default_factory=list)
    synthetic_allowed: bool = True
    reason: str | None = None
    # v1.1 separates model support from CI coverage, records an exact input
    # signature, and makes all three validation tiers explicit.
    support_status: Literal["supported", "experimental", "unsupported"] | None = None
    input_signature: InputSignatureSpec | None = None
    tiers: CoverageTiersSpec | None = None
    # Some benchmark clients report quality and performance from the same
    # measured request set.  Reuse is opt-in and limited to those two tiers so
    # an accidental functional-tier alias still fails closed.
    allow_accuracy_performance_run_reuse: bool = False
    # Audio output semantics cannot be inferred from modality sets alone:
    # audio input may be a voice-clone reference or conversational context.
    # Strict accuracy auditing uses this profile to require the right quality
    # evidence without guessing from task/model names.
    audio_generation_profile: (
        Literal["tts", "voice_clone", "speech_response"] | None
    ) = None

    @model_validator(mode="after")
    def validate_task(self) -> "CoverageTaskSpec":
        validate_id(self.id, "coverage.tasks.id")
        for label, values in (
            ("runs", self.runs),
            ("input_modalities", self.input_modalities),
            ("output_modalities", self.output_modalities),
            ("case_types", self.case_types),
            ("required_metrics", self.required_metrics),
        ):
            if len(values) != len(set(values)):
                raise ValueError(f"coverage task {self.id!r} has duplicate {label}")
        v11_values = (self.support_status, self.input_signature, self.tiers)
        uses_v11 = any(value is not None for value in v11_values)
        if uses_v11:
            if not all(value is not None for value in v11_values):
                raise ValueError(
                    f"v1.1 coverage task {self.id!r} requires support_status, "
                    "input_signature, and tiers"
                )
            legacy_values = (
                self.status,
                self.runs,
                self.input_modalities,
                self.case_types,
            )
            if any(legacy_values):
                raise ValueError(
                    f"v1.1 coverage task {self.id!r} cannot mix legacy "
                    "status/runs/input_modalities/case_types"
                )
            if not self.output_modalities:
                raise ValueError(
                    f"v1.1 coverage task {self.id!r} requires output_modalities"
                )
            if set(self.output_cardinality) != set(self.output_modalities):
                raise ValueError(
                    f"v1.1 coverage task {self.id!r} output_cardinality keys "
                    "must exactly match output_modalities"
                )
            if any(count < 1 for count in self.output_cardinality.values()):
                raise ValueError(
                    f"v1.1 coverage task {self.id!r} output_cardinality values "
                    "must be at least 1"
                )
            expected_output_shapes = set(self.output_modalities) & {"state", "action"}
            if set(self.output_shapes) != expected_output_shapes:
                raise ValueError(
                    f"v1.1 coverage task {self.id!r} output_shapes keys must "
                    "exactly match structured output modalities; expected "
                    f"{sorted(expected_output_shapes)}"
                )
            if (
                self.audio_generation_profile is not None
                and "audio" not in self.output_modalities
            ):
                raise ValueError("audio_generation_profile requires audio output")
            if (
                self.audio_generation_profile == "voice_clone"
                and "audio" not in self.input_signature.modalities
            ):
                raise ValueError(
                    "voice_clone audio_generation_profile requires audio input"
                )
            if self.support_status == "unsupported" and any(
                tier.status != "not_applicable" for _, tier in self.tiers.items()
            ):
                raise ValueError(
                    f"unsupported coverage task {self.id!r} requires all tiers "
                    "to be not_applicable"
                )
            if self.support_status != "unsupported" and all(
                tier.status == "not_applicable" for _, tier in self.tiers.items()
            ):
                raise ValueError(
                    f"coverage task {self.id!r} with support_status "
                    f"{self.support_status!r} must declare at least one covered "
                    "or planned tier"
                )
            tier_references = [
                (tier_name, reference)
                for tier_name, tier in self.tiers.items()
                for reference in (*tier.runs, *tier.candidate_runs)
            ]
            reference_tiers: dict[str, set[str]] = {}
            for tier_name, reference in tier_references:
                reference_tiers.setdefault(reference, set()).add(tier_name)
            reused = {
                reference: tiers
                for reference, tiers in reference_tiers.items()
                if len(tiers) > 1
            }
            if reused and not self.allow_accuracy_performance_run_reuse:
                raise ValueError(
                    f"v1.1 coverage task {self.id!r} cannot reuse a run across tiers"
                )
            invalid_reuse = {
                reference: tiers
                for reference, tiers in reused.items()
                if tiers != {"accuracy", "performance"}
            }
            if invalid_reuse:
                raise ValueError(
                    f"v1.1 coverage task {self.id!r} may only reuse a run across "
                    "the accuracy and performance tiers"
                )
            if self.allow_accuracy_performance_run_reuse and not reused:
                raise ValueError(
                    f"v1.1 coverage task {self.id!r} enables accuracy/performance "
                    "run reuse but does not reuse a run"
                )
        else:
            if self.allow_accuracy_performance_run_reuse:
                raise ValueError(
                    "allow_accuracy_performance_run_reuse requires v1.1 coverage"
                )
            if self.audio_generation_profile is not None:
                raise ValueError(
                    "audio_generation_profile is valid only for v1.1 tasks"
                )
            if self.status is None:
                raise ValueError(f"legacy coverage task {self.id!r} requires status")
            if self.status == "covered" and not self.runs:
                raise ValueError(f"covered task {self.id!r} requires at least one run")
            if self.status != "covered" and not self.reason:
                raise ValueError(
                    f"coverage task {self.id!r} with status {self.status!r} "
                    "requires a reason"
                )
        return self

    @property
    def is_v11(self) -> bool:
        return self.tiers is not None

    def referenced_runs(self) -> list[str]:
        if self.tiers is None:
            return list(self.runs)
        return [
            reference
            for _, tier in self.tiers.items()
            for reference in (*tier.runs, *tier.candidate_runs)
        ]


class CoverageSpec(StrictModel):
    tasks: list[CoverageTaskSpec]
    # When enabled, every executable run must be assigned to at least one task;
    # this prevents an ad-hoc suite from bypassing the model's coverage audit.
    require_all_runs: bool = True

    @model_validator(mode="after")
    def validate_tasks(self) -> "CoverageSpec":
        ids = [task.id for task in self.tasks]
        if not ids:
            raise ValueError("coverage.tasks cannot be empty")
        if len(ids) != len(set(ids)):
            raise ValueError("coverage task ids must be unique")
        return self


class MixedBatchPerformanceSpec(StrictModel):
    """Blocking performance contract for one complete mixed benchmark batch."""

    baseline: str | None = None
    # Enable after migrating this example's archived all_benchmarks baselines.
    scope_by_suite_selection: bool = False
    blocking: bool = True
    missing_baseline: Literal["fail", "record"] = "record"
    max_duration_increase_ratio: float = Field(default=0.20, ge=0)
    max_throughput_drop_ratio: float = Field(default=0.20, ge=0)
    absolute_slack_ms: float = Field(default=5000.0, ge=0)


class BenchmarkExecutionSpec(StrictModel):
    """Deterministic scheduling policy for suites sharing one deployment."""

    schedule: Literal["mixed", "ordered"] = "mixed"
    max_parallel_runs: int = Field(default=4, ge=1, le=16)
    # Benchmark runs are producers.  Only this many CI-owned FIFO workers may
    # forward their prepared requests to one shared model deployment.
    # When omitted, the runner derives the default from the active workload
    # profile's concurrency (and honors OMNI_CI_MAX_SERVICE_CONCURRENCY).
    max_service_concurrency: int | None = Field(default=None, ge=1, le=64)
    modality_weights: dict[
        Literal["text", "audio", "image", "video", "action"], int
    ] = Field(
        default_factory=lambda: {
            "text": 2,
            "audio": 2,
            "image": 4,
            "video": 1,
            "action": 1,
        }
    )
    batch_performance: MixedBatchPerformanceSpec | None = None

    @model_validator(mode="after")
    def validate_weights(self) -> "BenchmarkExecutionSpec":
        if not self.modality_weights:
            raise ValueError("execution.modality_weights cannot be empty")
        if any(weight < 1 for weight in self.modality_weights.values()):
            raise ValueError("execution.modality_weights must be positive")
        return self


class WorkloadBudgetSpec(StrictModel):
    """Example-owned workload budget for one release profile."""

    include_suites: list[str] | None = None
    concurrency: int = Field(ge=1, le=64)
    text_requests: int = Field(ge=1)
    audio_requests: int = Field(ge=1)
    image_requests: int = Field(ge=1)
    video_requests: int = Field(ge=1)
    diffusion_steps: int = Field(ge=1)
    image_height: int = Field(ge=1)
    image_width: int = Field(ge=1)
    video_height: int = Field(ge=1)
    video_width: int = Field(ge=1)
    video_frames: int = Field(ge=1)


class WorkloadProfilesSpec(StrictModel):
    """Quick is the parameter-bounded subset of the same release tasks."""

    quick: WorkloadBudgetSpec | None = None
    release: WorkloadBudgetSpec
    quick_enabled: bool = True

    @model_validator(mode="after")
    def validate_quick_subset(self) -> "WorkloadProfilesSpec":
        if self.quick is None:
            return self
        quick = self.quick.model_dump()
        release = self.release.model_dump()
        larger = [
            name
            for name, value in quick.items()
            if name != "include_suites" and value > release[name]
        ]
        if larger:
            raise ValueError(
                "quick workload values must not exceed release: "
                + ", ".join(sorted(larger))
            )
        return self


class Manifest(StrictModel):
    schema_version: Literal["1.0"] = "1.0"
    name: str
    runtime: RuntimeSpec = Field(default_factory=RuntimeSpec)
    endpoint: EndpointSpec | None = None
    deployments: dict[str, DeploymentSpec]
    datasets: dict[str, DatasetSpec] = Field(default_factory=dict)
    platforms: dict[str, PlatformCapabilitySpec] = Field(default_factory=dict)
    execution: BenchmarkExecutionSpec = Field(default_factory=BenchmarkExecutionSpec)
    profiles: WorkloadProfilesSpec | None = None
    coverage: CoverageSpec | None = None
    accuracy_consistency: list[AccuracyConsistencySpec] = Field(default_factory=list)
    suites: list[SuiteSpec]

    def resolved_max_service_concurrency(self, workload_profile: str = "release") -> int:
        override = os.environ.get("OMNI_CI_MAX_SERVICE_CONCURRENCY", "").strip()
        if override:
            try:
                value = int(override)
            except ValueError as error:
                raise ValueError(
                    f"OMNI_CI_MAX_SERVICE_CONCURRENCY must be an integer, got {override!r}"
                ) from error
            if not 1 <= value <= 64:
                raise ValueError(
                    f"OMNI_CI_MAX_SERVICE_CONCURRENCY must be in [1, 64], got {value}"
                )
            return value
        if self.execution.max_service_concurrency is not None:
            return self.execution.max_service_concurrency
        if self.profiles is not None:
            profile = getattr(self.profiles, workload_profile, None) or self.profiles.release
            if profile is not None:
                return max(1, min(64, int(profile.concurrency)))
        return 4

    @model_validator(mode="after")
    def validate_references(self) -> "Manifest":
        validate_id(self.name, "manifest.name")
        suite_ids = [suite.id for suite in self.suites]
        if len(suite_ids) != len(set(suite_ids)):
            raise ValueError("suite ids must be unique")
        if self.profiles is not None:
            known_suites = set(suite_ids)
            for profile_name in ("quick", "release"):
                included = getattr(self.profiles, profile_name).include_suites
                if included is None:
                    continue
                if len(included) != len(set(included)):
                    raise ValueError(
                        f"profiles.{profile_name}.include_suites contains duplicates"
                    )
                unknown = sorted(set(included) - known_suites)
                if unknown:
                    raise ValueError(
                        f"profiles.{profile_name}.include_suites references unknown "
                        f"suites: {unknown}"
                    )
        consistency_ids = [item.id for item in self.accuracy_consistency]
        if len(consistency_ids) != len(set(consistency_ids)):
            raise ValueError("accuracy_consistency ids must be unique")
        for suite in self.suites:
            if suite.deployment not in self.deployments:
                raise ValueError(
                    f"suite {suite.id!r} references unknown deployment {suite.deployment!r}"
                )
            for run in suite.runs:
                if run.dataset and run.dataset not in self.datasets:
                    raise ValueError(
                        f"run {suite.id}/{run.id} references unknown dataset {run.dataset!r}"
                    )
                node_ids = {
                    node.id for node in self.deployments[suite.deployment].nodes
                }
                if run.node and run.node not in node_ids:
                    raise ValueError(
                        f"run {suite.id}/{run.id} references unknown node {run.node!r}"
                    )
                pairwise = [
                    evaluator
                    for evaluator in run.assertions.evaluators
                    if evaluator.kind
                    in {"vision_pairwise_judge", "asr_pairwise_judge"}
                ]
                # Wrappers may invoke command_stress indirectly. The runner
                # validates the actual measured report and retained artifacts.
                if pairwise and not run.command:
                    raise ValueError(
                        f"pairwise run {suite.id}/{run.id} must retain candidates "
                        "from its command_stress benchmark batch"
                    )
                for evaluator in pairwise:
                    if evaluator.kind == "asr_pairwise_judge":
                        maximum = 16
                    elif "video" in run.output_modalities:
                        maximum = 4
                    else:
                        maximum = 16
                    if evaluator.pairwise_sample_count > maximum:
                        raise ValueError(
                            f"pairwise run {suite.id}/{run.id} exceeds the "
                            f"{maximum}-sample {evaluator.kind} budget"
                        )
        for platform, capability in self.platforms.items():
            validate_id(platform, "platform")
            unknown = set(capability.deployments) - set(self.deployments)
            if unknown:
                raise ValueError(
                    f"platform {platform!r} references unknown deployments: {sorted(unknown)}"
                )
        run_index = {
            f"{suite.id}/{run.id}": run for suite in self.suites for run in suite.runs
        }
        for consistency in self.accuracy_consistency:
            unknown = sorted(set(consistency.runs) - set(run_index))
            if unknown:
                raise ValueError(
                    f"accuracy_consistency {consistency.id!r} references unknown "
                    f"runs: {unknown}"
                )
            non_accuracy = sorted(
                reference
                for reference in consistency.runs
                if run_index[reference].case_type != "accuracy"
            )
            if non_accuracy:
                raise ValueError(
                    f"accuracy_consistency {consistency.id!r} requires accuracy "
                    f"runs: {non_accuracy}"
                )
        if self.coverage is not None:
            assigned: set[str] = set()
            for task in self.coverage.tasks:
                task_references = task.referenced_runs()
                unknown_runs = sorted(set(task_references) - set(run_index))
                if unknown_runs:
                    raise ValueError(
                        f"coverage task {task.id!r} references unknown runs: {unknown_runs}"
                    )
                assigned.update(task_references)
                if task.is_v11:
                    assert task.input_signature is not None
                    assert task.tiers is not None
                    expected_inputs = set(task.input_signature.modalities)
                    expected_outputs = set(task.output_modalities)
                    unknown_dataset_sources = sorted(
                        {
                            source.removeprefix("dataset:")
                            for _, tier in task.tiers.items()
                            for source in tier.data_sources
                            if source.startswith("dataset:")
                            and source.removeprefix("dataset:") not in self.datasets
                        }
                    )
                    if unknown_dataset_sources:
                        raise ValueError(
                            f"coverage task {task.id!r} references unknown dataset "
                            f"data sources: {unknown_dataset_sources}"
                        )
                    performance_runs: list[RunSpec] = []
                    for tier_name, tier in task.tiers.items():
                        tier_references = (
                            tier.runs
                            if tier.status == "covered"
                            else tier.candidate_runs
                        )
                        for reference in tier_references:
                            run = run_index[reference]
                            shared_accuracy_performance_run = (
                                task.allow_accuracy_performance_run_reuse
                                and reference in (
                                    *task.tiers.accuracy.runs,
                                    *task.tiers.accuracy.candidate_runs,
                                )
                                and reference in (
                                    *task.tiers.performance.runs,
                                    *task.tiers.performance.candidate_runs,
                                )
                                and tier_name in {"accuracy", "performance"}
                            )
                            if (
                                run.case_type != tier_name
                                and not shared_accuracy_performance_run
                            ):
                                raise ValueError(
                                    f"coverage task {task.id!r} tier {tier_name!r} "
                                    f"references {reference!r} with case_type "
                                    f"{run.case_type!r}"
                                )
                            observed_inputs = set(run.input_modalities)
                            if observed_inputs != expected_inputs:
                                raise ValueError(
                                    f"coverage task {task.id!r} tier {tier_name!r} "
                                    f"run {reference!r} input modalities must exactly "
                                    f"match {sorted(expected_inputs)}; observed "
                                    f"{sorted(observed_inputs)}"
                                )
                            if run.input_cardinality is None:
                                raise ValueError(
                                    f"coverage task {task.id!r} tier {tier_name!r} "
                                    f"run {reference!r} must explicitly declare "
                                    "input_cardinality"
                                )
                            for modality, count in run.input_cardinality.items():
                                cardinality = task.input_signature.cardinality_for(
                                    modality
                                )
                                if count < cardinality.minimum or (
                                    cardinality.maximum is not None
                                    and count > cardinality.maximum
                                ):
                                    maximum = (
                                        "unbounded"
                                        if cardinality.maximum is None
                                        else str(cardinality.maximum)
                                    )
                                    raise ValueError(
                                        f"coverage task {task.id!r} tier "
                                        f"{tier_name!r} run {reference!r} input "
                                        f"cardinality for {modality!r} must be within "
                                        f"[{cardinality.minimum}, {maximum}]; observed "
                                        f"{count}"
                                    )
                            if run.input_transport is None:
                                raise ValueError(
                                    f"coverage task {task.id!r} tier {tier_name!r} "
                                    f"run {reference!r} must explicitly declare "
                                    "input_transport"
                                )
                            if run.input_transport != task.input_signature.transport:
                                raise ValueError(
                                    f"coverage task {task.id!r} tier {tier_name!r} "
                                    f"run {reference!r} input transport must exactly "
                                    f"match {task.input_signature.transport!r}; "
                                    f"observed {run.input_transport!r}"
                                )
                            if set(run.input_shapes) != set(
                                task.input_signature.shapes
                            ):
                                raise ValueError(
                                    f"coverage task {task.id!r} tier "
                                    f"{tier_name!r} run {reference!r} input_shapes "
                                    "must declare the same structured modalities"
                                )
                            for modality, shape in run.input_shapes.items():
                                if not task.input_signature.shapes[modality].contains(
                                    shape
                                ):
                                    raise ValueError(
                                        f"coverage task {task.id!r} tier "
                                        f"{tier_name!r} run {reference!r} input "
                                        f"shape for {modality!r} is outside the "
                                        f"declared bounds: {shape}"
                                    )
                            if not run.output_modalities:
                                raise ValueError(
                                    f"coverage task {task.id!r} tier {tier_name!r} "
                                    f"run {reference!r} must explicitly declare "
                                    "output_modalities"
                                )
                            if run.output_cardinality is None:
                                raise ValueError(
                                    f"coverage task {task.id!r} tier {tier_name!r} "
                                    f"run {reference!r} must explicitly declare "
                                    "output_cardinality"
                                )
                            observed_outputs = set(run.output_modalities)
                            if observed_outputs != expected_outputs:
                                raise ValueError(
                                    f"coverage task {task.id!r} tier {tier_name!r} "
                                    f"run {reference!r} output modalities must exactly "
                                    f"match {sorted(expected_outputs)}; observed "
                                    f"{sorted(observed_outputs)}"
                                )
                            if run.output_cardinality != task.output_cardinality:
                                raise ValueError(
                                    f"coverage task {task.id!r} tier {tier_name!r} "
                                    f"run {reference!r} output_cardinality must "
                                    f"exactly match {task.output_cardinality}; "
                                    f"observed {run.output_cardinality}"
                                )
                            if set(run.output_shapes) != set(task.output_shapes):
                                raise ValueError(
                                    f"coverage task {task.id!r} tier "
                                    f"{tier_name!r} run {reference!r} output_shapes "
                                    "must declare the same structured modalities"
                                )
                            for modality, shape in run.output_shapes.items():
                                if not task.output_shapes[modality].contains(shape):
                                    raise ValueError(
                                        f"coverage task {task.id!r} tier "
                                        f"{tier_name!r} run {reference!r} output "
                                        f"shape for {modality!r} is outside the "
                                        f"declared bounds: {shape}"
                                    )
                            if tier.status != "covered":
                                continue
                            if "text" in expected_outputs:
                                performance_metrics = (
                                    set(run.performance.field_map)
                                    | set(run.performance.metrics)
                                    if run.performance is not None
                                    else set()
                                )
                                evidence_metric = run.output_evidence_metrics.get(
                                    "text"
                                )
                                metric_output_evidence = (
                                    run.performance is not None
                                    and run.performance.blocking
                                    and evidence_metric in performance_metrics
                                )
                                if tier_name == "accuracy" and not (
                                    run.assertions.text_nonempty
                                    or any(
                                        evaluator.blocking
                                        for evaluator in run.assertions.evaluators
                                    )
                                ):
                                    raise ValueError(
                                        f"coverage task {task.id!r} tier "
                                        f"{tier_name!r} run {reference!r} with text "
                                        "output requires text_nonempty or a blocking "
                                        "evaluator"
                                    )
                                if tier_name == "functional" and not (
                                    run.assertions.text_nonempty
                                    or any(
                                        evaluator.blocking
                                        for evaluator in run.assertions.evaluators
                                    )
                                    or metric_output_evidence
                                ):
                                    raise ValueError(
                                        f"coverage task {task.id!r} functional run "
                                        f"{reference!r} with text output requires "
                                        "text_nonempty, a blocking evaluator, or a "
                                        "declared blocking output evidence metric"
                                    )
                                if tier_name == "performance":
                                    if not metric_output_evidence:
                                        raise ValueError(
                                            f"coverage task {task.id!r} performance "
                                            f"run {reference!r} with text output "
                                            "requires output_evidence_metrics.text "
                                            "to name a blocking performance metric"
                                        )
                            if "image" in expected_outputs and not (
                                "image" in run.assertions.output_modalities
                                and run.assertions.image_openable
                            ):
                                raise ValueError(
                                    f"coverage task {task.id!r} tier {tier_name!r} "
                                    f"run {reference!r} with image output requires "
                                    "image output assertion and image_openable=true"
                                )
                            if "audio" in expected_outputs and not (
                                "audio" in run.assertions.output_modalities
                                and run.assertions.audio_decodable
                            ):
                                raise ValueError(
                                    f"coverage task {task.id!r} tier {tier_name!r} "
                                    f"run {reference!r} with audio output requires "
                                    "audio output assertion and audio_decodable=true"
                                )
                            if "video" in expected_outputs and (
                                "video" not in run.assertions.output_modalities
                                or not run.assertions.video_decodable
                                or run.assertions.video_min_frames is None
                                or run.assertions.video_min_duration_s is None
                            ):
                                raise ValueError(
                                    f"coverage task {task.id!r} tier {tier_name!r} "
                                    f"run {reference!r} with video output requires "
                                    "a video output assertion, video_decodable=true, "
                                    "video_min_frames, and video_min_duration_s"
                                )
                            if run.synthetic and not task.synthetic_allowed:
                                raise ValueError(
                                    f"coverage task {task.id!r} cannot use synthetic "
                                    f"run {reference!r}"
                                )
                            if tier_name == "accuracy" and run.synthetic:
                                raise ValueError(
                                    f"coverage task {task.id!r} accuracy tier cannot "
                                    f"use synthetic run {reference!r}"
                                )
                            if tier_name == "performance":
                                performance_runs.append(run)
                    observed_metrics = {
                        metric
                        for run in performance_runs
                        if run.performance is not None
                        for metric in (
                            set(run.performance.field_map)
                            | set(run.performance.metrics)
                        )
                    }
                    missing_metrics = (
                        sorted(set(task.required_metrics) - observed_metrics)
                        if task.tiers.performance.status == "covered"
                        else []
                    )
                    if missing_metrics:
                        raise ValueError(
                            f"coverage task {task.id!r} is missing metrics: "
                            f"{missing_metrics}"
                        )
                    continue
                if task.status != "covered":
                    continue
                selected = [run_index[reference] for reference in task.runs]
                expected_inputs = set(task.input_modalities)
                if expected_inputs and not any(
                    expected_inputs <= set(run.input_modalities) for run in selected
                ):
                    raise ValueError(
                        f"coverage task {task.id!r} has no run containing input "
                        f"combination {sorted(expected_inputs)}"
                    )
                observed_types = {run.case_type for run in selected}
                missing_types = sorted(set(task.case_types) - observed_types)
                if missing_types:
                    raise ValueError(
                        f"coverage task {task.id!r} is missing case types: {missing_types}"
                    )
                if not task.synthetic_allowed and any(
                    run.synthetic for run in selected
                ):
                    raise ValueError(
                        f"coverage task {task.id!r} cannot use synthetic runs"
                    )
                observed_metrics = {
                    metric
                    for run in selected
                    if run.performance is not None
                    for metric in (
                        set(run.performance.field_map) | set(run.performance.metrics)
                    )
                }
                missing_metrics = sorted(set(task.required_metrics) - observed_metrics)
                if missing_metrics:
                    raise ValueError(
                        f"coverage task {task.id!r} is missing metrics: {missing_metrics}"
                    )
            if self.coverage.require_all_runs:
                missing_runs = sorted(set(run_index) - assigned)
                if missing_runs:
                    raise ValueError(
                        "coverage does not assign executable runs: "
                        + ", ".join(missing_runs)
                    )
        return self


_ENV_DEFAULT = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*):-([^}]*)\}")
_ENV_REFERENCE = re.compile(
    r"\$(?:\{([A-Za-z_][A-Za-z0-9_]*)(?::-[^}]*)?\}|" r"([A-Za-z_][A-Za-z0-9_]*))"
)
_RUNNER_OWNED_ENVIRONMENT = frozenset(
    {
        "OMNI_CI_ARTIFACT_DIR",
        "OMNI_CI_DEPLOYMENT_ARTIFACT_DIR",
        "OMNI_CI_OUTPUT_DIR",
        "OMNI_CI_RUN_ID",
    }
)


def _expand_environment(value: Any) -> Any:
    if isinstance(value, str):
        protected: dict[str, str] = {}

        def protect(match: re.Match[str]) -> str:
            name = match.group(1) or match.group(2)
            if name not in _RUNNER_OWNED_ENVIRONMENT:
                return match.group(0)
            marker = f"__OMNI_FLOW_RUNNER_ENV_{len(protected)}__"
            protected[marker] = match.group(0)
            return marker

        value = _ENV_REFERENCE.sub(protect, value)
        with_defaults = _expand_env_defaults(value)
        expanded = os.path.expandvars(with_defaults)
        for marker, original in protected.items():
            expanded = expanded.replace(marker, original)
        return expanded
    if isinstance(value, list):
        return [_expand_environment(item) for item in value]
    if isinstance(value, dict):
        return {key: _expand_environment(item) for key, item in value.items()}
    return value


def _expand_env_defaults(text: str, env: Mapping[str, str] | None = None) -> str:
    """Expand `${VAR:-default}` expressions, supporting nested defaults."""
    source = os.environ if env is None else env
    out: list[str] = []
    index = 0
    length = len(text)
    while index < length:
        if text[index : index + 2] == "${":
            colon = text.find(":-", index + 2)
            # Find matching closing brace with nesting awareness
            depth = 1
            cursor = index + 2
            while cursor < length and depth > 0:
                if text[cursor : cursor + 2] == "${":
                    depth += 1
                    cursor += 2
                    continue
                if text[cursor] == "}":
                    depth -= 1
                    if depth == 0:
                        break
                cursor += 1
            if depth == 0 and colon != -1 and colon < cursor:
                var_name = text[index + 2 : colon]
                if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", var_name):
                    default_expr = text[colon + 2 : cursor]
                    resolved = source.get(var_name)
                    out.append(resolved if resolved else _expand_env_defaults(default_expr, source))
                    index = cursor + 1
                    continue
        out.append(text[index])
        index += 1
    return "".join(out)


_MANAGED_JUDGE_SERVICES: dict[str, dict[str, str]] = {}


def configure_managed_judge_services(config: dict[str, Any]) -> None:
    """Install the pipeline-owned judge contracts for manifest loading."""

    global _MANAGED_JUDGE_SERVICES
    services = config.get("services", {})
    _MANAGED_JUDGE_SERVICES = {
        name: {
            field: str(value)
            for field in ("endpoint", "protocol", "model", "model_revision")
            if (value := service.get(field)) is not None
        }
        for name, service in services.items()
        if name in {"vision", "asr"} and isinstance(service, dict)
    }


def load_manifest(path: str | Path) -> Manifest:
    manifest_path = Path(path)
    try:
        raw = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ManifestError("manifest root must be a mapping")
        _expand_dataset_profiles(raw)
        expanded = _expand_environment(raw)
        _inject_managed_judge_config(expanded)
        manifest = Manifest.model_validate(expanded)
        validate_generated_media_judges(manifest)
        return manifest
    except ManifestError:
        raise
    except Exception as error:
        raise ManifestError(f"invalid CI manifest {manifest_path}: {error}") from error


def _load_dataset_profiles() -> dict[str, dict[str, Any]]:
    profiles_path = Path(__file__).resolve().parent / "benchmark" / "dataset_profiles.yaml"
    if not profiles_path.is_file():
        return {}
    data = yaml.safe_load(profiles_path.read_text(encoding="utf-8")) or {}
    profiles = data.get("profiles")
    if not isinstance(profiles, dict):
        raise ManifestError(f"invalid dataset profiles mapping in {profiles_path}")
    return {
        str(name): dict(spec)
        for name, spec in profiles.items()
        if isinstance(spec, dict)
    }


def _expand_dataset_profiles(raw: dict[str, Any]) -> None:
    """Resolve `use_profile` references in manifest.datasets against shared profiles."""
    datasets = raw.get("datasets")
    if not isinstance(datasets, dict):
        return
    profiles: dict[str, dict[str, Any]] | None = None
    for dataset_id, spec in list(datasets.items()):
        if not isinstance(spec, dict) or "use_profile" not in spec:
            continue
        profile_name = spec.get("use_profile")
        if not isinstance(profile_name, str) or not profile_name.strip():
            raise ManifestError(
                f"dataset {dataset_id!r} use_profile must be a non-empty string"
            )
        if profiles is None:
            profiles = _load_dataset_profiles()
        if profile_name not in profiles:
            raise ManifestError(
                f"dataset {dataset_id!r} references unknown dataset profile {profile_name!r}"
            )
        merged = dict(profiles[profile_name])
        for key, value in spec.items():
            if key == "use_profile":
                continue
            if key == "content_files" and isinstance(value, dict) and isinstance(merged.get("content_files"), dict):
                combined = dict(merged["content_files"])
                combined.update(value)
                merged["content_files"] = combined
            else:
                merged[key] = value
        datasets[dataset_id] = merged


def _inject_managed_judge_config(value: Any) -> None:
    """Apply pipeline-owned judge service identity to evaluator declarations.

    Example manifests own evaluation semantics only. Endpoint, wire protocol,
    model and immutable revision come from the one-click pipeline config via
    the process-local pipeline configuration. Example manifests do not own or
    override judge transport details.
    """

    if isinstance(value, list):
        for item in value:
            _inject_managed_judge_config(item)
        return
    if not isinstance(value, dict):
        return
    kind = value.get("kind")
    service_name = None
    if kind in {"vision_judge", "vision_pairwise_judge"}:
        service_name = "vision"
    elif kind in {"asr_judge", "asr_pairwise_judge"}:
        service_name = "asr"
    if service_name and service_name in _MANAGED_JUDGE_SERVICES:
        value.update(_MANAGED_JUDGE_SERVICES[service_name])
    for item in value.values():
        _inject_managed_judge_config(item)


def validate_generated_media_judges(manifest: Manifest) -> None:
    """Require fail-closed, all-artifact judges for generated media runs.

    This contract is applied to checked-in manifests at load time rather than
    to the low-level Pydantic model.  Unit tests and plugin authors can still
    construct isolated media fixtures without provisioning an external judge,
    while every pipeline-discovered example remains protected.
    """

    errors: list[str] = []
    covered_accuracy_runs = {
        reference
        for task in (manifest.coverage.tasks if manifest.coverage else [])
        if task.is_v11
        and task.tiers is not None
        and task.tiers.accuracy.status == "covered"
        for reference in task.tiers.accuracy.runs
    }
    for suite in manifest.suites:
        for run in suite.runs:
            outputs = set(run.output_modalities or run.assertions.output_modalities)
            if run.assertions.image_openable and "image" not in outputs:
                errors.append(
                    f"{suite.id}/{run.id}: image_openable requires "
                    "output_modalities: [image]"
                )
            if run.assertions.audio_decodable and "audio" not in outputs:
                errors.append(
                    f"{suite.id}/{run.id}: audio_decodable requires "
                    "output_modalities: [audio]"
                )
            if run.assertions.video_decodable and "video" not in outputs:
                errors.append(
                    f"{suite.id}/{run.id}: video_decodable requires "
                    "output_modalities: [video]"
                )
            # Smoke/performance and planned accuracy candidates deliberately
            # permit hard media validation without an online judge. Only runs
            # claiming covered accuracy must carry a blocking all-media judge.
            if manifest.coverage is not None and f"{suite.id}/{run.id}" not in covered_accuracy_runs:
                continue
            # Performance-only generated-media runs validate decodability and
            # non-blank output locally, but deliberately do not spend a model
            # judge request on every benchmark artifact. Quality/accuracy and
            # functional media runs remain fail-closed on an all-media judge.
            required_kinds: dict[str, set[str]] = {}
            if run.case_type != "performance" and outputs & {"image", "video"}:
                required_kinds["vision judge"] = {
                    "vision_judge",
                    "vision_pairwise_judge",
                }
            if run.case_type != "performance" and "audio" in outputs:
                required_kinds["ASR judge"] = {"asr_judge", "asr_pairwise_judge"}
            for label, accepted_kinds in sorted(required_kinds.items()):
                matches = [
                    spec
                    for spec in run.assertions.evaluators
                    if spec.kind in accepted_kinds and spec.blocking and spec.all_media
                ]
                if not matches:
                    errors.append(
                        f"{suite.id}/{run.id}: generated media requires a "
                        f"blocking {label} with all_media=true"
                    )
    if errors:
        raise ValueError("generated media judge contract failed: " + "; ".join(errors))


def validate_deployment_environment(
    deployment: DeploymentSpec,
    environ: dict[str, str] | os._Environ[str] | None = None,
) -> None:
    """Fail closed on deployment environment gates.

    This deliberately runs at preflight/runtime rather than manifest-load time,
    so a disabled remote deployment remains inspectable without credentials.
    """
    effective_environment = dict(os.environ if environ is None else environ)
    for requirement in deployment.required_environment:
        if effective_environment.get(requirement.name):
            continue
        node_values = {
            node.env[requirement.name]
            for node in deployment.nodes
            if node.env.get(requirement.name)
        }
        if len(node_values) == 1:
            effective_environment[requirement.name] = node_values.pop()
        elif len(node_values) > 1:
            raise EnvironmentError(
                "deployment environment validation failed: "
                f"{requirement.name} has conflicting node-local values"
            )
    _validate_environment_requirements(
        deployment.required_environment,
        environ=effective_environment,
        context="deployment",
    )


def validate_run_environment(
    run: RunSpec,
    environ: dict[str, str] | os._Environ[str] | None = None,
) -> None:
    """Validate the effective environment used by one run.

    Shell execution starts from the process environment and then applies the
    run-level ``env`` mapping.  Preflight must use the same precedence or a
    self-contained run with a checked-in/default path is incorrectly rejected
    as unset before it can start.
    """
    effective_environment = dict(os.environ if environ is None else environ)
    effective_environment.update(run.env)
    _validate_environment_requirements(
        run.required_environment,
        environ=effective_environment,
        context=f"run {run.id!r}",
    )


def _validate_environment_requirements(
    requirements: list[EnvironmentRequirementSpec],
    *,
    environ: dict[str, str] | os._Environ[str] | None,
    context: str,
) -> None:
    values = os.environ if environ is None else environ
    errors: list[str] = []
    for requirement in requirements:
        value = values.get(requirement.name)
        if value is None or not value:
            errors.append(f"{requirement.name} is unset")
            continue
        if "${" in value:
            errors.append(f"{requirement.name} is unresolved")
            continue
        if requirement.max_length is not None and len(value) > requirement.max_length:
            errors.append(
                f"{requirement.name} exceeds {requirement.max_length} characters"
            )
        if requirement.pattern and re.fullmatch(requirement.pattern, value) is None:
            errors.append(f"{requirement.name} does not match the required format")
        if requirement.kind == "file" and not Path(value).is_file():
            errors.append(f"{requirement.name} is not a readable file: {value}")
        elif requirement.kind == "file" and requirement.expected_sha256_environment:
            expected_hash = values.get(requirement.expected_sha256_environment, "")
            if re.fullmatch(r"[0-9a-f]{64}", expected_hash) is None:
                errors.append(
                    f"{requirement.expected_sha256_environment} is not a lowercase SHA256"
                )
            else:
                digest = hashlib.sha256()
                with Path(value).open("rb") as stream:
                    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                        digest.update(chunk)
                if digest.hexdigest() != expected_hash:
                    errors.append(f"{requirement.name} SHA256 does not match {requirement.expected_sha256_environment}")
        if requirement.kind == "directory" and not Path(value).is_dir():
            errors.append(f"{requirement.name} is not a readable directory: {value}")
        elif requirement.kind == "directory":
            missing = [
                relative
                for relative in requirement.required_files
                if not (Path(value) / relative).is_file()
            ]
            if missing:
                errors.append(
                    f"{requirement.name} is missing required files: {missing}"
                )
        if requirement.kind == "infiniband_device":
            if re.fullmatch(r"[A-Za-z0-9_.:-]+", value) is None:
                errors.append(
                    f"{requirement.name} is not a valid InfiniBand device name"
                )
            elif not (Path("/sys/class/infiniband") / value).is_dir():
                errors.append(
                    f"{requirement.name} is not present under "
                    f"/sys/class/infiniband: {value}"
                )
    if errors:
        raise EnvironmentError(
            f"{context} environment validation failed: " + "; ".join(errors)
        )


def apply_pipeline_overrides(
    manifest: Manifest, model_config: dict[str, Any]
) -> Manifest:
    """Apply auditable per-run checkpoint identity without rewriting examples."""
    revision = model_config.get("model_revision")
    if revision is not None:
        manifest.runtime.model_revision = os.path.expandvars(str(revision))
    checks = model_config.get("model_ready_checks")
    if checks is not None:
        if not isinstance(checks, list):
            raise ManifestError("pipeline model_ready_checks must be a list")
        manifest.runtime.model_ready_checks = [
            os.path.expandvars(str(value)) for value in checks
        ]
    return manifest
