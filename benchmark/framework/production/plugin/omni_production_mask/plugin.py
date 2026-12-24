"""Replace model.forward inside SGLang's original native forward fence.

No scheduler, radix, allocator, transport, sampler, publication or cancellation
behavior is changed. Opt-in timing observes the original sampling call. This is a counterfactual serving measurement, not accuracy
validation. The original model and weights are loaded.
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
import types
from dataclasses import dataclass

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class Contract:
    page_size: int = 64
    usable_pages: int = 10000
    token_start: int = 1
    token_count: int = 256
    prefill_delay_ms: float = 0.0
    decode_delay_ms: float = 10.0
    require_rust_tree: bool = True
    verify_writes: bool = False
    trace_batches: bool = False

    def __post_init__(self):
        if (type(self.page_size) is not int or self.page_size <= 0
                or type(self.usable_pages) is not int or self.usable_pages <= 0
                or type(self.token_start) is not int or self.token_start < 0
                or type(self.token_count) is not int or self.token_count <= 0
                or any(type(delay) not in (int, float) or not 0 <= delay <= 10000
                       for delay in (self.prefill_delay_ms, self.decode_delay_ms))
                or type(self.require_rust_tree) is not bool or type(self.verify_writes) is not bool
                or type(self.trace_batches) is not bool):
            raise ValueError("invalid numerical-mask contract")


def output_token_ids(batch, contract: Contract) -> list[int]:
    """Derive the next ordinal from the existing batch, never a private counter.

    CPU sequence snapshots belong to this exact forward, including overlap.
    Req.output_ids may still lag an in-flight previous batch and is not used.
    Chunked partial prefill logits are discarded by the original scheduler.
    """
    if batch.batch_size == 0:
        return []
    lengths = batch.seq_lens_cpu.tolist()
    reqs = batch.reqs
    if len(lengths) != batch.batch_size or len(reqs) != batch.batch_size:
        raise ValueError("mask requires the actual per-row request/sequence snapshot")
    result = []
    for length, req in zip(lengths, reqs, strict=True):
        ordinal = int(length) - len(req.origin_input_ids)
        if ordinal < 0 and batch.forward_mode.is_extend():
            ordinal = 0
        if not 0 <= ordinal < contract.token_count:
            raise ValueError("mask token ordinal is outside the declared output sequence")
        result.append(contract.token_start + ordinal)
    return result


def validate_batch_geometry(batch, rows: int) -> None:
    """Only this iteration's scheduler-selected suffix may be written."""
    if batch.out_cache_loc.numel() != rows or batch.positions.numel() != rows:
        raise ValueError("mask input/position/write-location geometry differs")
    mode = batch.forward_mode
    if mode.is_idle():
        if rows:
            raise ValueError("idle mask batch contains write rows")
    elif mode.is_extend():
        prefixes, lengths = batch.extend_prefix_lens_cpu, batch.extend_seq_lens_cpu
        if (len(prefixes) != batch.batch_size or len(lengths) != batch.batch_size
                or any(type(n) is not int or n < 0 for n in prefixes)
                or any(type(n) is not int or n < 0 for n in lengths)
                or sum(lengths) != rows):
            raise ValueError("mask suffix geometry differs from scheduler extend plan")
    elif mode.is_decode():
        if rows != batch.batch_size:
            raise ValueError("mask decode requires one write row per sequence")
    else:
        raise ValueError("mask supports ordinary extend/decode/idle only")


def validate_runner(runner, contract: Contract) -> None:
    from sglang.srt.arg_groups.overrides import resolving_view
    args = resolving_view(runner.server_args)
    if (args.tp_size != 1 or args.pp_size != 1 or args.dp_size != 1
            or getattr(args, "dcp_size", 1) != 1):
        raise ValueError("numerical mask requires a single participant without context sharding")
    if (args.cuda_graph_config.decode.backend != "disabled"
            or args.cuda_graph_config.prefill.backend != "disabled"):
        raise ValueError("numerical mask requires CUDA and piecewise graphs explicitly disabled")
    if args.page_size != contract.page_size:
        raise ValueError("numerical-mask page size differs from actual server layout")
    if runner.device != "cuda":
        raise ValueError("numerical mask requires actual CUDA KV storage")
    vocab = runner.model_config.vocab_size
    tokens = range(contract.token_start, contract.token_start + contract.token_count)
    if tokens.stop > vocab:
        raise ValueError("numerical-mask output token is outside the model vocabulary")
    eos = runner.model_config.hf_eos_token_id
    if set(tokens).intersection(eos if isinstance(eos, (tuple, list, set)) else [eos]):
        raise ValueError("numerical-mask output token must not be EOS")


def install_on_runner(original, runner, *args, **kwargs):
    result = original(runner, *args, **kwargs)
    config = os.environ.get("OMNI_PRODUCTION_MASK_CONFIG")
    if not config:
        raise ValueError("OMNI_PRODUCTION_MASK_CONFIG must name an explicit JSON contract")
    with open(config, encoding="utf-8") as handle:
        contract = Contract(**json.load(handle))
    validate_runner(runner, contract)
    if getattr(runner.model, "_omni_numerical_mask", False):
        raise RuntimeError("numerical mask installed twice on one model")
    original_forward = runner.model.forward
    runner._omni_mask_trace_sampling = contract.trace_batches

    def numerical_forward(model, input_ids, positions, forward_batch, **forward_kwargs):
        import torch
        from sglang.srt.layers.logits_processor import LogitsProcessorOutput
        from sglang.srt.mem_cache.memory_pool import KVWriteLoc, MLATokenToKVPool
        # SGLang's original kernel autotuner invokes the model with no request
        # owners before serving. Retain that real startup computation. All
        # serving batches carry their original Req list, including empty idle.
        if forward_batch.reqs is None:
            if not getattr(runner, "_omni_mask_initializing", False):
                raise RuntimeError("serving forward lacks its original request owners")
            return original_forward(input_ids, positions, forward_batch, **forward_kwargs)
        timing_start = time.monotonic_ns() if contract.trace_batches else 0
        pool = runner.token_to_kv_pool
        # Capability checks describe physical storage, never model identity.
        # Quantized, windowed, hybrid-state and sharded stores need their own
        # valid writer contracts and are rejected rather than silently skipped.
        from sglang.srt.mem_cache.unified_memory_pool import UnifiedMLATokenToKVPool
        if (type(pool) not in (MLATokenToKVPool, UnifiedMLATokenToKVPool)
                or pool.dtype not in (torch.bfloat16, torch.float16)
                or pool.store_dtype != pool.dtype or pool.use_dsa
                or pool.page_size != contract.page_size
                or pool.size != contract.page_size * contract.usable_pages):
            raise ValueError("mask requires unquantized full MLA pages with exact physical capacity")
        if (forward_batch.return_logprob
                or getattr(forward_batch, "return_hidden_states", False)):
            raise ValueError("mask does not supply transformer hidden states or input logprobs")
        rows = input_ids.numel()
        validate_batch_geometry(forward_batch, rows)
        if input_ids.device.type != "cuda" or positions.device != input_ids.device:
            raise ValueError("mask inputs must be on the original CUDA device")
        timing_writes = time.monotonic_ns() if contract.trace_batches else 0
        if rows:
            loc = KVWriteLoc.for_batch(forward_batch)
            # Real writes only to original iteration-owned locations. A shared
            # prefix has no row in this suffix plan and is never overwritten.
            values = ((input_ids.float() % 1024 + positions.float() % 1024) / 2048).to(pool.dtype)
            values = values.reshape(rows, 1, 1).expand(rows, 1, pool.kv_cache_dim)
            # Stock constructors can carry an exclusive end_layer while the
            # default base field is inclusive. Storage's layer_num is exact.
            if len(pool.kv_buffer) != pool.layer_num:
                raise ValueError("mask layer storage differs from declared layer count")
            for layer in range(pool.start_layer, pool.start_layer + pool.layer_num):
                pool.set_kv_buffer(None, loc, values, None, layer_id_override=layer)
                if contract.verify_writes:
                    # Correctness-only GPU readback; explicitly disabled for
                    # measurement. The original writer and fence still execute.
                    observed = pool.get_key_buffer(layer).index_select(0, loc.loc.long())
                    torch.testing.assert_close(observed, values, rtol=0, atol=0)
        timing_logits = time.monotonic_ns() if contract.trace_batches else 0
        logits = torch.full((forward_batch.batch_size, runner.model_config.vocab_size),
                            float("-inf"), device=input_ids.device, dtype=torch.float32)
        tokens = output_token_ids(forward_batch, contract)
        logits[torch.arange(forward_batch.batch_size, device=input_ids.device),
               torch.tensor(tokens, device=input_ids.device)] = 0
        mode = ("decode" if forward_batch.forward_mode.is_decode() else
                "idle" if forward_batch.forward_mode.is_idle() else "extend")
        delay = (contract.decode_delay_ms if mode == "decode" else
                 contract.prefill_delay_ms if mode == "extend" else 0)
        # Only normal decode sleeps by default. Chunked/mixed prefill remains
        # governed by the real scheduler's unchanged token budget. The delay is
        # per actual batch CPU wall time releasing the GIL, never GPU duration.
        timing_sleep = time.monotonic_ns() if contract.trace_batches else 0
        if delay:
            time.sleep(delay / 1000)
        if contract.trace_batches:
            timing_end = time.monotonic_ns()
            LOGGER.info("[production.mask.forward] mode=%s batch=%d write_rows=%d prefix_lengths=%s delay_ms=%s output_ids=%s",
                        mode, forward_batch.batch_size, rows,
                        forward_batch.extend_prefix_lens_cpu if mode == "extend" else None,
                        delay, tokens)
            LOGGER.info("[production.mask.timing] %s", json.dumps({
                "thread_id": threading.get_ident(),
                "mode": mode, "batch": forward_batch.batch_size, "write_rows": rows,
                "start_ns": timing_start, "end_ns": timing_end,
                "validation_ns": timing_writes - timing_start,
                "write_host_wall_ns": timing_logits - timing_writes,
                "verify_writes": contract.verify_writes,
                "logits_host_wall_ns": timing_sleep - timing_logits,
                "sleep_wall_ns": timing_end - timing_sleep,
                "requested_sleep_ms": delay,
                "boundary": "host wall; GPU launches may be asynchronous; verify_writes includes readback; sleep includes scheduling/reacquisition; logging and sampler excluded",
            }, separators=(",", ":")))
        return LogitsProcessorOutput(next_token_logits=logits)

    runner.model._omni_numerical_mask_original_forward = original_forward
    runner.model.forward = types.MethodType(numerical_forward, runner.model)
    runner.model._omni_numerical_mask = True
    LOGGER.warning("production numerical mask installed: %s; real model load/sampler/native lifecycle retained", contract)
    return result


def runner_initialization(original, runner, *args, **kwargs):
    runner._omni_mask_initializing = True
    try:
        return original(runner, *args, **kwargs)
    finally:
        runner._omni_mask_initializing = False


def scheduler_ready(original, scheduler, *args, **kwargs):
    result = original(scheduler, *args, **kwargs)
    cache = scheduler.tree_cache
    backend = getattr(cache, "_tree_core_backend", None)
    external = bool(getattr(scheduler.server_args, "enable_omni_kv_cache", False))
    config = os.environ.get("OMNI_PRODUCTION_MASK_CONFIG")
    with open(config, encoding="utf-8") as handle:
        contract = Contract(**json.load(handle))
    if contract.require_rust_tree and not external and backend != "rust":
        raise RuntimeError(f"real scheduler cache has no Rust TreeCore: {type(cache).__name__}/{backend}")
    pool = scheduler.tp_worker.model_runner.token_to_kv_pool
    if pool.page_size != contract.page_size or pool.size != contract.page_size * contract.usable_pages:
        raise RuntimeError("real scheduler KV capacity differs from the explicit page contract")
    LOGGER.warning("production scheduler ready: cache=%s actual_tree_backend=%s external_kv=%s allocator=%s pool=%s usable_tokens=%s page_size=%s layers=%s dtype=%s",
                   type(cache).__name__, backend, external,
                   type(scheduler.token_to_kv_pool_allocator).__name__, type(pool).__name__,
                   pool.size, pool.page_size, pool.layer_num, pool.dtype)
    return result


def require_tree_backend(original, *args, **kwargs):
    backend = original(*args, **kwargs)
    config = os.environ.get("OMNI_PRODUCTION_MASK_CONFIG")
    if not config:
        raise ValueError("missing explicit numerical-mask contract")
    with open(config, encoding="utf-8") as handle:
        contract = Contract(**json.load(handle))
    if contract.require_rust_tree and backend != "rust":
        raise RuntimeError(f"requested Rust TreeCore resolved to {backend!r}; fallback forbidden")
    LOGGER.warning("production unified radix selected actual backend=%s", backend)
    return backend


def observe_sampling(original, runner, logits_output, forward_batch, *args, **kwargs):
    """Host-call wall only: preserve one original sampling invocation and errors.

    No CUDA synchronization is inserted. GPU completion may occur elsewhere;
    startup/autotuning batches without request owners are not serving samples.
    """
    if not (getattr(runner, "_omni_mask_trace_sampling", False)
            and forward_batch.reqs is not None):
        return original(runner, logits_output, forward_batch, *args, **kwargs)
    started = time.monotonic_ns()
    completed = False
    try:
        result = original(runner, logits_output, forward_batch, *args, **kwargs)
        completed = True
        return result
    finally:
        ended = time.monotonic_ns()
        mode = ("decode" if forward_batch.forward_mode.is_decode() else
                "extend" if forward_batch.forward_mode.is_extend() else "other")
        LOGGER.info("[production.sample.timing] %s", json.dumps({
            "thread_id": threading.get_ident(),
            "start_ns": started, "end_ns": ended, "host_wall_ns": ended - started,
            "mode": mode, "batch": forward_batch.batch_size, "completed": completed,
            "boundary": "original sampling host call; no additional CUDA join; logging excluded",
        }, separators=(",", ":")))


def _observe_boundary(stage, runner, batch, original, args, kwargs):
    """Observe an existing synchronous boundary without changing its fence.

    These spans can nest and must be joined by timestamp, never summed. The
    observation does not synchronize CUDA or inspect/copy request tensors.
    """
    if not (getattr(runner, "_omni_mask_trace_sampling", False)
            and batch is not None and getattr(batch, "reqs", None) is not None):
        return original(*args, **kwargs)
    mode = ("decode" if batch.forward_mode.is_decode() else
            "extend" if batch.forward_mode.is_extend() else "other")
    batch_size = len(batch.reqs)
    started = time.monotonic_ns()
    completed = False
    try:
        value = original(*args, **kwargs)
        completed = True
        return value
    finally:
        ended = time.monotonic_ns()
        LOGGER.info("[production.boundary.timing] %s", json.dumps({
            "thread_id": threading.get_ident(),
            "stage": stage, "start_ns": started, "end_ns": ended,
            "host_wall_ns": ended - started, "mode": mode,
            "batch": batch_size, "completed": completed,
            "boundary": "original synchronous host call; nested spans; no added CUDA join; logging excluded",
        }, separators=(",", ":")))


def observe_sample_generation(original, runner, logits_output, forward_batch):
    return _observe_boundary("sample_generation", runner, forward_batch,
                             original, (runner, logits_output, forward_batch), {})


def observe_raw_forward(original, runner, forward_batch, *args, **kwargs):
    return _observe_boundary("raw_forward", runner, forward_batch,
                             original, (runner, forward_batch, *args), kwargs)


def observe_run_batch(original, scheduler, batch, *args, **kwargs):
    return _observe_boundary("run_batch", scheduler.tp_worker.model_runner, batch,
                             original, (scheduler, batch, *args), kwargs)


def observe_process_result(original, scheduler, batch, *args, **kwargs):
    return _observe_boundary("process_result", scheduler.tp_worker.model_runner, batch,
                             original, (scheduler, batch, *args), kwargs)


def observe_generation_worker(original, worker, batch, *args, **kwargs):
    # The worker also accepts an already prepared ForwardBatch with batch=None.
    observed = batch if batch is not None else (
        args[0] if args else kwargs.get("forward_batch"))
    return _observe_boundary("generation_worker", worker.model_runner, observed,
                             original, (worker, batch, *args), kwargs)


def observe_consume_result(original, scheduler, batch, result):
    return _observe_boundary("consume_external_result", scheduler.tp_worker.model_runner,
                             batch, original, (scheduler, batch, result), {})


def observe_resolve_inputs(original, batch, future_map, request_cache):
    return _observe_boundary("resolve_inputs", getattr(request_cache, "model_runner", None),
                             batch, original, (batch, future_map, request_cache), {})


def register():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    # forward is the explicitly bound native lifecycle entry, not a numerical
    # hook point. functools.wraps would copy its binding with a stale identity.
    # Observe the existing raw numerical and enclosing worker boundaries; do
    # not rebind, unwrap, or bypass the resource continuation for diagnostics.
    for target, observer in (
        ("sglang.srt.managers.tp_worker.sample_generation", observe_sample_generation),
        ("sglang.srt.model_executor.model_runner.ModelRunner._forward_raw", observe_raw_forward),
        ("sglang.srt.managers.tp_worker.TpModelWorker.forward_batch_generation", observe_generation_worker),
        ("sglang.srt.managers.scheduler.Scheduler.run_batch", observe_run_batch),
        ("sglang.srt.managers.scheduler.Scheduler.process_batch_result", observe_process_result),
        ("sglang.srt.integration.request_runtime.consume_request_result", observe_consume_result),
        ("sglang.srt.integration.request_runtime.resolve_inputs", observe_resolve_inputs),
    ):
        HookRegistry.register(target, observer, HookType.AROUND)
    HookRegistry.register("sglang.srt.model_executor.model_runner.ModelRunner.sample",
                          observe_sampling, HookType.AROUND)
    HookRegistry.register("sglang.srt.model_executor.model_runner.ModelRunner.__init__",
                          runner_initialization, HookType.AROUND)
    HookRegistry.register("sglang.srt.model_executor.model_runner.ModelRunner.load_model",
                          install_on_runner, HookType.AROUND)
    HookRegistry.register("sglang.srt.managers.scheduler.Scheduler.__init__",
                          scheduler_ready, HookType.AROUND)
    HookRegistry.register("sglang.srt.mem_cache.unified_cache.tree_core_registry.select_tree_core_backend",
                          require_tree_backend, HookType.AROUND)
