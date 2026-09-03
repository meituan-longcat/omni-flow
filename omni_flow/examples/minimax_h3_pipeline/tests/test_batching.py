from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import multiprocessing
from pathlib import Path
import threading

import pytest
import torch

from omni_flow.examples.minimax_h3_pipeline.role_impl.minimax_h3.batching import (
    H3BatchingError,
    H3StepBatchingDenoiser,
    _merge,
)
from omni_flow.examples.minimax_h3_pipeline.role_impl.minimax_h3.native import (
    H3NativeConfig,
    H3NativeOutput,
    H3PackedForwardInput,
    MiniMaxH3NativeTransformer,
)


class _CaptureDenoiser:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.batch_shapes: list[tuple[int, int, tuple[int, ...]]] = []

    def __call__(self, packed: H3PackedForwardInput) -> H3NativeOutput:
        with self.lock:
            self.batch_shapes.append(
                (
                    int(packed.video.shape[0]),
                    int(packed.video.shape[1]),
                    packed.sequence_lengths,
                )
            )
        return H3NativeOutput(packed.video + 1, packed.audio + 2)


def _packed(
    value: float,
    *,
    key: str,
    tokens: int = 8,
    row_key: str | None = None,
) -> H3PackedForwardInput:
    return H3PackedForwardInput(
        video=torch.full((1, 2, 3), value),
        audio=torch.full((1, 1, 2), value),
        text=torch.full((1, 1, 4), value),
        timestep=torch.tensor([0.5]),
        timestep_indices=torch.zeros(tokens, dtype=torch.long),
        token_tags=torch.zeros(tokens, dtype=torch.long),
        position_ids=torch.zeros(tokens, 3),
        video_indices=torch.tensor([0, 1]),
        audio_indices=torch.tensor([2]),
        text_indices=torch.tensor([3]),
        batch_key=key,
        batch_token_count=tokens,
        batch_row_key=row_key,
    )


def _concurrent_calls(
    batcher: H3StepBatchingDenoiser,
    *values: H3PackedForwardInput,
) -> tuple[H3NativeOutput, ...]:
    barrier = threading.Barrier(len(values))

    def run(value: H3PackedForwardInput) -> H3NativeOutput:
        barrier.wait()
        return batcher(value)

    with ThreadPoolExecutor(max_workers=len(values)) as pool:
        futures = tuple(pool.submit(run, value) for value in values)
        return tuple(item.result(timeout=5) for item in futures)


def test_step_batcher_fuses_compatible_request_rows() -> None:
    denoiser = _CaptureDenoiser()
    batcher = H3StepBatchingDenoiser(
        denoiser,
        max_batch_rows=2,
        max_batch_total_tokens=16,
        batch_wait_ms=100,
    )
    try:
        outputs = _concurrent_calls(
            batcher,
            _packed(3, key="same", row_key="row-b"),
            _packed(7, key="same", row_key="row-a"),
        )
    finally:
        batcher.close()

    assert denoiser.batch_shapes == [(1, 4, (8, 8))]
    assert batcher.dispatched_batches == 1
    assert batcher.dispatched_rows == 2
    assert sorted(float(item.video[0, 0, 0]) for item in outputs) == [4.0, 8.0]
    assert sorted(float(item.audio[0, 0, 0]) for item in outputs) == [5.0, 9.0]


def test_merge_preserves_distinct_per_request_solver_steps() -> None:
    first = _packed(1, key="same", row_key="a")
    second = _packed(2, key="same", row_key="b")
    first = replace(first, timestep=torch.tensor([0.9]), step_index=1)
    second = replace(second, timestep=torch.tensor([0.2]), step_index=7)

    merged = _merge((first, second))

    row_timesteps = merged.timestep[merged.timestep_indices]
    assert torch.equal(row_timesteps[:8], torch.full((8,), 0.9))
    assert torch.equal(row_timesteps[8:], torch.full((8,), 0.2))


@pytest.mark.parametrize("different_key,token_budget", [(True, 16), (False, 15)])
def test_step_batcher_keeps_incompatible_or_over_budget_rows_separate(
    different_key: bool, token_budget: int
) -> None:
    denoiser = _CaptureDenoiser()
    batcher = H3StepBatchingDenoiser(
        denoiser,
        max_batch_rows=2,
        max_batch_total_tokens=token_budget,
        batch_wait_ms=20,
    )
    try:
        _concurrent_calls(
            batcher,
            _packed(1, key="first"),
            _packed(2, key="second" if different_key else "first"),
        )
    finally:
        batcher.close()

    assert denoiser.batch_shapes == [(1, 2, (8,)), (1, 2, (8,))]
    assert batcher.dispatched_batches == 2
    assert batcher.dispatched_rows == 2


def test_step_batcher_rejects_one_row_over_total_token_budget() -> None:
    batcher = H3StepBatchingDenoiser(
        _CaptureDenoiser(),
        max_batch_rows=2,
        max_batch_total_tokens=7,
        batch_wait_ms=0,
    )
    try:
        with pytest.raises(H3BatchingError, match="exceeding"):
            batcher(_packed(1, key="oversize", tokens=8))
    finally:
        batcher.close()


def _valid_packed(seed: int, *, length: int, row_key: str) -> H3PackedForwardInput:
    generator = torch.Generator().manual_seed(seed)
    video_count = 2 if length == 7 else 1
    audio_count = 2 if length == 7 else 1
    text_count = length - video_count - audio_count
    video_indices = torch.arange(video_count)
    audio_indices = torch.arange(video_count, video_count + audio_count)
    text_indices = torch.arange(video_count + audio_count, length)
    return H3PackedForwardInput(
        video=torch.randn(1, video_count, 8, generator=generator),
        audio=torch.randn(1, audio_count, 3, generator=generator),
        text=torch.randn(1, text_count, 6, generator=generator),
        timestep=torch.tensor([0.7, 0.2]),
        timestep_indices=torch.arange(length) % 2,
        token_tags=torch.cat(
            (
                torch.zeros(video_count, dtype=torch.long),
                torch.full((audio_count,), 2, dtype=torch.long),
                torch.ones(text_count, dtype=torch.long),
            )
        ),
        position_ids=torch.arange(length * 3).reshape(length, 3),
        video_indices=video_indices,
        audio_indices=audio_indices,
        text_indices=text_indices,
        batch_key="tiny:step0",
        batch_token_count=length,
        batch_row_key=row_key,
    )


def test_variable_layout_fusion_matches_two_serial_native_forwards() -> None:
    torch.manual_seed(11)
    model = MiniMaxH3NativeTransformer(
        H3NativeConfig(
            num_attention_heads=2,
            attention_head_dim=12,
            hidden_size=8,
            num_layers=2,
            num_refiner_layers=1,
            ffn_dim=16,
            in_channels=2,
            audio_in_channels=3,
            text_dim=6,
            freq_dim=4,
            time_embed_hidden_dim=8,
            time_embed_dim=4,
            rope_freq_dim=2,
        )
    ).eval()
    first = _valid_packed(1, length=7, row_key="a")
    second = _valid_packed(2, length=5, row_key="b")

    def forward(packed: H3PackedForwardInput) -> H3NativeOutput:
        return model(
            packed.video,
            packed.audio,
            packed.text,
            packed.timestep,
            packed.timestep_indices,
            packed.token_tags,
            packed.position_ids,
            packed.video_indices,
            packed.audio_indices,
            packed.text_indices,
            sequence_lengths=packed.sequence_lengths,
        )

    with torch.inference_mode():
        expected_first = forward(first)
        expected_second = forward(second)
        actual = forward(_merge((first, second)))
    first_video = first.video.shape[1]
    first_audio = first.audio.shape[1]
    torch.testing.assert_close(actual.video[:, :first_video], expected_first.video)
    torch.testing.assert_close(actual.video[:, first_video:], expected_second.video)
    torch.testing.assert_close(actual.audio[:, :first_audio], expected_first.audio)
    torch.testing.assert_close(actual.audio[:, first_audio:], expected_second.audio)


def _abort_vector_worker(
    rank: int,
    init_path: str,
    output: multiprocessing.Queue,
) -> None:
    import torch.distributed as dist

    from omni_flow.compute_flow.diffusion_v2.runtime.distributed import (
        RankConvergentAbortVector,
        torch_max_reduce_abort_flags,
    )

    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_path}",
        rank=rank,
        world_size=2,
    )
    try:
        flags = {"a": False, "b": False}
        coordinator = RankConvergentAbortVector(
            ("a", "b"),
            read_flag=lambda request_id: flags[request_id],
            reduce_flags=lambda values: torch_max_reduce_abort_flags(
                values, device=torch.device("cpu")
            ),
        )
        observed = []
        active = [0, 1]
        for step in range(3):
            if rank == 0 and step == 1:
                flags["b"] = True
            dist.barrier()
            with ThreadPoolExecutor(max_workers=len(active)) as pool:
                results = tuple(
                    pool.submit(coordinator.requested, index) for index in active
                )
                values = tuple(item.result(timeout=5) for item in results)
            observed.append(tuple(zip(active, values)))
            active = [index for index, aborted in zip(active, values) if not aborted]
        output.put((rank, tuple(observed)))
    finally:
        dist.destroy_process_group()


def test_distributed_abort_vector_removes_same_row_on_every_rank(
    tmp_path: Path,
) -> None:
    context = multiprocessing.get_context("spawn")
    output = context.Queue()
    init_path = str(tmp_path / "abort-vector-init")
    processes = tuple(
        context.Process(target=_abort_vector_worker, args=(rank, init_path, output))
        for rank in range(2)
    )
    for process in processes:
        process.start()
    results = tuple(output.get(timeout=30) for _ in processes)
    for process in processes:
        process.join(timeout=30)
        assert process.exitcode == 0
    assert results[0][1] == results[1][1]
    assert results[0][1] == (
        ((0, False), (1, False)),
        ((0, False), (1, True)),
        ((0, False),),
    )
