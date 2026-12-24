"""Shared external KV pool sealing, physical completion fence, and staged preload helpers.

Engine adapters (SGLang, TokenSpeed) share the same Data Flow MM invariants:
- ``WorkerGuard.record_completion[_async]`` is strictly a one-shot terminal
  GPU-stream fence. Multi-step decode or non-terminal prefill chunks must never
  seal it prematurely; only the final step (or request release after engine
  settle) records completion on the real compute stream.
- Multi-rank pool sealing gathers declarations per (TP x PP) cohort within a
  single DP replica, never merging unrelated DP replicas when given a world
  collective group.
- Staged layerwise prefill streaming activates per-request on each request's
  actual terminal prefill chunk rather than a batch-wide heuristic.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Collection, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)


def resolve_stream_ptr(stream: Any = None, *, device: Any = None) -> Optional[int]:
    """Extract an integer accelerator stream pointer (CUDA/NPU) without fabricating on CPU."""
    from omni_flow.compute_flow.utils.device import resolve_stream_ptr as _resolve_device_stream_ptr

    return _resolve_device_stream_ptr(stream, device=device)


resolve_cuda_stream_ptr = resolve_stream_ptr


@dataclass
class ForwardPhysicalFence:
    """Tracks the real compute stream and one-shot terminal completion of a WorkerGuard."""

    guard: Any
    async_complete_on_terminal_forward: bool = False
    bound_stream: Optional[int] = None
    last_stream: Optional[int] = None
    recorded: bool = False

    def observe_forward_step(
        self,
        *,
        stream: Any,
        is_terminal_step: bool = False,
        rid: str = "",
    ) -> bool:
        """Record stream provenance for one forward step; seal only if terminal async."""
        if self.guard is None or self.recorded:
            return False
        stream_ptr = resolve_cuda_stream_ptr(stream)
        if stream_ptr is None:
            return False
        self.last_stream = stream_ptr
        if self.bound_stream is None:
            bind_fn = getattr(self.guard, "bind_stream", None)
            if callable(bind_fn):
                try:
                    bind_fn(int(stream_ptr))
                    self.bound_stream = stream_ptr
                except Exception:
                    logger.warning(
                        "WorkerGuard bind_stream failed for rid=%s",
                        rid,
                        exc_info=True,
                    )
            else:
                self.bound_stream = stream_ptr
        if not (self.async_complete_on_terminal_forward and is_terminal_step):
            return False
        try:
            if callable(getattr(self.guard, "record_completion_async", None)):
                self.guard.record_completion_async(int(stream_ptr))
            else:
                self.guard.record_completion(int(stream_ptr))
            self.recorded = True
            return True
        except Exception:
            logger.warning(
                "WorkerGuard terminal async completion failed for rid=%s",
                rid,
                exc_info=True,
            )
            return False

    def close(self, *, stream: Any = None, rid: str = "") -> None:
        """Seal the guard on the real execution stream if still open, then drain and close."""
        guard = self.guard
        self.guard = None
        if guard is None:
            return
        errors: List[BaseException] = []
        if not self.recorded:
            stream_ptr = (
                resolve_stream_ptr(stream)
                or self.last_stream
                or self.bound_stream
            )
            if stream_ptr is not None and callable(
                getattr(guard, "record_completion", None)
            ):
                try:
                    guard.record_completion(int(stream_ptr))
                    self.recorded = True
                except BaseException as exc:
                    errors.append(exc)
                    logger.warning(
                        "WorkerGuard record_completion failed for rid=%s",
                        rid,
                        exc_info=True,
                    )
        wait_fn = getattr(guard, "submit_wait_completion", None)
        if callable(wait_fn):
            try:
                wait_fn().result()
            except BaseException as exc:
                errors.append(exc)
                logger.warning(
                    "WorkerGuard wait_completion failed for rid=%s",
                    rid,
                    exc_info=True,
                )
        close_fn = getattr(guard, "submit_close", None)
        if callable(close_fn):
            try:
                close_fn().result()
            except BaseException as exc:
                errors.append(exc)
                logger.warning(
                    "WorkerGuard close failed for rid=%s",
                    rid,
                    exc_info=True,
                )
        if errors:
            raise errors[0]


class PoolSealCoordinator:
    """Collects per-rank global_param declarations scoped to one DP replica's TPxPP cohort."""

    @staticmethod
    def participant_rank(*, tp_rank: int, tp_size: int, pp_rank: int, pp_size: int, dp_rank: int) -> int:
        tp_size_int = max(1, int(tp_size))
        pp_size_int = max(1, int(pp_size))
        if pp_size_int > 1:
            return int(dp_rank) * (pp_size_int * tp_size_int) + int(pp_rank) * tp_size_int + int(tp_rank)
        return int(tp_rank)

    @classmethod
    def gather_cohort_coverage(
        cls,
        *,
        declarations: Any,
        tp_rank: int,
        tp_size: int,
        pp_rank: int,
        pp_size: int,
        dp_rank: int,
        collective_group: Any = None,
    ) -> Tuple[int, List[Any]]:
        participant_rank, cohort_coverage, _ = cls.gather_seal_coverage(
            declarations=declarations,
            tp_rank=tp_rank,
            tp_size=tp_size,
            pp_rank=pp_rank,
            pp_size=pp_size,
            dp_rank=dp_rank,
            collective_group=collective_group,
        )
        return participant_rank, cohort_coverage

    @classmethod
    def gather_seal_coverage(
        cls,
        *,
        declarations: Any,
        tp_rank: int,
        tp_size: int,
        pp_rank: int,
        pp_size: int,
        dp_rank: int,
        collective_group: Any = None,
    ) -> Tuple[int, List[Any], List[Any]]:
        """Gather both DP-scoped cohort coverage and deployment-wide coverage.

        Returns ``(participant_rank, cohort_coverage, complete_coverage)`` where
        ``cohort_coverage`` contains only this DP replica's TPxPP members and
        ``complete_coverage`` contains every member gathered across the
        collective ordered by ``(pp_rank, dp_rank, tp_rank)``.
        """
        tp_size_int = max(1, int(tp_size))
        pp_size_int = max(1, int(pp_size))
        tp_rank_int = int(tp_rank)
        pp_rank_int = int(pp_rank)
        dp_rank_int = int(dp_rank)
        participant_rank = cls.participant_rank(
            tp_rank=tp_rank_int,
            tp_size=tp_size_int,
            pp_rank=pp_rank_int,
            pp_size=pp_size_int,
            dp_rank=dp_rank_int,
        )
        cohort_size = tp_size_int * pp_size_int
        if collective_group is None:
            try:
                import torch.distributed as dist

                if (
                    dist.is_available()
                    and dist.is_initialized()
                    and int(dist.get_world_size()) >= cohort_size
                ):
                    collective_group = dist.group.WORLD
            except Exception:
                collective_group = None
        if collective_group is None:
            return participant_rank, [declarations], [declarations]
        if cohort_size <= 1:
            if callable(getattr(collective_group, "all_gather_object", None)):
                world_size = None
            else:
                import torch.distributed as dist
                world_size = int(dist.get_world_size(collective_group))
                if world_size <= 1:
                    return participant_rank, [declarations], [declarations]

        tagged = {
            "_omni_pool_seal_envelope": True,
            "dp_rank": dp_rank_int,
            "pp_rank": pp_rank_int,
            "tp_rank": tp_rank_int,
            "participant_rank": participant_rank,
            "declarations": declarations,
        }
        if callable(getattr(collective_group, "all_gather_object", None)):
            gathered = list(collective_group.all_gather_object(tagged))
        else:
            import torch.distributed as dist

            world_size = int(dist.get_world_size(collective_group))
            gathered = [None for _ in range(world_size)]
            dist.all_gather_object(gathered, tagged, group=collective_group)

        if all(
            isinstance(item, dict) and item.get("_omni_pool_seal_envelope") is True
            for item in gathered
        ):
            local_cohort = [
                item for item in gathered if int(item["dp_rank"]) == dp_rank_int
            ]
            local_cohort.sort(key=lambda item: int(item["participant_rank"]))
            ranks = [int(item["participant_rank"]) for item in local_cohort]
            if len(local_cohort) != cohort_size or len(set(ranks)) != cohort_size:
                raise RuntimeError(
                    f"Pool seal cohort mismatch for dp_rank={dp_rank_int}: "
                    f"expected {cohort_size} unique participants, got ranks={ranks!r} "
                    f"from collective world_size={len(gathered)}"
                )
            complete_ordered = sorted(
                gathered,
                key=lambda item: (
                    int(item.get("pp_rank", 0)),
                    int(item["dp_rank"]),
                    int(item.get("tp_rank", item["participant_rank"])),
                ),
            )
            return (
                participant_rank,
                [item["declarations"] for item in local_cohort],
                [item["declarations"] for item in complete_ordered],
            )

        # Legacy/test collectives returning raw declaration entries directly.
        if len(gathered) != cohort_size:
            raise RuntimeError(
                f"Pool seal collective size ({len(gathered)}) does not match "
                f"TPxPP cohort size ({cohort_size}) for dp_rank={dp_rank_int}"
            )
        return participant_rank, gathered, gathered


def select_terminal_staged_rids(
    rids: Sequence[str],
    *,
    terminal_rids: Optional[Collection[str]] = None,
    is_terminal_chunk: bool = True,
) -> List[str]:
    """Return the ordered subset of ``rids`` whose prefill finishes on this step."""
    if not rids:
        return []
    if terminal_rids is not None:
        terminal_set = {str(rid) for rid in terminal_rids}
        return [str(rid) for rid in rids if str(rid) in terminal_set]
    if not is_terminal_chunk:
        return []
    return [str(rid) for rid in rids]
