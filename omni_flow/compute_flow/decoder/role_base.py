"""Shared async input resolution, single/batch dispatch and publish helpers for decoders."""

from __future__ import annotations

import asyncio
from typing import Any, Mapping

from omni_flow.control_flow.sdk.role import RequestMeta


class BatchedDecoderRoleMixin:
    """Common MemoryManager input materialization and batch/single decode shell."""

    flatten_inputs: bool = False

    async def _real_input_params(
        self, input_params: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        return await self._call_memory_manager(
            "get_real_tensor", input_params, flatten=self.flatten_inputs
        )

    async def _resolve_batch_inputs(
        self, batch: Mapping[Any, tuple[RequestMeta, Any]], dispatch_ids
    ) -> list[Mapping[str, Any]]:
        if len(dispatch_ids) == 1:
            return [await self._real_input_params(batch[dispatch_ids[0]][1])]
        return list(
            await asyncio.gather(
                *(self._real_input_params(batch[key][1]) for key in dispatch_ids)
            )
        )

    async def _publish_result(self, meta: RequestMeta, result: Any) -> dict[str, Any]:
        values = await self._forward_executor.call(self._persist_result, meta, result)
        return values if values else {}

    async def decode(self, batch_or_meta, input_or_batch_rid=None):
        """Decode one request or one framework-managed dynamic batch."""
        is_single = isinstance(batch_or_meta, RequestMeta)
        batch = (
            {"single": (batch_or_meta, input_or_batch_rid)}
            if is_single
            else batch_or_meta
        )
        output = await self._decode_dynamic_batch(batch)
        return output["single"] if is_single else output


__all__ = ["BatchedDecoderRoleMixin"]
