"""Modality-neutral ``diffusion.generate`` hook for tensor-valued outputs.

Image pipelines keep using ``DiffusionSglangBackend.generate_image``.  VLA
backends mix this class in before that backend and implement only the protected
generation hook, while their graph calls the common ``diffusion.generate``
interface.
"""

from __future__ import annotations

import inspect
from abc import abstractmethod
from collections.abc import AsyncIterator, Iterator, Mapping
from typing import Any, Dict


class TensorDiffusionGenerateMixin:
    """Public Compute Flow shell for non-image iterative generation.

    The shell deliberately does not know whether the generated tensor is an
    action chunk, audio latent or another modality.  A model backend owns
    scheduler math and publishes graph field names from
    ``_run_tensor_generate``.
    """

    def _prepare_tensor_generate(
        self, meta: Any, input_params: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Hook for materialization/validation before iterative generation."""

        del meta
        return input_params

    @abstractmethod
    def _run_tensor_generate(
        self, meta: Any, input_params: Dict[str, Any]
    ) -> Any:
        """Return a frame, iterator, coroutine, or async iterator of frames."""

    def _format_tensor_generate_frame(
        self, meta: Any, frame: Mapping[str, Any]
    ) -> Dict[str, Any]:
        """Validate and optionally wrap one graph-visible output frame."""

        del meta
        return dict(frame)

    async def generate(self, meta: Any, input_params: Dict[str, Any]):
        """Run a model hook behind the common ``diffusion.generate`` ABI."""

        prepared = self._prepare_tensor_generate(meta, input_params)
        if not isinstance(prepared, (dict, list)):
            raise TypeError(
                "_prepare_tensor_generate must return a dict or grouped input list"
            )
        result = self._run_tensor_generate(meta, prepared)
        if inspect.isawaitable(result):
            result = await result

        if isinstance(result, AsyncIterator) or hasattr(result, "__aiter__"):
            async for frame in result:
                if not isinstance(frame, Mapping):
                    raise TypeError("tensor generation frames must be mappings")
                yield self._format_tensor_generate_frame(meta, frame)
            return

        if isinstance(result, Mapping):
            yield self._format_tensor_generate_frame(meta, result)
            return

        if isinstance(result, Iterator) or (
            hasattr(result, "__iter__")
            and not isinstance(result, (str, bytes, bytearray))
        ):
            for frame in result:
                if not isinstance(frame, Mapping):
                    raise TypeError("tensor generation frames must be mappings")
                yield self._format_tensor_generate_frame(meta, frame)
            return

        raise TypeError(
            "_run_tensor_generate must return mapping-shaped generation frames"
        )


__all__ = ["TensorDiffusionGenerateMixin"]
