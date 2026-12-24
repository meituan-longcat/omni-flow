"""MIXED batches use the same prefill metadata and attention path."""

from types import SimpleNamespace
from unittest.mock import patch



from sglang.srt.layers.attention.flashinfer_mla_backend import FlashInferMLAAttnBackend
from sglang.srt.layers.attention.flashmla_backend import FlashMLABackend
from sglang.srt.model_executor.forward_batch_info import ForwardMode


def test_mixed_uses_flashinfer_prefill_for_metadata_and_forward():
    backend = object.__new__(FlashMLABackend)
    batch = SimpleNamespace(
        forward_mode=ForwardMode.MIXED,
        batch_size=2,
        extend_seq_lens_cpu=[1, 4],
        seq_lens_cpu=__import__("torch").tensor([4, 8]),
    )
    with patch.object(FlashInferMLAAttnBackend, "init_forward_metadata") as metadata:
        backend.init_forward_metadata(batch)
    metadata.assert_called_once_with(batch)

    with patch.object(FlashInferMLAAttnBackend, "forward_extend", return_value="prefill") as forward:
        result = backend.forward_extend(None, None, None, None, batch)
    assert result == "prefill"
    forward.assert_called_once_with(None, None, None, None, batch, True)
