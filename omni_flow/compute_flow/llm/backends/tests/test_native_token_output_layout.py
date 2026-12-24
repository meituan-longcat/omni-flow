"""Token-indexed auxiliary outputs through real original Host MM ownership."""
from types import SimpleNamespace

import pytest
import torch

from omni_flow.compute_flow.llm.backends.tests.native_request_batch_fixture import NativeBatchFixture


@pytest.mark.parametrize("prefix", [0, 2])
@pytest.mark.parametrize("source_start", [0, 1])
def test_actual_token_layout_keeps_cached_prefix_and_one_final_packet(prefix, source_start):
    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    with NativeBatchFixture() as fixture:
        field = "routed_experts"
        wire = fixture.outputs({field: torch.empty((8, 2, 2), dtype=torch.int32)})
        request = fixture.admit(dict(prefix_len=prefix, prefill_len=3,
            max_new_tokens=2, native_auxiliary_output_stream=wire), ids=[1, 2, 3])
        request.kv = SimpleNamespace(req_pool_idx=0)  # Actual numerical row in the one-row engine table.
        request.return_routed_experts = True
        request.routed_experts_start_len = source_start
        request.routed_experts = None
        request.finished_len = None
        request.output_ids = []
        table = torch.tensor([[4, 1, 6, 7, 3, 8, 9, 2]], dtype=torch.int32)
        host = torch.zeros((12, 2, 2), dtype=torch.int32)
        expected = torch.arange(16, dtype=torch.int32).reshape(4, 2, 2)
        if prefix:
            # Existing original capturer rows, not fabricated output readiness.
            host[table[0, :prefix]] = expected[:prefix]
        layout = fixture.native.NativeTokenOutputLayout(field, host, table)
        actual_snapshot = None

        def kernel(batch, *args, **kwargs):
            return SimpleNamespace(logits_output=None,
                routed_experts_output=actual_snapshot)

        driver = fixture.native.NativeNumericalDriver(fixture.scheduler,
            kernel, lambda batch: None, None, 0, "cpu", 64, False,
            token_output_layout=layout)

        def run(begin, count):
            nonlocal actual_snapshot
            actual_snapshot = SimpleNamespace(out_cache_loc=table[0, begin:begin + count].clone(),
                topk=expected[begin:begin + count].clone(), host_cache=SimpleNamespace(buffer=host))
            batch = SimpleNamespace(reqs=[request], forward_mode=ForwardMode.EXTEND,
                extend_prefix_lens_cpu=[begin], extend_seq_lens_cpu=[count],
                seq_lens_cpu=torch.tensor([begin + count]), encoder_lens_cpu=None,
                encoder_cached=None, request_cache_input=None)
            output = driver.forward(batch, (), {})
            assert output.routed_experts_output is None, "only clear after original receipt consumed the snapshot"
            batch._omni_numerical_invocation.finish_without_sample(None)
            return batch

        run(prefix, 3 - prefix)
        request.output_ids = [11]
        fixture.scheduler.publish_outputs([request])
        assert request.routed_experts is None, "single/noncumulative field cannot be emitted before terminal"
        run(3, 1)
        request.output_ids.append(12)
        request.finished_len = 2
        request.finished_reason = {"type": "length"}
        fixture.scheduler.publish_outputs([request])
        assert request.routed_experts == dict(field=field, start=0,
            end=4 - source_start, shape=[4 - source_start, 2, 2])
        fixture.finish(request)
        values = fixture.read_output(wire)[field]
        torch.testing.assert_close(values[:4 - source_start], expected[source_start:4])
        assert fixture.control.active_requests == 0
