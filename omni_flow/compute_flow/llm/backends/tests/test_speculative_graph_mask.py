"""Actual graph custom-mask attention agrees with an independent dense reference."""
import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA attention')
@pytest.mark.parametrize('mask_dtype', [torch.bool, torch.uint8])
@pytest.mark.parametrize('prefix', [0, 3])
@pytest.mark.parametrize('window', [-1, 2])
def test_graph_byte_mask_with_relative_score_mod(mask_dtype, prefix, window):
    from sglang.kernels.ops.attention.extend_attention import extend_attention_fwd
    from sglang.kernels.ops.attention.score_mod import relative_bias_score_mod

    torch.manual_seed(19)
    rows, width = 4, 32
    q = torch.randn(rows, 1, width, device='cuda', dtype=torch.float16) * .1
    k = torch.randn(prefix + rows, 1, width, device='cuda', dtype=torch.float16) * .1
    v = torch.randn_like(k)
    out = torch.empty_like(q)
    qpos = prefix + torch.arange(rows, device='cuda')
    kpos = torch.arange(prefix + rows, device='cuda')
    allowed = kpos[None, :] <= qpos[:, None]
    # Keep a non-causal hole so the test cannot pass by ignoring custom masks.
    allowed[-1, 1] = False
    mask = allowed.to(mask_dtype).contiguous().flatten()
    aux = torch.zeros(rows, 1, prefix + rows, device='cuda')
    qo = torch.tensor([0, rows], device='cuda', dtype=torch.int32)
    kv = torch.tensor([0, prefix], device='cuda', dtype=torch.int32)
    indices = torch.arange(prefix, device='cuda', dtype=torch.int64)
    mask_offsets = torch.tensor([0, mask.numel()], device='cuda', dtype=torch.int32)

    window_offsets = torch.zeros(1, device='cuda', dtype=torch.int32)

    def forward():
        extend_attention_fwd(q, k[prefix:], v[prefix:], out, k, v,
                             qo, kv, indices, mask, False, mask_offsets, rows,
                             1., 1., skip_prefix_custom_mask=False,
                             sliding_window_size=window, window_kv_offsets=window_offsets,
                             score_mod=relative_bias_score_mod, aux_tensors=[aux])

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            forward()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        forward()
    graph.replay()
    if window > 0:
        allowed &= qpos[:, None] <= kpos[None, :] + window
    scores = q[:, 0].float() @ k[:, 0].float().T / width ** .5
    reference = scores.masked_fill(~allowed, float('-inf')).softmax(-1) @ v[:, 0].float()
    torch.testing.assert_close(out[:, 0].float(), reference, atol=2e-3, rtol=2e-3)
