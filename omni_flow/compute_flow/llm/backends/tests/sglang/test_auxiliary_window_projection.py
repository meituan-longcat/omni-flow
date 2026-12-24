"""Independent window storage projects shared token coordinates without ownership."""
from types import SimpleNamespace as N
import pytest
import torch
from omni_flow.compute_flow.llm.backends.sglang.slots import install_auxiliary_window_projection
from omni_flow.compute_flow.llm.backends.sglang.padding import PaddingRows


def test_independent_window_receipts_and_padding_do_not_alias():
    allocator = N(page_size=1, device='cpu', reserved_tokens=1, physical_token_capacity=20)
    tables = []
    def pool(group):
        return N(swa_kv_pool=N(external_resource_group=group, external_sliding_window=3,
            page_size=1, external_physical_token_capacity=20), register_mapping=tables.append)
    first = install_auxiliary_window_projection(allocator, pool('auxiliary.0.window:3'),
        full_padding=PaddingRows('full','token_pages',19,1),
        window_padding=PaddingRows('auxiliary.0.window:3','window_pages',18,1))
    second = install_auxiliary_window_projection(allocator, pool('auxiliary.1.window:3'),
        full_padding=PaddingRows('full','token_pages',19,1),
        window_padding=PaddingRows('auxiliary.1.window:3','window_pages',17,1))
    assert tables[0][19] == 18 and tables[1][19] == 17
    assert tables[0].data_ptr() != tables[1].data_ptr()
    req = N(input_extra_infos={'omni_flow': dict(slots=[2, 3, 4, 5])})
    before = tables[0].clone()
    with pytest.raises(TypeError, match='original NativePreparedRequest'):
        first.map([req], [3], [4])
    torch.testing.assert_close(before, tables[0])
