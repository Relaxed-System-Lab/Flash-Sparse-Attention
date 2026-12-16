import pytest
import torch

from fsa.ops.FSA_topk_sparse_attention import FSA_topk_sparse_attention
from nsa_ref.ops.topk_sparse_attention import topk_sparse_attention


@pytest.mark.parametrize("n", [6, 7, 11])
def test_topk_sparse_attention_short_sequence_covers_all_rows(n):
    torch.manual_seed(0)
    h, hk, d, block_size, topk = 1, 1, 128, 64, 1
    q = torch.randn(n, h, d, device="cuda", dtype=torch.float16)
    k = torch.randn(n, hk, d, device="cuda", dtype=torch.float16)
    v = torch.randn(n, hk, d, device="cuda", dtype=torch.float16)
    cu_seqlens = torch.tensor([0, n], device="cuda", dtype=torch.int32)
    topk_idx = torch.zeros(hk, n, topk, device="cuda", dtype=torch.int32)

    out = FSA_topk_sparse_attention(q, k, v, topk_idx, block_size, cu_seqlens)
    ref = topk_sparse_attention(q, k, v, topk_idx, block_size, cu_seqlens)
    torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)

    # The previous reduce grid left trailing rows entirely unwritten (zero).
    assert out[-1].abs().max() > 0
