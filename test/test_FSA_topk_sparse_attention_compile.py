import pytest
import torch

from fsa.ops.FSA_topk_sparse_attention import FSA_topk_sparse_attention


def test_topk_sparse_attention_compiles_for_small_varlen():
    """Regression: lse_ptrs was a one-element tuple, so reduce_kernel failed to compile."""
    torch.manual_seed(0)
    n, h, hk, d, block_size, topk = 4, 1, 1, 128, 64, 1
    q = torch.randn(n, h, d, device="cuda", dtype=torch.float16)
    k = torch.randn(n, hk, d, device="cuda", dtype=torch.float16)
    v = torch.randn(n, hk, d, device="cuda", dtype=torch.float16)
    cu_seqlens = torch.tensor([0, n], device="cuda", dtype=torch.int32)
    topk_idx = torch.zeros(hk, n, topk, device="cuda", dtype=torch.int32)

    out = FSA_topk_sparse_attention(q, k, v, topk_idx, block_size, cu_seqlens)
    assert out.shape == q.shape
    assert out.dtype == q.dtype
    assert torch.isfinite(out).all()
