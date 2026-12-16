# Copyright 2025 Xunhao Lai & Jianqiao Lu.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import pytest
import torch

from native_sparse_attention.ops.triton.flash_attention_decode import (
    flash_attention_decode,
    torch_attention_decode,
)
from native_sparse_attention.ops.triton.topk_sparse_attention_decode import (
    topk_sparse_attention_decode,
    torch_topk_sparse_attention_decode,
)


def _inputs():
    torch.manual_seed(0)
    batch, heads, kv_heads, head_dim, max_len = 2, 4, 2, 64, 128
    q = torch.randn(batch, heads, head_dim, device="cuda", dtype=torch.float16)
    k = torch.randn(batch, max_len, kv_heads, head_dim, device="cuda", dtype=torch.float16)
    v = torch.randn_like(k)
    seqlens = torch.tensor([0, 64], device="cuda", dtype=torch.int32)
    return q, k, v, seqlens


@pytest.mark.parametrize("klass", ["flash", "topk"])
def test_decode_zero_length_sequence_returns_zeros(klass):
    q, k, v, seqlens = _inputs()
    topk_idx = torch.full((2, 2, 4), -1, device="cuda", dtype=torch.int32)
    topk_idx[:, 1, :2] = torch.tensor([0, 1], device="cuda", dtype=torch.int32)
    if klass == "flash":
        out = flash_attention_decode(q, k, v, seqlens)
        ref = torch_attention_decode(q, k, v, seqlens)
    else:
        out = topk_sparse_attention_decode(q, k, v, topk_idx, 32, seqlens)
        ref = torch_topk_sparse_attention_decode(q, k, v, topk_idx, 32, seqlens)
    assert torch.count_nonzero(out[0]) == 0
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out.float(), ref.float(), atol=2e-3, rtol=2e-3)


def test_topk_decode_all_padding_indices_returns_zeros():
    q, k, v, _ = _inputs()
    seqlens = torch.full((2,), 64, device="cuda", dtype=torch.int32)
    topk_idx = torch.full((2, 2, 4), -1, device="cuda", dtype=torch.int32)
    out = topk_sparse_attention_decode(q, k, v, topk_idx, 32, seqlens)
    ref = torch_topk_sparse_attention_decode(q, k, v, topk_idx, 32, seqlens)
    assert torch.count_nonzero(out) == 0
    assert torch.count_nonzero(ref) == 0
