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

from native_sparse_attention.ops.triton.topk_sparse_attention_decode import (
    topk_sparse_attention_decode,
    torch_topk_sparse_attention_decode,
)


@pytest.mark.parametrize("block_size", [32, 48, 64, 96])
@pytest.mark.parametrize("seqlens", [[200], [65, 200]])
def test_topk_sparse_attention_decode_logical_block_size(block_size, seqlens):
    torch.manual_seed(0)
    batch, num_q_heads, num_kv_heads, head_dim = len(seqlens), 2, 1, 64
    kv_len = max(seqlens)
    q = torch.randn(
        batch, num_q_heads, head_dim, dtype=torch.float16, device="cuda"
    )
    k = torch.randn(
        batch, kv_len, num_kv_heads, head_dim, dtype=torch.float16, device="cuda"
    )
    v = torch.randn_like(k)
    lengths = torch.tensor(seqlens, dtype=torch.int32, device="cuda")
    indices = torch.tensor(
        [[[0, (length - 1) // block_size] for length in seqlens]],
        dtype=torch.int32,
        device="cuda",
    )

    out = topk_sparse_attention_decode(
        q, k, v, indices, block_size, lengths, head_dim**-0.5
    )
    ref = torch_topk_sparse_attention_decode(
        q, k, v, indices, block_size, lengths, head_dim**-0.5
    )
    torch.testing.assert_close(out, ref, atol=2e-3, rtol=2e-3)
