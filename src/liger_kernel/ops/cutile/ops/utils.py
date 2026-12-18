# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: MIT

import cuda.tile as ct

from liger_kernel.ops._host_utils import _next_power_of_2 as _next_power_of_2

ConstBool = ct.Constant[bool]
ConstInt = ct.Constant[int]

LOG2E = 1.4426950408889634


def _select_cross_entropy_block_size(vocab_size: int) -> int:
    return min(4096, _next_power_of_2(vocab_size))


@ct.kernel(occupancy=1)
def element_mul_kernel(
    x,  # (n_rows, n_cols) updated in-place
    grad_output,  # 0-D tensor
    n_cols,
    BLOCK_SIZE: ConstInt,
    CHECK_BOUNDS: ConstBool,
):
    """
    Multiply each row of ``x`` by the scalar loss gradient in-place.

    ``grad_output`` must be a 0-D tensor (typical for scalar loss.backward()).
    Mirrors ``liger_kernel.ops.utils.element_mul_kernel``.
    """
    row_idx = ct.bid(0)
    grad = ct.astype(ct.gather(grad_output, (), check_bounds=False), ct.float32)

    num_chunks = (n_cols + BLOCK_SIZE - 1) // BLOCK_SIZE
    for ci in range(num_chunks):
        col_idx = ct.add(ct.arange(BLOCK_SIZE, dtype=ct.int32), ci * BLOCK_SIZE)
        x_tile = ct.astype(
            ct.gather(x, (row_idx, col_idx), check_bounds=CHECK_BOUNDS, padding_value=0.0),
            ct.float32,
        )
        x_tile = x_tile * grad
        ct.scatter(x, (row_idx, col_idx), ct.astype(x_tile, x.dtype), check_bounds=CHECK_BOUNDS)
