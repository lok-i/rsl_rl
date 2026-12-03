# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""A requested rank the layer cannot honor falls back to full-rank at scale ``alpha``: it must warn."""

from __future__ import annotations

import warnings

import pytest

from rsl_rl.modules.mlp_with_adapter import Adapter


def test_rank_at_or_above_width_warns_and_is_full_rank() -> None:
    """Rank 28 on a 21-wide input (the Dodge trap): warned, full-rank, scale ``alpha``."""
    with pytest.warns(UserWarning, match="full-rank delta"):
        a = Adapter(21, 2048, rank=28, alpha=1.75)
    assert not a.low_rank and a.scale == pytest.approx(1.75)


@pytest.mark.parametrize("rank", [-1, 0, 16])
def test_full_by_choice_or_low_rank_is_silent(rank: int) -> None:
    """Full-rank by choice (``rank <= 0``) and honored low ranks stay silent."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        a = Adapter(21, 2048, rank=rank, alpha=1.0)
    assert a.low_rank == (rank == 16)
