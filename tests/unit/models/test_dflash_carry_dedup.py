"""Unit tests for the carry's one-row-per-destination selection."""

import torch

from speculators.models.dflash.core import _first_row_per_dest


def test_first_row_per_dest_keeps_lowest_row():
    rows = torch.tensor([3, 5, 7, 9, 11])
    dest = torch.tensor([20, 17, 20, 17, 4])
    kept_rows, kept_dest = _first_row_per_dest(rows, dest)
    assert kept_dest.tolist() == [4, 17, 20]
    assert kept_rows.tolist() == [11, 5, 3]


def test_first_row_per_dest_without_duplicates_keeps_all():
    rows = torch.tensor([0, 1, 2])
    dest = torch.tensor([8, 2, 5])
    kept_rows, kept_dest = _first_row_per_dest(rows, dest)
    assert sorted(kept_rows.tolist()) == [0, 1, 2]
    assert dict(zip(kept_rows.tolist(), kept_dest.tolist(), strict=True)) == {
        0: 8,
        1: 2,
        2: 5,
    }
