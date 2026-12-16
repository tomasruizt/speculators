"""Unit tests for the DataLoader that packs into pinned shared-memory slots."""

import gc
import threading
import time
import weakref
from collections.abc import Callable
from itertools import islice
from pathlib import Path
from unittest.mock import Mock

import datasets
import pytest
import torch

from speculators.models.mtp.data import shift_batch_mtp
from speculators.train import data
from speculators.train.data import ArrowDataset, SpeculatorsDataset
from speculators.train.dataloader import identity_fn, new_slot_pool
from speculators.train.hidden_states_source import OfflineHiddenStatesSource
from speculators.train.slot_loader import (
    PositionedBatchSampler,
    SlotDataLoader,
    SlotPool,
)

SOME_SHAPE = (8, 4)


def test_slot_pool_hands_out_each_slot_once():
    pool = SlotPool(num_slots=2, shapes={"my-tensor": SOME_SHAPE}, dtype=torch.bfloat16)

    first = pool.acquire()
    second = pool.acquire()
    assert {first, second} == {0, 1}
    assert pool.buffers(first)["my-tensor"].is_shared()

    pool.release(first)
    assert pool.acquire() == first


def test_slots_return_when_epochs_stop_early(tmp_path: Path):
    """Batches left in flight by a consumer that stops early keep no slot."""
    loader = _slot_loader(tmp_path, num_records=8)
    for _ in range(3):
        assert len(list(islice(loader, 2))) == 2


def test_next_epoch_reads_only_batches_in_flight(tmp_path: Path):
    """Releasing the slots of an early-stopped epoch loads no further batches."""
    loader = _slot_loader(tmp_path, num_records=64)
    assert len(list(islice(loader, 2))) == 2
    num_requested = loader._iterator._send_idx  # type: ignore[union-attr]
    loader._release_in_flight()
    assert loader._iterator._send_idx == num_requested  # type: ignore[union-attr]


def test_iterator_close_drains_in_flight_without_waiting_for_next_epoch(
    tmp_path: Path,
):
    """Closing an iterator releases prefetched slots before worker shutdown."""
    loader = _slot_loader(tmp_path, num_records=64)
    it = iter(loader)
    next(it)
    it.close()  # type: ignore[attr-defined]
    assert loader._iterator._tasks_outstanding == 0  # type: ignore[union-attr]
    # A fresh epoch must not deadlock on slots left behind by the closed one.
    assert len(list(islice(loader, 2))) == 2


def test_dropped_loader_is_freed(tmp_path: Path):
    loader = _slot_loader(tmp_path, num_records=8)
    assert len(list(islice(loader, 2))) == 2
    ref = weakref.ref(loader)
    del loader
    gc.collect()
    assert ref() is None


@pytest.mark.parametrize("failing_step", ["_pad_samples", "_add_document_ids"])
def test_failed_packing_returns_its_slot(tmp_path: Path, monkeypatch, failing_step):
    pool = SlotPool(
        num_slots=1, shapes={"hidden_states": SOME_SHAPE}, dtype=torch.bfloat16
    )
    dataset = _speculators_dataset(tmp_path, num_records=1, slot_pool=pool)
    monkeypatch.setattr(data, failing_step, Mock(side_effect=RuntimeError("boom")))
    with pytest.raises(RuntimeError, match="boom"):
        dataset.__getitems__([0])
    assert pool.free.get(timeout=5) == 0


def test_batches_carry_only_the_buffers_written(tmp_path: Path):
    loader = _slot_loader(tmp_path, num_records=2, preprocess=shift_batch_mtp)
    batch = next(iter(loader))
    assert batch["hidden_states"].shape == (1, *SOME_SHAPE)
    assert "verifier_last_hidden_states" not in batch


def _slot_loader(
    tmp_path: Path, num_records: int, preprocess: Callable | None = None
) -> SlotDataLoader:
    """Loader with 1 worker that has up to 2 batches in flight, and 2 slots."""
    max_len, hidden_size = SOME_SHAPE
    pool = new_slot_pool(
        num_slots=2,
        num_workers=1,
        max_len=max_len,
        hidden_size=hidden_size,
        num_target_layers=1,
        dtype=torch.bfloat16,
    )
    assert pool is not None
    dataset = _speculators_dataset(tmp_path, num_records, pool, preprocess)
    return SlotDataLoader(
        dataset,
        batch_size=1,
        collate_fn=identity_fn,
        num_workers=1,
        prefetch_factor=2,
        persistent_workers=True,
        timeout=60,  # a leaked pool blocks the worker, fail instead of hanging
    )


def _speculators_dataset(
    tmp_path: Path,
    num_records: int,
    slot_pool: SlotPool,
    preprocess: Callable | None = None,
) -> SpeculatorsDataset:
    """Records of 3 tokens, with hidden states of 1 target layer from a cache."""
    records = datasets.Dataset.from_dict(
        {
            "input_ids": [[1, 2, 3]] * num_records,
            "loss_mask": [[1, 1, 1]] * num_records,
            "seq_len": [3] * num_records,
        }
    )
    records.save_to_disk(str(tmp_path / "data"))
    arrow = ArrowDataset(datapath=str(tmp_path / "data"))
    arrow.data.set_format(type="torch")
    source = OfflineHiddenStatesSource(transfer=_Cache(), on_missing="raise")  # type: ignore[arg-type]
    return SpeculatorsDataset(
        max_len=SOME_SHAPE[0],
        records=arrow,
        hidden_states=source,
        hidden_size=SOME_SHAPE[1],
        num_target_layers=1,
        slot_pool=slot_pool,
        preprocess=preprocess,
    )


class _Cache:
    """Hidden-states transfer whose cache holds every sample."""

    def get_cached(self, file_index: int) -> dict[str, torch.Tensor]:
        return {
            "hidden_states": torch.ones(3, 2, SOME_SHAPE[1], dtype=torch.bfloat16),
            "token_ids": torch.tensor([1, 2, 3]),
        }


# --- ordered acquisition (#1544) ---


class _ListBatchSampler:
    def __init__(self, batches):
        self._batches = batches

    def __iter__(self):
        return iter(self._batches)

    def __len__(self):
        return len(self._batches)


def test_positioned_sampler_tags_each_batch():
    batches = list(PositionedBatchSampler(_ListBatchSampler([[0], [1], [2]])))
    assert [batch.position for batch in batches] == [0, 1, 2]
    assert all(isinstance(batch, list) for batch in batches)


def test_ordered_acquire_grants_slots_in_position_order():
    pool = SlotPool(num_slots=2, shapes={"my-tensor": SOME_SHAPE}, dtype=torch.bfloat16)
    order: list[int] = []
    guard = threading.Lock()

    def take(position: int) -> None:
        slot = pool.acquire(position)
        with guard:
            order.append(position)
        time.sleep(0.02)
        pool.release(slot)

    # Start the later positions first: they must wait for 0 and 1.
    threads = [
        threading.Thread(target=take, args=(position,)) for position in (2, 1, 0)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
        assert not thread.is_alive(), "ordered acquire deadlocked"

    assert order == [0, 1, 2]


def test_ordered_acquire_empty_batch_advances():
    pool = SlotPool(num_slots=1, shapes={"my-tensor": SOME_SHAPE}, dtype=torch.bfloat16)
    assert pool.acquire(0, needed=False) is None

    result: list[int | None] = []
    thread = threading.Thread(target=lambda: result.append(pool.acquire(1)))
    thread.start()
    thread.join(timeout=5)
    assert not thread.is_alive(), "an empty batch did not advance the slot order"
    assert result == [0]
    pool.release(result[0])


def test_reset_order_starts_next_epoch():
    pool = SlotPool(num_slots=1, shapes={"my-tensor": SOME_SHAPE}, dtype=torch.bfloat16)
    slot = pool.acquire(0)
    pool.release(slot)

    pool.reset_order()

    next_slot = pool.acquire(0)
    assert next_slot == slot
    pool.release(next_slot)


def test_in_order_loader_yields_all_batches(tmp_path: Path):
    """With ordered slots, ``in_order=True`` must not deadlock on a slow batch."""
    pool = new_slot_pool(
        num_slots=2,
        num_workers=1,
        max_len=SOME_SHAPE[0],
        hidden_size=SOME_SHAPE[1],
        num_target_layers=1,
        dtype=torch.bfloat16,
    )
    assert pool is not None
    dataset = _speculators_dataset(tmp_path, num_records=6, slot_pool=pool)
    sampler = PositionedBatchSampler(_ListBatchSampler([[i] for i in range(6)]))
    loader = SlotDataLoader(
        dataset,
        batch_sampler=sampler,
        collate_fn=identity_fn,
        num_workers=1,
        prefetch_factor=2,
        persistent_workers=True,
        in_order=True,
        timeout=60,
    )

    assert len(list(loader)) == 6
