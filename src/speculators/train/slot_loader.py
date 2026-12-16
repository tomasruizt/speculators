"""DataLoader that packs hidden states straight into pinned shared-memory slots.

With the stock ``DataLoader(pin_memory=True)``, every packed batch is copied three
times on the CPU after packing: the worker allocates and zero-fills a fresh buffer,
torch moves that buffer into a new shared-memory segment to send it to the main
process, and one pin-memory thread in the main process copies it into page-locked
memory. For DFlash-style batches (~3 GiB of hidden states per step) that thread
caps the loader at about one batch per second, independent of the worker count.

Here the main process allocates a few shared-memory slots once and page-locks them
(``cudaHostRegister``). Workers pack the hidden-state tensors directly into a free
slot and send back only its index, and a slot returns to the pool once its copy to
the device has finished.
"""

from __future__ import annotations

import logging
import multiprocessing as mp
import queue
import threading
import weakref
from typing import TYPE_CHECKING, Any

import torch
from torch.utils.data import DataLoader, Sampler

if TYPE_CHECKING:
    from collections.abc import Iterator

    from speculators.train.data import BatchType, SpeculatorsDataset

logger = logging.getLogger(__name__)

SLOT_KEY = "slot_index"


class _PositionedIndices(list):
    """A batch's sample indices, tagged with the batch's position in the epoch."""

    position: int | None = None


class PositionedBatchSampler(Sampler):
    """Tag each batch with its position so workers can take slots in order.

    ``MultipackDistributedBatchSamplerV2`` yields plain index arrays. The slot
    loader needs the position to grant slots in sampler order; a list subclass is
    still a valid batch for ``DataLoader`` and reaches ``Dataset.__getitems__``
    unchanged. The fast-skip attributes are delegated so mid-epoch resume still
    slices the underlying sampler.
    """

    def __init__(self, base: Sampler):
        self.base = base

    def __iter__(self):
        for position, indices in enumerate(self.base):
            batch = _PositionedIndices(indices)
            batch.position = position
            yield batch

    def __len__(self) -> int:
        return len(self.base)

    def set_epoch(self, epoch: int) -> None:
        self.base.set_epoch(epoch)

    def _generate_batches(self, epoch: int):
        return self.base._generate_batches(epoch)  # type: ignore[attr-defined]  # noqa: SLF001

    @property
    def _cached_generated_batches(self):
        return self.base._cached_generated_batches  # type: ignore[attr-defined]  # noqa: SLF001

    @_cached_generated_batches.setter
    def _cached_generated_batches(self, value) -> None:
        self.base._cached_generated_batches = value  # type: ignore[attr-defined]  # noqa: SLF001


class SlotPool:
    """Shared-memory buffers for the per-batch hidden-state tensors.

    Created in the main process before the DataLoader workers start. Workers receive
    it with the dataset, take a free slot with :meth:`acquire`, and write into
    :meth:`buffers`. The main process returns slots with :meth:`release`.
    """

    def __init__(
        self, num_slots: int, shapes: dict[str, tuple[int, ...]], dtype: torch.dtype
    ):
        self.buffers_by_slot = [
            {key: _pinned_shared(shape, dtype) for key, shape in shapes.items()}
            for _ in range(num_slots)
        ]
        # Unpin before the memory is freed. Otherwise the driver keeps the range
        # pinned, and later memory at the same addresses fails to copy.
        tensors = [t for buffers in self.buffers_by_slot for t in buffers.values()]
        pinned = [t.data_ptr() for t in tensors if t.is_pinned()]
        weakref.finalize(self, _unpin, pinned).atexit = False
        ctx = mp.get_context("spawn")
        self.free: mp.Queue = ctx.Queue()
        for slot in range(num_slots):
            self.free.put(slot)
        # Batch i may only take a slot after batch i-1 has taken one. That keeps
        # `in_order=True` from deadlocking when a later batch's worker reaches
        # the pool first: the later batch waits instead of taking the last slot.
        self._next_position = ctx.Value("q", 0)
        self._position_condition = ctx.Condition()

    def acquire(
        self, position: int | None = None, *, needed: bool = True
    ) -> int | None:
        """Take a slot, allowing earlier positions to take one first.

        ``needed=False`` advances the order for a batch without valid samples,
        which needs no buffer but must not stall the batches after it.
        """
        if position is None:
            return self.free.get() if needed else None
        with self._position_condition:
            while position != self._next_position.value:
                self._position_condition.wait()
            slot = self.free.get() if needed else None
            self._next_position.value += 1
            self._position_condition.notify_all()
            return slot

    def reset_order(self) -> None:
        """Start a new acquisition order for the next epoch."""
        with self._position_condition:
            self._next_position.value = 0
            self._position_condition.notify_all()

    def release(self, slot: int) -> None:
        self.free.put(slot)

    def buffers(self, slot: int) -> dict[str, torch.Tensor]:
        return self.buffers_by_slot[slot]


class SlotDataLoader(DataLoader):
    """DataLoader for a dataset that packs into a SlotPool, same batch layout.

    With a :class:`PositionedBatchSampler`, workers take slots in sampler order
    and ``in_order=True`` yields the batches in that order too, so a mid-epoch
    resume replays and skips the same batches. Without positions the batches are
    yielded in completion order (the pre-existing behavior).

    A batch's hidden states live in its slot, which is reused once the consumer
    asks for the next batch: copy them to the device before that, and don't read
    the CPU tensors afterwards.
    """

    def __init__(
        self, dataset: SpeculatorsDataset, *, in_order: bool = False, **loader_kwargs
    ):
        super().__init__(dataset, pin_memory=False, in_order=in_order, **loader_kwargs)
        if dataset.slot_pool is None:
            raise ValueError("SlotDataLoader needs a dataset with a slot_pool")
        self.pool = dataset.slot_pool
        self._copied: queue.Queue = queue.Queue()
        # The thread must not reference the loader, so a dropped loader is freed.
        args = (self._copied, self.pool)
        threading.Thread(target=_release_copied, args=args, daemon=True).start()
        weakref.finalize(self, self._copied.put, None)

    def __iter__(self) -> Iterator[BatchType]:  # type: ignore[override]
        self._release_in_flight()
        self.pool.reset_order()
        try:
            for batch in super().__iter__():
                item = batch.pop(SLOT_KEY, None)
                if item is None:  # e.g. an empty placeholder batch, nothing to release
                    yield batch
                    continue
                slot, written = item
                buffers = self.pool.buffers(slot)
                try:
                    yield {**batch, **{k: buffers[k].unsqueeze(0) for k in written}}
                finally:
                    # The consumer asks for the next batch (or drops the iterator) only
                    # after queueing this batch's copy to the device, so an event
                    # recorded now completes once the slot is no longer read.
                    self._copied.put((_record_event(), slot))
        finally:
            # ``islice``/``--max-steps``/Ctrl-C may stop an epoch without asking
            # for the next batch. Drain prefetched batches here so their slots
            # return before DataLoader shuts down its blocked workers.
            self._release_in_flight()

    def _release_in_flight(self) -> None:
        """Release the slots of the batches the previous epoch left in flight.

        A consumer that stops early (e.g. ``islice``) leaves batches in flight, and
        persistent workers drop those when the next epoch starts, so their slots
        would never return to the pool. Only these batches are read, no new ones
        are requested.
        """
        it: Any = self._iterator  # torch's _MultiProcessingDataLoaderIter
        if it is None:
            return
        while it._tasks_outstanding > 0:  # noqa: SLF001
            _, batch = it._get_data()  # noqa: SLF001
            it._tasks_outstanding -= 1  # noqa: SLF001
            if isinstance(batch, dict) and SLOT_KEY in batch:
                self.pool.release(batch[SLOT_KEY][0])


def _release_copied(copied: queue.Queue, pool: SlotPool) -> None:
    """Return each slot to the pool once its copy to the device has finished."""
    while (item := copied.get()) is not None:
        event, slot = item
        if event is not None:
            event.synchronize()
        pool.release(slot)


def _record_event() -> torch.cuda.Event | None:
    if not torch.cuda.is_available():
        return None
    event = torch.cuda.Event()
    event.record()
    return event


def _pinned_shared(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    """Shared-memory tensor, page-locked in this process when CUDA is available."""
    tensor = torch.empty(shape, dtype=dtype).share_memory_()
    if torch.cuda.is_available():
        nbytes = tensor.numel() * tensor.element_size()
        err = torch.cuda.cudart().cudaHostRegister(tensor.data_ptr(), nbytes, 0)
        if int(err) != 0:
            logger.warning("cudaHostRegister failed (%s), slot stays pageable", err)
    return tensor


def _unpin(ptrs: list[int]) -> None:
    for ptr in ptrs:
        torch.cuda.cudart().cudaHostUnregister(ptr)
