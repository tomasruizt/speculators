"""Suffix-saving sibling of vLLM's ``ExampleHiddenStatesConnector``.

A request may set ``kv_transfer_params["dump_from"]``: hidden states are then
saved only from the block holding that token on, instead of for the whole
sequence. Requests that extend a prefix the client already has (served by the
prefix cache, its features extracted earlier) thus save only their new rows,
e.g. the rejected-draft branches of DNeo rejection-memory training. The dump
starts at most ``block_size - 1`` tokens early and always ends at the prompt's
end, so clients take its tail. Requests without ``dump_from`` are saved whole,
as by the parent.

A request may also set ``kv_transfer_params["batch_dump"]``: the rows of all
such requests finishing in the same engine step are then written by one gather,
one host copy and one file, hard-linked to each request's own path (each client
unlinks its own). The response's ``hidden_states_rows`` ``[start, end]`` locates
the request's rows in it. Per-request files cost more than the forward pass for
many short requests (hundreds of branches per training step).

Loaded out-of-tree via ``kv_connector_module_path``; must be used with the
``extract_hidden_states`` speculative method.
"""

from __future__ import annotations

import os
from functools import partial
from typing import Any

import torch
from safetensors.torch import save_file
from vllm.distributed.kv_transfer.kv_connector.v1 import (
    example_hidden_states_connector as _eh_mod,
)


class SuffixHiddenStatesConnector(_eh_mod.ExampleHiddenStatesConnector):
    def request_finished(
        self, request: Any, block_ids: list[int]
    ) -> tuple[bool, dict[str, Any] | None]:
        delay, params = super().request_finished(request, block_ids)
        kv_params = request.kv_transfer_params or {}
        start = int(kv_params.get("dump_from", 0))
        pending = getattr(self, "_pending_saves", {}).get(request.request_id)
        block_size = getattr(self, "_block_size", None)
        if start > 0 and pending is not None and block_size:
            skip = min(start, pending.token_ids.shape[0]) // block_size
            pending.block_ids = pending.block_ids[skip:]
            pending.token_ids = pending.token_ids[skip * block_size :]
        if kv_params.get("batch_dump") and pending is not None and params is not None:
            batch = self.__dict__.setdefault("_batch", [])
            rows = sum(n for _, n in batch)
            batch.append((request.request_id, pending.token_ids.shape[0]))
            params["hidden_states_rows"] = [rows, rows + batch[-1][1]]
        return delay, params

    def build_connector_meta(self, scheduler_output):
        # The pending saves flushed here are exactly those finished since the
        # last flush: the batch the rows above count in.
        meta = super().build_connector_meta(scheduler_output)
        meta.batched = [req_id for req_id, _ in self.__dict__.pop("_batch", [])]
        return meta

    def get_finished(self, finished_req_ids: set[str]):
        meta = self._get_connector_metadata() if self.has_connector_metadata() else None
        batched = set(getattr(meta, "batched", ()))
        if batched:
            pending = meta.pending_saves
            self._submit_batched_write([p for p in pending if p.req_id in batched])
            meta.pending_saves = [p for p in pending if p.req_id not in batched]
        return super().get_finished(finished_req_ids)

    def _submit_batched_write(self, pendings: list) -> None:
        """One gather, host copy and file for ``pendings`` (in row order)."""
        if not self._is_tp_rank_zero:
            return
        assert self._kv_cache is not None
        slots = torch.cat([_slots(p, self._block_size) for p in pendings])
        copy_stream = self._get_copy_stream()
        ready = torch.cuda.Event()
        ready.record()
        copy_stream.wait_event(ready)
        with torch.cuda.stream(copy_stream):
            with _eh_mod.gpu_sync_allowed():  # the host slots, as the parent
                slots_gpu = slots.to(self._kv_cache.device, non_blocking=True)
            hidden = _eh_mod.extract_from_kv_cache(
                self._kv_cache, slots_gpu, len(slots)
            )
            pinned = torch.empty_like(hidden, device="cpu", pin_memory=True)
            pinned.copy_(hidden, non_blocking=True)
        copy_done = torch.cuda.Event()
        copy_done.record(copy_stream)
        tensors = {
            "hidden_states": pinned,
            "token_ids": torch.cat([p.token_ids for p in pendings]),
        }
        filenames = [p.filename for p in pendings]
        lock_fds = [self._lock_fds.pop(p.req_id, None) for p in pendings]
        os.makedirs(os.path.dirname(filenames[0]), exist_ok=True)
        future = self._executor.submit(
            _write_linked, tensors, copy_done, filenames, lock_fds
        )
        for p in pendings:
            self._req_copy_events[p.req_id] = copy_done
            self._req_futures[p.req_id] = future
            future.add_done_callback(partial(self._on_write_done, p.req_id))


def _slots(pending, block_size: int) -> torch.Tensor:
    """KV-cache slots of a pending save's rows."""
    blocks = torch.tensor(pending.block_ids, dtype=torch.long)
    offsets = torch.arange(block_size, dtype=torch.long)
    slots = (blocks[:, None] * block_size + offsets).flatten()
    return slots[: pending.token_ids.shape[0]]


def _write_linked(tensors, event, filenames: list[str], lock_fds: list) -> None:
    """Thread worker: write once, hard-link it to every request's path, then
    release the requests' locks."""
    tmp = filenames[0] + ".batch"
    try:
        event.synchronize()
        save_file(tensors, tmp)
        for name in filenames:
            os.link(tmp, name)
        os.unlink(tmp)
    finally:
        for fd in lock_fds:
            if fd is not None:
                os.close(fd)  # releases LOCK_EX
