"""SuffixHiddenStatesConnector saves from the block holding ``dump_from``."""

from types import SimpleNamespace

import pytest

pytest.importorskip("vllm")

from hs_connectors.suffix_hidden_states_connector import (
    SuffixHiddenStatesConnector,
)


def _connector(block_size=4):
    # the parent's request_finished state, without a vLLM server around it
    connector = SuffixHiddenStatesConnector.__new__(SuffixHiddenStatesConnector)
    connector._block_size = block_size
    connector._request_filenames = {"r": "/tmp/r.safetensors"}
    connector._pending_saves = {}
    return connector


@pytest.mark.parametrize(
    ("dump_from", "first_block", "first_token"),
    [(None, 0, 0), (0, 0, 0), (3, 0, 0), (4, 1, 4), (9, 2, 8), (10, 2, 8), (99, 2, 8)],
)
def test_saves_from_the_block_holding_dump_from(dump_from, first_block, first_token):
    connector = _connector()
    params = {} if dump_from is None else {"dump_from": dump_from}
    request = SimpleNamespace(
        request_id="r", kv_transfer_params=params, prompt_token_ids=list(range(10))
    )
    delay, out = connector.request_finished(request, [7, 8, 9])
    assert delay
    assert out == {"hidden_states_path": "/tmp/r.safetensors"}
    pending = connector._pending_saves["r"]
    assert pending.block_ids == [7, 8, 9][first_block:]
    assert pending.token_ids.tolist() == list(range(first_token, 10))


def test_batch_dump_rows_are_consecutive_within_a_step():
    connector = _connector()
    connector._request_filenames = {
        "a": "/tmp/a.safetensors",
        "b": "/tmp/b.safetensors",
    }
    out = []
    for req_id, dump_from in (("a", 4), ("b", 9)):
        params = {"dump_from": dump_from, "batch_dump": True}
        request = SimpleNamespace(
            request_id=req_id,
            kv_transfer_params=params,
            prompt_token_ids=list(range(10)),
        )
        out.append(connector.request_finished(request, [7, 8, 9])[1])
    assert [o["hidden_states_rows"] for o in out] == [[0, 6], [6, 8]]
