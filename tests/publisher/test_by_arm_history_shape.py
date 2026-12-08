"""The `--by-arm` history loaders on a history file of the wrong shape."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.publisher.late.cli import (
    _load_product_map,
    _load_time_arm_map,
    _load_variant_map,
)

pytestmark = [pytest.mark.unit, pytest.mark.req("REQ-PUB-171", "REQ-PUB-173")]

SCHEDULE = [{"post_id": "p1", "product_id": "B0TEST1", "time_arm": "early"}]


def _write(tmp_path: Path, history: object) -> None:
    state = tmp_path / "state"
    state.mkdir(parents=True, exist_ok=True)
    (state / "publish_history.json").write_text(json.dumps(history))
    (state / "schedule.json").write_text(json.dumps({"entries": SCHEDULE}))


@pytest.mark.parametrize("history", [[], [{"post_id": "p1"}], "text", 3, None])
def test_a_history_that_is_no_mapping_reads_as_empty(tmp_path, history):
    """A list, text, number or null at the top level stops no loader."""
    _write(tmp_path, history)
    assert _load_variant_map(tmp_path) == {}
    assert _load_time_arm_map(tmp_path) == {"p1": "early"}
    assert _load_product_map(tmp_path) == {"p1": "B0TEST1"}


def _row(post_id: object, product_id: object = "B0TEST0") -> dict:
    return {
        "post_id": post_id,
        "product_id": product_id,
        "platform": "youtube",
        "time_arm": "late",
        "first_comment_variant": "question",
    }


@pytest.mark.parametrize("bad", [_row(["p0"]), _row({"a": 1}), _row(7), "text", None])
def test_a_bad_row_is_skipped_and_the_rows_around_it_are_kept(tmp_path, bad):
    """One hand-edited row costs that row only, in every loader."""
    posts = {"a": _row("g1", "B0TEST2"), "b": bad, "c": _row("g2", "B0TEST3")}
    _write(tmp_path, {"posts": posts})
    assert _load_variant_map(tmp_path) == {
        ("g1", "youtube"): "question",
        ("g2", "youtube"): "question",
    }
    assert _load_time_arm_map(tmp_path) == {"g1": "late", "g2": "late", "p1": "early"}
    assert _load_product_map(tmp_path) == {
        "g1": "B0TEST2",
        "g2": "B0TEST3",
        "p1": "B0TEST1",
    }


def test_a_product_id_that_is_not_text_falls_back_to_the_post_id(tmp_path):
    """A list product id would fail the readout's lookup by product."""
    _write(tmp_path, {"posts": {"a": _row("g1", ["B0TEST2"])}})
    assert _load_product_map(tmp_path) == {"g1": "g1", "p1": "B0TEST1"}


def test_a_bad_schedule_entry_is_skipped_and_the_next_one_is_kept(tmp_path):
    _write(tmp_path, {"posts": {}})
    entries = [{"post_id": ["x"], "product_id": "B0TEST4"}, "text", *SCHEDULE]
    entries.append({"post_id": "p2", "product_id": ["B0TEST5"]})
    (tmp_path / "state" / "schedule.json").write_text(json.dumps({"entries": entries}))
    assert _load_product_map(tmp_path) == {"p1": "B0TEST1"}
    assert _load_time_arm_map(tmp_path) == {"p1": "early"}
