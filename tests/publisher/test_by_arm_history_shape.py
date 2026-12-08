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


def test_an_unhashable_post_id_stops_no_loader(tmp_path):
    """A post id edited into a list is skipped, and the schedule still reads."""
    row = {"post_id": ["p0"], "product_id": "B0TEST0", "platform": "youtube"}
    _write(tmp_path, {"posts": {"B0TEST0:youtube": row}})
    assert _load_variant_map(tmp_path) == {}
    assert _load_time_arm_map(tmp_path) == {"p1": "early"}
    assert _load_product_map(tmp_path) == {"p1": "B0TEST1"}
