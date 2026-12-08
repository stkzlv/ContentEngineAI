"""A stored metrics file reads the same to the loader and to the write guard.

The guard that keeps `save_metrics` from overwriting a file it can't read has
to accept exactly what `load_metrics` accepts: a file the loader reads and the
guard rejects stops every later sweep from storing anything.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.publisher.analytics import (
    PostMetrics,
    load_metrics,
    metrics_path,
    save_metrics,
)

pytestmark = [pytest.mark.unit, pytest.mark.req("REQ-PUB-181")]


def _store(tmp_path: Path, content: str) -> Path:
    path = metrics_path(tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def test_a_file_with_an_unknown_key_can_be_written_again(tmp_path: Path):
    _store(
        tmp_path,
        json.dumps([{"post_id": "old", "views_total": 5, "a_future_column": 1}]),
    )

    save_metrics([PostMetrics(post_id="new", views_total=7)], tmp_path)

    stored = {m.post_id: m.views_total for m in load_metrics(tmp_path)}
    assert stored == {"old": 5, "new": 7}


@pytest.mark.parametrize(
    "content",
    ["{broken", '{"post_id": "p"}', '["p"]', '[{"views_total": 5}]'],
    ids=["not-json", "not-a-list", "row-not-a-record", "row-without-an-id"],
)
def test_a_file_that_holds_no_records_is_refused_and_reads_empty(
    tmp_path: Path, content: str
):
    path = _store(tmp_path, content)

    assert load_metrics(tmp_path) == []
    with pytest.raises(OSError, match="Refusing"):
        save_metrics([PostMetrics(post_id="new", views_total=7)], tmp_path)
    assert path.read_text(encoding="utf-8") == content
