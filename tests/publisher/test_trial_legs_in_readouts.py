"""Instagram trial reel legs in the analytics readouts (REQ-PUB-180)."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.publisher.analytics import (
    PostMetrics,
    _combine,
    first_comment_readout,
    load_metrics,
    posting_time_readout,
    readout_by_arm,
    save_metrics,
    trial_posts,
)
from src.publisher.late.cli import _load_trial_posts, cmd_analytics
from src.publisher.models import AnalyticsConfig, PublisherConfig
from src.publisher.product_registry import RegistryEntry, save_registry

pytestmark = [pytest.mark.unit, pytest.mark.req("REQ-PUB-180")]

NOTE = "Instagram trial reels left out of the Instagram figures"


def _post(post_id: str, instagram: int, youtube: int = 100, **kw) -> PostMetrics:
    return PostMetrics(
        post_id=post_id,
        published_at="2026-09-20T08:00:00",
        views_by_platform={
            "instagram": {"day_2": instagram, "day_7": instagram},
            "youtube": {"day_2": youtube, "day_7": youtube},
        },
        platform_metrics={"instagram": {"comments": 5, "views": instagram}},
        **kw,
    )


def _line(lines: list[str], prefix: str) -> str:
    return next(line.strip() for line in lines if line.strip().startswith(prefix))


def _history(tmp_path: Path, rows: dict) -> None:
    state = tmp_path / "state"
    state.mkdir(parents=True, exist_ok=True)
    (state / "publish_history.json").write_text(json.dumps({"posts": rows}))


class TestTheReachReadout:
    POSTS = [_post("a", 10), _post("b", 30), _post("t", 900)]
    ARMS = {"a": "product", "b": "product", "t": "product"}

    def _lines(self, platforms, trial=()):
        return readout_by_arm(
            self.POSTS,
            self.ARMS,
            since=None,
            platforms=platforms,
            breakout_multiple=2.0,
            trial=trial,
        )

    def test_a_trial_leg_is_left_out_of_the_instagram_line(self) -> None:
        lines = self._lines(["youtube"], trial={"t"})

        assert "product 20 (n=2)" in _line(lines, "instagram day 7 median")
        # The post still counts on the platform it was not a trial on.
        assert "product 100 (n=3)" in _line(lines, "youtube day 7 median")
        assert f"{NOTE}: 1 post(s)" in _line(lines, "Instagram trial")

    def test_with_no_trial_every_leg_counts_and_nothing_is_noted(self) -> None:
        lines = self._lines(["youtube"])

        assert "product 30 (n=3)" in _line(lines, "instagram day 7 median")
        assert NOTE not in "\n".join(lines)

    def test_a_gate_that_counts_instagram_leaves_the_post_out(self) -> None:
        lines = self._lines(["instagram", "youtube"], trial={"t"})

        assert "day 7 median 120 (n=2)" in _line(lines, "product [3 post(s)]")

    def test_the_pooled_median_and_the_breakouts_leave_the_post_out(self) -> None:
        line = _line(self._lines(["instagram", "youtube"], trial={"t"}), "breakouts")
        assert "pooled median 120 or more" in line and "product 0 of 2" in line

        line = _line(self._lines(["instagram", "youtube"]), "breakouts")
        assert "pooled median 130 or more" in line and "product 1 of 3" in line

    def test_the_note_counts_only_posts_the_section_placed(self) -> None:
        lines = readout_by_arm(
            self.POSTS,
            {"a": "product", "b": "product"},
            since=None,
            platforms=["youtube"],
            breakout_multiple=2.0,
            trial={"t"},
        )

        assert NOTE not in "\n".join(lines)

    def test_no_note_where_no_instagram_figure_is_shown(self) -> None:
        posts = [
            PostMetrics(
                post_id=name,
                published_at="2026-09-20T08:00:00",
                views_by_platform={"youtube": {"day_2": 5, "day_7": 5}},
            )
            for name in ("a", "t")
        ]
        lines = readout_by_arm(
            posts,
            {"a": "product", "t": "product"},
            since=None,
            platforms=["youtube"],
            breakout_multiple=2.0,
            trial={"t"},
        )

        assert NOTE not in "\n".join(lines)

    def test_a_trial_outside_the_window_is_not_noted(self) -> None:
        from datetime import datetime

        lines = readout_by_arm(
            self.POSTS,
            self.ARMS,
            since=datetime(2026, 10, 1),
            platforms=["youtube"],
            breakout_multiple=2.0,
            trial={"t"},
        )

        assert NOTE not in "\n".join(lines)


class TestThePostingTimeReadout:
    POSTS = [_post("e1", 10), _post("e2", 30), _post("l1", 50), _post("l2", 900)]
    ARMS = {"e1": "early", "e2": "early", "l1": "late", "l2": "late"}

    def _lines(self, platforms, trial=()):
        return posting_time_readout(
            self.POSTS,
            self.ARMS,
            arms=["early", "late"],
            since=None,
            platforms=platforms,
            min_posts=1,
            trial=trial,
        )

    def test_a_trial_leg_is_left_out_of_its_arms_instagram_median(self) -> None:
        lines = self._lines(["instagram", "youtube"], trial={"l2"})

        assert "late median 50 (n=1)" in _line(lines, "instagram day 7 views")
        assert "late median 100 (n=2)" in _line(lines, "youtube day 7 views")
        assert f"{NOTE}: 1 post(s)" in "\n".join(lines)

    def test_the_note_counts_only_posts_with_an_arm(self) -> None:
        lines = posting_time_readout(
            [*self.POSTS, _post("t", 900)],
            self.ARMS,
            arms=["early", "late"],
            since=None,
            platforms=["instagram"],
            min_posts=1,
            trial={"t"},
        )

        assert NOTE not in "\n".join(lines)

    def test_the_note_needs_instagram_among_the_platforms(self) -> None:
        assert NOTE not in "\n".join(self._lines(["youtube"], trial={"l2"}))
        assert "late median 475 (n=2)" in _line(
            self._lines(["instagram"]), "instagram day 7 views"
        )


class TestTheFirstCommentReadout:
    POSTS = [_post("q", 1000), _post("c", 1000), _post("t", 100)]
    LEGS = {
        ("q", "instagram"): "question",
        ("c", "instagram"): "claim",
        ("t", "instagram"): "claim",
    }

    def _lines(self, trial=()):
        return first_comment_readout(
            self.POSTS,
            self.LEGS,
            variants={"instagram": ["question", "claim"]},
            since=None,
            min_posts=1,
            trial=trial,
        )

    def test_a_trial_leg_is_left_out_of_its_variants_rate(self) -> None:
        lines = self._lines(trial={"t"})

        assert "claim 5 (n=1)" in _line(lines, "instagram comments per 1,000")
        assert f"{NOTE}: 1 post(s)" in "\n".join(lines)

    def test_the_note_counts_only_legs_that_carry_a_variant(self) -> None:
        lines = first_comment_readout(
            [*self.POSTS, _post("u", 100)],
            self.LEGS,
            variants={"instagram": ["question", "claim"]},
            since=None,
            min_posts=1,
            trial={"u"},
        )

        assert NOTE not in "\n".join(lines)

    def test_a_variant_only_trial_legs_carry_still_shows(self) -> None:
        lines = first_comment_readout(
            self.POSTS,
            {("q", "instagram"): "question", ("t", "instagram"): "extra"},
            variants={},
            since=None,
            min_posts=1,
            trial={"t"},
        )

        assert "extra n=0, question n=1" in _line(lines, "instagram comments")

    def test_with_no_trial_the_leg_is_pooled(self) -> None:
        lines = self._lines()

        assert "claim 9.09 (n=2)" in _line(lines, "instagram comments per 1,000")
        assert NOTE not in "\n".join(lines)

    def test_another_platforms_leg_of_a_trial_post_still_counts(self) -> None:
        post = PostMetrics(
            post_id="t",
            published_at="2026-09-20T08:00:00",
            platform_metrics={"youtube": {"comments": 2, "views": 1000}},
        )
        lines = first_comment_readout(
            [post],
            {("t", "youtube"): "question"},
            variants={"youtube": ["question"]},
            since=None,
            min_posts=1,
            trial={"t"},
        )

        assert "question n=1" in _line(lines, "youtube comments per 1,000")
        assert NOTE not in "\n".join(lines)


class TestTheMark:
    def test_the_history_marks_only_an_instagram_row_with_a_strategy(
        self, tmp_path: Path
    ) -> None:
        _history(
            tmp_path,
            {
                "B0TEST0001:instagram": {
                    "post_id": "t",
                    "platform": "instagram",
                    "trial_reel": "MANUAL",
                },
                "B0TEST0001:youtube": {"post_id": "t2", "platform": "youtube"},
                "B0TEST0002:instagram": {"post_id": "n", "platform": "instagram"},
                "B0TEST0003:youtube": {
                    "post_id": "y",
                    "platform": "youtube",
                    "trial_reel": "MANUAL",
                },
                "B0TEST0004:instagram": {
                    "post_id": "x",
                    "platform": "instagram",
                    "trial_reel": True,
                },
                "B0TEST0005:instagram": "not a row",
                "B0TEST0006:instagram": {
                    "post_id": ["z"],
                    "platform": "instagram",
                    "trial_reel": "MANUAL",
                },
            },
        )

        assert _load_trial_posts(tmp_path) == {"t"}

    @pytest.mark.parametrize("text", ["", "[]", '{"posts": []}', "{"])
    def test_a_missing_or_broken_history_marks_nothing(
        self, tmp_path: Path, text: str
    ) -> None:
        assert _load_trial_posts(tmp_path) == set()
        state = tmp_path / "state"
        state.mkdir(parents=True, exist_ok=True)
        (state / "publish_history.json").write_text(text)
        assert _load_trial_posts(tmp_path) == set()

    def test_the_stored_mark_outlives_the_history_row(self, tmp_path: Path) -> None:
        save_metrics([_post("t", 900, trial_reel=True), _post("a", 10)], tmp_path)
        # A later sweep finds no mark: the history row was overwritten.
        save_metrics([_post("t", 950)], tmp_path)

        stored = load_metrics(tmp_path)

        assert {m.post_id for m in stored if m.trial_reel} == {"t"}
        assert trial_posts(stored, set()) == {"t"}
        assert trial_posts(stored, {"h"}) == {"t", "h"}
        assert _combine(_post("a", 1), _post("a", 2, trial_reel=True)).trial_reel

    def test_a_sweep_marks_a_stored_post_it_did_not_measure(
        self, tmp_path: Path
    ) -> None:
        save_metrics([_post("old", 900), _post("a", 10)], tmp_path)

        save_metrics([_post("a", 12)], tmp_path, trial={"old", "unknown"})

        stored = {m.post_id: m.trial_reel for m in load_metrics(tmp_path)}
        assert stored == {"old": True, "a": False}

    @pytest.mark.parametrize("value", ["MANUAL", "true", 1])
    def test_a_hand_written_mark_that_is_not_true_is_replaced(
        self, tmp_path: Path, value: object
    ) -> None:
        save_metrics([_post("t", 900)], tmp_path)
        path = tmp_path / "state" / "post_metrics.json"
        rows = json.loads(path.read_text())
        rows[0]["trial_reel"] = value
        path.write_text(json.dumps(rows))
        assert trial_posts(load_metrics(tmp_path), set()) == frozenset()

        save_metrics([_post("t", 950, trial_reel=True)], tmp_path)

        assert trial_posts(load_metrics(tmp_path), set()) == {"t"}

    def test_a_row_stored_before_the_mark_reads_as_no_trial(
        self, tmp_path: Path
    ) -> None:
        save_metrics([_post("a", 10)], tmp_path)
        path = tmp_path / "state" / "post_metrics.json"
        rows = json.loads(path.read_text())
        for row in rows:
            del row["trial_reel"]
        path.write_text(json.dumps(rows))

        assert trial_posts(load_metrics(tmp_path), set()) == frozenset()


class TestTheCommand:
    def _args(self, tmp_path: Path, **kw) -> argparse.Namespace:
        return argparse.Namespace(
            limit=None,
            rank_only=kw.get("rank_only", True),
            by_arm=True,
            since=None,
            until=None,
            outputs_dir=tmp_path,
            debug=False,
        )

    def _config(self) -> PublisherConfig:
        return PublisherConfig(
            provider="late",
            api_key="sk_live_key_12345",
            analytics_config=AnalyticsConfig(readout_platforms=["youtube"]),
        )

    async def test_the_readout_and_the_ranking_follow_the_history(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        save_metrics([_post("a", 10), _post("b", 30), _post("t", 900)], tmp_path)
        _history(
            tmp_path,
            {
                "B0TEST0001:instagram": {
                    "product_id": "B0TEST0001",
                    "post_id": "t",
                    "platform": "instagram",
                    "trial_reel": "SS_PERFORMANCE",
                },
                "B0TEST0002:instagram": {
                    "product_id": "B0TEST0002",
                    "post_id": "a",
                    "platform": "instagram",
                },
                "B0TEST0003:instagram": {
                    "product_id": "B0TEST0003",
                    "post_id": "b",
                    "platform": "instagram",
                },
            },
        )
        save_registry(
            [
                RegistryEntry(f"B0TEST000{i}", "A", "", "", content_format="product")
                for i in (1, 2, 3)
            ],
            tmp_path,
        )

        with caplog.at_level(logging.INFO):
            await cmd_analytics(self._args(tmp_path), self._config(), MagicMock())

        lines = [r.getMessage() for r in caplog.records]
        assert "product 20 (n=2)" in _line(lines, "instagram day 7 median")
        assert f"{NOTE}: 1 post(s)" in caplog.text
        ranked = {line.split()[0]: line for line in lines if line[:1] in "abt"}
        assert ranked["t"].endswith("  trial")
        assert not ranked["a"].endswith("trial")

    async def test_the_stored_mark_is_read_when_the_history_has_none(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        save_metrics(
            [_post("a", 10), _post("b", 30), _post("t", 900, trial_reel=True)],
            tmp_path,
        )
        _history(
            tmp_path,
            {
                f"B0TEST000{i}:instagram": {
                    "product_id": f"B0TEST000{i}",
                    "post_id": post_id,
                    "platform": "instagram",
                }
                for i, post_id in enumerate("abt", start=1)
            },
        )
        save_registry(
            [
                RegistryEntry(f"B0TEST000{i}", "A", "", "", content_format="product")
                for i in (1, 2, 3)
            ],
            tmp_path,
        )

        with caplog.at_level(logging.INFO):
            await cmd_analytics(self._args(tmp_path), self._config(), MagicMock())

        lines = [r.getMessage() for r in caplog.records]
        assert "product 20 (n=2)" in _line(lines, "instagram day 7 median")
        assert f"{NOTE}: 1 post(s)" in caplog.text
        assert any(line.startswith("t ") and line.endswith("  trial") for line in lines)

    async def test_the_sweep_stores_the_mark(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from src.publisher.late import cli as late_cli

        _history(
            tmp_path,
            {
                "B0TEST0001:instagram": {
                    "post_id": "t",
                    "platform": "instagram",
                    "trial_reel": "MANUAL",
                }
            },
        )
        rows = [
            {"platform": "instagram", "date": "2026-09-22", "views": 5},
            {"platform": "instagram", "date": "2026-09-27", "views": 9},
        ]
        resource = MagicMock()
        resource.get_post_timeline.return_value = {"timeline": rows}
        resource.get_analytics.return_value = {}
        publisher = MagicMock()

        async def authenticate():
            return True

        async def list_posts(status):
            return [
                {"id": "t", "publishedAt": "2026-09-20T08:00:00Z"},
                {"id": "n", "publishedAt": "2026-09-20T08:00:00Z"},
            ]

        publisher.authenticate = authenticate
        publisher.list_posts = list_posts
        monkeypatch.setattr(
            late_cli, "_create_publisher_from_config", lambda *a: publisher
        )
        monkeypatch.setattr(late_cli, "timeline_resource", lambda client: resource)
        monkeypatch.setattr(late_cli, "_sweep_audience", lambda *a: None)
        monkeypatch.setattr(late_cli, "_with_youtube_retention", lambda r, m, *a: m)
        monkeypatch.setattr(
            late_cli, "_with_youtube_early_retention", lambda r, m, *a: m
        )

        await cmd_analytics(
            self._args(tmp_path, rank_only=False), self._config(), MagicMock()
        )

        assert {m.post_id: m.trial_reel for m in load_metrics(tmp_path)} == {
            "t": True,
            "n": False,
        }
