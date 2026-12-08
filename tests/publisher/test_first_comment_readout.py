"""The first-comment section of the `--by-arm` readout (REQ-PUB-173)."""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.publisher.analytics import PostMetrics, first_comment_readout, save_metrics
from src.publisher.late.cli import _load_variant_map, cmd_analytics
from src.publisher.models import AnalyticsConfig, FirstCommentConfig, PublisherConfig

pytestmark = [pytest.mark.unit, pytest.mark.req("REQ-PUB-173")]

LISTED = {"youtube": ["question", "claim"]}


def _post(
    post_id: str,
    comments: float | None,
    views: float | None,
    platform: str = "youtube",
    published_at: str = "2026-09-20T08:00:00",
) -> PostMetrics:
    return PostMetrics(
        post_id=post_id,
        published_at=published_at,
        platform_metrics={platform: {"comments": comments, "views": views}},
    )


def _legs(name: str, figures: list[tuple[float | None, float | None]]):
    posts = [_post(f"{name}-{i}", c, v) for i, (c, v) in enumerate(figures)]
    return posts, {(p.post_id, "youtube"): name for p in posts}


def _two(question, claim):
    q_posts, q_map = _legs("question", question)
    c_posts, c_map = _legs("claim", claim)
    return q_posts + c_posts, {**q_map, **c_map}


def _readout(metrics, by_leg, variants=None, min_posts=2, **kw):
    return first_comment_readout(
        metrics,
        by_leg,
        variants=LISTED if variants is None else variants,
        since=kw.get("since"),
        until=kw.get("until"),
        min_posts=min_posts,
    )


class TestTheRate:
    def test_a_variants_posts_are_pooled_into_one_rate(self) -> None:
        """6 comments over 2,000 views is 3; 1 over 4,000 is 0.25."""
        metrics, by_leg = _two([(2, 500), (4, 1500)], [(0, 1000), (1, 3000)])

        assert _readout(metrics, by_leg) == [
            "First-comment readout by variant:",
            "  youtube comments per 1,000 views: question 3 (n=2), claim 0.25 (n=2)",
        ]

    def test_the_rate_is_rounded_to_two_places(self) -> None:
        metrics, by_leg = _two([(1, 300), (0, 400)], [(1, 100), (1, 200)])

        assert "question 1.43 (n=2), claim 6.67 (n=2)" in _readout(metrics, by_leg)[1]

    def test_a_post_missing_a_reading_or_without_views_is_not_counted(self) -> None:
        metrics, by_leg = _two(
            [(2, 1000), (2, 1000), (None, 500), (3, None), (9, 0)],
            [(1, 1000), (1, 1000)],
        )

        assert "question 2 (n=2), claim 1 (n=2)" in _readout(metrics, by_leg)[1]


class TestTheMinimumCount:
    def test_one_variant_a_post_short_prints_counts_and_no_rate(self) -> None:
        metrics, by_leg = _two([(2, 1000), (2, 1000)], [(1, 1000)])

        assert _readout(metrics, by_leg)[1] == (
            "  youtube comments per 1,000 views: question n=2, claim n=1; "
            "no comparison below 2 post(s) per variant"
        )

    def test_a_listed_variant_with_no_post_holds_the_comparison(self) -> None:
        metrics, by_leg = _legs("question", [(2, 1000), (2, 1000)])

        assert "question n=2, claim n=0; no comparison" in _readout(metrics, by_leg)[1]

    def test_a_post_without_figures_does_not_count_toward_the_minimum(self) -> None:
        metrics, by_leg = _two([(2, 1000), (2, 1000)], [(1, 1000), (None, 1000)])

        assert "question n=2, claim n=1; no comparison" in _readout(metrics, by_leg)[1]

    def test_one_variant_alone_gets_a_count_and_no_rate(self) -> None:
        metrics, by_leg = _legs("question", [(2, 1000), (2, 1000)])

        lines = _readout(metrics, by_leg, variants={})
        assert lines[1].endswith("question n=2; one variant, no comparison")


class TestWhatIsCounted:
    def test_each_platform_reads_its_own_variant_and_figures(self) -> None:
        """One post, two legs, a different variant on each."""
        post = PostMetrics(
            post_id="a",
            published_at="2026-09-20T08:00:00",
            platform_metrics={
                "youtube": {"comments": 4, "views": 1000},
                "instagram": {"comments": 1, "views": 2000},
            },
        )
        other = PostMetrics(
            post_id="b",
            published_at="2026-09-20T08:00:00",
            platform_metrics={
                "youtube": {"comments": 1, "views": 1000},
                "instagram": {"comments": 6, "views": 2000},
            },
        )
        by_leg = {
            ("a", "youtube"): "question",
            ("a", "instagram"): "claim",
            ("b", "youtube"): "claim",
            ("b", "instagram"): "question",
        }

        assert _readout([post, other], by_leg, variants={}, min_posts=1)[1:] == [
            "  instagram comments per 1,000 views: claim 0.5 (n=1), question 3 (n=1)",
            "  youtube comments per 1,000 views: claim 1 (n=1), question 4 (n=1)",
        ]

    def test_a_post_with_no_variant_is_left_out(self) -> None:
        metrics, by_leg = _two([(2, 1000)], [(1, 1000)])
        metrics.append(_post("plain", 50, 1000))

        line = _readout(metrics, by_leg, min_posts=1)[1]
        assert "question 2 (n=1), claim 1 (n=1)" in line

    def test_a_name_only_the_records_carry_follows_the_listed_ones(self) -> None:
        metrics, by_leg = _two([(2, 1000)], [(1, 1000)])
        old, old_map = _legs("ask", [(3, 1000)])

        line = _readout(metrics + old, {**by_leg, **old_map}, min_posts=1)[1]
        assert "question 2 (n=1), claim 1 (n=1), ask 3 (n=1)" in line

    def test_a_platform_listed_with_no_post_prints_its_counts(self) -> None:
        lines = _readout([], {}, variants={"instagram": ["a", "b"]})

        assert lines[1] == (
            "  instagram comments per 1,000 views: a n=0, b n=0; "
            "no comparison below 2 post(s) per variant"
        )

    def test_the_window_bounds_take_the_day_they_name(self) -> None:
        inside = _post("in", 2, 1000, published_at="2026-09-20T23:59:00")
        before = _post("before", 9, 1000, published_at="2026-09-19T23:59:00")
        after = _post("after", 9, 1000, published_at="2026-09-21T00:00:00")
        by_leg = {(p.post_id, "youtube"): "question" for p in (inside, before, after)}
        day = datetime(2026, 9, 20)

        lines = _readout(
            [inside, before, after], by_leg, variants={}, since=day, until=day
        )
        assert lines == [
            "First-comment readout by variant since 2026-09-20 until 2026-09-20:",
            "  youtube comments per 1,000 views: question n=1; "
            "one variant, no comparison",
        ]

    def test_nothing_prints_with_no_variant_listed_or_recorded(self) -> None:
        assert _readout([_post("a", 2, 1000)], {}, variants={}) == []
        assert _readout([_post("a", 2, 1000)], {}, variants={"youtube": []}) == []


class TestTheRecordedVariant:
    def _write(self, tmp_path: Path, history: object) -> None:
        state = tmp_path / "state"
        state.mkdir(exist_ok=True)
        (state / "publish_history.json").write_text(json.dumps({"posts": history}))

    def test_each_platform_row_names_its_own(self, tmp_path: Path) -> None:
        self._write(
            tmp_path,
            {
                "B0TEST1:youtube": {
                    "post_id": "a",
                    "platform": "youtube",
                    "first_comment_variant": "claim",
                },
                "B0TEST1:instagram": {
                    "post_id": "a",
                    "platform": "instagram",
                    "first_comment_variant": "question",
                },
                "B0TEST1:tiktok": {"post_id": "a", "platform": "tiktok"},
            },
        )

        assert _load_variant_map(tmp_path) == {
            ("a", "youtube"): "claim",
            ("a", "instagram"): "question",
        }

    def test_a_missing_or_broken_file_reads_as_nothing(self, tmp_path: Path) -> None:
        assert _load_variant_map(tmp_path) == {}
        (tmp_path / "state").mkdir(exist_ok=True)
        (tmp_path / "state" / "publish_history.json").write_text("{not json")
        assert _load_variant_map(tmp_path) == {}
        self._write(tmp_path, ["junk"])
        assert _load_variant_map(tmp_path) == {}

    def test_a_row_without_a_named_variant_is_passed_over(self, tmp_path: Path) -> None:
        good = {"post_id": "d", "platform": "youtube", "first_comment_variant": "claim"}
        self._write(
            tmp_path,
            {
                "x": "junk",
                "a": {**good, "post_id": 7},
                "b": {**good, "post_id": "b", "platform": None},
                "b2": {**good, "post_id": "b2", "platform": 7},
                "c": {**good, "post_id": "c", "first_comment_variant": ["claim"]},
                "e": {**good, "post_id": "e", "first_comment_variant": ""},
                "f": {**good, "post_id": ""},
                "g": {**good, "post_id": "g", "platform": ""},
                "d": good,
            },
        )

        assert _load_variant_map(tmp_path) == {("d", "youtube"): "claim"}


class TestTheCommand:
    def _args(
        self, tmp_path: Path, by_arm: bool = True, **bounds
    ) -> argparse.Namespace:
        return argparse.Namespace(
            limit=None,
            rank_only=True,
            by_arm=by_arm,
            since=bounds.get("since"),
            until=bounds.get("until"),
            outputs_dir=tmp_path,
            debug=False,
        )

    def _config(self, variants: dict, min_posts: int = 1) -> PublisherConfig:
        return PublisherConfig(
            provider="late",
            api_key="sk_live_key_12345",
            analytics_config=AnalyticsConfig(
                readout_platforms=["tiktok"], min_posts_per_arm=min_posts
            ),
            first_comment_config=FirstCommentConfig(enabled=True, variants=variants),
        )

    def _store(self, tmp_path: Path) -> None:
        save_metrics([_post("a", 4, 1000), _post("b", 1, 2000)], tmp_path)
        rows = {
            f"B0TEST{n}:youtube": {
                "product_id": f"B0TEST{n}",
                "platform": "youtube",
                "post_id": post_id,
                "first_comment_variant": name,
            }
            for n, (post_id, name) in enumerate([("a", "question"), ("b", "claim")])
        }
        (tmp_path / "state" / "publish_history.json").write_text(
            json.dumps({"posts": rows})
        )

    async def test_by_arm_logs_the_section_in_listed_order(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """The platform is not in `readout_platforms`: the variants name it."""
        self._store(tmp_path)
        config = self._config({"youtube": {"question": "Q?", "claim": "C."}})

        with caplog.at_level(logging.INFO):
            await cmd_analytics(self._args(tmp_path), config, MagicMock())

        assert (
            "youtube comments per 1,000 views: question 4 (n=1), claim 0.5 (n=1)"
            in caplog.text
        )

    async def test_the_configured_minimum_gates_the_rates(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        self._store(tmp_path)
        config = self._config({"youtube": {"question": "Q?", "claim": "C."}}, 2)

        with caplog.at_level(logging.INFO):
            await cmd_analytics(self._args(tmp_path), config, MagicMock())

        assert "question n=1, claim n=1; no comparison below 2 post(s)" in caplog.text

    async def test_since_and_until_bound_the_section(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        self._store(tmp_path)
        config = self._config({"youtube": {"question": "Q?", "claim": "C."}})
        day = datetime(2026, 9, 20)

        for bounds, expected in (
            ({"since": datetime(2026, 9, 21)}, "since 2026-09-21:\n"),
            ({"until": datetime(2026, 9, 19)}, "until 2026-09-19:\n"),
        ):
            caplog.clear()
            with caplog.at_level(logging.INFO):
                await cmd_analytics(self._args(tmp_path, **bounds), config, MagicMock())
            assert f"First-comment readout by variant {expected}" in caplog.text
            assert "question n=0, claim n=0" in caplog.text
        caplog.clear()
        with caplog.at_level(logging.INFO):
            await cmd_analytics(
                self._args(tmp_path, since=day, until=day), config, MagicMock()
            )
        assert "question 4 (n=1), claim 0.5 (n=1)" in caplog.text

    async def test_recorded_variants_print_with_none_listed(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        self._store(tmp_path)

        with caplog.at_level(logging.INFO):
            await cmd_analytics(self._args(tmp_path), self._config({}), MagicMock())

        assert "claim 0.5 (n=1), question 4 (n=1)" in caplog.text

    async def test_nothing_listed_or_recorded_prints_no_section(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        save_metrics([_post("a", 4, 1000)], tmp_path)

        with caplog.at_level(logging.INFO):
            await cmd_analytics(self._args(tmp_path), self._config({}), MagicMock())

        assert "First-comment readout" not in caplog.text

    async def test_without_the_flag_the_section_is_absent(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        self._store(tmp_path)
        config = self._config({"youtube": {"question": "Q?", "claim": "C."}})

        with caplog.at_level(logging.INFO):
            await cmd_analytics(self._args(tmp_path, by_arm=False), config, MagicMock())

        assert "First-comment readout" not in caplog.text
