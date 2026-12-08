"""The posting-time section of the `--by-arm` readout (REQ-PUB-171)."""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import yaml

from src.publisher.analytics import PostMetrics, posting_time_readout, save_metrics
from src.publisher.late.cli import _load_time_arm_map, cmd_analytics
from src.publisher.models import (
    AnalyticsConfig,
    PublisherConfig,
    RecurringSlot,
    ScheduleConfig,
    TimeArm,
)

pytestmark = [pytest.mark.unit, pytest.mark.req("REQ-PUB-171")]

REPO = Path(__file__).resolve().parents[2]


def _post(
    post_id: str,
    day_2: int | None,
    day_7: int | None,
    platform: str = "youtube",
    published_at: str = "2026-09-20T08:00:00",
) -> PostMetrics:
    return PostMetrics(
        post_id=post_id,
        published_at=published_at,
        views_by_platform={platform: {"day_2": day_2, "day_7": day_7}},
    )


def _arm_posts(arm: str, views: list[int]) -> tuple[list[PostMetrics], dict[str, str]]:
    posts = [_post(f"{arm}-{i}", v, v * 2) for i, v in enumerate(views)]
    return posts, {p.post_id: arm for p in posts}


def _readout(metrics, arm_by_post, arms=("early", "late"), min_posts=3, **kw):
    return posting_time_readout(
        metrics,
        arm_by_post,
        arms=list(arms),
        since=kw.get("since"),
        until=kw.get("until"),
        platforms=kw.get("platforms", ["youtube"]),
        min_posts=min_posts,
    )


def _two_arms(early: list[int], late: list[int]):
    a, a_map = _arm_posts("early", early)
    b, b_map = _arm_posts("late", late)
    return a + b, {**a_map, **b_map}


class TestTheMinimumCount:
    def test_medians_print_once_every_arm_has_the_minimum(self) -> None:
        metrics, arms = _two_arms([10, 20, 60], [5, 7, 9])

        lines = _readout(metrics, arms, min_posts=3)

        assert lines == [
            "Posting-time readout by arm: early 3 post(s), late 3 post(s)",
            "  youtube day 2 views: early median 20 (n=3), late median 7 (n=3)",
            "  youtube day 7 views: early median 40 (n=3), late median 14 (n=3)",
        ]

    def test_one_arm_a_post_short_prints_counts_and_no_median(self) -> None:
        metrics, arms = _two_arms([10, 20, 60], [5, 7])

        lines = _readout(metrics, arms, min_posts=3)

        assert lines[1] == (
            "  youtube day 2 views: early n=3, late n=2; "
            "no comparison below 3 post(s) per arm"
        )
        assert "median" not in "\n".join(lines)

    def test_a_configured_arm_with_no_post_holds_the_comparison(self) -> None:
        metrics, arms = _arm_posts("early", [10, 20, 60])

        lines = _readout(metrics, arms, min_posts=3)

        assert lines[0].endswith("early 3 post(s), late 0 post(s)")
        assert "early n=3, late n=0; no comparison" in lines[1]

    def test_each_day_is_gated_on_the_posts_holding_its_figure(self) -> None:
        metrics, arms = _two_arms([10, 20, 60], [5, 7, 9])
        metrics[-1].views_by_platform["youtube"]["day_7"] = None

        lines = _readout(metrics, arms, min_posts=3)

        assert "late median 7 (n=3)" in lines[1]
        assert lines[2] == (
            "  youtube day 7 views: early n=3, late n=2; "
            "no comparison below 3 post(s) per arm"
        )


class TestWhatIsCounted:
    def test_each_platform_reads_its_own_figures(self) -> None:
        metrics, arms = _two_arms([10], [30])
        metrics[0].views_by_platform["tiktok"] = {"day_2": 500, "day_7": 900}

        lines = _readout(metrics, arms, min_posts=1, platforms=["youtube", "tiktok"])

        assert lines[1] == (
            "  youtube day 2 views: early median 10 (n=1), late median 30 (n=1)"
        )
        assert lines[3] == (
            "  tiktok day 2 views: early n=1, late n=0; "
            "no comparison below 1 post(s) per arm"
        )

    def test_a_post_with_no_arm_is_left_out(self) -> None:
        metrics, arms = _two_arms([10], [30])
        metrics.append(_post("plain", 999, 999))

        lines = _readout(metrics, arms, min_posts=1)

        assert lines[0].endswith("early 1 post(s), late 1 post(s)")
        assert "early median 10 (n=1)" in lines[1]

    def test_an_arm_only_the_records_name_follows_the_configured_ones(self) -> None:
        metrics, arms = _two_arms([10], [30])
        old, old_map = _arm_posts("dawn", [50])

        lines = _readout(metrics + old, {**arms, **old_map}, min_posts=1)

        assert lines[0].endswith("early 1 post(s), late 1 post(s), dawn 1 post(s)")
        assert lines[1].endswith("late median 30 (n=1), dawn median 50 (n=1)")

    def test_the_window_bounds_take_the_day_they_name(self) -> None:
        metrics, arms = _two_arms([10, 20], [30, 40])
        metrics[0].published_at = "2026-09-13T23:59:00"
        metrics[3].published_at = "2026-09-21T00:00:00"

        lines = _readout(
            metrics,
            arms,
            min_posts=1,
            since=datetime(2026, 9, 14),
            until=datetime(2026, 9, 20),
        )

        assert lines[0] == (
            "Posting-time readout by arm since 2026-09-14 until 2026-09-20: "
            "early 1 post(s), late 1 post(s)"
        )
        assert lines[1].endswith("early median 20 (n=1), late median 30 (n=1)")

    def test_one_arm_alone_gets_a_count_and_no_median(self) -> None:
        metrics, arms = _arm_posts("early", [10, 20, 60])

        lines = _readout(metrics, arms, arms=(), min_posts=1)

        assert lines[1] == "  youtube day 2 views: early n=3; one arm, no comparison"

    def test_nothing_prints_with_no_arm_configured_or_recorded(self) -> None:
        assert _readout([_post("plain", 5, 9)], {}, arms=()) == []


class TestTheRecordedArm:
    def _write(self, tmp_path: Path, history: dict, schedule: list) -> None:
        state = tmp_path / "state"
        state.mkdir(exist_ok=True)
        (state / "publish_history.json").write_text(json.dumps({"posts": history}))
        (state / "schedule.json").write_text(json.dumps({"entries": schedule}))

    def test_history_names_it_and_the_schedule_fills_a_republished_post(
        self, tmp_path: Path
    ) -> None:
        self._write(
            tmp_path,
            {
                "B0TEST2:youtube": {"post_id": "plain"},
                "B0TEST1:youtube": {"post_id": "new", "time_arm": "late"},
            },
            [
                {"post_id": "old", "time_arm": "early"},
                {"post_id": "new", "time_arm": "early"},
                {"post_id": "unarmed", "time_arm": None},
            ],
        )

        assert _load_time_arm_map(tmp_path) == {"new": "late", "old": "early"}

    def test_a_missing_or_broken_file_reads_as_nothing(self, tmp_path: Path) -> None:
        (tmp_path / "state").mkdir()
        (tmp_path / "state" / "schedule.json").write_text("{not json")

        assert _load_time_arm_map(tmp_path) == {}

    def test_a_row_that_is_not_a_post_with_a_named_arm_is_passed_over(
        self, tmp_path: Path
    ) -> None:
        self._write(
            tmp_path,
            {
                "x": "junk",
                "B0TEST1:youtube": {"post_id": "a", "time_arm": ["early"]},
                "B0TEST2:youtube": {"post_id": "b", "time_arm": 3},
                "B0TEST3:youtube": {"post_id": 7, "time_arm": "early"},
                "B0TEST4:youtube": {"post_id": "d", "time_arm": "late"},
            },
            ["junk", {"post_id": "e", "time_arm": {"name": "early"}}]
            + [{"post_id": "f", "time_arm": "early"}],
        )

        assert _load_time_arm_map(tmp_path) == {"d": "late", "f": "early"}


class TestTheCommand:
    def _args(
        self,
        tmp_path: Path,
        by_arm: bool = True,
        since: datetime | None = None,
        until: datetime | None = None,
    ) -> argparse.Namespace:
        return argparse.Namespace(
            limit=None,
            rank_only=True,
            by_arm=by_arm,
            since=since,
            until=until,
            outputs_dir=tmp_path,
            debug=False,
        )

    def _config(self, arms: list[TimeArm], days=("monday",)) -> PublisherConfig:
        slots = [
            RecurringSlot(day, "09:00:00", "UTC", time_arms=tuple(arms)) for day in days
        ]
        return PublisherConfig(
            provider="late",
            api_key="sk_live_key_12345",
            analytics_config=AnalyticsConfig(
                readout_platforms=["youtube"], min_posts_per_arm=1
            ),
            schedule_config=ScheduleConfig(slots=slots),
        )

    def _store(self, tmp_path: Path) -> None:
        save_metrics([_post("a", 10, 40), _post("b", 30, 90)], tmp_path)
        (tmp_path / "state" / "publish_history.json").write_text(
            json.dumps(
                {
                    "posts": {
                        "B0TEST1:youtube": {
                            "product_id": "B0TEST1",
                            "post_id": "a",
                            "time_arm": "early",
                        },
                        "B0TEST2:youtube": {
                            "product_id": "B0TEST2",
                            "post_id": "b",
                            "time_arm": "late",
                        },
                    }
                }
            )
        )

    async def test_by_arm_logs_the_section_in_configured_order(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        self._store(tmp_path)
        config = self._config(
            [TimeArm("late", "18:00:00"), TimeArm("early", "08:00:00")]
        )

        with caplog.at_level(logging.INFO):
            await cmd_analytics(self._args(tmp_path), config, MagicMock())

        assert (
            "Posting-time readout by arm: late 1 post(s), early 1 post(s)"
            in caplog.text
        )
        assert (
            "youtube day 7 views: late median 90 (n=1), early median 40 (n=1)"
            in caplog.text
        )

    async def test_since_and_until_bound_the_section(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        self._store(tmp_path)
        config = self._config(
            [TimeArm("late", "18:00:00"), TimeArm("early", "08:00:00")]
        )
        day = datetime(2026, 9, 20)

        for bounds, header in (
            ({"since": datetime(2026, 9, 21)}, "since 2026-09-21: late 0 post(s)"),
            ({"until": datetime(2026, 9, 19)}, "until 2026-09-19: late 0 post(s)"),
            ({"since": day, "until": day}, "until 2026-09-20: late 1 post(s)"),
        ):
            caplog.clear()
            with caplog.at_level(logging.INFO):
                await cmd_analytics(self._args(tmp_path, **bounds), config, MagicMock())
            assert f"{header}, early {header[-9:]}" in caplog.text

    async def test_an_arm_name_on_two_slots_is_one_arm(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        self._store(tmp_path)
        config = self._config(
            [TimeArm("late", "18:00:00"), TimeArm("early", "08:00:00")],
            days=("monday", "thursday"),
        )

        with caplog.at_level(logging.INFO):
            await cmd_analytics(self._args(tmp_path), config, MagicMock())

        assert (
            "Posting-time readout by arm: late 1 post(s), early 1 post(s)\n"
            in caplog.text + "\n"
        )

    async def test_without_the_flag_the_section_is_absent(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        self._store(tmp_path)
        config = self._config(
            [TimeArm("late", "18:00:00"), TimeArm("early", "08:00:00")]
        )

        with caplog.at_level(logging.INFO):
            await cmd_analytics(self._args(tmp_path, by_arm=False), config, MagicMock())

        assert "Posting-time readout" not in caplog.text


class TestConfig:
    def test_the_shipped_minimum_is_ten(self) -> None:
        raw = yaml.safe_load((REPO / "config" / "publisher.yaml").read_text())

        assert raw["analytics"]["min_posts_per_arm"] == 10
        assert AnalyticsConfig().min_posts_per_arm == 10

    @pytest.mark.parametrize("bad", [0, -1, True, 2.0, "10"])
    def test_a_bad_minimum_is_refused(self, bad: object) -> None:
        with pytest.raises(ValueError):
            AnalyticsConfig(min_posts_per_arm=bad)

    def test_one_is_the_lowest_minimum(self) -> None:
        assert AnalyticsConfig(min_posts_per_arm=1).min_posts_per_arm == 1
