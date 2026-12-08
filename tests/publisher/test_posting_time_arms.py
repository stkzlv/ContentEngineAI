"""A recurring slot can take two to six posting times in turn (#894).

A slot had one time, so the hour a post goes out could not be compared on an
installation's own posts. A slot now lists `time_arms`; the arm of a date is
its day count modulo the number of arms, and the arm's name is recorded with
the post on every scheduling path.
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock, patch
from zoneinfo import ZoneInfo

import pytest

from src.pipeline.config import GlobalBatchConfig
from src.pipeline.global_batch import GlobalPipelineOrchestrator
from src.publisher.config import load_publisher_config
from src.publisher.late import cli as late_cli
from src.publisher.models import (
    CleanupConfig,
    FirstCommentConfig,
    Platform,
    RecurringSlot,
    ScheduleConfig,
    ScheduleEntry,
    TimeArm,
)
from src.publisher.schedule import ScheduleManager, record_scheduled_posts
from src.publisher.tracking import get_publish_record, record_publish_results
from src.scraper.amazon.models import SearchParameters
from src.utils.outputs_paths import durable_state_path

pytestmark = pytest.mark.req("REQ-PUB-170")

EARLY = {"name": "early", "time": "09:00:00"}
LATE = {"name": "late", "time": "17:00:00"}
NIGHT = {"name": "night", "time": "21:00:00"}

# Wednesday 2026-01-07 has an odd day count, so two arms give it the second.
WEDNESDAY = date(2026, 1, 7)
# A Monday morning before it.
NOW = datetime(2026, 1, 5, 8, 0, tzinfo=UTC)


def _slot(*arms: dict[str, str], timezone: str = "UTC") -> RecurringSlot:
    return RecurringSlot("wednesday", "12:00:00", timezone, time_arms=list(arms))


def _config(*slots: RecurringSlot) -> ScheduleConfig:
    return ScheduleConfig(
        enabled=True,
        slots=list(slots),
        min_post_spacing_hours=0,
        max_posts_per_day=0,
        # The tests place posts from a fixed Monday.
        allow_past_schedules=True,
    )


def _manager(tmp_path: Path, config: ScheduleConfig) -> ScheduleManager:
    return ScheduleManager(schedule_path=tmp_path / "schedule.json", config=config)


def _utc(day: date, hour: int) -> datetime:
    return datetime(day.year, day.month, day.day, hour, tzinfo=UTC)


def _arm_name(slot: RecurringSlot, day: date) -> str:
    arm = slot.arm_for(day)
    assert arm is not None
    return arm.name


def _history(outputs_dir: Path, product_id: str) -> dict[str, str]:
    row = get_publish_record(product_id, "youtube", outputs_dir)
    assert row is not None
    return row


def _sent(call: AsyncMock, key: str) -> datetime:
    assert call.await_args is not None
    when: datetime = call.await_args.kwargs[key]
    return when


class TestTheArmOfADate:
    def test_the_day_count_picks_the_arm_in_the_listed_order(self):
        slot = _slot(EARLY, LATE)
        assert WEDNESDAY.toordinal() % 2 == 1
        assert slot.arm_for(WEDNESDAY) == TimeArm("late", "17:00:00")
        assert slot.at(WEDNESDAY) == _utc(WEDNESDAY, 17)

    def test_two_arms_alternate_week_by_week(self):
        slot = _slot(EARLY, LATE)
        names = [
            _arm_name(slot, WEDNESDAY + timedelta(weeks=week)) for week in range(6)
        ]
        assert names == ["late", "early", "late", "early", "late", "early"]

    @pytest.mark.parametrize("arms", [[EARLY, LATE], [EARLY, LATE, NIGHT]])
    def test_a_weekly_slot_meets_every_arm_equally_over_a_year(self, arms):
        """Across month ends and a year end; no allowed count divides seven."""
        slot = _slot(*arms)
        start = date(2025, 12, 3)
        names = [
            _arm_name(slot, start + timedelta(weeks=week))
            for week in range(len(arms) * 18)
        ]
        assert {names.count(arm["name"]) for arm in arms} == {18}
        # Every run of as many weeks as there are arms holds each arm once.
        for first in range(len(names) - len(arms) + 1):
            assert len(set(names[first : first + len(arms)])) == len(arms)

    def test_neighbouring_weekdays_start_on_different_arms(self):
        wednesday = _slot(EARLY, LATE)
        thursday = RecurringSlot("thursday", "12:00:00", "UTC", time_arms=[EARLY, LATE])
        assert _arm_name(wednesday, WEDNESDAY) != _arm_name(
            thursday, WEDNESDAY + timedelta(days=1)
        )

    def test_the_date_is_the_slot_timezones_date(self):
        """23:30 on Tuesday in UTC is already Wednesday in Auckland."""
        slot = _slot(EARLY, LATE, timezone="Pacific/Auckland")
        after = datetime(2026, 1, 5, 23, 30, tzinfo=UTC)
        local_day = slot.next_occurrence(after).astimezone(ZoneInfo("Pacific/Auckland"))
        assert local_day.date() == WEDNESDAY
        assert (local_day.hour, local_day.minute) == (17, 0)

    def test_a_slot_without_arms_keeps_its_one_time(self):
        slot = _slot()
        assert slot.arm_for(WEDNESDAY) is None
        assert slot.next_occurrence(NOW) == _utc(WEDNESDAY, 12)
        assert slot.times_on(WEDNESDAY) == [_utc(WEDNESDAY, 12)]


class TestTheNextOccurrenceIsTheArmsTime:
    def test_it_is_the_arm_of_that_date_not_the_plain_time(self):
        assert _slot(EARLY, LATE).next_occurrence(NOW) == _utc(WEDNESDAY, 17)

    def test_todays_date_counts_while_its_arm_is_ahead(self):
        """Past the plain time and before the arm: today still counts."""
        after = _utc(WEDNESDAY, 13)
        assert _slot(EARLY, LATE).next_occurrence(after) == _utc(WEDNESDAY, 17)

    def test_todays_date_is_gone_once_its_arm_has_passed(self):
        """Before the plain time and past the arm: next week, at its arm."""
        next_week = WEDNESDAY + timedelta(weeks=1)
        slot = _slot(EARLY, LATE)
        # The week after takes the early arm; start there, an hour past it.
        after = _utc(next_week, 10)
        assert _arm_name(slot, next_week) == "early"
        assert slot.next_occurrence(after) == _utc(next_week + timedelta(weeks=1), 17)

    def test_the_arms_own_minute_is_already_passed(self):
        after = _utc(WEDNESDAY, 17)
        assert _slot(EARLY, LATE).next_occurrence(after) == _utc(
            WEDNESDAY + timedelta(weeks=1), 9
        )


class TestArmsAreRefused:
    @pytest.mark.parametrize(
        "arms",
        [
            [EARLY],
            [{"name": f"arm{i}", "time": f"{8 + i:02d}:00:00"} for i in range(7)],
        ],
    )
    def test_fewer_than_two_or_more_than_six(self, arms):
        with pytest.raises(ValueError, match="2 to 6"):
            _slot(*arms)

    @pytest.mark.parametrize(
        ("arms", "message"),
        [
            ([EARLY, {"name": "early", "time": "17:00:00"}], "names must differ"),
            ([EARLY, {"name": "again", "time": "09:00:00"}], "times must differ"),
            ([EARLY, {"name": "again", "time": "9:00:00"}], "times must differ"),
            ([EARLY, {"name": "again", "time": "09:00:59"}], "times must differ"),
            ([EARLY, {"name": "", "time": "17:00:00"}], "needs a name"),
            ([EARLY, {"name": "late", "time": "5pm"}], "HH:MM:SS"),
            ([EARLY, {"name": "late"}], "HH:MM:SS"),
            ([EARLY, "17:00:00"], "a name and a time"),
        ],
    )
    def test_an_arm_that_cannot_be_read(self, arms, message):
        with pytest.raises(ValueError, match=message):
            RecurringSlot("wednesday", "12:00:00", "UTC", time_arms=arms)

    @pytest.mark.parametrize("arms", ["09:00:00", {"early": "09:00:00"}])
    def test_arms_that_are_not_a_list(self, arms):
        with pytest.raises(ValueError, match="must be a list"):
            RecurringSlot("wednesday", "12:00:00", "UTC", time_arms=arms)

    def test_an_arm_on_its_own_checks_its_time(self):
        with pytest.raises(ValueError, match="HH:MM:SS"):
            TimeArm("late", "5pm")

    def test_six_arms_are_accepted(self):
        arms = [{"name": f"arm{i}", "time": f"{8 + i:02d}:00:00"} for i in range(6)]
        assert len(_slot(*arms).time_arms) == 6


def _load(tmp_path: Path, body: str):
    path = tmp_path / "publisher.yaml"
    path.write_text("provider: late\napi_key: sk_live_key_12345\n" + body)
    with patch.dict("os.environ", {"CONFIG_OVERLAYS": "off"}, clear=True):
        return load_publisher_config(config_path=path)


ARMS_YAML = """\
recurring_schedule:
  enabled: true
  timezone: UTC
  slots:
    - day_of_week: wednesday
      time: "12:00:00"
      time_arms:
        - {name: early, time: "09:00:00"}
        - {name: late, time: "17:00:00"}
    - day_of_week: friday
      time: "12:00:00"
"""


class TestTheLoaderReadsArms:
    def test_arms_reach_the_slot(self, tmp_path: Path):
        slots = _load(tmp_path, ARMS_YAML).schedule_config.slots
        assert slots[0].time_arms == (
            TimeArm("early", "09:00:00"),
            TimeArm("late", "17:00:00"),
        )
        assert slots[1].time_arms == ()

    def test_a_slot_with_one_arm_is_skipped_and_named(self, tmp_path, caplog):
        body = ARMS_YAML.replace('        - {name: late, time: "17:00:00"}\n', "")
        with caplog.at_level(logging.WARNING, logger="src.publisher.config"):
            slots = _load(tmp_path, body).schedule_config.slots
        assert [slot.day_of_week for slot in slots] == ["friday"]
        assert "Skipping recurring slot 1 of 2" in caplog.text
        assert "2 to 6" in caplog.text

    @pytest.mark.parametrize(
        ("other", "expected"),
        [
            ('time: "17:00:00"', "slot 1 has a time arm at a time of slot 2 (17:00)"),
            ('time: "9:00:00"', "slot 1 has a time arm at a time of slot 2 (09:00)"),
            (
                'time: "06:00:00"\n      time_arms:\n'
                '        - {name: dawn, time: "06:00:00"}\n'
                '        - {name: dusk, time: "17:00:30"}',
                "slot 1 has a time arm at a time of slot 2 (17:00)",
            ),
        ],
    )
    def test_an_arm_at_another_slots_time_that_day_is_a_warning(
        self, tmp_path, caplog, other, expected
    ):
        body = ARMS_YAML.replace(
            '- day_of_week: friday\n      time: "12:00:00"',
            "- day_of_week: wednesday\n      " + other,
        )
        with caplog.at_level(logging.WARNING, logger="src.publisher.config"):
            slots = _load(tmp_path, body).schedule_config.slots
        assert len(slots) == 2
        assert expected in caplog.text

    def test_the_warning_numbers_slots_as_the_file_does(self, tmp_path, caplog):
        """A skipped slot ahead of the pair must not shift their numbers."""
        body = ARMS_YAML.replace(
            "  slots:\n",
            '  slots:\n    - day_of_week: someday\n      time: "10:00:00"\n',
        ).replace(
            '- day_of_week: friday\n      time: "12:00:00"',
            '- day_of_week: wednesday\n      time: "17:00:00"',
        )
        with caplog.at_level(logging.WARNING, logger="src.publisher.config"):
            _load(tmp_path, body)
        assert "Skipping recurring slot 1 of 3" in caplog.text
        assert "slot 2 has a time arm at a time of slot 3 (17:00)" in caplog.text

    @pytest.mark.parametrize(
        "other",
        [
            '- day_of_week: friday\n      time: "17:00:00"',
            '- day_of_week: wednesday\n      time: "12:00:00"',
            '- day_of_week: wednesday\n      time: "17:00:00"\n'
            "      timezone: Europe/Berlin",
        ],
    )
    def test_arms_that_share_no_time_with_another_slot_load_quietly(
        self, tmp_path, caplog, other
    ):
        """Another weekday, the slot's own plain time, another timezone."""
        body = ARMS_YAML.replace('- day_of_week: friday\n      time: "12:00:00"', other)
        with caplog.at_level(logging.WARNING, logger="src.publisher.config"):
            _load(tmp_path, body)
        assert "time arm" not in caplog.text

    def test_the_config_dump_keeps_the_arms(self, tmp_path: Path):
        dumped = _load(tmp_path, ARMS_YAML).schedule_config.to_dict()["slots"]
        assert dumped[0]["time_arms"] == [EARLY, LATE]
        assert dumped[1]["time_arms"] == []


class TestADateWithArmsIsOccupiedAtAnyOfItsTimes:
    @pytest.mark.parametrize("hour", [12, 9, 17])
    def test_a_post_at_the_plain_time_or_any_arm_fills_the_date(
        self, tmp_path: Path, hour: int
    ):
        """A post queued before the arms were set sits at the plain time."""
        manager = _manager(tmp_path, _config(_slot(EARLY, LATE)))
        when, index = manager.next_free_slot("B0TEST1", NOW, 0, {_utc(WEDNESDAY, hour)})
        assert (when, index) == (_utc(WEDNESDAY + timedelta(weeks=1), 9), 0)

    def test_an_arm_with_seconds_is_matched_to_the_minute(self, tmp_path: Path):
        """The occupied set holds times cut to the minute."""
        slot = _slot(
            {"name": "early", "time": "09:00:30"}, {"name": "late", "time": "17:00:30"}
        )
        manager = _manager(tmp_path, _config(slot))
        when, _ = manager.next_free_slot("B0TEST1", NOW, 0, {_utc(WEDNESDAY, 17)})
        assert when.date() == WEDNESDAY + timedelta(weeks=1)

    def test_a_post_at_a_time_no_longer_listed_does_not_fill_it(self, tmp_path):
        """The limit the guide names: retime arms after their posts go out."""
        retimed = _slot(
            {"name": "early", "time": "08:00:00"}, {"name": "late", "time": "20:00:00"}
        )
        manager = _manager(tmp_path, _config(retimed))
        when, _ = manager.next_free_slot("B0TEST1", NOW, 0, {_utc(WEDNESDAY, 17)})
        assert when == _utc(WEDNESDAY, 20)

    def test_a_post_at_another_hour_does_not_fill_it(self, tmp_path: Path):
        manager = _manager(tmp_path, _config(_slot(EARLY, LATE)))
        when, _ = manager.next_free_slot("B0TEST1", NOW, 0, {_utc(WEDNESDAY, 13)})
        assert when == _utc(WEDNESDAY, 17)

    def test_a_slot_without_arms_is_filled_only_at_its_time(self, tmp_path: Path):
        manager = _manager(tmp_path, _config(_slot()))
        when, _ = manager.next_free_slot("B0TEST1", NOW, 0, {_utc(WEDNESDAY, 9)})
        assert when == _utc(WEDNESDAY, 12)

    def test_the_alternatives_skip_a_date_held_at_the_plain_time(self, tmp_path):
        manager = _manager(tmp_path, _config(_slot(EARLY, LATE)))
        resolution = manager.find_alternatives(
            preferred_time=NOW,
            platforms=[Platform.YOUTUBE],
            occupied_slots={_utc(WEDNESDAY, 12)},
            count=1,
        )
        assert resolution.alternatives == [_utc(WEDNESDAY + timedelta(weeks=1), 9)]

    def test_the_finder_keeps_the_kind_beside_the_arms(self, tmp_path: Path):
        """The arm selection sits on the path that filters slots by kind."""
        takes = RecurringSlot(
            "wednesday",
            "12:00:00",
            "UTC",
            kinds=["commentary"],
            time_arms=[EARLY, LATE],
        )
        products = RecurringSlot("wednesday", "06:00:00", "UTC", kinds=["product"])
        manager = _manager(tmp_path, _config(products, takes))
        assert manager.next_free_slot("B0TEST1", NOW, 0, set(), "commentary") == (
            _utc(WEDNESDAY, 17),
            1,
        )
        assert manager.next_free_slot("B0TEST2", NOW, 0, set(), "product") == (
            _utc(WEDNESDAY, 6),
            0,
        )


class TestTheArmAtATime:
    def test_a_slots_arm_time_names_the_arm(self, tmp_path: Path):
        manager = _manager(tmp_path, _config(_slot(EARLY, LATE)))
        assert manager.arm_name_at(_utc(WEDNESDAY, 17)) == "late"
        assert manager.arm_name_at(_utc(WEDNESDAY + timedelta(weeks=1), 9)) == "early"

    def test_another_arms_time_on_that_date_names_none(self, tmp_path: Path):
        """The early arm's hour on a date that takes the late arm."""
        manager = _manager(tmp_path, _config(_slot(EARLY, LATE)))
        assert manager.arm_name_at(_utc(WEDNESDAY, 9)) is None

    def test_an_arm_time_on_another_weekday_names_none(self, tmp_path: Path):
        manager = _manager(tmp_path, _config(_slot(EARLY, LATE)))
        thursday = WEDNESDAY + timedelta(days=1)
        assert thursday.toordinal() % 2 == 0
        assert manager.arm_name_at(_utc(thursday, 9)) is None

    def test_a_slot_without_arms_names_none(self, tmp_path: Path):
        manager = _manager(tmp_path, _config(_slot()))
        assert manager.arm_name_at(_utc(WEDNESDAY, 12)) is None


def _rendered(outputs_dir: Path, product_id: str) -> Path:
    product_dir = outputs_dir / product_id
    product_dir.mkdir(parents=True)
    (product_dir / "data.json").write_text(
        json.dumps([{"title": "A product"}]), encoding="utf-8"
    )
    (product_dir / "metadata.json").write_text(
        json.dumps({"title": "Title", "description": "Description"}),
        encoding="utf-8",
    )
    video = product_dir / f"video_{product_id}_main.mp4"
    video.write_text("video", encoding="utf-8")
    return video


def _schedule_rows(outputs_dir: Path) -> list[dict]:
    path = durable_state_path(outputs_dir, "schedule.json")
    rows: list[dict] = json.loads(path.read_text())["entries"]
    return rows


PUBLISHED = [{"platform": "all", "result": {"post_id": "post_1", "status": "ok"}}]
YOUTUBE = [{"platform": "youtube", "account_id": "acc1"}]


class TestTheLocalScheduleKeepsTheArm:
    def test_a_slot_the_command_found_records_its_arm(self, tmp_path: Path):
        manager = _manager(tmp_path, _config(_slot(EARLY, LATE)))
        record_scheduled_posts(
            "B0TEST1", PUBLISHED, YOUTUBE, _utc(WEDNESDAY, 17), 0, manager
        )
        row = json.loads((tmp_path / "schedule.json").read_text())["entries"][0]
        assert row["time_arm"] == "late"

    def test_an_explicit_time_records_no_arm(self, tmp_path: Path):
        """The same instant, given by hand: no slot index, no arm."""
        manager = _manager(tmp_path, _config(_slot(EARLY, LATE)))
        record_scheduled_posts(
            "B0TEST1", PUBLISHED, YOUTUBE, _utc(WEDNESDAY, 17), None, manager
        )
        row = json.loads((tmp_path / "schedule.json").read_text())["entries"][0]
        assert row["time_arm"] is None

    def test_the_arm_survives_a_reload(self, tmp_path: Path):
        config = _config(_slot(EARLY, LATE))
        manager = _manager(tmp_path, config)
        manager.record_entry(
            ScheduleEntry(
                product_id="B0TEST1",
                scheduled_time=_utc(WEDNESDAY, 17),
                platforms=[Platform.YOUTUBE],
                status="scheduled",
                time_arm="late",
            )
        )
        assert _manager(tmp_path, config).entries[0].time_arm == "late"

    def test_an_entry_written_before_arms_loads_without_one(self, tmp_path: Path):
        (tmp_path / "schedule.json").write_text(
            json.dumps(
                {
                    "entries": [
                        {
                            "product_id": "B0TEST1",
                            "scheduled_time": _utc(WEDNESDAY, 12).isoformat(),
                            "platforms": ["youtube"],
                            "created_at": NOW.isoformat(),
                        }
                    ]
                }
            )
        )
        assert _manager(tmp_path, _config(_slot())).entries[0].time_arm is None


class TestThePublishHistoryKeepsTheArm:
    def test_each_platform_row_names_the_arm(self, tmp_path: Path):
        record_publish_results("B0TEST1", PUBLISHED, YOUTUBE, tmp_path, time_arm="late")
        assert _history(tmp_path, "B0TEST1")["time_arm"] == "late"

    def test_a_post_without_an_arm_has_no_such_key(self, tmp_path: Path):
        record_publish_results("B0TEST1", PUBLISHED, YOUTUBE, tmp_path)
        assert "time_arm" not in _history(tmp_path, "B0TEST1")


@pytest.mark.asyncio
class TestScheduleRecordsTheArm:
    async def _schedule(self, tmp_path: Path, videos: list[Path], **kwargs):
        config = _config(_slot(EARLY, LATE))
        config.use_platform_specific_content = kwargs.pop("per_platform", False)
        manager = ScheduleManager(
            schedule_path=durable_state_path(tmp_path, "schedule.json"), config=config
        )
        publisher = AsyncMock()
        publisher.first_comment_config = FirstCommentConfig(enabled=False)
        publisher.youtube_profile_pointer = False
        publisher.list_posts = AsyncMock(return_value=kwargs.pop("posts", []))
        publisher.get_accounts = AsyncMock(
            return_value=[{"platform": "youtube", "account_id": "acc1"}]
        )
        publisher.upload_media = AsyncMock(return_value="media_1")
        publisher.publish = AsyncMock(return_value={"post_id": "post_1"})
        with (
            patch("src.publisher.schedule.datetime") as clock,
            patch("src.publisher.schedule.update_link_in_bio_safe", new=AsyncMock()),
        ):
            clock.now.return_value = NOW
            clock.side_effect = lambda *a, **kw: datetime(*a, **kw)
            clock.fromisoformat = datetime.fromisoformat
            summary = await manager.auto_schedule(
                videos=videos,
                platforms=[Platform.YOUTUBE],
                publisher=publisher,
                outputs_dir=tmp_path,
                force=True,
                cleanup_config=CleanupConfig(enabled=False),
                **kwargs,
            )
        return summary, publisher

    @pytest.mark.parametrize("per_platform", [False, True])
    async def test_the_post_goes_out_at_the_arm_and_both_records_name_it(
        self, tmp_path: Path, per_platform: bool
    ):
        video = _rendered(tmp_path, "B0TEST1")
        summary, publisher = await self._schedule(
            tmp_path, [video], per_platform=per_platform
        )

        assert summary["scheduled"] == 1
        sent = _sent(publisher.publish, "scheduled_time")
        assert sent == _utc(WEDNESDAY, 17)
        assert _schedule_rows(tmp_path)[0]["time_arm"] == "late"
        assert _history(tmp_path, "B0TEST1")["time_arm"] == "late"

    async def test_two_videos_take_the_arms_of_two_weeks(self, tmp_path: Path):
        videos = [_rendered(tmp_path, "B0TEST1"), _rendered(tmp_path, "B0TEST2")]
        await self._schedule(tmp_path, videos)

        assert [row["time_arm"] for row in _schedule_rows(tmp_path)] == [
            "late",
            "early",
        ]
        assert _history(tmp_path, "B0TEST2")["time_arm"] == "early"

    async def test_a_post_already_queued_at_the_plain_time_fills_its_date(
        self, tmp_path: Path
    ):
        video = _rendered(tmp_path, "B0TEST1")
        queued = [{"scheduledFor": _utc(WEDNESDAY, 12).isoformat()}]
        _, publisher = await self._schedule(tmp_path, [video], posts=queued)

        sent = _sent(publisher.publish, "scheduled_time")
        assert sent == _utc(WEDNESDAY + timedelta(weeks=1), 9)
        assert _schedule_rows(tmp_path)[0]["time_arm"] == "early"

    async def test_a_dry_run_holds_the_arms_time_it_showed(
        self, tmp_path: Path, caplog
    ):
        """Two videos in a dry run are shown on two dates, each at its arm."""
        videos = [_rendered(tmp_path, "B0TEST1"), _rendered(tmp_path, "B0TEST2")]
        config = _config(_slot(EARLY, LATE))
        manager = _manager(tmp_path, config)
        publisher = AsyncMock()
        publisher.list_posts = AsyncMock(return_value=[])
        placed: list[datetime] = []
        real = manager.next_free_slot

        def spy(*args, **kwargs):
            when, index = real(*args, **kwargs)
            placed.append(when)
            return when, index

        with (
            patch.object(manager, "next_free_slot", side_effect=spy),
            patch("src.publisher.schedule.datetime") as clock,
            caplog.at_level(logging.INFO, logger="src.publisher.schedule"),
        ):
            clock.now.return_value = NOW
            clock.side_effect = lambda *a, **kw: datetime(*a, **kw)
            await manager.auto_schedule(
                videos=videos,
                platforms=[Platform.YOUTUBE],
                publisher=publisher,
                dry_run=True,
                outputs_dir=tmp_path,
                force=True,
            )
        assert placed == [
            _utc(WEDNESDAY, 17),
            _utc(WEDNESDAY + timedelta(weeks=1), 9),
        ]
        assert [
            record.getMessage()
            for record in caplog.records
            if "Posting-time arm" in record.getMessage()
        ] == [
            "Posting-time arm for B0TEST1: late",
            "Posting-time arm for B0TEST2: early",
        ]


def _single_args(outputs_dir: Path, schedule: str | None = None):
    return argparse.Namespace(
        product_id="B0TEST1",
        outputs_dir=outputs_dir,
        platforms=[Platform.YOUTUBE],
        force=True,
        schedule=schedule,
        immediate=False,
        dry_run=False,
        no_link_in_bio=True,
        link_in_bio=None,
        platform_specific=False,
        debug=False,
        no_cleanup=True,
    )


def _arm_of(when: datetime) -> str:
    """The arm whose hour the post went out at, read off the time itself."""
    return {9: "early", 17: "late"}[when.astimezone(UTC).hour]


@pytest.mark.asyncio
class TestSingleRecordsTheArm:
    async def _single(self, tmp_path: Path, schedule: str | None = None):
        _rendered(tmp_path, "B0TEST1")
        config = _load(tmp_path, ARMS_YAML.split("    - day_of_week: friday")[0])
        publisher = AsyncMock()
        publisher.authenticate = AsyncMock(return_value=True)
        publisher.get_accounts = AsyncMock(
            return_value=[{"platform": "youtube", "account_id": "acc1"}]
        )
        publisher.list_posts = AsyncMock(return_value=[])
        publisher.upload_media = AsyncMock(return_value="media_1")
        publish = AsyncMock(return_value=PUBLISHED)
        with (
            patch.object(
                late_cli, "_create_publisher_from_config", return_value=publisher
            ),
            patch("src.publisher.publish_modes.publish_product", new=publish),
            patch.object(late_cli, "run_blob_retention", new=AsyncMock()),
            patch.object(late_cli, "run_delivery_sweep", new=AsyncMock()),
        ):
            await late_cli.cmd_single(
                _single_args(tmp_path, schedule), config, AsyncMock()
            )
        return _sent(publish, "schedule_time")

    async def test_a_found_slot_goes_out_at_its_arm_and_both_records_name_it(
        self, tmp_path: Path
    ):
        sent = await self._single(tmp_path)

        assert sent.astimezone(UTC).weekday() == 2
        arm = _arm_of(sent)
        assert _schedule_rows(tmp_path)[0]["time_arm"] == arm
        assert _history(tmp_path, "B0TEST1")["time_arm"] == arm

    async def test_an_explicit_schedule_time_records_no_arm(self, tmp_path: Path):
        """An arm's own time on its own date, passed by hand."""
        slot = _slot(EARLY, LATE)
        day = date.today() + timedelta(days=14)
        day += timedelta(days=(2 - day.weekday()) % 7)
        by_hand = slot.at(day)
        sent = await self._single(tmp_path, by_hand.strftime("%Y-%m-%d %H:%M"))

        assert sent == by_hand
        assert _schedule_rows(tmp_path)[0]["time_arm"] is None
        assert "time_arm" not in _history(tmp_path, "B0TEST1")


@pytest.mark.integration
@pytest.mark.asyncio
async def test_the_batch_sends_the_post_at_the_arm_and_both_records_name_it(
    tmp_path: Path,
):
    video = _rendered(tmp_path, "B0TEST1")
    settings = _load(
        tmp_path,
        ARMS_YAML.split("    - day_of_week: friday")[0]
        + "immediate_publish: false\ndefault_platforms: [youtube]\n",
    )
    orchestrator = GlobalPipelineOrchestrator(
        GlobalBatchConfig(
            product_ids=["B0TEST1"],
            keywords=[],
            max_products=1,
            scraper_filters=SearchParameters(),
            profile="slideshow_images1",
            outputs_dir=tmp_path,
            skip_publish=False,
            platforms=["youtube"],
        )
    )
    publisher = AsyncMock()
    publisher.first_comment_config = FirstCommentConfig(enabled=False)
    publisher.list_posts = AsyncMock(return_value=[])
    publisher.get_accounts = AsyncMock(
        return_value=[{"platform": "youtube", "account_id": "acc1"}]
    )
    publisher.upload_media = AsyncMock(return_value="media_1")
    publish = AsyncMock(return_value=PUBLISHED)

    with (
        patch("asyncio.sleep", return_value=None),
        patch("src.pipeline.global_batch._publisher_settings", return_value=settings),
        patch.dict("os.environ", {"LATE_API_KEY": "test_key"}),
        patch("src.publisher.registry.create_publisher", return_value=publisher),
        patch("src.publisher.publish_modes.publish_product", new=publish),
    ):
        summary = await orchestrator._execute_publishing_phase([(video, "B0TEST1")])

    assert (summary.successful, summary.failed) == (1, 0)
    sent = _sent(publish, "schedule_time")
    assert sent.astimezone(UTC).weekday() == 2
    arm = _arm_of(sent)
    assert _schedule_rows(tmp_path)[0]["time_arm"] == arm
    assert _history(tmp_path, "B0TEST1")["time_arm"] == arm


class TestCalendarListsTheArmsOfEachSlot:
    def test_a_slot_with_arms_gets_a_line_for_them(self, caplog):
        with caplog.at_level(logging.INFO, logger="src.publisher.late.cli"):
            late_cli._log_slot_kinds([_slot(EARLY, LATE), _slot()])
        assert [record.getMessage() for record in caplog.records] == [
            "Slot 0: wednesday 12:00:00 UTC, kinds: any",
            "Slot 0 time arms: early 09:00:00, late 17:00:00",
            "Slot 1: wednesday 12:00:00 UTC, kinds: any",
        ]
