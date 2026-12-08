"""A recurring slot can name the content kinds it accepts (#897).

Every slot used to take every post, so two kinds of content on one day could
not each have a time of their own. A slot now lists `kinds`; the slot finder
skips a slot that names other kinds, in `single`, `schedule` and the batch.
A time stays occupied whatever kind holds it.
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from src.pipeline.config import GlobalBatchConfig
from src.pipeline.global_batch import GlobalPipelineOrchestrator
from src.publisher.config import load_publisher_config
from src.publisher.constants import ANALYTICS_HORIZON_WEEKS
from src.publisher.content_kind import content_kind, content_kind_for
from src.publisher.late import cli as late_cli
from src.publisher.models import (
    FirstCommentConfig,
    Platform,
    RecurringSlot,
    ScheduleConfig,
    ScheduleEntry,
)
from src.publisher.schedule import NoSlotForKindError, ScheduleManager
from src.scraper.amazon.models import SearchParameters

# A Monday morning, before either Wednesday slot.
NOW = datetime(2026, 1, 5, 8, 0, tzinfo=UTC)
WEDNESDAY_MORNING = datetime(2026, 1, 7, 10, 0, tzinfo=UTC)
WEDNESDAY_EVENING = datetime(2026, 1, 7, 18, 0, tzinfo=UTC)


def _slot(time: str, *kinds: str) -> RecurringSlot:
    return RecurringSlot("wednesday", time, "UTC", kinds=list(kinds))


def _two_kinds_on_one_day() -> ScheduleConfig:
    return ScheduleConfig(
        enabled=True,
        slots=[_slot("10:00:00", "product"), _slot("18:00:00", "commentary")],
        min_post_spacing_hours=0,
        max_posts_per_day=0,
        # The tests place posts from a fixed Monday.
        allow_past_schedules=True,
    )


def _manager(tmp_path: Path, config: ScheduleConfig) -> ScheduleManager:
    return ScheduleManager(schedule_path=tmp_path / "schedule.json", config=config)


def _rendered(outputs_dir: Path, product_id: str, **record: str) -> Path:
    product_dir = outputs_dir / product_id
    product_dir.mkdir(parents=True)
    (product_dir / "data.json").write_text(json.dumps([record]), encoding="utf-8")
    (product_dir / "metadata.json").write_text(
        json.dumps({"title": "Title", "description": "Description"}),
        encoding="utf-8",
    )
    video = product_dir / f"video_{product_id}_main.mp4"
    video.write_text("video", encoding="utf-8")
    return video


@pytest.mark.req("REQ-PUB-175")
class TestTheKindOfARecord:
    @pytest.mark.parametrize(
        ("record", "kind"),
        [
            ({"title": "A product"}, "product"),
            ({"topic": "How to pick a cable"}, "tutorial"),
            ({"topic": "A take", "topic_kind": "commentary"}, "commentary"),
            ({"topic": "A fix", "topic_kind": " Correction "}, "correction"),
            ({"topic": "An answer", "topic_kind": "reply"}, "reply"),
            ({"topic": "  ", "topic_kind": None}, "product"),
        ],
    )
    def test_it_is_the_topic_kind_then_tutorial_then_product(self, record, kind):
        assert content_kind(record) == kind

    def test_it_is_read_from_the_record_on_disk(self, tmp_path: Path):
        _rendered(tmp_path, "B0TEST1", topic="A take", topic_kind="commentary")
        assert content_kind_for("B0TEST1", tmp_path) == "commentary"

    def test_an_unreadable_record_has_no_kind_and_says_so(self, tmp_path, caplog):
        with caplog.at_level(logging.WARNING, logger="src.publisher.content_kind"):
            assert content_kind_for("B0TEST1", tmp_path) is None
        assert "B0TEST1" in caplog.text

    def test_a_record_that_is_not_a_mapping_has_no_kind(self, tmp_path: Path):
        (tmp_path / "B0TEST1").mkdir()
        (tmp_path / "B0TEST1" / "data.json").write_text('["text"]', encoding="utf-8")
        assert content_kind_for("B0TEST1", tmp_path) is None


@pytest.mark.req("REQ-PUB-175")
class TestASlotNamesItsKinds:
    def test_a_slot_without_kinds_accepts_every_kind(self):
        slot = RecurringSlot("monday", "10:00:00", "UTC")
        assert slot.kinds == ()
        assert slot.accepts("product")
        assert slot.accepts("commentary")

    def test_a_slot_with_kinds_accepts_only_those(self):
        slot = _slot("10:00:00", "Commentary", " reply ")
        assert slot.kinds == ("commentary", "reply")
        assert slot.accepts("reply")
        assert not slot.accepts("product")

    def test_a_post_without_a_kind_takes_any_slot(self):
        assert _slot("10:00:00", "commentary").accepts(None)

    @pytest.mark.parametrize("kinds", ["commentary", ["commentary", ""], [3]])
    def test_kinds_that_are_not_a_list_of_names_are_refused(self, kinds):
        with pytest.raises(ValueError, match="kinds"):
            RecurringSlot("monday", "10:00:00", "UTC", kinds=kinds)


def _load(tmp_path: Path, body: str):
    path = tmp_path / "publisher.yaml"
    path.write_text("provider: late\napi_key: sk_live_key_12345\n" + body)
    with patch.dict("os.environ", {"CONFIG_OVERLAYS": "off"}, clear=True):
        return load_publisher_config(config_path=path)


SLOTS_YAML = """\
recurring_schedule:
  enabled: true
  timezone: UTC
  slots:
    - day_of_week: wednesday
      time: "10:00:00"
    - day_of_week: wednesday
      time: "18:00:00"
      kinds: [commentary, reply]
"""


@pytest.mark.req("REQ-PUB-175")
class TestTheLoaderReadsKinds:
    def test_kinds_reach_the_slot(self, tmp_path: Path):
        slots = _load(tmp_path, SLOTS_YAML).schedule_config.slots
        assert [slot.kinds for slot in slots] == [(), ("commentary", "reply")]

    def test_a_slot_with_bad_kinds_is_skipped_and_named(self, tmp_path, caplog):
        body = SLOTS_YAML.replace("[commentary, reply]", "commentary")
        with caplog.at_level(logging.WARNING, logger="src.publisher.config"):
            slots = _load(tmp_path, body).schedule_config.slots
        assert [slot.time for slot in slots] == ["10:00:00"]
        assert "Skipping recurring slot 2 of 2" in caplog.text

    def test_a_kind_the_pipeline_does_not_write_loads_with_a_warning(
        self, tmp_path, caplog
    ):
        body = SLOTS_YAML.replace("[commentary, reply]", "[comentary, reply]")
        with caplog.at_level(logging.WARNING, logger="src.publisher.config"):
            slots = _load(tmp_path, body).schedule_config.slots
        assert slots[1].kinds == ("comentary", "reply")
        (warning,) = (
            r.getMessage() for r in caplog.records if "kind" in r.getMessage()
        )
        assert warning.startswith(
            "Recurring slot 2 of 2 names a kind the pipeline does not write (comentary)"
        )

    def test_known_kinds_load_quietly(self, tmp_path, caplog):
        with caplog.at_level(logging.WARNING, logger="src.publisher.config"):
            _load(tmp_path, SLOTS_YAML)
        assert [r for r in caplog.records if "kind" in r.getMessage()] == []

    def test_the_config_dump_keeps_the_kinds(self, tmp_path: Path):
        dumped = _load(tmp_path, SLOTS_YAML).schedule_config.to_dict()["slots"]
        assert [slot["kinds"] for slot in dumped] == [[], ["commentary", "reply"]]


@pytest.mark.req("REQ-PUB-176")
class TestTheFinderSkipsSlotsForOtherKinds:
    def test_each_kind_gets_its_own_slot_on_the_same_day(self, tmp_path: Path):
        manager = _manager(tmp_path, _two_kinds_on_one_day())
        slots = manager.config.slots
        assert manager.get_next_slot(slots, NOW, kind="product") == (
            WEDNESDAY_MORNING,
            0,
        )
        assert manager.get_next_slot(slots, NOW, kind="commentary") == (
            WEDNESDAY_EVENING,
            1,
        )

    def test_a_post_without_a_kind_takes_the_nearest_slot(self, tmp_path: Path):
        manager = _manager(tmp_path, _two_kinds_on_one_day())
        after_morning = datetime(2026, 1, 7, 12, 0, tzinfo=UTC)
        assert manager.get_next_slot(manager.config.slots, after_morning) == (
            WEDNESDAY_EVENING,
            1,
        )

    def test_the_kind_is_not_read_while_no_slot_names_one(self, tmp_path, caplog):
        config = ScheduleConfig(enabled=True, slots=[_slot("10:00:00")])
        manager = _manager(tmp_path, config)
        _rendered(tmp_path, "B0TEST1", topic="A take", topic_kind="commentary")
        with caplog.at_level(logging.WARNING, logger="src.publisher.content_kind"):
            assert manager.kind_of("B0TEST1", tmp_path) is None
            assert manager.kind_of("B0MISSING", tmp_path) is None
        assert caplog.records == []

    def test_the_kind_is_read_once_a_slot_names_one(self, tmp_path: Path):
        manager = _manager(tmp_path, _two_kinds_on_one_day())
        _rendered(tmp_path, "B0TEST1", topic="A take", topic_kind="commentary")
        assert manager.kind_of("B0TEST1", tmp_path) == "commentary"

    def test_a_kind_no_slot_names_is_an_error_of_its_own(self, tmp_path: Path):
        manager = _manager(tmp_path, _two_kinds_on_one_day())
        with pytest.raises(NoSlotForKindError, match="tutorial"):
            manager.get_next_slot(manager.config.slots, NOW, kind="tutorial")

    def test_a_time_held_by_any_post_stays_occupied(self, tmp_path: Path):
        """Occupancy is per time, whatever kind holds it."""
        manager = _manager(tmp_path, _two_kinds_on_one_day())
        when, index = manager.next_free_slot(
            "B0TEST1", NOW, 0, {WEDNESDAY_EVENING}, "commentary"
        )
        assert (when, index) == (datetime(2026, 1, 14, 18, 0, tzinfo=UTC), 1)

    def test_the_alternatives_for_a_conflict_keep_to_the_kind(self, tmp_path):
        manager = _manager(tmp_path, _two_kinds_on_one_day())
        # From now on: the validator refuses an alternative in the past.
        taken, _ = manager.get_next_slot(
            manager.config.slots, datetime.now(UTC), kind="commentary"
        )
        resolution = manager.find_alternatives(
            preferred_time=taken,
            platforms=[Platform.YOUTUBE],
            occupied_slots={taken},
            count=3,
            kind="commentary",
        )
        assert len(resolution.alternatives) == 3
        assert {when.hour for when in resolution.alternatives} == {18}

    def test_a_resolved_conflict_keeps_to_the_kind(self, tmp_path):
        manager = _manager(tmp_path, _two_kinds_on_one_day())
        taken, _ = manager.get_next_slot(
            manager.config.slots, datetime.now(UTC), kind="commentary"
        )
        resolution = manager.resolve_conflict(
            preferred_time=taken,
            platforms=[Platform.YOUTUBE],
            occupied_slots={taken},
            auto_resolve=True,
            kind="commentary",
        )
        assert resolution.resolved_time is not None
        assert resolution.resolved_time.hour == 18


@pytest.mark.req("REQ-PUB-176")
class TestASettledConflictKeepsToTheKind:
    """The product slot fails validation; the nearest free time is the
    commentary slot the same evening, which a product may not take.
    """

    def _conflicted(self, tmp_path: Path) -> tuple[ScheduleManager, datetime, int]:
        config = _two_kinds_on_one_day()
        config.min_post_spacing_hours = 2
        config.allow_past_schedules = False
        manager = _manager(tmp_path, config)
        morning, index = manager.get_next_slot(
            config.slots, datetime.now(UTC), kind="product"
        )
        manager.record_entry(
            ScheduleEntry(
                product_id="B0TEST9",
                scheduled_time=morning - timedelta(hours=1),
                platforms=[Platform.YOUTUBE],
                post_id="p1",
                status="scheduled",
            )
        )
        return manager, morning, index

    def test_auto_resolve_moves_to_the_next_slot_of_the_kind(self, tmp_path):
        manager, morning, index = self._conflicted(tmp_path)
        settled = manager._settle_conflict(
            "B0TEST2", morning, index, [Platform.YOUTUBE], set(), True, "product"
        )
        assert settled == (morning + timedelta(days=7), True)

    def test_the_suggested_alternatives_are_slots_of_the_kind(self, tmp_path, caplog):
        manager, morning, index = self._conflicted(tmp_path)
        with caplog.at_level(logging.INFO, logger="src.publisher.schedule"):
            settled = manager._settle_conflict(
                "B0TEST2", morning, index, [Platform.YOUTUBE], set(), False, "product"
            )
        assert settled is None
        (suggested,) = (
            record.getMessage()
            for record in caplog.records
            if record.getMessage().startswith("Suggested alternatives")
        )
        assert "T10:00" in suggested
        assert "T18:00" not in suggested


@pytest.mark.req("REQ-PUB-176")
@pytest.mark.asyncio
class TestScheduleSendsEachKindToItsSlot:
    async def _schedule(
        self, tmp_path: Path, videos: list[Path], config: ScheduleConfig | None = None
    ):
        manager = _manager(tmp_path, config or _two_kinds_on_one_day())
        publisher = AsyncMock()
        publisher.list_posts = AsyncMock(return_value=[])
        placed: dict[str, datetime] = {}
        real = manager.next_free_slot

        def spy(product_id, *args, **kwargs):
            when, index = real(product_id, *args, **kwargs)
            placed[product_id] = when
            return when, index

        with (
            patch.object(manager, "next_free_slot", side_effect=spy),
            patch("src.publisher.schedule.datetime") as clock,
        ):
            clock.now.return_value = NOW
            clock.side_effect = lambda *a, **kw: datetime(*a, **kw)
            summary = await manager.auto_schedule(
                videos=videos,
                platforms=[Platform.YOUTUBE],
                publisher=publisher,
                start_slot=0,
                dry_run=True,
                outputs_dir=tmp_path,
            )
        return summary, placed

    async def test_two_kinds_on_one_day_each_land_in_their_own_slot(self, tmp_path):
        videos = [
            _rendered(tmp_path, "B0TEST1", topic="A take", topic_kind="commentary"),
            _rendered(tmp_path, "B0TEST2", title="A product"),
        ]
        summary, placed = await self._schedule(tmp_path, videos)

        assert summary["scheduled"] == 2
        assert placed == {"B0TEST1": WEDNESDAY_EVENING, "B0TEST2": WEDNESDAY_MORNING}

    async def test_the_order_of_the_videos_does_not_cost_a_slot(self, tmp_path):
        """One cursor for every kind sent the second video a week on."""
        videos = [
            _rendered(tmp_path, "B0TEST2", title="A product"),
            _rendered(tmp_path, "B0TEST1", topic="A take", topic_kind="commentary"),
        ]
        _, placed = await self._schedule(tmp_path, videos)

        assert placed == {"B0TEST1": WEDNESDAY_EVENING, "B0TEST2": WEDNESDAY_MORNING}

    async def test_a_dry_run_shows_no_time_twice(self, tmp_path):
        """A slot for any kind is shared; the dry run holds what it placed."""
        config = _two_kinds_on_one_day()
        config.slots[0] = _slot("10:00:00")
        videos = [
            _rendered(tmp_path, "B0TEST1", topic="A take", topic_kind="commentary"),
            _rendered(tmp_path, "B0TEST2", title="A product"),
        ]
        _, placed = await self._schedule(tmp_path, videos, config)

        assert placed == {
            "B0TEST1": WEDNESDAY_MORNING,
            "B0TEST2": datetime(2026, 1, 14, 10, 0, tzinfo=UTC),
        }

    async def test_a_kind_without_a_slot_fails_that_video_only(self, tmp_path):
        videos = [
            _rendered(tmp_path, "B0TEST1", topic="How to pick a cable"),
            _rendered(tmp_path, "B0TEST2", title="A product"),
        ]
        summary, placed = await self._schedule(tmp_path, videos)

        assert (summary["scheduled"], summary["failed"]) == (1, 1)
        assert placed == {"B0TEST2": WEDNESDAY_MORNING}


def _single_args(outputs_dir: Path) -> argparse.Namespace:
    return argparse.Namespace(
        product_id="B0TEST1",
        outputs_dir=outputs_dir,
        platforms=[Platform.YOUTUBE],
        force=True,
        schedule=None,
        immediate=False,
        dry_run=False,
        no_link_in_bio=True,
        link_in_bio=None,
    )


@pytest.mark.req("REQ-PUB-176")
@pytest.mark.asyncio
class TestSingleRefusesAKindWithoutASlot:
    async def test_it_exits_before_uploading_and_names_the_way_out(
        self, tmp_path: Path, caplog
    ):
        _rendered(tmp_path, "B0TEST1", topic="How to pick a cable")
        config = _load(
            tmp_path,
            SLOTS_YAML.replace(
                "- day_of_week", "- kinds: [product]\n      day_of_week", 1
            ),
        )
        publisher = AsyncMock()
        publisher.authenticate = AsyncMock(return_value=True)
        publisher.get_accounts = AsyncMock(
            return_value=[{"platform": "youtube", "account_id": "acc1"}]
        )
        publisher.list_posts = AsyncMock(return_value=[])

        with (
            patch.object(
                late_cli, "_create_publisher_from_config", return_value=publisher
            ),
            caplog.at_level(logging.ERROR, logger="src.publisher.late.cli"),
            pytest.raises(SystemExit) as stopped,
        ):
            await late_cli.cmd_single(_single_args(tmp_path), config, AsyncMock())

        assert stopped.value.code == 1
        assert "no recurring slot accepts kind 'tutorial'" in caplog.text
        assert "--schedule" in caplog.text
        publisher.upload_media.assert_not_called()
        publisher.publish.assert_not_called()


@pytest.mark.req("REQ-PUB-176")
@pytest.mark.integration
@pytest.mark.asyncio
async def test_the_batch_fails_a_kind_without_a_slot_and_does_not_publish_it(
    tmp_path: Path,
):
    """A full schedule publishes on the spot; a kind without a slot must not."""
    video = _rendered(tmp_path, "B0TEST1", topic="How to pick a cable")
    settings = _load(
        tmp_path,
        SLOTS_YAML.replace("- day_of_week", "- kinds: [product]\n      day_of_week", 1)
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

    with (
        patch("asyncio.sleep", return_value=None),
        patch("src.pipeline.global_batch._publisher_settings", return_value=settings),
        patch.dict("os.environ", {"LATE_API_KEY": "test_key"}),
        patch("src.publisher.registry.create_publisher", return_value=publisher),
    ):
        summary = await orchestrator._execute_publishing_phase([(video, "B0TEST1")])

    publisher.upload_media.assert_not_called()
    publisher.publish.assert_not_called()
    assert (summary.successful, summary.failed) == (0, 1)
    assert summary.failed_videos == ["B0TEST1"]


@pytest.mark.req("REQ-PUB-177")
class TestCalendarListsTheKindsOfEachSlot:
    def test_each_slot_is_listed_with_its_kinds_or_any(self, caplog):
        slots = [_slot("10:00:00"), _slot("18:00:00", "commentary", "reply")]
        with caplog.at_level(logging.INFO, logger="src.publisher.late.cli"):
            late_cli._log_slot_kinds(slots)
        assert [record.getMessage() for record in caplog.records] == [
            "Slot 0: wednesday 10:00:00 UTC, kinds: any",
            "Slot 1: wednesday 18:00:00 UTC, kinds: commentary, reply",
        ]

    def test_nothing_is_listed_when_no_slot_names_a_kind(self, caplog):
        with caplog.at_level(logging.INFO, logger="src.publisher.late.cli"):
            late_cli._log_slot_kinds([_slot("10:00:00"), _slot("18:00:00")])
        assert caplog.records == []

    def test_the_calendar_command_lists_them(self):
        import ast
        import inspect

        calendar = ast.parse(inspect.getsource(late_cli.cmd_calendar))
        called = {
            node.func.id
            for node in ast.walk(calendar)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        }
        assert "_log_slot_kinds" in called


def _slots_yaml(count: int, limit: int | None = None) -> str:
    days = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday"]
    slots = "".join(
        f'    - day_of_week: {days[i % 6]}\n      time: "{8 + i // 6:02d}:00:00"\n'
        for i in range(count)
    )
    body = f"recurring_schedule:\n  enabled: true\n  timezone: UTC\n  slots:\n{slots}"
    return body + (f"analytics:\n  limit: {limit}\n" if limit is not None else "")


@pytest.mark.req("REQ-PUB-178")
class TestTheSweepIsSizedForTheSlots:
    """A second slot a day can outrun the sweep; the loader says so."""

    def _warnings(self, tmp_path: Path, caplog, body: str) -> list[str]:
        with caplog.at_level(logging.WARNING, logger="src.publisher.config"):
            _load(tmp_path, body)
        return [
            record.getMessage()
            for record in caplog.records
            if "analytics.limit" in record.getMessage()
        ]

    def test_more_posts_than_the_sweep_measures_is_a_warning(self, tmp_path, caplog):
        (message,) = self._warnings(tmp_path, caplog, _slots_yaml(12, limit=50))
        needed = 12 * ANALYTICS_HORIZON_WEEKS
        assert message.startswith("analytics.limit is 50, but the 12 recurring slots")
        assert message.endswith(f"raise it to at least {needed}")

    def test_a_sweep_that_covers_the_slots_is_quiet(self, tmp_path, caplog):
        needed = 12 * ANALYTICS_HORIZON_WEEKS
        assert self._warnings(tmp_path, caplog, _slots_yaml(12, limit=needed)) == []

    def test_a_schedule_that_is_off_is_quiet(self, tmp_path, caplog):
        body = _slots_yaml(12, limit=50).replace("enabled: true", "enabled: false")
        assert self._warnings(tmp_path, caplog, body) == []
