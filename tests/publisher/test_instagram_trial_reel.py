"""Instagram trial reels (REQ-PUB-174).

A trial reel is shown to people who don't follow the account first. The
switch ships off; a post's metadata.json can turn the trial on or off for
that post, and the publish history marks the Instagram leg.
"""

import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from src.pipeline.config import GlobalBatchConfig
from src.pipeline.global_batch import GlobalPipelineOrchestrator
from src.publisher.config import load_publisher_config
from src.publisher.late.client import LatePublisher
from src.publisher.models import (
    CleanupConfig,
    FirstCommentConfig,
    InstagramTrialReelConfig,
    Platform,
    RecurringSlot,
    ScheduleConfig,
)
from src.publisher.publish_modes import publish_product
from src.publisher.registry import create_publisher_from_config
from src.publisher.schedule import ScheduleManager
from src.publisher.tracking import (
    get_publish_record,
    record_publish,
    record_publish_results,
)
from src.publisher.trial_reel import (
    TRIAL_KEY,
    trial_override,
    trial_strategy,
    with_trial,
)
from src.scraper.amazon.models import SearchParameters
from src.utils.outputs_paths import durable_state_path

pytestmark = [pytest.mark.unit, pytest.mark.req("REQ-PUB-174")]

PID = "B0TEST1"
YOUTUBE = [{"platform": "youtube", "account_id": "acc1"}]
INSTAGRAM = [{"platform": "instagram", "account_id": "acc2"}]
BOTH = [*YOUTUBE, *INSTAGRAM]
ON = InstagramTrialReelConfig(enabled=True)
OFF = InstagramTrialReelConfig()
NAMES = ["youtube", "instagram"]


def _product(outputs_dir: Path, metadata: dict | None = None) -> Path:
    product_dir = outputs_dir / PID
    product_dir.mkdir(parents=True, exist_ok=True)
    (product_dir / "data.json").write_text(
        json.dumps([{"title": "A product"}]), encoding="utf-8"
    )
    (product_dir / "metadata.json").write_text(
        json.dumps(
            {"title": "Title", "description": "Description", **(metadata or {})}
        ),
        encoding="utf-8",
    )
    video = product_dir / f"video_{PID}_main.mp4"
    video.write_text("video", encoding="utf-8")
    return video


def _row(outputs_dir: Path, platform: str) -> dict:
    row = get_publish_record(PID, platform, outputs_dir)
    assert row is not None
    return row


class TestTheConfig:
    def _load(self, tmp_path: Path, monkeypatch, section: str):
        monkeypatch.setenv("CONFIG_OVERLAYS", "off")
        monkeypatch.setenv("LATE_API_KEY", "sk_live_key_12345")
        path = tmp_path / "publisher.yaml"
        path.write_text(f"provider: late\n{section}", encoding="utf-8")
        return load_publisher_config(path).instagram_trial_reel_config

    def test_the_shipped_config_leaves_it_off(self, monkeypatch):
        monkeypatch.setenv("CONFIG_OVERLAYS", "off")
        monkeypatch.setenv("LATE_API_KEY", "sk_live_key_12345")
        loaded = load_publisher_config(Path("config/publisher.yaml"))
        assert loaded.instagram_trial_reel_config == OFF

    @pytest.mark.parametrize("section", ["", "instagram_trial_reel:\n"])
    def test_a_missing_or_bare_key_is_off(self, tmp_path, monkeypatch, section):
        assert self._load(tmp_path, monkeypatch, section) == OFF

    @pytest.mark.parametrize("strategy", ["MANUAL", "SS_PERFORMANCE"])
    def test_the_section_loads_with_either_strategy(
        self, tmp_path, monkeypatch, strategy
    ):
        loaded = self._load(
            tmp_path,
            monkeypatch,
            f"instagram_trial_reel:\n  enabled: true\n"
            f"  graduation_strategy: {strategy}\n",
        )
        assert loaded == InstagramTrialReelConfig(True, strategy)

    def test_the_strategy_defaults_to_manual(self, tmp_path, monkeypatch):
        loaded = self._load(
            tmp_path, monkeypatch, "instagram_trial_reel:\n  enabled: true\n"
        )
        assert loaded.graduation_strategy == "MANUAL"

    def test_an_unknown_strategy_is_reported_and_stays_off(
        self, tmp_path, monkeypatch, caplog
    ):
        with caplog.at_level(logging.WARNING, logger="src.publisher.config"):
            loaded = self._load(
                tmp_path,
                monkeypatch,
                "instagram_trial_reel:\n  enabled: true\n"
                "  graduation_strategy: SOMETIMES\n",
            )
        assert loaded == OFF
        assert "instagram_trial_reel" in caplog.text

    @pytest.mark.parametrize("value", ['"yes"', "", "1"])
    def test_a_switch_that_is_not_a_boolean_is_refused(
        self, tmp_path, monkeypatch, value
    ):
        with pytest.raises(ValueError, match=r"instagram_trial_reel\.enabled"):
            self._load(
                tmp_path, monkeypatch, f"instagram_trial_reel:\n  enabled: {value}\n"
            )

    def test_a_section_that_is_not_a_mapping_is_refused(self, tmp_path, monkeypatch):
        with pytest.raises(ValueError, match="instagram_trial_reel"):
            self._load(tmp_path, monkeypatch, "instagram_trial_reel: true\n")

    def test_the_model_refuses_an_unknown_strategy(self):
        with pytest.raises(ValueError, match="graduation_strategy"):
            InstagramTrialReelConfig(enabled=True, graduation_strategy="NEVER")


class TestTheDecision:
    def test_off_sends_no_trial(self, tmp_path: Path):
        _product(tmp_path)
        assert trial_strategy(OFF, PID, tmp_path, NAMES) is None
        assert trial_strategy(None, PID, tmp_path, NAMES) is None

    def test_on_gives_the_configured_strategy(self, tmp_path: Path):
        _product(tmp_path)
        config = InstagramTrialReelConfig(True, "SS_PERFORMANCE")
        assert trial_strategy(config, PID, tmp_path, NAMES) == "SS_PERFORMANCE"

    def test_a_post_without_an_instagram_leg_is_no_trial(self, tmp_path: Path):
        _product(tmp_path, {"instagram_trial_reel": True})
        assert trial_strategy(ON, PID, tmp_path, ["youtube", "tiktok"]) is None

    def test_a_bad_strategy_still_lets_a_post_ask_for_a_manual_trial(
        self, tmp_path, monkeypatch
    ):
        """The section falls back to its defaults, and the post's own choice wins."""
        monkeypatch.setenv("CONFIG_OVERLAYS", "off")
        monkeypatch.setenv("LATE_API_KEY", "sk_live_key_12345")
        path = tmp_path / "publisher.yaml"
        path.write_text(
            "provider: late\ninstagram_trial_reel:\n  enabled: true\n"
            "  graduation_strategy: SOMETIMES\n",
            encoding="utf-8",
        )
        loaded = load_publisher_config(path).instagram_trial_reel_config
        _product(tmp_path, {"instagram_trial_reel": True})
        assert trial_strategy(loaded, PID, tmp_path, NAMES) == "MANUAL"

    def test_the_post_can_turn_it_on(self, tmp_path: Path):
        _product(tmp_path, {"instagram_trial_reel": True})
        assert trial_strategy(OFF, PID, tmp_path, NAMES) == "MANUAL"

    def test_the_post_can_turn_it_off(self, tmp_path: Path):
        _product(tmp_path, {"instagram_trial_reel": False})
        assert trial_strategy(ON, PID, tmp_path, NAMES) is None

    @pytest.mark.parametrize("value", ["true", 1, 0, None, "MANUAL", [True]])
    def test_only_true_or_false_counts(self, tmp_path: Path, value, caplog):
        _product(tmp_path, {"instagram_trial_reel": value})
        with caplog.at_level(logging.WARNING, logger="src.publisher.trial_reel"):
            assert trial_override(tmp_path / PID) is None
        assert "instagram_trial_reel" in caplog.text
        assert trial_strategy(ON, PID, tmp_path, NAMES) == "MANUAL"
        assert trial_strategy(OFF, PID, tmp_path, NAMES) is None

    @pytest.mark.parametrize("text", ["", "{not json", "[]", '"text"'])
    def test_an_unreadable_metadata_file_sets_nothing(self, tmp_path: Path, text):
        (tmp_path / PID).mkdir()
        (tmp_path / PID / "metadata.json").write_text(text, encoding="utf-8")
        assert trial_override(tmp_path / PID) is None
        assert trial_strategy(ON, PID, tmp_path, NAMES) == "MANUAL"

    def test_no_metadata_file_sets_nothing(self, tmp_path: Path):
        assert trial_override(tmp_path / PID) is None

    def test_the_strategy_rides_in_the_instagram_entry(self):
        contents = {"instagram": {"first_comment": "Hi"}, "youtube": {"title": "T"}}
        marked = with_trial(contents, "MANUAL")
        assert marked == {
            "instagram": {"first_comment": "Hi", TRIAL_KEY: "MANUAL"},
            "youtube": {"title": "T"},
        }
        assert TRIAL_KEY not in contents["instagram"]
        assert with_trial(None, "MANUAL") == {"instagram": {TRIAL_KEY: "MANUAL"}}

    def test_no_strategy_leaves_the_contents_alone(self):
        contents = {"instagram": {"first_comment": "Hi"}}
        assert with_trial(contents, None) is contents
        assert with_trial(None, None) is None


def _sent(platform_contents) -> list[dict]:
    publisher = LatePublisher(api_key="k" * 40)
    platforms, _ = publisher._build_sdk_platforms(
        [*INSTAGRAM, {"platform": "tiktok", "account_id": "acc3"}],
        "Caption",
        platform_contents,
    )
    return platforms


def _instagram_data(platform_contents) -> dict:
    by_name = {entry["platform"]: entry for entry in _sent(platform_contents)}
    assert "trialParams" not in json.dumps(by_name["tiktok"])
    data = by_name["instagram"]["platformSpecificData"]
    assert isinstance(data, dict)
    return data


class TestThePayload:
    @pytest.mark.parametrize("strategy", ["MANUAL", "SS_PERFORMANCE"])
    def test_a_trial_carries_the_providers_field(self, strategy):
        data = _instagram_data(with_trial(None, strategy))
        assert data["trialParams"] == {"graduationStrategy": strategy}

    @pytest.mark.parametrize("contents", [None, {"instagram": {"content": "C"}}])
    def test_no_trial_sends_no_field(self, contents):
        assert "trialParams" not in _instagram_data(contents)

    def test_the_field_joins_the_rest_of_the_instagram_data(self):
        data = _instagram_data(
            with_trial({"instagram": {"first_comment": "Hi"}}, "MANUAL")
        )
        assert data["trialParams"] == {"graduationStrategy": "MANUAL"}
        assert data["firstComment"] == "Hi"
        assert "isAiGenerated" in data

    def test_the_strategy_key_itself_is_not_sent(self):
        assert TRIAL_KEY not in json.dumps(_sent(with_trial(None, "MANUAL")))


class TestThePublishHistory:
    def test_the_row_names_the_strategy(self, tmp_path: Path):
        record_publish(PID, "instagram", "post_1", tmp_path, trial_reel="MANUAL")
        assert _row(tmp_path, "instagram")["trial_reel"] == "MANUAL"

    def test_a_post_that_was_no_trial_has_no_such_key(self, tmp_path: Path):
        record_publish(PID, "instagram", "post_1", tmp_path)
        assert "trial_reel" not in _row(tmp_path, "instagram")

    def test_only_the_instagram_leg_of_one_post_is_marked(self, tmp_path: Path):
        results = [
            {"platform": "all", "result": {"post_id": "post_1"}, "trial_reel": "MANUAL"}
        ]
        assert record_publish_results(PID, results, BOTH, tmp_path) == 2
        assert _row(tmp_path, "instagram")["trial_reel"] == "MANUAL"
        assert "trial_reel" not in _row(tmp_path, "youtube")

    def test_a_result_without_the_key_records_as_before(self, tmp_path: Path):
        results = [{"platform": "all", "result": {"post_id": "post_1"}}]
        record_publish_results(PID, results, BOTH, tmp_path)
        assert "trial_reel" not in _row(tmp_path, "instagram")


def _publisher(config: InstagramTrialReelConfig | None) -> AsyncMock:
    publisher = AsyncMock()
    publisher.first_comment_config = FirstCommentConfig()
    publisher.instagram_trial_reel = config
    publisher.youtube_profile_pointer = False
    publisher.publish = AsyncMock(return_value={"post_id": "post_1"})
    publisher.list_posts = AsyncMock(return_value=[])
    publisher.get_accounts = AsyncMock(return_value=BOTH)
    publisher.upload_media = AsyncMock(return_value="media_1")
    return publisher


def _trials_sent(publisher: AsyncMock) -> dict[str, str]:
    """Platform -> the strategy in the contents the provider was handed."""
    sent: dict[str, str] = {}
    for call in publisher.publish.await_args_list:
        for platform, entry in (call.kwargs.get("platform_contents") or {}).items():
            if TRIAL_KEY in entry:
                sent[platform] = entry[TRIAL_KEY]
    return sent


@pytest.mark.asyncio
class TestPublishing:
    async def _publish(self, tmp_path, config, platform_specific, metadata=None):
        _product(tmp_path, metadata)
        publisher = _publisher(config)
        results = await publish_product(
            publisher=publisher,
            media_id="media_1",
            product_id=PID,
            platforms=BOTH,
            outputs_dir=tmp_path,
            platform_specific=platform_specific,
            schedule_time=None,
        )
        record_publish_results(PID, results, BOTH, tmp_path)
        return publisher

    @pytest.mark.parametrize("platform_specific", [False, True])
    async def test_a_trial_is_sent_and_recorded_on_instagram_only(
        self, tmp_path: Path, platform_specific: bool
    ):
        publisher = await self._publish(tmp_path, ON, platform_specific)
        assert _trials_sent(publisher) == {"instagram": "MANUAL"}
        assert _row(tmp_path, "instagram")["trial_reel"] == "MANUAL"
        assert "trial_reel" not in _row(tmp_path, "youtube")

    @pytest.mark.parametrize("platform_specific", [False, True])
    @pytest.mark.parametrize("config", [OFF, None])
    async def test_off_sends_and_records_nothing(
        self, tmp_path: Path, platform_specific: bool, config
    ):
        publisher = await self._publish(tmp_path, config, platform_specific)
        assert _trials_sent(publisher) == {}
        assert "trial_reel" not in _row(tmp_path, "instagram")

    @pytest.mark.parametrize("platform_specific", [False, True])
    async def test_the_post_turns_it_on(self, tmp_path: Path, platform_specific: bool):
        publisher = await self._publish(
            tmp_path, OFF, platform_specific, {"instagram_trial_reel": True}
        )
        assert _trials_sent(publisher) == {"instagram": "MANUAL"}
        assert _row(tmp_path, "instagram")["trial_reel"] == "MANUAL"

    @pytest.mark.parametrize("platform_specific", [False, True])
    async def test_the_post_turns_it_off(self, tmp_path: Path, platform_specific: bool):
        publisher = await self._publish(
            tmp_path, ON, platform_specific, {"instagram_trial_reel": False}
        )
        assert _trials_sent(publisher) == {}
        assert "trial_reel" not in _row(tmp_path, "instagram")


NOW = datetime(2026, 1, 5, 8, 0, tzinfo=UTC)


@pytest.mark.asyncio
class TestScheduling:
    async def _schedule(self, tmp_path, config, per_platform, metadata=None):
        video = _product(tmp_path, metadata)
        schedule = ScheduleConfig(
            enabled=True,
            slots=[RecurringSlot("wednesday", "12:00:00", "UTC")],
            min_post_spacing_hours=0,
            max_posts_per_day=0,
            allow_past_schedules=True,
        )
        schedule.use_platform_specific_content = per_platform
        manager = ScheduleManager(
            schedule_path=durable_state_path(tmp_path, "schedule.json"),
            config=schedule,
        )
        publisher = _publisher(config)
        with (
            patch("src.publisher.schedule.datetime") as clock,
            patch("src.publisher.schedule.update_link_in_bio_safe", new=AsyncMock()),
            patch(
                "src.publisher.schedule.resolve_correction_links",
                new=AsyncMock(return_value=None),
            ),
        ):
            clock.now.return_value = NOW
            clock.side_effect = lambda *a, **kw: datetime(*a, **kw)
            clock.fromisoformat = datetime.fromisoformat
            summary = await manager.auto_schedule(
                videos=[video],
                platforms=[Platform.YOUTUBE, Platform.INSTAGRAM],
                publisher=publisher,
                outputs_dir=tmp_path,
                force=True,
                cleanup_config=CleanupConfig(enabled=False),
            )
        assert summary["scheduled"] == 1
        return publisher

    @pytest.mark.parametrize("per_platform", [False, True])
    async def test_a_trial_is_sent_and_recorded_on_instagram_only(
        self, tmp_path: Path, per_platform: bool
    ):
        publisher = await self._schedule(tmp_path, ON, per_platform)
        assert _trials_sent(publisher) == {"instagram": "MANUAL"}
        assert _row(tmp_path, "instagram")["trial_reel"] == "MANUAL"
        assert "trial_reel" not in _row(tmp_path, "youtube")

    @pytest.mark.parametrize("per_platform", [False, True])
    async def test_off_sends_and_records_nothing(
        self, tmp_path: Path, per_platform: bool
    ):
        publisher = await self._schedule(tmp_path, OFF, per_platform)
        assert _trials_sent(publisher) == {}
        assert "trial_reel" not in _row(tmp_path, "instagram")

    @pytest.mark.parametrize("per_platform", [False, True])
    async def test_the_post_turns_it_on(self, tmp_path: Path, per_platform: bool):
        publisher = await self._schedule(
            tmp_path, OFF, per_platform, {"instagram_trial_reel": True}
        )
        assert _trials_sent(publisher) == {"instagram": "MANUAL"}
        assert _row(tmp_path, "instagram")["trial_reel"] == "MANUAL"

    @pytest.mark.parametrize("per_platform", [False, True])
    async def test_the_post_turns_it_off(self, tmp_path: Path, per_platform: bool):
        publisher = await self._schedule(
            tmp_path, ON, per_platform, {"instagram_trial_reel": False}
        )
        assert _trials_sent(publisher) == {}
        assert "trial_reel" not in _row(tmp_path, "instagram")


def _settings(tmp_path: Path, body: str):
    path = tmp_path / "publisher.yaml"
    path.write_text("provider: late\napi_key: sk_live_key_12345\n" + body)
    with patch.dict("os.environ", {"CONFIG_OVERLAYS": "off"}, clear=True):
        return load_publisher_config(config_path=path)


TRIAL_YAML = "instagram_trial_reel:\n  enabled: true\n  graduation_strategy: {}\n"


class TestTheOnePublisherFactory:
    """The standalone commands and the global batch both build through it."""

    @pytest.mark.parametrize("strategy", ["MANUAL", "SS_PERFORMANCE"])
    def test_the_publisher_carries_the_loaded_setting(self, tmp_path, strategy):
        settings = _settings(tmp_path, TRIAL_YAML.format(strategy))
        publisher = create_publisher_from_config(settings)
        assert publisher.instagram_trial_reel == InstagramTrialReelConfig(
            True, strategy
        )

    def test_a_config_without_the_section_carries_it_off(self, tmp_path):
        publisher = create_publisher_from_config(_settings(tmp_path, ""))
        assert publisher.instagram_trial_reel == OFF


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize(("config", "sent"), [(ON, {"instagram": "MANUAL"}), (OFF, {})])
async def test_the_batch_sends_and_records_the_trial(tmp_path: Path, config, sent):
    video = _product(tmp_path)
    settings = _settings(
        tmp_path,
        "recurring_schedule:\n  enabled: true\n  timezone: UTC\n  slots:\n"
        '    - day_of_week: wednesday\n      time: "12:00:00"\n'
        "immediate_publish: false\ndefault_platforms: [youtube, instagram]\n",
    )
    orchestrator = GlobalPipelineOrchestrator(
        GlobalBatchConfig(
            product_ids=[PID],
            keywords=[],
            max_products=1,
            scraper_filters=SearchParameters(),
            profile="slideshow_images1",
            outputs_dir=tmp_path,
            skip_publish=False,
            platforms=["youtube", "instagram"],
        )
    )
    publisher = _publisher(config)

    with (
        patch("asyncio.sleep", return_value=None),
        patch("src.pipeline.global_batch._publisher_settings", return_value=settings),
        patch.dict("os.environ", {"LATE_API_KEY": "test_key"}),
        patch("src.publisher.registry.create_publisher", return_value=publisher),
    ):
        summary = await orchestrator._execute_publishing_phase([(video, PID)])

    assert (summary.successful, summary.failed) == (1, 0)
    assert _trials_sent(publisher) == sent
    assert _row(tmp_path, "instagram").get("trial_reel") == sent.get("instagram")
    assert "trial_reel" not in _row(tmp_path, "youtube")
