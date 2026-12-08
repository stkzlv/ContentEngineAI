"""First-comment variants (REQ-PUB-172).

No audited source measures what a question in the first comment does, so a
platform can list named alternative templates. Each product draws one, the
same on every run, and the publish history keeps its name so the variants
can be compared later.
"""

import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from src.publisher.config import load_publisher_config
from src.publisher.first_comment import (
    build_first_comment,
    first_comment_variant,
    sent_variants,
)
from src.publisher.models import (
    CleanupConfig,
    FirstCommentConfig,
    Platform,
    PublishMetadata,
    RecurringSlot,
    ScheduleConfig,
)
from src.publisher.publish_modes import publish_product
from src.publisher.schedule import ScheduleManager
from src.publisher.tracking import (
    get_publish_record,
    record_publish,
    record_publish_results,
)
from src.utils.outputs_paths import durable_state_path

pytestmark = pytest.mark.req("REQ-PUB-172")

QUESTION = "Which one would you pick?"
CLAIM = "The cheaper one wins."
PLAIN = "Thanks for watching."
VARIANTS = {"question": QUESTION, "claim": CLAIM}
TEXT_OF = {"question": QUESTION, "claim": CLAIM}
IDS = [f"B0TEST{n}" for n in range(40)]

CORRECTS = {"youtube": ("The original", "https://example.com/v")}
CORRECTION = "Corrects: The original https://example.com/v"

YOUTUBE = [{"platform": "youtube", "account_id": "acc1"}]
BOTH = [*YOUTUBE, {"platform": "instagram", "account_id": "acc2"}]


def _config(**overrides) -> FirstCommentConfig:
    settings: dict = {
        "enabled": True,
        "platforms": {"youtube": PLAIN, "instagram": PLAIN, "tiktok": PLAIN},
        "variants": {"youtube": dict(VARIANTS)},
    }
    settings.update(overrides)
    return FirstCommentConfig(**settings)


def _product(outputs_dir: Path, product_id: str, metadata: dict | None = None) -> Path:
    product_dir = outputs_dir / product_id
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
    video = product_dir / f"video_{product_id}_main.mp4"
    video.write_text("video", encoding="utf-8")
    return video


def _row(outputs_dir: Path, product_id: str, platform: str = "youtube") -> dict:
    row = get_publish_record(product_id, platform, outputs_dir)
    assert row is not None
    return row


class TestTheDraw:
    def test_a_product_draws_the_same_variant_on_every_run(self, tmp_path: Path):
        first = [first_comment_variant(_config(), "youtube", i, tmp_path) for i in IDS]
        again = [first_comment_variant(_config(), "youtube", i, tmp_path) for i in IDS]
        assert first == again

    def test_the_products_spread_over_every_variant(self, tmp_path: Path):
        drawn = {first_comment_variant(_config(), "youtube", i, tmp_path) for i in IDS}
        assert drawn == {"question", "claim"}

    def test_the_order_the_variants_are_listed_in_changes_no_draw(self, tmp_path):
        reordered = _config(
            variants={"youtube": {"claim": CLAIM, "question": QUESTION}}
        )
        assert [
            first_comment_variant(reordered, "youtube", i, tmp_path) for i in IDS
        ] == [first_comment_variant(_config(), "youtube", i, tmp_path) for i in IDS]

    def test_each_platform_draws_on_its_own(self, tmp_path: Path):
        """A product's variant on one platform doesn't fix it on the other."""
        config = _config(
            variants={"youtube": dict(VARIANTS), "instagram": dict(VARIANTS)}
        )
        pairs = {
            (
                first_comment_variant(config, "youtube", i, tmp_path),
                first_comment_variant(config, "instagram", i, tmp_path),
            )
            for i in IDS
        }
        assert len(pairs) == 4

    def test_a_platform_without_variants_draws_none(self, tmp_path: Path):
        assert (
            first_comment_variant(_config(), "instagram", "B0TEST1", tmp_path) is None
        )

    def test_tiktok_draws_none(self, tmp_path: Path):
        config = _config(variants={"tiktok": dict(VARIANTS)})
        assert first_comment_variant(config, "tiktok", "B0TEST1", tmp_path) is None

    def test_disabled_comments_draw_none(self, tmp_path: Path):
        config = _config(enabled=False)
        assert first_comment_variant(config, "youtube", "B0TEST1", tmp_path) is None


class TestTheComment:
    @pytest.mark.parametrize("product_id", IDS[:8])
    def test_the_comment_is_the_drawn_variants_template(
        self, tmp_path: Path, product_id: str
    ):
        name = first_comment_variant(_config(), "youtube", product_id, tmp_path)
        assert name is not None
        comment = build_first_comment(_config(), "youtube", product_id, tmp_path)
        assert comment == TEXT_OF[name]

    def test_a_platform_without_variants_keeps_its_template(self, tmp_path: Path):
        assert build_first_comment(_config(), "instagram", "B0TEST1", tmp_path) == PLAIN

    def test_a_variant_renders_placeholders(self, tmp_path: Path):
        _product(tmp_path, "B0TEST1")
        config = _config(variants={"youtube": {"only": "About {product_title}"}})
        comment = build_first_comment(config, "youtube", "B0TEST1", tmp_path)
        assert comment == "About A product"

    def test_a_post_that_sets_its_own_comment_takes_no_variant(self, tmp_path: Path):
        _product(tmp_path, "B0TEST1", {"first_comment": {"youtube": "My own"}})
        assert first_comment_variant(_config(), "youtube", "B0TEST1", tmp_path) is None
        assert (
            build_first_comment(_config(), "youtube", "B0TEST1", tmp_path) == "My own"
        )

    def test_a_post_that_skips_its_comment_takes_no_variant(self, tmp_path: Path):
        _product(tmp_path, "B0TEST1", {"first_comment": {"youtube": None}})
        assert first_comment_variant(_config(), "youtube", "B0TEST1", tmp_path) is None
        assert build_first_comment(_config(), "youtube", "B0TEST1", tmp_path) is None

    def test_an_override_for_another_platform_leaves_the_variant(self, tmp_path):
        _product(tmp_path, "B0TEST1", {"first_comment": {"instagram": "My own"}})
        assert first_comment_variant(_config(), "youtube", "B0TEST1", tmp_path)

    def test_a_correction_takes_no_variant(self, tmp_path: Path):
        links = {"youtube": ("The original", "https://example.com/v")}
        assert (
            first_comment_variant(_config(), "youtube", "B0TEST1", tmp_path, links)
            is None
        )
        comment = build_first_comment(
            _config(), "youtube", "B0TEST1", tmp_path, correction_links=links
        )
        assert comment == "Corrects: The original https://example.com/v"

    def test_a_correction_on_another_platform_leaves_the_variant(self, tmp_path):
        links = {"instagram": ("The original", None)}
        assert first_comment_variant(_config(), "youtube", "B0TEST1", tmp_path, links)


class TestTheNamesToRecord:
    def test_only_a_platform_whose_comment_was_built_is_named(self, tmp_path: Path):
        config = _config(
            variants={"youtube": dict(VARIANTS), "instagram": dict(VARIANTS)}
        )
        named = sent_variants(config, ["instagram"], "B0TEST1", tmp_path)
        assert named == {
            "instagram": first_comment_variant(config, "instagram", "B0TEST1", tmp_path)
        }

    def test_a_platform_without_variants_is_not_named(self, tmp_path: Path):
        assert sent_variants(_config(), ["instagram"], "B0TEST1", tmp_path) == {}

    def test_a_publisher_without_a_comment_config_names_none(self, tmp_path: Path):
        assert sent_variants(None, ["youtube"], "B0TEST1", tmp_path) == {}

    def test_a_correction_is_not_named(self, tmp_path: Path):
        links = {"youtube": ("The original", None)}
        assert sent_variants(_config(), ["youtube"], "B0TEST1", tmp_path, links) == {}


class TestTheConfig:
    def test_no_variants_by_default(self):
        assert FirstCommentConfig().variants == {}

    def test_a_bare_key_is_no_variants(self, tmp_path: Path, monkeypatch):
        """Uncommenting only the key must not turn every comment off."""
        loaded = self._load(
            tmp_path,
            monkeypatch,
            f'  enabled: true\n  platforms:\n    youtube: "{PLAIN}"\n  variants:\n',
        )
        assert (loaded.enabled, loaded.platforms, loaded.variants) == (
            True,
            {"youtube": PLAIN},
            {},
        )

    def test_a_platform_with_no_names_is_no_variants(self, tmp_path: Path):
        config = _config(variants={"youtube": None, "instagram": dict(VARIANTS)})
        assert config.variants == {"instagram": VARIANTS}
        assert build_first_comment(config, "youtube", "B0TEST1", tmp_path) == PLAIN

    @pytest.mark.parametrize(
        "variants",
        [
            ["question"],
            {"youtube": QUESTION},
            {"youtube": [QUESTION]},
            {"youtube": {"question": ""}},
            {"youtube": {"question": None}},
            {"youtube": False},
            False,
            {"youtube": {"question": "  "}},
            {"youtube": {"question": 5}},
            {"youtube": {"  ": QUESTION}},
            {"youtube": {"": QUESTION}},
            {"youtube": {1: QUESTION}},
        ],
    )
    def test_a_malformed_map_is_refused(self, variants):
        with pytest.raises(ValueError, match="first_comment.variants"):
            FirstCommentConfig(enabled=True, variants=variants)

    def _load(self, tmp_path: Path, monkeypatch, section: str):
        monkeypatch.setenv("CONFIG_OVERLAYS", "off")
        monkeypatch.setenv("LATE_API_KEY", "sk_live_key_12345")
        path = tmp_path / "publisher.yaml"
        path.write_text(f"provider: late\nfirst_comment:\n{section}", encoding="utf-8")
        return load_publisher_config(path).first_comment_config

    def test_the_yaml_section_loads(self, tmp_path: Path, monkeypatch):
        loaded = self._load(
            tmp_path,
            monkeypatch,
            "  enabled: true\n  variants:\n    youtube:\n"
            f'      question: "{QUESTION}"\n      claim: "{CLAIM}"\n',
        )
        assert loaded.variants == {"youtube": VARIANTS}

    def test_a_malformed_yaml_section_is_reported(
        self, tmp_path: Path, monkeypatch, caplog
    ):
        with caplog.at_level(logging.WARNING, logger="src.publisher.config"):
            loaded = self._load(
                tmp_path,
                monkeypatch,
                f'  enabled: true\n  variants:\n    youtube: "{QUESTION}"\n',
            )
        assert loaded == FirstCommentConfig()
        assert "first_comment.variants.youtube" in caplog.text

    def test_the_shipped_config_lists_none(self, monkeypatch):
        monkeypatch.setenv("CONFIG_OVERLAYS", "off")
        monkeypatch.setenv("LATE_API_KEY", "sk_live_key_12345")
        loaded = load_publisher_config(Path("config/publisher.yaml"))
        assert loaded.first_comment_config.variants == {}


class TestThePublishHistory:
    def test_the_row_names_the_variant(self, tmp_path: Path):
        record_publish(
            "B0TEST1", "youtube", "post_1", tmp_path, first_comment_variant="claim"
        )
        assert _row(tmp_path, "B0TEST1")["first_comment_variant"] == "claim"

    def test_a_post_without_a_variant_has_no_such_key(self, tmp_path: Path):
        record_publish("B0TEST1", "youtube", "post_1", tmp_path)
        assert "first_comment_variant" not in _row(tmp_path, "B0TEST1")

    def test_one_post_for_every_platform_names_each_platforms_own(self, tmp_path):
        results = [
            {
                "platform": "all",
                "result": {"post_id": "post_1"},
                "first_comment_variants": {"youtube": "claim"},
            }
        ]
        assert record_publish_results("B0TEST1", results, BOTH, tmp_path) == 2
        assert _row(tmp_path, "B0TEST1")["first_comment_variant"] == "claim"
        assert "first_comment_variant" not in _row(tmp_path, "B0TEST1", "instagram")

    def test_a_post_per_platform_names_its_own(self, tmp_path: Path):
        results = [
            {
                "platform": "youtube",
                "result": {"post_id": "post_1"},
                "first_comment_variants": {"youtube": "claim"},
            },
            {
                "platform": "instagram",
                "result": {"post_id": "post_2"},
                "first_comment_variants": {"instagram": "question"},
            },
        ]
        record_publish_results("B0TEST1", results, BOTH, tmp_path)
        assert _row(tmp_path, "B0TEST1")["first_comment_variant"] == "claim"
        assert (
            _row(tmp_path, "B0TEST1", "instagram")["first_comment_variant"]
            == "question"
        )

    def test_a_result_without_the_key_records_as_before(self, tmp_path: Path):
        results = [{"platform": "all", "result": {"post_id": "post_1"}}]
        record_publish_results("B0TEST1", results, YOUTUBE, tmp_path)
        assert "first_comment_variant" not in _row(tmp_path, "B0TEST1")


def _publisher(config: FirstCommentConfig) -> AsyncMock:
    publisher = AsyncMock()
    publisher.first_comment_config = config
    publisher.youtube_profile_pointer = False
    publisher.publish = AsyncMock(return_value={"post_id": "post_1"})
    publisher.list_posts = AsyncMock(return_value=[])
    publisher.get_accounts = AsyncMock(return_value=BOTH)
    publisher.upload_media = AsyncMock(return_value="media_1")
    return publisher


def _metadata(platform: Platform) -> PublishMetadata:
    return PublishMetadata(
        platform=platform,
        title="Title",
        description="Description",
        hashtags=[],
        keywords=[],
        product_id="B0TEST1",
    )


def _comments_sent(publisher: AsyncMock) -> dict[str, str]:
    """Platform -> the first comment in the payloads the provider was sent."""
    sent: dict[str, str] = {}
    for call in publisher.publish.await_args_list:
        for platform, entry in (call.kwargs.get("platform_contents") or {}).items():
            if "first_comment" in entry:
                sent[platform] = entry["first_comment"]
    return sent


@pytest.mark.asyncio
class TestPublishing:
    async def _publish(
        self, tmp_path: Path, config, platform_specific: bool, links=None
    ):
        _product(tmp_path, "B0TEST1")
        publisher = _publisher(config)
        if links is not None:
            with patch(
                "src.publisher.publish_modes.resolve_correction_links",
                new=AsyncMock(return_value=links),
            ):
                return await self._publish_once(publisher, tmp_path, platform_specific)
        return await self._publish_once(publisher, tmp_path, platform_specific)

    async def _publish_once(self, publisher, tmp_path: Path, platform_specific: bool):
        results = await publish_product(
            publisher=publisher,
            media_id="media_1",
            product_id="B0TEST1",
            platforms=BOTH,
            outputs_dir=tmp_path,
            platform_specific=platform_specific,
            schedule_time=None,
        )
        return results, publisher

    @pytest.mark.parametrize("platform_specific", [False, True])
    async def test_the_history_names_the_variant_that_was_sent(
        self, tmp_path: Path, platform_specific: bool
    ):
        results, publisher = await self._publish(tmp_path, _config(), platform_specific)
        record_publish_results("B0TEST1", results, BOTH, tmp_path)

        name = _row(tmp_path, "B0TEST1")["first_comment_variant"]
        assert _comments_sent(publisher) == {
            "youtube": TEXT_OF[name],
            "instagram": PLAIN,
        }
        assert "first_comment_variant" not in _row(tmp_path, "B0TEST1", "instagram")

    @pytest.mark.parametrize("platform_specific", [False, True])
    async def test_a_variant_that_built_no_comment_is_not_recorded(
        self, tmp_path: Path, platform_specific: bool
    ):
        """The closing line needs a script, and this product has none."""
        config = _config(variants={"youtube": {"closing": "{closing_line}"}})
        results, publisher = await self._publish(tmp_path, config, platform_specific)
        record_publish_results("B0TEST1", results, BOTH, tmp_path)

        assert "youtube" not in _comments_sent(publisher)
        assert "first_comment_variant" not in _row(tmp_path, "B0TEST1")

    @pytest.mark.parametrize("platform_specific", [False, True])
    async def test_a_correction_posts_its_own_comment_and_records_no_variant(
        self, tmp_path: Path, platform_specific: bool
    ):
        results, publisher = await self._publish(
            tmp_path, _config(), platform_specific, links=CORRECTS
        )
        record_publish_results("B0TEST1", results, BOTH, tmp_path)

        assert _comments_sent(publisher)["youtube"] == CORRECTION
        assert "first_comment_variant" not in _row(tmp_path, "B0TEST1")

    @pytest.mark.parametrize("platform_specific", [False, True])
    async def test_no_variants_leaves_the_results_without_names(
        self, tmp_path: Path, platform_specific: bool
    ):
        results, _ = await self._publish(
            tmp_path, _config(variants={}), platform_specific
        )
        assert [r["first_comment_variants"] for r in results] == [{}] * len(results)


NOW = datetime(2026, 1, 5, 8, 0, tzinfo=UTC)


@pytest.mark.asyncio
class TestScheduling:
    async def _schedule(self, tmp_path: Path, config, per_platform: bool, links=None):
        video = _product(tmp_path, "B0TEST1")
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
                new=AsyncMock(return_value=links),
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
    async def test_the_history_names_the_variant_that_was_sent(
        self, tmp_path: Path, per_platform: bool
    ):
        publisher = await self._schedule(tmp_path, _config(), per_platform)

        name = _row(tmp_path, "B0TEST1")["first_comment_variant"]
        assert _comments_sent(publisher) == {
            "youtube": TEXT_OF[name],
            "instagram": PLAIN,
        }
        assert "first_comment_variant" not in _row(tmp_path, "B0TEST1", "instagram")

    @pytest.mark.parametrize("per_platform", [False, True])
    async def test_a_variant_that_built_no_comment_is_not_recorded(
        self, tmp_path: Path, per_platform: bool
    ):
        config = _config(variants={"youtube": {"closing": "{closing_line}"}})
        publisher = await self._schedule(tmp_path, config, per_platform)

        assert "youtube" not in _comments_sent(publisher)
        assert "first_comment_variant" not in _row(tmp_path, "B0TEST1")

    @pytest.mark.parametrize("per_platform", [False, True])
    async def test_a_correction_posts_its_own_comment_and_records_no_variant(
        self, tmp_path: Path, per_platform: bool
    ):
        publisher = await self._schedule(tmp_path, _config(), per_platform, CORRECTS)

        assert _comments_sent(publisher)["youtube"] == CORRECTION
        assert "first_comment_variant" not in _row(tmp_path, "B0TEST1")
