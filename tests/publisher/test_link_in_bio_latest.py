"""The pinned latest-video link-in-bio entry (REQ-PUB-200 to REQ-PUB-207)."""

from __future__ import annotations

import ast
import json
import logging
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from src.publisher.link_in_bio.latest import (
    STATE_FILE,
    candidate_post_ids,
    entry_title,
    find_latest,
    update_latest_link,
    update_latest_link_safe,
)
from src.publisher.models import (
    DeliverySweepConfig,
    LinkInBioConfig,
    LinkInBioLatestConfig,
)
from src.publisher.partial_post_sweep import run_delivery_sweep
from src.publisher.tracking import save_tracking
from src.utils.outputs_paths import durable_state_path

REPO = Path(__file__).resolve().parents[2]
LINK_ID = "900"


def _history(outputs: Path, rows: list[tuple[str, str, str, str | None]]) -> None:
    """Rows of (product id, post id, record time, kind), YouTube keys."""
    posts: dict[str, Any] = {}
    for product_id, post_id, at, kind in rows:
        row: dict[str, Any] = {
            "product_id": product_id,
            "platform": "youtube",
            "post_id": post_id,
            "published_at": at,
        }
        if kind:
            row["content_kind"] = kind
        posts[f"{product_id}:youtube"] = row
    save_tracking({"posts": posts}, outputs)


def _leg(
    video_id: str | None,
    live_at: str | None,
    status: str = "published",
    title: str = "A title",
) -> dict[str, Any]:
    return {
        "platform": "youtube",
        "platform_post_id": video_id,
        "status": status,
        "title": title,
        "published_at": live_at,
    }


def _source(legs_by_post: dict[str, list[dict[str, Any]]]) -> AsyncMock:
    source = AsyncMock()
    source.get_post_platforms = AsyncMock(side_effect=lambda pid: legs_by_post[pid])
    return source


def _provider(links: list[dict[str, Any]]) -> AsyncMock:
    provider = AsyncMock()
    provider.authenticate = AsyncMock(return_value=True)
    provider.list_links = AsyncMock(return_value=links)
    provider.edit_link = AsyncMock(return_value=True)
    return provider


def _config(**latest: Any) -> LinkInBioConfig:
    values: dict[str, Any] = {"enabled": True, "link_id": LINK_ID}
    values.update(latest)
    return LinkInBioConfig(
        enabled=False, max_title_length=40, latest=LinkInBioLatestConfig(**values)
    )


def _entry(url: str) -> dict[str, Any]:
    return {"link_id": LINK_ID, "title": "Old", "link": url}


@pytest.mark.unit
class TestFindingTheVideo:
    @pytest.mark.req("REQ-PUB-200")
    @pytest.mark.asyncio
    async def test_a_newer_post_of_another_kind_loses(self, tmp_path):
        _history(
            tmp_path,
            [
                ("B0TESTA", "p-old", "2026-01-01T00:00:00+00:00", "commentary"),
                ("B0TESTB", "p-new", "2026-01-05T00:00:00+00:00", "tutorial"),
            ],
        )
        source = _source(
            {
                "p-old": [_leg("vidA", "2026-01-02T00:00:00+00:00")],
                "p-new": [_leg("vidB", "2026-01-06T00:00:00+00:00")],
            }
        )

        video = await find_latest(source, tmp_path, ["commentary"])

        assert video is not None and video.video_id == "vidA"

    @pytest.mark.req("REQ-PUB-200")
    @pytest.mark.asyncio
    async def test_a_post_with_no_live_youtube_leg_is_skipped(self, tmp_path):
        _history(
            tmp_path,
            [
                ("B0TESTA", "p-live", "2026-01-01T00:00:00+00:00", "commentary"),
                ("B0TESTB", "p-queued", "2026-01-05T00:00:00+00:00", "commentary"),
                ("B0TESTC", "p-noid", "2026-01-06T00:00:00+00:00", "commentary"),
                ("B0TESTD", "p-gone", "2026-01-07T00:00:00+00:00", "commentary"),
            ],
        )
        source = _source(
            {
                "p-live": [_leg("vidA", "2026-01-02T00:00:00+00:00")],
                "p-queued": [_leg(None, None, status="scheduled")],
                "p-noid": [_leg(None, "2026-01-07T00:00:00+00:00")],
                "p-gone": [_leg("vidD", "2026-01-08T00:00:00+00:00", status="failed")],
            }
        )

        video = await find_latest(source, tmp_path, ["commentary"])

        assert video is not None and video.video_id == "vidA"

    @pytest.mark.req("REQ-PUB-200")
    @pytest.mark.asyncio
    async def test_the_leg_that_went_live_last_wins_not_the_last_record(self, tmp_path):
        _history(
            tmp_path,
            [
                ("B0TESTA", "p-a", "2026-01-01T00:00:00+00:00", "commentary"),
                ("B0TESTB", "p-b", "2026-01-02T00:00:00+00:00", "commentary"),
                ("B0TESTC", "p-c", "2026-01-03T00:00:00+00:00", "commentary"),
            ],
        )
        # Recorded in the middle, scheduled last: it went live after both.
        source = _source(
            {
                "p-a": [_leg("vidA", "2026-01-04T00:00:00+00:00")],
                "p-b": [_leg("vidB", "2026-01-09T00:00:00+00:00")],
                "p-c": [_leg("vidC", "2026-01-05T00:00:00+00:00")],
            }
        )

        video = await find_latest(source, tmp_path, ["commentary"])

        assert video is not None and video.video_id == "vidB"

    @pytest.mark.req("REQ-PUB-200")
    @pytest.mark.asyncio
    async def test_queued_posts_ahead_do_not_hide_a_live_one(self, tmp_path):
        rows = [("B0TESTL", "p-live", "2026-01-01T00:00:00+00:00", "commentary")]
        rows += [
            (
                f"B0TESTQ{i:02d}",
                f"p-q{i}",
                f"2026-01-{i + 2:02d}T00:00:00+00:00",
                "commentary",
            )
            for i in range(15)
        ]
        _history(tmp_path, rows)
        legs = {f"p-q{i}": [_leg(None, None, status="scheduled")] for i in range(15)}
        legs["p-live"] = [_leg("vidL", "2026-01-01T09:00:00+00:00")]

        video = await find_latest(_source(legs), tmp_path, ["commentary"])

        assert video is not None and video.video_id == "vidL"

    @pytest.mark.req("REQ-PUB-200")
    @pytest.mark.asyncio
    async def test_a_post_queued_far_ahead_still_wins(self, tmp_path):
        _history(
            tmp_path,
            [
                ("B0TESTA", "p-mon", "2026-01-05T00:00:00+00:00", "commentary"),
                ("B0TESTB", "p-tue", "2026-01-06T00:00:00+00:00", "commentary"),
                ("B0TESTC", "p-wed", "2026-01-07T00:00:00+00:00", "commentary"),
                ("B0TESTD", "p-thu", "2026-01-08T00:00:00+00:00", "commentary"),
            ],
        )
        # Queued first but scheduled last, behind three posts queued later.
        source = _source(
            {
                "p-mon": [_leg("vidSun", "2026-01-11T00:00:00+00:00")],
                "p-tue": [_leg("vidWed", "2026-01-07T09:00:00+00:00")],
                "p-wed": [_leg("vidThu", "2026-01-08T09:00:00+00:00")],
                "p-thu": [_leg("vidFri", "2026-01-09T09:00:00+00:00")],
            }
        )

        video = await find_latest(source, tmp_path, ["commentary"])

        assert video is not None and video.video_id == "vidSun"

    @pytest.mark.req("REQ-PUB-200")
    def test_a_row_without_a_kind_matches_no_kind(self, tmp_path):
        _history(
            tmp_path,
            [
                ("B0TESTA", "p-a", "2026-01-01T00:00:00+00:00", None),
                ("B0TESTB", "p-b", "2026-01-02T00:00:00+00:00", "commentary"),
            ],
        )

        assert candidate_post_ids(tmp_path, ["commentary"]) == ["p-b"]

    @pytest.mark.req("REQ-PUB-201")
    @pytest.mark.asyncio
    async def test_the_url_is_the_shorts_url(self, tmp_path):
        _history(
            tmp_path, [("B0TESTA", "p-a", "2026-01-01T00:00:00+00:00", "commentary")]
        )
        source = _source({"p-a": [_leg("vidA", "2026-01-02T00:00:00+00:00")]})

        video = await find_latest(source, tmp_path, ["commentary"])

        assert video is not None
        assert video.url == "https://www.youtube.com/shorts/vidA"

    @pytest.mark.req("REQ-PUB-200")
    @pytest.mark.asyncio
    async def test_an_unreadable_post_is_skipped(self, tmp_path, caplog):
        _history(
            tmp_path,
            [
                ("B0TESTA", "p-a", "2026-01-01T00:00:00+00:00", "commentary"),
                ("B0TESTB", "p-b", "2026-01-02T00:00:00+00:00", "commentary"),
            ],
        )

        def legs(pid: str) -> list[dict[str, Any]]:
            if pid == "p-b":
                raise RuntimeError("502")
            return [_leg("vidA", "2026-01-02T00:00:00+00:00")]

        source = AsyncMock()
        source.get_post_platforms = AsyncMock(side_effect=legs)

        with caplog.at_level(logging.WARNING):
            video = await find_latest(source, tmp_path, ["commentary"])

        assert video is not None and video.video_id == "vidA"
        assert "p-b unreadable" in caplog.text


@pytest.mark.unit
class TestTheTitle:
    @pytest.mark.req("REQ-PUB-202")
    def test_the_template_is_filled(self):
        assert entry_title("New: {title}", "Short one", 80) == "New: Short one"

    @pytest.mark.req("REQ-PUB-202")
    def test_a_long_title_is_cut_with_an_ellipsis(self):
        title = entry_title("{title}", "x" * 50, 20)

        assert title == "x" * 17 + "..."
        assert len(title) == 20


@pytest.mark.unit
class TestTheUpdate:
    @pytest.fixture
    def outputs(self, tmp_path: Path) -> Path:
        _history(
            tmp_path, [("B0TESTA", "p-a", "2026-01-01T00:00:00+00:00", "commentary")]
        )
        return tmp_path

    @pytest.fixture
    def source(self) -> AsyncMock:
        return _source(
            {"p-a": [_leg("vidA", "2026-01-02T00:00:00+00:00", title="Fresh video")]}
        )

    @pytest.mark.req("REQ-PUB-204")
    @pytest.mark.asyncio
    async def test_an_entry_already_on_the_video_is_not_edited(self, outputs, source):
        provider = _provider([_entry("https://www.youtube.com/shorts/vidA")])

        outcome = await update_latest_link(source, provider, _config(), outputs)

        assert outcome == "current"
        provider.edit_link.assert_not_awaited()

    @pytest.mark.req("REQ-PUB-202", "REQ-PUB-205")
    @pytest.mark.asyncio
    async def test_a_stale_entry_is_edited_in_place(self, outputs, source):
        provider = _provider([_entry("https://www.youtube.com/shorts/old")])

        outcome = await update_latest_link(
            source, provider, _config(title_template="Latest: {title}"), outputs
        )

        assert outcome == "updated"
        provider.edit_link.assert_awaited_once_with(
            LINK_ID, "Latest: Fresh video", "https://www.youtube.com/shorts/vidA"
        )
        provider.add_link.assert_not_awaited()
        provider.delete_link.assert_not_awaited()

    @pytest.mark.req("REQ-PUB-207")
    @pytest.mark.asyncio
    async def test_the_dry_run_edits_nothing(self, outputs, source, caplog):
        provider = _provider([_entry("https://www.youtube.com/shorts/old")])

        with caplog.at_level(logging.INFO):
            outcome = await update_latest_link(
                source, provider, _config(), outputs, dry_run=True
            )

        assert outcome == "dry-run"
        provider.edit_link.assert_not_awaited()
        assert "would change" in caplog.text
        assert not durable_state_path(outputs, STATE_FILE).exists()

    @pytest.mark.req("REQ-PUB-206")
    @pytest.mark.asyncio
    async def test_an_unset_link_id_warns_and_calls_nothing(
        self, outputs, source, caplog
    ):
        provider = _provider([])

        with caplog.at_level(logging.WARNING):
            outcome = await update_latest_link(
                source, provider, _config(link_id=None), outputs
            )

        assert outcome == "no-link-id"
        assert "link_id is not set" in caplog.text
        source.get_post_platforms.assert_not_awaited()
        provider.list_links.assert_not_awaited()

    @pytest.mark.req("REQ-PUB-204")
    @pytest.mark.asyncio
    async def test_an_entry_past_the_list_window_is_compared_with_the_last_set(
        self, outputs, source
    ):
        provider = _provider([_entry("https://www.youtube.com/shorts/old")])
        provider.list_links = AsyncMock(return_value=[])

        first = await update_latest_link(source, provider, _config(), outputs)
        second = await update_latest_link(source, provider, _config(), outputs)

        assert (first, second) == ("updated", "current")
        provider.edit_link.assert_awaited_once()

    @pytest.mark.req("REQ-PUB-200")
    @pytest.mark.asyncio
    async def test_switched_off_it_calls_nothing(self, outputs, source):
        provider = _provider([])

        outcome = await update_latest_link(
            source, provider, _config(enabled=False), outputs
        )

        assert outcome == "off"
        source.get_post_platforms.assert_not_awaited()
        provider.authenticate.assert_not_awaited()


@pytest.mark.unit
class TestTheSweepHook:
    @pytest.mark.req("REQ-PUB-206")
    @pytest.mark.asyncio
    async def test_a_deleted_entry_warns_and_the_sweep_goes_on(self, tmp_path, caplog):
        _history(
            tmp_path, [("B0TESTA", "p-a", "2026-01-01T00:00:00+00:00", "commentary")]
        )
        client = _source({"p-a": [_leg("vidA", "2026-01-02T00:00:00+00:00")]})
        client.list_posts = AsyncMock(return_value=[])
        provider = _provider([])
        provider.edit_link = AsyncMock(side_effect=RuntimeError("404 link"))

        with (
            patch(
                "src.publisher.link_in_bio.manager.create_link_in_bio_provider",
                return_value=provider,
            ),
            caplog.at_level(logging.WARNING),
        ):
            await run_delivery_sweep(
                client, DeliverySweepConfig(limit=5), tmp_path, _config()
            )

        assert "Latest link update failed: 404 link" in caplog.text

    @pytest.mark.req("REQ-PUB-208")
    @pytest.mark.asyncio
    async def test_it_runs_with_the_per_product_adds_off(self, tmp_path):
        _history(
            tmp_path, [("B0TESTA", "p-a", "2026-01-01T00:00:00+00:00", "commentary")]
        )
        client = _source({"p-a": [_leg("vidA", "2026-01-02T00:00:00+00:00")]})
        provider = _provider([_entry("https://www.youtube.com/shorts/old")])
        config = _config()
        assert config.enabled is False

        with patch(
            "src.publisher.link_in_bio.manager.create_link_in_bio_provider",
            return_value=provider,
        ):
            await update_latest_link_safe(client, config, tmp_path)

        provider.edit_link.assert_awaited_once()

    @pytest.mark.req("REQ-PUB-208")
    @pytest.mark.asyncio
    async def test_the_per_product_adds_on_do_not_turn_it_on(self, tmp_path):
        client = _source({})
        config = LinkInBioConfig(enabled=True)

        with patch(
            "src.publisher.link_in_bio.manager.create_link_in_bio_provider"
        ) as factory:
            await update_latest_link_safe(client, config, tmp_path)

        factory.assert_not_called()
        client.get_post_platforms.assert_not_awaited()

    @pytest.mark.req("REQ-PUB-204")
    def test_every_sweep_call_passes_the_link_in_bio_config(self):
        calls = []
        for path in ("src/publisher/late/cli.py", "src/pipeline/phases/publishing.py"):
            tree = ast.parse((REPO / path).read_text())
            calls += [
                node
                for node in ast.walk(tree)
                if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "run_delivery_sweep"
            ]
        assert len(calls) == 5
        for call in calls:
            assert len(call.args) == 4
            assert ast.unparse(call.args[3]).endswith("link_in_bio_config")

    @pytest.mark.req("REQ-PUB-204")
    def test_the_analytics_sweep_runs_it(self):
        tree = ast.parse((REPO / "src/publisher/late/cli.py").read_text())
        func = next(
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.AsyncFunctionDef) and n.name == "cmd_analytics"
        )
        names = {
            n.func.id
            for n in ast.walk(func)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
        }
        assert "update_latest_link_safe" in names


@pytest.mark.unit
class TestTheRecordAndTheLeg:
    @pytest.mark.req("REQ-PUB-200")
    def test_the_history_row_keeps_the_kind(self, tmp_path):
        from src.publisher.tracking import load_tracking, record_publish

        (tmp_path / "B0TESTA").mkdir()
        (tmp_path / "B0TESTA" / "data.json").write_text(
            json.dumps({"topic": "x", "topic_kind": "commentary"})
        )
        record_publish("B0TESTA", "youtube", "p-a", tmp_path)
        record_publish("B0TESTB", "youtube", "p-b", tmp_path)

        rows = load_tracking(tmp_path)["posts"]
        assert rows["B0TESTA:youtube"]["content_kind"] == "commentary"
        assert "content_kind" not in rows["B0TESTB:youtube"]

    @pytest.mark.req("REQ-PUB-201", "REQ-PUB-202")
    @pytest.mark.asyncio
    async def test_the_leg_carries_its_title_and_live_time(self):
        from late.models import PostGetResponse

        from src.publisher.late.client import LatePublisher

        resp = PostGetResponse.model_validate(
            {
                "post": {
                    "_id": "p1",
                    "platforms": [
                        {
                            "platform": "youtube",
                            "accountId": "acc",
                            "platformPostId": "vidA",
                            "status": "published",
                            "publishedAt": "2026-01-02T09:00:00Z",
                            "platformSpecificData": {"title": " Fresh video "},
                        },
                        {
                            "platform": "tiktok",
                            "accountId": "acc",
                            "status": "scheduled",
                        },
                    ],
                }
            }
        )
        pub = LatePublisher(api_key="test")  # noqa: S106 - test stub
        with patch.object(pub, "_posts_get_safe", return_value=resp):
            legs = await pub.get_post_platforms("p1")

        assert legs[0]["title"] == "Fresh video"
        assert legs[0]["published_at"].startswith("2026-01-02T09:00:00")
        assert (legs[1]["title"], legs[1]["published_at"]) == (None, None)


@pytest.mark.unit
class TestTheConfig:
    @pytest.mark.req("REQ-PUB-209")
    def test_the_shipped_config_leaves_it_off_without_an_id(self, monkeypatch):
        from src.publisher.config import load_publisher_config

        monkeypatch.setenv("LATE_API_KEY", "sk_live_" + "0" * 48)
        config = load_publisher_config(str(REPO / "config" / "publisher.yaml"))

        latest = config.link_in_bio_config.latest
        assert (latest.enabled, latest.link_id) == (False, None)
        assert latest.kinds == ["commentary"]

    @pytest.mark.req("REQ-PUB-200")
    def test_the_nested_section_arrives(self, tmp_path, monkeypatch):
        from src.publisher.config import load_publisher_config

        monkeypatch.setenv("LATE_API_KEY", "sk_live_" + "0" * 48)
        yaml = tmp_path / "publisher.yaml"
        yaml.write_text(
            "link_in_bio:\n"
            "  enabled: false\n"
            "  latest:\n"
            "    enabled: true\n"
            "    link_id: 12345\n"
            "    kinds: [Commentary, reply]\n"
            "    title_template: 'New: {title}'\n"
        )

        latest = load_publisher_config(str(yaml)).link_in_bio_config.latest

        assert latest.enabled is True
        assert latest.link_id == "12345"
        assert latest.kinds == ["commentary", "reply"]
        assert latest.title_template == "New: {title}"

    @pytest.mark.req("REQ-PUB-160", "REQ-PUB-200")
    @pytest.mark.parametrize(
        "latest",
        [
            "  latest: false\n",
            "  latest:\n    enabled: 'true'\n",
            "  latest:\n    kind: [commentary]\n",
            "  latest:\n    title_template: Latest video\n",
        ],
    )
    def test_a_bad_section_stops_the_load(self, tmp_path, monkeypatch, latest):
        from src.publisher.config import load_publisher_config

        monkeypatch.setenv("LATE_API_KEY", "sk_live_" + "0" * 48)
        yaml = tmp_path / "publisher.yaml"
        yaml.write_text("link_in_bio:\n  max_links: 30\n" + latest)

        with pytest.raises(ValueError, match="link_in_bio.latest"):
            load_publisher_config(str(yaml))

    @pytest.mark.req("REQ-PUB-200")
    def test_the_siblings_survive_a_good_section(self, tmp_path, monkeypatch):
        from src.publisher.config import load_publisher_config

        monkeypatch.setenv("LATE_API_KEY", "sk_live_" + "0" * 48)
        yaml = tmp_path / "publisher.yaml"
        yaml.write_text("link_in_bio:\n  max_links: 30\n  latest:\n    link_id: 7\n")

        config = load_publisher_config(str(yaml)).link_in_bio_config

        assert (config.max_links, config.latest.link_id) == (30, "7")

    @pytest.mark.req("REQ-PUB-200")
    @pytest.mark.parametrize(
        "bad",
        [
            {"enabled": "yes"},
            {"kinds": "commentary"},
            {"kinds": []},
            {"title_template": "Latest video"},
        ],
    )
    def test_a_bad_value_is_refused(self, bad):
        with pytest.raises(ValueError, match="link_in_bio.latest"):
            LinkInBioLatestConfig(**bad)

    @pytest.mark.req("REQ-PUB-207")
    def test_the_command_parses(self):
        from src.publisher.late.cli import build_argument_parser

        args = build_argument_parser().parse_args(
            ["link-in-bio", "latest", "--dry-run"]
        )

        assert (args.command, args.link_in_bio_command, args.dry_run) == (
            "link-in-bio",
            "latest",
            True,
        )
