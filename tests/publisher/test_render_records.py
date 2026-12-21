"""Render records kept by cleanup (design 0050).

A successful render keeps its timing files out of `temp/` (REQ-VID-203);
cleanup copies a small record before deleting the directory (REQ-PUB-211,
REQ-PUB-212); the `records` command lists and prunes them (REQ-PUB-213); a
reply reads its parent from the record once the directory is gone
(REQ-VID-199).
"""

from __future__ import annotations

import json
import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from src.publisher.cleanup import CleanupManager
from src.publisher.models import CleanupConfig, Platform
from src.utils.render_record import (
    KEPT_DIR,
    MANIFEST,
    keep_render_files,
    list_records,
    records_root,
)

PRODUCT = "B0TEST0955"
VIDEO = f"video_{PRODUCT}_slideshow.mp4"
WORDS = "whisper_transcript.json"
COMMAND = f"video_{PRODUCT}_slideshow_ffmpeg_command.log"


def render(outputs: Path, kind: str | None = "tutorial") -> Path:
    """A product directory as a successful normal render leaves it."""
    product = outputs / PRODUCT
    (product / "images").mkdir(parents=True)
    (product / "images" / "1.jpg").write_bytes(b"i" * 4096)
    (product / VIDEO).write_bytes(b"v" * 2048)
    data = {"title": "Why ports differ", "topic": "Why ports differ"}
    if kind:
        data["topic_kind"] = kind
    (product / "data.json").write_text(json.dumps(data))
    (product / "script.json").write_text(json.dumps({"script": "Ports differ."}))
    temp = product / "temp"
    temp.mkdir()
    (temp / WORDS).write_text("[]")
    (temp / COMMAND).write_text("ffmpeg -i ...")
    (temp / "voiceover.wav").write_bytes(b"a" * 1024)
    keep_render_files(product, temp)
    shutil.rmtree(temp)
    return product


def manager(outputs: Path, **overrides) -> CleanupManager:
    settings = {
        "enabled": True,
        "verify_before_delete": False,
        "keep_published_days": 0,
        "archive_dir": outputs / "archive",
        "keep_record": True,
        **overrides,
    }
    return CleanupManager(outputs, CleanupConfig(**settings), MagicMock())


def kept(outputs: Path) -> Path:
    return records_root(outputs / "archive") / PRODUCT


@pytest.mark.req("REQ-VID-203")
class TestTheRenderKeepsItsFiles:
    def test_the_timings_leave_temp(self, tmp_path):
        product = render(tmp_path)
        names = sorted(p.name for p in (product / KEPT_DIR).iterdir())
        assert names == sorted([WORDS, COMMAND])

    def test_the_fact_check_record_is_kept(self, tmp_path):
        """REQ-CNT-205: the claims' grades stay with the render."""
        product = tmp_path / PRODUCT
        temp = product / "temp"
        temp.mkdir(parents=True)
        (temp / "script_fact_check.json").write_text('{"claims": []}')
        keep_render_files(product, temp)
        assert (product / KEPT_DIR / "script_fact_check.json").is_file()

    def test_a_re_render_replaces_the_kept_files(self, tmp_path):
        product = render(tmp_path)
        temp = product / "temp"
        temp.mkdir()
        (temp / COMMAND).write_text("ffmpeg -i ...")
        keep_render_files(product, temp)
        assert not (product / KEPT_DIR / WORDS).exists()


@pytest.mark.req("REQ-PUB-211")
class TestCleanupKeepsARecord:
    async def test_the_record_holds_the_video_and_the_word_timings(self, tmp_path):
        render(tmp_path)
        result = await manager(tmp_path).cleanup(PRODUCT, [Platform.YOUTUBE])

        assert result["success"] is True
        assert not (tmp_path / PRODUCT).exists()
        record = kept(tmp_path)
        assert (record / VIDEO).is_file()
        assert (record / KEPT_DIR / WORDS).is_file()
        assert not (record / "images").exists()
        assert not (record / "temp" / "voiceover.wav").exists()
        manifest = json.loads((record / MANIFEST).read_text())
        assert manifest["kind"] == "tutorial"
        audit = json.loads((tmp_path / "cleanup_audit.json").read_text())
        assert audit["cleanups"][-1]["record_path"] == str(record)

    async def test_off_keeps_nothing(self, tmp_path):
        render(tmp_path)
        await manager(tmp_path, keep_record=False).cleanup(PRODUCT, [Platform.YOUTUBE])
        assert not kept(tmp_path).exists()


@pytest.mark.req("REQ-PUB-212")
class TestTheRecordGuards:
    async def test_a_kind_not_listed_keeps_no_record(self, tmp_path):
        render(tmp_path, kind="tutorial")
        result = await manager(tmp_path, record_kinds=["commentary"]).cleanup(
            PRODUCT, [Platform.YOUTUBE]
        )
        assert result["success"] is True
        assert not kept(tmp_path).exists()

    async def test_a_listed_kind_keeps_one(self, tmp_path):
        render(tmp_path, kind="commentary")
        await manager(tmp_path, record_kinds=["Commentary"]).cleanup(
            PRODUCT, [Platform.YOUTUBE]
        )
        assert kept(tmp_path).is_dir()

    async def test_an_unreadable_kind_keeps_one(self, tmp_path):
        product = render(tmp_path)
        (product / "data.json").write_text("{not json")
        await manager(tmp_path, record_kinds=["commentary"]).cleanup(
            PRODUCT, [Platform.YOUTUBE]
        )
        assert kept(tmp_path).is_dir()

    async def test_a_failed_copy_keeps_the_directory(self, tmp_path):
        render(tmp_path)
        with patch("src.utils.render_record.shutil.copy2", side_effect=OSError("full")):
            result = await manager(tmp_path).cleanup(PRODUCT, [Platform.YOUTUBE])

        assert result["success"] is False
        assert (tmp_path / PRODUCT / VIDEO).is_file()
        assert not kept(tmp_path).exists()
        assert not any((tmp_path / "archive" / "records").iterdir())

    async def test_a_record_without_the_video_keeps_the_directory(self, tmp_path):
        product = render(tmp_path)
        (product / VIDEO).unlink()
        result = await manager(tmp_path).cleanup(PRODUCT, [Platform.YOUTUBE])

        assert result["success"] is False
        assert "final video" in str(result["message"])
        assert product.exists()

    async def test_the_dry_run_names_the_record_and_its_size(self, tmp_path, caplog):
        render(tmp_path)
        caplog.set_level("INFO")
        result = await manager(tmp_path).cleanup(
            PRODUCT, [Platform.YOUTUBE], dry_run=True
        )

        assert "keeping a record of 5 files" in str(result["message"])
        assert f"{KEPT_DIR}/{WORDS}" in caplog.text
        assert (tmp_path / PRODUCT).exists()
        assert not kept(tmp_path).exists()


class TestTheConfig:
    def test_the_keys_are_read(self):
        from src.publisher.config import _parse_schedule_and_cleanup_config

        parsed = _parse_schedule_and_cleanup_config(
            {
                "cleanup": {
                    "keep_record": True,
                    "record_files": ["video_*.mp4"],
                    "record_kinds": ["commentary"],
                }
            }
        )["cleanup_config"]
        assert parsed.keep_record is True
        assert parsed.record_files == ["video_*.mp4"]
        assert parsed.record_kinds == ["commentary"]

    def test_a_bad_sibling_does_not_turn_the_record_off(self):
        """The fallback keeps `keep_record`, or a typo deletes unrecorded."""
        from src.publisher.config import _parse_schedule_and_cleanup_config

        parsed = _parse_schedule_and_cleanup_config(
            {"cleanup": {"keep_record": True, "record_kinds": "commentary"}}
        )["cleanup_config"]
        assert parsed.keep_record is True


def write_record(root: Path, record_id: str, days_ago: int | None) -> Path:
    path = root / record_id
    path.mkdir(parents=True)
    manifest: dict = {"kind": "tutorial", "size_bytes": 1024}
    if days_ago is not None:
        manifest["kept_at"] = (datetime.now(UTC) - timedelta(days=days_ago)).isoformat()
    (path / MANIFEST).write_text(json.dumps(manifest))
    return path


@pytest.mark.req("REQ-PUB-213")
class TestTheRecordsCommand:
    def _run(self, tmp_path, argv):
        from src.publisher.late.cli import build_argument_parser, cmd_records

        args = build_argument_parser().parse_args(["records", *argv])
        config = SimpleNamespace(
            cleanup_config=CleanupConfig(archive_dir=tmp_path / "archive")
        )
        cmd_records(args, config)

    def test_it_lists_the_records(self, tmp_path, caplog):
        root = records_root(tmp_path / "archive")
        write_record(root, "B0TEST0001", 3)
        caplog.set_level("INFO")
        self._run(tmp_path, [])
        assert "B0TEST0001" in caplog.text
        assert "Records: 1" in caplog.text

    def test_prune_needs_confirm(self, tmp_path):
        with pytest.raises(SystemExit):
            self._run(tmp_path, ["--prune-days", "30"])

    def test_a_dry_run_removes_nothing(self, tmp_path):
        root = records_root(tmp_path / "archive")
        old = write_record(root, "B0TEST0001", 40)
        self._run(tmp_path, ["--prune-days", "30", "--dry-run"])
        assert old.exists()

    def test_it_removes_only_old_records(self, tmp_path):
        root = records_root(tmp_path / "archive")
        old = write_record(root, "B0TEST0001", 40)
        new = write_record(root, "B0TEST0002", 3)
        undated = write_record(root, "B0TEST0003", None)
        self._run(tmp_path, ["--prune-days", "30", "--confirm"])
        assert not old.exists()
        assert new.exists() and undated.exists()
        assert [r.record_id for r in list_records(root)] == [
            "B0TEST0002",
            "B0TEST0003",
        ]


@pytest.mark.req("REQ-VID-199")
async def test_a_reply_reads_a_cleaned_parent_from_its_record(tmp_path):
    from src.video.producer.topic_input import build_reply_product

    render(tmp_path)
    state = tmp_path / "state"
    state.mkdir()
    row = {"platform": "youtube", "post_id": "p1", "product_id": PRODUCT}
    (state / "publish_history.json").write_text(
        json.dumps({"posts": {f"{PRODUCT}:youtube": row}})
    )
    await manager(tmp_path).cleanup(PRODUCT, [Platform.YOUTUBE])
    assert not (tmp_path / PRODUCT).exists()

    reply = build_reply_product("Does it work on USB-A?", PRODUCT, tmp_path)

    assert "Why ports differ" in reply.description
    assert "What that video said: Ports differ." in reply.description


@pytest.mark.req("REQ-VID-203")
def test_the_producer_keeps_the_files_before_cleaning_up() -> None:
    import inspect

    from src.video.producer import orchestration

    source = inspect.getsource(orchestration)
    keep = source.index("keep_render_files(")
    clean = source.index('cleanup_temp_dirs(run_paths["intermediate_base"])')
    assert keep < clean


@pytest.mark.req("REQ-PUB-211")
class TestRecordFilesStayInside:
    @pytest.mark.parametrize("pattern", ["../state/*.json", "/abs/*.json", "a/../../x"])
    def test_a_pattern_leaving_the_directory_is_refused(self, pattern):
        with pytest.raises(ValueError, match="inside the product directory"):
            CleanupConfig(record_files=["video_*.mp4", pattern])

    def test_a_misspelt_kind_is_warned(self, caplog):
        caplog.set_level("WARNING")
        CleanupConfig(record_kinds=["tutorials", "commentary"])
        assert "tutorials" in caplog.text
        assert "commentary" not in caplog.text.split("known kinds")[0]


@pytest.mark.req("REQ-VID-199")
def test_a_relative_archive_dir_is_found_under_the_project_root(tmp_path):
    from src.utils import render_record

    kept_dir = records_root(tmp_path / "rel" / "archive") / PRODUCT
    kept_dir.mkdir(parents=True)
    with (
        patch.object(
            render_record, "configured_archive_dir", return_value=Path("rel/archive")
        ),
        patch.object(render_record, "get_project_root", return_value=tmp_path),
    ):
        found = render_record.find_kept_record(tmp_path / "outputs", PRODUCT)
    assert found == kept_dir


@pytest.mark.req("REQ-VID-203")
def test_a_debug_render_replaces_the_kept_files_too() -> None:
    """A debug run keeps temp/, but an older render's record/ must not stay."""
    import inspect

    from src.video.producer import orchestration

    source = inspect.getsource(orchestration)
    debug = source.index("elif debug_mode:")
    assert "keep_render_files(" in source[debug : source.index("elif skipped_run")]


@pytest.mark.req("REQ-VID-203")
def test_a_step_run_leaves_the_kept_files_alone() -> None:
    """A --step run's temp/ holds one step's files, not the render's."""
    import inspect
    import re

    from src.video.producer import orchestration

    source = inspect.getsource(orchestration)
    calls = [m.start() for m in re.finditer(r"keep_render_files\(", source)]
    assert len(calls) == 2
    for call in calls:
        guard = source.rfind("\n                if ", 0, call)
        assert "not debug_step_target" in source[guard:call]
