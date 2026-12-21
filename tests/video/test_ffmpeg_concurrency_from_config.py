"""A render takes its FFmpeg concurrency limit from the config.

`optimization_settings.async_ffmpeg_max_concurrent` was declared and
documented, but the semaphore was built at import with a fixed limit, so the
key changed nothing. This runs the producer's entry point far enough to see
the limit applied, for the producer CLI and the batch alike.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest

from src.scraper.amazon.models import ProductData
from src.utils.async_io import ffmpeg_semaphore
from src.video.config import load_video_config_modular
from src.video.config.core_models import OptimizationSettings
from src.video.producer import orchestration


@pytest.mark.req("REQ-OPS-039")
async def test_a_render_applies_the_configured_limit(tmp_path) -> None:
    config = load_video_config_modular()
    config.global_output_root_path = tmp_path
    config.optimization_settings = OptimizationSettings.model_validate(
        {"async_ffmpeg_max_concurrent": 1}
    )
    before = ffmpeg_semaphore.limit
    product = ProductData(title="Desk lamp", price="", url="", platform="test")

    try:
        with patch.object(
            orchestration, "PipelineContext", side_effect=RuntimeError("stop")
        ):
            await orchestration.create_video_for_product(
                config, product, "slideshow_images1", {}, None, False, False, None
            )
        assert ffmpeg_semaphore.limit == 1
    finally:
        ffmpeg_semaphore.set_limit(before)


def test_the_default_keeps_four() -> None:
    assert OptimizationSettings.model_validate({}).async_ffmpeg_max_concurrent == 4


@pytest.mark.req("REQ-OPS-039")
async def test_a_render_applies_the_transcode_limit(tmp_path) -> None:
    from src.utils.async_io import transcode_semaphore

    config = load_video_config_modular()
    config.global_output_root_path = tmp_path
    config.optimization_settings = OptimizationSettings.model_validate(
        {"async_transcode_max_concurrent": 1}
    )
    before = transcode_semaphore.limit
    product = ProductData(title="Desk lamp", price="", url="", platform="test")
    try:
        with patch.object(
            orchestration, "PipelineContext", side_effect=RuntimeError("stop")
        ):
            await orchestration.create_video_for_product(
                config, product, "slideshow_images1", {}, None, False, False, None
            )
        assert transcode_semaphore.limit == 1
    finally:
        transcode_semaphore.set_limit(before)
    assert OptimizationSettings.model_validate({}).async_transcode_max_concurrent == 2


@pytest.mark.req("REQ-OPS-039")
async def test_no_more_than_the_transcode_limit_run_at_once(
    tmp_path, monkeypatch
) -> None:
    """Four clips normalized together run two transcodes at a time."""
    import asyncio
    import shutil

    from src.utils.async_io import AsyncSemaphore
    from src.video.assembler import core

    if shutil.which("ffprobe") is None:
        pytest.skip("no ffprobe")
    clips = []
    for i in range(4):
        clip = tmp_path / f"clip{i}.mp4"
        proc = await asyncio.create_subprocess_exec(
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=64x112:r=60:d=0.2",
            "-pix_fmt",
            "yuv420p",
            str(clip),
        )
        await proc.wait()
        clips.append(clip)
    running = peak = calls = 0

    async def slow(_cmd: list[str]) -> tuple[int, bytes]:
        nonlocal running, peak, calls
        calls += 1
        running += 1
        peak = max(peak, running)
        await asyncio.sleep(0.05)
        running -= 1
        return 1, b"stopped by the test"

    # A fresh limit: the module's semaphore may be bound to another test's loop.
    monkeypatch.setattr(core, "transcode_semaphore", AsyncSemaphore(2))
    assembler = core.VideoAssembler.__new__(core.VideoAssembler)
    assembler.config = load_video_config_modular()
    assembler.ffprobe_path = "ffprobe"
    assembler.ffmpeg_path = "ffmpeg"
    assembler.debug_mode = False
    with patch.object(core, "_run_transcode", slow):
        await asyncio.gather(
            *[assembler._normalize_video_format(c, tmp_path / "cache") for c in clips]
        )
    # Every clip reached a transcode: none failed its wait and fell back.
    assert calls == 4
    assert peak == 2
