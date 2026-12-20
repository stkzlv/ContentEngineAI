"""The voiceover silence trim removes silence only, never speech (REQ-CNT-143)."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from src.video.config import load_video_config_modular
from src.video.config.audio_models import AudioProcessingSettings
from src.video.vocal_events import silence_trim_filter

pytestmark = [
    pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg"),
    pytest.mark.req("REQ-CNT-143"),
]


def _duration(path: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration"]
        + ["-of", "csv=p=0", str(path)],
        check=True,
        capture_output=True,
        text=True,
    )
    return float(out.stdout)


def _trimmed(tmp_path: Path, settings: AudioProcessingSettings) -> float:
    """Half a second of silence, one second of tone, half a second of silence."""
    src, out = tmp_path / "in.wav", tmp_path / "out.wav"
    silence = "anullsrc=r=24000:cl=mono:d=0.5"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", silence]
        + ["-f", "lavfi", "-i", "sine=f=440:r=24000:d=1"]
        + ["-f", "lavfi", "-i", silence, "-filter_complex"]
        + ["[0][1][2]concat=n=3:v=0:a=1", "-y", str(src)],
        check=True,
    )
    _, chain = silence_trim_filter(
        settings.silence_threshold_db, settings.silence_min_duration_sec
    )
    subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(src), "-af", chain, "-y", str(out)],
        check=True,
    )
    return _duration(out)


def test_the_default_trim_keeps_every_bit_of_speech(tmp_path):
    assert _trimmed(tmp_path, AudioProcessingSettings()) == pytest.approx(1.0, abs=0.03)


def test_the_bundled_trim_keeps_every_bit_of_speech(tmp_path):
    bundled = load_video_config_modular().audio_processing
    assert bundled is not None
    assert _trimmed(tmp_path, bundled) == pytest.approx(1.0, abs=0.03)


def test_a_window_still_cuts_speech_where_it_is_set(tmp_path):
    """The window stays a knob: a value above 0 discards that much at each end."""
    settings = AudioProcessingSettings(silence_min_duration_sec=0.1)
    assert _trimmed(tmp_path, settings) == pytest.approx(0.8, abs=0.03)


def test_a_negative_window_is_refused():
    with pytest.raises(ValueError):
        AudioProcessingSettings(silence_min_duration_sec=-0.1)
