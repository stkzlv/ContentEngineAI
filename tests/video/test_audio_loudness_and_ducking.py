"""The finished mix is mastered to a loudness target, and can duck under voice.

Before this, nothing in the pipeline normalized loudness: `amix` ran with
`normalize=0` and the master level was whatever the fixed voiceover and music
gains happened to sum to. Two real renders measured -17.4 and -17.6 LUFS
integrated against a -14 target, with true peaks of -0.1 and -0.2 dBFS.

That pairing is the reason a fixed gain adjustment is the wrong fix: the mix
was quiet on average *and* nearly touching full scale, so raising the level
would clip and limiting alone would leave it quiet. `loudnorm` (EBU R128)
moves both at once, which is what these tests assert against real audio rather
than against the filter string.

The ducking half is off by default. `sidechaincompress` attenuates the music
while narration plays; it never boosts above the base level, so it is one half
of "music breathes in the gaps" and the config comment says so.
"""

from __future__ import annotations

import itertools
import re
import shutil
import subprocess
import warnings
from pathlib import Path

import pytest

from src.video.assembler.audio_builder import AudioFilterBuilder

pytestmark = pytest.mark.skipif(
    shutil.which("ffmpeg") is None, reason="ffmpeg not installed"
)


_FIXTURE_SEC = 12.0
_DURATION_SLACK_SEC = 0.25


def _config():
    from src.video.config import load_video_config_modular

    return load_video_config_modular()


def _duration(path: Path) -> float:
    probe = ["ffprobe", "-v", "error", "-show_entries", "format=duration"]
    proc = subprocess.run(
        [*probe, "-of", "csv=p=0", str(path)], capture_output=True, text=True
    )
    try:
        return float(proc.stdout.strip())
    except ValueError:
        return 0.0


def _run(args: list[str], out: Path | None = None, seconds: float = 0.0) -> None:
    """Run ffmpeg; with `out`, fail unless it holds `seconds` of audio.

    A fixture file once came out short with exit 0, and the failure surfaced
    later in a measurement that read past its end (#801). Checking each file
    where it is written names the command that produced it.
    """
    proc = subprocess.run(args, capture_output=True, text=True)
    command = " ".join(args)
    if proc.returncode != 0:
        raise AssertionError(
            f"ffmpeg exit {proc.returncode}: {command}\n{proc.stderr[-2000:]}"
        )
    if out is None:
        return
    got = _duration(out)
    if got < seconds - _DURATION_SLACK_SEC:
        raise AssertionError(
            f"{out.name} is {got:.2f}s, expected {seconds:.2f}s (ffmpeg exit 0, "
            f"#801): {command}\n{proc.stderr[-2000:]}"
        )


def _tone(path: Path, freq: int, gain_db: float, duration: float = 12.0) -> Path:
    """A sine at `gain_db` relative to full scale.

    lavfi's `sine` is about 18 dB below full scale before any gain, so the
    `+18dB` here is what makes `gain_db` mean what it says. Without it a
    fixture asking for -3 dB produced a -21 dBFS peak, and the true-peak test
    below passed against unnormalised audio -- it was measuring a signal that
    was never near the ceiling it claims to defend.
    """
    _run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency={freq}:duration={duration}:sample_rate=44100",
            "-af",
            f"volume=18dB,volume={gain_db}dB",
            str(path),
        ],
        path,
        duration,
    )
    return path


def _voice_with_a_gap(path: Path) -> Path:
    """Narration that stops between t=4 and t=8.

    A duck needs a voice-free stretch to release into.

    Driven near full scale, like `_tone`, because duck depth is a function of
    how far the key sits above the threshold. This fixture originally used
    lavfi's stock sine level and so sat about 21 dB below real narration,
    which made every measured depth roughly half of what the same settings
    give on a real voiceover.
    """
    _run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=200:duration=12:sample_rate=44100",
            "-af",
            "volume=18dB,volume=-6dB,volume=enable='between(t,4,8)':volume=0.0001",
            str(path),
        ],
        path,
        _FIXTURE_SEC,
    )
    return path


def _music_leg(filters: list[str], music: str, voice: str) -> tuple[list[str], str]:
    """The graph up to the mix, with the voice muted and mixed back in.

    Taking the music label alone and sending the voice to `anullsink` gave a
    file of a random length, 4.5 to 12 s over twelve runs of one command
    (#801). Mixed with the muted voice, the leg has the voice's length.
    """
    isolated = list(itertools.takewhile(lambda f: "amix" not in f, filters))
    isolated.append(f"{voice}volume=0[a_voice_muted]")
    isolated.append(
        f"[a_voice_muted]{music}amix=inputs=2:duration=first:"
        "dropout_transition=0:normalize=0[a_music_leg]"
    )
    return isolated, "[a_music_leg]"


def _render(tmp_path: Path, voice: Path, music: Path, filters, label) -> Path:
    out = tmp_path / "mixed.wav"
    _run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(voice),
            "-i",
            str(music),
            "-filter_complex",
            ";".join(filters),
            "-map",
            label,
            str(out),
        ],
        out,
        _FIXTURE_SEC,
    )
    return out


def _measure(args: list[str], pattern: str) -> float:
    """Run an ffmpeg measurement and return the number `pattern` captures.

    A run that died on a signal is retried once; any other miss fails with
    the return code and the end of stderr. The intermittent miss in #801 was
    a short input file, which `_run` reports where the file is written.
    """
    cmd = ["ffmpeg", "-hide_banner", "-nostats", *args, "-f", "null", "-"]
    for _ in range(2):
        proc = subprocess.run(cmd, capture_output=True, text=True)
        match = re.search(pattern, proc.stderr)
        if match:
            return float(match.group(1))
        if proc.returncode >= 0:
            break
        # Shown in pytest's warnings summary on a passing run, so a retried
        # kill still reaches #801.
        warnings.warn(
            f"ffmpeg died on signal {-proc.returncode}, retrying (#801)", stacklevel=2
        )
    raise AssertionError(
        f"no measurement (ffmpeg exit {proc.returncode}): {proc.stderr[-2000:]}"
    )


def _integrated_lufs(path: Path) -> float:
    return _measure(
        ["-i", str(path), "-af", "ebur128=peak=true"],
        r"Integrated loudness:\s*\n\s*I:\s*(-?[\d.]+)",
    )


def _true_peak_dbfs(path: Path) -> float:
    return _measure(
        ["-i", str(path), "-af", "ebur128=peak=true"],
        r"True peak:\s*\n\s*Peak:\s*(-?[\d.]+)",
    )


def _mean_dbfs(path: Path, start: float, end: float) -> float:
    return _measure(
        [
            "-v",
            "info",
            "-ss",
            str(start),
            "-to",
            str(end),
            "-i",
            str(path),
            "-af",
            "volumedetect",
        ],
        r"mean_volume:\s*(-?[\d.]+)",
    )


@pytest.mark.integration
class TestTheMixIsMasteredToTheTarget:
    def test_the_output_lands_on_the_configured_target(self, tmp_path):
        """The claim the feature exists to make, measured on real audio."""
        config = _config()
        voice = _tone(tmp_path / "voice.wav", 200, -18)
        music = _tone(tmp_path / "music.wav", 600, -12)
        filters, label = AudioFilterBuilder(config).build_audio_filters(0, 1, 12.0)

        measured = _integrated_lufs(_render(tmp_path, voice, music, filters, label))

        assert measured == pytest.approx(
            config.audio_settings.loudness_target_lufs, abs=1.0
        )

    def test_the_true_peak_stays_under_the_ceiling(self, tmp_path):
        """Renders measured -0.1 and -0.2 dBFS, above the -1 dBTP guidance.

        The fixture is driven near full scale on purpose. With lavfi's stock
        sine level this test passed on unnormalised audio, because the mix
        peaked at -18 dBFS and was never near the ceiling.
        """
        config = _config()
        voice = _tone(tmp_path / "voice.wav", 200, -3)
        music = _tone(tmp_path / "music.wav", 600, -3)
        filters, label = AudioFilterBuilder(config).build_audio_filters(0, 1, 12.0)

        peak = _true_peak_dbfs(_render(tmp_path, voice, music, filters, label))

        assert peak <= config.audio_settings.loudness_true_peak_db + 0.5

    def test_a_quiet_mix_is_brought_up_not_left_alone(self, tmp_path):
        """Guards against the filter being present but inert.

        A pass-through would leave this near -40 LUFS, and the target
        assertion above would be the only thing failing.
        """
        config = _config()
        voice = _tone(tmp_path / "voice.wav", 200, -35)
        music = _tone(tmp_path / "music.wav", 600, -40)
        filters, label = AudioFilterBuilder(config).build_audio_filters(0, 1, 12.0)

        measured = _integrated_lufs(_render(tmp_path, voice, music, filters, label))

        assert measured > -20.0

    def test_the_rate_is_resampled_back_off_192k(self, tmp_path):
        """`loudnorm` emits at 192 kHz whatever it was handed.

        Without the `aresample` the encoder negotiates a rate nobody chose.
        """
        config = _config()
        voice = _tone(tmp_path / "voice.wav", 200, -18)
        music = _tone(tmp_path / "music.wav", 600, -12)
        filters, label = AudioFilterBuilder(config).build_audio_filters(0, 1, 12.0)
        rendered = _render(tmp_path, voice, music, filters, label)

        probe = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "stream=sample_rate",
                "-of",
                "csv=p=0",
                str(rendered),
            ],
            capture_output=True,
            text=True,
            check=True,
        )

        assert probe.stdout.strip() == str(
            config.audio_settings.output_audio_sample_rate
        )

    def test_it_can_be_turned_off(self, tmp_path):
        config = _config()
        config.audio_settings.loudness_normalization_enabled = False
        filters, _ = AudioFilterBuilder(config).build_audio_filters(0, 1, 12.0)

        assert not any("loudnorm" in f for f in filters)

    def test_the_rate_still_applies_with_normalisation_off(self, tmp_path):
        """`output_audio_sample_rate` names an output property.

        It was emitted as a tail of the loudnorm filter, so switching
        normalisation off silently dropped the rate control with it and left
        the render at whatever the mix negotiated to, which was the TTS rate
        on the renders measured.
        """
        config = _config()
        config.audio_settings.loudness_normalization_enabled = False
        voice = _tone(tmp_path / "voice.wav", 200, -18)
        music = _tone(tmp_path / "music.wav", 600, -12)
        filters, label = AudioFilterBuilder(config).build_audio_filters(0, 1, 12.0)
        rendered = _render(tmp_path, voice, music, filters, label)

        probe = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "stream=sample_rate",
                "-of",
                "csv=p=0",
                str(rendered),
            ],
            capture_output=True,
            text=True,
            check=True,
        )

        assert probe.stdout.strip() == str(
            config.audio_settings.output_audio_sample_rate
        )


@pytest.mark.integration
class TestTheDuck:
    """Off by default, so these drive it explicitly."""

    def _ducked_music_only(self, tmp_path):
        config = _config()
        config.audio_settings.music_ducking_enabled = True
        config.audio_settings.loudness_normalization_enabled = False
        voice = _voice_with_a_gap(tmp_path / "voice.wav")
        music = _tone(tmp_path / "music.wav", 600, -12)
        filters, _ = AudioFilterBuilder(config).build_audio_filters(0, 1, 12.0)

        # The music leg alone, so the measured level is the duck and not the
        # narration sitting on top of it.
        isolated, label = _music_leg(filters, "[a_music_ducked]", "[a_voice_mix]")
        out = tmp_path / "music_ducked.wav"
        _run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                str(voice),
                "-i",
                str(music),
                "-filter_complex",
                ";".join(isolated),
                "-map",
                label,
                str(out),
            ],
            out,
            _FIXTURE_SEC,
        )
        return out

    def test_music_is_quieter_under_narration_than_in_the_gap(self, tmp_path):
        """The contract is that a duck happens, not that it is any depth.

        Asserted loosely on purpose, since the depth is four config fields
        away. The figure this fixture produces is not the one in the config
        table and should not be read as it: this compares speech against a
        pause on a synthetic voice and measures about 12 dB, where the table
        reports attenuation in a single window on a real voiceover and gives
        5.3 dB for the same settings.
        """
        ducked = self._ducked_music_only(tmp_path)

        under_voice = _mean_dbfs(ducked, 2.0, 3.5)
        in_the_gap = _mean_dbfs(ducked, 5.0, 7.5)

        assert in_the_gap - under_voice > 3.0

    def test_the_default_config_does_not_duck(self, tmp_path):
        """Enabling it changes the sound of every render, so it is opt-in."""
        filters, _ = AudioFilterBuilder(_config()).build_audio_filters(0, 1, 12.0)

        assert not any("sidechaincompress" in f for f in filters)

    def test_the_ducked_graph_is_accepted_end_to_end(self, tmp_path):
        """The isolation above drops the amix; this renders the real chain."""
        config = _config()
        config.audio_settings.music_ducking_enabled = True
        voice = _voice_with_a_gap(tmp_path / "voice.wav")
        music = _tone(tmp_path / "music.wav", 600, -12)
        filters, label = AudioFilterBuilder(config).build_audio_filters(0, 1, 12.0)

        rendered = _render(tmp_path, voice, music, filters, label)

        assert rendered.exists()

    def test_ducking_needs_both_tracks(self):
        """A voiceover with no music has nothing to duck, and vice versa."""
        config = _config()
        config.audio_settings.music_ducking_enabled = True
        builder = AudioFilterBuilder(config)

        voice_only, _ = builder.build_audio_filters(0, None, 12.0)
        music_only, _ = builder.build_audio_filters(None, 1, 12.0)

        assert not any("sidechaincompress" in f for f in voice_only)
        assert not any("sidechaincompress" in f for f in music_only)


@pytest.mark.unit
class TestTheChainShape:
    def test_normalisation_precedes_the_pad(self):
        """`apad` appends silence to reach the video duration.

        Normalising after it would be measuring the padding as programme.
        """
        filters, _ = AudioFilterBuilder(_config()).build_audio_filters(0, 1, 12.0)
        joined = ";".join(filters)

        assert joined.index("loudnorm") < joined.index("apad")

    def test_a_single_track_is_still_normalised(self):
        """There is no `amix` on this path, so it is easy to miss."""
        filters, label = AudioFilterBuilder(_config()).build_audio_filters(
            0, None, 12.0
        )

        assert any("loudnorm" in f for f in filters)
        assert label == "[a_final]"

    def test_no_audio_at_all_yields_no_label(self):
        filters, label = AudioFilterBuilder(_config()).build_audio_filters(
            None, None, 12.0
        )

        assert label == ""
        assert not any("loudnorm" in f for f in filters)


@pytest.mark.req("REQ-CNT-100")
def test_the_bundled_ceiling_leaves_room_for_the_aac_encode() -> None:
    """The encode adds about 0.2 dB; a -1.0 ceiling delivered -0.8 dBTP."""
    from src.video.config import load_video_config_modular

    ceiling = load_video_config_modular().audio_settings.loudness_true_peak_db
    assert ceiling + 0.2 < -1.0


@pytest.mark.unit
class TestTheMeasurementHelper:
    """#801: a killed ffmpeg is retried once; any other miss names its exit."""

    def _fake(self, monkeypatch, results):
        calls = []

        def run(cmd, **_):
            calls.append(cmd)
            code, err = results[len(calls) - 1]
            return subprocess.CompletedProcess(cmd, code, "", err)

        monkeypatch.setattr(subprocess, "run", run)
        return calls

    def test_a_killed_run_is_retried(self, monkeypatch):
        calls = self._fake(
            monkeypatch, [(-9, "Input #0"), (0, "mean_volume: -21.5 dB")]
        )
        with pytest.warns(UserWarning, match="signal 9"):
            assert _measure(["-i", "x"], r"mean_volume:\s*(-?[\d.]+)") == -21.5
        assert len(calls) == 2
        assert "-hide_banner" in calls[0]

    def test_a_plain_failure_is_reported_with_its_exit(self, monkeypatch):
        calls = self._fake(monkeypatch, [(1, "No such file")])
        with pytest.raises(AssertionError, match="ffmpeg exit 1"):
            _measure(["-i", "x"], r"mean_volume:\s*(-?[\d.]+)")
        assert len(calls) == 1

    def test_two_kills_fail(self, monkeypatch):
        self._fake(monkeypatch, [(-9, ""), (-9, "")])
        with (
            pytest.warns(UserWarning, match="signal 9"),
            pytest.raises(AssertionError, match="ffmpeg exit -9"),
        ):
            _measure(["-i", "x"], r"mean_volume:\s*(-?[\d.]+)")


class TestAFixtureFileIsCheckedWhereItIsWritten:
    """#801: a short file with exit 0 names the command that wrote it."""

    def _sine(self, path: Path, seconds: float) -> list[str]:
        spec = f"sine=frequency=200:duration={seconds}:sample_rate=44100"
        return ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", spec, str(path)]

    def test_a_short_file_fails_with_its_command(self, tmp_path):
        out = tmp_path / "short.wav"
        with pytest.raises(AssertionError, match=r"short\.wav is 4\.\d+s.*duration=4"):
            _run(self._sine(out, 4), out, 12.0)

    def test_a_full_length_file_passes(self, tmp_path):
        out = tmp_path / "full.wav"
        _run(self._sine(out, 12), out, 12.0)

    def test_a_missing_file_counts_as_empty(self, tmp_path):
        with pytest.raises(AssertionError, match=r"absent\.wav is 0\.00s"):
            _run(self._sine(tmp_path / "other.wav", 1), tmp_path / "absent.wav", 1.0)

    def test_a_failed_command_is_reported_with_its_exit(self, tmp_path):
        with pytest.raises(AssertionError, match="ffmpeg exit"):
            _run(["ffmpeg", "-v", "error", "-i", str(tmp_path / "none.wav"), "-"])
