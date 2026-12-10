"""Measure which numbers, units and model names the pinned voice misreads.

Each case is voiced twice in the same sentence: as written ("5000mAh") and
spelled out the way a person would say it ("5000 milliamp hours"). Whisper
transcribes both. When the two transcripts agree, the voice already reads
the written form as intended; when they differ, the written form is misread
and belongs in the `tts_normalisation` table. Comparing the pair rather than
reading one transcript sidesteps Whisper writing digits and units back in
their written form.

Usage:
    python tools/tts_normalisation_probe.py [--profile charon] [--repeat 1]

Writes the WAVs under the output directory and prints one row per case:
whether the transcripts agree, the written form's duration over the spoken
form's, then both transcripts. Whisper writes a unit back as its
abbreviation or spells it out either way, so a disagreement with a ratio
near 1 is usually the transcriber; a misreading also changes the length.
Costs two TTS calls per case and repeat. A `provider: gemini_api` profile
is voiced through the Gemini API with its base style, as a render without a
plan would voice it; it needs GEMINI_API_KEY.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import re
import wave
from pathlib import Path

import whisper
from dotenv import load_dotenv

from src.utils.outputs_paths import get_project_root
from src.video.config.audio_models import TTSConfig, VoiceProfileConfig
from src.video.config_adapter import load_video_config_modular
from src.video.delivery_plan import (
    DeliverySegment,
    with_base_style,
    with_style_suffix,
)
from src.video.gemini_api_tts import GeminiApiTTSError, synthesize_segments
from src.video.tts import _generate_gemini_speech

FRAME = "It has {} and fits in a pocket."
# (written form, spoken form)
CASES = [
    ("5000mAh", "5000 milliamp hours"),
    ("10,000 mAh", "10,000 milliamp hours"),
    ("65W", "65 watts"),
    ("2.4 GHz", "2.4 gigahertz"),
    ("5GHz", "5 gigahertz"),
    ("1.83-inch", "1.83 inch"),
    ("USB-C", "USB C"),
    ("IP68", "I P 68"),
    ("Wi-Fi 6E", "Wi-Fi 6 E"),
    ("128GB", "128 gigabytes"),
    ("3.5mm", "3.5 millimetre"),
    ("SKU A2337", "SKU A 2337"),
]


async def _voice(
    text: str, path: Path, tts: TTSConfig, profile: VoiceProfileConfig
) -> Path | None:
    if profile.provider != "gemini_api":
        if tts.google_cloud is None:
            raise SystemExit("No google_cloud TTS settings in the config.")
        voiced, _ = await _generate_gemini_speech(text, path, tts.google_cloud, profile)
        return voiced
    settings = tts.gemini_api
    if profile.base_style.strip():
        segments = with_base_style([DeliverySegment(text=text)], profile.base_style)
    else:
        segments = [DeliverySegment(text=text, style=profile.style_prompt or "")]
    segments = with_style_suffix(segments, tts.performed_delivery.style_suffix)
    try:
        return await synthesize_segments(
            segments,
            path,
            api_key=os.environ.get(settings.api_key_env_var, ""),
            model=profile.gemini_model_name,
            voice=profile.voice_name,
            endpoint=settings.endpoint,
            timeout_sec=settings.api_timeout_sec,
        )
    except GeminiApiTTSError as e:
        print(f"  voice failed: {e}")
        return None


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower().replace(",", ""))


async def _probe(profile_name: str, out_dir: Path, repeat: int) -> None:
    config = load_video_config_modular()
    tts = config.tts_config
    profile = tts.voice_profiles[profile_name]
    model = whisper.load_model(config.whisper_settings.model_size)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"profile={profile_name} model={profile.gemini_model_name}")
    print(f"{'written':<12} agree  ratio  written transcript | spoken transcript")
    for written, spoken in CASES:
        slug = re.sub(r"[^a-z0-9]+", "_", written.lower()).strip("_")
        for n in range(repeat):
            heard = []
            seconds = []
            for kind, text in (("written", written), ("spoken", spoken)):
                path = await _voice(
                    FRAME.format(text),
                    out_dir / f"{slug}_{kind}_{n}.wav",
                    tts,
                    profile,
                )
                if not path:
                    heard.append("(failed)")
                    continue
                with wave.open(str(path)) as audio:
                    seconds.append(audio.getnframes() / audio.getframerate())
                result = model.transcribe(str(path), language="en")
                heard.append(result["text"].strip())
            agree = len(heard) == 2 and _words(heard[0]) == _words(heard[1])
            ratio = f"{seconds[0] / seconds[1]:.2f}" if len(seconds) == 2 else "-"
            print(
                f"{written:<12} {'yes' if agree else 'NO ':<5}  {ratio:<5}  "
                f"{' | '.join(heard)}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--profile", default="charon")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=get_project_root() / "outputs" / "temp" / "tts_normalisation_probe",
    )
    args = parser.parse_args()
    load_dotenv(get_project_root() / ".env")
    asyncio.run(_probe(args.profile, args.out_dir, args.repeat))


if __name__ == "__main__":
    main()
