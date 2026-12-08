"""Subtitle utilities for post-processing and manipulation.

This module provides utility functions for working with SRT subtitle files,
including timing adjustments, validation, and format conversion using the
pysrt library for robust subtitle handling.
"""

import logging
from pathlib import Path
from typing import Any

import pysrt

from src.utils import ensure_dirs_exist
from src.video.config import GoogleCloudSTTSettings, WhisperSettings
from src.video.config.subtitle_models import SubtitleSettings
from src.video.result_types import SubtitleResult
from src.video.stt_functions import (
    GOOGLE_CLOUD_STT_AVAILABLE,
    WHISPER_AVAILABLE,
    generate_subtitles_with_whisper,
    transcribe_with_google_cloud_stt,
)
from src.video.unified_subtitle_generator import UnifiedSubtitleGenerator

logger = logging.getLogger(__name__)


def adjust_subtitle_timing(
    srt_path: Path,
    time_offset_ms: int,
    output_path: Path | None = None,
) -> Path | None:
    """Adjust subtitle timing by shifting all subtitles by a specified offset.

    Args:
    ----
        srt_path: Path to the existing SRT file
        time_offset_ms: Time offset in milliseconds (positive = delay,
            negative = advance)
        output_path: Output path (defaults to input path if None)

    Returns:
    -------
        Path to the adjusted SRT file if successful, None otherwise

    """
    if not srt_path.exists():
        logger.error("SRT file not found: %s", srt_path)
        return None

    output_path = output_path or srt_path

    try:
        # Load existing SRT file
        subs = pysrt.open(str(srt_path), encoding="utf-8")

        # Shift timing
        subs.shift(milliseconds=time_offset_ms)  # type: ignore[attr-defined]

        # Save adjusted file
        ensure_dirs_exist(output_path.parent)
        subs.save(str(output_path), encoding="utf-8")

        logger.info(
            "Subtitle timing adjusted by %sms: %s -> %s",
            time_offset_ms,
            srt_path,
            output_path,
        )
        return output_path

    except Exception as e:
        logger.exception("Failed to adjust subtitle timing: %s", e)
        return None


def slice_subtitles(
    srt_path: Path,
    start_time_ms: int,
    end_time_ms: int,
    output_path: Path,
) -> Path | None:
    """Extract a portion of subtitles between specified time ranges.

    Args:
    ----
        srt_path: Path to the existing SRT file
        start_time_ms: Start time in milliseconds
        end_time_ms: End time in milliseconds
        output_path: Output path for the sliced subtitles

    Returns:
    -------
        Path to the sliced SRT file if successful, None otherwise

    """
    if not srt_path.exists():
        logger.error("SRT file not found: %s", srt_path)
        return None

    try:
        # Load existing SRT file
        subs = pysrt.open(str(srt_path), encoding="utf-8")

        # Create time objects for slicing
        start_time = pysrt.SubRipTime(milliseconds=start_time_ms)
        end_time = pysrt.SubRipTime(milliseconds=end_time_ms)

        # Slice the subtitles (pysrt slice parameters work differently)
        sliced_subs = subs.slice(starts_after=start_time, ends_before=end_time)  # type: ignore[attr-defined]

        # If no results, try a broader search
        if not sliced_subs:
            # Try getting overlapping subtitles instead
            sliced_subs = pysrt.SubRipFile()
            for sub in subs:
                if sub.start is None or sub.end is None:
                    continue
                sub_start_ms = sub.start.ordinal  # type: ignore[attr-defined]
                sub_end_ms = sub.end.ordinal  # type: ignore[attr-defined]
                # Include if subtitle overlaps with time range
                if sub_start_ms < end_time_ms and sub_end_ms > start_time_ms:
                    sliced_subs.append(sub)

        if not sliced_subs:
            logger.warning(
                "No subtitles found in time range %sms - %sms",
                start_time_ms,
                end_time_ms,
            )
            return None

        # Adjust timing to start from 0
        sliced_subs.shift(milliseconds=-start_time_ms)

        # Save sliced file
        ensure_dirs_exist(output_path.parent)
        sliced_subs.save(str(output_path), encoding="utf-8")

        logger.info(
            "Subtitles sliced (%sms - %sms): %s -> %s (%s segments)",
            start_time_ms,
            end_time_ms,
            srt_path,
            output_path,
            len(sliced_subs),
        )
        return output_path

    except Exception as e:
        logger.exception("Failed to slice subtitles: %s", e)
        return None


def get_subtitle_info(srt_path: Path) -> dict[str, Any] | None:
    """Get information about an SRT file.

    Args:
    ----
        srt_path: Path to the SRT file

    Returns:
    -------
        Dictionary with subtitle information or None if failed

    """
    if not srt_path.exists():
        logger.error("SRT file not found: %s", srt_path)
        return None

    try:
        subs = pysrt.open(str(srt_path), encoding="utf-8")

        if not subs:
            return {
                "file_path": str(srt_path),
                "segment_count": 0,
                "duration_ms": 0,
                "is_valid": False,
            }

        # Calculate total duration
        total_duration_ms = (
            int(subs[-1].end.ordinal) if subs and subs[-1].end is not None else 0  # type: ignore[attr-defined]
        )

        return {
            "file_path": str(srt_path),
            "segment_count": len(subs),
            "duration_ms": total_duration_ms,
            "is_valid": True,
            "first_segment_start": (
                int(subs[0].start.ordinal)  # type: ignore[attr-defined]
                if subs and subs[0].start is not None
                else None
            ),
            "last_segment_end": (
                int(subs[-1].end.ordinal) if subs and subs[-1].end is not None else None  # type: ignore[attr-defined]
            ),
        }

    except Exception as e:
        logger.error("Failed to get subtitle info: %s", e)
        return None


def convert_timestamps_to_seconds(srt_path: Path, output_path: Path) -> Path | None:
    """Convert SRT timestamps to show time in seconds for debugging.

    Args:
    ----
        srt_path: Path to the input SRT file
        output_path: Path for the output file with timestamps in seconds

    Returns:
    -------
        Path to the converted file if successful, None otherwise

    """
    if not srt_path.exists():
        logger.error("SRT file not found: %s", srt_path)
        return None

    try:
        subs = pysrt.open(str(srt_path), encoding="utf-8")

        ensure_dirs_exist(output_path.parent)

        with open(output_path, "w", encoding="utf-8") as f:
            for i, sub in enumerate(subs, 1):
                if sub.start is None or sub.end is None:
                    continue
                start_seconds = sub.start.ordinal / 1000  # type: ignore[attr-defined]
                end_seconds = sub.end.ordinal / 1000  # type: ignore[attr-defined]

                f.write(f"{i}\n")
                f.write(f"{start_seconds:.3f}s --> {end_seconds:.3f}s\n")
                f.write(f"{sub.text}\n\n")

        logger.info("SRT converted to seconds format: %s -> %s", srt_path, output_path)
        return output_path

    except Exception as e:
        logger.error("Failed to convert timestamps to seconds: %s", e)
        return None


# ============================================================================
# UNIFIED SUBTITLE GENERATION INTERFACE
# ============================================================================


def create_static_upper_subtitle(
    text: str,
    output_path: Path,
    subtitle_settings: dict[str, Any],
    video_config: Any = None,
    format_type: str = "ass",
    product_id: str | None = None,
    voiceover_duration: float | None = None,
    visual_bounds: Any | None = None,
    lower_subtitle_path: Path | None = None,
) -> Path | None:
    """Generate static subtitle file for upper line (product URL/info).

    Creates a subtitle file with a single static entry that displays
    throughout the entire video. Used for product URLs or other persistent info.

    Args:
    ----
        text: Static text to display (e.g., shortened product URL)
        output_path: Output path for subtitle file
        subtitle_settings: Subtitle settings dict (includes two_part config)
        video_config: Video configuration for frame size
        format_type: Subtitle format ("ass" or "srt")
        product_id: Product ID for randomization (if applicable)
        voiceover_duration: Duration of voiceover (for full-duration display)
        visual_bounds: Visual bounds for content-aware positioning
        lower_subtitle_path: Path to lower subtitle file for CTA detection

    Returns:
    -------
        Path to generated subtitle file or None if failed

    """
    try:
        # Caller (TwoPartSubtitleHandler.generate_upper_subtitle) has already
        # folded upper-line values into subtitle_settings (anchor, margin,
        # font_size_scale, style_preset, randomize_effects) plus a private
        # key _upper_use_full_duration controlling CTA-only vs full display.
        use_full_duration = subtitle_settings.get("_upper_use_full_duration", False)
        unified_config = SubtitleSettings.from_legacy_dict(subtitle_settings)

        # Get frame size from video config
        frame_size = (1080, 1920)  # Default
        if video_config and hasattr(video_config, "video_settings"):
            frame_size = video_config.video_settings.resolution

        # Initialize unified generator
        generator = UnifiedSubtitleGenerator(
            unified_config, frame_size, product_id, video_config=video_config
        )

        # Determine timing based on use_full_duration setting
        cta_windows: list[tuple[float, float]] | None = None
        logger.debug(
            "CTA Detection Debug: use_full_duration=%s, lower_subtitle_path=%s, "
            "exists=%s",
            use_full_duration,
            lower_subtitle_path,
            lower_subtitle_path.exists() if lower_subtitle_path else "N/A",
        )
        if use_full_duration and voiceover_duration:
            end_time = voiceover_duration
            logger.info(
                "Upper subtitle set to full video duration: %.2fs "
                "(use_full_duration=True)",
                end_time,
            )
        elif (
            not use_full_duration
            and lower_subtitle_path
            and lower_subtitle_path.exists()
        ):
            # CTA-based timing: detect CTA moments from lower subtitle
            from src.video.cta_detector import detect_cta_timing_windows

            # Read lower subtitle file to extract segments
            try:
                subtitle_segments = []
                if lower_subtitle_path.suffix == ".ass":
                    # Parse ASS file
                    with open(lower_subtitle_path, encoding="utf-8") as f:
                        for line in f:
                            if line.startswith("Dialogue:"):
                                parts = line.split(",", 9)
                                if len(parts) >= 10:
                                    start_str = parts[1]
                                    end_str = parts[2]
                                    segment_text = parts[9].strip()
                                    # Remove ASS tags
                                    import re

                                    segment_text = re.sub(
                                        r"\{[^}]*\}", "", segment_text
                                    )
                                    # Convert time to seconds
                                    start_time = sum(
                                        float(x) * 60**i
                                        for i, x in enumerate(
                                            reversed(start_str.split(":"))
                                        )
                                    )
                                    end_time_val = sum(
                                        float(x) * 60**i
                                        for i, x in enumerate(
                                            reversed(end_str.split(":"))
                                        )
                                    )
                                    subtitle_segments.append(
                                        {
                                            "text": segment_text,
                                            "start_time": start_time,
                                            "end_time": end_time_val,
                                        }
                                    )
                else:
                    # Parse SRT file
                    subs = pysrt.open(str(lower_subtitle_path), encoding="utf-8")
                    for sub in subs:
                        if sub.start and sub.end:
                            subtitle_segments.append(
                                {
                                    "text": sub.text,
                                    "start_time": sub.start.ordinal / 1000.0,  # type: ignore[attr-defined]
                                    "end_time": sub.end.ordinal / 1000.0,  # type: ignore[attr-defined]
                                }
                            )

                # Detect CTA timing windows
                cta_windows = detect_cta_timing_windows(subtitle_segments)

                # Get CTA detection config
                from src.video.config import config

                min_cta_duration = (
                    config.cta_detection.min_cta_duration
                    if config.cta_detection
                    else 2.0
                )
                fallback_duration = (
                    config.cta_detection.fallback_duration
                    if config.cta_detection
                    else 9999.0
                )
                # Read here beside its siblings, off the typed model rather
                # than by dotted string: the section is optional, so the
                # `None` case has to be answered once either way.
                default_cta_duration = (
                    config.cta_detection.default_cta_duration
                    if config.cta_detection
                    else 5.0
                )

                if cta_windows:
                    total_duration = sum(end - start for start, end in cta_windows)
                    windows_str = [
                        f"{start:.2f}-{end:.2f}s" for start, end in cta_windows
                    ]

                    if total_duration < min_cta_duration:
                        # CTA windows too short - use fallback
                        if use_full_duration:
                            logger.warning(
                                "Detected CTA windows too short (%.2fs < %ss): %s. "
                                "Using full duration.",
                                total_duration,
                                min_cta_duration,
                                windows_str,
                            )
                            cta_windows = None
                            end_time = (
                                voiceover_duration
                                if voiceover_duration
                                else fallback_duration
                            )
                        else:
                            logger.warning(
                                "Detected CTA windows too short (%.2fs < %ss): %s. "
                                "Using %ss at end",
                                total_duration,
                                min_cta_duration,
                                windows_str,
                                default_cta_duration,
                            )
                            if voiceover_duration:
                                start_time = max(
                                    0, voiceover_duration - default_cta_duration
                                )
                                cta_windows = [(start_time, voiceover_duration)]
                                end_time = 0.0
                                logger.info(
                                    "Fallback CTA: %.2f-%.2fs",
                                    start_time,
                                    voiceover_duration,
                                )
                            else:
                                cta_windows = None
                                end_time = fallback_duration
                    else:
                        logger.info(
                            "Detected %s CTA timing windows: %s",
                            len(cta_windows),
                            windows_str,
                        )
                        # Set end_time to 0 as placeholder
                        # (won't be used for CTA-based subtitles)
                        end_time = 0.0
                else:
                    # No CTA detected - use reasonable default duration
                    if use_full_duration:
                        logger.warning(
                            "No CTA moments detected, using full duration fallback "
                            "(use_full_duration=True)"
                        )
                        end_time = (
                            voiceover_duration
                            if voiceover_duration
                            else fallback_duration
                        )
                    else:
                        logger.warning(
                            "No CTA detected, use_full_duration=False. Using %ss at "
                            "end",
                            default_cta_duration,
                        )
                        if voiceover_duration:
                            # Create a single CTA window at the end of the video
                            start_time = max(
                                0, voiceover_duration - default_cta_duration
                            )
                            cta_windows = [(start_time, voiceover_duration)]
                            end_time = 0.0  # Won't be used with CTA windows
                            logger.info(
                                "Fallback CTA: %.2f-%.2fs",
                                start_time,
                                voiceover_duration,
                            )
                        else:
                            end_time = fallback_duration
            except Exception as e:
                logger.error("Failed to parse lower subtitle for CTA detection: %s", e)
                # Use configured fallback duration
                from src.video.config import config

                fallback_duration = (
                    config.cta_detection.fallback_duration
                    if config.cta_detection
                    else 9999.0
                )
                end_time = fallback_duration
        else:
            # Use configured fallback duration
            from src.video.config import config

            fallback_duration = (
                config.cta_detection.fallback_duration
                if config.cta_detection
                else 9999.0
            )
            end_time = fallback_duration
            logger.info(
                "Upper subtitle using default large duration (%ss)", fallback_duration
            )

        # For static subtitles, bypass the normal segment creation
        # and directly create a single ASS dialogue line
        if format_type == "ass":
            # Generate ASS file directly with a single static dialogue
            from src.video.subtitle_positioning import calculate_position, get_font_size

            position = calculate_position(
                unified_config,
                frame_size,
                visual_bounds,
            )
            font_size = get_font_size(unified_config, frame_size[1])

            # Calculate pixel coordinates
            pos_x = int(position.x * frame_size[0])
            pos_y = int(position.y * frame_size[1])

            # Get colors from generator
            colors = generator._get_colors()

            # Format times
            start_time_str = generator._format_ass_time(0.0)
            end_time_str = generator._format_ass_time(end_time)

            # Create ASS content
            ass_lines = generator._create_ass_header(font_size, colors)

            # Generate dialogue lines based on timing mode
            segments_created = 0
            if cta_windows:
                # Generate dialogue for each CTA timing window
                for start, end in cta_windows:
                    start_time_str = generator._format_ass_time(start)
                    end_time_str = generator._format_ass_time(end)
                    dialogue = (
                        f"Dialogue: 0,{start_time_str},{end_time_str},Default,,0,0,0,,"
                        f"{{\\pos({pos_x},{pos_y})}}{text}"
                    )
                    ass_lines.append(dialogue)
                    segments_created += 1
            else:
                # Single static dialogue line
                start_time_str = generator._format_ass_time(0.0)
                end_time_str = generator._format_ass_time(end_time)
                dialogue = (
                    f"Dialogue: 0,{start_time_str},{end_time_str},Default,,0,0,0,,"
                    f"{{\\pos({pos_x},{pos_y})}}{text}"
                )
                ass_lines.append(dialogue)
                segments_created = 1

            # Write file
            ensure_dirs_exist(output_path.parent)
            output_path.write_text("\n".join(ass_lines), encoding="utf-8")

            result = SubtitleResult(
                success=True,
                path=output_path,
                format="ass",
                segments_created=segments_created,
                generation_method="cta_based" if cta_windows else "static",
            )
        else:
            # For SRT, use the normal timing-based generation
            static_timing = [
                {
                    "word": text,
                    "start_time": 0.0,
                    "end_time": end_time,
                }
            ]

            result = generator.generate_from_timings(
                timings=static_timing,
                output_path=output_path,
                format_type=format_type,
                voiceover_duration=voiceover_duration,
                debug_mode=False,
            )

        logger.debug(
            "DEBUG: result.success=%s, result.path=%s, exists=%s",
            result.success,
            result.path,
            result.path.exists() if result.path else "N/A",
        )
        if result.success and result.path and result.path.exists():
            logger.info(
                "Successfully generated static upper subtitle (%s): %s",
                format_type.upper(),
                result.path,
            )
            return result.path
        else:
            logger.error(
                "Failed to generate static upper subtitle: %s",
                result.errors if result.errors else "Unknown error",
            )
            return None

    except Exception as e:
        logger.exception("Static upper subtitle generation failed: %s", e)
        return None


def _transcript_is_fresh(target: Path | None, mtime_before: int | None) -> bool:
    """Whether this run wrote the transcript at ``target``.

    Asked of the file, not of the request. `save_whisper_transcript` is
    wrapped in a bare `except` upstream, so a transcription can succeed while
    the write fails -- on a full or read-only filesystem, say -- leaving an
    earlier run's transcript in place for the burn step to draw captions from
    (#396).
    """
    if target is None:
        return False
    if not target.exists():
        return False
    return mtime_before is None or target.stat().st_mtime_ns != mtime_before


async def create_unified_subtitles(
    audio_path: Path,
    output_srt_path: Path,
    subtitle_settings: dict[str, Any],
    whisper_stt_settings: WhisperSettings | None,
    google_stt_settings: GoogleCloudSTTSettings | None,
    secrets: dict[str, str],
    script: str | None,
    voiceover_duration: float | None,
    debug_mode: bool = False,
    video_config: Any = None,
    temp_dir: Path | None = None,
    product_id: str | None = None,
    visual_bounds: Any | None = None,
    transcript_out_path: Path | None = None,
    engine: str | None = None,
    vocal_events: list[dict[str, Any]] | None = None,
) -> Path | None:
    """Generate subtitles using the unified system with STT integration.

    This function replaces the legacy create_final_subtitles() while maintaining
    the same interface and STT capabilities but using the modern
    UnifiedSubtitleGenerator
    which fixes the multi-color karaoke issue.

    Args:
    ----
        audio_path: Path to audio file for transcription
        output_srt_path: Output path for subtitle file
        subtitle_settings: Subtitle generation settings dict
        whisper_stt_settings: Whisper STT configuration
        google_stt_settings: Google Cloud STT configuration
        secrets: Dictionary with API keys and credentials
        script: Optional script text for fallback timing
        voiceover_duration: Duration of voiceover audio
        debug_mode: Enable debug output
        video_config: Video configuration for frame size
        temp_dir: Optional temp directory for debug files (defaults to output parent)
        product_id: Product ID for randomization (if applicable)
        visual_bounds: Optional visual content boundaries for subtitle positioning
        transcript_out_path: Target path for the raw Whisper transcript when
            the resolved engine is ``pycaps``. Ignored in the default ffmpeg
            engine.
        engine: The engine this run resolved to, which wins over the settings
            dict. Pass it: the dict is built from config, so on an install
            without pycaps it names an engine the run cannot have.
        vocal_events: A performed take's event windows; words heard from
            them are dropped from the caption words (REQ-CNT-183).

    Returns:
    -------
        Path to generated subtitle file or None if failed

    """
    # Determine output format and path
    # The engine is a run decision, so callers pass it explicitly. Reading it
    # from the settings dict is the fallback for callers that have no run to
    # speak for: a dict built from config still says "pycaps" on an install
    # that hasn't got it, which is how a fallback run used to end up writing a
    # transcript and no subtitle file.
    subtitle_engine = engine or subtitle_settings.get("subtitle_engine", "ffmpeg")
    subtitle_format = subtitle_settings.get("subtitle_format", "srt")
    if subtitle_engine == "pycaps":
        # In pycaps mode we only need the raw Whisper transcript artifact.
        # No SRT/ASS file is emitted; the assembler runs with subtitle_path=None
        # and the new burn step consumes the transcript post-assembly.
        output_path = transcript_out_path or output_srt_path.with_name(
            "whisper_transcript.json"
        )
        format_type = "whisper_json"
        logger.info(
            "Generating Whisper transcript for pycaps engine: %s -> %s",
            audio_path.name,
            output_path.name,
        )
    elif subtitle_format == "ass":
        output_path = output_srt_path.with_suffix(".ass")
        format_type = "ass"
        logger.info(
            "Generating ASS subtitles: %s -> %s", audio_path.name, output_path.name
        )
    else:
        output_path = output_srt_path
        format_type = "srt"
        logger.info(
            "Generating SRT subtitles: %s -> %s", audio_path.name, output_path.name
        )

    # Create unified configuration from subtitle settings dict
    unified_config = SubtitleSettings.from_legacy_dict(subtitle_settings)

    # Get frame size from video config
    frame_size = (1080, 1920)  # Default
    if video_config and hasattr(video_config, "video_settings"):
        frame_size = video_config.video_settings.resolution

    # Initialize unified generator (fixes karaoke color issue)
    generator = UnifiedSubtitleGenerator(
        unified_config, frame_size, product_id, video_config=video_config
    )

    # Try to get STT timings (Whisper first, then Google Cloud STT)
    stt_timings = None
    # Whether *this* run's Whisper call wrote the pycaps transcript. Captured
    # before Google STT runs, because Google can set `stt_timings` without
    # writing a transcript pycaps could read.
    whisper_wrote_transcript = False

    # Try Whisper STT first
    if whisper_stt_settings and whisper_stt_settings.enabled and WHISPER_AVAILABLE:
        logger.info("Using Whisper for STT and word timings.")
        try:
            # In pycaps mode, write the raw Whisper result dict to the
            # transcript path so the burn_pycaps_subtitles step can consume it.
            whisper_transcript_target = (
                output_path if subtitle_engine == "pycaps" else None
            )
            # Read before the call, so "did this run write it" is answered by
            # the file rather than by having asked for it. Saving the
            # transcript is wrapped in a bare `except` upstream, so a
            # transcription can succeed while the write fails -- and then a
            # previous run's transcript is still sitting at that path.
            transcript_mtime_before = (
                whisper_transcript_target.stat().st_mtime_ns
                if whisper_transcript_target is not None
                and whisper_transcript_target.exists()
                else None
            )
            stt_timings = await generate_subtitles_with_whisper(
                audio_path,
                temp_dir or output_path.parent,
                whisper_stt_settings,
                script,
                debug_mode,
                transcript_out_path=whisper_transcript_target,
                timing_smoothing_config=subtitle_settings.get("timing_smoothing"),
                vocal_events=vocal_events,
                repair_transcript=subtitle_settings.get("repair_transcript", True),
            )
            if stt_timings:
                whisper_wrote_transcript = _transcript_is_fresh(
                    whisper_transcript_target, transcript_mtime_before
                )
                logger.info(
                    "Whisper STT successful, got %s word timings.", len(stt_timings)
                )
            else:
                logger.warning("Whisper STT did not return usable word timings")
        except Exception as e:
            logger.error("Whisper STT failed: %s", e, exc_info=debug_mode)
    elif whisper_stt_settings and whisper_stt_settings.enabled:
        logger.warning("Whisper STT configured but library not available")
    else:
        logger.info("Whisper STT not configured or not enabled.")

    # Try Google Cloud STT as fallback
    if (
        not stt_timings
        and google_stt_settings
        and google_stt_settings.enabled
        and GOOGLE_CLOUD_STT_AVAILABLE
    ):
        creds_path = secrets.get("GOOGLE_APPLICATION_CREDENTIALS")
        if creds_path and Path(creds_path).is_file():
            logger.info(
                "Using Google Cloud STT for word timings "
                "(Whisper fallback/alternative)."
            )
            try:
                stt_timings = await transcribe_with_google_cloud_stt(
                    audio_path, google_stt_settings, secrets, script, debug_mode
                )
                if stt_timings and vocal_events:
                    from src.video.vocal_events import filter_timings

                    stt_timings = filter_timings(stt_timings, vocal_events, script)
                if stt_timings:
                    logger.info(
                        "Google Cloud STT successful, got %s word timings.",
                        len(stt_timings),
                    )
                else:
                    logger.warning(
                        "Google Cloud STT did not return usable word timings"
                    )
            except Exception as e:
                logger.error("Google Cloud STT failed: %s", e, exc_info=debug_mode)
        else:
            logger.warning(
                "Google Cloud STT configured but "
                "GOOGLE_APPLICATION_CREDENTIALS invalid/not found."
            )
    elif google_stt_settings and google_stt_settings.enabled:
        logger.warning("Google Cloud STT configured but library not available.")

    # Pycaps engine: short-circuit after Whisper. The burn step consumes the
    # transcript artifact; we do NOT emit an SRT/ASS file. Google Cloud STT
    # fallback does not run here because its output shape doesn't match
    # pycaps' whisper_json format.
    if subtitle_engine == "pycaps":
        # Existence is not enough. The transcript path is stable across runs
        # and `temp/` survives a failed one, so a run whose Whisper call timed
        # out would otherwise return the *previous* run's transcript, and the
        # step would report success and burn captions written for a script
        # that may no longer be the one being narrated (#396). What this run
        # wrote is the only acceptable answer.
        if whisper_wrote_transcript and output_path.exists():
            logger.info("Pycaps transcript artifact ready: %s", output_path)
            return output_path
        if output_path.exists():
            logger.error(
                "Pycaps mode selected but Whisper produced no transcript this "
                "run; the file at %s is from an earlier one and is not used.",
                output_path,
            )
        else:
            logger.error(
                "Pycaps mode selected but Whisper did not produce a transcript at %s",
                output_path,
            )
        return None

    # Generate subtitles using unified system
    try:
        if stt_timings:
            # Use STT timing data for precise subtitles
            logger.info(
                "Generating %s from %s word timings.",
                format_type.upper(),
                len(stt_timings),
            )
            result = generator.generate_from_timings(
                timings=stt_timings,
                output_path=output_path,
                format_type=format_type,
                voiceover_duration=voiceover_duration,
                visual_bounds=visual_bounds,
                debug_mode=debug_mode,
            )
        elif script and voiceover_duration:
            # Fallback to script-based timing estimation
            logger.info(
                "Generating %s from script with estimated timing.", format_type.upper()
            )
            result = generator.generate_from_script(
                script_text=script,
                duration=voiceover_duration,
                output_path=output_path,
                format_type=format_type,
                debug_mode=debug_mode,
            )
        else:
            logger.error(
                "No STT timings available and insufficient "
                "script/duration for fallback."
            )
            return None

        if result.success and result.path and result.path.exists():
            logger.info(
                "Successfully generated %s subtitles: %s",
                format_type.upper(),
                result.path,
            )
            return result.path
        else:
            logger.error(
                "Failed to generate subtitles: %s",
                result.errors if result.errors else "Unknown error",
            )
            return None

    except Exception as e:
        logger.error("Unified subtitle generation failed: %s", e, exc_info=debug_mode)
        return None
