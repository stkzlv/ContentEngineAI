"""Slim VideoAssembler orchestrator via composition.

This module contains the slim VideoAssembler class that coordinates
specialized builders for video assembly operations. The class has been
reduced from 3,311 lines to ~500 lines by delegating to:

- MediaInspector: media file inspection
- SubtitleParser/SubtitleStyler: subtitle utilities
- AudioFilterBuilder: audio filter chains
- VideoStrategyFactory: video mode strategies
- VisualFilterBuilder: visual filter chains
- SubtitleGraphBuilder: subtitle positioning
"""

import asyncio
import json
import logging
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from src.utils import ensure_dirs_exist
from src.utils.async_io import (
    async_run_ffmpeg,
    ffmpeg_semaphore,
    transcode_semaphore,
)
from src.utils.pipeline_deadline import remaining_pipeline_seconds
from src.video.assembler.audio_builder import AudioFilterBuilder
from src.video.assembler.media_inspector import MediaInspector
from src.video.assembler.overlay_builder import (
    apply_credit_line,
    apply_disclosure_overlay,
    apply_hook_overlay,
    apply_reply_card_overlay,
    apply_step_card_overlay,
    apply_step_visuals,
    apply_upper_line_overlay,
    apply_verdict_card,
    pick_step_card_layout,
    resolve_hook_line,
)
from src.video.assembler.subtitle_builder import SubtitleGraphBuilder
from src.video.assembler.subtitle_utils import SubtitleStyler
from src.video.assembler.video_strategies import VideoStrategyFactory
from src.video.assembler.visual_builder import VisualFilterBuilder
from src.video.config import VideoConfig
from src.video.config.visual_models import DisclosureSettings, MergedProfileSettings
from src.video.credit_line import CreditLine
from src.video.render_checks import VISUAL_TIMELINE, timeline_record
from src.video.step_cards import StepCard
from src.video.verdict_card import VerdictCard

logger = logging.getLogger(__name__)


async def _run_transcode(cmd: list[str]) -> tuple[int | None, bytes]:
    """Run one normalization transcode; return its exit code and stderr."""
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    _, err = await proc.communicate()
    return proc.returncode, err


class VideoAssembler:
    """Assembles final videos from various media components using FFmpeg.

    This class is responsible for combining visual media (images/videos),
    audio (voiceover and background music), and subtitles into a cohesive
    final video. It coordinates specialized builder classes for the actual
    filter chain construction.

    The assembler manages complex operations like:
    - Scaling and positioning visuals (via VisualFilterBuilder)
    - Creating transitions between media elements
    - Mixing multiple audio tracks (via AudioFilterBuilder)
    - Rendering subtitles with styling (via SubtitleGraphBuilder)
    - Applying filters and effects
    """

    def __init__(self, config: VideoConfig, debug_mode: bool = False):
        """Initialize the video assembler with configuration.

        Args:
        ----
            config: Video configuration containing FFmpeg settings, output specs,
                   subtitle styling, and other assembly parameters
            debug_mode: Enable debug logging for assembly operations

        """
        self.config = config
        self.debug_mode = debug_mode
        self.ffmpeg_path = config.ffmpeg_settings.executable_path or "ffmpeg"
        self.ffprobe_path = (
            config.ffmpeg_settings.executable_path or "ffmpeg"
        ).replace("ffmpeg", "ffprobe")

        # Profile-specific settings (applied when using set_profile_settings)
        self.profile_settings: MergedProfileSettings | None = None

        # Product identifier for randomization seeding
        self.product_id: str | None = None
        # Whether this render has a material connection to disclose. Defaults
        # to True so a caller that forgets to set it still discloses: a
        # missing disclosure misstates a material connection, while a needless
        # one only costs reach.
        self.carries_affiliate_content: bool = True
        # The static upper line's text, resolved by the caller because the
        # assembler holds an id rather than the record. None means the source
        # resolved to nothing and no line is drawn (#88).
        self.upper_line_text: str | None = None
        # A reply video's comment and its author (REQ-CNT-176), set by the
        # caller from the record. None draws no card.
        self.reply_comment: str | None = None
        self.reply_author: str | None = None

        # Initialize standalone utilities (no profile dependency)
        self.media_inspector = MediaInspector()
        self.subtitle_styler = SubtitleStyler()
        self.audio_builder = AudioFilterBuilder(config)

        # Builders requiring profile settings (lazy init)
        self.visual_builder: VisualFilterBuilder | None = None
        # The effects the last render placed, as "kind:file" (design 0006).
        self.sound_effects_placed: list[str] = []
        self.motif_at: list[float] = []
        # The step-card layout the last render drew, None with no cards.
        self.step_card_layout: str | None = None
        self.step_visual_count: int | None = None
        self.subtitle_builder: SubtitleGraphBuilder | None = None
        self.strategy_factory: VideoStrategyFactory | None = None

    def set_profile_settings(
        self,
        profile_name: str,
        cli_overrides: dict[str, Any] | None = None,
        subtitle_engine: str | None = None,
    ) -> None:
        """Apply profile-specific settings to override global configuration.

        This method retrieves and applies profile-merged settings for image
        positioning/sizing and subtitle styling based on the specified profile.

        Args:
        ----
            profile_name: Name of the video profile to apply settings for
            cli_overrides: Optional CLI overrides to apply with highest precedence
            subtitle_engine: The engine that will burn this run's captions, as
                the producer resolved it; the image branch keeps the product
                image above that engine's caption block.

        """
        self.profile_settings = self.config.get_profile_merged_settings(
            profile_name, cli_overrides
        )
        # The engine that will burn the captions, so the image branch keeps
        # the product image out of the caption band (#368).
        self.subtitle_engine = subtitle_engine

        if self.debug_mode:
            logger.debug("Applied profile settings for '%s'", profile_name)
            logger.debug(
                "Image width percent: %s",
                self.profile_settings.video_settings.image_width_percent,
            )
            logger.debug(
                "Image top position: %s",
                self.profile_settings.video_settings.image_top_position_percent,
            )
            logger.debug(
                "Subtitle anchor: %s", self.profile_settings.subtitle_settings.anchor
            )
            logger.debug(
                "Subtitle style preset: %s",
                self.profile_settings.subtitle_settings.style_preset,
            )

        # Initialize builders that depend on profile settings
        self._init_profile_dependent_builders()

    def _opening_overlay(
        self,
        video_filters: list[str],
        hook_headline: str | None,
        hook_text: str | None,
        subtitle_font_size_pixels: int,
        temp_dir: Path,
    ) -> list[str]:
        """The text held over the opening: a reply's comment card, else the hook.

        A reply's card holds the opening instead of the hook (REQ-CNT-176):
        two texts there would compete. An empty hook text makes the hook a
        no-op.
        """
        width = self.config.video_settings.resolution[0]
        if self.reply_comment:
            with_card = apply_reply_card_overlay(
                video_filters,
                self.config.video_settings.reply_card,
                self.reply_comment,
                self.reply_author,
                subtitle_font_size_pixels,
                width,
                temp_dir,
            )
            if with_card != video_filters:
                return with_card
        hook_settings = self.config.video_settings.hook_overlay
        if not hook_settings.enabled:
            return video_filters
        hook_line = resolve_hook_line(hook_headline, hook_text, hook_settings.max_words)
        if not hook_line:
            return video_filters
        return apply_hook_overlay(
            video_filters,
            hook_settings,
            hook_line,
            subtitle_font_size_pixels,
            width,
            temp_dir,
        )

    def set_product_id(self, product_id: str) -> None:
        """Set the product identifier for randomization seeding.

        Args:
        ----
            product_id: Product identifier (e.g., ASIN or sanitized product name)

        """
        self.product_id = product_id
        if self.debug_mode:
            logger.debug("Set product_id for randomization: %s", product_id)

        # Re-initialize strategy factory with product_id
        if self.profile_settings:
            self._init_profile_dependent_builders()

    def _init_profile_dependent_builders(self) -> None:
        """Initialize builders that depend on profile settings."""
        if not self.profile_settings:
            return

        # Initialize strategy factory if product_id is available
        if self.product_id:
            self.strategy_factory = VideoStrategyFactory(
                self.media_inspector,
                self.config,
                self.product_id,
            )

        # Initialize visual builder with video normalization callback
        self.visual_builder = VisualFilterBuilder(
            self.media_inspector,
            self.config,
            self.strategy_factory,
            self.profile_settings,
            self.debug_mode,
            normalize_video_callback=self._normalize_video_format,
            subtitle_engine=self.subtitle_engine,
            upper_line_text=self.upper_line_text,
            product_id=self.product_id or "",
        )

        # Initialize subtitle builder
        self.subtitle_builder = SubtitleGraphBuilder(
            self.config,
            self.profile_settings,
            self.product_id or "",
            self.debug_mode,
        )

    def _write_visual_timeline(
        self,
        temp_dir: Path,
        timed_visuals: list[tuple[Path, float, bool]],
        screens: list[tuple[Path, float, float]],
    ) -> None:
        """Store the segment times the render check reads planned holds from."""
        profile = self.visual_builder.profile_settings if self.visual_builder else None
        settings = profile.video_settings if profile else self.config.video_settings
        record = timeline_record(
            timed_visuals, settings.transition_duration_sec, screens
        )
        try:
            (temp_dir / VISUAL_TIMELINE).write_text(
                json.dumps(record, indent=2), encoding="utf-8"
            )
        except OSError as e:
            # The render doesn't need it; the freeze check then has no holds.
            logger.warning("Could not write the visual timeline: %s", e)

    def _get_effective_video_settings(self) -> dict[str, Any]:
        """Get effective video settings with profile overrides applied."""
        if self.profile_settings:
            return self.profile_settings.video_settings.model_dump()
        return self.config.video_settings.model_dump()

    def _get_effective_subtitle_settings(self) -> dict[str, Any]:
        """Get effective subtitle settings with profile overrides applied."""
        if self.profile_settings:
            return self.profile_settings.subtitle_settings.model_dump()
        return self.config.subtitle_settings

    def verify_video(
        self,
        video_path: Path,
        expected_duration: float,
        should_have_subtitles: bool,
        script: str | None = None,
        subtitle_path: Path | None = None,
    ) -> dict[str, Any]:
        """Verify assembled video meets quality requirements.

        Args:
        ----
            video_path: Path to video file to verify
            expected_duration: Expected video duration in seconds
            should_have_subtitles: Whether subtitles are expected
            script: Optional script text for subtitle verification
            subtitle_path: Optional subtitle file for content verification

        Returns:
        -------
            Dict with success status, message, and details

        """
        if not video_path.exists():
            return {
                "success": False,
                "message": f"Verification failed: Video file not found at {video_path}",
            }
        issues, warnings, details = [], [], {}
        try:
            cmd_probe = [
                self.ffprobe_path,
                "-v",
                "error",
                "-show_entries",
                "format=duration,size:stream=codec_type,width,height",
                "-of",
                "json",
                str(video_path),
            ]
            result = subprocess.run(
                cmd_probe,
                capture_output=True,
                text=True,
                check=True,
                timeout=self.config.video_settings.verification_probe_timeout_sec,
            )
            video_info = json.loads(result.stdout)
            details["probe_info"] = video_info

            actual_duration = float(video_info.get("format", {}).get("duration", 0.0))
            if (
                abs(actual_duration - expected_duration)
                > self.config.video_settings.video_duration_tolerance_sec
            ):
                warnings.append(
                    f"Duration mismatch: expected {expected_duration:.2f}s, "
                    f"got {actual_duration:.2f}s"
                )
            if not any(
                s.get("codec_type") == "video" for s in video_info.get("streams", [])
            ):
                issues.append("Video stream missing.")
            if not any(
                s.get("codec_type") == "audio" for s in video_info.get("streams", [])
            ):
                warnings.append("Audio stream missing.")

            if (
                should_have_subtitles
                and subtitle_path
                and subtitle_path.exists()
                and script
            ):
                from difflib import SequenceMatcher

                srt_text = " ".join(
                    line
                    for line in subtitle_path.read_text(encoding="utf-8").splitlines()
                    if not (line.strip().isdigit() or "-->" in line)
                )
                similarity = SequenceMatcher(
                    None,
                    self.subtitle_styler.normalize_text_for_verification(script),
                    self.subtitle_styler.normalize_text_for_verification(srt_text),
                ).ratio()
                details["subtitle_content_similarity"] = similarity
                threshold = self.config.subtitle_settings[
                    "subtitle_similarity_threshold"
                ]
                if similarity < threshold:
                    warnings.append(
                        f"Subtitle content similarity to script is low "
                        f"({similarity:.2%})"
                    )
        except Exception as e:
            return {
                "success": False,
                "message": f"An unexpected error occurred during verification: {e}",
            }
        message = "Video verified successfully."
        if warnings:
            message += f" Warnings: {'; '.join(warnings)}"
        if issues:
            return {
                "success": False,
                "message": f"Issues: {'; '.join(issues)}. {message}",
                "details": details,
            }
        return {"success": True, "message": message, "details": details}

    async def _normalize_video_format(
        self, video_path: Path, cache_dir: Path | None = None
    ) -> Path:
        """Normalize video format to H.264/30fps/yuv420p with caching.

        Probes the video to detect codec, frame rate, and pixel format.
        If the video doesn't match the target format (H.264, 30fps, yuv420p),
        it transcodes to the normalized format and caches the result.

        Args:
        ----
            video_path: Path to the video file to normalize
            cache_dir: Directory for cached normalized videos (uses config if None)

        Returns:
        -------
            Path to the normalized video (original if already correct,
            cached if transcoded)

        """
        if cache_dir is None:
            video_settings = self.config.video_settings
            cache_dir = Path(video_settings.video_cache_dir)

        cache_dir.mkdir(parents=True, exist_ok=True)

        try:
            cmd = [
                self.ffprobe_path,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=codec_name,r_frame_rate,pix_fmt,width,height",
                "-of",
                "json",
                str(video_path),
            ]

            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await proc.communicate()

            if proc.returncode != 0:
                logger.warning(
                    "FFprobe failed for %s, using original: %s",
                    video_path.name,
                    stderr.decode(),
                )
                return video_path

            probe_data = json.loads(stdout.decode())
            if not probe_data.get("streams"):
                logger.warning(
                    "No video stream found in %s, using original", video_path.name
                )
                return video_path

            stream = probe_data["streams"][0]
            codec = stream.get("codec_name", "")
            pix_fmt = stream.get("pix_fmt", "")

            format_norm = self.config.format_normalization
            target_fps = format_norm.get(
                "target_fps", self.config.video_settings.target_fps
            )
            fps_tolerance = format_norm.get(
                "fps_tolerance", self.config.video_settings.fps_tolerance
            )
            default_fps_string = format_norm.get(
                "default_fps_string", self.config.video_settings.default_fps_string
            )
            target_codec = format_norm.get("target_codec", "h264")
            target_pixel_format = format_norm.get("target_pixel_format", "yuv420p")

            fps_str = stream.get("r_frame_rate", default_fps_string)

            try:
                num, den = map(int, fps_str.split("/"))
                fps = num / den if den != 0 else target_fps
            except (ValueError, ZeroDivisionError):
                fps = target_fps

            is_h264 = codec == target_codec
            is_30fps = abs(fps - target_fps) < fps_tolerance
            is_yuv420p = pix_fmt == target_pixel_format

            # The image-input bound applies to videos too (#429): FFmpeg
            # buffers decoded frames at source resolution per input stream,
            # and a compliant 4K stock clip skipping the transcode would
            # enter the filtergraph unbounded.
            width = int(stream.get("width") or 0)
            height = int(stream.get("height") or 0)
            max_edge = self.config.video_settings.max_image_input_edge
            oversized = max_edge > 0 and max(width, height) > max_edge

            if is_h264 and is_30fps and is_yuv420p and not oversized:
                if self.debug_mode:
                    logger.debug(
                        "Video %s already H.264/30fps/yuv420p, skipping transcode",
                        video_path.name,
                    )
                return video_path

            # Source stat in the name, like the bounded image copies: the
            # cache survives runs while sources can be re-downloaded under
            # stable names, and a bare existence check would serve the
            # predecessor.
            st = video_path.stat()
            bound_tag = f"_max{max_edge}" if oversized else ""
            cache_filename = (
                f"{video_path.stem}_normalized_{st.st_mtime_ns}_"
                f"{st.st_size}{bound_tag}.mp4"
            )
            cache_path = cache_dir / cache_filename
            # Suffix preserved so ffmpeg still infers the mp4 muxer.
            partial_path = cache_path.with_name(
                f"{cache_path.stem}.part{cache_path.suffix}"
            )

            if cache_path.exists():
                if self.debug_mode:
                    logger.debug("Using cached normalized video: %s", cache_path.name)
                return cache_path

            if self.debug_mode:
                logger.debug(
                    "Transcoding %s to %s/%sfps/%s (current: %s/%.1ffps/%s)",
                    video_path.name,
                    target_codec,
                    target_fps,
                    target_pixel_format,
                    codec,
                    fps,
                    pix_fmt,
                )

            scale_args = (
                [
                    "-vf",
                    (
                        f"scale=w='min(iw,{max_edge})':h='min(ih,{max_edge})':"
                        "force_original_aspect_ratio=decrease:"
                        "force_divisible_by=2"
                    ),
                ]
                if oversized
                else []
            )
            transcode_cmd = [
                self.ffmpeg_path,
                "-i",
                str(video_path),
                *scale_args,
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-r",
                str(int(target_fps)),
                "-pix_fmt",
                target_pixel_format,
                "-c:a",
                "copy",
                "-y",
                str(partial_path),
            ]

            # The visual builder normalizes every clip at once; the transcode
            # limit inside the shared FFmpeg one keeps that to
            # `async_transcode_max_concurrent`, each holding decoded frames at
            # source resolution.
            returncode, transcode_stderr = await transcode_semaphore.run_with_limit(
                ffmpeg_semaphore.run_with_limit(_run_transcode(transcode_cmd))
            )

            if returncode != 0:
                logger.error(
                    "Transcode failed for %s: %s, using original",
                    video_path.name,
                    transcode_stderr.decode(),
                )
                partial_path.unlink(missing_ok=True)
                return video_path

            # The cache name exists only after a zero exit, or a kill
            # mid-transcode leaves a truncated entry the bare exists()
            # reuse would serve forever -- the bounded images' rule.
            os.replace(partial_path, cache_path)

            # The stat-keyed name means a re-downloaded source can never
            # match its predecessor's entry again; sweep the superseded
            # ones (the pre-rename `_normalized.mp4` entries included) or
            # the global cache grows one multi-MB orphan per re-download.
            for stale in cache_dir.glob(f"{video_path.stem}_normalized*"):
                if stale != cache_path:
                    stale.unlink(missing_ok=True)

            if self.debug_mode:
                logger.debug("Transcode complete: %s", cache_path.name)

            return cache_path

        except Exception as e:
            logger.error(
                "Error normalizing video format for %s: %s, using original",
                video_path.name,
                e,
            )
            return video_path

    def _build_ffmpeg_command(
        self,
        input_cmd_parts: list[str],
        video_filters: list[str],
        audio_filters: list[str],
        final_audio_label: str,
        total_video_duration: float,
        output_path: Path,
    ) -> list[str]:
        """Build the complete FFmpeg command.

        Args:
        ----
            input_cmd_parts: Input command parts
            video_filters: Video processing filters
            audio_filters: Audio processing filters
            final_audio_label: Label for final audio stream
            total_video_duration: Target video duration
            output_path: Output file path

        Returns:
        -------
            Complete FFmpeg command as list of strings

        """
        video_settings = self.config.video_settings
        audio_settings = self.config.audio_settings

        all_filters = video_filters + audio_filters
        final_cmd = [
            self.ffmpeg_path,
            "-y",
            "-rw_timeout",
            str(self.config.ffmpeg_settings.rw_timeout_microseconds),
        ] + input_cmd_parts

        final_cmd.extend(["-filter_complex", ";".join(all_filters)])
        final_cmd.extend(["-map", "[v_out]"])

        if final_audio_label:
            final_cmd.extend(
                [
                    "-map",
                    final_audio_label,
                    "-c:a",
                    audio_settings.output_audio_codec,
                    "-b:a",
                    audio_settings.output_audio_bitrate,
                ]
            )

        final_cmd.extend(
            [
                "-c:v",
                video_settings.output_codec,
                "-preset",
                video_settings.output_preset,
                "-pix_fmt",
                video_settings.output_pixel_format,
                "-r",
                str(video_settings.frame_rate),
                "-t",
                str(total_video_duration),
                str(output_path),
            ]
        )

        return final_cmd

    async def _beat_times(self, music_track_path: Path | None) -> list[float] | None:
        """The music's beats when beat snapping is on (design 0005)."""
        video_settings = (
            self.profile_settings.video_settings
            if self.profile_settings
            else self.config.video_settings
        )
        if not video_settings.beat_snap.enabled or music_track_path is None:
            return None
        from src.video.beats import detect_beats

        return await asyncio.to_thread(detect_beats, music_track_path)

    def _sound_effects(
        self,
        total_duration: float,
        spoken_words: list[dict[str, Any]] | None,
    ) -> list[tuple[Path, float]]:
        """The sound effects for this render, when they are on (design 0003)."""
        settings = self.config.audio_settings.sound_effects
        if not settings.enabled:
            return []
        from src.video.sound_effects import (
            plan_events,
            playable_kinds,
            resolve_effects,
        )

        if spoken_words is None:
            logger.info("Sound effects: no word timings, hook only")
        events = plan_events(
            spoken_words or [],
            total_duration,
            settings.max_per_10_sec,
            playable_kinds(settings),
        )
        effects = resolve_effects(settings, events, self.product_id or "")
        kinds = {event.time: event.kind for event in events}
        self.sound_effects_placed = [
            f"{kinds.get(start, '?')}:{path.name}" for path, start in effects
        ]
        logger.info(
            "Sound effects: %d placed (%s)",
            len(effects),
            ", ".join(f"{e.kind}@{e.time:.1f}s" for e in events),
        )
        return effects

    def assembly_choices(self) -> dict[str, Any]:
        """What the last render drew, for its record; an unused feature is None.

        The still-motion move per still, the cuts beat snapping moved, and
        each sound effect as "kind:file" (designs 0001, 0005, 0003), and the
        step-card layout (REQ-VID-153) and how many step screens were
        drawn (REQ-VID-123), and whether the listing video opened the
        render (REQ-VID-016).
        """
        builder = self.visual_builder
        return {
            "still_moves": (list(builder.still_moves) or None) if builder else None,
            "beat_snap_moved": builder.beat_snap_moved if builder else None,
            "sound_effects": list(self.sound_effects_placed) or None,
            # Where the motif was placed, in seconds (REQ-CNT-192).
            "motif_at": list(self.motif_at) or None,
            "step_card_layout": self.step_card_layout,
            "step_visuals": self.step_visual_count,
            "listing_video_opens": builder.lead_video_opened if builder else None,
        }

    def _disclosure_settings(self) -> DisclosureSettings:
        """The overlay settings with the text for this render's language."""
        return self.config.video_settings.disclosure_overlay.model_copy(
            update={"text": self.config.disclosure_text()}
        )

    async def assemble_video(
        self,
        visual_inputs: list[Path],
        voiceover_audio_path: Path | None,
        music_track_path: Path | None,
        output_path: Path,
        subtitle_path: Path | None,
        total_video_duration: float,
        temp_dir: Path,
        debug_mode: bool = False,
        subtitle_upper_path: Path | None = None,
        hook_text: str | None = None,
        hook_headline: str | None = None,
        music_fade_out_sec: float | None = None,
        speech_end_sec: float | None = None,
        spoken_words: list[dict[str, Any]] | None = None,
        step_cards: list[StepCard] | None = None,
        step_visuals: list[tuple[Path, float, float]] | None = None,
        lead_video: Path | None = None,
        timeline: list[tuple[Path, float]] | None = None,
        motif_times: list[float] | None = None,
        verdict_card: VerdictCard | None = None,
        credit_line: CreditLine | None = None,
        music_gain_db: float = 0.0,
    ) -> Path | None:
        """Assemble final video from visual inputs, audio, and subtitles.

        Args:
        ----
            visual_inputs: List of visual input file paths
            voiceover_audio_path: Optional voiceover audio file
            music_track_path: Optional background music file
            output_path: Output video file path
            subtitle_path: Optional subtitle file path (lower line for two-part mode)
            total_video_duration: Target video duration in seconds
            temp_dir: Temporary directory for processing
            debug_mode: Enable debug output
            subtitle_upper_path: Optional upper subtitle file path (two-part mode only)
            hook_text: Spoken script text used to source the hook overlay's
                first sentence when no authored headline is available. None /
                empty (with no headline) skips the overlay even when
                hook_overlay.enabled is True. See overlay_builder.resolve_hook_line.
            hook_headline: Authored short hook headline, distinct from the spoken
                script. When present it is used verbatim as the overlay text
                (preferred over hook_text) so the hook is not a copy of the first
                caption line. See overlay_builder.resolve_hook_line.
            music_fade_out_sec: The music's closing fade when the ending sets
                one; None keeps `music_fade_out_duration`.
            speech_end_sec: Where the speech ends, when the ending measured
                it; an end-placed sting finishes there.
            spoken_words: Whisper's word timings, which place the reveal and
                call-to-action sound effects; None places the hook effect only.
            step_cards: The tutorial's step cards, drawn after the hook when
                `video_settings.graphics` is on (REQ-VID-124).
            step_visuals: The tutorial's step screens and their times, laid
                over the footage when `video_settings.step_visuals` is on
                (REQ-VID-123); they carry the step counter, so the cards are
                not drawn over them.
            lead_video: The listing's own clip, which opens the timeline when
                `lead_with_listing_video` is on (REQ-VID-016).
            timeline: A beat plan's visuals and net lengths in order
                (REQ-VID-177); replaces the assembly strategy's timeline.
            motif_times: Seconds at which the motif plays (REQ-CNT-192).
            verdict_card: A series episode's verdict stamp and its time
                (REQ-VID-167); None draws none.
            credit_line: The commenter credit and its time (REQ-VID-168);
                None draws none.
            music_gain_db: A library track's gain to the shared loudness,
                added to the music level (REQ-CNT-209).

        Returns:
        -------
            Path to assembled video file or None if failed

        """
        logger.info(
            "Starting single-pass video assembly for '%s'. Target Duration: %.2fs",
            output_path.name,
            total_video_duration,
        )
        if not visual_inputs:
            logger.error("No visual inputs provided for video assembly.")
            return None

        # Ensure builders are initialized
        if not self.subtitle_builder or not self.visual_builder:
            logger.error("Builders not initialized. Call set_profile_settings first.")
            return None

        with tempfile.TemporaryDirectory() as temp_sub_dir:
            # Check if dual subtitle mode is enabled
            upper_exists = (
                subtitle_upper_path.exists() if subtitle_upper_path else False
            )
            logger.debug(
                "Checking dual subtitle mode: subtitle_upper_path=%s, exists=%s",
                subtitle_upper_path,
                upper_exists,
            )

            # Build visual chain first (needed for subtitle positioning)
            video_settings_dict = self._get_effective_video_settings()
            is_relative_mode = video_settings_dict.get("subtitle_relative_mode", True)

            self.visual_builder.beat_times = await self._beat_times(music_track_path)
            self.visual_builder.lead_video = lead_video
            self.visual_builder.timeline = timeline
            visual_chain_result = await self.visual_builder.build_visual_chain(
                visual_inputs,
                total_video_duration,
                is_relative_mode,
                video_settings_dict,
                temp_dir=temp_dir,
            )
            visual_chain_result = apply_step_visuals(
                visual_chain_result, step_visuals or []
            )
            self._write_visual_timeline(
                temp_dir, visual_chain_result[2], step_visuals or []
            )
            self.step_visual_count = len(step_visuals) if step_visuals else None
            if step_visuals:
                # One graphic at a time (design 0019): the screen shows the
                # counter and the path itself.
                step_cards = None

            if subtitle_upper_path and subtitle_upper_path.exists():
                logger.info("Two-part subtitle mode: rendering dual subtitle lines")
                (
                    video_filters,
                    input_cmd_parts,
                ) = await self.subtitle_builder.build_dual_subtitle_graph(
                    visual_chain_result,
                    subtitle_path,
                    subtitle_upper_path,
                    Path(temp_sub_dir),
                )
            else:
                (
                    video_filters,
                    input_cmd_parts,
                ) = await self.subtitle_builder.build_subtitle_graph(
                    visual_chain_result,
                    subtitle_path,
                    Path(temp_sub_dir),
                )

            # Burn the persistent disclosure overlay (#ad / #publi etc.) as the
            # final video filter. Required by FTC's two-punch guidance: the
            # caption text disclosure (Phase 0.2) is not enough on its own.
            frame_height = self.config.video_settings.resolution[1]
            base_font_pct = self.config.video_settings.base_font_height_percent
            subtitle_font_size_pixels = max(8, int(round(frame_height * base_font_pct)))

            # Phase 1.2c / Issue #102: burn the hook overlay BEFORE the
            # disclosure so the disclosure stays on top in the z-order.
            # The first sentence of the script is the hook text; an empty
            # hook_text (no script available) makes the overlay a no-op.
            video_filters = self._opening_overlay(
                video_filters,
                hook_headline,
                hook_text,
                subtitle_font_size_pixels,
                temp_dir,
            )

            # Step cards, timed after the hook (REQ-VID-124), in the layout
            # this product draws (REQ-VID-153), recorded when any is drawn.
            unchanged = video_filters
            video_filters = apply_step_card_overlay(
                video_filters,
                self.config.video_settings.graphics,
                step_cards or [],
                subtitle_font_size_pixels,
                self.config.video_settings.resolution[0],
                temp_dir,
                product_id=self.product_id,
            )
            self.step_card_layout = (
                pick_step_card_layout(
                    self.config.video_settings.graphics.layouts, self.product_id
                )
                if video_filters != unchanged
                else None
            )

            # A series episode's verdict stamp (REQ-VID-167), before the
            # disclosure so the disclosure keeps the top of the z-order.
            video_filters = apply_verdict_card(
                video_filters,
                verdict_card,
                self.config.video_settings.hook_overlay,
                subtitle_font_size_pixels,
                self.config.video_settings.resolution[0],
                temp_dir,
            )
            # The commenter credit while the claim is spoken (REQ-VID-168).
            video_filters = apply_credit_line(
                video_filters,
                credit_line,
                self.config.video_settings.hook_overlay,
                subtitle_font_size_pixels,
                self.config.video_settings.resolution[0],
                temp_dir,
            )

            # The static upper line, before the disclosure so the disclosure
            # keeps the top of the z-order. Engine-independent by design: the
            # pycaps burn composes over this output, and the FFmpeg caption
            # fallback runs after it, so the line survives both (#88).
            # The profile-merged object, not the global one: a profile
            # override that nothing reads is the fourth-condition
            # failure this repo documents.
            upper = (
                self.profile_settings.video_settings.upper_line
                if self.profile_settings is not None
                else self.config.video_settings.upper_line
            )
            video_filters = apply_upper_line_overlay(
                video_filters,
                upper,
                self.upper_line_text,
                subtitle_font_size_pixels,
                frame_height,
                temp_dir,
            )

            disclosure = self._disclosure_settings()
            if self.carries_affiliate_content:
                video_filters = apply_disclosure_overlay(
                    video_filters, disclosure, subtitle_font_size_pixels, temp_dir
                )
            else:
                logger.info(
                    "Disclosure overlay skipped: this render carries no "
                    "affiliate content to disclose"
                )

            # Audio inputs and the mix, the sting included
            audio_filters, final_audio_label = await self.audio_builder.build_mix(
                input_cmd_parts,
                voiceover_audio_path,
                music_track_path,
                total_video_duration,
                self.media_inspector,
                music_fade_out_sec=music_fade_out_sec,
                speech_end_sec=speech_end_sec,
                sound_effects=self._sound_effects(total_video_duration, spoken_words),
                motif_times=motif_times,
                music_gain_db=music_gain_db,
            )
            self.motif_at = list(self.audio_builder.motif_placed)

            # FFmpeg writes here, not to the finished name. A killed encode
            # leaves a truncated file, and a timeout kills it: both attempts
            # in #398 left a non-zero `.mp4` under the finished render's
            # name, failing `ffprobe` with `moov atom not found`. Anything
            # checking for existence rather than validity accepts that as a
            # completed render. The finished name is only ever created by the
            # rename below, so it cannot exist unless ffmpeg exited 0.
            #
            # In `temp_dir`, not beside the output. A sibling
            # `video_<id>_<profile>.partial.mp4` is matched by the
            # publisher's own `video_{asin}_*.mp4` discovery glob, and sorts
            # ahead of a second profile's finished render, so a kill that
            # skips the cleanup below -- an OOM or a SIGTERM, where `finally`
            # does not run -- would leave an unplayable file for the
            # publisher to select and upload. `temp_dir` is inside the run
            # directory, so the rename stays on one filesystem and stays
            # atomic, and the existing temp cleanup removes anything left
            # behind.
            #
            # The suffix is kept so ffmpeg still infers the muxer from it.
            partial_path = temp_dir / f"{output_path.stem}.partial{output_path.suffix}"

            # Build complete FFmpeg command
            final_cmd = self._build_ffmpeg_command(
                input_cmd_parts,
                video_filters,
                audio_filters,
                final_audio_label,
                total_video_duration,
                partial_path,
            )

            ensure_dirs_exist(output_path)
            ensure_dirs_exist(partial_path)

            command_log_path = temp_dir / f"{output_path.stem}_ffmpeg_command.log"

            try:
                # Bounded by what remains of the render's budget, for the
                # same reason the STT limit is (#398): a flat limit larger
                # than the time left is a promise the run cannot keep, and
                # the outer timeout then cancels the encode with this limit
                # unreached, so the log blames the pipeline rather than the
                # step that ran out. Never raises the configured value.
                assembly_timeout = float(
                    self.config.ffmpeg_settings.final_assembly_timeout_sec
                )
                remaining = remaining_pipeline_seconds()
                if remaining is not None and remaining < assembly_timeout:
                    logger.info(
                        "Final assembly limited to %.1fs by the render's "
                        "remaining budget, below the configured %.1fs",
                        remaining,
                        assembly_timeout,
                    )
                    assembly_timeout = remaining

                success, stdout, stderr = await ffmpeg_semaphore.run_with_limit(
                    async_run_ffmpeg(
                        final_cmd,
                        timeout_sec=assembly_timeout,
                        log_path=command_log_path,
                    )
                )

                if success:
                    # Atomic within a filesystem, so no reader sees a partial
                    # file under the finished name.
                    os.replace(partial_path, output_path)
                    logger.info("Successfully assembled video: %s", output_path)
                    return output_path
                logger.error("FFmpeg failed. Stderr: %s", stderr)
                return None
            finally:
                # Runs on cancellation too, which is how the pipeline timeout
                # arrives here, so a killed encode leaves nothing behind. A
                # successful rename has already moved the file, so this is a
                # no-op on the happy path.
                partial_path.unlink(missing_ok=True)
