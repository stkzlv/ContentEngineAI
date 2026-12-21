# src/video/config/core_models.py
"""Core configuration models including VideoConfig, paths, cleanup, and optimization."""

import fnmatch
import json
import logging
import shutil
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from src.ai.llm_settings import LLMSettings

# Platform-specific metadata models (no circular import after extracting LLMSettings)
from src.ai.platform_metadata.models import PlatformMetadataSettings
from src.utils import MAX_FILENAME_LENGTH
from src.utils.config_overlay import ConfigOverlayError, read_config_yaml
from src.utils.outputs_paths import GLOBAL_DIR_NAMES, is_product_directory
from src.video.config.audio_models import (
    AudioProcessingSettings,
    AudioSettings,
    GoogleCloudSTTSettings,
    TTSConfig,
)
from src.video.config.constants import (
    DEFAULT_FALLBACK_FONT,
    DEFAULT_WHISPER_MODEL_DIR,
    FALLBACK_FONT_ALTERNATIVES,
    FONT_FILE_EXTENSIONS,
    FONT_REGULAR_SUFFIXES,
)
from src.video.config.identity_models import NarratorIdentities
from src.video.config.series_models import SeriesConfig
from src.video.config.structure_models import ScriptStructures
from src.video.config.subtitle_models import (
    ColorPoolEntry,
    FontPoolEntry,
    PlatformSafeZone,  # re-exported here for backward compat with existing imports
    StylePresetConfig,
    SubtitleEffectsSettings,
    SubtitleSegmentationSettings,
    SubtitleSettings,
)

__all_reexported__ = ["PlatformSafeZone"]
from src.video.config.visual_models import (
    CTADetectionSettings,
    MediaSettings,
    MediaValidationSettings,
    MergedProfileSettings,
    ProfileInfo,
    StockMediaSettings,
    SystemTimeouts,
    VideoProcessingSettings,
    VideoProfile,
    VideoSettings,
)

logger = logging.getLogger(__name__)


def _project_root_factory() -> Path:
    """One source for the repo root, shared with outputs_paths.

    Hand-counted ``.parent`` chains have already broken once during a file
    move (the stray ``src/outputs`` tree); a structural test bans them now.
    """
    from src.utils.outputs_paths import get_project_root

    return get_project_root()


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` onto a copy of ``base``.

    Dicts merge key-by-key; non-dict values on either side replace the
    corresponding base entry entirely. Used for nested profile overrides
    (e.g. ``two_part_subtitles``) where a profile should only need to
    specify the fields that differ from the global block.
    """
    result = dict(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


class DescriptionSettings(BaseModel):
    """Configuration settings for AI-generated video descriptions.

    Controls the generation of social media descriptions using LLM providers.
    Supports both legacy unified mode and new platform-specific metadata generation.
    """

    enabled: bool = Field(True, description="Enable or disable description generation")
    prompt_template_path: str = Field(
        "src/ai/prompts/video_description.md",
        description="Path to prompt template file for description generation",
    )
    target_platforms: list[str] = Field(
        ["tiktok", "youtube", "instagram"],
        description="Target platforms for description optimization",
    )
    max_tokens: int = Field(200, description="Maximum tokens for LLM response")
    min_description_chars: int = Field(
        50, description="Minimum character count for valid descriptions"
    )
    min_description_words: int = Field(
        10, description="Minimum word count for valid descriptions"
    )
    require_hashtags: bool = Field(
        True, description="Whether descriptions must include hashtags"
    )
    require_ad_hashtag: bool = Field(
        True, description="Whether descriptions must include #ad hashtag"
    )

    # Metadata mode: unified (single for all platforms) or optimized (platform-specific)
    metadata_mode: Literal["unified", "optimized"] = Field(
        "unified",
        description=(
            "Metadata mode: 'unified' (single title/description/hashtags for all "
            "platforms) or 'optimized' (platform-specific SEO-tailored metadata)"
        ),
    )

    short_product_titles: bool = Field(
        False,
        description=(
            "Unified mode: give a product video a short written title from its "
            "keyword and hook headline instead of the store listing title. It "
            "changes published titles, so it stays off until the reach-test "
            "readout (design 0009)."
        ),
    )

    music_credit: bool = Field(
        True,
        description=(
            "Record a credit line for a music track whose licence requires "
            "attribution, which the publisher adds after the description "
            "(REQ-CMP-027). A CC0 track and a local stock file get none."
        ),
    )

    sources_line: bool = Field(
        True,
        description=(
            "End a topic's description with a line naming each of its "
            "sources and its host (REQ-CNT-206)."
        ),
    )

    platform_metadata: PlatformMetadataSettings | None = Field(
        None,
        description=(
            "Platform-specific metadata settings. If None, uses legacy unified "
            "description mode for backward compatibility."
        ),
    )


class FFmpegSettings(BaseModel):
    executable_path: str | None = Field(None)
    temp_ffmpeg_dir: str = Field("ffmpeg_work")
    intermediate_segment_preset: str = Field("ultrafast")
    final_assembly_timeout_sec: int = Field(
        1800,
        description="Seconds allowed for the final FFmpeg assembly. Sits "
        "inside pipeline_timeout_sec, so raising either alone leaves the "
        "other binding. See config/performance.yaml for the measurements.",
    )
    rw_timeout_microseconds: int = Field(30000000)  # 30 seconds for I/O operations
    verification_timeout_sec: int = Field(
        30,
        description="Timeout in seconds for video verification subprocess. "
        "Controls how long to wait for ffprobe verification before failing. "
        "Increase if verifying very large or slow-to-probe videos.",
    )


class AttributionSettings(BaseModel):
    attribution_file_name: str = Field("ATTRIBUTIONS.txt")
    attribution_template: str
    attribution_entry_template: str


class WhisperSettings(BaseModel):
    model_config = {"protected_namespaces": ()}

    enabled: bool = Field(True)
    model_size: str = Field("small")
    model_device: str = Field("cpu")
    model_in_memory: bool = Field(False)
    model_download_root: str = Field("")
    temperature: float = Field(0.0)
    language: str = Field("en")
    beam_size: int = Field(5)
    fp16: bool = Field(False)
    compression_ratio_threshold: float = Field(2.4)
    logprob_threshold: float = Field(-1.0)
    no_speech_threshold: float = Field(0.2)
    condition_on_previous_text: bool = Field(True)
    task: str = Field("transcribe")
    patience: float | None = Field(None)

    # Timeout settings for Whisper processing.
    #
    # The limit is derived from audio duration, which says nothing about how
    # fast this machine transcribes. Measured on 26.3s of audio: 268.5s on an
    # idle 16-core box and 305.5s under load, against a 277.7s limit at the
    # old 6.0 multiplier -- so the margin on a healthy machine was nine
    # seconds and any contention lost the render. `nice`-d batch runs (the
    # documented way to render) are exactly the contended case.
    base_timeout_sec: int = Field(120)
    duration_multiplier: float = Field(15.0)
    max_timeout_sec: int = Field(1800)
    # A timeout discards a render that has already paid for the LLM script and
    # the TTS voiceover, so one retry on a widened limit is far cheaper than
    # the loss. 0 restores the single attempt.
    timeout_retry_attempts: int = Field(1)
    timeout_retry_multiplier: float = Field(2.0)
    progress_monitor_interval_sec: int = Field(30)
    enable_resource_monitoring: bool = Field(True)
    enable_resource_cleanup: bool = Field(True)


class ApiSettings(BaseModel):
    """Configuration for API timeouts, retries, and network settings."""

    model_config = {"extra": "forbid"}

    llm_model_fetch_timeout_sec: int = Field(30)  # Configurable via YAML
    llm_retry_attempts: int = Field(3)  # Configurable via YAML
    llm_retry_min_wait_sec: int = Field(1)  # Configurable via YAML
    llm_retry_max_wait_sec: int = Field(30)  # Configurable via YAML
    llm_retry_multiplier: int = Field(2)  # Configurable via YAML
    stock_media_concurrent_downloads: int = Field(5)
    stock_media_search_multiplier: int = Field(2)
    stock_media_max_per_page: int = Field(80)
    download_timeout_sec: int = Field(30)
    download_retry_attempts: int = Field(3)
    download_retry_min_wait_sec: int = Field(1)
    download_retry_max_wait_sec: int = Field(10)


class TextProcessingSettings(BaseModel):
    """Configuration for text processing and subtitle generation."""

    script_chars_per_second_estimate: int = Field(15)
    script_min_duration_sec: float = Field(0.05)
    subtitle_text_similarity_min_confidence: float = Field(0.5)
    subtitle_min_segment_duration_sec: float = Field(0.1)
    subtitle_max_segment_duration_sec: float = Field(5.0)
    subtitle_min_words_per_segment: int = Field(3)
    subtitle_max_words_per_segment: int = Field(10)
    subtitle_max_chars_per_line: int = Field(42)
    subtitle_min_segment_gap_sec: float = Field(0.1)


class FilesystemSettings(BaseModel):
    """Configuration for file system operations and supported formats."""

    temp_file_cleanup_delay_sec: int = Field(5)
    file_operation_timeout_sec: int = Field(30)
    max_filename_length: int = Field(MAX_FILENAME_LENGTH)
    supported_image_extensions: list[str] = Field(
        [".jpg", ".jpeg", ".png", ".webp", ".bmp"]
    )
    supported_video_extensions: list[str] = Field(
        [".mp4", ".avi", ".mov", ".mkv", ".webm"]
    )
    supported_audio_extensions: list[str] = Field([".wav", ".mp3", ".aac", ".flac"])


class TextRenderingSettings(BaseModel):
    """Configuration for text rendering and character width estimation."""

    # Platform safe zone
    safe_zone: PlatformSafeZone = Field(default_factory=PlatformSafeZone)

    # Character width factors
    narrow_char_width_factor: float = Field(
        0.4, description="Width factor for narrow characters (i, l, etc.)"
    )
    wide_char_width_factor: float = Field(
        1.2, description="Width factor for wide characters (m, w, etc.)"
    )
    space_char_width_factor: float = Field(
        0.3, description="Width factor for space characters"
    )

    # Content-aware positioning
    content_aware_font_offset_multiplier: float = Field(
        5.5,
        description="Font offset multiplier for content-aware subtitle positioning. "
        "Controls how far subtitles are offset from detected content boundaries. "
        "Higher values = more spacing between subtitles and content. "
        "Used in calculate_position() to avoid overlapping visual elements.",
    )


class ScraperTimingSettings(BaseModel):
    """Configuration for scraper delays and timeouts."""

    # Download parameters
    download_timeout_sec: int = Field(30, description="Download timeout in seconds")
    download_chunk_size: int = Field(8192, description="Download chunk size in bytes")
    validation_timeout_sec: int = Field(
        10, description="File validation timeout in seconds"
    )
    max_concurrent_downloads: int = Field(5, description="Maximum concurrent downloads")

    # Retry configuration
    default_max_retries: int = Field(3, description="Default maximum retry attempts")
    base_delay_sec: float = Field(
        1.0, description="Base delay between retries in seconds"
    )
    backoff_factor: float = Field(2.0, description="Exponential backoff factor")
    max_delay_sec: float = Field(
        60.0, description="Maximum delay between retries in seconds"
    )

    # Filename and browser settings
    max_filename_length: int = Field(200, description="Maximum filename length")
    browser_size_percent: float = Field(
        0.8, description="Browser window size as percentage of monitor"
    )

    # Human simulation delays
    human_delay_min_sec: float = Field(
        0.5, description="Minimum human-like delay in seconds"
    )
    human_delay_max_sec: float = Field(
        2.0, description="Maximum human-like delay in seconds"
    )


class LLMValidationSettings(BaseModel):
    """Configuration for LLM response validation."""

    # Retry parameters
    llm_max_retry_attempts: int = Field(
        2, description="Maximum retry attempts for LLM requests"
    )

    # Description validation thresholds
    min_description_chars: int = Field(
        50, description="Minimum character length for generated descriptions"
    )
    min_description_words: int = Field(
        10, description="Minimum word count for generated descriptions"
    )
    description_retry_attempts: int = Field(
        2, description="Maximum retry attempts for incomplete descriptions"
    )


class DebugSettings(BaseModel):
    """Configuration for debug output and development settings."""

    model_config = ConfigDict(extra="forbid")

    operation_timing_threshold_sec: float = Field(180.0)
    # Peak memory is the whole process tree since 0.121.11, and a stock
    # render's tree passes 4 GB while Whisper and the subtitle renderer's
    # Chromium are both alive; the warning sits just under the 6 GB
    # cgroup cap the lowpri targets impose, where it means something.
    memory_usage_warning_mb: int = Field(5000)


class ProductFiles(BaseModel):
    """File names within each product directory"""

    scraped_data: str = Field("data.json")
    script: str = Field("script.txt")
    description: str = Field("description.txt")
    voiceover: str = Field("voiceover.wav")
    subtitles: str = Field("subtitles.srt")
    final_video: str = Field("video_{profile}.mp4")
    attribution: str = Field("attributions.txt")


class ProductTempFiles(BaseModel):
    """Temporary/debug files within product temp directory"""

    pipeline_state: str = Field("pipeline_state.json")
    performance: str = Field("performance.json")
    ffmpeg_log: str = Field("ffmpeg_command.log")
    media_validation_report: str = Field("media_validation_report.json")
    whisper_result_raw: str = Field("whisper_result_raw.json")
    whisper_vs_script: str = Field("whisper_vs_script.txt")
    whisper_word_list: str = Field("whisper_word_list.json")
    gathered_visuals: str = Field("gathered_visuals.json")
    music_choice: str = Field("music_choice.json")
    script_fact_check: str = Field("script_fact_check.json")
    voiceover_duration: str = Field("voiceover_duration.txt")
    script_prompt: str = Field("script_prompt.txt")


class ProductSubdirs(BaseModel):
    """Subdirectories within each product directory"""

    images: str = Field("images")
    videos: str = Field("videos")
    music: str = Field("music")
    temp: str = Field("temp")


class GlobalDirs(BaseModel):
    """Global directories shared across all products"""

    cache: str = Field("cache")
    logs: str = Field("logs")
    reports: str = Field("reports")
    temp: str = Field("temp")


class OutputStructure(BaseModel):
    """Simplified, product-oriented output structure"""

    product_directory_pattern: str = Field("{product_id}")
    product_files: ProductFiles = Field(default_factory=lambda: ProductFiles())  # type: ignore[call-arg]
    product_temp_files: ProductTempFiles = Field(default_factory=ProductTempFiles)  # type: ignore[arg-type]
    product_subdirs: ProductSubdirs = Field(default_factory=lambda: ProductSubdirs())  # type: ignore[call-arg]
    global_dirs: GlobalDirs = Field(default_factory=lambda: GlobalDirs())  # type: ignore[call-arg]


class CleanupConfig(BaseModel):
    """Cleanup and maintenance settings"""

    debug_file_patterns: list[str] = Field(
        [
            "incomplete_script_*.txt",  # AI model attempt files
            "voiceover_whisper_*.json",  # Whisper debug outputs
            "voiceover_whisper_*.txt",  # Whisper comparison files
            "*_ffmpeg_command.log",  # FFmpeg command logs
        ]
    )


class PathConfig(BaseModel):
    """Path building configuration"""

    cleanup: CleanupConfig = Field(default_factory=lambda: CleanupConfig())  # type: ignore[call-arg]

    # Internal files configuration
    gathered_visuals: str = Field("gathered_visuals.json")
    temp_dir: str = Field("temp")
    music_dir: str = Field("music")


# Removed FilePatterns class - replaced by simplified ProductFiles


class CleanupSettings(BaseModel):
    enabled: bool = Field(True)
    dry_run: bool = Field(False)
    max_age_days: int = Field(7)
    preserve_patterns: list[str] = Field(
        [
            "*.md",
            "*.txt",
            ".gitkeep",
            "cache/**",
            "backup/**",
            # Top-level tracking files. Without these, `make clean-outputs`
            # silently wipes the publish registry, history, and cleanup audit
            # whenever they age past max_age_days.
            "published_products.json",
            "published_products.csv",
            "publish_history.json",
            "schedule.json",
            "post_metrics.json",
            "cleanup_audit.json",
            # The durable-state directory. These files are the ones a
            # cleanup must never take: the publish history backs the
            # duplicate guard, registry rows for cleaned product dirs are
            # unrecoverable, and day-N metrics age out of the provider's
            # retention permanently. The bare names above stay for trees
            # that predate the state/ migration.
            "state",
            "state/**",
        ]
    )
    force_cleanup_patterns: list[str] = Field(
        ["*.tmp", "*.temp", "~*", ".DS_Store", "Thumbs.db", "*.log.old"]
    )
    cleanup_empty_dirs: bool = Field(True)
    create_report: bool = Field(True)
    report_file: str = Field("cleanup_report.json")


class OptimizationSettings(BaseModel):
    # Background Processing Configuration
    background_max_concurrent_tasks: int = Field(3)
    background_thread_pool_workers: int = Field(2)
    background_cache_ttl_sec: int = Field(600)
    stock_media_prefetch_priority: int = Field(2)
    tts_warming_priority: int = Field(3)
    background_max_recent_completed: int = Field(5)
    background_cleanup_timeout_sec: float = Field(5.0)
    stock_prefetch_max_images: int = Field(3)
    stock_prefetch_max_videos: int = Field(2)
    stock_prefetch_max_keywords: int = Field(5)
    stock_prefetch_top_keywords: int = Field(2)
    stock_keyword_min_length: int = Field(3)
    stock_max_descriptive_words: int = Field(3)

    # Performance Monitoring Configuration: the history cap and the peak
    # sampler's interval. The report tool takes its limits from its own
    # command line, so nothing else about reporting lives here.
    performance_history_max_runs: int = Field(100)
    performance_monitoring_interval_sec: float = Field(0.1)

    # Connection Pooling Configuration
    connection_pool_total_limit: int = Field(100)
    connection_pool_host_limit: int = Field(20)
    connection_pool_dns_ttl_sec: int = Field(300)
    connection_pool_keepalive_timeout_sec: int = Field(60)
    connection_pool_cleanup_interval_sec: int = Field(300)
    connection_pool_total_timeout_sec: int = Field(300)
    connection_pool_connect_timeout_sec: int = Field(30)
    connection_pool_read_timeout_sec: int = Field(60)
    download_manager_max_concurrent: int = Field(5)
    download_chunk_size_bytes: int = Field(8192)

    # Async I/O Configuration
    async_ffmpeg_max_concurrent: int = Field(4, ge=1)
    # Of those, how many may be stock-clip transcodes: each holds decoded
    # frames at source size, 1.5 GB for a 4K 60 fps clip.
    async_transcode_max_concurrent: int = Field(2, ge=1)
    async_default_timeout_sec: int = Field(300)
    async_ffprobe_timeout_sec: int = Field(30)


def _default_font_pool() -> list[FontPoolEntry]:
    """Curated bold sans-serif font pool. Serif fonts excluded by design."""
    return [
        FontPoolEntry(
            name="Montserrat",
            file="Montserrat-Bold.ttf",
            ffmpeg_name="Montserrat-Bold",
            system_fallback="Arial",
        ),
        FontPoolEntry(
            name="Poppins",
            file="Poppins-Bold.ttf",
            ffmpeg_name="Poppins-Bold",
            system_fallback="Arial",
        ),
        FontPoolEntry(
            name="Gabarito",
            file="Gabarito-Bold.ttf",
            ffmpeg_name="Gabarito-Bold",
            system_fallback="Arial",
        ),
        FontPoolEntry(
            name="Rubik",
            file="Rubik-Bold.ttf",
            ffmpeg_name="Rubik-Bold",
            system_fallback="Arial",
        ),
    ]


def _default_color_pool() -> list[ColorPoolEntry]:
    """Curated high-contrast color pool. WCAG AA-compliant pairs only."""
    return [
        ColorPoolEntry(
            name="classic",
            display_name="Classic",
            font_color="&H00FFFFFF",
            outline_color="&H00000000",
            description="White on black stroke (21:1 contrast, WCAG AAA)",
        ),
        ColorPoolEntry(
            name="high_contrast",
            display_name="High Contrast",
            font_color="&H0000FFFF",
            outline_color="&H00000000",
            description="Yellow on black stroke - high visibility",
        ),
        ColorPoolEntry(
            name="neon_green",
            display_name="Neon Green",
            font_color="&H004CFF00",
            outline_color="&H00000000",
            description="Bright green on black - high-energy highlight",
        ),
        ColorPoolEntry(
            name="brand_yellow",
            display_name="Brand Yellow",
            font_color="&H0000EBFF",
            outline_color="&H00000000",
            description="Saturated yellow on black - highest-converting per Submagic",
        ),
    ]


class BatchSettings(BaseModel):
    """The producer's `--batch` settings (`batch:` in video_production.yaml)."""

    model_config = ConfigDict(extra="forbid")

    profile_pool: list[str] = Field(
        default_factory=list,
        description="Profiles `--random-profile` draws from when "
        "`--profile-pool` is not passed. Empty means every eligible profile.",
    )


class MemoryGuardSettings(BaseModel):
    """Wait before each render until the machine has its budget free."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(default=True)
    # A stock render's process tree peaks at 4.1-4.3 GB with Whisper and the
    # caption browser alive (docs/testing.md); image profiles near 4 GB.
    min_available_gb: float = Field(default=4.5, ge=0)
    # Added to min_available_gb when the two are checked together: other apps
    # need somewhere to go as the render, which cannot swap, grows.
    min_swap_free_gb: float = Field(default=1.0, ge=0)
    wait_sec: float = Field(default=900, ge=0)
    poll_sec: float = Field(default=30, gt=0)


class TopicSourcesSettings(BaseModel):
    """What a topic's sources check does with a number they don't give."""

    model_config = ConfigDict(extra="forbid")

    unsourced_numbers: Literal["report", "stop"] = Field(
        default="report",
        description=(
            "A script number no source's `values` give (REQ-CNT-204): "
            "`report` logs it, `stop` ends the run before voicing."
        ),
    )


class ChartSettings(BaseModel):
    """Chart beats drawn from a data file (design 0047)."""

    model_config = ConfigDict(extra="forbid")

    # The most rows a chart draws; a longer file is refused before voicing.
    max_points: int = Field(default=12, ge=1, le=60)
    # How long one value takes to come in; a named value is in before its word.
    reveal_sec: float = Field(default=0.5, gt=0, le=5)


class RenderChecksSettings(BaseModel):
    """Checks on the finished render (design 0049, REQ-VID-190 to 196)."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(default=True)
    # Corrects a loudness miss with the video stream copied, and remuxes a
    # file whose index is not first. Off: both are reported only.
    correct: bool = Field(default=True)
    loudness_tolerance_lu: float = Field(default=1.0, gt=0)
    min_black_sec: float = Field(default=0.5, gt=0)
    # Freezes inside a still image or a step screen are planned holds.
    max_freeze_sec: float = Field(default=2.0, gt=0)
    # The spoken target is widened by this much each side for the outro.
    length_tolerance_sec: float = Field(default=3.0, ge=0)
    timeout_sec: float = Field(default=300.0, gt=0)
    fail_on: list[Literal["loudness", "black", "freeze", "faststart", "length"]] = (
        Field(default_factory=list)
    )


class VideoConfig(BaseModel):
    global_output_directory: str = Field("outputs")
    output_structure: OutputStructure = Field(
        default_factory=lambda: OutputStructure()  # type: ignore[call-arg]
    )
    path_config: PathConfig = Field(
        default_factory=lambda: PathConfig()  # type: ignore[call-arg]
    )
    cleanup_settings: CleanupSettings = Field(
        default_factory=lambda: CleanupSettings()  # type: ignore[call-arg]
    )
    batch: BatchSettings = Field(default_factory=BatchSettings)
    memory_guard: MemoryGuardSettings = Field(default_factory=MemoryGuardSettings)
    topic_sources: TopicSourcesSettings = Field(default_factory=TopicSourcesSettings)
    render_checks: RenderChecksSettings = Field(default_factory=RenderChecksSettings)
    charts: ChartSettings = Field(default_factory=ChartSettings)
    pipeline_timeout_sec: int = Field(
        2700,
        description="Total pipeline timeout in seconds. Sized against "
        "measured renders under contention rather than as a round number; "
        "see config/core.yaml. Steps that derive their own limits are "
        "bounded by whatever remains of it.",
    )
    outro_duration_sec: float = Field(
        1.0,
        description="Duration in seconds after voiceover ends for music fade-out. "
        "This creates a smooth ending where background music fades out gracefully.",
    )
    video_settings: VideoSettings
    media_settings: MediaSettings
    audio_settings: AudioSettings
    tts_config: TTSConfig
    llm_settings: LLMSettings
    description_settings: DescriptionSettings
    stock_media_settings: StockMediaSettings
    ffmpeg_settings: FFmpegSettings
    subtitle_settings: dict[str, Any]  # Now loaded from config/subtitles.yaml
    whisper_settings: WhisperSettings
    google_cloud_stt_settings: GoogleCloudSTTSettings | None = Field(None)
    video_profiles: dict[str, VideoProfile]
    # One recurring narrator identity per content kind (REQ-CNT-168); empty
    # in the bundled config.
    narrator_identity: NarratorIdentities = Field(default_factory=NarratorIdentities)
    # Script-shape targets per content kind (REQ-CNT-189); off in the bundled
    # config.
    script_structure: ScriptStructures = Field(default_factory=ScriptStructures)
    # Named recurring series (REQ-CNT-193); none in the bundled config.
    series: dict[str, SeriesConfig] = Field(default_factory=dict)
    aspect_ratio: dict[str, Any] = Field(
        default_factory=lambda: {"smart_scale_tolerance": 0.10}
    )
    format_normalization: dict[str, Any] = Field(
        default_factory=lambda: {
            "target_fps": 30.0,
            "fps_tolerance": 0.1,
            "default_fps_string": "30/1",
            "target_codec": "h264",
            "target_pixel_format": "yuv420p",
        }
    )

    # New configuration sections for magic numbers
    api_settings: ApiSettings | None = Field(None)
    text_processing: TextProcessingSettings | None = Field(None)
    audio_processing: AudioProcessingSettings | None = Field(None)
    video_processing: VideoProcessingSettings | None = Field(None)
    filesystem: FilesystemSettings | None = Field(None)
    debug_settings: DebugSettings | None = Field(None)
    optimization_settings: OptimizationSettings | None = Field(None)

    # ASS effects and text rendering configuration
    subtitle_effects: SubtitleEffectsSettings | None = Field(None)
    text_rendering: TextRenderingSettings | None = Field(None)
    subtitle_segmentation: SubtitleSegmentationSettings | None = Field(None)
    style_presets: dict[str, StylePresetConfig] = Field(
        default_factory=lambda: {
            "minimal": StylePresetConfig(
                description="Clean, simple styling with no effects",
                font_name="Montserrat",
                outline_thickness=2,
                shadow=False,
            ),
            "modern": StylePresetConfig(
                description="Bold sans-serif with karaoke highlighting",
                font_name="Montserrat",
                outline_thickness=3,
                shadow=True,
                effects=["karaoke"],
            ),
            "bold": StylePresetConfig(
                description="High-impact bold styling with strong outline",
                font_name="Gabarito",
                outline_thickness=4,
                shadow=True,
                effects=["fade"],
            ),
            "animated": StylePresetConfig(
                description="Karaoke with subtitle motion for playful tones",
                font_name="Gabarito",
                outline_thickness=3,
                shadow=True,
                effects=["karaoke"],
            ),
            "random": StylePresetConfig(
                description="Randomized bold sans-serif with per-video effect",
                font_name="Montserrat",
                outline_thickness=3,
                shadow=True,
                effects=["karaoke", "fade", "typewriter"],
            ),
        }
    )
    font_pool: list[FontPoolEntry] = Field(default_factory=_default_font_pool)
    color_pool: list[ColorPoolEntry] = Field(default_factory=_default_color_pool)
    scraper_timing: ScraperTimingSettings | None = Field(None)
    media_validation: MediaValidationSettings | None = Field(None)
    llm_validation: LLMValidationSettings | None = Field(None)
    cta_detection: CTADetectionSettings | None = Field(None)
    system_timeouts: SystemTimeouts = Field(
        default_factory=lambda: SystemTimeouts(),  # type: ignore[call-arg]
        description="Timeouts for local system commands. Carried by "
        "config/core.yaml and merged into this config, but undeclared here "
        "until the dotted-string reader that served it was removed.",
    )

    project_root: Path = Field(
        default_factory=_project_root_factory,
        init=False,
    )
    global_output_root_path: Path = Field(default_factory=Path, init=False)
    video_production_base_runs_path: Path = Field(default_factory=Path, init=False)
    general_video_producer_log_dir_path: Path = Field(default_factory=Path, init=False)
    scraper_data_base_path: Path = Field(default_factory=Path, init=False)
    secrets: dict[str, str] = Field(default_factory=dict, init=False)

    @model_validator(mode="after")
    def derive_and_resolve_paths(self) -> "VideoConfig":
        self.global_output_root_path = self.project_root / self.global_output_directory

        # For backward compatibility, keep some basic paths
        self.video_production_base_runs_path = self.global_output_root_path
        self.general_video_producer_log_dir_path = (
            self.global_output_root_path / self.output_structure.global_dirs.logs
        )
        self.scraper_data_base_path = self.global_output_root_path

        resolved_music_paths = []
        for p_item in self.audio_settings.background_music_paths:
            p_obj = Path(p_item)
            resolved_music_paths.append(
                self.project_root / p_obj if not p_obj.is_absolute() else p_obj
            )
        self.audio_settings.background_music_paths = resolved_music_paths
        library = self.audio_settings.music_library
        if library is not None and not library.path.is_absolute():
            library.path = self.project_root / library.path

        llm_template_path_obj = Path(self.llm_settings.prompt_template_path)
        self.llm_settings.prompt_template_path = str(
            (self.project_root / llm_template_path_obj)
            if not llm_template_path_obj.is_absolute()
            else llm_template_path_obj
        )

        font_dir_obj = Path(self.subtitle_settings["font_directory"])
        self.subtitle_settings["font_directory"] = str(
            (self.project_root / font_dir_obj)
            if not font_dir_obj.is_absolute()
            else font_dir_obj
        )
        return self

    @model_validator(mode="after")
    def music_library_loads(self) -> "VideoConfig":
        """Read the library's manifest at load (REQ-CNT-207).

        A missing file or a licence outside `allowed_music_licenses` refuses
        the config, and so does an identity that names a library or a mood
        the config doesn't have.
        """
        from src.audio.music_library import load_manifest

        library = self.audio_settings.music_library
        if library is not None:
            library._manifest = load_manifest(
                library.path, self.audio_settings.allowed_music_licenses
            )
        for kind in type(self.narrator_identity).model_fields:
            identity = self.narrator_identity.for_kind(kind)
            if not identity.music_library:
                continue
            if library is None:
                raise ValueError(
                    f"narrator_identity.{kind} names the music library, but "
                    "audio_settings.music_library is not set"
                )
            if identity.music_mood and identity.music_mood not in (
                library.manifest.moods()
            ):
                raise ValueError(
                    f"narrator_identity.{kind}.music_mood "
                    f"{identity.music_mood!r} is not a mood in the library "
                    f"({', '.join(library.manifest.moods())})"
                )
        return self

    @model_validator(mode="after")
    def subtitle_settings_are_known(self) -> "VideoConfig":
        """Validate the global caption block at load, nested blocks included.

        It is a plain dict here and becomes a model only when a profile is
        merged, so without this a typo in `config/subtitles.yaml` passed the
        load and failed every render of a batch.
        """
        try:
            SubtitleSettings.from_legacy_dict(dict(self.subtitle_settings))
        except ValidationError as e:
            raise ValueError(f"subtitle_settings: {e}") from e
        return self

    @model_validator(mode="after")
    def disclosure_matches_the_script(self) -> "VideoConfig":
        """Warn when the disclosure would be in another language than the voice."""
        overlay = self.video_settings.disclosure_overlay
        script = self.script_language()
        if overlay.language and overlay.language.lower() != script:
            logger.warning(
                "disclosure_overlay.language is %s but the voice language is "
                "%s: the disclosure must be in the language of the video",
                overlay.language,
                script,
            )
        language = self.disclosure_language()
        resolved = self.disclosure_text()
        # Against the default rather than `model_fields_set`: the bundled YAML
        # spells out `text: "#ad"`, which would otherwise warn on every
        # Spanish voice though nothing was customised.
        default_text = type(overlay).model_fields["text"].default
        if overlay.text != default_text and overlay.text != resolved:
            logger.warning(
                "disclosure_overlay.text is %r but the %s variant %r is used; "
                "text applies only to a language with no variant",
                overlay.text,
                language,
                resolved,
            )
        if language not in {k.lower() for k in overlay.variants}:
            logger.warning(
                "disclosure_overlay.variants has no entry for %s; the "
                "disclosure falls back to %r",
                language,
                overlay.text,
            )
        return self

    def script_language(self) -> str:
        """The render's language code, from the TTS voice (`en-US` -> `en`).

        The only language setting a render has: the script and caption prompts
        are English-only, so this is the voice's language, not a guarantee
        about the script's.
        """
        google = self.tts_config.google_cloud
        code = google.language_code if google else ""
        return (code.split("-")[0] or "en").lower()

    def disclosure_language(self) -> str:
        overlay = self.video_settings.disclosure_overlay
        return (overlay.language or self.script_language()).lower()

    def disclosure_text(self) -> str:
        """The disclosure for this render's language, on the frame and the caption."""
        overlay = self.video_settings.disclosure_overlay
        variants = {k.lower(): v for k, v in overlay.variants.items()}
        return variants.get(self.disclosure_language(), overlay.text)

    def get_profile(self, profile_name: str) -> VideoProfile:
        if profile_name not in self.video_profiles:
            raise KeyError(f"Video profile '{profile_name}' not found.")
        return self.video_profiles[profile_name]

    def get_profile_merged_settings(
        self, profile_name: str, cli_overrides: dict[str, Any] | None = None
    ) -> MergedProfileSettings:
        """Get settings with profile-specific overrides applied.

        Merges global config with profile overrides and CLI overrides.
        Precedence: CLI > Profile > Global.

        Returns typed MergedProfileSettings with Pydantic models.
        """
        profile = self.get_profile(profile_name)

        # --- Video settings: base model + profile overrides ---
        video_overrides = self._collect_overrides(
            profile,
            {
                "image_width_percent": "image_width_percent",
                "image_top_position_percent": "image_top_position_percent",
                "image_vertical_align": "image_vertical_align",
                "image_background_fill": "image_background_fill",
                "image_background_blur_sigma": "image_background_blur_sigma",
                "image_background_blur_darken": "image_background_blur_darken",
                "video_background_blur_darken": "video_background_blur_darken",
                "video_assembly_mode": "video_assembly_mode",
                "video_aspect_mode": "video_aspect_mode",
                "video_background_blur_sigma": "video_background_blur_sigma",
                # Mapped onto `transition_duration_sec`, which is the field
                # the assembler actually reads (`visual_builder`, twice, and
                # `subtitle_builder`). `video_transition_duration` has no
                # reader anywhere -- so four bundled profiles were setting a
                # crossfade duration that went nowhere. Both default to 0.5,
                # which is why the values agreeing hid it.
                "video_transition_duration": "transition_duration_sec",
                "enable_format_normalization": "enable_format_normalization",
                "video_cache_dir": "video_cache_dir",
                "video_top_position_percent": "video_top_position_percent",
                "video_content_height_percent": "video_content_height_percent",
                "video_vertical_align": "video_vertical_align",
                "first_frame_pre_motion": "first_frame_pre_motion",
                "pre_motion_peak_zoom": "pre_motion_peak_zoom",
                "still_motion": "still_motion",
                "ending": "ending",
                "peak_margin_sec": "peak_margin_sec",
            },
        )
        for field_name in (
            "video_top_position_percent",
            "video_content_height_percent",
            "video_vertical_align",
        ):
            if field_name in video_overrides:
                logger.debug(
                    "[TRACE] Profile '%s' overrides %s: %s",
                    profile_name,
                    field_name,
                    video_overrides[field_name],
                )
        merged_video = self.video_settings.model_copy(update=video_overrides)

        # The upper line is a nested model, so it merges rather than being
        # collected by `_collect_overrides`, which replaces whole fields: a
        # profile turning the line on would otherwise have to restate every
        # styling field to avoid resetting them to the model defaults.
        if profile.upper_line is not None:
            merged_video = merged_video.model_copy(
                update={
                    "upper_line": profile.upper_line.merge_into(merged_video.upper_line)
                }
            )

        # --- Subtitle settings: YAML dict -> SubtitleSettings, then deep-merge
        # the profile's nested subtitle_settings PartialSubtitleSettings on top.
        subtitle_data = self._build_subtitle_base()
        if profile.subtitle_positioning:
            subtitle_data.update(profile.subtitle_positioning)
        merged_subtitle = SubtitleSettings.from_legacy_dict(subtitle_data)
        if profile.subtitle_settings is not None:
            merged_subtitle = profile.subtitle_settings.merge_into(merged_subtitle)

        # --- Profile info ---
        profile_info = ProfileInfo(
            name=profile_name,
            description=profile.description,
            use_scraped_images=profile.use_scraped_images,
            use_scraped_videos=profile.use_scraped_videos,
            use_stock_images=profile.use_stock_images,
            use_stock_videos=profile.use_stock_videos,
            stock_image_count=profile.stock_image_count,
            stock_video_count=profile.stock_video_count,
            use_dynamic_image_count=profile.use_dynamic_image_count,
        )

        # --- CLI overrides (highest precedence) ---
        if cli_overrides:
            video_updates: dict[str, Any] = {}
            subtitle_updates: dict[str, Any] = {}
            pycaps_updates: dict[str, Any] = {}
            for key, value in cli_overrides.items():
                parts = key.split(".")
                if len(parts) == 2:
                    section, field = parts
                    if section == "video_settings":
                        video_updates[field] = value
                    elif section == "subtitle_settings":
                        subtitle_updates[field] = value
                elif (
                    len(parts) == 3
                    and parts[0] == "subtitle_settings"
                    and parts[1] == "pycaps"
                ):
                    pycaps_updates[parts[2]] = value
            if video_updates:
                merged_video = merged_video.model_copy(update=video_updates)
            if subtitle_updates:
                merged_subtitle = merged_subtitle.model_copy(update=subtitle_updates)
            if pycaps_updates:
                # Merge into the nested PycapsSettings. Create an empty one
                # with defaults if no YAML/profile value existed yet. All
                # PycapsSettings fields have defaults, so mypy's call-arg
                # warning is a false positive from the missing pydantic
                # plugin.
                from src.video.config.subtitle_models import PycapsSettings

                base = merged_subtitle.pycaps or PycapsSettings()  # type: ignore[call-arg]
                merged_pycaps = base.model_copy(update=pycaps_updates)
                merged_subtitle = merged_subtitle.model_copy(
                    update={"pycaps": merged_pycaps}
                )

        return MergedProfileSettings(
            video_settings=merged_video,
            subtitle_settings=merged_subtitle,
            profile=profile_info,
        )

    @staticmethod
    def _collect_overrides(
        profile: VideoProfile, field_map: dict[str, str]
    ) -> dict[str, Any]:
        """Collect non-None profile fields into an overrides dict."""
        overrides: dict[str, Any] = {}
        for profile_field, target_field in field_map.items():
            value = getattr(profile, profile_field, None)
            if value is not None:
                overrides[target_field] = value
        return overrides

    def _build_subtitle_base(self) -> dict[str, Any]:
        """Build base subtitle settings dict from global YAML config."""
        ss = self.subtitle_settings

        base: dict[str, Any] = {
            "anchor": ss["anchor"],
            "margin": ss["margin"],
            "content_aware": ss["content_aware"],
            "style_preset": ss["style_preset"],
            "font_size_scale": ss["font_size_scale"],
            "horizontal_alignment": ss["horizontal_alignment"],
            "randomize_effects": ss["randomize_effects"],
            "max_line_length": ss["max_line_length"],
            "max_words_per_line": ss["max_words_per_line"],
            "max_subtitle_width_fraction": ss.get("max_subtitle_width_fraction", 0.80),
            "max_subtitle_duration": (
                ss.get("max_subtitle_duration")
                or ss.get("max_duration")
                or SubtitleSettings.model_fields["max_duration"].default
            ),
            "min_subtitle_duration": (
                ss.get("min_subtitle_duration")
                or ss.get("min_duration")
                or SubtitleSettings.model_fields["min_duration"].default
            ),
            "phrase_breaks": ss.get("phrase_breaks", False),
            "enabled": ss["enabled"],
            "font_directory": ss["font_directory"],
            "font_size_percent": ss["font_size_percent"],
            "randomize_fonts": ss.get("randomize_fonts", False),
            "randomize_colors": ss.get("randomize_colors", False),
            "available_fonts": ss.get("available_fonts", []),
            "available_color_combinations": ss.get("available_color_combinations", []),
            "temp_subtitle_dir": ss.get("temp_subtitle_dir", "temp"),
            "temp_subtitle_filename": ss.get("temp_subtitle_filename", "captions.srt"),
            "save_srt_with_video": ss.get("save_srt_with_video", True),
            "subtitle_format": ss.get("subtitle_format", "srt"),
            # The smoother's kwargs. This builder enumerates keys explicitly,
            # so a block absent from it never reaches the merged settings
            # however completely the YAML defines it: the model's
            # `default_factory=dict` wins and the smoother ran entirely on its
            # own function defaults (#397). `lead_sec` happened to match its
            # default, which is why nothing looked wrong; `hook_lead_sec` and
            # `hook_lead_word_count` did not, so that feature had never run.
            "timing_smoothing": ss.get("timing_smoothing", {}),
            "repair_transcript": ss.get("repair_transcript", True),
            # Two-part subtitles nested block (passed through as YAML dict;
            # Pydantic validates the shape when building TwoPartSubtitleSettings).
            "two_part_subtitles": ss.get("two_part_subtitles", {}),
            # Pycaps engine selector + nested sub-settings (YAML layer)
            "subtitle_engine": ss.get("subtitle_engine", "ffmpeg"),
            "pycaps": ss.get("pycaps"),
        }
        # Safe zone only included when the global text_rendering block defined
        # one — otherwise SubtitleSettings uses its own PlatformSafeZone default.
        if self.text_rendering is not None:
            base["safe_zone"] = self.text_rendering.safe_zone
        return base

    def get_product_paths(
        self,
        product_id: str,
        profile_name: str,
        cli_overrides: dict[str, Any] | None = None,
    ) -> dict[str, Path]:
        """Generate all paths for a product using simplified product-oriented structure.

        Returns flat structure: outputs/{product_id}/
        """
        from src.utils import sanitize_filename

        safe_product_id = sanitize_filename(product_id)
        safe_profile_name = sanitize_filename(profile_name)

        # Product root directory
        product_dir = self.global_output_root_path / safe_product_id

        # Product subdirectories
        images_dir = product_dir / self.output_structure.product_subdirs.images
        videos_dir = product_dir / self.output_structure.product_subdirs.videos
        music_dir = product_dir / self.output_structure.product_subdirs.music
        temp_dir = product_dir / self.output_structure.product_subdirs.temp

        # Product files (in root)
        files = self.output_structure.product_files
        temp_files = self.output_structure.product_temp_files

        return {
            # Directories
            "product_root": product_dir,
            "images_dir": images_dir,
            "videos_dir": videos_dir,
            "music_dir": music_dir,
            "temp_dir": temp_dir,
            # Core production files (in product root)
            "scraped_data": product_dir / files.scraped_data,
            "final_video": product_dir
            / files.final_video.format(
                product_id=product_id, profile=safe_profile_name
            ),
            # Intermediate files (in temp directory)
            "script": temp_dir / files.script,
            "description": temp_dir / files.description,
            "voiceover": temp_dir / files.voiceover,
            "subtitles": temp_dir
            / self._get_subtitle_filename(files.subtitles, profile_name, cli_overrides),
            "attribution": temp_dir / files.attribution,
            # Debug/temp files (in temp directory)
            "pipeline_state": temp_dir / temp_files.pipeline_state,
            "performance": temp_dir / temp_files.performance,
            "ffmpeg_log": temp_dir / temp_files.ffmpeg_log,
            "media_validation_report": temp_dir
            / f"{product_id}_{temp_files.media_validation_report}",
            "whisper_result_raw": temp_dir
            / f"{product_id}_{temp_files.whisper_result_raw}",
            "whisper_vs_script": temp_dir / temp_files.whisper_vs_script,
            "whisper_word_list": temp_dir
            / f"{product_id}_{temp_files.whisper_word_list}",
            "gathered_visuals": temp_dir / temp_files.gathered_visuals,
            "music_choice": temp_dir / temp_files.music_choice,
            "script_fact_check": temp_dir / temp_files.script_fact_check,
            "voiceover_duration": temp_dir / temp_files.voiceover_duration,
            "script_prompt": temp_dir / temp_files.script_prompt,
            # Legacy compatibility
            "project_root": product_dir,
            "working_dir": temp_dir,
            "audio_dir": temp_dir,
            "visual_dir": temp_dir,
            "text_dir": temp_dir,
            "metadata": temp_dir / temp_files.pipeline_state,  # Legacy alias
        }

    def _get_subtitle_filename(
        self,
        default_filename: str,
        profile_name: str | None = None,
        cli_overrides: dict[str, Any] | None = None,
    ) -> str:
        """Subtitle filename, with the extension the profile will actually use.

        Read from the profile-merged settings rather than the global block.
        The generator writes whichever format the merged settings say, so a
        path derived from the global one disagrees with the file's contents
        the moment a profile overrides it -- and the two failure modes are
        both bad: SRT text in a `.ass` path is handed to FFmpeg's `ass`
        filter and aborts the render, while the mirror case finds no file at
        the expected path and ships a caption-less video with no error.

        `cli_overrides` is merged in for the same reason. Every runtime
        consumer of the written file resolves its format *with* the CLI
        overrides applied, so a path resolved without them disagrees with the
        file the moment `--subtitle-format` is passed -- which is the same
        two failure modes again, reached by a different route.

        `profile_name` is optional so callers with no profile in hand (and
        the global-only paths) keep working on the global value.
        """
        subtitle_format = self.subtitle_settings.get("subtitle_format")
        if profile_name:
            try:
                merged = self.get_profile_merged_settings(profile_name, cli_overrides)
                subtitle_format = merged.subtitle_settings.subtitle_format
            except (KeyError, ValueError):
                # An unknown or unloadable profile is not this function's
                # error to raise; the caller will hit it with a better
                # message. Fall back to the global value.
                pass

        if subtitle_format == "ass":
            return default_filename.replace(".srt", ".ass")
        return default_filename

    def get_global_paths(self) -> dict[str, Path]:
        """Generate global shared paths."""
        global_dirs = self.output_structure.global_dirs

        return {
            "cache": self.global_output_root_path / global_dirs.cache,
            "logs": self.global_output_root_path / global_dirs.logs,
            "reports": self.global_output_root_path / global_dirs.reports,
            "temp": self.global_output_root_path / global_dirs.temp,
        }

    def get_scraper_data_path(self, product_id: str) -> Path:
        """Get path for scraped product data in simplified structure."""
        from src.utils import sanitize_filename

        safe_product_id = sanitize_filename(product_id)
        product_dir = self.global_output_root_path / safe_product_id

        return product_dir / self.output_structure.product_files.scraped_data

    def get_expected_global_paths(self) -> set[Path]:
        """Directories under the outputs root the cleaner never touches.

        The configured global directories plus every shared global name, so
        the performance history is not an "unexpected" directory.
        """
        root = self.global_output_root_path
        expected = set(self.get_global_paths().values())
        expected.update(root / name for name in GLOBAL_DIR_NAMES)
        return expected

    # Legacy method name for backward compatibility
    def get_video_project_paths(
        self,
        product_id: str,
        profile_name: str,
        cli_overrides: dict[str, Any] | None = None,
    ) -> dict[str, Path]:
        """Legacy method - redirects to get_product_paths for backward compatibility."""
        return self.get_product_paths(product_id, profile_name, cli_overrides)

    def cleanup_outputs_directory(
        self, dry_run: bool | None = None, *, force: bool = False
    ) -> dict[str, Any]:
        """Clean up unexpected files and directories in outputs directory.

        Args:
        ----
            dry_run: Override config dry_run setting if provided
            force: Run even when the config disables cleanup

        Returns:
        -------
            Dictionary with cleanup statistics and actions taken

        """
        if not self.cleanup_settings.enabled and not force:
            logger.info("Cleanup is disabled in configuration")
            return {"status": "disabled", "actions": []}

        # Override dry_run if explicitly provided
        is_dry_run = dry_run if dry_run is not None else self.cleanup_settings.dry_run

        logger.info("Starting outputs directory cleanup (dry_run=%s)", is_dry_run)

        cleanup_report: dict[str, Any] = {
            "timestamp": datetime.now().isoformat(),
            "dry_run": is_dry_run,
            "config": {
                "max_age_days": self.cleanup_settings.max_age_days,
                "preserve_patterns": self.cleanup_settings.preserve_patterns,
                "force_cleanup_patterns": self.cleanup_settings.force_cleanup_patterns,
            },
            "actions": [],
            "statistics": {
                "files_removed": 0,
                "directories_removed": 0,
                "bytes_freed": 0,
                "errors": 0,
            },
        }

        if not self.global_output_root_path.exists():
            logger.info(
                "Outputs directory does not exist: %s", self.global_output_root_path
            )
            return cleanup_report

        # Get expected paths
        expected_paths = self.get_expected_global_paths()
        cutoff_date = datetime.now() - timedelta(
            days=self.cleanup_settings.max_age_days
        )

        # Walk through all files and directories
        for item in self.global_output_root_path.rglob("*"):
            try:
                # Skip if path is expected (or parent of expected path)
                if self._is_path_expected(item, expected_paths):
                    continue

                # Check age requirement for files
                if item.is_file():
                    file_age = datetime.fromtimestamp(item.stat().st_mtime)
                    if file_age > cutoff_date and not self._should_force_cleanup(item):
                        continue

                # Check preserve patterns (skip if should preserve)
                if self._should_preserve(item):
                    continue

                # Perform cleanup
                action = self._cleanup_item(item, is_dry_run)
                if action:
                    cleanup_report["actions"].append(action)
                    if action["action"] == "removed_file":
                        cleanup_report["statistics"]["files_removed"] += 1
                        cleanup_report["statistics"]["bytes_freed"] += action.get(
                            "size", 0
                        )
                    elif action["action"] == "removed_directory":
                        cleanup_report["statistics"]["directories_removed"] += 1
                    elif action["action"] == "error":
                        cleanup_report["statistics"]["errors"] += 1

            except Exception as e:
                error_msg = f"Error processing {item}: {e}"
                logger.error(error_msg)
                cleanup_report["actions"].append(
                    {
                        "action": "error",
                        "path": str(item),
                        "error": str(e),
                        "timestamp": datetime.now().isoformat(),
                    }
                )
                cleanup_report["statistics"]["errors"] += 1

        # Clean up empty directories if configured
        if self.cleanup_settings.cleanup_empty_dirs:
            self._cleanup_empty_directories(cleanup_report, is_dry_run)

        # Save report if configured
        if self.cleanup_settings.create_report and not is_dry_run:
            self._save_cleanup_report(cleanup_report)

        files_removed = cleanup_report["statistics"]["files_removed"]
        dirs_removed = cleanup_report["statistics"]["directories_removed"]
        bytes_freed = cleanup_report["statistics"]["bytes_freed"]
        logger.info(
            "Cleanup completed: %s files, %s directories removed, %s bytes freed",
            files_removed,
            dirs_removed,
            bytes_freed,
        )

        return cleanup_report

    def _is_path_expected(self, path: Path, expected_paths: set[Path]) -> bool:
        """Check if a path is expected based on configured structure."""
        # Check if path itself is expected
        if path in expected_paths:
            return True

        # Check if path is under any expected directory
        for expected in expected_paths:
            try:
                path.relative_to(expected)
                return True
            except ValueError:
                continue

        rel_path = path.relative_to(self.global_output_root_path)
        if not rel_path.parts:
            return True
        top = self.global_output_root_path / rel_path.parts[0]
        if not is_product_directory(top):
            return False

        # A product directory is a container: the publisher's cleanup takes
        # it once the product is published. This cleaner ages out only the
        # files under its temp/ subdirectory (the empty-directory pass then
        # takes the emptied temp/). Directories were removed regardless of
        # age, so before this rule a fresh product directory was "unexpected"
        # and went whole.
        temp_name = self.output_structure.product_subdirs.temp
        inside_temp = len(rel_path.parts) >= 3 and rel_path.parts[1] == temp_name
        return not (inside_temp and path.is_file())

    def _should_preserve(self, path: Path) -> bool:
        """Check if path matches preserve patterns."""
        rel_path = path.relative_to(self.global_output_root_path)
        rel_str = str(rel_path)

        for pattern in self.cleanup_settings.preserve_patterns:
            if fnmatch.fnmatch(rel_str, pattern) or fnmatch.fnmatch(path.name, pattern):
                return True
        return False

    def _should_force_cleanup(self, path: Path) -> bool:
        """Check if path matches force cleanup patterns."""
        rel_path = path.relative_to(self.global_output_root_path)
        rel_str = str(rel_path)

        for pattern in self.cleanup_settings.force_cleanup_patterns:
            if fnmatch.fnmatch(rel_str, pattern) or fnmatch.fnmatch(path.name, pattern):
                return True
        return False

    def _cleanup_item(self, path: Path, dry_run: bool) -> dict[str, Any] | None:
        """Clean up a single file or directory."""
        action: dict[str, Any] = {
            "timestamp": datetime.now().isoformat(),
            "path": str(path.relative_to(self.global_output_root_path)),
        }

        try:
            if path.is_symlink():
                # The link itself, never its target. is_file/is_dir follow
                # links, and rmtree refuses a link to a directory, so a
                # symlinked directory was an error action on every run.
                action.update(
                    {
                        "action": "removed_file"
                        if not dry_run
                        else "would_remove_file",
                        "size": 0,
                    }
                )
                if not dry_run:
                    path.unlink()
                    logger.debug("Removed link: %s", path)

            elif path.is_file():
                size = path.stat().st_size
                action.update(
                    {
                        "action": (
                            "removed_file" if not dry_run else "would_remove_file"
                        ),
                        "size": size,
                    }
                )

                if not dry_run:
                    path.unlink()
                    logger.debug("Removed file: %s", path)
                else:
                    logger.debug("Would remove file: %s", path)

            elif path.is_dir():
                action_name = (
                    "removed_directory" if not dry_run else "would_remove_directory"
                )
                action.update(
                    {
                        "action": action_name,
                    }
                )

                if not dry_run:
                    shutil.rmtree(path)
                    logger.debug("Removed directory: %s", path)
                else:
                    logger.debug("Would remove directory: %s", path)

            else:
                return None

            return action

        except Exception as e:
            logger.error("Failed to remove %s: %s", path, e)
            action.update(
                {
                    "action": "error",
                    "error": str(e),
                }
            )
            return action

    def _cleanup_empty_directories(self, report: dict[str, Any], dry_run: bool) -> None:
        """Remove empty directories after file cleanup."""
        # Walk from deepest to shallowest to remove nested empty dirs
        for item in sorted(
            self.global_output_root_path.rglob("*"),
            key=lambda p: len(p.parts),
            reverse=True,
        ):
            if item.is_dir():
                try:
                    # Check if directory is empty and not an expected base directory
                    if not any(item.iterdir()) and not self._is_expected_base_directory(
                        item
                    ):
                        action_name = (
                            "removed_empty_directory"
                            if not dry_run
                            else "would_remove_empty_directory"
                        )
                        relative_path = str(
                            item.relative_to(self.global_output_root_path)
                        )
                        action = {
                            "action": action_name,
                            "path": relative_path,
                            "timestamp": datetime.now().isoformat(),
                        }

                        if not dry_run:
                            item.rmdir()
                            logger.debug("Removed empty directory: %s", item)
                            report["statistics"]["directories_removed"] += 1
                        else:
                            logger.debug("Would remove empty directory: %s", item)

                        report["actions"].append(action)

                except OSError:
                    # Directory not empty or permission error
                    pass

    def _is_expected_base_directory(self, path: Path) -> bool:
        """Check if directory is an expected base directory.

        These directories should not be removed.
        """
        # The shared list plus the configured names, which can differ from
        # the defaults. This was a separate hand-kept list; it lacked
        # reports and performance_history, so the sweep removed an empty
        # reports directory.
        global_dirs = self.output_structure.global_dirs
        names = GLOBAL_DIR_NAMES | {
            global_dirs.cache,
            global_dirs.logs,
            global_dirs.reports,
            global_dirs.temp,
        }
        return path.parent == self.global_output_root_path and path.name in names

    def _save_cleanup_report(self, report: dict[str, Any]) -> None:
        """Save cleanup report to file."""
        try:
            report_path = (
                self.global_output_root_path / self.cleanup_settings.report_file
            )
            report_path.parent.mkdir(parents=True, exist_ok=True)

            with report_path.open("w", encoding="utf-8") as f:
                json.dump(report, f, indent=2, ensure_ascii=False)

            logger.info("Cleanup report saved to: %s", report_path)

        except Exception as e:
            logger.error("Failed to save cleanup report: %s", e)


def load_video_config(config_path: Path) -> VideoConfig:
    """Load video configuration from YAML file.

    Args:
    ----
        config_path: Path to the video configuration YAML file

    Returns:
    -------
        VideoConfig: Parsed and validated configuration object

    Raises:
    ------
        FileNotFoundError: If config file doesn't exist
        ValueError: If config validation fails

    """
    logger.info("Loading video config from: %s", config_path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Video config file not found: {config_path}")
    try:
        config_data = read_config_yaml(config_path)
        if not isinstance(config_data, dict):
            raise ValueError("Config file is not a valid dictionary.")
        return VideoConfig(**config_data)
    except ValidationError as e:
        logger.error("Config validation error: %s", e)
        raise ValueError("Config validation failed.") from e
    except ConfigOverlayError:
        raise  # already names the overlay
    except Exception as e:
        logger.exception("Error parsing config data: %s", e)
        raise ValueError("Unexpected error during config parsing.") from e
