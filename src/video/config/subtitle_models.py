# src/video/config/subtitle_models.py
"""Subtitle configuration models.

Holds the leaf types used across the subtitle pipeline: effect tuning,
segmentation, style presets, font/color pools, two-part / pycaps blocks,
the platform safe zone, and the unified ``SubtitleSettings`` model that
both the config layer and the runtime generator share.
"""

import logging
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.video.config.constants import (
    FONT_FILE_EXTENSIONS,
    FONT_REGULAR_SUFFIXES,
    SAFE_ZONE_MAX_X,
    SAFE_ZONE_MAX_Y,
    SAFE_ZONE_MIN_X,
    SAFE_ZONE_MIN_Y,
)

logger = logging.getLogger(__name__)


class PositionAnchor(str, Enum):
    """Anchor points for subtitle positioning."""

    TOP = "top"
    CENTER = "center"
    BOTTOM = "bottom"
    ABOVE_CONTENT = "above_content"
    BELOW_CONTENT = "below_content"


class StylePreset(str, Enum):
    """Predefined subtitle style presets."""

    MINIMAL = "minimal"
    MODERN = "modern"
    BOLD = "bold"
    ANIMATED = "animated"
    RANDOM = "random"


class Position(BaseModel):
    """Pixel-fraction position used for manual subtitle placement overrides."""

    x: float = Field(..., ge=0.0, le=1.0)
    y: float = Field(..., ge=0.0, le=1.0)


class PlatformSafeZone(BaseModel):
    """Safe zone boundaries to avoid platform UI overlays (fractions of frame).

    Defaults are the 2026 cross-platform union: the worst-case of TikTok,
    YouTube Shorts, and Instagram Reels on a 1080x1920 frame. A single render
    serving all three platforms clamps to this union, not one platform's zone.
    Instagram drives top and bottom after Meta's March 2026 Reels unification.
    See docs/explanation/platform-safe-zones.md for the per-platform breakdown.
    """

    model_config = ConfigDict(extra="forbid")

    min_x: float = Field(
        default=SAFE_ZONE_MIN_X, description="Left boundary (fraction of width)"
    )
    max_x: float = Field(
        default=SAFE_ZONE_MAX_X, description="Right boundary (fraction of width)"
    )
    min_y: float = Field(
        default=SAFE_ZONE_MIN_Y, description="Top boundary (fraction of height)"
    )
    max_y: float = Field(
        default=SAFE_ZONE_MAX_Y, description="Bottom boundary (fraction of height)"
    )


class SubtitleEffectsSettings(BaseModel):
    """Configuration for ASS subtitle effects and animations."""

    # Karaoke timing parameters
    karaoke_timing_min_ms: int = Field(
        20, description="Minimum karaoke timing per word in milliseconds"
    )
    karaoke_timing_max_ms: int = Field(
        200, description="Maximum karaoke timing per word in milliseconds"
    )

    # Karaoke visual effect parameters
    karaoke_primary_color: str = Field(
        "&H00FFFFFF", description="Primary color (before sweep, ASS format)"
    )
    karaoke_secondary_color: str = Field(
        "&H0000FFFF", description="Secondary color (fill during sweep, ASS format)"
    )
    karaoke_outline_color: str | None = Field(
        None, description="Outline color for karaoke (optional, ASS format)"
    )
    karaoke_use_fill: bool = Field(
        True, description="Use \\kf (fill) instead of \\k (timing only)"
    )

    # Effect duration factors (multiplied by segment duration)
    pulse_duration_factor: int = Field(
        500, description="Duration factor for pulse animations in ms"
    )
    bounce_duration_factor: int = Field(
        300, description="Duration factor for bounce animations in ms"
    )
    glow_duration_factor: int = Field(
        400, description="Duration factor for glow effects in ms"
    )

    # Scale effect parameters
    pulse_scale_max: int = Field(
        110, description="Maximum scale percentage for pulse effect"
    )
    pulse_scale_normal: int = Field(
        100, description="Normal scale percentage for pulse effect"
    )

    # Rotation bounce parameters
    bounce_rotation_max: int = Field(
        5, description="Maximum rotation degrees for bounce effect"
    )
    bounce_rotation_min: int = Field(
        -5, description="Minimum rotation degrees for bounce effect"
    )
    bounce_rotation_rest: int = Field(
        0, description="Rest rotation degrees for bounce effect"
    )

    # Typewriter effect parameters
    typewriter_char_reveal_max_sec: float = Field(
        0.1, description="Maximum character reveal time for typewriter effect"
    )
    typewriter_min_timing_ms: int = Field(
        50, description="Minimum timing for typewriter effect in ms"
    )

    # Fade effect parameters
    fade_duration_ms: int = Field(
        default=300, ge=0, description="Fade-in duration in milliseconds"
    )
    fade_out_duration_ms: int | None = Field(
        default=None,
        ge=0,
        description=(
            "Fade-out duration in milliseconds; 0 is a hard cut. `None` uses "
            "`fade_duration_ms`."
        ),
    )
    typewriter_max_reveal_ms: int | None = Field(
        default=None,
        ge=0,
        description=(
            "Turns the typewriter effect into a fade-in from invisible of at "
            "most this many milliseconds; 0 shows the line at once. `None` "
            "keeps the uncapped fade-out-and-back effect."
        ),
    )


class SubtitleSegmentationSettings(BaseModel):
    """Configuration for subtitle segmentation and text processing logic."""

    # Fallback duration
    fallback_segment_duration_sec: float = Field(
        2.5, description="Fallback segment duration in seconds"
    )


class StylePresetConfig(BaseModel):
    """Typed configuration for a single subtitle style preset."""

    description: str = ""
    font_name: str = "Montserrat"
    font_color: str = "&H00FFFFFF"
    outline_color: str = "&H00000000"
    background_color: str | None = None
    bold: bool = True
    outline_thickness: int = 2
    shadow: bool = True
    effects: list[str] = Field(default_factory=list)
    font_width_to_height_ratio: float = 0.5


class FontPoolEntry(BaseModel):
    """One entry in the curated font randomization pool.

    Pools live in `config/subtitles.yaml` under `font_pool` and feed
    `FontManager`. Each entry maps a display name to a TTF file under
    `subtitle_settings.font_directory` plus a system fallback.
    """

    name: str = Field(..., description="Display name (e.g. 'Montserrat')")
    file: str = Field(
        ..., description="Filename under font_directory (e.g. 'Montserrat-Bold.ttf')"
    )
    ffmpeg_name: str = Field(
        ..., description="FFmpeg/ASS font family identifier (e.g. 'Montserrat-Bold')"
    )
    system_fallback: str = Field(
        "Arial", description="Fallback font family when file is unavailable"
    )


class ColorPoolEntry(BaseModel):
    """One coordinated text + outline color pair in the randomization pool.

    Colors are in ASS hex format `&HAABBGGRR`. See
    `docs/explanation/captions.md`, "Colour and contrast", for the research
    that drives pool curation.
    """

    name: str = Field(..., description="Lookup key (e.g. 'classic', 'high_contrast')")
    display_name: str = Field("", description="Human-friendly label used in logs")
    font_color: str = Field(..., description="Text fill in ASS &HAABBGGRR format")
    outline_color: str = Field(
        ..., description="Outline stroke in ASS &HAABBGGRR format"
    )
    description: str = Field("", description="Why this pair is in the pool")


class TwoPartSubtitleUpperLine(BaseModel):
    """Upper line (static product info) of the two-part subtitle system."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    source_field: str = Field(
        "shortened_affiliate_link",
        description="ProductData field name whose value is shown on the upper line.",
    )
    custom_url: str | None = Field(
        None,
        description=(
            "Literal URL to display instead of source_field. "
            "Env var SUBTITLE_BUSINESS_URL takes precedence over this."
        ),
    )
    anchor: str = "above_content"
    margin: float = Field(0.08, description="Gap as fraction of frame height (0.0-0.5)")
    font_size_scale: float = Field(
        0.75, description="Scale vs main subtitles (0.5-2.0)"
    )
    style_preset: str = Field(
        "minimal", description="Preset name for upper line styling"
    )
    use_full_duration: bool = Field(
        True,
        description="If true, upper line shows for full video; else only during CTA",
    )
    randomize_effects: bool = False
    prefix_replace: str | None = Field(
        None,
        description='Replace URL scheme prefix (e.g. "https://" → "Product: ")',
    )


class TwoPartSubtitleLowerLine(BaseModel):
    """Lower line (voiceover-synced) of the two-part subtitle system."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    anchor: str = "below_content"
    margin: float = Field(0.05, description="Gap as fraction of frame height (0.0-0.5)")


class TwoPartSubtitleSettings(BaseModel):
    """Dual-line subtitle system: upper (static info) + lower (voiceover)."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    upper_line: TwoPartSubtitleUpperLine = Field(
        default_factory=lambda: TwoPartSubtitleUpperLine()  # type: ignore[call-arg]
    )
    lower_line: TwoPartSubtitleLowerLine = Field(
        default_factory=lambda: TwoPartSubtitleLowerLine()  # type: ignore[call-arg]
    )


class PycapsSettings(BaseModel):
    """Configuration for the pycaps subtitle rendering engine.

    pycaps (https://github.com/francozanardi/pycaps) burns CSS-styled animated
    captions onto a pre-assembled video. Only consumed when
    ``MergedSubtitleSettings.subtitle_engine == "pycaps"``.

    See ``docs/explanation/pycaps-subtitles.md`` for field-by-field guidance and
    template screenshots.
    """

    model_config = ConfigDict(extra="forbid")

    template_name: str = Field(
        "explosive",
        description=(
            "Fixed pycaps preset template name. Used when template_pool is "
            "empty, which is what `--pycaps-template NAME` produces (the flag "
            "clears the pool). A one-entry pool returns that entry instead. "
            "Known presets: classic, "
            "default, explosive, fast, hype, line-focus, minimalist, "
            "neo-minimal, retro-gaming, vibrant, word-focus."
        ),
    )
    template_pool: list[str] = Field(
        default_factory=lambda: [
            "word-focus",
            "hype",
            "minimalist",
            "vibrant",
        ],
        description=(
            "Pool for deterministic per-product template selection (md5-keyed "
            "on product_id). Empty list disables selection and always uses "
            "template_name."
        ),
    )
    renderer: Literal["css", "pictex"] = Field(
        "css",
        description=(
            "css = Playwright + Chromium (full CSS fidelity, ~400 MB RAM "
            "per render, ~0.7x realtime). "
            "pictex = browser-free Skia path (fewer CSS features, no Chromium "
            "dep). Since pycaps 0.3.0 it keeps the template's CSS, so word "
            "gaps match css; glows and soft shadows render differently. "
            "Default css is the benchmark winner and the production renderer."
        ),
    )
    force_sentence_case: bool = Field(
        False,
        description=(
            "Append `.word { text-transform: none; }` to the template's CSS so "
            "captions keep the transcript's casing. `word-focus` and "
            "`line-focus` ship `text-transform: uppercase`, which "
            "docs/explanation/captions.md, 'Casing', rejects: mixed case reads "
            "faster because ascenders and descenders carry word shape. The "
            "bundled config turns this on; the model default is off so a "
            "programmatic build renders the template as shipped."
        ),
    )
    outline_px: float = Field(
        0.0,
        ge=0.0,
        le=20.0,
        description=(
            "Width in frame pixels of an opaque black outline drawn round "
            "each caption word, in place of the template's text shadow. 0 "
            "renders the template as shipped. Only the css renderer draws it."
        ),
    )
    max_width_ratio: float = Field(
        0.80,
        ge=0.0,
        le=1.0,
        description=(
            "Maximum line width as a fraction of frame width, handed to pycaps "
            "SubtitleLayoutOptions. The actual value is clamped at render time "
            "to the platform safe zone so captions never extend into UI "
            "overlay zones regardless of what's set here."
        ),
    )
    max_number_of_lines: int = Field(
        2,
        ge=1,
        description="Max lines per caption segment, passed to pycaps.",
    )
    vertical_align: Literal["top", "center", "bottom"] = Field(
        "bottom",
        description="Base anchor for caption block. Default 'bottom'.",
    )
    vertical_align_offset: float | None = Field(
        -0.20,
        ge=-1.0,
        le=1.0,
        description=(
            "Vertical offset from the anchor (-1.0..1.0). With bottom anchor "
            "the formula is y = h * (offset + 0.95) - text_height. "
            "-0.20 places captions at ~75% of frame height, a deliberate "
            "lower-third position that sits below the 2026 safe-zone floor "
            "(65%) to avoid colliding with centered product imagery (see #99). "
            "Set to null to let the pycaps template's own positioning win."
        ),
    )
    caption_block_height: float = Field(
        0.12,
        gt=0.0,
        le=0.5,
        description=(
            "Height of the rendered caption block as a fraction of the frame, "
            "all lines included. The template's CSS decides the real height, "
            "so this is an estimate; the assembler uses it to keep a product "
            "image out of the caption band. A two-line block measured 0.105 "
            "on the bundled templates. Re-measure from a frame when "
            "changing template or font size."
        ),
    )
    fallback_policy: Literal["raise", "fallback_ffmpeg", "warn_and_skip"] = Field(
        "raise",
        description=(
            "'raise' (default) = abort the pipeline if pycaps is unavailable "
            "or fails.  'fallback_ffmpeg' = fall back to the FFmpeg subtitle "
            "engine for this run.  'warn_and_skip' = log a warning and keep "
            "the video without subtitles (not recommended)."
        ),
    )
    enable_ai_tagging: bool = Field(
        False,
        description=(
            "Opt into pycaps AI word tagging via the Gemini key. When true and "
            "the Gemini key (config.llm_settings.api_key_env_var) is present, "
            "pycaps' LlmProvider is wired to the GeminiLlm adapter so templates "
            "with `tagger_rules` of `type: ai` (e.g. built-in `neo-minimal`, "
            "`explosive`) call Gemini. Off by default — installing pycaps and "
            "enabling AI tagging are separate flips."
        ),
    )
    llm_model: str = Field(
        "gemini-2.5-flash",
        description=(
            "Gemini model used by GeminiLlm. Only consumed when "
            "`enable_ai_tagging` is true. Default `gemini-2.5-flash` is cheap "
            "and fast; switch to `gemini-2.5-pro` for higher-quality tagging "
            "at higher cost/latency."
        ),
    )
    ai_tag_prompt_override: str | None = Field(
        None,
        description=(
            "Replaces the instruction each AI tagging rule carries, for every "
            "rule the template defines. The stock prompts ask for 'the most "
            "important phrase' and Gemini answers with filler like `also`, "
            "`can` and `from`, which docs/explanation/captions.md says not "
            "to highlight. Set to a recipe naming what to tag. `None` leaves "
            "the template's own instruction alone. Ignored by a template with "
            "no AI rule, such as `word-focus`."
        ),
    )
    phrase_breaks: bool = Field(
        default=False,
        description=(
            "End each caption segment at a phrase boundary within the "
            "template's `limit_by_chars` limits: it prefers a break after "
            "punctuation or before a word that opens a phrase, and avoids one "
            "after an article, preposition or auxiliary or inside a "
            "name such as `iPhone 15`, unless no break "
            "within the limits allows it. Off keeps pycaps' greedy split."
        ),
    )
    phrase_line_breaks: bool = Field(
        default=False,
        description=(
            "Break the lines inside a caption segment by the same phrase "
            "rules: a line prefers to end after punctuation or before a word "
            "that opens a phrase, and avoids ending after an article, "
            "preposition or auxiliary or inside a name, choosing among ends "
            "no later than pycaps' width wrap and only when the words it "
            "pushes down still fit in the same number of lines. Off keeps "
            "pycaps' greedy wrap by width."
        ),
    )
    separate_segments: bool = Field(
        default=False,
        description=(
            "Keep two caption segments out of the same frame. The timing "
            "smoother leaves a word ending after the next word starts, and "
            "across a segment break pycaps draws both segments. A short "
            "overlap comes off the outgoing segment's end; a longer one, "
            "from the hook lead, delays the incoming segment's start. Words "
            "inside a segment are not moved."
        ),
    )
    max_entrance_sec: float | None = Field(
        default=None,
        ge=0,
        description=(
            "Longest a template's entrance animation may run, in seconds; a "
            "longer one is shortened to it. 0 drops every entrance. `None` "
            "leaves the template's timing alone."
        ),
    )
    max_exit_sec: float | None = Field(
        default=None,
        ge=0,
        description=(
            "Longest a template's exit may run, in seconds. A fade-out is "
            "shortened to it; any other exit animation is dropped, so the "
            "caption leaves with a hard cut. 0 drops every exit. `None` "
            "leaves the template's exits alone."
        ),
    )
    mute_template_sound_effects: bool = Field(
        False,
        description=(
            "Drop the sound effects a template ships. Defaults off, like its "
            "sibling overrides: a bare model leaves a template as its author "
            "shipped it, and the bundled YAML carries the project's opinion. "
            "Such a model has AI tagging off and a default `template_pool` "
            "excluding `explosive`, the only bundled preset that ships an "
            "effect, so there is nothing there to mute. `explosive` plays a "
            "`ding` on every word tagged `highlighted`, and that tag is what "
            "`ai_tag_prompt_override` widens: the recipe asks for around 15% "
            "of the words, which is 10-17 dings in a 30-second render. That "
            "15% is a recommendation about visual highlighting from "
            "docs/explanation/captions.md; nothing chose it as a rate for "
            "a sound effect, and the two decisions share one tag only by "
            "accident. Clearing the effects keeps the highlighting where the "
            "doc puts it and stops the audio. Set to False to hear them."
        ),
    )
    ai_tagging_on_error: Literal["raise", "skip"] = Field(
        "skip",
        description=(
            "Per-call AI failure handling. `skip` (default) swallows the "
            "Gemini error, logs a warning, and lets pycaps drop the tag for "
            "that segment — the render still completes. `raise` re-raises so "
            "the caller's `fallback_policy` decides. Distinct from "
            "`fallback_policy`, which covers pycaps-unavailable / render "
            "failure, not per-segment AI errors."
        ),
    )


# ============================================================================
# Unified subtitle settings model
# ============================================================================
# Single source of truth for both the config-layer merge output and the runtime
# generator input. Replaces the historical pair MergedSubtitleSettings (config
# side, extra="allow") and UnifiedSubtitleConfig (runtime side, strict). The
# round-trip through dict.get(...) between the two models was the hiding place
# for silent-drop bugs (a renamed key returns the default instead of the value).
#
# Canonical names (max_duration, min_duration) — old names like
# max_subtitle_duration are translated by from_legacy_dict() so existing
# YAML keeps loading.

# YAML keys that ``from_legacy_dict`` either renames or drops outright.
# Each entry: legacy key -> canonical key (or None to drop with a warning).
_LEGACY_RENAMES: dict[str, str] = {
    "max_subtitle_duration": "max_duration",
    "min_subtitle_duration": "min_duration",
}

# Keys that have no consumer on SubtitleSettings and used to live on
# MergedSubtitleSettings via extra="allow". Dropped silently.
_LEGACY_DROPS: frozenset[str] = frozenset(
    {
        "available_fonts",
        "available_color_combinations",
    }
)


class SubtitleSettings(BaseModel):
    """Unified subtitle configuration shared by config and runtime layers."""

    model_config = ConfigDict(extra="forbid")

    # ---- Engine + format ----
    enabled: bool = True
    subtitle_engine: Literal["ffmpeg", "pycaps"] = "ffmpeg"
    subtitle_format: Literal["srt", "ass"] = "srt"

    # ---- Positioning ----
    anchor: PositionAnchor = PositionAnchor.BOTTOM
    margin: float = Field(0.1, ge=0.0, le=0.5)
    content_aware: bool = True
    horizontal_alignment: Literal["left", "center", "right"] = "center"
    safe_zone: PlatformSafeZone = Field(default_factory=PlatformSafeZone)
    custom_position: Position | None = None

    # ---- Style ----
    style_preset: StylePreset = StylePreset.MODERN
    font_size_scale: float = Field(1.0, ge=0.5, le=2.0)

    # ---- Text formatting (canonical names) ----
    max_line_length: int = Field(38, ge=1)
    max_words_per_line: int = Field(3, ge=0)
    max_subtitle_width_fraction: float = Field(0.80, ge=0.0, le=1.0)
    max_duration: float = Field(2.5, gt=0)
    min_duration: float = Field(0.6, gt=0)
    phrase_breaks: bool = Field(
        default=False,
        description=(
            "FFmpeg engine: when a caption reaches a word, character, width "
            "or duration limit, end it at a phrase boundary that keeps at least "
            "two words, carrying the rest into the next caption. Off ends it "
            "where the limit falls. The pycaps engine reads `pycaps.phrase_breaks`."
        ),
    )

    # ---- Infrastructure (load-bearing for the rendering pipeline) ----
    font_directory: str = "static/fonts"
    font_size_percent: float = Field(0.075, ge=0.0, le=1.0)

    # ---- Randomization ----
    randomize_fonts: bool = False
    randomize_colors: bool = False
    randomize_effects: bool = False
    selected_font: str | None = None
    selected_color_pair: str | None = None

    # ---- Output ----
    temp_subtitle_dir: str = "temp"
    temp_subtitle_filename: str = "captions.srt"
    save_srt_with_video: bool = True

    # ---- Quality ----
    subtitle_similarity_threshold: float = Field(0.70, ge=0.0, le=1.0)

    # ---- Whisper timing post-processing (see subtitle_timing_smoother.py) ----
    # Kept as a free-form dict because the smoother reads these as kwargs;
    # the project's smoother module owns the schema, not this model.
    timing_smoothing: dict[str, Any] = Field(default_factory=dict)
    # Whisper text repairs (see transcript_repair.py)
    repair_transcript: bool = True

    # ---- Nested ----
    pycaps: PycapsSettings | None = None
    two_part_subtitles: TwoPartSubtitleSettings = Field(
        default_factory=TwoPartSubtitleSettings
    )

    @classmethod
    def from_legacy_dict(cls, data: dict[str, Any]) -> "SubtitleSettings":
        """Translate a MergedSubtitleSettings dump (or raw merged YAML dict)
        into a SubtitleSettings instance.

        Handles renames from the legacy field names (`max_subtitle_duration`
        → `max_duration`, etc.) and silently drops keys that no longer exist
        on the unified model (the old `extra="allow"` accumulators).
        Unknown keys not in the rename or drop lists raise a ValidationError
        thanks to ``extra="forbid"``.
        """
        translated: dict[str, Any] = {}
        for key, value in data.items():
            # Underscore-prefixed keys are runtime-only side channels
            # (for example "_upper_use_full_duration" threaded through
            # TwoPartSubtitleHandler). They never belong in the typed model.
            if key.startswith("_"):
                continue
            if key in _LEGACY_DROPS:
                continue
            if key in _LEGACY_RENAMES:
                canonical = _LEGACY_RENAMES[key]
                if canonical in translated:
                    # Canonical name already present in the input; legacy
                    # name should not override it.
                    continue
                translated[canonical] = value
            else:
                translated[key] = value
        return cls(**translated)


class PartialSubtitleSettings(BaseModel):
    """All-optional variant of SubtitleSettings used by VideoProfile overrides.

    Every field defaults to ``None``; ``merge_into(base)`` deep-merges only
    the non-None fields onto a base ``SubtitleSettings``. Nested models
    (``pycaps``, ``two_part``, ``safe_zone``) merge recursively so a profile
    can tweak a single nested field without restating the whole block.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool | None = None
    subtitle_engine: Literal["ffmpeg", "pycaps"] | None = None
    subtitle_format: Literal["srt", "ass"] | None = None
    anchor: PositionAnchor | None = None
    margin: float | None = None
    content_aware: bool | None = None
    horizontal_alignment: Literal["left", "center", "right"] | None = None
    safe_zone: dict[str, Any] | None = None
    custom_position: dict[str, Any] | None = None
    style_preset: StylePreset | None = None
    font_size_scale: float | None = None
    max_line_length: int | None = None
    max_words_per_line: int | None = None
    max_subtitle_width_fraction: float | None = None
    max_duration: float | None = None
    min_duration: float | None = None
    phrase_breaks: bool | None = None
    font_directory: str | None = None
    font_size_percent: float | None = None
    randomize_fonts: bool | None = None
    randomize_colors: bool | None = None
    randomize_effects: bool | None = None
    selected_font: str | None = None
    selected_color_pair: str | None = None
    temp_subtitle_dir: str | None = None
    temp_subtitle_filename: str | None = None
    save_srt_with_video: bool | None = None
    subtitle_similarity_threshold: float | None = None
    timing_smoothing: dict[str, Any] | None = None
    repair_transcript: bool | None = None
    pycaps: dict[str, Any] | None = None
    two_part_subtitles: dict[str, Any] | None = None

    @model_validator(mode="after")
    def _nested_keys_are_known(self) -> "PartialSubtitleSettings":
        """Refuse an unknown key in a nested block when the profile loads.

        The nested blocks are dicts here so a profile can set one field, and
        they only become models in ``merge_into`` at render time; without this
        a typo would pass the config load and fail mid-batch.
        """
        unknown = [
            f"{path}.{key}"
            for path, block, model in _nested_blocks(self)
            for key in sorted(set(block) - set(model.model_fields))
        ]
        if unknown:
            raise ValueError(f"unknown subtitle_settings keys: {', '.join(unknown)}")
        return self

    def merge_into(self, base: SubtitleSettings) -> SubtitleSettings:
        """Return a copy of base with non-None partial fields applied.

        Nested model fields (pycaps, two_part, safe_zone) are dict-typed on
        the partial side; we deep-merge them onto the base nested model and
        re-validate via ``model_copy``.
        """
        updates: dict[str, Any] = {}
        for field_name in self.__class__.model_fields:
            override = getattr(self, field_name)
            if override is None:
                continue
            if field_name == "pycaps":
                base_pycaps = base.pycaps.model_dump() if base.pycaps else {}
                merged = _deep_merge_dicts(base_pycaps, override)
                updates["pycaps"] = PycapsSettings(**merged)
            elif field_name == "two_part_subtitles":
                base_two_part = base.two_part_subtitles.model_dump()
                merged = _deep_merge_dicts(base_two_part, override)
                updates["two_part_subtitles"] = TwoPartSubtitleSettings(**merged)
            elif field_name == "safe_zone":
                base_safe_zone = base.safe_zone.model_dump()
                merged = _deep_merge_dicts(base_safe_zone, override)
                updates["safe_zone"] = PlatformSafeZone(**merged)
            elif field_name == "custom_position":
                updates["custom_position"] = Position(**override)
            else:
                updates[field_name] = override
        return base.model_copy(update=updates)


def _nested_blocks(
    partial: PartialSubtitleSettings,
) -> list[tuple[str, dict[str, Any], type[BaseModel]]]:
    """The nested override dicts a profile set, each with its model."""
    blocks: list[tuple[str, dict[str, Any], type[BaseModel]]] = []
    nested: tuple[tuple[str, type[BaseModel]], ...] = (
        ("pycaps", PycapsSettings),
        ("safe_zone", PlatformSafeZone),
        ("two_part_subtitles", TwoPartSubtitleSettings),
    )
    for name, model in nested:
        block = getattr(partial, name)
        if block is not None:
            blocks.append((name, block, model))
    two_part = partial.two_part_subtitles or {}
    lines: tuple[tuple[str, type[BaseModel]], ...] = (
        ("upper_line", TwoPartSubtitleUpperLine),
        ("lower_line", TwoPartSubtitleLowerLine),
    )
    for name, model in lines:
        if isinstance(two_part.get(name), dict):
            blocks.append((f"two_part_subtitles.{name}", two_part[name], model))
    return blocks


def _deep_merge_dicts(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursive dict merge: override wins for scalars; dicts merge per-key."""
    out = dict(base)
    for key, value in override.items():
        if key in out and isinstance(out[key], dict) and isinstance(value, dict):
            out[key] = _deep_merge_dicts(out[key], value)
        else:
            out[key] = value
    return out
