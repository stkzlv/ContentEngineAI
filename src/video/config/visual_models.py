# src/video/config/visual_models.py
"""Visual configuration models for video, images, and media settings."""

import logging
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.ai.llm_settings import TargetLength
from src.video.config.constants import (
    ASSEMBLER_IMAGE_LOOP,
    ASSEMBLER_PAD_COLOR,
)
from src.video.config.subtitle_models import (
    PartialSubtitleSettings,
    SubtitleSettings,
)

logger = logging.getLogger(__name__)


# Legacy flat subtitle_* field names on VideoProfile, mapped to the nested
# PartialSubtitleSettings field each one moved to. Used by the
# @model_validator on VideoProfile to REFUSE that YAML at load time, naming
# the nested destination in the error rather than migrating it. The values are
# plain field names; the pycaps_* names live in _LEGACY_PYCAPS_FIELDS below,
# whose "pycaps." prefix the caller adds.
_LEGACY_FLAT_TO_NESTED: dict[str, str] = {
    "subtitle_anchor": "anchor",
    "subtitle_margin": "margin",
    "subtitle_content_aware": "content_aware",
    "subtitle_style_preset": "style_preset",
    "subtitle_font_size_scale": "font_size_scale",
    "subtitle_horizontal_alignment": "horizontal_alignment",
    "subtitle_randomize_fonts": "randomize_fonts",
    "subtitle_randomize_colors": "randomize_colors",
    "subtitle_randomize_effects": "randomize_effects",
    "subtitle_max_line_length": "max_line_length",
    "subtitle_max_words_per_line": "max_words_per_line",
    "subtitle_max_subtitle_width_fraction": "max_subtitle_width_fraction",
    "subtitle_max_duration": "max_duration",
    "subtitle_min_duration": "min_duration",
    "subtitle_selected_font": "selected_font",
    "subtitle_selected_color_pair": "selected_color_pair",
    "subtitle_engine": "subtitle_engine",
    "subtitle_format": "subtitle_format",
}

_LEGACY_SAFE_ZONE_FIELDS = (
    "subtitle_safe_zone_min_x",
    "subtitle_safe_zone_max_x",
    "subtitle_safe_zone_min_y",
    "subtitle_safe_zone_max_y",
)

_LEGACY_PYCAPS_FIELDS: dict[str, str] = {
    "pycaps_template": "template_name",
    "pycaps_template_pool": "template_pool",
    "pycaps_renderer": "renderer",
    "pycaps_max_width_ratio": "max_width_ratio",
    "pycaps_vertical_align": "vertical_align",
    "pycaps_vertical_align_offset": "vertical_align_offset",
    "pycaps_fallback_policy": "fallback_policy",
}


class CTADetectionSettings(BaseModel):
    min_cta_duration: float = Field(
        0.5, description="Minimum total duration (seconds) for detected CTA windows"
    )
    default_cta_duration: float = Field(
        5.0, description="Default CTA window duration (seconds) when detection fails"
    )
    fallback_duration: float = Field(
        9999.0, description="Fallback duration (seconds) when voiceover unavailable"
    )


class SystemTimeouts(BaseModel):
    """Timeouts for local system commands, in seconds.

    The scraper has a model of the same name over its own YAML block; this
    one covers `config/core.yaml`, which the video config merges.
    """

    ffprobe_timeout: int = Field(
        10, gt=0, description="Reading media metadata from a local file"
    )
    system_profiler_timeout: int = Field(
        10, gt=0, description="System info lookup (macOS)"
    )
    head_request_timeout: int = Field(10, gt=0, description="URL validation requests")


class DisclosureSettings(BaseModel):
    """On-frame disclosure overlay (FTC `#ad`, Spain `#publi`, etc.).

    Renders a persistent text overlay in a fixed corner of every produced video
    so the disclosure is visible regardless of which subtitle engine ran or
    whether the platform clips part of the frame. Sized relative to the
    subtitle font so it stays smaller than narration captions per FTC guidance
    (50-60% of caption size) but readable on phone screens.
    """

    model_config = ConfigDict(extra="forbid")

    text: str = Field(
        "#ad",
        description="Disclosure text for a language with no entry in `variants`.",
    )
    variants: dict[str, str] = Field(
        default_factory=lambda: {"en": "#ad", "es": "#publi"},
        description=(
            "Disclosure text per language code. The FTC wants the disclosure "
            "in the language of the endorsement, and Spain's Royal Decree "
            "444/2024 asks for #publi."
        ),
    )
    language: str | None = Field(
        None,
        description=(
            "Language of the disclosure. Unset, it follows the TTS voice's "
            "`language_code`; set to a different language, the config load "
            "warns."
        ),
    )
    position: Literal["top-left", "top-right", "bottom-left", "bottom-right"] = Field(
        "top-right", description="Corner placement within the safe zone"
    )
    size_factor: float = Field(
        0.45,
        ge=0.2,
        le=1.0,
        description=(
            "Font size as a fraction of subtitle caption size. "
            "FTC guidance is 50-60%; the default sits slightly under that band "
            "to keep the corner badge tight against the platform UI corridor."
        ),
    )
    font_color: str = Field("white", description="FFmpeg color name or hex")
    outline_color: str = Field(
        "black", description="High-contrast outline for readability on any background"
    )
    outline_thickness: int = Field(3, ge=0)
    background_enabled: bool = Field(
        True,
        description="Semi-transparent box behind text for readability on bright frames",
    )
    background_color: str = Field(
        "black@0.5",
        description="FFmpeg color@alpha syntax. 0=transparent, 1=opaque",
    )
    margin_x_percent: float = Field(
        0.04,
        ge=0.0,
        le=0.5,
        description="Horizontal margin from frame edge as fraction of width",
    )
    margin_y_percent: float = Field(
        0.12,
        ge=0.0,
        le=0.5,
        description=(
            "Vertical margin from frame edge as fraction of height. "
            "Default 12% sits below the YouTube Shorts top header (~10%) "
            "and above the TikTok bottom username block (~12%)."
        ),
    )


class UpperLineSettings(BaseModel):
    """A static line of text held above the visual for the whole video.

    The two-part subtitle system already renders one, but only on the FFmpeg
    engine: `step_generate_subtitles` disables two-part mode when the engine
    is pycaps, so a profile that switches engines lost the line with one
    debug line (#88). pycaps has a single caption track and no static element,
    so it could never carry it.

    The line is static for the whole video, so it needs no subtitle engine at
    all. Rendered here as a drawtext overlay the way the disclosure and the
    hook already are, it survives both engines, the pycaps burn that composes
    over the assembler's output, and the FFmpeg fallback when a pycaps burn
    fails -- the case where a subtitle-side implementation would lose it
    exactly when the fallback is doing its job.

    `link_in_bio_url` is deliberately absent: the public config ships no
    account-specific value, so the bio page's address is read from the
    environment. The link-in-bio module itself carries OAuth credentials and
    no public URL, so it cannot supply one -- but `SUBTITLE_BUSINESS_URL`
    already holds exactly this for the two-part upper line, and is read as a
    fallback rather than replaced by a second variable for the same value.
    """

    enabled: bool = Field(
        False,
        description="Render the static upper line on every frame of the video.",
    )
    source: Literal["affiliate_link", "link_in_bio", "custom"] = Field(
        "affiliate_link",
        description=(
            "Where the text comes from: the product's affiliate link, the "
            "public link-in-bio page, or `custom_text`."
        ),
    )
    custom_text: str = Field(
        "",
        description=(
            "Text for `source: custom`. A URL or not; rendered verbatim "
            "when an installed font covers every glyph -- config validation "
            "refuses text nothing installed can draw, since drawtext has no "
            "font fallback chain (#392)."
        ),
    )
    link_in_bio_url_env_var: str = Field(
        "LINK_IN_BIO_URL",
        description=(
            "Environment variable holding the public bio page address, for "
            "`source: link_in_bio`. Never the URL itself: the bundled config "
            "carries no account-specific value. Falls back to "
            "SUBTITLE_BUSINESS_URL, which the two-part upper line has read "
            "since it shipped, so an installation already showing its bio "
            "page keeps working without setting a second variable."
        ),
    )
    size_factor: float = Field(
        0.55,
        ge=0.2,
        le=1.5,
        description="Font size as a fraction of the subtitle caption size.",
    )
    vertical_position: float = Field(
        0.16,
        ge=0.0,
        le=0.5,
        description=(
            "Top edge as a fraction of frame height. The default clears the "
            "14% header band that carries the platform UI."
        ),
    )
    font_color: str = Field("white", description="FFmpeg color name or hex")
    outline_color: str = Field("black", description="Outline for legibility")
    outline_thickness: int = Field(3, ge=0)
    background_enabled: bool = Field(
        True, description="Draw a translucent box behind the text."
    )
    background_color: str = Field(
        "black@0.5", description="FFmpeg color with alpha, e.g. black@0.5"
    )
    max_chars: int = Field(
        60,
        ge=10,
        le=200,
        description=(
            "Trim longer text on a word boundary. A full affiliate URL can "
            "outrun the frame at this size."
        ),
    )


class PartialUpperLine(BaseModel):
    """Per-profile override of the static upper line.

    Partial rather than a whole `UpperLineSettings`, so a profile that only
    turns the line on does not have to restate every styling field -- the
    same reason `PartialSubtitleSettings` exists. `extra="forbid"` so a
    misspelled key fails at config load instead of being dropped.
    """

    model_config = {"extra": "forbid"}

    enabled: bool | None = None
    source: Literal["affiliate_link", "link_in_bio", "custom"] | None = None
    custom_text: str | None = None
    link_in_bio_url_env_var: str | None = None
    size_factor: float | None = None
    vertical_position: float | None = None
    font_color: str | None = None
    outline_color: str | None = None
    outline_thickness: int | None = None
    background_enabled: bool | None = None
    background_color: str | None = None
    max_chars: int | None = None

    def merge_into(self, base: UpperLineSettings) -> UpperLineSettings:
        """A copy of base with this profile's non-None fields applied.

        Rebuilt through the target model rather than `model_copy(update=…)`,
        which does not validate. The partial declares no bounds of its own,
        so a profile writing `vertical_position: 0.9` -- rejected outright at
        the global level, where the field is `le=0.5` -- otherwise loaded
        clean and pushed the image off the bottom of the frame with no error
        anywhere: the band came out with a negative height and ffmpeg
        accepted the resulting scale expression.
        """
        updates = {
            name: value
            for name in self.__class__.model_fields
            if (value := getattr(self, name)) is not None
        }
        if not updates:
            return base
        return UpperLineSettings(**{**base.model_dump(), **updates})


class ImageCurationSettings(BaseModel):
    """Prefer clean product images over text-heavy infographics (design 0012)."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(False)
    max_text_share: float = Field(
        0.15, ge=0.0, le=1.0, description="An image above this is text-heavy."
    )
    min_clean_images: int = Field(
        3, ge=1, description="Keep at least this many images, clean first."
    )
    model: str = Field(
        "gemini-2.5-flash", description="The multimodal model that judges each image."
    )


class BeatSnapSettings(BaseModel):
    """Move visual cuts to the nearest music beat (design 0005), off by default."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(False)
    window_ms: float = Field(150.0, gt=0, le=1000)


StillMove = Literal["push_in", "pull_out", "pan_left", "pan_right", "pan_up"]
STILL_MOVES: tuple[StillMove, ...] = (
    "push_in",
    "pull_out",
    "pan_left",
    "pan_right",
    "pan_up",
)


class StillMotionSettings(BaseModel):
    """Slow motion on every still image (design 0001).

    Each still moves inside its own image box, so the band and the caption
    zone the assembler computed stay where they are. The move is drawn per
    product and per image from `moves`. Ships off until the reach-test
    readout (#540).
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(False, description="Move every still image.")
    moves: list[StillMove] = Field(
        default_factory=lambda: list(STILL_MOVES),
        min_length=1,
        description="The pool each still draws its move from.",
    )
    max_zoom: float = Field(1.15, ge=1.0, le=1.5)
    min_zoom: float = Field(1.0, ge=1.0, le=1.5)

    @model_validator(mode="after")
    def _zoom_range(self) -> "StillMotionSettings":
        # A repeated move would let two consecutive stills share it.
        self.moves = list(dict.fromkeys(self.moves))
        if self.min_zoom > self.max_zoom:
            raise ValueError("still_motion.min_zoom must not exceed max_zoom")
        return self


class ColdOpenLook(BaseModel):
    """How one cold-open variant renders (REQ-VID-090)."""

    model_config = ConfigDict(extra="forbid")

    pre_motion: bool = Field(
        description=(
            "True sets first_frame_pre_motion for the render, on every "
            "profile; false holds the first image still, with no still move."
        )
    )
    title_card: bool = Field(
        description=(
            "False hides the hook title card; true leaves hook_overlay as "
            "configured, so it never shows a card the config turned off."
        )
    )


def _default_cold_open_looks() -> dict[str, ColdOpenLook]:
    return {
        "mid_zoom_title_card": ColdOpenLook(pre_motion=True, title_card=True),
        "static_title_card": ColdOpenLook(pre_motion=False, title_card=True),
        "pre_motion_only": ColdOpenLook(pre_motion=True, title_card=False),
    }


class ColdOpenLooksSettings(BaseModel):
    """Per-variant looks for the cold-open pool; ships off (decision 0002)."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(False, description="Render each variant with its look.")
    looks: dict[str, ColdOpenLook] = Field(default_factory=_default_cold_open_looks)


StepCardLayout = Literal["centred", "left", "inline"]


def _centred_only() -> list[StepCardLayout]:
    return ["centred"]


class GraphicsSettings(BaseModel):
    """Explanatory graphics on a tutorial render (REQ-VID-124, design 0019).

    The first graphic type is the step card.

    One card per step of a topic's step list: a counter over the step's menu
    path, shown from the moment the narration reaches the step until the
    next one. A step whose narration can't be found gets no card.
    """

    enabled: bool = Field(
        default=False,
        description="Draw a card for each step of a topic render's step list.",
    )
    min_sec: float = Field(
        default=1.5,
        ge=0.5,
        description="A card that would be on screen less than this is skipped.",
    )
    max_sec: float = Field(
        default=6.0,
        ge=1.0,
        description="Longest a card stays on screen when the next step is late.",
    )
    max_path_words: int = Field(
        default=4,
        ge=2,
        description="A longer menu path keeps its last segments after '...'.",
    )
    y_percent: float = Field(
        default=0.28,
        ge=0.14,
        le=0.6,
        description="Top of the card as a share of the frame height.",
    )
    counter_size_factor: float = Field(
        default=0.55,
        gt=0,
        le=2.0,
        description="Counter font size as a multiple of the caption base font.",
    )
    path_size_factor: float = Field(
        default=0.7,
        gt=0,
        le=2.0,
        description="Path font size as a multiple of the caption base font.",
    )
    max_width_fraction: float = Field(
        default=0.78,
        gt=0.3,
        le=0.95,
        description="The path's font shrinks until it fits this share of the width.",
    )
    font_color: str = Field(default="white", description="Text colour.")
    box_color: str = Field(
        default="black@0.6", description="Colour of the box behind each line."
    )
    checklist: bool = Field(
        default=False,
        description=(
            "At the step a topic's step list names a common mistake at, show "
            "the mistake and its fix as a two-line checklist (REQ-VID-164)."
        ),
    )
    checklist_dont_label: str = Field(
        default="Don't", description="Word before the checklist's mistake line."
    )
    checklist_do_label: str = Field(
        default="Do", description="Word before the checklist's fix line."
    )
    checklist_dont_color: str = Field(
        default="0xff8a80", description="Colour of the checklist's mistake line."
    )
    checklist_do_color: str = Field(
        default="0x9be7a8", description="Colour of the checklist's fix line."
    )
    layouts: list[StepCardLayout] = Field(
        default_factory=_centred_only,
        min_length=1,
        description=(
            "Step-card layouts, one drawn per video from a hash of the product "
            "id (REQ-VID-153): `centred` puts the counter over the path in the "
            "middle, `left` aligns both lines to the left margin, `inline` "
            "draws them as one line. One entry turns the rotation off."
        ),
    )


class StepVisualsSettings(BaseModel):
    """A screen per tutorial step, timed to its narration (REQ-VID-123).

    Design 0018. A topic render with a step list shows each step on a
    mockup with the step's exact menu labels, the start screen before the
    first step and a recap of the paths at the end; stock footage keeps only
    the opening. A render where any step's narration can't be found keeps
    its stock visuals.
    """

    enabled: bool = Field(
        default=False,
        description="Show each tutorial step on a mockup of its screen.",
    )
    opening_max_sec: float = Field(
        default=3.0,
        ge=0.0,
        le=10.0,
        description="Longest the opening stock footage plays before the screens.",
    )
    recap_sec: float = Field(
        default=2.5,
        ge=0.0,
        le=6.0,
        description=(
            "Shortest time the closing recap of every step's path holds, "
            "unless that would leave the last step under a second; it starts "
            "earlier where the spoken recap does."
        ),
    )
    short_labels: bool = Field(
        default=False,
        description=(
            "Ask the step list for a short label (at most four words) on a "
            "step with no menu path, and show it in place of the action."
        ),
    )


class HookOverlaySettings(BaseModel):
    """Burned-in hook text overlay (Phase 1.2c, also closes #102).

    Renders the first sentence of the spoken script as a static centre-upper
    text overlay for the first ``duration_sec`` seconds. Distinct from the
    karaoke caption pass: the overlay is one short line held for the full
    hook duration with no per-word reveal, sized larger than narration
    captions per docs/explanation/promotional-videos.md, "Hook overlay".

    Designed for sound-off viewers and the 1.7-second decision window. The
    `#ad` disclosure stays in its own corner (top-left in the typical
    config); this overlay sits centre-upper so the two don't compete for
    the same attention zone.
    """

    enabled: bool = Field(
        False,
        description="Burn the hook overlay on the first segment of every render.",
    )
    duration_sec: float = Field(
        1.5,
        ge=0.5,
        le=3.0,
        description=(
            "On-screen duration for the hook text. Research band is 1.0-1.5s "
            "for a static title card, 1.5-3.0s for text-over-mid-action-frame."
        ),
    )
    size_factor: float = Field(
        1.35,
        ge=1.0,
        le=2.5,
        description=(
            "Hook font size as a multiple of the narration caption font. "
            "1.2-1.5x is the vendor-converged band for short-form hooks."
        ),
    )
    font_color: str = Field("white", description="FFmpeg colour name or hex.")
    outline_color: str = Field(
        "black", description="High-contrast stroke for readability on any background."
    )
    outline_thickness: int = Field(6, ge=0)
    background_enabled: bool = Field(
        False,
        description=(
            "Semi-transparent box behind the text. Default off keeps the "
            "look clean against product imagery; flip on for noisy backgrounds."
        ),
    )
    background_color: str = Field("black@0.5")
    margin_y_percent: float = Field(
        0.28,
        ge=0.0,
        le=0.5,
        description=(
            "Vertical position as fraction of frame height from the top. "
            "Default 0.28 sits centre-upper, clearing the YouTube Shorts "
            "top header (~10%) and the narration caption band (~50-60%)."
        ),
    )
    max_words: int = Field(
        7,
        ge=3,
        le=12,
        description=(
            "Word cap on the hook line. Longer hooks wrap and lose readability "
            "in the 1.5s window. Lines beyond the cap are truncated with ellipsis."
        ),
    )
    max_width_fraction: float = Field(
        0.9,
        ge=0.5,
        le=1.0,
        description=(
            "Max fraction of frame width a wrapped hook line may occupy before "
            "the font shrinks to fit. Stops long hooks clipping off-frame (#160)."
        ),
    )
    max_lines: int = Field(
        2,
        ge=1,
        le=2,
        description="Max wrapped lines for the hook before the font shrinks to fit.",
    )


class ReplyCardSettings(BaseModel):
    """The comment a reply video answers, drawn over its opening (REQ-CNT-176).

    The publishing API cannot attach a platform's native reply sticker, so the
    comment is burned in. It replaces the hook overlay for its duration.
    """

    enabled: bool = Field(True, description="Draw the card on a reply video.")
    duration_sec: float = Field(3.0, ge=0.5, le=6.0)
    show_author: bool = Field(
        False,
        description=(
            "Draw the commenter's handle above the text. Off, a viewer's handle "
            "is never drawn."
        ),
    )
    size_factor: float = Field(0.9, ge=0.5, le=2.0)
    font_color: str = Field("white")
    background_color: str = Field("black@0.6")
    margin_y_percent: float = Field(0.3, ge=0.0, le=0.6)
    max_lines: int = Field(2, ge=1, le=4)
    max_width_fraction: float = Field(0.86, ge=0.5, le=1.0)


class VideoSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    resolution: tuple[int, int] = Field(
        ..., description="Video resolution as (width, height)"
    )
    frame_rate: int
    output_codec: str = Field("libx264")
    output_pixel_format: str = Field("yuv420p")
    output_preset: str = Field("medium")
    image_width_percent: float = Field(1.0)
    image_top_position_percent: float = Field(0.0)
    image_vertical_align: Literal["top", "center"] = Field("center")
    # Phase 1.2: pre-motion on the first image segment to defeat the
    # fade-in / static-still pattern that burns the 1.5-second decision
    # window. When enabled, a subtle Ken Burns (settle-zoom) is applied to
    # the first image only — frame 0 sits at `pre_motion_peak_zoom`, then
    # zooms back to 1.0 over the segment duration. Has no effect when the
    # first segment is a video clip (clips already carry motion).
    first_frame_pre_motion: bool = Field(
        False,
        description=(
            "Inject Ken Burns motion on the first image segment. "
            "Defaults off for the legacy 30-45s profiles; enabled on "
            "slideshow_short_20s where the hook needs frame-1 motion."
        ),
    )
    pre_motion_peak_zoom: float = Field(
        1.10,
        ge=1.0,
        le=1.5,
        description=(
            "Starting zoom factor on frame 0 when first_frame_pre_motion "
            "is enabled. Settles to 1.0 over the segment duration."
        ),
    )
    still_motion: StillMotionSettings = Field(
        default_factory=StillMotionSettings,  # type: ignore[arg-type]
        description="Slow motion on every still image; off by default.",
    )
    first_image_static: bool = Field(
        False,
        description=(
            "Hold the first image still: no still-motion move. Set by a "
            "cold-open look with pre_motion: false (REQ-VID-169)."
        ),
    )
    beat_snap: BeatSnapSettings = Field(
        default_factory=BeatSnapSettings,  # type: ignore[arg-type]
        description="Move visual cuts to music beats; needs librosa (the beats group).",
    )
    image_curation: ImageCurationSettings = Field(
        default_factory=ImageCurationSettings,  # type: ignore[arg-type]
        description="Drop text-heavy listing images while enough clean ones remain.",
    )
    lead_with_listing_video: bool = Field(
        False,
        description=(
            "Open a product render on the listing's own video: the first "
            "scraped clip's first segment moves to the start of the timeline."
        ),
    )
    # Design 0002: `outro` keeps the tail after the voiceover; `peak` ends
    # `peak_margin_sec` after the last spoken word; `loop` also closes on the
    # opening frame's composition.
    ending: Literal["outro", "peak", "loop"] = Field(
        "outro", description="How a render ends after its last spoken word."
    )
    peak_margin_sec: float = Field(
        0.25,
        ge=0.05,
        le=1.0,
        description="Seconds kept after the last spoken word with peak or loop.",
    )
    max_image_input_edge: int = Field(
        2560,
        ge=0,
        description=(
            "Longest edge an image or video may enter the assembly filtergraph at; "
            "larger images get a downscaled temp copy and larger videos are "
            "bounded during format normalization. FFmpeg "
            "buffers decoded frames at source resolution per input stream, "
            "and one 24 MP-photo assembly exceeded a 6 GB memory cap on "
            "the decoder side alone (#414). 2560 is comfortable headroom "
            "over the 1920 output edge; the zoom never sees source "
            "resolution, since it runs after placement scaling. "
            "0 disables the bound."
        ),
    )
    # Cold-open variant rotation (REQ-VID-090): one name per product, kept in
    # pipeline_state.json for analytics; `cold_open_looks` gives each its look.
    cold_open_variant_pool: list[str] = Field(
        default_factory=lambda: [
            "mid_zoom_title_card",
            "static_title_card",
            "pre_motion_only",
        ],
        description=(
            "Named cold-open variants rotated deterministically per product. "
            "Empty list disables rotation; otherwise the selector picks one "
            "via salted MD5 hash on the product ID."
        ),
    )
    cold_open_looks: ColdOpenLooksSettings = Field(
        default_factory=ColdOpenLooksSettings,  # type: ignore[arg-type]
        description="What each cold-open variant changes in the render.",
    )
    transition_duration_sec: float = Field(0.5)
    video_duration_tolerance_sec: float = Field(1.0)
    # A render with music past this length gets a warning: YouTube blocks a
    # Short over a minute with a Content ID claim (REQ-VID-160). 0 turns it off.
    music_claim_ceiling_sec: float = Field(default=60.0, ge=0)
    inter_product_delay_min_sec: float = Field(1.5)
    inter_product_delay_max_sec: float = Field(4.0)
    min_visual_segment_duration_sec: float = Field(0.1)
    verification_probe_timeout_sec: int = Field(30)
    subtitle_box_border_width: int = Field(5)  # Configurable via YAML
    image_loop: int = Field(ASSEMBLER_IMAGE_LOOP)
    pad_color: str = Field(ASSEMBLER_PAD_COLOR)
    # What fills the frame around an image that does not cover it. A product
    # photo is square or landscape and the frame is 9:16, so `color` leaves
    # roughly half the screen empty -- measured 42-52% across four frames of
    # a real render. `blur` fills it with a scaled, blurred copy of the same
    # image, which is the standard short-form treatment and needs no second
    # asset. Defaults to `color` so a programmatic construction is unchanged;
    # the bundled profiles opt in, the way the subtitle engine does.
    image_background_fill: Literal["color", "blur"] = Field("color")
    # Blur strength for `image_background_fill: blur`. High enough that the
    # backdrop reads as texture rather than as a second, competing image.
    image_background_blur_sigma: float = Field(20.0, ge=1.0, le=100.0)
    # Multiplier applied to the blurred backdrop only, never to the content.
    # A stock frame's blurred copy can be near-white, leaving the caption's
    # black stroke to do all the separating: white fill against a measured
    # 165/255 surround is 2.5:1. 0.6 restores the margin on every frame
    # measured for issue #344. 1.0 emits no filter at all.
    image_background_blur_darken: float = Field(0.6, ge=0.1, le=1.0)
    disclosure_overlay: DisclosureSettings = Field(
        default_factory=DisclosureSettings  # type: ignore[arg-type]
    )
    hook_overlay: HookOverlaySettings = Field(
        default_factory=HookOverlaySettings  # type: ignore[arg-type]
    )
    reply_card: ReplyCardSettings = Field(
        default_factory=ReplyCardSettings  # type: ignore[arg-type]
    )
    graphics: GraphicsSettings = Field(default_factory=GraphicsSettings)
    step_visuals: StepVisualsSettings = Field(default_factory=StepVisualsSettings)
    upper_line: UpperLineSettings = Field(
        default_factory=UpperLineSettings  # type: ignore[arg-type]
    )

    # Media validation requirements (must match scraper config)
    min_total_media: int = Field(3, description="Minimum total media files required")
    min_images_if_no_video: int = Field(5, description="Minimum images when no videos")
    min_images_with_video: int = Field(
        2, description="Minimum images when videos exist"
    )

    # Video assembly configuration fields (Requirement 7, 10)
    video_assembly_mode: Literal[
        "sequential", "single_best", "mixed_media", "video_first_fallback"
    ] = Field(
        "sequential",
        description="Video assembly strategy mode",
    )
    video_aspect_mode: Literal[
        "letterbox", "crop-to-fit", "smart-scale", "blur-fill"
    ] = Field(
        "letterbox",
        description="Aspect handling: letterbox/crop-to-fit/blur-fill/smart-scale",
    )
    # Blur strength for `video_aspect_mode: blur-fill`, matching the range and
    # default of `image_background_blur_sigma`. The two are separate fields
    # because a video's background is redrawn every frame while an image's is
    # one still, so they are worth tuning apart even though they start equal.
    video_background_blur_sigma: float = Field(20.0, ge=1.0, le=100.0)
    # Sibling of `image_background_blur_darken`, kept separate for the same
    # reason the sigma fields are: a video backdrop and an image backdrop are
    # tuned independently.
    video_background_blur_darken: float = Field(0.6, ge=0.1, le=1.0)
    # The profile-level spelling of `transition_duration_sec`. Kept as the
    # name profiles use in YAML, but the merge maps it onto that field, which
    # is the one the assembler reads. Nothing reads this one directly.
    video_transition_duration: float = Field(
        0.5,
        description=(
            "Duration of the crossfade between consecutive visuals, in "
            "seconds. Named for video clips, but the assembler applies one "
            "xfade across every consecutive pair regardless of media type, "
            "and the same value also sets image segment durations and "
            "subtitle segment boundaries."
        ),
    )
    enable_format_normalization: bool = Field(
        True,
        description="Enable video format normalization (H.264, 30fps, yuv420p)",
    )
    video_cache_dir: str = Field(
        "cache/videos", description="Directory for cached normalized videos"
    )

    # FFmpeg caption line estimate, read by src/video/assembler/visual_band.py
    reserved_space_font_multiplier: float = Field(
        1.3,
        description=(
            "Multiplier on the base font height that estimates one styled "
            "FFmpeg caption line, outline included. The assembler keeps a "
            "product image above that line, which ends at the safe-zone floor."
        ),
    )
    base_font_height_percent: float = Field(
        0.05,
        description=(
            "Base font size as a fraction of frame height (5% default). "
            "Sizes the FFmpeg caption line estimate in visual_band.py."
        ),
    )
    fallback_image_top_percent: float = Field(
        0.15,
        description=(
            "Fallback top position for images when video profile expects videos "
            "but only images are available (15% from top)."
        ),
    )
    fallback_image_width_percent: float = Field(
        0.85,
        description=(
            "Fallback width for images when video profile expects videos "
            "but only images are available (85% of frame width)."
        ),
    )

    # Video content positioning defaults
    video_top_position_percent: float = Field(
        0.10,
        description=(
            "Default top position for video content as fraction of frame "
            "height (0.0-1.0). Controls where video content starts vertically "
            "when no profile override exists. "
            "Lower values = content positioned higher on frame."
        ),
    )
    video_content_height_percent: float = Field(
        0.75,
        description=(
            "Default height for video content as fraction of frame height "
            "(0.0-1.0). Determines vertical space allocated to video content. "
            "Larger values = more space for video, less for subtitles/borders."
        ),
    )
    video_vertical_align: str = Field(
        "center",
        description=(
            "Vertical alignment for video content: 'top' uses "
            "video_top_position_percent, 'center' centers in frame."
        ),
    )

    # Video duration constraints
    min_trimmed_video_duration: float = Field(
        0.1,
        description="Minimum duration in seconds for trimmed video clips. "
        "Videos trimmed shorter than this will be rejected. "
        "Prevents extremely short clips that may cause playback issues.",
    )
    min_last_video_duration: float = Field(
        0.5,
        description="Minimum duration in seconds for the last video in a sequence. "
        "Last video must be at least this long after trimming. "
        "Ensures smooth ending without abrupt cuts.",
    )

    # FPS settings for video normalization
    target_fps: float = Field(
        30.0,
        description="Target frame rate for video normalization. "
        "Videos with different FPS will be converted to this rate. "
        "Standard value is 30.0 for consistent playback.",
    )
    fps_tolerance: float = Field(
        0.1,
        description="Acceptable FPS difference threshold for normalization checks. "
        "If actual FPS differs from target by more than this, normalization occurs. "
        "Prevents unnecessary re-encoding for minor FPS variations.",
    )
    default_fps_string: str = Field(
        "30/1",
        description="FFmpeg format string for default frame rate. "
        "Used in FFmpeg filters (format: numerator/denominator). "
        "Must match target_fps value.",
    )

    @model_validator(mode="after")
    def validate_resolution(self) -> "VideoSettings":
        width, height = self.resolution
        if width <= 0 or height <= 0:
            raise ValueError("Resolution width and height must be positive")
        if self.cold_open_looks.enabled:
            missing = [
                v
                for v in self.cold_open_variant_pool
                if v not in self.cold_open_looks.looks
            ]
            if missing:
                raise ValueError(
                    "cold_open_looks.looks has no look for variant(s): "
                    + ", ".join(missing)
                )
        return self


class MediaSettings(BaseModel):
    stock_media_keywords: list[str]
    stock_video_min_duration_sec: int
    stock_video_max_duration_sec: int
    product_title_keyword_min_length: int = Field(3)


class StockReuseGuard(BaseModel):
    """Keep stock clips used in recent renders out of the next (design 0013).

    The ids are recorded per render whether or not the guard is on, so the
    window is full when it is switched on.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(False)
    window: int = Field(30, ge=1, description="How many recent renders to avoid.")


class StockMediaSettings(BaseModel):
    pexels_api_key_env_var: str
    source: str = Field("Pexels")
    stock_reuse_guard: StockReuseGuard = Field(
        default_factory=StockReuseGuard  # type: ignore[arg-type]
    )


class VideoProfile(BaseModel):
    """A render profile: which media to use, how to lay it out, how to caption it.

    Strict about unknown keys. Pydantic's default is to drop them, and a
    dropped key in a profile block is invisible: the render succeeds using the
    global value, so the profile appears to work and its override does
    nothing. That is how `subtitle_format` sat dead in seven bundled profiles,
    including `slideshow_images1` asking for a format it never got.

    Legacy flat subtitle keys are refused by the validator below, which names
    the nested field to move each one to.
    """

    model_config = ConfigDict(extra="forbid")

    description: str
    # Overrides `script_templates.target_length` for this profile's scripts,
    # and the script lint's word cap with its upper seconds (REQ-CNT-163).
    target_length: TargetLength | None = None
    use_scraped_images: bool = Field(False)
    use_scraped_videos: bool = Field(False)
    use_stock_images: bool = Field(False)
    use_stock_videos: bool = Field(False)
    stock_image_count: int = Field(0, ge=0)
    stock_video_count: int = Field(0, ge=0)
    use_dynamic_image_count: bool = Field(False)
    stock_media_keywords: list[str] | None = Field(
        None,
        description=(
            "Stock footage search terms for this profile. None inherits the "
            "global media_settings.stock_media_keywords; a list replaces it, "
            "including an empty list, which searches on the product title "
            "alone. Lets two profiles search different footage in the same "
            "run instead of sharing one global value."
        ),
    )

    # Profile-specific subtitle positioning (optional)
    subtitle_positioning: dict[str, Any] | None = Field(
        None, description="Profile-specific subtitle positioning overrides"
    )

    # ---- PER-PROFILE IMAGE SETTINGS ----
    # Image positioning and sizing overrides
    image_background_fill: Literal["color", "blur"] | None = Field(
        None,
        description="Frame fill around an image: solid colour or a blurred copy",
    )
    image_background_blur_sigma: float | None = Field(
        None, ge=1.0, le=100.0, description="Blur strength for image_background_fill"
    )
    image_background_blur_darken: float | None = Field(
        None, ge=0.1, le=1.0, description="Darkening multiplier for the image backdrop"
    )
    video_background_blur_darken: float | None = Field(
        None, ge=0.1, le=1.0, description="Darkening multiplier for the video backdrop"
    )
    image_width_percent: float | None = Field(
        None, description="Override global image width as percentage of frame (0.0-1.0)"
    )
    image_top_position_percent: float | None = Field(
        None, description="Override global image top position as percentage (0.0-1.0)"
    )
    image_vertical_align: Literal["top", "center"] | None = Field(
        None, description="Override global image vertical alignment (top or center)"
    )
    # ---- PER-PROFILE VIDEO ASSEMBLY SETTINGS ----
    # Video assembly configuration overrides (Requirement 7, 10)
    video_assembly_mode: (
        Literal["sequential", "single_best", "mixed_media", "video_first_fallback"]
        | None
    ) = Field(None, description="Override video assembly strategy mode")
    video_aspect_mode: (
        Literal["letterbox", "crop-to-fit", "smart-scale", "blur-fill"] | None
    ) = Field(None, description="Override aspect ratio handling mode")
    video_background_blur_sigma: float | None = Field(
        None, ge=1.0, le=100.0, description="Blur strength for blur-fill mode"
    )
    video_transition_duration: float | None = Field(
        None, description="Override video transition duration in seconds"
    )
    enable_format_normalization: bool | None = Field(
        None, description="Override format normalization setting"
    )
    video_cache_dir: str | None = Field(
        None, description="Override video cache directory path"
    )

    # ---- PER-PROFILE VIDEO POSITIONING SETTINGS ----
    video_top_position_percent: float | None = Field(
        None,
        ge=0.0,
        le=1.0,
        description="Video vertical start position as fraction (0.0-1.0)",
    )
    video_content_height_percent: float | None = Field(
        None, ge=0.0, le=1.0, description="Video height as fraction of frame (0.0-1.0)"
    )
    video_vertical_align: str | None = Field(
        None, description="Video vertical alignment: 'top' or 'center'"
    )

    # ---- PER-PROFILE PRE-MOTION (Phase 1.2) ----
    first_frame_pre_motion: bool | None = Field(
        None,
        description=(
            "Override VideoSettings.first_frame_pre_motion. Enable per "
            "profile to inject Ken Burns motion on the first image segment."
        ),
    )
    pre_motion_peak_zoom: float | None = Field(
        None,
        ge=1.0,
        le=1.5,
        description=(
            "Override VideoSettings.pre_motion_peak_zoom (starting zoom "
            "factor on frame 0 when first_frame_pre_motion is enabled)."
        ),
    )

    still_motion: StillMotionSettings | None = Field(
        None,
        description="Override VideoSettings.still_motion as a whole block.",
    )
    ending: Literal["outro", "peak", "loop"] | None = Field(
        None, description="Override VideoSettings.ending."
    )
    peak_margin_sec: float | None = Field(
        None, ge=0.05, le=1.0, description="Override VideoSettings.peak_margin_sec."
    )

    # ---- PER-PROFILE SUBTITLE SETTINGS ----
    # Single nested override block. Replaces the historical 30+ flat
    # subtitle_*/pycaps_*/two_part_subtitles_* fields. Profile YAML written
    # in the legacy flat shape is refused at load time by the
    # _reject_legacy_subtitle_keys validator below.
    upper_line: PartialUpperLine | None = Field(
        None,
        description=(
            "Per-profile override of the static upper line. Only non-None "
            "fields apply; the rest come from video_settings.upper_line."
        ),
    )
    subtitle_settings: PartialSubtitleSettings | None = Field(
        None,
        description=(
            "Nested partial override for the global SubtitleSettings. Only "
            "non-None fields apply; nested models (pycaps, two_part_subtitles, "
            "safe_zone) deep-merge onto the base. See PartialSubtitleSettings."
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def _reject_legacy_subtitle_keys(cls, data: Any) -> Any:
        """Refuse legacy flat subtitle keys, naming the nested field to use.

        These were migrated silently for one release with a
        `DeprecationWarning`; the bundled profiles are now nested and the
        window is closed. `extra="forbid"` already catches every one of them,
        so this validator exists purely for the message: it names the nested
        field to move each key to, and lists them all at once, rather than
        reporting `Extra inputs are not permitted` and leaving the reader to
        work out that `subtitle_anchor` is now `subtitle_settings.anchor`.
        """
        if not isinstance(data, dict):
            return data

        renames: dict[str, str] = {}
        for legacy_key, target in _LEGACY_FLAT_TO_NESTED.items():
            if legacy_key in data:
                renames[legacy_key] = f"subtitle_settings.{target}"
        for sz_key in _LEGACY_SAFE_ZONE_FIELDS:
            if sz_key in data:
                short = sz_key.removeprefix("subtitle_safe_zone_")
                renames[sz_key] = f"subtitle_settings.safe_zone.{short}"
        for pc_key, target in _LEGACY_PYCAPS_FIELDS.items():
            if pc_key in data:
                renames[pc_key] = f"subtitle_settings.pycaps.{target}"
        if isinstance(data.get("two_part_subtitles"), dict):
            renames["two_part_subtitles"] = "subtitle_settings.two_part_subtitles"

        if renames:
            moves = "\n".join(
                f"  {old} -> {new}" for old, new in sorted(renames.items())
            )
            raise ValueError(
                "VideoProfile: flat subtitle keys were replaced by a nested "
                "'subtitle_settings' block. Move these:\n" + moves
            )

        return data


class ProfileInfo(BaseModel):
    """Profile metadata."""

    name: str
    description: str = ""
    use_scraped_images: bool = True
    use_scraped_videos: bool = False
    use_stock_images: bool = False
    use_stock_videos: bool = False
    stock_image_count: int = 0
    stock_video_count: int = 0
    use_dynamic_image_count: bool = False


class MergedProfileSettings(BaseModel):
    """Typed container for merged profile settings."""

    video_settings: "VideoSettings"
    subtitle_settings: SubtitleSettings
    profile: ProfileInfo


class VideoProcessingSettings(BaseModel):
    """Configuration for video processing and FFmpeg operations."""

    ffmpeg_probe_streams: str = Field("v:0")
    ffmpeg_probe_entries: str = Field("stream=width,height")
    ffmpeg_probe_format: str = Field("csv=s=x:p=0")
    video_stream_check_timeout_sec: int = Field(30)
    min_frame_count: int = Field(1)
    visual_aspect_ratio_tolerance: float = Field(0.01)
    visual_scaling_precision: int = Field(2)


class MediaValidationSettings(BaseModel):
    """Configuration for media validation thresholds."""

    # Image validation parameters
    min_high_res_dimension: int = Field(
        1500, description="Minimum dimension for high-resolution images"
    )
    min_high_res_file_size: int = Field(
        10000, description="Minimum file size for high-resolution images in bytes"
    )
