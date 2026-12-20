"""Visual filter chain construction.

This module provides utilities for building FFmpeg visual filter chains with
aspect ratio handling, positioning, and transitions.
"""

import asyncio
import hashlib
import logging
import math
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from src.video.assembler.media_inspector import MediaInspector
from src.video.assembler.video_strategies import VideoStrategyFactory
from src.video.assembler.visual_band import (
    VisualBand,
    caption_band_top,
    upper_line_bottom,
    visual_band,
)

if TYPE_CHECKING:
    from src.video.config.visual_models import MergedProfileSettings
from src.video.config import VideoConfig

logger = logging.getLogger(__name__)


def _label_body(label: str) -> str:
    """The inner text of an FFmpeg stream label, safe to build new labels from.

    Strips the brackets and replaces the `:` in a pad-style label such as
    `[0:v]`, which FFmpeg would otherwise read as an argument separator.
    """
    return label.strip("[]").replace(":", "_")


# How far the `blur-fill` background is downscaled before the gaussian runs.
# The upscale afterwards does most of the blurring for free.
_BLUR_DOWNSCALE = 6


def _build_image_placement(
    *,
    index: int,
    vf_scale: str,
    width: int,
    height: int,
    target_y: int,
    pad_color: str,
    pix_fmt: str,
    background_fill: str,
    blur_sigma: float,
    blur_darken: float,
    out_label: str,
) -> str:
    """Put a scaled image on the frame, and decide what surrounds it.

    `color` pads with a solid colour, which is what this always did. A product
    photo is square or landscape against a 9:16 frame, so that leaves roughly
    half the screen empty -- measured 42-52% black across four frames of a
    real render.

    `blur` fills the remainder with a scaled, blurred copy of the same image:
    the standard short-form treatment, and it needs no second asset. The copy
    is scaled to *cover* rather than fit (`force_original_aspect_ratio=
    increase` then a centre crop), so it reaches the edges whichever way the
    source is oriented.

    The blurred copy is then darkened by `blur_darken`, because it is what the
    captions sit on. `docs/explanation/captions.md` puts the base style at
    white fill with a black stroke, and the 21:1 it quotes is the fill against
    that stroke, which is what keeps captions legible over anything. What a
    bright backdrop costs is the margin around it: measured on a real render
    the band ran 102-165 of 255, and white fill against the light end is
    2.5:1, so the stroke is doing all the separating on its own.

    `colorlevels` scales rather than subtracts, which matters: `eq=brightness`
    took a dark backdrop to solid black in testing and lost the surround.
    """
    if background_fill != "blur":
        return (
            f"[{index}:v]{vf_scale},setsar=1,"
            f"pad={width}:{height}:(ow-iw)/2:{target_y}:"
            f"color={pad_color},"
            f"format={pix_fmt}{out_label}"
        )

    # `colorlevels` is RGB-only, so it is placed on the source-resolution copy
    # and followed straight back to YUV. Leaving it after the crop measured
    # 15s -> 38s of filter CPU on a 5s clip, because the whole backdrop then
    # runs at frame size in RGB and converts back before the overlay.
    # The leading `format=` is load-bearing, not tidiness. `colorlevels` on a
    # packed RGBA frame produces striped garbage on ffmpeg 8.0.1 and still
    # exits 0, and a PNG with alpha reaches here through both the scraper and
    # the stock provider. Measured against the pre-move placement on an RGBA
    # gradient: maxdiff 84 without it, 3 with it.
    darken = (
        f"format={pix_fmt},"
        f"colorlevels=romax={blur_darken}:gomax={blur_darken}:"
        f"bomax={blur_darken},format={pix_fmt},"
        if blur_darken < 1.0
        else ""
    )
    return (
        f"[{index}:v]split=2[bg_{index}][fg_{index}];"
        f"[bg_{index}]{darken}scale={width}:{height}:"
        f"force_original_aspect_ratio=increase,"
        f"crop={width}:{height},gblur=sigma={blur_sigma},"
        f"setsar=1[bgb_{index}];"
        f"[fg_{index}]{vf_scale},setsar=1[fgs_{index}];"
        f"[bgb_{index}][fgs_{index}]overlay=(W-w)/2:{target_y},"
        f"format={pix_fmt}{out_label}"
    )


# The move that ends where each move starts, for a `loop` closer. `pan_down`
# is not in the configurable pool; it only reverses `pan_up`.
REVERSE_MOVE = {
    "push_in": "pull_out",
    "pull_out": "push_in",
    "pan_left": "pan_right",
    "pan_right": "pan_left",
    "pan_up": "pan_down",
}


def pick_still_move(
    product_id: str, index: int, pool: list[str], previous: str | None
) -> str:
    """The move for still `index`, the same for a product on every run.

    A draw that repeats the previous still's move takes the next one in the
    pool, so consecutive stills differ.
    """
    digest = hashlib.md5(
        f"{product_id}:motion:{index}".encode(), usedforsecurity=False
    ).hexdigest()
    pos = int(digest[:8], 16) % len(pool)
    if len(pool) > 1 and pool[pos] == previous:
        pos = (pos + 1) % len(pool)
    return pool[pos]


def _build_still_motion_scale(
    *,
    box_w: int,
    box_h: int,
    duration_sec: float,
    move: str,
    min_zoom: float,
    max_zoom: float,
) -> str:
    """A scale-and-crop that moves a still inside its own `box_w` x `box_h`.

    It replaces the plain `scale=` of a still, so the box, and with it the
    band and caption zone, stay where they are. The scale is re-evaluated per
    frame and never below the box, so the crop always fits; `exact=1`
    keeps the crop from snapping to the chroma grid. `zoompan` rounds
    positions to whole pixels and shudders on slow moves.
    """
    progress = f"min(t/{max(duration_sec, 0.001):.4f},1)"
    if move in ("push_in", "pull_out"):
        start, end = (min_zoom, max_zoom) if move == "push_in" else (max_zoom, min_zoom)
        zoom = f"({start:.4f}+({end - start:.4f})*{progress})"
        # The box grows by an even number of pixels, so the centring offset
        # is whole on odd sizes too; a half-pixel offset rounds back and forth.
        # The crop's `iw` is the size it was set up with, not the frame's,
        # so the offset is computed from the same zoom.
        scaled_w = f"({box_w}+2*ceil({box_w}*({zoom}-1)/2))"
        scaled_h = f"({box_h}+2*ceil({box_h}*({zoom}-1)/2))"
        return (
            f"scale=w='{scaled_w}':h='{scaled_h}':eval=frame,"
            f"crop={box_w}:{box_h}:'({scaled_w}-{box_w})/2'"
            f":'({scaled_h}-{box_h})/2':exact=1"
        )
    x = f"'(iw-{box_w})/2'"
    y = f"'(ih-{box_h})/2'"
    if move == "pan_left":
        x = f"'(iw-{box_w})*(1-{progress})'"
    elif move == "pan_right":
        x = f"'(iw-{box_w})*{progress}'"
    elif move == "pan_up":
        y = f"'(ih-{box_h})*(1-{progress})'"
    elif move == "pan_down":
        y = f"'(ih-{box_h})*{progress}'"
    else:
        raise ValueError(f"Unknown still move: {move}")
    big_w = 2 * math.ceil(box_w * max_zoom / 2)
    big_h = 2 * math.ceil(box_h * max_zoom / 2)
    return f"scale={big_w}:{big_h},crop={box_w}:{box_h}:{x}:{y}:exact=1"


def _build_ken_burns_filter(
    *,
    width: int,
    height: int,
    duration_sec: float,
    fps: int,
    peak_zoom: float,
    in_label: str,
    out_label: str,
    reverse: bool = False,
) -> str:
    """Build a settle-zoom (Ken Burns) FFmpeg zoompan filter for the first image.

    The output starts at `peak_zoom` on frame 0 and decreases to 1.0 over the
    segment duration, keeping the centre of the frame fixed. Frame 1 is
    mid-zoom rather than a static still — Phase 1.2 pattern-interrupt.

    Returns the filter as a single ``[in]...[out]`` clause; the caller chains
    it with the existing trim/setpts steps. No-op math (peak <= 1.0) is the
    caller's responsibility; the field validator already enforces peak >= 1.0.
    """
    total_frames = max(int(round(duration_sec * fps)), 2)
    zoom_step = (peak_zoom - 1.0) / total_frames
    # `reverse` climbs back to the peak instead, for a `loop` closer.
    zoom = (
        f"if(eq(on,0),1.0,min({peak_zoom:.3f},zoom+{zoom_step:.6f}))"
        if reverse
        else f"if(eq(on,0),{peak_zoom:.3f},max(1.0,zoom-{zoom_step:.6f}))"
    )
    return (
        f"{in_label}zoompan="
        f"z='{zoom}':"
        f"d={total_frames}:"
        f"x='iw/2-(iw/zoom/2)':"
        f"y='ih/2-(ih/zoom/2)':"
        f"s={width}x{height}:"
        f"fps={fps}{out_label}"
    )


def bounded_image_input(
    path: Path, orig_w: int, orig_h: int, max_edge: int, temp_dir: Path | None
) -> Path:
    """The path an image should enter the filtergraph at, bounded (#414).

    FFmpeg buffers decoded frames at source resolution per input stream, so
    several full-resolution photos in one assembly can exceed the render's
    memory cap on the decoder side alone. Oversized sources get an
    aspect-preserving downscaled copy in the run's temp directory; anything
    else -- small enough, bound disabled, nowhere to write, or a source PIL
    cannot read -- returns the original, because a full-resolution render
    that might exceed a memory cap still beats no render.
    """
    if max_edge <= 0 or temp_dir is None:
        return path
    if max(orig_w, orig_h) <= max_edge or orig_w <= 0 or orig_h <= 0:
        return path
    try:
        import os

        from PIL import Image

        out_dir = temp_dir / "scaled_inputs"
        out_dir.mkdir(parents=True, exist_ok=True)
        # The source's mtime and size are part of the name: temp/ survives
        # failed and --debug runs while the scraper overwrites images under
        # stable names, so a bare existence check would reuse the previous
        # listing's picture. A changed source misses this cache by name.
        st = path.stat()
        out = out_dir / (
            f"{path.stem}_max{max_edge}_{st.st_mtime_ns}_{st.st_size}{path.suffix}"
        )
        if out.exists():
            return out
        with Image.open(path) as img:
            fmt = img.format
            # EXIF rides along or a phone-orientation photo renders
            # sideways: ffmpeg applies the tag to JPEG stills, and a copy
            # saved without it enters the filtergraph unrotated.
            exif = img.info.get("exif", b"")
            img.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
            # Written beside the final name and renamed only after a full
            # save, or a kill mid-write leaves a truncated copy the reuse
            # check would hand to ffmpeg forever -- the assembler's own
            # partial-file rule, one directory up.
            tmp = out.with_name(out.name + ".part")
            if out.suffix.lower() in (".jpg", ".jpeg"):
                img.convert("RGB").save(tmp, format="JPEG", quality=92, exif=exif)
            else:
                img.save(tmp, format=fmt)
            os.replace(tmp, out)
        logger.debug(
            "Bounded image input %s: %dx%d -> long edge %d",
            path.name,
            orig_w,
            orig_h,
            max_edge,
        )
        return out
    except Exception as e:
        logger.warning("Could not bound image input %s: %s", path.name, e)
        return path


@dataclass
class VisualGeometry:
    """Position and dimensions of visual element in video.

    This class stores the coordinates and size of a visual element after it
    has been positioned and scaled within the output video frame.

    Attributes
    ----------
        rendered_x: X-coordinate of the top-left corner
        rendered_y: Y-coordinate of the top-left corner
        rendered_w: Width of the rendered visual
        rendered_h: Height of the rendered visual

    """

    rendered_x: int
    rendered_y: int
    rendered_w: int
    rendered_h: int


def lead_with(
    timed_visuals: list[tuple[Path, float, bool]], lead: Path
) -> tuple[list[tuple[Path, float, bool]], bool]:
    """The timeline with `lead`'s first segment moved to the start.

    Durations are untouched, so the timeline's length is too. Returns the
    timeline unchanged, and False, when `lead` has no segment in it.
    """
    for index, (path, _, is_video) in enumerate(timed_visuals):
        if path == lead and is_video:
            segment = timed_visuals[index]
            rest = timed_visuals[:index] + timed_visuals[index + 1 :]
            return [segment, *rest], True
    return timed_visuals, False


class VisualFilterBuilder:
    """Build FFmpeg visual filter chains with aspect ratio handling."""

    def __init__(
        self,
        media_inspector: MediaInspector,
        config: VideoConfig,
        strategy_factory: VideoStrategyFactory | None,
        profile_settings: "MergedProfileSettings | None",
        debug_mode: bool = False,
        normalize_video_callback: (Callable[[Path], Awaitable[Path]] | None) = None,
        subtitle_engine: str | None = None,
        upper_line_text: str | None = None,
        product_id: str = "",
    ):
        """Initialize VisualFilterBuilder.

        Args:
        ----
            media_inspector: MediaInspector instance for media operations
            config: VideoConfig containing settings
            strategy_factory: VideoStrategyFactory for video mode strategies
            profile_settings: Merged profile settings (may be None initially)
            debug_mode: Enable debug logging
            normalize_video_callback: Async callback for video format normalization
            subtitle_engine: The engine that will burn this run's captions, as
                the producer resolved it
            upper_line_text: Text the static upper line will draw, or None.
            product_id: Seeds the per-still motion draw.

        """
        self.inspector = media_inspector
        self.config = config
        self.strategy_factory = strategy_factory
        self.profile_settings = profile_settings
        self.debug_mode = debug_mode
        # The engine that will burn this run's captions, as resolved by the
        # producer (`subtitle_engine_resolved`), not the one config names:
        # the two disagree on a default install that falls back to FFmpeg.
        self.subtitle_engine = subtitle_engine
        # The text the overlay will draw, or None. The band reserves rows
        # only for a line that is actually drawn.
        self.upper_line_text = upper_line_text
        self.normalize_video_callback = normalize_video_callback
        self.product_id = product_id
        # The music's beats, set by the assembler when beat snapping is on.
        self.beat_times: list[float] | None = None
        # The listing's own clip, set by the assembler; the timeline opens on
        # it when `lead_with_listing_video` is on (REQ-VID-016).
        self.lead_video: Path | None = None
        # A beat plan's visuals and net lengths (REQ-VID-177), set per render.
        self.timeline: list[tuple[Path, float]] | None = None
        self.lead_video_opened: bool | None = None
        # What the last chain drew, for the render's record (design 0006):
        # the move on each still with motion, and how many cuts beat
        # snapping moved (None when it did not run).
        self.still_moves: list[str] = []
        self.beat_snap_moved: int | None = None

    def _get_effective_subtitle_settings(self) -> dict[str, Any]:
        """Get effective subtitle settings with profile overrides applied."""
        if self.profile_settings:
            return self.profile_settings.subtitle_settings.model_dump()
        return dict(self.config.subtitle_settings)

    def apply_aspect_ratio_mode(
        self,
        input_label: str,
        aspect_mode: str,
        target_width: int,
        target_height: int,
        video_width: int,
        video_height: int,
        output_label: str | None = None,
        video_top_percent: float | None = None,
        target_content_height: int | None = None,
        blur_sigma: float | None = None,
        blur_darken: float | None = None,
    ) -> tuple[str, str, VisualGeometry | None]:
        """Apply aspect ratio transformation based on configured mode.

        Generates FFmpeg filter strings for aspect ratio handling:
        - letterbox: Maintain aspect ratio with black padding (centered)
        - crop-to-fit: Scale to fill frame and crop edges (centered)
        - blur-fill: Letterbox geometry, but the bars carry a scaled and
          blurred copy of the same frame instead of black
        - smart-scale: Auto-select based on aspect ratio similarity

        `blur-fill` reports the same geometry as `letterbox`: the content band
        is placed identically and only what surrounds it differs, so subtitle
        and disclosure placement are unaffected by the choice between them.

        Args:
        ----
            input_label: FFmpeg input label (e.g., "[v0]")
            aspect_mode: Mode ("letterbox", "crop-to-fit", "blur-fill",
                "smart-scale")
            target_width: Target output width in pixels
            target_height: Target output height in pixels (full frame)
            video_width: Source video width in pixels
            video_height: Source video height in pixels
            output_label: Optional output label override
            video_top_percent: Optional vertical position override (0.0-1.0)
            target_content_height: Optional content height limit
            blur_sigma: Blur strength for `blur-fill`; the caller passes the
                profile-merged value, so the merge stays in one place
            blur_darken: Multiplier applied to the blurred backdrop only, so
                captions keep their contrast when the surround is a bright
                shot rather than the black bars `letterbox` left

        Returns:
        -------
            Tuple of (filter_string, output_label, geometry)
            geometry contains actual rendered position and dimensions

        """
        # Calculate aspect ratios
        target_aspect = target_width / target_height
        video_aspect = video_width / video_height

        # Smart-scale: auto-select mode based on aspect ratio similarity.
        #
        # The far branch is `blur-fill`, not `letterbox`. For a 16:9 source in
        # a 9:16 frame the difference is 2.16 against a tolerance of 0.10, so
        # no landscape clip can ever reach `crop-to-fit` and this resolved to
        # `letterbox` unconditionally -- a 608px content band in a 1920px
        # frame, 68% of it black. `blur-fill` keeps that geometry and every
        # pixel of the source, and fills the bars instead of leaving them
        # empty, so it dominates `letterbox` on the axis smart-scale is
        # choosing along. `letterbox` remains reachable by naming it.
        if aspect_mode == "smart-scale":
            aspect_diff = abs(target_aspect - video_aspect) / target_aspect
            aspect_tolerance = self.config.aspect_ratio.get(
                "smart_scale_tolerance", 0.10
            )
            aspect_mode = (
                "crop-to-fit" if aspect_diff <= aspect_tolerance else "blur-fill"
            )

        # Use provided output_label or generate one from input_label.
        #
        # `_label_body` is what makes the generated one a valid label. The
        # old default was `f"{input_label}_scaled"`, which yields
        # `[0:v]_scaled` -- brackets in the middle, and a `:` that FFmpeg
        # reads as an argument separator. Every mode returns that label and
        # the caller appends it, so every mode was rejected the same way
        # (`Trailing garbage after a filter`); blur-fill additionally derived
        # four internal labels from it. No production caller omits the
        # argument, which is why nothing had hit it.
        if output_label is None:
            output_label = f"[{_label_body(input_label)}_scaled]"

        # Letterbox and blur-fill: identical placement, different surround.
        geometry: VisualGeometry | None = None
        if aspect_mode in ("letterbox", "blur-fill"):
            # Determine scaling target height
            if target_content_height is not None:
                scale_height = target_content_height
            else:
                scale_height = target_height

            # Calculate vertical position
            if video_top_percent is not None:
                y_offset = int(target_height * video_top_percent)
                pad_y = str(y_offset)
            else:
                pad_y = "(oh-ih)/2"

            if aspect_mode == "letterbox":
                filter_string = (
                    f"{input_label}scale={target_width}:{scale_height}:"
                    f"force_original_aspect_ratio=decrease,"
                    f"pad={target_width}:{target_height}:"
                    f"(ow-iw)/2:{pad_y}:black"
                )
            else:
                # Same placement, filled surroundings. The background copy is
                # scaled to *cover* the whole frame and centre-cropped, so it
                # reaches every edge whichever way the source is oriented --
                # the treatment `_build_image_placement` already applies to
                # images. The labels are namespaced by the caller's output
                # label, which is unique per visual, so two segments in one
                # filtergraph cannot collide.
                tag = _label_body(output_label)
                overlay_y = "(H-h)/2" if video_top_percent is None else pad_y
                sigma = 20.0 if blur_sigma is None else blur_sigma
                # Same reasoning as the image chain: the backdrop is what
                # the captions sit on, and a bright one leaves the black
                # stroke doing all the separating.
                darken = 0.6 if blur_darken is None else blur_darken
                # Must stay after `gblur`. That filter accepts only planar
                # formats, so negotiation converts before `colorlevels` runs,
                # which is what keeps the video chain clear of the packed-RGBA
                # striping the image chain guards against with a leading
                # `format=`. Moving this ahead of the blur for speed would
                # reintroduce it.
                #
                # Applied at 1/6 scale and returned to YUV before the upscale,
                # for the same reason the blur is: `colorlevels` is RGB-only,
                # and running it at full frame measured 21s -> 139s of filter
                # CPU on a 30s clip. Omitted entirely at 1.0, so the
                # documented opt-out costs nothing.
                darken_clause = (
                    f"colorlevels=romax={darken}:gomax={darken}:bomax={darken},"
                    "format=yuv420p,"
                    if darken < 1.0
                    else ""
                )

                # Blur small, then upscale. A gaussian at full 1080x1920 runs
                # on every frame of every video segment and measured 15.8s of
                # added encode time on a 30s clip against letterbox; blurring
                # at 1/6 scale and letting the upscale carry the rest costs
                # 5.3s for a frame that is visually indistinguishable.
                #
                # `sigma` stays in full-frame terms -- it is divided by the
                # factor here rather than being reinterpreted -- so raising it
                # in YAML raises the blur by the same proportion it always
                # did. The upscale does contribute a blur of its own, on the
                # order of the factor, so values near the configured floor of
                # 1.0 are not distinguishable from each other. Nothing in the
                # bundled config sits near that floor; the default is 20.0.
                small_w = max(2, round(target_width / _BLUR_DOWNSCALE) // 2 * 2)
                small_h = max(2, round(target_height / _BLUR_DOWNSCALE) // 2 * 2)
                filter_string = (
                    f"{input_label}split=2[{tag}_bg][{tag}_fg];"
                    f"[{tag}_bg]scale={small_w}:{small_h}:"
                    f"force_original_aspect_ratio=increase,"
                    f"crop={small_w}:{small_h},"
                    f"gblur=sigma={sigma / _BLUR_DOWNSCALE:.4f},"
                    f"{darken_clause}"
                    f"scale={target_width}:{target_height},"
                    f"setsar=1[{tag}_bgb];"
                    f"[{tag}_fg]scale={target_width}:{scale_height}:"
                    f"force_original_aspect_ratio=decrease,setsar=1[{tag}_fgs];"
                    f"[{tag}_bgb][{tag}_fgs]overlay=(W-w)/2:{overlay_y}"
                )

            # Compute actual scaled dimensions (force_original_aspect_ratio=decrease)
            # Scale to fit within target_width x scale_height while maintaining aspect
            scale_by_width = target_width / video_width
            scale_by_height = scale_height / video_height
            scale_factor = min(scale_by_width, scale_by_height)
            actual_w = int(video_width * scale_factor)
            actual_h = int(video_height * scale_factor)

            # Compute actual position within padded frame
            actual_x = (target_width - actual_w) // 2
            if video_top_percent is not None:
                # The filter puts the content's top row at y_offset: `pad_y`
                # and `overlay_y` above are that literal, not a centring
                # expression. The geometry used to add
                # `(scale_height - actual_h) // 2` here, centring the content
                # inside the band on paper while the frame had it flush with
                # the band's top, so the FFmpeg engine's content-aware
                # captions landed `(band - actual_h) // 2` too low whenever a
                # profile set `video_vertical_align: top`.
                # The caller's config-based fallback and the image path both
                # read the percent as the top edge too.
                actual_y = y_offset
            else:
                # Centered in full frame
                actual_y = (target_height - actual_h) // 2

            geometry = VisualGeometry(
                rendered_x=actual_x,
                rendered_y=actual_y,
                rendered_w=actual_w,
                rendered_h=actual_h,
            )

            # Debug logging
            if target_content_height is not None:
                label = aspect_mode.upper()
                logger.debug(
                    "[%s] Constrained video: scale to %sx%s, place in %sx%s at Y=%s",
                    label,
                    target_width,
                    scale_height,
                    target_width,
                    target_height,
                    pad_y,
                )
                logger.debug(
                    "[%s] Actual geometry: %sx%s at (%s, %s)",
                    label,
                    actual_w,
                    actual_h,
                    actual_x,
                    actual_y,
                )

        # Crop-to-fit mode: scale to fill, crop excess
        elif aspect_mode == "crop-to-fit":
            filter_string = (
                f"{input_label}scale={target_width}:{target_height}:"
                f"force_original_aspect_ratio=increase,"
                f"crop={target_width}:{target_height}"
            )

        else:
            # Invalid mode - fallback to letterbox with warning
            logger.warning(
                "Invalid aspect_mode '%s', falling back to letterbox", aspect_mode
            )
            filter_string = (
                f"{input_label}scale={target_width}:{target_height}:"
                f"force_original_aspect_ratio=decrease,"
                f"pad={target_width}:{target_height}:"
                f"(ow-iw)/2:(oh-ih)/2:black"
            )

        return filter_string, output_label, geometry

    @staticmethod
    def _loop_timeline(
        image_files: list[Path],
        total_duration: float,
        transition_sec: float,
        min_segment_sec: float,
    ) -> list[Path]:
        """The stills for a `loop` ending: the first image again at the end.

        Images are dropped from the end until every segment, the closer
        included, meets `min_segment_sec`. A floored segment would run the
        timeline past the render's end, and the cut would land before the
        closer reaches the opening frame.
        """
        keep = len(image_files)
        while (
            keep > 1
            and (total_duration + keep * transition_sec) / (keep + 1) < min_segment_sec
        ):
            keep -= 1
        return [*image_files[:keep], image_files[0]]

    def _image_band(self, height: int, top_offset: int, *, centred: bool) -> VisualBand:
        """Rows an image may occupy on this run, from the caption settings."""
        settings = self._get_effective_subtitle_settings()
        vs = self.config.video_settings
        caption_top = caption_band_top(
            height,
            settings,
            self.subtitle_engine,
            base_font_height_percent=vs.base_font_height_percent,
            reserved_space_font_multiplier=vs.reserved_space_font_multiplier,
            safe_zone_max_y=self._safe_zone().max_y,
        )
        return visual_band(
            height,
            caption_top=caption_top,
            top_offset=top_offset,
            centred=centred,
            safe_zone_min_y=self._safe_zone().min_y,
            upper_line_bottom_px=upper_line_bottom(
                height,
                (
                    self.profile_settings.video_settings.upper_line
                    if self.profile_settings is not None
                    else vs.upper_line
                ),
                max(8, int(round(height * vs.base_font_height_percent))),
                self.upper_line_text,
            ),
        )

    def _safe_zone(self) -> Any:
        """Profile-merged safe zone first, then global, then the default."""
        from src.video.config.core_models import PlatformSafeZone

        if self.profile_settings is not None:
            return self.profile_settings.subtitle_settings.safe_zone
        if self.config.text_rendering:
            return self.config.text_rendering.safe_zone
        return PlatformSafeZone()

    async def _planned_timeline(
        self, timeline: list[tuple[Path, float]], video_settings: Any
    ) -> list[tuple[Path, float, bool]]:
        """A beat plan's segments, each starting at its beat's start.

        Every segment but the last runs one fade longer than its beat, so each
        fade begins where the next beat starts and the total is unchanged.
        Clips are normalized as the strategy's are.
        """
        fade = video_settings.transition_duration_sec
        timed: list[tuple[Path, float, bool]] = []
        for i, (path, length) in enumerate(timeline):
            is_video = self.inspector.is_video(path)
            if (
                is_video
                and video_settings.enable_format_normalization
                and self.normalize_video_callback
            ):
                path = await self.normalize_video_callback(path)
            gross = length + (fade if i < len(timeline) - 1 else 0.0)
            timed.append((path, gross, is_video))
        return timed

    async def build_visual_chain(
        self,
        visual_inputs: list[Path],
        total_video_duration: float,
        is_relative_mode: bool,
        video_settings_dict: dict,
        temp_dir: Path | None = None,
    ) -> tuple[
        list[str],
        list[str],
        list[tuple[Path, float, bool]],
        str,
        list[VisualGeometry],
        bool,
    ]:
        """Build visual filter chain and return geometry.

        Args:
        ----
            visual_inputs: List of visual input file paths
            total_video_duration: Target video duration in seconds
            is_relative_mode: Whether to use relative positioning
            video_settings_dict: Video settings from profile
            temp_dir: Run temp directory for bounded image copies (#414);
                None keeps every image at its source resolution

        Returns:
        -------
            Tuple of (filter_parts, input_cmd_parts, timed_visuals,
                     final_video_stream_label, geometries,
                     image_positioning_overridden)

        """
        # Profile-merged, not global. Bound to `self.config.video_settings`,
        # every profile-overridable field read below silently took the global
        # value: `video_aspect_mode` and `video_assembly_mode` on three
        # bundled profiles each, and `first_frame_pre_motion` on one. The
        # merged object is the same `VideoSettings` type with the profile
        # folded in, so it carries every field the global does.
        #
        # The nearby `vs` binding a hundred lines down did this correctly for
        # three positioning fields, which is why the aspect mode reading the
        # global three lines later was easy to miss.
        video_settings = (
            self.profile_settings.video_settings
            if self.profile_settings
            else self.config.video_settings
        )
        video_files = [path for path in visual_inputs if self.inspector.is_video(path)]
        image_files = [
            path for path in visual_inputs if not self.inspector.is_video(path)
        ]

        # Found before normalization, which hands back other paths in order.
        lead_index = (
            video_files.index(self.lead_video)
            if video_settings.lead_with_listing_video and self.lead_video in video_files
            else None
        )

        # Apply format normalization to videos when enabled
        if video_files and video_settings.enable_format_normalization:
            if self.debug_mode:
                logger.debug(
                    "Normalizing %s videos to H.264/30fps/yuv420p", len(video_files)
                )
            if self.normalize_video_callback:
                video_files = list(
                    await asyncio.gather(
                        *[self.normalize_video_callback(vf) for vf in video_files]
                    )
                )

        # Assemble videos using configured mode
        timed_visuals: list[tuple[Path, float, bool]] = []
        mode_info = ""
        # The index of the segment that closes a `loop` ending, if any.
        loop_closer: int | None = None

        if self.timeline:
            timed_visuals = await self._planned_timeline(self.timeline, video_settings)
            mode_info = f"beat_plan ({len(timed_visuals)} beats)"
        elif video_files and self.strategy_factory:
            # Call video assembly mode dispatcher
            strategy = self.strategy_factory.get_strategy(
                video_settings.video_assembly_mode
            )
            timed_visuals, mode_info = await strategy.assemble(
                video_files, image_files, total_video_duration
            )
            self.lead_video_opened = None
            if lead_index is not None:
                timed_visuals, self.lead_video_opened = lead_with(
                    timed_visuals, video_files[lead_index]
                )
                logger.info(
                    "Listing video %s: %s",
                    video_files[lead_index].name,
                    "opens the render"
                    if self.lead_video_opened
                    else "not in the timeline, order unchanged",
                )
            if video_settings.ending == "loop":
                logger.warning(
                    "Ending 'loop' closes on the opening frame only in an "
                    "image-only render; this one ends as 'peak'"
                )
        elif image_files:
            # Backward compatibility: image-only behavior
            if video_settings.ending == "loop":
                image_files = self._loop_timeline(
                    image_files,
                    total_video_duration,
                    video_settings.transition_duration_sec,
                    video_settings.min_visual_segment_duration_sec,
                )
                loop_closer = len(image_files) - 1
            num_visuals_total = len(image_files)
            if num_visuals_total > 1:
                num_transitions = num_visuals_total - 1
                transition_duration = video_settings.transition_duration_sec
                total_gross_image_duration = total_video_duration + (
                    num_transitions * transition_duration
                )
                if total_gross_image_duration > 0:
                    image_segment_duration = total_gross_image_duration / len(
                        image_files
                    )
                    if (
                        image_segment_duration
                        < video_settings.min_visual_segment_duration_sec
                    ):
                        image_segment_duration = (
                            video_settings.min_visual_segment_duration_sec
                        )
                    for path in image_files:
                        timed_visuals.append((path, image_segment_duration, False))
            elif num_visuals_total == 1:
                timed_visuals.append((image_files[0], total_video_duration, False))
            mode_info = f"image_only ({len(image_files)} images)"

        if not timed_visuals:
            raise ValueError("No visual media could be prepared for the timeline.")
        if loop_closer is not None and loop_closer >= len(timed_visuals):
            loop_closer = None
        self.beat_snap_moved = None
        if video_settings.beat_snap.enabled and self.beat_times and not self.timeline:
            from src.video.beats import snap_durations

            snapped = snap_durations(
                [duration for _, duration, _ in timed_visuals],
                [is_video for _, _, is_video in timed_visuals],
                video_settings.transition_duration_sec,
                self.beat_times,
                video_settings.beat_snap.window_ms / 1000,
                video_settings.min_visual_segment_duration_sec,
                total_video_duration,
            )
            moved = sum(
                1
                for (_, old, _), new in zip(timed_visuals, snapped, strict=True)
                if abs(old - new) > 1e-9
            )
            timed_visuals = [
                (path, duration, is_video)
                for (path, _, is_video), duration in zip(
                    timed_visuals, snapped, strict=True
                )
            ]
            self.beat_snap_moved = moved
            logger.info("Beat snap: %d segment(s) adjusted", moved)

        if self.debug_mode and mode_info:
            logger.debug("Visual assembly mode: %s", mode_info)

        # Detect no-video scenario
        has_any_videos = any(is_video for _, _, is_video in timed_visuals)
        image_positioning_overridden = False
        if not has_any_videos and self.profile_settings:
            vs_model = self.profile_settings.video_settings
            has_video_positioning = (
                vs_model.video_top_position_percent
                != self.config.video_settings.video_top_position_percent
                or vs_model.video_content_height_percent
                != self.config.video_settings.video_content_height_percent
            )

            if has_video_positioning:
                # Deliberately global: neither fallback is declared on
                # VideoProfile, so there is nothing to merge. Named to say so
                # -- a second binding whose name did not distinguish it from
                # the merged one is what hid the aspect-mode bug above.
                global_settings = self.config.video_settings
                fallback_top = global_settings.fallback_image_top_percent
                fallback_width = global_settings.fallback_image_width_percent
                video_settings_dict["image_top_position_percent"] = fallback_top
                video_settings_dict["image_width_percent"] = fallback_width
                image_positioning_overridden = True
                logger.info(
                    "No videos detected in video-centric profile - "
                    "applying image-optimized positioning "
                    "(top=%.0f%%, width=%.0f%%)",
                    fallback_top * 100,
                    fallback_width * 100,
                )

        # Build filter chain
        input_cmd_parts: list[str] = []
        filter_parts: list[str] = []
        stream_labels: list[str] = []
        geometries: list[VisualGeometry] = []
        width, height = video_settings.resolution
        pix_fmt = video_settings.output_pixel_format

        all_visuals_dims = await asyncio.gather(
            *[self.inspector.get_media_dimensions(p) for p, _, _ in timed_visuals]
        )

        uniform_height = -1
        if not is_relative_mode:
            scaled_heights = []
            for orig_w, orig_h in all_visuals_dims:
                if orig_w > 0 and orig_h > 0:
                    scaled_h = int(
                        (width * video_settings_dict["image_width_percent"])
                        * (orig_h / orig_w)
                    )
                    scaled_heights.append(scaled_h)
            if scaled_heights:
                uniform_height = min(scaled_heights)

        still_motion = video_settings.still_motion
        previous_move: str | None = None
        first_move: str | None = None
        self.still_moves = []
        for i, (path, duration, is_video_item) in enumerate(timed_visuals):
            if is_video_item:
                if self.timeline:
                    # A planned clip holds its beat's length; one shorter
                    # than the beat loops rather than freezing on its end.
                    input_cmd_parts.extend(["-stream_loop", "-1"])
                input_cmd_parts.extend(["-i", str(path)])
            else:
                orig_w, orig_h = all_visuals_dims[i]
                input_path = await asyncio.to_thread(
                    bounded_image_input,
                    path,
                    orig_w,
                    orig_h,
                    video_settings.max_image_input_edge,
                    temp_dir,
                )
                input_cmd_parts.extend(
                    [
                        "-loop",
                        str(video_settings.image_loop),
                        "-framerate",
                        str(video_settings.frame_rate),
                        "-t",
                        str(duration),
                        "-i",
                        str(input_path),
                    ]
                )

            proc_label = f"[v_proc_{i}]"
            orig_w, orig_h = all_visuals_dims[i]

            # Apply aspect ratio handling for videos
            if is_video_item:
                # Get video positioning from profile or global settings
                video_top_percent = video_settings.video_top_position_percent
                video_height_percent = video_settings.video_content_height_percent
                video_valign = video_settings.video_vertical_align
                logger.debug(
                    "[VIDEO POS] top=%.2f%%, height=%.2f%%, align=%s",
                    video_top_percent * 100,
                    video_height_percent * 100,
                    video_valign,
                )

                target_content_height = int(height * video_height_percent)

                # When centering, pass video_top_percent=None so
                # apply_aspect_ratio_mode uses FFmpeg's (oh-ih)/2 expression
                effective_top = None if video_valign == "center" else video_top_percent

                aspect_filter, aspect_label, actual_geom = self.apply_aspect_ratio_mode(
                    f"[{i}:v]",
                    video_settings.video_aspect_mode,
                    width,
                    height,
                    orig_w,
                    orig_h,
                    output_label=f"[v{i}_scaled]",
                    video_top_percent=effective_top,
                    target_content_height=target_content_height,
                    blur_sigma=video_settings.video_background_blur_sigma,
                    blur_darken=video_settings.video_background_blur_darken,
                )

                # A planned timeline puts clips beside stills, and xfade
                # refuses two inputs on different timebases: a clip's
                # container timebase (1/15360) is not a still's (1/fps).
                frame_rate = (
                    f",fps={video_settings.frame_rate}" if self.timeline else ""
                )
                vf_string = (
                    f"{aspect_filter}{aspect_label};"
                    f"{aspect_label}format={pix_fmt}[v_temp_{i}];"
                    f"[v_temp_{i}]trim=duration={duration},"
                    f"setpts=PTS-STARTPTS{frame_rate}{proc_label}"
                )

                # Use actual geometry from apply_aspect_ratio_mode if available
                if actual_geom:
                    logger.debug(
                        "Video %s: Actual geometry y=%spx, height=%spx",
                        i,
                        actual_geom.rendered_y,
                        actual_geom.rendered_h,
                    )
                    geometries.append(actual_geom)
                else:
                    # Fallback: compute from config (for non-letterbox modes)
                    video_height_pixels = int(height * video_height_percent)
                    if video_valign == "center":
                        video_top_pixels = (height - video_height_pixels) // 2
                    else:
                        video_top_pixels = int(height * video_top_percent)
                    logger.debug(
                        "Video %s: Config-based geometry y=%spx, height=%spx",
                        i,
                        video_top_pixels,
                        video_height_pixels,
                    )
                    geometries.append(
                        VisualGeometry(
                            rendered_x=0,
                            rendered_y=video_top_pixels,
                            rendered_w=width,
                            rendered_h=video_height_pixels,
                        )
                    )
            else:
                # Image handling logic
                scaled_w_base = int(width * video_settings_dict["image_width_percent"])
                scaled_w, scaled_h = 0, 0
                vertical_align = video_settings_dict.get(
                    "image_vertical_align", "center"
                )

                # The rows the image may occupy: below the header zone (or
                # the configured top), above the caption block. Centring
                # happens inside this band, not the frame -- centring in the
                # frame is how a tall image reached 87% of the height while
                # the captions began at 63% (#368).
                top_offset = int(
                    video_settings_dict["image_top_position_percent"] * height
                )
                band = self._image_band(
                    height, top_offset, centred=vertical_align == "center"
                )
                if band.height <= 0:
                    # A caption block that reaches the band's top leaves no
                    # band; fit the image from that top to the bottom of the
                    # frame rather than into a zero height. The header stays
                    # clear and the block sits over the image, which a
                    # block that high makes unavoidable.
                    band = VisualBand(top=band.top, bottom=height)
                max_available_height = band.height
                logger.debug(
                    "Image %d: band %d-%dpx, max available height %dpx "
                    "(frame %dpx, align %s)",
                    i,
                    band.top,
                    band.bottom,
                    max_available_height,
                    height,
                    vertical_align,
                )

                if not is_relative_mode and uniform_height > 0:
                    scaled_h = uniform_height
                    scaled_w = (
                        int(scaled_h * (orig_w / orig_h))
                        if orig_h > 0
                        else scaled_w_base
                    )
                    vf_scale = f"scale={scaled_w}:{scaled_h}"
                else:
                    scaled_w = scaled_w_base
                    scaled_h = int(scaled_w * (orig_h / orig_w)) if orig_w > 0 else -1

                    # Ensure scaled height doesn't exceed available space
                    if scaled_h > max_available_height:
                        scaled_h = int(max_available_height)
                        scaled_w = (
                            int(scaled_h * (orig_w / orig_h))
                            if orig_h > 0
                            else scaled_w_base
                        )

                    vf_scale = f"scale={scaled_w}:{scaled_h}"

                # Calculate Y position based on alignment
                if vertical_align == "center":
                    target_y_pos = band.centred_y(scaled_h)
                else:
                    target_y_pos = band.top  # the configured top offset

                geometries.append(
                    VisualGeometry(
                        rendered_x=int((width - scaled_w) / 2),
                        rendered_y=int(target_y_pos),
                        rendered_w=scaled_w,
                        rendered_h=scaled_h,
                    )
                )

                # A `loop` closer replays the first image's opening motion
                # backwards, so the render ends on its frame 0 composition.
                is_closer = i == loop_closer
                pre_motion = (
                    i == 0 or is_closer
                ) and video_settings.first_frame_pre_motion
                move: str | None = None
                held = (i == 0 or is_closer) and video_settings.first_image_static
                if (
                    still_motion.enabled
                    and not pre_motion
                    and not held
                    and scaled_w > 0
                    and scaled_h > 0
                ):
                    if is_closer:
                        move = REVERSE_MOVE.get(first_move or "")
                    else:
                        move = pick_still_move(
                            self.product_id,
                            i,
                            list(still_motion.moves),
                            previous_move,
                        )
                        previous_move = move
                        if i == 0:
                            first_move = move
                if move is not None:
                    self.still_moves.append(move)
                    vf_scale = _build_still_motion_scale(
                        box_w=scaled_w,
                        box_h=scaled_h,
                        duration_sec=duration,
                        move=move,
                        min_zoom=still_motion.min_zoom,
                        max_zoom=still_motion.max_zoom,
                    )
                    logger.debug("Image %d: still motion %s", i, move)
                if pre_motion:
                    zoom_filter = _build_ken_burns_filter(
                        width=width,
                        height=height,
                        duration_sec=duration,
                        fps=video_settings.frame_rate,
                        peak_zoom=video_settings.pre_motion_peak_zoom,
                        in_label=f"[v_temp_{i}]",
                        out_label=f"[v_motion_{i}]",
                        reverse=is_closer,
                    )
                    placement = _build_image_placement(
                        index=i,
                        vf_scale=vf_scale,
                        width=width,
                        height=height,
                        target_y=int(target_y_pos),
                        pad_color=video_settings.pad_color,
                        pix_fmt=pix_fmt,
                        background_fill=video_settings_dict.get(
                            "image_background_fill", "color"
                        ),
                        blur_sigma=video_settings_dict.get(
                            "image_background_blur_sigma", 20.0
                        ),
                        blur_darken=video_settings_dict.get(
                            "image_background_blur_darken", 0.6
                        ),
                        out_label=f"[v_temp_{i}]",
                    )
                    vf_string = (
                        f"{placement};"
                        f"{zoom_filter};"
                        f"[v_motion_{i}]trim=duration={duration},"
                        f"setpts=PTS-STARTPTS{proc_label}"
                    )
                else:
                    placement = _build_image_placement(
                        index=i,
                        vf_scale=vf_scale,
                        width=width,
                        height=height,
                        target_y=int(target_y_pos),
                        pad_color=video_settings.pad_color,
                        pix_fmt=pix_fmt,
                        background_fill=video_settings_dict.get(
                            "image_background_fill", "color"
                        ),
                        blur_sigma=video_settings_dict.get(
                            "image_background_blur_sigma", 20.0
                        ),
                        blur_darken=video_settings_dict.get(
                            "image_background_blur_darken", 0.6
                        ),
                        out_label=f"[v_temp_{i}]",
                    )
                    vf_string = (
                        f"{placement};"
                        f"[v_temp_{i}]trim=duration={duration},"
                        f"setpts=PTS-STARTPTS{proc_label}"
                    )

            filter_parts.append(vf_string)
            stream_labels.append(proc_label)

        # Apply transitions
        if len(stream_labels) > 1:
            transition_duration = video_settings.transition_duration_sec
            current_stream = stream_labels[0]
            current_offset = timed_visuals[0][1] - transition_duration
            for i in range(1, len(stream_labels)):
                next_stream = stream_labels[i]
                output_stream_label = f"[v_chain_{i}]"
                filter_parts.append(
                    f"{current_stream}{next_stream}xfade=transition=fade:"
                    f"duration={transition_duration}:"
                    f"offset={current_offset:.4f}{output_stream_label}"
                )
                current_stream = output_stream_label
                if i < len(timed_visuals) - 1:
                    current_offset += timed_visuals[i][1] - transition_duration
            final_video_stream_label = current_stream
        else:
            final_video_stream_label = stream_labels[0]

        return (
            filter_parts,
            input_cmd_parts,
            timed_visuals,
            final_video_stream_label,
            geometries,
            image_positioning_overridden,
        )
