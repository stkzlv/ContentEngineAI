"""pycaps renderer wrapper.

Bridges ContentEngineAI's config + VisualBounds model onto the pycaps
``CapsPipelineBuilder`` API. All ``import pycaps`` calls are deferred until
:meth:`PycapsRenderer.render` so the module can be imported safely without
the optional Poetry group installed.

Flow:

1. ``select_template_for_product`` picks a deterministic template name for a
   product id (md5-keyed against ``PycapsSettings.template_pool``).
2. ``layout_from_visual_bounds`` translates the existing
   :class:`src.video.subtitle_positioning.VisualBounds` into a pycaps
   ``SubtitleLayoutOptions`` instance so captions land in the whitespace
   below the product image.
3. ``PycapsRenderer.render`` builds the caps pipeline, runs it, and returns
   a :class:`PycapsRenderResult` with timing + metadata.

On import failure (``pycaps`` group not installed), :meth:`render` raises
:class:`PycapsUnavailableError` which the caller catches and routes into
the configured fallback policy.
"""

from __future__ import annotations

import gc
import hashlib
import logging
import os
import resource
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from src.video.phrase_breaks import line_ends, segment_end

if TYPE_CHECKING:
    from src.video.config.subtitle_models import PycapsSettings
    from src.video.subtitle_positioning import VisualBounds

logger = logging.getLogger(__name__)

_DEFAULT_TEMPLATE: str = "word-focus"
_BOTTOM_ANCHOR_MARGIN: float = 0.02  # keep 2% whitespace below the image
_PYCAPS_BOTTOM_BASE: float = 0.95  # matches LayoutUtils.get_vertical_alignment_position
_OFFSET_MIN: float = -0.9
_OFFSET_MAX: float = 0.0


# Distros Playwright maps onto the ``ubuntuXX.XX`` build family. On these, a
# major >= 26 produces the ``ubuntu26.04`` tag that has no registry build.
# Matches Playwright's own getHostPlatform() list (ubuntu, pop, neon, tuxedo).
_UBUNTU_LIKE_IDS = frozenset({"ubuntu", "pop", "neon", "tuxedo"})


def _ensure_playwright_chromium_platform() -> None:
    """Force the Ubuntu 24.04 chromium build on Ubuntu 26.04+.

    Playwright (<=1.60) maps Ubuntu 26.04 to ``ubuntu26.04-x64``, which has no
    browser in its registry, so the CSS renderer's ``chromium.launch()`` fails.
    The 24.04 build is binary-compatible; the documented override forces it.
    Runs for every entry point (standalone producer, batch, tests). No-op off
    Ubuntu 26+ or when the var is already set, so an explicit override always
    wins. Covers Ubuntu and the derivatives Playwright treats as Ubuntu (Pop!_OS,
    KDE neon, Tuxedo). See docs/guides/troubleshooting.md.
    """
    if os.environ.get("PLAYWRIGHT_HOST_PLATFORM_OVERRIDE"):
        return
    try:
        with open("/etc/os-release", encoding="utf-8") as f:
            release = dict(line.rstrip().split("=", 1) for line in f if "=" in line)
    except OSError:
        return
    if release.get("ID", "").strip('"').lower() not in _UBUNTU_LIKE_IDS:
        return
    try:
        major = int(release.get("VERSION_ID", "").strip('"').split(".")[0])
    except ValueError:
        return
    if major >= 26:
        os.environ["PLAYWRIGHT_HOST_PLATFORM_OVERRIDE"] = "ubuntu24.04-x64"
        logger.debug(
            "Forced PLAYWRIGHT_HOST_PLATFORM_OVERRIDE=ubuntu24.04-x64 "
            "(Ubuntu %s has no native Playwright chromium build)",
            release.get("VERSION_ID", "").strip('"'),
        )


class PycapsUnavailableError(RuntimeError):
    """Raised when the pycaps optional dependency is not installed."""


@dataclass(frozen=True)
class PycapsRenderResult:
    """Outcome of a single pycaps render call.

    All numbers are best-effort and intended for telemetry / logging, not for
    precise billing. ``peak_rss_mb`` reflects RUSAGE_SELF before/after the
    render — it's a process-wide ceiling, not a delta.
    """

    success: bool
    output_path: Path
    template_used: str
    renderer_used: str
    wall_time_sec: float
    peak_rss_mb: float
    error: str | None = None


def select_template_for_product(
    product_id: str,
    settings: PycapsSettings,
) -> str:
    """Pick a deterministic template name for the given product id.

    Uses the same md5-hex-slice pattern already used for script template /
    font / colour randomisation elsewhere in the project, so the same product
    reproducibly gets the same template across runs.

    Fallback order:
      1. If ``template_pool`` has >=1 entries → md5 hash mod len.
      2. Else use ``template_name``.
      3. Else the hard-coded ``_DEFAULT_TEMPLATE``.
    """
    pool = list(settings.template_pool or [])
    if not pool:
        return settings.template_name or _DEFAULT_TEMPLATE
    if len(pool) == 1:
        return pool[0]
    # md5 is used here as a deterministic, non-cryptographic selector keyed on
    # product_id — same pattern as script/font/colour selection elsewhere in
    # the project. Not a security primitive.
    digest = hashlib.md5(  # noqa: S324
        f"{product_id}:pycaps_template".encode()
    ).hexdigest()
    index = int(digest[0:8], 16) % len(pool)
    return pool[index]


def _safe_zone_max_width(safe_zone: Any) -> float | None:
    """Compute the maximum width ratio that keeps centered text inside the safe zone.

    For center-aligned text the constraint is:
    ``max_width = 2 * min(0.5 - min_x, max_x - 0.5)``

    Returns None when no safe zone is provided or when the safe zone is
    wider than the frame (no clamping needed).
    """
    if safe_zone is None:
        return None
    min_x = getattr(safe_zone, "min_x", 0.0)
    max_x = getattr(safe_zone, "max_x", 1.0)
    limit = 2.0 * min(0.5 - min_x, max_x - 0.5)
    if limit >= 1.0:
        return None
    return max(0.1, limit)  # floor at 10% to avoid degenerate layouts


_SENTENCE_CASE_CSS = ".word { text-transform: none; }"

# The frame height every bundled profile renders at, used when a probe fails.
_DEFAULT_FRAME_HEIGHT = 1920


def _frame_height(video: Path) -> int:
    """The video's height in pixels, or the bundled frame height."""
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0"]
            + ["-show_entries", "stream=height", "-of", "csv=p=0", str(video)],
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        ).stdout
        return int(out.strip().splitlines()[0])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError) as e:
        logger.debug("Frame height probe failed for %s: %s", video.name, e)
        return _DEFAULT_FRAME_HEIGHT


def _css_scale(video_height: int) -> float:
    """Frame pixels per template CSS pixel in pycaps' css renderer."""
    try:
        from pycaps.renderer.css_subtitle_renderer import CssSubtitleRenderer
    except ImportError:
        # pycaps' own constants: 2x at a 1280-pixel reference height,
        # the height ratio clamped to 0.25-5.
        return 2.0 * max(0.25, min(5.0, video_height / 1280))
    r = CssSubtitleRenderer
    modifier = video_height / r.REFERENCE_VIDEO_HEIGHT
    modifier = max(r.MIN_SCALE_MODIFIER, min(r.MAX_SCALE_MODIFIER, modifier))
    return float(r.BASE_DEVICE_SCALE_FACTOR * modifier)


def outline_css(frame_px: float, video_height: int) -> str:
    """CSS for a black outline `frame_px` wide outside each glyph.

    The stroke is painted under the fill, so half its width shows outside
    the glyph; the template's text shadow is dropped so the outline is the
    only edge.
    """
    css_px = 2 * frame_px / _css_scale(video_height)
    return (
        ".word { text-shadow: none; "
        f"-webkit-text-stroke: {css_px:.3f}px #000; paint-order: stroke fill; }}"
    )


def _add_outline(builder: Any, frame_px: float, video_height: int) -> None:
    """Append the outline rule; a builder without the method keeps its edge."""
    add = getattr(builder, "add_css_content", None)
    if add is None:
        logger.warning("pycaps builder has no add_css_content; no caption outline")
        return
    add(outline_css(frame_px, video_height))


def _force_sentence_case(builder: Any) -> None:
    """Keep the transcript's casing whatever the template says.

    `word-focus` and `line-focus` ship `.word { text-transform: uppercase; }`.
    Appending a later rule at the same specificity wins the cascade, so the
    template's own stylesheet is left as shipped and the override travels
    with the config rather than with a project-local fork of the template.

    Runs after the renderer is wired. Since pycaps 0.3.0 appended CSS
    collects on the builder and reaches whichever renderer is set at build
    time; before it, CSS lived on the renderer object and the pictex swap
    discarded it. Tolerates the builder method
    being absent so a pycaps upgrade that renames it degrades to the
    template's casing rather than raising.
    """
    add = getattr(builder, "add_css_content", None)
    if add is None:
        logger.warning(
            "pycaps builder has no add_css_content; captions keep the "
            "template's casing"
        )
        return
    add(_SENTENCE_CASE_CSS)


def _mute_template_sound_effects(builder: Any) -> None:
    """Drop the sound effects the loaded template registered.

    `CapsPipeline._sound_effects` is a plain list the template loader appends
    to, so this reaches them the same way the CSS append and the AI-tag
    rewrite reach their targets. Cleared rather than filtered: a template's
    effects are its own choice, and the caller is overriding all of them.

    Called after the template is loaded and after the renderer is wired, for
    the same reason the CSS append is -- the effects live on the pipeline, so
    the renderer swap does not disturb them, but keeping the overrides
    together keeps the ordering rule in one place.
    """
    pipeline = getattr(builder, "_caps_pipeline", None)
    effects = getattr(pipeline, "_sound_effects", None)
    if not effects:
        logger.debug("template registers no sound effects; nothing to mute")
        return
    logger.debug("muting %d template sound effect(s)", len(effects))
    effects.clear()


class _PhraseBoundarySplitter:
    """pycaps' `limit_by_chars` splitter, ending segments at phrase boundaries.

    Same limits and the same shape of loop as the library's splitter (each
    segment still holds one line when splitters run); only the choice of
    where a segment ends goes through `phrase_breaks.segment_end`.
    """

    def __init__(self, max_limit: int, min_limit: int) -> None:
        self._max_limit = max_limit
        self._min_limit = min_limit

    def split(self, document: Any) -> None:
        from pycaps.common import Line, Segment, TimeFragment

        new_segments = []
        for segment in document.segments:
            words = list(segment.lines[0].words)
            texts = [word.text for word in words]
            start = 0
            while start < len(words):
                end = segment_end(texts, start, self._max_limit, self._min_limit)
                chunk = words[start:end]
                time = TimeFragment(start=chunk[0].time.start, end=chunk[-1].time.end)
                new_segment = Segment(time=time)
                line = Line(time=time)
                line.words.set_all(chunk)
                new_segment.lines.add(line)
                new_segments.append(new_segment)
                start = end
        document.segments.set_all(new_segments)


def _use_phrase_breaks(builder: Any) -> None:
    """Swap the template's `limit_by_chars` splitters for phrase-aware ones.

    REQ-VID-157. A splitter that also sets
    `avoid_finishing_segment_with_word_shorter_than` is left alone, since
    the replacement doesn't implement that rule; no bundled template sets it.
    """
    pipeline = getattr(builder, "_caps_pipeline", None)
    splitters = getattr(pipeline, "_segment_splitters", None)
    if not splitters:
        logger.debug("template registers no splitters; phrase breaks unused")
        return
    for index, splitter in enumerate(splitters):
        if type(splitter).__name__ != "LimitByCharsSplitter":
            continue
        if getattr(splitter, "_avoid_finishing_segment_with_word_shorter_than", 0):
            continue
        max_limit = getattr(splitter, "_max_limit", None)
        min_limit = getattr(splitter, "_min_limit", None)
        if max_limit is None or min_limit is None:
            continue
        splitters[index] = _PhraseBoundarySplitter(max_limit, min_limit)


# How long a segment stays on screen before the next one may replace it, when
# the next one's start was moved earlier than that.
_MIN_SEGMENT_SEC = 0.2
# The shortest time a word or a segment is readable: what a cut leaves the
# outgoing segment's last word and the incoming segment.
_MIN_READABLE_SEC = 0.1
# Two times this close are the same time: sums of timings carry float error.
_TIME_TOLERANCE_SEC = 1e-6


class _SegmentEndClamp:
    """Keep two caption segments out of the same frame.

    REQ-VID-171. The timing smoother starts each word early (the opening
    words much earlier) and holds a sentence's last word, so a segment can
    end after the next one starts, and pycaps draws both until it does. The
    two are cut at one point: the next segment's start, but not before the
    outgoing segment has had `_MIN_SEGMENT_SEC` and its last word
    `_MIN_READABLE_SEC`, and no later than the outgoing segment's end. Where
    that would leave the incoming segment under `_MIN_READABLE_SEC`, the cut
    moves earlier, as far as the last word's minimum allows; a pair that
    cannot give both that much is left alone. Words inside a segment keep the
    overlap that leads the highlight.
    """

    def split(self, document: Any) -> None:
        segments = list(document.segments)
        moved = 0
        for index, segment in enumerate(segments):
            # A pair left alone still leaves this segment over the one after.
            for following in segments[index + 1 :]:
                if segment.time.end <= following.time.start:
                    break
                cut = self._cut(segment, following)
                if cut is None:
                    continue
                self._end_at(segment, cut)
                self._start_at(following, cut)
                moved += 1
                break
        if moved:
            logger.info("Caption segment breaks moved to keep two apart: %d", moved)

    @staticmethod
    def _cut(segment: Any, following: Any) -> float | None:
        """Where two overlapping segments are cut, or None to leave them."""
        words = segment.get_words()
        last_start = words[-1].time.start if words else segment.time.start
        readable = _MIN_READABLE_SEC - _TIME_TOLERANCE_SEC
        floor = max(
            segment.time.start + _MIN_SEGMENT_SEC, last_start + _MIN_READABLE_SEC
        )
        cut = min(segment.time.end, max(following.time.start, floor))
        # A cut at the incoming segment's own start takes nothing from it.
        if following.time.end - cut >= readable or cut <= following.time.start:
            return float(cut)
        # The outgoing segment gives up part of its time, down to its last
        # word's minimum, when that is what leaves the incoming one readable.
        cut = max(following.time.start, following.time.end - _MIN_READABLE_SEC)
        if following.time.end - cut < readable or cut - last_start < readable:
            return None
        return float(cut)

    @staticmethod
    def _end_at(segment: Any, cut: float) -> None:
        segment.time.end = cut
        for line in segment.lines:
            line.time.start = min(line.time.start, cut)
            line.time.end = min(line.time.end, cut)
            for word in line.words:
                word.time.start = min(word.time.start, cut)
                word.time.end = min(word.time.end, cut)

    @staticmethod
    def _start_at(segment: Any, cut: float) -> None:
        segment.time.start = cut
        for line in segment.lines:
            line.time.start = max(line.time.start, cut)
            line.time.end = max(line.time.end, cut)
            for word in line.words:
                word.time.start = max(word.time.start, cut)
                word.time.end = max(word.time.end, cut)


def _separate_segments(builder: Any) -> None:
    """Run the segment-end clamp after the template's splitters."""
    pipeline = getattr(builder, "_caps_pipeline", None)
    splitters = getattr(pipeline, "_segment_splitters", None)
    if splitters is None:
        logger.debug("no pycaps splitter list; segment ends left alone")
        return
    splitters.append(_SegmentEndClamp())


def _phrase_line_splitter(layout_options: Any) -> Any:
    """The pycaps `LineSplitter` with each line's end chosen by `line_ends`.

    REQ-VID-157. Built at render time because pycaps is an optional group.
    """
    from pycaps.layout import LineSplitter

    class _PhraseBoundaryLineSplitter(LineSplitter):
        def _split_segment_into_lines(self, segment: Any, video_width: int) -> None:
            words = segment.get_words()
            if not words:
                super()._split_segment_into_lines(segment, video_width)
                return
            ends = line_ends(
                [word.text for word in words],
                [word.max_layout.size.width for word in words],
                self._options.x_words_space,
                video_width * self._options.max_width_ratio,
            )
            lines: list[Any] = []
            start = 0
            for end in ends:
                self._append_new_line(lines, words[start:end])
                start = end
            self._adjust_lines_to_constraints(lines)
            segment.lines.set_all(lines)

    return _PhraseBoundaryLineSplitter(layout_options)


def _use_phrase_line_breaks(builder: Any) -> None:
    """Swap pycaps' line splitter for a phrase-aware one once it exists.

    The pipeline creates its splitter in `prepare`, so the swap wraps that
    call. A layout that overflows the last line's width instead of adding
    lines keeps the library's splitter, whose rule this doesn't follow.
    """
    from pycaps.layout import TextOverflowStrategy

    pipeline = getattr(builder, "_caps_pipeline", None)
    if pipeline is None or not hasattr(pipeline, "prepare"):
        logger.debug("no pycaps pipeline; phrase line breaks unused")
        return
    original = pipeline.prepare

    def prepare() -> None:
        original()
        options = pipeline._layout_options
        if (
            options.on_text_overflow_strategy
            != TextOverflowStrategy.EXCEED_MAX_NUMBER_OF_LINES
        ):
            logger.debug("layout overflows the last line; library line breaks kept")
            return
        pipeline._line_splitter = _phrase_line_splitter(options)

    pipeline.prepare = prepare


_ENTRANCE_EVENT = "narration-starts"
_EXIT_EVENT = "narration-ends"


def _limit_template_motion(
    builder: Any, max_entrance_sec: float | None, max_exit_sec: float | None
) -> None:
    """Shorten a template's entrances and cut its exits (REQ-VID-155).

    `CapsPipeline._animators` holds one `ElementAnimator` per template
    animation, and every animation reads its `_duration` when it runs, so
    lowering that attribute after the template loads is the whole lever.
    An entrance longer than `max_entrance_sec` is shortened to it, and 0
    drops every entrance, since pycaps refuses a zero-length one. An exit
    leaves with a hard cut unless it is a fade of at most `max_exit_sec`:
    a longer fade is shortened, and any other exit (a slide, a zoom, a pop)
    is dropped, since a shortened slide is still a slide. `None` leaves
    that side as the template shipped it.
    """
    pipeline = getattr(builder, "_caps_pipeline", None)
    animators = getattr(pipeline, "_animators", None)
    if not animators:
        logger.debug("template registers no animations; nothing to limit")
        return
    kept = []
    for animator in animators:
        animation = getattr(animator, "_animation", None)
        when = getattr(getattr(animator, "_when", None), "value", None)
        duration = getattr(animation, "_duration", None)
        if animation is None or duration is None:
            kept.append(animator)
            continue
        if when == _ENTRANCE_EVENT and max_entrance_sec is not None:
            if max_entrance_sec <= 0:
                # pycaps raises on a zero-length animation, so 0 drops it.
                logger.debug("dropped entrance animation %s", type(animation).__name__)
                continue
            animation._duration = min(duration, max_entrance_sec)
        elif when == _EXIT_EVENT and max_exit_sec is not None:
            if type(animation).__name__ != "FadeOut" or max_exit_sec <= 0:
                logger.debug("dropped exit animation %s", type(animation).__name__)
                continue
            animation._duration = min(duration, max_exit_sec)
        kept.append(animator)
    animators[:] = kept


def _override_ai_tag_prompt(builder: Any, instruction: str) -> None:
    """Replace the instruction every AI tagging rule carries.

    A template's AI rules reach pycaps as `SemanticTagger._ai_rules`, a
    `{Tag: instruction}` map built from the template's `tagger_rules`, and the
    tagger renders each entry into one line of the prompt it sends. So the
    instruction is the whole lever: there is nothing to subclass and no
    template to fork, which is what the issue was unsure about.

    `explosive`, the bundled pool's AI template, ships "the most important
    phrase or word in all the script", and Gemini answers that with `also`,
    `can` and `from` -- the auxiliary and preposition bucket the subtitle
    best-practices explicitly exclude.

    Rewrites every rule rather than one named tag: a template may define
    several, and leaving the others on the stock instruction would tag filler
    under a different class. Tolerates the attributes being absent so a pycaps
    upgrade that renames them degrades to the template's own prompts rather
    than raising.
    """
    pipeline = getattr(builder, "_caps_pipeline", None)
    tagger = getattr(pipeline, "_semantic_tagger", None)
    rules = getattr(tagger, "_ai_rules", None)
    if not rules:
        logger.debug("template defines no AI tagging rule; prompt override unused")
        return
    for tag in list(rules):
        rules[tag] = instruction
    logger.debug("overrode the AI tagging prompt for %d rule(s)", len(rules))


def _drop_punctuation_stripping(builder: Any) -> None:
    """Stop a template deleting the decimal point out of a number.

    `word-focus` ships `RemovePunctuationMarksEffect(['.'])`, whose
    implementation is `text.replace('.', '')` -- every period in the word, not
    just a trailing one. It is a styling choice that reads fine on prose and
    silently rewrites a figure: joining "2" and ".4GHz" back into one word
    hands it an internal period, and it burns `24GHz`. `$1,299.99` becomes
    `$1,29999`.

    The effect's own `exception_marks` cannot express "a period between
    digits", so the template cannot be configured out of it; the effect has to
    go. A caption losing a full stop costs nothing next to a caption stating a
    different number.

    Reaches into the pipeline the same way the layout merge above does, and
    tolerates the attribute being absent so a pycaps upgrade that renames it
    degrades to the old behaviour rather than raising.
    """
    pipeline = getattr(builder, "_caps_pipeline", None)
    if pipeline is None:
        return
    effects = getattr(pipeline, "_text_effects", None)
    if not effects:
        return

    kept = [
        effect
        for effect in effects
        if type(effect).__name__ != "RemovePunctuationMarksEffect"
    ]
    if len(kept) != len(effects):
        logger.debug(
            "Dropped %d punctuation-stripping effect(s) from the template",
            len(effects) - len(kept),
        )
        pipeline._text_effects = kept


def merge_layout_with_template(
    template_layout: Any,
    settings: PycapsSettings,
    bounds: VisualBounds | None = None,
    safe_zone: Any = None,
) -> Any:
    """Merge our config values into the template's own layout.

    The key insight: pycaps templates ship their own ``SubtitleLayoutOptions``
    with a vertical_align tuned for that template's font size and style (e.g.
    ``word-focus`` uses ``center``). Replacing it wholesale with our computed
    layout breaks positioning.

    Instead, we selectively override only what the user's config explicitly
    asks for:

    - ``max_width_ratio`` and ``max_number_of_lines`` always override
      (these are safe, template-agnostic layout constraints).
    - ``max_width_ratio`` is clamped to the platform safe zone when provided
      so captions never extend into TikTok/Shorts/Reels UI overlay zones.
    - ``vertical_align`` is only overridden when the user sets an explicit
      ``vertical_align_offset``. Otherwise the template's own alignment
      (center, bottom, etc.) is preserved.
    """
    from pycaps.layout import (
        VerticalAlignment,
        VerticalAlignmentType,
    )

    # Clamp max_width_ratio to safe zone boundaries.
    width_ratio = settings.max_width_ratio
    sz_limit = _safe_zone_max_width(safe_zone)
    if sz_limit is not None and width_ratio > sz_limit:
        logger.debug(
            "Clamping max_width_ratio from %.2f to %.2f (safe zone)",
            width_ratio,
            sz_limit,
        )
        width_ratio = sz_limit

    # Start from the template's layout and override width/lines.
    updates: dict[str, Any] = {
        "max_width_ratio": width_ratio,
        "max_number_of_lines": settings.max_number_of_lines,
    }

    # Only touch vertical alignment when explicitly requested.
    if settings.vertical_align_offset is not None:
        align_type = VerticalAlignmentType(settings.vertical_align)
        updates["vertical_align"] = VerticalAlignment(
            align=align_type, offset=settings.vertical_align_offset
        )
    elif bounds is not None and settings.vertical_align == "bottom":
        # Compute offset from VisualBounds, but ONLY when the user
        # explicitly requested "bottom" (not the default from the template).
        # If vertical_align still has the Pydantic default we leave the
        # template alone.
        pass  # Template wins — don't override.

    merged = template_layout.model_copy(update=updates)
    logger.debug(
        "Merged layout: template align=%s offset=%.2f -> final align=%s "
        "offset=%.2f (width=%.2f, lines=%d)",
        template_layout.vertical_align.align.value,
        template_layout.vertical_align.offset,
        merged.vertical_align.align.value,
        merged.vertical_align.offset,
        merged.max_width_ratio,
        merged.max_number_of_lines,
    )
    return merged


# Keep the old function name as a thin wrapper for backward compatibility
# with tests and docs that reference it.
def layout_from_visual_bounds(
    bounds: VisualBounds | None,
    settings: PycapsSettings,
) -> Any:
    """Build a standalone SubtitleLayoutOptions (no template merge).

    Used by unit tests and any code path that doesn't have access to a
    template's pre-loaded layout. For the production render path, prefer
    :func:`merge_layout_with_template`.
    """
    from pycaps.layout import (
        SubtitleLayoutOptions,
        VerticalAlignment,
        VerticalAlignmentType,
    )

    align_type = VerticalAlignmentType(settings.vertical_align)

    if settings.vertical_align_offset is not None:
        offset = settings.vertical_align_offset
    elif bounds is not None and align_type == VerticalAlignmentType.BOTTOM:
        raw = (bounds.y + bounds.height + _BOTTOM_ANCHOR_MARGIN) - _PYCAPS_BOTTOM_BASE
        offset = max(_OFFSET_MIN, min(_OFFSET_MAX, raw))
    else:
        offset = 0.0

    return SubtitleLayoutOptions(
        vertical_align=VerticalAlignment(align=align_type, offset=offset),
        max_width_ratio=settings.max_width_ratio,
        max_number_of_lines=settings.max_number_of_lines,
    )


class PycapsRenderer:
    """Thin synchronous wrapper around ``CapsPipelineBuilder``.

    One instance is reusable across renders. The constructor does nothing
    heavy — pycaps imports happen inside :meth:`render` so unit tests can
    monkey-patch at call time.
    """

    def render(
        self,
        input_video: Path,
        transcript_path: Path,
        output_video: Path,
        product_id: str,
        visual_bounds: VisualBounds | None,
        settings: PycapsSettings,
        safe_zone: Any = None,
    ) -> PycapsRenderResult:
        """Burn pycaps captions onto ``input_video`` and write ``output_video``.

        Args:
        ----
            input_video: Pre-assembled mp4 (usually ``run_paths["final_video_output"]``
                straight from ``step_assemble_video``).
            transcript_path: ``whisper_json`` file saved by
                :mod:`src.video.pycaps_engine.transcript_adapter`.
            output_video: Target path for the burned mp4. The caller may
                rename this over ``input_video`` after verifying success.
            product_id: Used to seed deterministic template selection.
            visual_bounds: Optional bounds of visual content. When present,
                the layout offset is computed to place captions below the
                content. When None, pycaps defaults apply.
            settings: Typed pycaps settings from the merged profile.
            safe_zone: Optional ``PlatformSafeZone`` for clamping caption
                width to avoid platform UI overlays.

        Returns:
        -------
            :class:`PycapsRenderResult` with a ``success`` flag. The caller
            decides what to do with failures based on ``fallback_policy``.

        Raises:
        ------
            PycapsUnavailableError: The pycaps optional group is not
                installed. Wraps the ``ImportError`` so callers can
                distinguish "library missing" from "library broke".

        """
        wall_start = time.monotonic()
        template_used = select_template_for_product(product_id, settings)
        if settings.renderer == "css":
            _ensure_playwright_chromium_platform()
        try:
            caps_builder, custom_renderer = self._build_pipeline(
                input_video=input_video,
                transcript_path=transcript_path,
                output_video=output_video,
                template_name=template_used,
                visual_bounds=visual_bounds,
                settings=settings,
                safe_zone=safe_zone,
            )
        except ImportError as e:
            raise PycapsUnavailableError(
                "pycaps is not installed. Install the optional group with "
                "`poetry install --with pycaps` and "
                "`poetry run playwright install chromium`."
            ) from e
        except Exception as e:  # noqa: BLE001 - build errors shouldn't leak
            wall_time = time.monotonic() - wall_start
            peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
            logger.exception("Failed to build pycaps pipeline: %s", e)
            return PycapsRenderResult(
                success=False,
                output_path=output_video,
                template_used=template_used,
                renderer_used=settings.renderer,
                wall_time_sec=wall_time,
                peak_rss_mb=peak_rss,
                error=str(e),
            )

        pipeline = caps_builder.build()

        gc.collect()
        try:
            pipeline.run()
        except Exception as e:  # noqa: BLE001 - render errors caught for telemetry
            wall_time = time.monotonic() - wall_start
            peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
            logger.exception("pycaps render failed: %s", e)
            return PycapsRenderResult(
                success=False,
                output_path=output_video,
                template_used=template_used,
                renderer_used=settings.renderer,
                wall_time_sec=wall_time,
                peak_rss_mb=peak_rss,
                error=str(e),
            )

        wall_time = time.monotonic() - wall_start
        peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024

        if not output_video.exists():
            return PycapsRenderResult(
                success=False,
                output_path=output_video,
                template_used=template_used,
                renderer_used=settings.renderer,
                wall_time_sec=wall_time,
                peak_rss_mb=peak_rss,
                error="pycaps finished without producing the expected output file",
            )

        logger.info(
            "pycaps rendered %s in %.2fs (template=%s, renderer=%s, peak=%.0f MB)",
            output_video.name,
            wall_time,
            template_used,
            settings.renderer,
            peak_rss,
        )
        # ``custom_renderer`` is intentionally discarded; it was only needed
        # while configuring the builder.
        _ = custom_renderer

        return PycapsRenderResult(
            success=True,
            output_path=output_video,
            template_used=template_used,
            renderer_used=settings.renderer,
            wall_time_sec=wall_time,
            peak_rss_mb=peak_rss,
        )

    def _build_pipeline(
        self,
        *,
        input_video: Path,
        transcript_path: Path,
        output_video: Path,
        template_name: str,
        visual_bounds: VisualBounds | None,
        settings: PycapsSettings,
        safe_zone: Any = None,
    ) -> tuple[Any, Any | None]:
        """Construct the ``CapsPipelineBuilder`` and apply layout + renderer.

        Separated from :meth:`render` so tests can patch it to inject fakes
        without monkey-patching ``pycaps`` itself.
        """
        from pycaps.template import TemplateFactory, TemplateLoader
        from pycaps.transcriber import TranscriptFormat

        template = TemplateFactory().create(template_name)
        builder = (
            TemplateLoader(template).with_input_video(str(input_video)).load(False)
        )
        builder.with_transcription_file(
            str(transcript_path), TranscriptFormat.WHISPER_JSON
        )
        builder.with_output_video(str(output_video))

        # Merge our config with the template's own layout instead of
        # replacing it. The template's vertical_align is preserved unless
        # the user explicitly set vertical_align_offset.
        template_layout = builder._caps_pipeline._layout_options
        merged_layout = merge_layout_with_template(
            template_layout, settings, visual_bounds, safe_zone=safe_zone
        )
        builder.with_layout_options(merged_layout)
        _drop_punctuation_stripping(builder)

        custom_renderer: Any | None = None
        if settings.renderer == "pictex":
            from pycaps.renderer import PictexSubtitleRenderer

            custom_renderer = PictexSubtitleRenderer()
            builder.with_custom_subtitle_renderer(custom_renderer)
        # CSS renderer is the library default, no explicit wiring needed.

        if settings.force_sentence_case:
            _force_sentence_case(builder)
        if settings.outline_px > 0:
            if settings.renderer == "css":
                _add_outline(builder, settings.outline_px, _frame_height(input_video))
            else:
                logger.warning(
                    "Caption outline needs the css renderer; %s renders the "
                    "template's own edge",
                    settings.renderer,
                )
        if settings.ai_tag_prompt_override:
            _override_ai_tag_prompt(builder, settings.ai_tag_prompt_override)
        if settings.mute_template_sound_effects:
            _mute_template_sound_effects(builder)
        if settings.phrase_breaks:
            _use_phrase_breaks(builder)
        if settings.phrase_line_breaks:
            _use_phrase_line_breaks(builder)
        if settings.separate_segments:
            _separate_segments(builder)
        if settings.max_entrance_sec is not None or settings.max_exit_sec is not None:
            _limit_template_motion(
                builder, settings.max_entrance_sec, settings.max_exit_sec
            )
        return builder, custom_renderer
