# src/video/producer/steps.py
"""Pipeline step implementations for video production."""

import asyncio
import dataclasses
import hashlib
import json
import logging
import random
import re
import shutil
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import aiohttp

from src.ai.description_generator import generate_description as generate_ai_description
from src.ai.llm_settings import TargetLength
from src.ai.script_fact_check import (
    OVERSTATED,
    fact_check_and_revise,
    stops_a_supplied_script,
)
from src.ai.script_generator import (
    generate_hook_headline,
    generate_visual_search_phrases,
    select_signature,
)
from src.ai.script_generator import generate_script as generate_ai_script
from src.audio.manager import AudioManager
from src.audio.registry import create_audio_provider
from src.scraper.base.models import carries_affiliate_content
from src.utils import ensure_dirs_exist
from src.utils.script_sanitizer import sanitize_script
from src.utils.script_signoff import place_signoff, signature_in_script
from src.video.assembler import VideoAssembler
from src.video.assembler.overlay_builder import drawable_upper_line
from src.video.beat_plan import (
    Beat,
    BeatPlanError,
    beats_from_records,
    check_beats,
    draw_card,
    script_word_times,
    shown,
    time_beats,
)
from src.video.chart_beats import (
    ChartError,
    final_frame,
    load_chart,
    named_times,
    plan_reveal,
    render_chart,
    unmatched_numbers,
    word_spans,
)
from src.video.config.identity_models import RunningBit, content_kind
from src.video.config.structure_models import ScriptStructure
from src.video.credit_line import CreditLine, claim_window
from src.video.delivery_plan import (
    PLAN_FILE,
    DeliveryPlan,
    check_words,
    parse_plan,
    plan_prompt,
    trim_edge_events,
    validate_plan,
)
from src.video.producer.artifact_registry import register_artifact_loader
from src.video.producer.constants import (
    DEFAULT_VIDEO_HEIGHT,
    DEFAULT_VIDEO_TOP_POSITION,
    DEFAULT_VIDEO_WIDTH,
    HASHTAG_SKIP_WORDS,
    SUPPORTED_PLATFORMS,
)
from src.video.producer.context import (
    InsufficientMediaError,
    PipelineContext,
    PipelineError,
    TopicNotSourcedError,
)

# The pycaps engine and its `pycaps.ai` tagger are absent on a default
# install (the optional group), so importing them at module scope would break
# that install. The STT/render modules (`stt_functions`,
# `unified_subtitle_generator`) are kept local for a different reason: they
# pull Whisper and torch, and since the producer package `__init__` stopped
# re-exporting eagerly this module is no longer imported by a `--help` or a
# dry run, so hoisting them would put the model stack back into both.
from src.video.producer.state import (
    STEP_ASSEMBLE_VIDEO,
    STEP_CREATE_VOICEOVER,
    STEP_DOWNLOAD_MUSIC,
    STEP_GATHER_VISUALS,
    STEP_GENERATE_DESCRIPTION,
    STEP_GENERATE_SCRIPT,
    STEP_GENERATE_SUBTITLES,
    _get_video_duration,
    load_visuals_info,
    save_visuals_info,
)
from src.video.producer.utils import (
    draws_visuals_from_script,
    profile_needs_stock_media,
    validate_media_requirements,
)
from src.video.render_checks import (
    REPORT,
    VISUAL_TIMELINE,
    CheckLimits,
    LoudnessTarget,
    Stretch,
    failing,
    holds_from_timeline,
    run_checks,
)
from src.video.render_choices import warn_if_similar
from src.video.running_bits import select_running_bit, used_bit
from src.video.script_structure import (
    draw_variant,
    estimate_starts,
    label_prompt,
    measure_starts,
    misses,
    parse_labels,
    prompt_rules,
    sentence_misses,
    sentences_of,
    targets_for,
    turn_position,
)
from src.video.series import (
    assign_episode,
    opening_line,
    place_opening,
    prefix,
    series_for,
    with_prefix,
)
from src.video.speech_end import speech_end_sec
from src.video.stock_media import StockMediaFetcher, StockMediaInfo
from src.video.subtitle_utils import create_unified_subtitles
from src.video.topic_sources import sources_line, unsourced_numbers
from src.video.tts import Transcriber, TTSManager, spoken_script
from src.video.verdict_card import (
    VerdictCard,
    mention_start,
    parse_verdict,
    verdict_prompt,
)
from src.video.visual_plan import (
    DECISION,
    DECISIONS_FILE,
    VisualPlanError,
    check_model_plan,
    read_decisions,
    stored_plan,
    visual_plan_prompt,
    write_decision,
)
from src.video.vocal_events import (
    leading_trim_sec,
    read_windows,
    shift_windows,
    silence_trim_filter,
    write_windows,
)

logger = logging.getLogger(__name__)


@register_artifact_loader("gather_visuals")
def _load_artifacts_gather_visuals(ctx: PipelineContext) -> None:
    """Load artifacts from completed gather_visuals step."""
    visuals_file = ctx.run_paths["gathered_visuals_file"]
    if visuals_file.exists():
        ctx.scraped_images, ctx.scraped_videos, ctx.stock_media = load_visuals_info(
            visuals_file
        )


@register_artifact_loader("generate_script")
def _load_artifacts_generate_script(ctx: PipelineContext) -> None:
    """Load artifacts from completed generate_script step."""
    script_file = ctx.run_paths["script_file"]
    if script_file.exists():
        ctx.script = script_file.read_text(encoding="utf-8")


@register_artifact_loader("generate_description")
def _load_artifacts_generate_description(ctx: PipelineContext) -> None:
    """Load artifacts from completed generate_description step."""
    text_dir = ctx.run_paths["description_file"].parent

    # Try loading unified metadata.json first (in product root)
    unified_metadata = ctx.run_paths["run_root"] / "metadata.json"
    if unified_metadata.exists():
        meta = json.loads(unified_metadata.read_text(encoding="utf-8"))
        ctx.description = meta.get("description", "")
        return

    # Fallback to platform-specific metadata files
    for platform in SUPPORTED_PLATFORMS:
        metadata_file = text_dir / f"metadata_{platform}.json"
        if metadata_file.exists():
            return

    # Legacy fallback to description.txt
    description_file = ctx.run_paths["description_file"]
    if description_file.exists():
        ctx.description = description_file.read_text(encoding="utf-8")


@register_artifact_loader("create_voiceover")
def _load_artifacts_create_voiceover(ctx: PipelineContext) -> None:
    """Load artifacts from completed create_voiceover step."""
    duration_file = ctx.run_paths["voiceover_duration_file"]
    if duration_file.exists():
        ctx.voiceover_duration = float(duration_file.read_text())


@register_artifact_loader("generate_subtitles")
def _load_artifacts_generate_subtitles(ctx: PipelineContext) -> None:
    """Load artifacts from completed generate_subtitles step (no-op)."""
    pass


@register_artifact_loader("download_music")
def _load_artifacts_download_music(ctx: PipelineContext) -> None:
    """Load artifacts from completed download_music step (no-op)."""
    pass


TOPIC_KEYWORD_SEPARATOR = ","


def _target_length(ctx: PipelineContext) -> TargetLength | None:
    """The render profile's spoken-length override, if it sets one."""
    return getattr(getattr(ctx, "profile", None), "target_length", None)


def resolve_topic_keywords(product: Any) -> list[str]:
    """Stock search terms a topic record carries, if it is one.

    Returns an empty list for a scraped product. Topic keywords are stored
    joined on a comma because the field is a single string and the terms are
    phrases: splitting on whitespace would turn "wifi router" into two
    unrelated words.
    """
    if not getattr(product, "topic", None):
        return []
    raw = getattr(product, "keyword", "") or ""
    return [k.strip() for k in raw.split(TOPIC_KEYWORD_SEPARATOR) if k.strip()]


def resolve_stock_keywords(profile: Any, media_settings: Any) -> list[str]:
    """Stock search terms for this run: the profile's if it declares any.

    `None` means the profile is silent and inherits the global list. An empty
    list is an explicit override meaning "search on the product title alone",
    so the test is against None rather than falsiness; treating `[]` as absent
    would make an intentional override indistinguishable from not setting one.
    """
    profile_keywords = getattr(profile, "stock_media_keywords", None)
    if profile_keywords is not None:
        logger.debug(
            "Stock keywords from profile (%d): %s",
            len(profile_keywords),
            profile_keywords,
        )
        return list(profile_keywords)
    globals_ = list(media_settings.stock_media_keywords)
    logger.debug("Stock keywords from global config (%d): %s", len(globals_), globals_)
    return globals_


def next_share(remaining: int, searches_left: int) -> int:
    """How many items to ask this search for, given what is still missing.

    A fair share of the shortfall rather than a fixed slice decided up front:
    a search the library has nothing for then has its share picked up by the
    ones after it, instead of leaving the render short by that slice. Rounds
    up, so the last search is asked for everything still missing.
    """
    if remaining <= 0 or searches_left <= 0:
        return 0
    return -(-remaining // searches_left)


def _uses_script_visual_phrases(ctx: PipelineContext) -> bool:
    """Whether this render will search on phrases taken from the script.

    Decided from the profile and config alone, before the phrases exist, so
    the preloader can be skipped rather than prefetching footage for a query
    the render is not going to make.
    """
    return (
        draws_visuals_from_script(ctx.profile)
        and ctx.config.llm_settings.visual_search_terms.enabled
    )


async def _resolve_script_visual_phrases(ctx: PipelineContext) -> list[str]:
    """Stock search phrases taken from the script, when that ordering applies.

    Empty for a profile that shows product imagery (the script has not been
    written yet at this point in that order), when the feature is switched
    off, and on any generation failure. An empty result means the caller keeps
    the search terms it already had, so this can only add matching, never
    remove a render.
    """
    if not _uses_script_visual_phrases(ctx):
        return []
    cfg = ctx.config.llm_settings.visual_search_terms
    if not ctx.script:
        logger.debug("Script visual phrases skipped: no script available")
        return []
    script_cfg = ctx.config.llm_settings.script_templates
    return await generate_visual_search_phrases(
        ctx.product,
        ctx.config.llm_settings,
        ctx.secrets,
        ctx.session,
        ctx.config.api_settings,
        ctx.debug_mode,
        video_script=ctx.script,
        narrator_profile=script_cfg.narrator_for(
            bool(getattr(ctx.product, "topic", None)), _target_length(ctx)
        ),
        max_phrases=cfg.max_phrases,
        max_words=cfg.max_words_per_phrase,
    )


async def _fetch_stock_across_queries(
    fetcher: Any,
    queries: list[list[str]],
    image_count: int,
    video_count: int,
    assets_dir: Path,
    session: Any,
    script: str | None = None,
) -> list[Any]:
    """Fetch stock media for several searches and pool the results.

    One search per query, because the provider joins a keyword list into a
    single query string, and the library answers a long query with results
    skewed toward whichever phrase dominates. Passing every phrase at once
    leaves some of them unrepresented.

    Each search asks for a share of what is still missing rather than a fixed
    slice decided up front. Without that, splitting one search into three
    turns a single empty result into a media shortfall, and a shortfall skips
    the render rather than shortening it.

    Two searches can return the same item, which downloads to the same path
    and would then appear twice in one render, so results are deduplicated by
    path and the shortfall is counted after that.
    """
    pooled: list[Any] = []
    seen: set[Path] = set()
    for i, query in enumerate(queries):
        searches_left = len(queries) - i
        images_have = sum(1 for item in pooled if item.type == "image")
        videos_have = sum(1 for item in pooled if item.type == "video")
        images_wanted = next_share(image_count - images_have, searches_left)
        videos_wanted = next_share(video_count - videos_have, searches_left)
        if not images_wanted and not videos_wanted:
            continue
        found = await fetcher.fetch_and_download_stock(
            query, images_wanted, videos_wanted, assets_dir, session, script=script
        )
        if not found:
            logger.warning("Stock search returned nothing for: %s", " ".join(query))
            continue
        for item in found:
            if item.path in seen:
                continue
            seen.add(item.path)
            # Stamped here because this is the only place that knows both.
            # The provider returns items; the attribution is the loop.
            item.query = " ".join(query)
            pooled.append(item)
    return pooled


def _scraped_media(
    ctx: PipelineContext,
    recorded: list[str] | None,
    subdir: str,
    patterns: tuple[str, ...],
) -> list[Path]:
    """The scraped media files a render can use, under the run's outputs root.

    The scraper records paths relative to its outputs root, which is the
    render's own (`--outputs-dir`, REQ-OPS-031); a path relative to the
    repository is still accepted. With no recorded path on disk, the
    product's media directory is scanned.
    """
    outputs_root = Path(ctx.run_paths["run_root"]).parent
    project_root = ctx.config.project_root
    found = []
    for rel in recorded or []:
        for base in (outputs_root, project_root):
            if (base / rel).exists():
                found.append(base / rel)
                break
    asin = getattr(ctx.product, "asin", None)
    if found or not asin:
        return found
    media_dir = outputs_root / asin / subdir
    # Sorted, so the scraper's first download (index 0) leads, as it does in
    # the recorded list.
    return sorted(
        p for pattern in patterns for p in media_dir.glob(pattern) if p.is_file()
    )


def _product_beats(product: Any) -> list[Beat]:
    """The topic's beat plan (REQ-VID-175), or none."""
    raw = getattr(product, "beats", None)
    return beats_from_records(raw) if raw else []


def _visual_plan_on(ctx: Any) -> bool:
    """Whether a model writes this render's plan: a topic, with the switch on."""
    llm = getattr(getattr(ctx, "config", None), "llm_settings", None)
    settings = getattr(llm, "visual_plan", None)
    return (
        getattr(settings, "enabled", False) is True
        and bool(getattr(ctx.product, "topic", None))
        and not getattr(ctx.product, "beats", None)
    )


def _decisions_file(ctx: Any) -> Path:
    return Path(ctx.run_paths["intermediate_base"]) / DECISIONS_FILE


def _render_beats(ctx: Any) -> list[Beat]:
    """The plan this render shows: the topic's own, else the model's accepted one.

    A model plan is kept only for the script it was written from, so a new
    script asks for a new plan.
    """
    beats = _product_beats(ctx.product)
    if beats or not _visual_plan_on(ctx):
        return beats
    script = _beat_script(ctx)
    return stored_plan(_decisions_file(ctx), script_digest(script)) or []


def _refuse_an_outdated_model_plan(ctx: Any) -> None:
    """Stop assembly over visuals a model planned for an earlier script.

    A resume skips the visuals step, so an edited script finds the old plan's
    clips gathered and no plan for the new script; assembled through the
    strategy path, they would be shuffled and the cards dropped.
    """
    if not _visual_plan_on(ctx) or _render_beats(ctx):
        return
    decision = read_decisions(_decisions_file(ctx)).get(DECISION)
    plan_file = Path(ctx.run_paths["beat_plan_file"])
    if isinstance(decision, dict) and decision.get("plan") and plan_file.exists():
        raise PipelineError(
            "The script changed since the model wrote the beat plan: "
            "run gather_visuals again"
        )


async def _model_beat_plan(ctx: PipelineContext) -> list[Beat]:
    """Ask a model for the plan, check it, and record every attempt (REQ-VID-180).

    An empty list is the fallback: the profile's strategy order runs, and the
    record says why. Nothing here fails the render.
    """
    from src.ai.llm_client import LLMCallError, call_llm

    settings = ctx.config.llm_settings.visual_plan
    llm = ctx.config.llm_settings
    script = _beat_script(ctx)
    decision: dict[str, Any] = {
        "script": script_digest(script),
        "model": settings.model or (llm.models[0] if llm.models else ""),
        "attempts": [],
        "plan": None,
        "fallback": None,
    }
    api_key = ctx.secrets.get(llm.api_key_env_var) if ctx.secrets else None
    refusal: str | None = None
    if not script:
        decision["fallback"] = "no script yet: this profile gathers before writing"
    elif not api_key:
        decision["fallback"] = "no API key"
    else:
        for _ in range(settings.attempts):
            try:
                answer = await call_llm(
                    visual_plan_prompt(script, refusal),
                    decision["model"],
                    llm,
                    api_key,
                    ctx.session,
                )
            except (
                LLMCallError,
                aiohttp.ClientError,
                TimeoutError,
                ValueError,
                IndexError,
                KeyError,
                TypeError,
            ) as e:
                decision["attempts"].append({"error": str(e)[:300]})
                refusal = None
                continue
            try:
                beats = check_model_plan(answer or "", script)
            except VisualPlanError as e:
                refusal = str(e)
                decision["attempts"].append(
                    {"answer": (answer or "")[:2000], "refused": refusal}
                )
                logger.warning("Model beat plan refused: %s", refusal)
                continue
            decision["attempts"].append({"answer": (answer or "")[:2000]})
            decision["plan"] = [b.to_dict() for b in beats]
            write_decision(_decisions_file(ctx), DECISION, decision)
            logger.info("Model beat plan accepted: %d beats", len(beats))
            return beats
        decision["fallback"] = (
            f"no plan passed the checks in {settings.attempts} attempt(s)"
        )
    write_decision(_decisions_file(ctx), DECISION, decision)
    logger.warning(
        "Model beat plan not used (%s); the profile's strategy order applies",
        decision["fallback"],
    )
    return []


def _beat_script(ctx: PipelineContext) -> str:
    """The script the beats are placed on: the one voiced.

    A hand-edited `script.txt` is voiced in place of the supplied text, so
    the beats are checked against it, not against a text nobody hears.
    """
    if ctx.script:
        return ctx.script
    script_file = ctx.run_paths.get("script_file")
    if script_file is not None and Path(script_file).exists():
        return Path(script_file).read_text(encoding="utf-8")
    return _supplied_script(ctx.product)


def _checked_beats(
    beats: list[Beat], script: str, max_points: int | None = None
) -> list[int]:
    try:
        if max_points is None:
            return check_beats(beats, script)
        return check_beats(beats, script, max_points)
    except BeatPlanError as exc:
        raise PipelineError(f"Beat plan refused: {exc}") from exc


def _charts_unchanged(
    ctx: PipelineContext, beats: list[Beat], stored: dict[str, Any]
) -> bool:
    """Whether each chart's file still has the content its still was drawn from.

    The plan names the file, not its rows, so an edited CSV leaves the plan
    equal; without this, a rerun kept the old drawing and assembly refused it.
    """
    rows = stored.get("beats", [])
    for beat, row in zip(beats, rows, strict=False):
        if beat.chart is None:
            continue
        digest = load_chart(beat.chart, ctx.config.charts.max_points).digest
        if row.get("data_sha256") != digest:
            return False
    return True


def chart_cover_at(ctx: PipelineContext) -> float | None:
    """The cover time a chart beat sets for this render, if any (REQ-VID-189).

    Only for a topic with beats: a `temp/` kept from an earlier render of
    the same topic can still hold a plan this one no longer has.
    """
    if not _render_beats(ctx):
        return None
    return chart_cover_time(ctx.run_paths["beat_plan_file"])


def _check_chart_numbers(
    ctx: PipelineContext, beats: list[Beat], starts: list[int], script: str
) -> None:
    """Compare the numbers under each chart beat with its file (REQ-VID-187).

    The words under a beat run from its `at` to the next beat's. A number the
    file lacks is reported, or stops the run before voicing, by the same
    `topic_sources.unsourced_numbers` setting as a topic's sources.
    """
    spans = word_spans(script)
    missing: list[str] = []
    for i, (beat, start) in enumerate(zip(beats, starts, strict=True)):
        if beat.chart is None or start >= len(spans):
            continue
        after = starts[i + 1] if i + 1 < len(starts) else len(spans)
        end = spans[after][0] if after < len(spans) else len(script)
        text = script[spans[start][0] : end]
        data = load_chart(beat.chart, ctx.config.charts.max_points)
        missing += [f"{n!r} (beat {i + 1})" for n in unmatched_numbers(text, data)]
    if not missing:
        return
    listed = ", ".join(missing)
    if ctx.config.topic_sources.unsourced_numbers == "stop":
        raise PipelineError(f"Number(s) under a chart its data doesn't give: {listed}")
    logger.warning("Number(s) under a chart its data doesn't give: %s", listed)


def _beat_plan_record(path: Path) -> dict[str, Any] | None:
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return record if isinstance(record, dict) else None


async def _gather_beat_visuals(ctx: PipelineContext, beats: list[Beat]) -> None:
    """One visual per beat, recorded in `temp/beat_plan.json` (REQ-VID-179).

    The plan is checked against the script before anything is fetched
    (REQ-VID-176). A stock beat takes one clip for its phrase, else one
    photo, else a card of its words, and the record says so. A run whose
    stored plan matches the topic's and whose media are all on disk keeps
    them, as a gathered-visuals record is kept on resume.
    """
    script = _beat_script(ctx)
    starts = _checked_beats(beats, script, ctx.config.charts.max_points)
    _check_chart_numbers(ctx, beats, starts, script)
    plan = [b.to_dict() for b in beats]
    plan_file = ctx.run_paths["beat_plan_file"]
    stored = _beat_plan_record(plan_file) if plan_file.exists() else None
    if (
        stored is not None
        and stored.get("plan") == plan
        and ctx.run_paths["gathered_visuals_file"].exists()
        and all(Path(b.get("media", "")).is_file() for b in stored.get("beats", []))
        and _charts_unchanged(ctx, beats, stored)
    ):
        ctx.visuals = [Path(b["media"]) for b in stored["beats"]]
        logger.info("Loaded the beat plan's %d visuals from the last run", len(beats))
        return
    fetcher = None
    stock: list[StockMediaInfo] = []
    records: list[dict[str, Any]] = []
    for i, (beat, start) in enumerate(zip(beats, starts, strict=True)):
        record: dict[str, Any] = {"beat": i + 1, **beat.to_dict(), "word": start}
        media: Path | None = None
        if beat.chart is not None:
            # The fully drawn chart: the plan's still, and its clip's last
            # frame. The clip is drawn once the beat is timed.
            data = load_chart(beat.chart, ctx.config.charts.max_points)
            record["data_sha256"] = data.digest
            media = final_frame(
                data,
                beat.chart,
                tuple(ctx.config.video_settings.resolution),  # type: ignore[arg-type]
                ctx.run_paths["intermediate_base"] / f"beat_chart_{i + 1}.png",
            )
        elif beat.kind == "file":
            media = Path(beat.value)
        elif beat.kind == "stock":
            if fetcher is None:
                fetcher = StockMediaFetcher(
                    ctx.config.stock_media_settings,
                    ctx.secrets,
                    ctx.config.media_settings,
                    ctx.config.api_settings,
                    llm_settings=ctx.config.llm_settings,
                    recent_stock_ids=_recent_stock_ids(ctx),
                )
            for images, videos in ((0, 1), (1, 0)):
                found = await fetcher.fetch_and_download_stock(
                    beat.value.split(),
                    images,
                    videos,
                    ctx.run_paths["assets_dir"],
                    ctx.session,
                    script=ctx.script,
                )
                if found:
                    found[0].query = beat.value
                    stock.append(found[0])
                    media = found[0].path
                    # Taken in this render: the reuse guard keeps it out of
                    # a later beat's pick while another clip fits.
                    if found[0].stock_id:
                        fetcher.recent_stock_ids[found[0].stock_id] = 0
                    break
            if media is None:
                logger.warning(
                    "Beat %d: no stock media for %r; drawn as a card", i + 1, beat.value
                )
                record["fallback"] = "card"
        if media is None:
            text = beat.value if beat.kind == "card" else beat.at
            media = draw_card(
                text,
                ctx.run_paths["intermediate_base"] / f"beat_card_{i + 1}.png",
                tuple(ctx.config.video_settings.resolution),  # type: ignore[arg-type]
            )
        record["media"] = str(media)
        records.append(record)
    ctx.visuals = [Path(r["media"]) for r in records]
    ensure_dirs_exist(plan_file.parent)
    plan_file.write_text(
        json.dumps({"plan": plan, "beats": records}, indent=2), encoding="utf-8"
    )
    save_visuals_info(
        [],
        [],
        stock,
        ctx.run_paths,
        search_queries=[b.value for b in beats if b.kind == "stock"],
    )
    logger.info(
        "Beat plan: %d beats, %d from stock, written to %s",
        len(beats),
        len(stock),
        plan_file.name,
    )
    if ctx.tts_warmer:
        ctx.preload_task_ids.extend(await ctx.tts_warmer.warm_tts_models(ctx.config))


async def step_gather_visuals(ctx: PipelineContext):
    async with ctx.performance.measure_step(
        "gather_visuals",
        profile=ctx.profile.description,
        scraped_images_enabled=ctx.profile.use_scraped_images,
        scraped_videos_enabled=ctx.profile.use_scraped_videos,
        stock_images_count=ctx.profile.stock_image_count,
        stock_videos_count=ctx.profile.stock_video_count,
    ):
        logger.info("Executing step: GATHER_VISUALS")

        # A beat plan names each visual itself (REQ-VID-175), the topic's or
        # one a model writes (REQ-VID-180).
        beats = _render_beats(ctx)
        if not beats and _visual_plan_on(ctx):
            beats = await _model_beat_plan(ctx)
        if beats:
            await _gather_beat_visuals(ctx, beats)
            return

        # Check if visuals already exist from previous run
        visuals_file = ctx.run_paths["gathered_visuals_file"]
        if visuals_file.exists():
            logger.info("Loading existing visuals from previous run")
            ctx.scraped_images, ctx.scraped_videos, ctx.stock_media = load_visuals_info(
                visuals_file
            )
            # Build visuals list from loaded data
            all_visuals = ctx.scraped_images + ctx.scraped_videos
            all_visuals.extend(item.path for item in ctx.stock_media)
            ctx.visuals = all_visuals
            logger.info(
                "Loaded visuals: Scraped Imgs: %s, Vids: %s, Stock: %s.",
                len(ctx.scraped_images),
                len(ctx.scraped_videos),
                len(ctx.stock_media),
            )
            return

        # Start resource pre-loading tasks (but not TTS warming yet).
        # Skipped when the script supplies the search phrases: the preloader
        # prefetches stock media from title words, and this render is about to
        # search for something else, so the download would be paid for and
        # thrown away.
        if ctx.resource_preloader and not _uses_script_visual_phrases(ctx):
            # Start resource pre-loading based on product data
            preload_task_ids = await ctx.resource_preloader.preload_for_product(
                ctx.product, ctx.config, ctx.profile
            )
            ctx.preload_task_ids.extend(preload_task_ids)
            logger.debug(
                "Started %s background resource pre-loading tasks",
                len(preload_task_ids),
            )

        scraped_images = []
        scraped_videos = []

        if ctx.profile.use_scraped_images:
            scraped_images = _scraped_media(
                ctx, ctx.product.downloaded_images, "images", ("*.jpg", "*.png")
            )
        if ctx.profile.use_scraped_videos:
            scraped_videos = _scraped_media(
                ctx, ctx.product.downloaded_videos, "videos", ("*.mp4",)
            )
        stock_media_fetched: list[Any] = []
        # Declared beside `stock_media_fetched`, not inside the arm that fills
        # it. `save_visuals_info` below reads it on every path, so a profile
        # drawing no stock media -- `product_video_primary` and its siblings --
        # reached it unbound and failed the whole render at `gather_visuals`.
        # The previous fix hoisted it out of the inner preloaded/fetch branch
        # but left it inside this one, which is the same trap one level up.
        stock_queries_issued: list[list[str]] = []
        if profile_needs_stock_media(ctx.profile):
            fetcher = StockMediaFetcher(
                ctx.config.stock_media_settings,
                ctx.secrets,
                ctx.config.media_settings,
                ctx.config.api_settings,
                llm_settings=ctx.config.llm_settings,
                recent_stock_ids=_recent_stock_ids(ctx),
            )
            # The provider joins these into one query string, so every term
            # added narrows the search. A topic states its own terms; use them
            # alone rather than diluting them with title words and the global
            # product-oriented defaults.
            topic_keywords = resolve_topic_keywords(ctx.product)
            if topic_keywords:
                keywords = topic_keywords
                logger.debug(
                    "Stock keywords from topic (%d): %s",
                    len(topic_keywords),
                    topic_keywords,
                )
            else:
                base_keywords = resolve_stock_keywords(
                    ctx.profile, ctx.config.media_settings
                )
                keywords = sorted(
                    set(
                        base_keywords
                        + (
                            [
                                w
                                for w in (ctx.product.title or "").split()
                                if len(w)
                                >= ctx.config.media_settings.product_title_keyword_min_length  # noqa: E501
                            ]
                        )
                    )
                )
            # A profile with no product imagery renders whatever these terms
            # return, so ask what the finished narration is about rather than
            # searching the title. Each phrase becomes its own search: the
            # provider joins a keyword list into one query string, and the
            # library answers a long query with results skewed toward whichever
            # phrase dominates, leaving the others unrepresented.
            script_phrases = await _resolve_script_visual_phrases(ctx)
            if script_phrases:
                # Logged at info: these phrases are the whole visual layer for
                # this render, and nothing else records what was searched for.
                logger.info(
                    "Stock searches from script (%d): %s",
                    len(script_phrases),
                    "; ".join(script_phrases),
                )

            # Check for pre-loaded stock media first. Skipped when the script
            # supplied the phrases, because the preloader was primed from the
            # product before the script existed and holds results for a query
            # this render is no longer making.
            preloaded_media = None
            if ctx.resource_preloader and not script_phrases:
                preloaded_media = ctx.resource_preloader.get_preloaded_stock_media(
                    keywords
                )
                if preloaded_media:
                    logger.debug(
                        "Using pre-loaded stock media from background processing"
                    )

            if preloaded_media:
                # Use pre-loaded media if available
                stock_media_fetched = []
                for media_type, media_list in preloaded_media.items():
                    for media_item in media_list:
                        stock_media_fetched.append(
                            StockMediaInfo(
                                source="Pexels",
                                type=media_type.rstrip("s"),  # 'images' -> 'image'
                                url=media_item.get("url", ""),
                                author=media_item.get("author", "Unknown"),
                                path=Path(media_item.get("path", "")),
                                duration=media_item.get("duration"),
                            )
                        )
                logger.info(
                    "Using %s pre-loaded stock media items", len(stock_media_fetched)
                )
            else:
                # Fallback to regular fetch if no pre-loaded media
                stock_queries_issued = (
                    [phrase.split() for phrase in script_phrases]
                    if script_phrases
                    else [keywords]
                )
                stock_media_fetched = await _fetch_stock_across_queries(
                    fetcher,
                    stock_queries_issued,
                    ctx.profile.stock_image_count,
                    ctx.profile.stock_video_count,
                    ctx.run_paths["assets_dir"],
                    ctx.session,
                    # The judge scores each candidate against the narration;
                    # None on the product-first order, where no script exists
                    # yet, and the search keeps its random sample.
                    script=ctx.script,
                )

        all_visuals = scraped_images + scraped_videos
        all_visuals.extend(item.path for item in stock_media_fetched)
        ctx.visuals = all_visuals
        logger.info(
            "Visuals gathered: Scraped Imgs: %s, Vids: %s, Stock: %s.",
            len(scraped_images),
            len(scraped_videos),
            len(stock_media_fetched),
        )
        if not ctx.visuals:
            raise PipelineError(
                "No visual inputs were found or gathered for this profile."
            )

        # Validate media requirements for quality video creation
        is_valid, reason = validate_media_requirements(
            scraped_images,
            scraped_videos,
            stock_media_fetched,
            ctx.profile,
            ctx.config,
        )
        logger.info("Media validation: %s", reason)
        if not is_valid:
            raise InsufficientMediaError(
                f"Product '{ctx.product.asin or 'unknown'}' skipped: {reason}"
            )

        # After validation, which counts every image the listing has: curation
        # only trims, and never below the count validation asked for.
        scraped_images = await _curate_images(
            ctx, scraped_images, scraped_videos, len(stock_media_fetched)
        )
        ctx.visuals = (
            scraped_images
            + scraped_videos
            + [item.path for item in stock_media_fetched]
        )

        # Now that validation passed, start TTS warming
        # (won't waste resources on skipped products)
        if ctx.tts_warmer:
            tts_task_ids = await ctx.tts_warmer.warm_tts_models(ctx.config)
            ctx.preload_task_ids.extend(tts_task_ids)
            logger.debug("Started %d TTS model warming tasks", len(tts_task_ids))

        # Save info file for both debug and resumability
        save_visuals_info(
            scraped_images,
            scraped_videos,
            stock_media_fetched,
            ctx.run_paths,
            search_queries=[" ".join(q) for q in stock_queries_issued],
        )
        logger.info(
            "Saved gathered visuals info to %s",
            ctx.run_paths["gathered_visuals_file"].name,
        )


def _checklist_on(graphics: Any) -> bool:
    """Whether the checklist graphic is drawn, so its text is asked for."""
    return bool(graphics.enabled and graphics.checklist)


def _short_labels_on(video_settings: Any) -> bool:
    """Whether the step list asks for short labels: only for drawn screens."""
    visuals = getattr(video_settings, "step_visuals", None)
    return bool(visuals and visuals.enabled and visuals.short_labels)


async def _topic_step_list(ctx: PipelineContext) -> Any:
    """The sourced step list for a topic, when step lists are on (design 0017).

    None for a product, or with the switch off. A topic whose steps cannot be
    sourced, or that forks by device, is dropped with `TopicNotSourcedError`,
    which the orchestrator handles as a skip. The list is written beside the
    script, and a one-line summary goes into the state.
    """
    cfg = ctx.config.llm_settings.topic_scripts.step_list
    if not cfg.enabled or not getattr(ctx.product, "topic", None):
        return None
    from src.ai.step_list import build_step_list, drop_reason

    api_key = ctx.secrets.get(ctx.config.llm_settings.api_key_env_var, "")
    step_list = await build_step_list(
        ctx.product.title or "",
        ctx.product.description or "",
        api_key=api_key,
        settings=cfg,
        checklist=_checklist_on(ctx.config.video_settings.graphics),
        labels=_short_labels_on(ctx.config.video_settings),
    )
    record = Path(ctx.run_paths["script_file"]).with_name("step_list.json")
    if step_list is not None:
        from src.ai.step_list import is_explainer_title

        step_list.explainer = is_explainer_title(ctx.product.title)
        ensure_dirs_exist(record)
        record.write_text(step_list.to_json(), encoding="utf-8")
    reason = drop_reason(step_list, cfg.max_steps)
    if reason:
        raise TopicNotSourcedError(f"Topic '{ctx.product.title}' dropped: {reason}")
    assert step_list is not None  # drop_reason returned None
    # A string, not a dict: the state loader reads a dict as a step record.
    ctx.state["step_list"] = (
        f"steps={len(step_list.steps)} platform={step_list.platform or 'unknown'}"
    )
    logger.info("Step list: %d sourced step(s)", len(step_list.steps))
    return step_list


def _with_structure_rules(llm_settings: Any, structure: ScriptStructure) -> Any:
    """A copy of the settings whose script prompt carries the shape rules."""
    rules = prompt_rules(structure) if structure.enabled else ""
    if not rules:
        return llm_settings
    templates = llm_settings.script_templates.model_copy(
        update={"structure_rules": rules}
    )
    return llm_settings.model_copy(update={"script_templates": templates})


async def _label_structure(ctx: PipelineContext, structure: ScriptStructure) -> None:
    """Name the turn and payoff sentences and estimate when they start.

    Stored as JSON strings: the state loader reads a dict as a step record.
    A failed labelling call records the variant and no beats (REQ-CNT-189).
    """
    from aiohttp import ClientError

    from src.ai.script_generator import (
        ScriptGenerationError,
        _call_llm_api_with_retry,
    )

    variant = draw_variant(structure, ctx.product.asin or ctx.product.title or "")
    targets = targets_for(structure, variant)
    sentences = sentences_of(ctx.script or "")
    labels: dict[str, int | None] = {"turn": None, "payoff": None}
    settings = ctx.config.llm_settings.for_scripts()
    model = next(iter(settings.models), None)
    api_key = ctx.secrets.get(settings.api_key_env_var, "")
    if model and api_key and sentences:
        try:
            reply = await _call_llm_api_with_retry(
                label_prompt(sentences),
                model,
                settings,
                api_key,
                ctx.session,
                ctx.config.api_settings,
            )
            labels = parse_labels(reply, len(sentences))
        except (
            ScriptGenerationError,
            ClientError,
            TimeoutError,
            RuntimeError,
            ValueError,
            OSError,
        ) as e:
            logger.warning("Script beats not labelled: %s", e)
    estimated = estimate_starts(sentences, labels, structure.wpm)
    for miss in misses(estimated, targets):
        logger.warning("Script shape, estimated: %s", miss)
    position = turn_position(labels)
    by_sentence = sentence_misses(position, targets)
    for miss in by_sentence:
        logger.warning("Script shape: %s", miss)
    ctx.state["structure_variant"] = variant or ""
    ctx.state["structure"] = json.dumps(
        {
            "labels": labels,
            "estimated": estimated,
            "targets": targets.model_dump(),
            "turn_sentence": position,
            "sentence_misses": by_sentence,
            "wpm": structure.wpm,
            # The script the labels index; a later edit makes them stale.
            "script": script_digest(ctx.script),
        }
    )


def _verdict_beat(ctx: PipelineContext) -> tuple[Any, str] | None:
    """The series' verdict beat and the topic's label, when the beat is on."""
    series = series_for(ctx.config, ctx.product)
    label = getattr(ctx.product, "verdict", None)
    if series is None or not series.verdict_beat.enabled or not label:
        return None
    return series.verdict_beat, str(label)


async def _label_verdict(ctx: PipelineContext) -> None:
    """Name the sentence that states the verdict (REQ-VID-167).

    Stored as a JSON string with the script digest, so a later edit makes it
    stale; a failed call records no sentence and the card falls back to the
    label's spoken mention.
    """
    from aiohttp import ClientError

    from src.ai.script_generator import (
        ScriptGenerationError,
        _call_llm_api_with_retry,
    )

    beat = _verdict_beat(ctx)
    if beat is None:
        return
    sentences = sentences_of(ctx.script or "")
    settings = ctx.config.llm_settings.for_scripts()
    model = next(iter(settings.models), None)
    api_key = ctx.secrets.get(settings.api_key_env_var, "")
    index: int | None = None
    if model and api_key and sentences:
        try:
            reply = await _call_llm_api_with_retry(
                verdict_prompt(sentences, beat[1]),
                model,
                settings,
                api_key,
                ctx.session,
                ctx.config.api_settings,
            )
            index = parse_verdict(reply, len(sentences))
        except (
            ScriptGenerationError,
            ClientError,
            TimeoutError,
            RuntimeError,
            ValueError,
            OSError,
        ) as e:
            logger.warning("Verdict sentence not labelled: %s", e)
    ctx.state["verdict_label"] = json.dumps(
        {"index": index, "script": script_digest(ctx.script)}
    )


def _verdict_card(ctx: PipelineContext) -> VerdictCard | None:
    """The verdict stamp card and its time, or None with the skip logged.

    It starts on the named verdict sentence's first word, else on the
    label's first spoken mention after the opening line; word timings come
    from Whisper's transcript, which only the pycaps caption engine writes.
    """
    beat = _verdict_beat(ctx)
    if beat is None:
        return None
    settings, label = beat
    words = _word_timings(ctx) or []
    if not words:
        logger.info("Verdict card skipped: no word timings")
        return None
    raw = _recorded(ctx, "verdict_label")
    try:
        record = json.loads(raw) if raw else {}
    except ValueError:
        record = {}
    if not isinstance(record, dict):
        record = {}
    index = record.get("index")
    if record.get("script") != script_digest(ctx.script):
        index = None
    start = None
    if isinstance(index, int):
        start = measure_starts(sentences_of(ctx.script or ""), {"v": index}, words)["v"]
    if start is None:
        series = series_for(ctx.config, ctx.product)
        opening = opening_line(series, ctx.product) if series else ""
        start = mention_start(words, label, len(opening.split()))
    if start is None:
        logger.info("Verdict card skipped: no verdict sentence or spoken label")
        return None
    # Never under the hook overlay, which holds the opening seconds.
    hook = ctx.config.video_settings.hook_overlay
    if hook.enabled:
        start = max(start, hook.duration_sec)
    return VerdictCard(
        label=label, start=start, end=start + settings.duration_sec, beat=settings
    )


def _credit_line(ctx: PipelineContext) -> CreditLine | None:
    """The commenter credit while the claim is spoken (REQ-VID-168).

    Timed from the opening line's `{claim}` slot and Whisper's words, which
    only the pycaps caption engine writes; skipped and logged without either.
    """
    series = series_for(ctx.config, ctx.product)
    credit = getattr(ctx.product, "credit", None)
    if series is None or not series.credit_commenter or not credit:
        return None
    window = claim_window(
        series.opening_line,
        getattr(ctx.product, "claim", "") or "",
        _word_timings(ctx) or [],
    )
    if window is None:
        logger.info("Credit line skipped: no claim slot or word timings")
        return None
    settings = series.credit_line
    return CreditLine(
        text=settings.format.replace("{credit}", str(credit)),
        start=window[0],
        end=window[1],
        settings=settings,
    )


def _offer_running_bit(ctx: PipelineContext) -> RunningBit | None:
    """Pick the running bit the cap allows and offer it in the script prompt."""
    kind = content_kind(ctx.product)
    identity = ctx.config.narrator_identity.for_kind(kind)
    if not identity.running_bits:
        return None
    bit = select_running_bit(identity, Path(ctx.run_paths["run_root"]).parent, kind)
    # The identity pins the record, so this is the record's own config copy.
    ctx.config.llm_settings.script_templates.running_bit_hint = bit.hint if bit else ""
    if bit:
        logger.info("Offering running bit '%s'", bit.id)
    return bit


def _plan_digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


async def _write_delivery_plan(ctx: PipelineContext) -> DeliveryPlan | None:
    """Write a delivery plan beside the script (REQ-CNT-179): one model call,
    retried `retry_on_invalid` times on a plan that fails its check, else none.

    Its digest goes in state and in `delivery_plan.json.digest`, so a hand
    edit is told from the generated plan.
    """
    from aiohttp import ClientError

    from src.ai.script_generator import (
        ScriptGenerationError,
        _call_llm_api_with_retry,
    )

    settings = ctx.config.tts_config.performed_delivery
    script = ctx.script or ""
    sentences = sentences_of(script)
    llm = ctx.config.llm_settings.for_scripts()
    model = next(iter(llm.models), None)
    api_key = ctx.secrets.get(llm.api_key_env_var, "")
    if not (model and api_key and sentences):
        return None
    path = Path(ctx.run_paths["script_file"]).with_name(PLAN_FILE)
    # An earlier plan must not outlive a failed write: the voice step would
    # take it for a hand-written one.
    digest_file = path.with_name(PLAN_FILE + ".digest")
    path.unlink(missing_ok=True)
    digest_file.unlink(missing_ok=True)
    profile = TTSManager(
        ctx.config.tts_config,
        ctx.secrets,
        product_id=ctx.product.asin,
        voice_profile_override=ctx.cli_overrides.get("voice_profile"),
    ).voice_profile()
    prompt = plan_prompt(
        sentences,
        sorted(settings.allowed_tags()),
        settings.max_events,
        settings.placement_rules,
        base_style=profile.base_style if profile else "",
    )
    for attempt in range(settings.retry_on_invalid + 1):
        try:
            reply = await _call_llm_api_with_retry(
                prompt, model, llm, api_key, ctx.session, ctx.config.api_settings
            )
        except (
            ScriptGenerationError,
            ClientError,
            TimeoutError,
            RuntimeError,
            ValueError,
            OSError,
        ) as e:
            logger.warning("Delivery plan not written: %s", e)
            return None
        plan = parse_plan(reply, sentences)
        if plan and settings.placement_rules:
            dropped = trim_edge_events(plan, sentences)
            if dropped:
                logger.info(
                    "Dropped %d delivery event(s) at the script's edges", dropped
                )
        failures = (
            validate_plan(
                plan,
                script,
                sentences,
                settings.allowed_tags(),
                settings.max_events,
                settings.placement_rules,
            )
            if plan
            else ["the reply holds no plan"]
        )
        if plan and not failures:
            text = plan.model_dump_json(indent=1)
            path.write_text(text, encoding="utf-8")
            digest = _plan_digest(text)
            # Beside the plan too: a run that fails later never saves its
            # state, and the next run must still know the plan was generated.
            digest_file.write_text(digest, encoding="utf-8")
            ctx.state["delivery_plan"] = digest
            # Also in the script step's entry, which a truncating resume keeps:
            # a plan written at the voice step is not recorded with that step.
            entry = ctx.state.get(STEP_GENERATE_SCRIPT)
            if isinstance(entry, dict):
                entry["delivery_plan"] = digest
            logger.info(
                "Delivery plan written: %d segments, %d events",
                len(plan.segments),
                sum(len(s.events) for s in plan.segments),
            )
            return plan
        logger.warning(
            "Delivery plan attempt %d rejected: %s", attempt + 1, "; ".join(failures)
        )
    logger.warning("No delivery plan: the voice uses the profile's single style")
    return None


async def _delivery_plan_for_voice(ctx: PipelineContext) -> DeliveryPlan | None:
    """The plan to voice, checked against the script before TTS (REQ-CNT-180).

    A generated plan that fails is regenerated, then dropped; a hand-written or
    edited plan that fails stops the render, naming the failed check.
    """
    settings = ctx.config.tts_config.performed_delivery
    if not settings.enabled:
        return None
    path = Path(ctx.run_paths["script_file"]).with_name(PLAN_FILE)
    script = ctx.script or ""
    if not path.exists():
        return await _write_delivery_plan(ctx)
    text = path.read_text(encoding="utf-8")
    # Read through the script step's entry too: a truncating resume keeps
    # only step entries.
    digest = _plan_digest(text)
    digest_file = path.with_name(PLAN_FILE + ".digest")
    generated = _recorded(ctx, "delivery_plan") == digest or (
        digest_file.exists() and digest_file.read_text(encoding="utf-8") == digest
    )
    try:
        plan = DeliveryPlan.model_validate_json(text)
        failures = validate_plan(
            plan,
            script,
            sentences_of(script),
            settings.allowed_tags(),
            settings.max_events,
            settings.placement_rules,
        )
    except ValueError as e:
        plan, failures = None, [f"the file is not a delivery plan ({e})"]
    if plan and not failures:
        return plan
    if not generated:
        raise PipelineError(
            f"Delivery plan {path.name} rejected: {'; '.join(failures)}"
        )
    logger.warning(
        "Delivery plan rejected (%s); writing a new one", "; ".join(failures)
    )
    path.unlink(missing_ok=True)
    return await _write_delivery_plan(ctx)


def _word_check_transcriber(ctx: PipelineContext) -> Transcriber | None:
    """Whisper for the performed take's word check (REQ-CNT-197), or None."""
    settings = ctx.config.tts_config.performed_delivery
    if not (settings.enabled and settings.word_check):
        return None
    whisper_settings = ctx.config.whisper_settings

    async def transcribe(path: Path) -> list[dict[str, Any]]:
        # Local: the module pulls Whisper and torch (see the imports above).
        from src.video.stt_functions import transcribe_words

        return await transcribe_words(path, whisper_settings)

    return transcribe


async def step_generate_script(ctx: PipelineContext):
    async with ctx.performance.measure_step(
        "generate_script",
        product_title_length=len(ctx.product.title or ""),
        # The model the script call tries first, which `script_model` sets.
        llm_model=next(iter(ctx.config.llm_settings.for_scripts().models), "unknown"),
        target_audience=ctx.config.llm_settings.target_audience,
    ):
        logger.info("Executing step: GENERATE_SCRIPT")

        pillar = ctx.state.get("pillar") or getattr(ctx.product, "pillar", None)
        _assign_series_episode(ctx)
        # A backstop for a step invoked outside the orchestrator. The
        # authoritative resolution is in `orchestration.py`, right after the
        # state load, because that runs on every run -- including a resume
        # that truncated the state and then skips this step.
        if pillar:
            ctx.state["pillar"] = pillar

        # Check if script already exists from previous run
        script_file = ctx.run_paths["script_file"]
        if script_file.exists():
            logger.info("Loading existing script from previous run")
            ctx.script = script_file.read_text(encoding="utf-8")
            logger.info(
                "Loaded existing script from %s (%s characters)",
                script_file.name,
                len(ctx.script or ""),
            )
            supplied = _supplied_script(ctx.product)
            if supplied and supplied != (ctx.script or "").strip():
                # A hand edit of script.txt wins, but a changed supplied
                # script must not be dropped without a word.
                logger.warning(
                    "The supplied script differs from the existing %s, which "
                    "is voiced; delete it to voice the supplied text",
                    script_file.name,
                )
        elif _supplied_script(ctx.product):
            await _use_supplied_script(ctx, pillar)
        else:
            step_list = await _topic_step_list(ctx)
            written_by: dict[str, str] = {}
            bit = _offer_running_bit(ctx)
            structure = ctx.config.script_structure.for_kind(content_kind(ctx.product))
            llm_settings = _with_structure_rules(ctx.config.llm_settings, structure)
            try:
                script_text, template_name, cta_line = await generate_ai_script(
                    ctx.product,
                    llm_settings,
                    ctx.secrets,
                    ctx.session,
                    {
                        "script": ctx.run_paths["script_file"],
                        "formatted_prompt": ctx.run_paths["script_prompt"],
                    },
                    ctx.debug_mode,
                    ctx.config.api_settings,
                    product_id=ctx.product.asin,
                    pillar=pillar,
                    step_list=step_list,
                    target_length=_target_length(ctx),
                    written_by=written_by,
                )
            except (RuntimeError, ValueError, OSError) as e:
                raise PipelineError(f"Script generation failed: {e}") from e

            if not script_text:
                raise PipelineError("Script generation failed to produce text.")
            # The same deterministic draw the prompt used. The sign-off sits
            # where the first-comment extractor looks for the closing beat,
            # so the extractor has to be told what to strip.
            signature = select_signature(
                ctx.config.llm_settings.script_templates.signature,
                ctx.product.asin,
                is_topic=bool(getattr(ctx.product, "topic", None)),
                template=template_name,
            )
            pinned_signoff = ctx.config.llm_settings.script_templates.signature.pools(
                bool(getattr(ctx.product, "topic", None))
            ).pinned_signoff
            ctx.script = place_signoff(
                sanitize_script(script_text),
                signature.signoff,
                cta_line,
                insert=bool(pinned_signoff),
            )
            series = series_for(ctx.config, ctx.product)
            if series is not None:
                # The series' opening line, word for word (REQ-CNT-194).
                ctx.script = place_opening(
                    ctx.script, opening_line(series, ctx.product)
                )
            ensure_dirs_exist(ctx.run_paths["script_file"].parent)
            ctx.run_paths["script_file"].write_text(ctx.script, encoding="utf-8")
            used = used_bit(ctx.script, bit)
            if used:
                # A top-level string, recorded in the render-choices row so the
                # cap can count it, and mirrored into the step entry like `cta`
                # so a truncating resume keeps it (REQ-CNT-188).
                ctx.state["running_bit"] = used
            if template_name:
                ctx.state["script_template"] = template_name
            if written_by.get("model"):
                # A top-level string, mirrored into the step entry like `cta`:
                # which model wrote the script, so a fallback shows (REQ-CNT-162).
                ctx.state["script_model"] = written_by["model"]
            if cta_line:
                # A top-level string, beside `script_template`: the state
                # loader tells step entries from scalars by isinstance.
                # Mirrored into the step entry by `_update_state_after_step`,
                # so a truncating resume does not drop it. Persisted so the
                # analytics layer can segment by closing line; nothing reads
                # it yet.
                ctx.state["cta"] = cta_line
            if signature.signoff:
                ctx.state["signoff"] = signature.signoff
            for element, value in (
                ("opener", signature.opener),
                ("transition", signature.transition),
                ("signoff", signature.signoff),
            ):
                if value:
                    logger.info(
                        "Signature %s %r %s in the script",
                        element,
                        value,
                        "is" if signature_in_script(value, ctx.script) else "is NOT",
                    )
            logger.info(
                "Script generated (template=%s) and saved to %s",
                template_name,
                ctx.run_paths["script_file"].name,
            )
            await _ensure_fact_checked(ctx, pillar)
            _reapply_opening(ctx)
            await _after_script_written(ctx, structure)

        _check_sourced_numbers(ctx)
        await _ensure_hook_headline(ctx, pillar)


def _check_sourced_numbers(ctx: PipelineContext) -> None:
    """Look up every number in the script in the topic's sources (REQ-CNT-204).

    Runs on every path to a script, a loaded one included, so a run stopped
    here stops again until the script or its sources change.
    """
    sources = getattr(ctx.product, "sources", None)
    if not sources or not ctx.script:
        return
    missing = unsourced_numbers(ctx.script, sources)
    if not missing:
        logger.info("Every number in the script is in the topic's sources")
        return
    listed = ", ".join(repr(text) for text in missing)
    if ctx.config.topic_sources.unsourced_numbers == "stop":
        raise PipelineError(f"Number(s) in the script no source gives: {listed}")
    logger.warning("Number(s) in the script no source gives: %s", listed)


async def _after_script_written(ctx: PipelineContext, structure: Any) -> None:
    """Label, plan and compare a script the step just wrote or took as given.

    After the fact check, which can drop or rewrite sentences, so the labels
    index the script that is voiced (REQ-CNT-189).
    """
    if structure.enabled:
        await _label_structure(ctx, structure)
    await _label_verdict(ctx)
    if ctx.config.tts_config.performed_delivery.enabled:
        await _write_delivery_plan(ctx)
    # Variety check (REQ-PUB-083): warn when the new script repeats
    # a recent one. A reused script was checked when it was written.
    warn_if_similar(
        Path(ctx.run_paths["run_root"]).parent,
        ctx.product.asin or "",
        ctx.script or "",
    )


def _supplied_script(product: Any) -> str:
    """The topic's supplied script, or "" when the producer writes one."""
    text = getattr(product, "supplied_script", None)
    return text.strip() if isinstance(text, str) else ""


async def _use_supplied_script(ctx: PipelineContext, pillar: str | None) -> None:
    """Voice a topic's supplied script word for word (REQ-VID-172, REQ-CNT-203).

    No script model is called and nothing is placed into the text: no
    sign-off, no series opening. The lint and the fact check report; neither
    revises, and the fact check stops the run only when
    `supplied_script_action` is "stop".
    """
    from src.ai.script_lint import lint_script

    ctx.script = _supplied_script(ctx.product)
    ctx.state["script_source"] = "supplied"
    logger.info("Using the supplied script (%s characters)", len(ctx.script))

    lint = ctx.config.llm_settings.script_validation.lint
    if lint.enabled:
        failure = lint_script(ctx.script, lint, exempt=ctx.product.title or "")
        if failure:
            logger.warning("Supplied script lint (reported only): %s", failure)

    flagged = await _ensure_fact_checked(ctx, pillar, revise=False)
    action = ctx.config.llm_settings.script_fact_check.supplied_script_action
    record = ctx.run_paths["script_fact_check"].name
    for claim in flagged:
        if claim.get("grade") == OVERSTATED:
            logger.warning(
                "Overstated in the supplied script: %r; the source supports: %r",
                claim.get("claim"),
                claim.get("fix"),
            )
    stopping = [c for c in flagged if stops_a_supplied_script(c.get("grade", ""))]
    if stopping and action == "stop":
        raise PipelineError(
            f"The fact check found {len(stopping)} unsupported or wrong "
            f"claim(s) in the supplied script; see {record}"
        )
    if flagged:
        logger.warning(
            "The fact check flagged %s claim(s) in the supplied script, "
            "voiced as given; see %s",
            len(flagged),
            record,
        )
    # Written only once the check let it through: a script.txt left by a
    # stopped run would be loaded, unchecked, by the next run of the topic.
    ensure_dirs_exist(ctx.run_paths["script_file"].parent)
    ctx.run_paths["script_file"].write_text(ctx.script, encoding="utf-8")
    structure = ctx.config.script_structure.for_kind(content_kind(ctx.product))
    await _after_script_written(ctx, structure)


async def _ensure_fact_checked(
    ctx: PipelineContext, pillar: str | None, *, revise: bool = True
) -> list[dict[str, Any]]:
    """Check the script's falsifiable claims and repair what is wrong.

    Returns the flagged claims as recorded (none when the check did not run).

    Runs after the script is on disk, so a crash mid-revision leaves the
    original rather than nothing, and inside the generation branch, so a
    resume over an existing script pays nothing. Before the hook headline, so
    the headline is derived from the text that ships.

    Never raises and never empties the script: a wrong sentence costs one
    sentence, a lost render costs the whole video and every paid step before
    it. The record is written whatever happened, including a clean verdict,
    so "ran and found nothing" stays distinguishable from "never ran" when the
    flag rate is re-measured from real runs.
    """
    cfg = ctx.config.llm_settings.script_fact_check
    if not cfg.enabled or not ctx.script:
        return []

    is_topic = bool(getattr(ctx.product, "topic", None))
    if not is_topic and not cfg.products:
        logger.debug("Fact check skipped: product render, product arm disabled")
        return []

    script_cfg = ctx.config.llm_settings.script_templates
    subject = (
        getattr(ctx.product, "topic", None) or getattr(ctx.product, "title", "") or ""
    )
    outcome = await fact_check_and_revise(
        ctx.script,
        subject,
        ctx.product,
        ctx.config.llm_settings,
        ctx.secrets,
        ctx.session,
        ctx.config.api_settings,
        narrator_profile=script_cfg.narrator_for(is_topic, _target_length(ctx)),
        pillar=pillar,
        pillar_preambles=script_cfg.preambles_for(is_topic),
        debug_mode=ctx.debug_mode,
        revise=revise,
    )

    if outcome.script != ctx.script:
        ctx.script = outcome.script
        ctx.run_paths["script_file"].write_text(outcome.script, encoding="utf-8")

    # A string, not a dict: the state loader tells step entries from scalars by
    # isinstance(info, dict), and a dict here is read as a step record.
    ctx.state["script_fact_check"] = (
        f"flagged={len(outcome.record.get('flagged', []))} "
        f"revised={int(bool(outcome.record['revision']['accepted']))}"
    )
    try:
        record_path = ctx.run_paths["script_fact_check"]
        ensure_dirs_exist(record_path.parent)
        record_path.write_text(
            json.dumps(outcome.record, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    except (OSError, TypeError, ValueError) as e:
        logger.warning("Could not write the fact-check record: %s", e)
    return list(outcome.record.get("flagged", []))


def script_digest(script: str | None) -> str:
    """A short digest of the script text a hook headline was derived from."""
    return hashlib.sha256((script or "").encode("utf-8")).hexdigest()[:16]


def _recorded(ctx: PipelineContext, key: str) -> Any:
    value = ctx.state.get(key)
    if not value:
        entry = ctx.state.get(STEP_GENERATE_SCRIPT)
        value = entry.get(key) if isinstance(entry, dict) else None
    return value


def _hook_headline(ctx: PipelineContext) -> str | None:
    """The authored hook headline, from the state or the script step's entry.

    A truncating resume keeps only step entries, so the top-level key is gone
    on a run that starts after the script step. A headline recorded for other
    script text (the operator edited the script before resuming, REQ-VID-165)
    is none: it would show a hook for a script that is no longer voiced. A
    headline recorded before the digest existed is kept, and so is any headline
    when the run hasn't loaded the script (a `--step` that doesn't need it).
    """
    headline = _recorded(ctx, "hook_headline")
    if not (isinstance(headline, str) and headline):
        return None
    digest = _recorded(ctx, "hook_headline_script")
    script = getattr(ctx, "script", None)
    stale = isinstance(script, str) and digest != script_digest(script)
    if isinstance(digest, str) and stale:
        return None
    return headline


async def refresh_stale_hook_headline(ctx: PipelineContext) -> None:
    """Re-derive the hook headline when the script changed after it was made.

    The script step is skipped on a resume, so its own headline check never
    runs; this is the same check for that path (REQ-VID-165).
    """
    if _recorded(ctx, "hook_headline") and _hook_headline(ctx) is None:
        logger.info("Script edited since its hook headline; deriving a new one")
        for key in ("hook_headline", "hook_headline_script"):
            ctx.state.pop(key, None)
            entry = ctx.state.get(STEP_GENERATE_SCRIPT)
            if isinstance(entry, dict):
                entry.pop(key, None)
        pillar = ctx.state.get("pillar") or getattr(ctx.product, "pillar", None)
        await _ensure_hook_headline(ctx, pillar)
        # The skipped step won't mirror these, and its entry is the copy a
        # truncating resume keeps.
        entry = ctx.state.get(STEP_GENERATE_SCRIPT)
        if isinstance(entry, dict):
            for key in ("hook_headline", "hook_headline_script"):
                if ctx.state.get(key):
                    entry[key] = ctx.state[key]


async def _ensure_hook_headline(ctx: PipelineContext, pillar: str | None) -> None:
    """Generate the authored hook headline if the run doesn't already have one.

    A short designed line for the burned-in hook overlay, distinct from the
    spoken first sentence the captions already transcribe (roadmap 1.9).

    Runs on the resume path too, not only when the script is freshly generated.
    ``hook_headline`` is a top-level ``ctx.state`` key, and the partial-state
    loader keeps only per-step entries, so a truncated state file drops it; a
    product scripted before this feature existed never had one. In both cases
    the headline has to be re-derived here, otherwise the assembler silently
    falls back to the script's first sentence and the hook duplicates the
    captions underneath it, which is the defect the headline exists to remove.

    Best-effort: an empty result leaves the fallback in place. Skipped entirely
    when the overlay is off, so a disabled overlay costs no LLM round-trip.
    """
    recorded = _hook_headline(ctx)
    if recorded:
        ctx.state["hook_headline"] = recorded
        return
    if not ctx.config.video_settings.hook_overlay.enabled:
        logger.debug("Hook headline skipped: hook overlay disabled")
        return

    script_cfg = ctx.config.llm_settings.script_templates
    headline = await generate_hook_headline(
        ctx.product,
        ctx.config.llm_settings,
        ctx.secrets,
        ctx.session,
        ctx.config.api_settings,
        ctx.debug_mode,
        video_script=ctx.script,
        narrator_profile=script_cfg.narrator_for(
            bool(getattr(ctx.product, "topic", None)), _target_length(ctx)
        ),
        pillar=pillar,
        # The map has to follow the family the narrator already follows. The
        # product preamble says "the product fixes a specific annoyance",
        # which lands three lines above the topic prompt's own rule forbidding
        # a product the script does not cover -- a prompt arguing with itself,
        # at the one prompt whose measured failure motivated the topic variant.
        pillar_preambles=script_cfg.preambles_for(
            bool(getattr(ctx.product, "topic", None))
        ),
        max_words=ctx.config.video_settings.hook_overlay.max_words,
    )
    if headline:
        ctx.state["hook_headline"] = headline
        ctx.state["hook_headline_script"] = script_digest(ctx.script)
        logger.info("Authored hook headline: %s", headline)
    else:
        logger.info("No authored hook headline; hook falls back to script sentence")


def _extract_hashtags_from_title(title: str, disclose: bool = True) -> list[str]:
    """Extract hashtags from product title keywords.

    Args:
    ----
        title: Product title to extract hashtags from.
        disclose: Whether to append the `ad` disclosure hashtag. Defaults to
            True; only a record that positively shows there is nothing to
            disclose should pass False.

    Returns:
    -------
        List of hashtag strings (without # prefix); includes 'ad' unless
        `disclose` is False.

    """
    title_words = (title or "").split()
    hashtags = []
    for word in title_words:
        clean = "".join(c for c in word if c.isalnum())
        # Skip if: too short, all digits, common word, or looks like a year
        if (
            len(clean) < 4
            or clean.isdigit()
            or clean.lower() in HASHTAG_SKIP_WORDS
            or (len(clean) == 4 and clean.isdigit())  # Years like 2026
        ):
            continue
        hashtags.append(clean.capitalize())
        if len(hashtags) >= 3:
            break
    # `#ad` unless the record positively shows there is nothing to disclose.
    # Defaults to including it: a missing disclosure misstates a material
    # connection, which is the compliance failure; a needless one merely
    # asserts a connection that does not exist.
    if disclose:
        hashtags.append("ad")
    return hashtags


def _check_existing_metadata(ctx: PipelineContext) -> bool:
    """Check for and load existing metadata from previous run.

    Args:
    ----
        ctx: Pipeline context to populate with loaded description.

    Returns:
    -------
        True if existing metadata was found and loaded, False otherwise.

    """
    description_file = ctx.run_paths["description_file"]
    product_root = ctx.run_paths["run_root"]
    unified_metadata_path = product_root / "metadata.json"
    platform_metadata_exists = any(
        (product_root / f"metadata_{platform}.json").exists()
        for platform in SUPPORTED_PLATFORMS
    )

    # Load from unified metadata.json first
    if unified_metadata_path.exists():
        logger.info("Loading existing unified metadata from previous run")
        meta = json.loads(unified_metadata_path.read_text(encoding="utf-8"))
        ctx.description = meta.get("description", "")
        # A file written before this key existed makes the publisher disclose
        # while the overlay, which reads the record, does not. Backfill rather
        # than return as-is: a re-render without `--clean` would otherwise ship
        # a caption and a frame that disagree.
        rewrite = False
        if "carries_affiliate_content" not in meta:
            meta["carries_affiliate_content"] = carries_affiliate_content(ctx.product)
            rewrite = True
            logger.info(
                "Backfilled disclosure decision into existing metadata.json: %s",
                meta["carries_affiliate_content"],
            )
        # The token too: a run after a change of language would otherwise draw
        # the new text on the frame over a caption in the old one.
        disclosure = ctx.config.disclosure_text()
        if meta.get("disclosure") != disclosure:
            meta["disclosure"] = disclosure
            rewrite = True
            logger.info("Refreshed the recorded disclosure token: %s", disclosure)
        if rewrite:
            unified_metadata_path.write_text(
                json.dumps(meta, indent=2), encoding="utf-8"
            )
        logger.info(
            "Loaded existing description from metadata.json (%d characters)",
            len(ctx.description or ""),
        )
        return True

    # Fallback to platform-specific metadata or description.txt
    if platform_metadata_exists or description_file.exists():
        logger.info("Loading existing description/metadata from previous run")
        # The publisher falls back to these files when `metadata.json` is
        # absent, so their recorded token is refreshed the same way.
        disclosure = ctx.config.disclosure_text()
        for platform in SUPPORTED_PLATFORMS:
            path = product_root / f"metadata_{platform}.json"
            if not path.exists():
                continue
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as e:
                # The publisher refuses an unreadable file anyway; the render
                # must not fail on a record it does not otherwise need.
                logger.warning("Could not refresh %s: %s", path.name, e)
                continue
            if not isinstance(record, dict):
                continue
            if record.get("disclosure") != disclosure:
                record["disclosure"] = disclosure
                path.write_text(
                    json.dumps(record, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
                logger.info(
                    "Refreshed the recorded disclosure token in %s: %s",
                    path.name,
                    disclosure,
                )
        if description_file.exists():
            ctx.description = description_file.read_text(encoding="utf-8")
            logger.info(
                "Loaded existing description from %s (%d characters)",
                description_file.name,
                len(ctx.description or ""),
            )
        return True

    return False


async def _generate_optimized_metadata(ctx: PipelineContext) -> bool:
    """Generate platform-specific optimized metadata.

    Args:
    ----
        ctx: Pipeline context with product and configuration.

    Returns:
    -------
        True if generation succeeded, False to fall back to unified mode.

    """
    try:
        from src.ai.platform_metadata import (
            PlatformMetadataFactory,
            save_metadata_to_file,
        )
        from src.ai.platform_metadata.text_formatter import (
            format_upload_instructions,
        )

        # Extract platform settings from config
        pm_config = ctx.config.description_settings.platform_metadata
        if pm_config is None:
            logger.warning("Platform metadata is None, using unified mode")
            return False
        if not pm_config.enabled:
            logger.info("platform_metadata.enabled is false, using unified mode")
            return False
        logger.info(
            "Platform metadata generation enabled, using PlatformMetadataFactory"
        )

        platform_settings: dict[str, dict] = {
            name: block.model_dump()
            for name, block in (
                ("youtube", pm_config.youtube),
                ("tiktok", pm_config.tiktok),
                ("instagram", pm_config.instagram),
            )
            if block is not None and block.enabled
        }

        if not platform_settings:
            logger.warning(
                "Platform metadata enabled but no platform "
                "configurations found, falling back to unified mode"
            )
            return False

        # Prepare intermediate paths for metadata files
        product_root = ctx.run_paths["run_root"]
        text_dir = ctx.run_paths["description_file"].parent
        intermediate_paths = {
            "description": text_dir / "description.txt",
            # Script path lets caption prompts mirror the closing
            # engagement-bait line into the platform caption (Phase 1.5).
            # Caption templates without the {VIDEO_SCRIPT} placeholder ignore it.
            "script": ctx.run_paths["script_file"],
            "metadata_youtube": product_root / "metadata_youtube.json",
            "metadata_tiktok": product_root / "metadata_tiktok.json",
            "metadata_instagram": product_root / "metadata_instagram.json",
        }

        # Resolve pillar from CLI override or product data
        active_pillar = ctx.state.get("pillar") or getattr(ctx.product, "pillar", None)
        script_cfg = ctx.config.llm_settings.script_templates

        # Generate metadata for all platforms in parallel
        metadata_results = await PlatformMetadataFactory.generate_multi_platform(
            product=ctx.product,
            settings=ctx.config.llm_settings,
            secrets=ctx.secrets,
            session=ctx.session,
            platform_settings=platform_settings,
            intermediate_paths=intermediate_paths,
            debug_mode=ctx.debug_mode,
            api_settings=ctx.config.api_settings,
            narrator_profile=script_cfg.narrator_for(
                bool(getattr(ctx.product, "topic", None)), _target_length(ctx)
            ),
            pillar=active_pillar,
            # Same family as the narrator above: the requirements doc pins
            # that captions receive the same profile and preamble the script
            # does, so splitting them here would break that contract.
            pillar_preambles=script_cfg.preambles_for(
                bool(getattr(ctx.product, "topic", None))
            ),
        )

        # Save metadata to individual platform files
        saved_count = 0
        pre = _series_prefix(ctx)
        saved: dict[str, Any] = {}
        for platform, metadata in metadata_results.items():
            if metadata:
                # A series episode's prefix leads the title and the caption
                # (REQ-CNT-194).
                if pre:
                    metadata = dataclasses.replace(
                        metadata,
                        title=with_prefix(metadata.title, pre),
                        description=with_prefix(metadata.description, pre) or "",
                    )
                metadata_file = product_root / f"metadata_{platform}.json"
                save_metadata_to_file(
                    metadata,
                    metadata_file,
                    disclose=carries_affiliate_content(ctx.product),
                    disclosure=ctx.config.disclosure_text(),
                )
                logger.info("Saved %s metadata to %s", platform, metadata_file.name)
                saved[platform] = metadata
                saved_count += 1

        if saved_count == 0:
            logger.warning(
                "All platform metadata generation failed, "
                "falling back to unified mode"
            )
            return False

        logger.info(
            "Platform metadata generation complete (%d/%d platforms succeeded)",
            saved_count,
            len(metadata_results),
        )

        # Generate upload instructions (non-critical)
        try:
            instructions_text = format_upload_instructions(
                # The saved copies, which carry a series prefix.
                metadata_results=saved,
                product_id=ctx.product.asin or "unknown",
                video_filename=Path(ctx.run_paths["final_video_output"]).name,
                product_name=ctx.product.title or "Product",
                product_url=ctx.product.url,
            )
            instructions_file = text_dir / "UPLOAD_INSTRUCTIONS.txt"
            instructions_file.write_text(instructions_text, encoding="utf-8")
            logger.info("Generated upload instructions: %s", instructions_file.name)
        except (RuntimeError, ValueError, OSError) as e:
            logger.warning("Failed to generate upload instructions: %s", e)

        # Set ctx.description for backward compatibility
        for platform in SUPPORTED_PLATFORMS:
            metadata = metadata_results.get(platform)
            if metadata is not None:
                ctx.description = metadata.description
                logger.debug("Using %s description for ctx.description", platform)
                break

        return True

    except (RuntimeError, ValueError, OSError) as e:
        logger.warning(
            "Platform metadata generation failed: %s, "
            "falling back to unified description mode",
            e,
            exc_info=ctx.debug_mode,
        )
        return False


def _reapply_opening(ctx: PipelineContext) -> None:
    """Put a series opening line back if the fact check dropped or rewrote it.

    The line states the claim the episode tests, so for a false claim it is
    exactly the sentence a fact check flags (REQ-CNT-194).
    """
    series = series_for(ctx.config, ctx.product)
    if series is None or not ctx.script:
        return
    placed = place_opening(ctx.script, opening_line(series, ctx.product))
    if placed != ctx.script:
        logger.info("Put the series opening line back after the fact check")
        ctx.script = placed
        ctx.run_paths["script_file"].write_text(placed, encoding="utf-8")


def _assign_series_episode(ctx: PipelineContext) -> None:
    """Number a series episode from its claim queue before the script and
    description steps read it (REQ-CNT-195). Stored as a string: the state
    loader reads a dict as a step record.
    """
    series = series_for(ctx.config, ctx.product)
    if series is None or _recorded(ctx, "series_episode"):
        return
    episode = assign_episode(series, ctx.product)
    if episode is not None:
        ctx.state["series_episode"] = str(episode)


def _series_prefix(ctx: PipelineContext) -> str:
    """The series prefix for this record, or empty for a non-series record."""
    series = series_for(ctx.config, ctx.product)
    if series is None:
        return ""
    episode = _recorded(ctx, "series_episode")
    return prefix(series, int(episode) if episode else None)


def _unified_title(ctx: PipelineContext) -> str | None:
    """The listing title, or with `short_product_titles` a short written one.

    A topic's title is already the short search it answers.
    """
    settings = ctx.config.description_settings
    if not settings.short_product_titles or getattr(ctx.product, "topic", None):
        return ctx.product.title
    from src.video.product_title import short_title
    from src.video.search_phrase import search_phrase

    platforms = settings.platform_metadata
    max_len = platforms.youtube.title_length_max if platforms else 60
    # The search phrase, not the raw keyword: an id-scraped product's keyword
    # is its id, which would open the title (#748).
    return short_title(
        ctx.product.title or "",
        search_phrase(ctx.product),
        _hook_headline(ctx),
        max_len,
    )


async def _generate_unified_metadata(ctx: PipelineContext) -> None:
    """Generate unified metadata for all platforms.

    Args:
    ----
        ctx: Pipeline context with product and configuration.

    Raises:
    ------
        PipelineError: If description generation fails.

    """
    logger.info("Using unified description generation mode")

    try:
        description_text = await generate_ai_description(
            ctx.product,
            ctx.config.llm_settings,
            ctx.secrets,
            ctx.session,
            {"description": ctx.run_paths["description_file"]},
            ctx.debug_mode,
            ctx.config.api_settings,
        )
    except (RuntimeError, ValueError, OSError) as e:
        raise PipelineError(f"Description generation failed: {e}") from e

    if not description_text:
        raise PipelineError("Description generation failed to produce text.")

    # Strip any hashtags from description (LLM may still include them)
    description_clean = re.sub(r"\s*#\w+", "", description_text).strip()
    ctx.description = description_clean

    # Generate hashtags from product title
    disclose = carries_affiliate_content(ctx.product)
    hashtags = _extract_hashtags_from_title(ctx.product.title or "", disclose=disclose)

    # Generate unified metadata file
    product_root = ctx.run_paths["run_root"]
    pre = _series_prefix(ctx)
    ctx.description = with_prefix(ctx.description, pre)
    metadata_dict = {
        "title": with_prefix(_unified_title(ctx), pre),
        "description": ctx.description,
        "hashtags": hashtags,
        "keywords": [],
        "product_id": ctx.product.asin or "unknown",
        "generated_at": datetime.now(UTC).isoformat(),
        "mode": "unified",
        # Recorded rather than re-derived by the publisher. Both would have to
        # agree about what counts as affiliate content, and a caption that
        # discloses while the frame does not, or the reverse, is worse than
        # either choice made consistently.
        "carries_affiliate_content": disclose,
        # The caption token, from the same setting as the on-frame text.
        "disclosure": ctx.config.disclosure_text(),
    }

    metadata_file = product_root / "metadata.json"
    with metadata_file.open("w", encoding="utf-8") as f:
        json.dump(metadata_dict, f, indent=2, ensure_ascii=False)

    logger.info("Saved unified metadata to %s", metadata_file.name)


async def step_generate_description(ctx: PipelineContext):
    """Generate AI-powered video description for social media platforms."""
    if not ctx.config.description_settings.enabled:
        logger.info("Description generation is disabled, skipping step")
        return

    async with ctx.performance.measure_step(
        "generate_description",
        product_title_length=len(ctx.product.title or ""),
        target_platforms=",".join(ctx.config.description_settings.target_platforms),
    ):
        logger.info("Executing step: GENERATE_DESCRIPTION")

        # Check for existing metadata from previous run
        if not _check_existing_metadata(ctx):
            # Try optimized (platform-specific) mode first
            use_optimized = ctx.config.description_settings.metadata_mode == "optimized"
            if not (use_optimized and await _generate_optimized_metadata(ctx)):
                # Fall back to unified mode
                await _generate_unified_metadata(ctx)

        # The music step runs in parallel with this one and may finish first,
        # so both stamp from the run's music record whenever it exists.
        music_file = Path(ctx.run_paths["music_info_file"])
        if music_file.exists():
            try:
                music = json.loads(music_file.read_text(encoding="utf-8"))
            except (OSError, ValueError) as e:
                logger.warning("Music record unreadable, credit not set: %s", e)
            else:
                _stamp_music_credit(ctx, music if isinstance(music, dict) else None)
        # The topic's sources close the description (REQ-CNT-206).
        sources = getattr(ctx.product, "sources", None) or []
        line = (
            sources_line(sources)
            if sources and ctx.config.description_settings.sources_line
            else ""
        )
        _stamp_metadata(ctx, "sources_line", line)
        if line:
            logger.info("Description sources line: %s", line)


async def step_create_voiceover(ctx: PipelineContext):
    async with ctx.performance.measure_step(
        "create_voiceover",
        script_length=len(ctx.script or ""),
        tts_provider=(
            ctx.config.tts_config.provider_order[0]
            if ctx.config.tts_config.provider_order
            else "unknown"
        ),
    ):
        logger.info("Executing step: CREATE_VOICEOVER")

        # Check if voiceover already exists from previous run
        vo_file = ctx.run_paths["voiceover_file"]
        duration_file = ctx.run_paths["voiceover_duration_file"]
        if vo_file.exists() and duration_file.exists():
            logger.info("Loading existing voiceover from previous run")
            try:
                ctx.voiceover_duration = float(duration_file.read_text())
                logger.info(
                    "Loaded existing voiceover (%s) with duration: %.2fs",
                    vo_file.name,
                    ctx.voiceover_duration,
                )
                return
            except (ValueError, FileNotFoundError):
                logger.warning("Failed to load voiceover duration, regenerating")

        if ctx.script is None:
            script_path = ctx.run_paths["script_file"]
            if not script_path.exists():
                raise FileNotFoundError(f"Missing required file: {script_path.name}.")
            ctx.script = script_path.read_text(encoding="utf-8")

        # Checked before TTS and outside its error wrapper, so a rejected
        # hand-written plan stops the render naming the check (REQ-CNT-180).
        delivery_plan = await _delivery_plan_for_voice(ctx)
        # A new take replaces the last one's event windows (REQ-CNT-183).
        events_file = Path(ctx.run_paths["vocal_events_file"])
        events_file.unlink(missing_ok=True)
        try:
            tts_manager = TTSManager(
                ctx.config.tts_config,
                ctx.secrets,
                product_id=ctx.product.asin,
                voice_profile_override=ctx.cli_overrides.get("voice_profile"),
            )
            vo_path = await tts_manager.generate_speech(
                ctx.script,
                ctx.run_paths["voiceover_file"],
                delivery_plan,
                transcribe=_word_check_transcriber(ctx),
            )
        except (RuntimeError, OSError) as e:
            raise PipelineError(f"TTS generation failed: {e}") from e

        if not vo_path or not vo_path.exists():
            raise PipelineError("TTS generation failed.")

        # Save TTS metadata for pipeline state tracking
        ctx.state["tts_metadata"] = {
            "voice_profile": tts_manager.selected_profile_name,
            "voice_name": tts_manager.selected_voice_name,
        }
        logger.debug(
            "TTS metadata: profile=%s, voice=%s",
            tts_manager.selected_profile_name,
            tts_manager.selected_voice_name,
        )

        # Trim leading/trailing silence from voiceover
        # Whisper normalizes timestamps to start at first speech
        audio_proc = ctx.config.audio_processing
        # Bound before the branch: the duration read below needs it on every
        # path, and `silence_removal_enabled: false` -- or no `audio_processing`
        # section at all -- otherwise raised UnboundLocalError here, after the
        # script and the TTS synthesis had already been paid for.
        ffmpeg_path = ctx.config.ffmpeg_settings.executable_path or "ffmpeg"
        windows = tts_manager.vocal_event_windows
        if audio_proc and audio_proc.silence_removal_enabled:
            trimmed_vo_path = vo_path.parent / f"{vo_path.stem}_trimmed.wav"

            try:
                # Build silenceremove filter with config settings
                threshold_db = audio_proc.silence_threshold_db
                min_duration = audio_proc.silence_min_duration_sec
                start_stage, silence_filter = silence_trim_filter(
                    threshold_db, min_duration
                )
                # What the start stage cuts moves every event window earlier.
                lead_sec = (
                    leading_trim_sec(ffmpeg_path, vo_path, start_stage)
                    if windows
                    else 0.0
                )
                trim_cmd = [
                    ffmpeg_path,
                    "-i",
                    str(vo_path),
                    "-af",
                    silence_filter,
                    "-y",
                    str(trimmed_vo_path),
                ]
                subprocess.run(trim_cmd, check=True, capture_output=True)

                # Replace original with trimmed version
                trimmed_vo_path.replace(vo_path)
                windows = shift_windows(windows, lead_sec)
                logger.debug(
                    "Trimmed silence from voiceover (threshold=%sdB, min_duration=%ss)",
                    threshold_db,
                    min_duration,
                )
            # A failing ffmpeg raises CalledProcessError, neither of the others.
            except (RuntimeError, OSError, subprocess.CalledProcessError) as e:
                logger.warning(
                    "Failed to trim silence from voiceover: %s, using original", e
                )
        else:
            logger.debug("Silence removal disabled, skipping voiceover trimming")

        if windows:
            write_windows(events_file, windows)
        ctx.voiceover_duration = await _get_video_duration(vo_path, ffmpeg_path)
        ensure_dirs_exist(ctx.run_paths["voiceover_duration_file"].parent)
        ctx.run_paths["voiceover_duration_file"].write_text(str(ctx.voiceover_duration))
        logger.info(
            "Voiceover created (%s) with duration: %.2fs",
            vo_path.name,
            ctx.voiceover_duration,
        )


def resolve_subtitle_engine(subtitle_settings: Any) -> str | None:
    """Decide which subtitle engine this run gets.

    Config names an engine; whether the run can have it is a separate
    question. Pycaps is an optional dependency, so a bundled config asking
    for it on a default install has to fall back, and `fallback_policy`
    says how. Returns the engine, or None when the policy is to ship
    without subtitles.

    Shared so the burn step can re-derive the same answer when the run's
    recorded decision has been lost, rather than trusting config and
    importing a library that is not there.
    """
    engine: str = subtitle_settings.subtitle_engine
    if engine != "pycaps":
        return engine

    from src.video.pycaps_engine import is_pycaps_available

    if is_pycaps_available():
        return "pycaps"

    pycaps_cfg = subtitle_settings.pycaps
    if pycaps_cfg is None:
        from src.video.config.subtitle_models import PycapsSettings

        pycaps_cfg = PycapsSettings()  # type: ignore[call-arg]

    policy = pycaps_cfg.fallback_policy
    if policy == "fallback_ffmpeg":
        logger.warning(
            "pycaps is not installed, falling back to ffmpeg "
            "subtitle engine (fallback_policy='fallback_ffmpeg'). "
            "Install with `poetry install --with pycaps`."
        )
        return "ffmpeg"
    if policy == "warn_and_skip":
        logger.warning(
            "pycaps is not installed and fallback_policy='warn_and_skip'. "
            "No subtitles will be generated for this run."
        )
        return None
    raise PipelineError(
        "subtitle_engine is 'pycaps' but pycaps is not installed. "
        "Install with `poetry install --with pycaps` or set "
        "pycaps.fallback_policy to 'fallback_ffmpeg'."
    )


def supersede_two_part_upper_line(
    upper_line: Any, subtitle_settings: Any, resolved_text: str | None
) -> bool:
    """Turn two-part's upper line off when the overlay will render one.

    Both draw a static line above the visual, so leaving both on renders the
    text twice under FFmpeg -- and the overlay is the half that survives
    pycaps, which is the point of #88. The voiceover-synced lower line is
    untouched.

    `resolved_text` is what makes this safe. The overlay draws nothing when
    its source resolves to nothing, so superseding on `enabled` alone loses
    the line altogether on exactly those renders: a topic under the shipped
    `affiliate_link`, or `link_in_bio` with no URL set. Two-part keeps its
    line in that case, which is what rendered before this feature existed.

    A function rather than a branch inline so a test can drive the decision;
    it otherwise sits two hundred lines into `step_generate_subtitles` with
    no reachable seam.
    """
    if not getattr(upper_line, "enabled", False) or not resolved_text:
        return False
    two_part = subtitle_settings.two_part_subtitles
    if not (two_part.enabled and two_part.upper_line.enabled):
        return False
    two_part.upper_line.enabled = False
    return True


async def step_generate_subtitles(ctx: PipelineContext):
    # Handle both dict and object forms of subtitle_settings for performance tracking
    subtitle_enabled_value = (
        ctx.config.subtitle_settings.enabled
        if hasattr(ctx.config.subtitle_settings, "enabled")
        else ctx.config.subtitle_settings.get("enabled", True)
    )

    async with ctx.performance.measure_step(
        "generate_subtitles",
        subtitle_provider="whisper",  # Default subtitle provider
        voiceover_duration=ctx.voiceover_duration or 0.0,
        subtitle_enabled=subtitle_enabled_value,
    ):
        logger.info("Executing step: GENERATE_SUBTITLES")

        # A previous run's upper file must not speak for this one (#413):
        # the path is product-level and temp/ survives failed and --debug
        # runs, so a stale copy would satisfy every existence-gated reader.
        # Before the disabled return too: a run without subtitles must not
        # leave one for the assembler to draw. The two-part branch rewrites
        # it when this run wants one.
        _upper = ctx.run_paths.get("subtitle_upper_file")
        if _upper is not None:
            Path(_upper).unlink(missing_ok=True)
        ctx.subtitle_upper_written = None

        # Use the same value for early exit check
        subtitle_enabled = subtitle_enabled_value
        if not subtitle_enabled:
            logger.info("Subtitle generation is disabled in config. Skipping.")
            # Marked, so a resume can tell this from a step that produced
            # nothing by accident: both record no artifacts (#396). Set at the
            # top level and copied into the entry by
            # `_update_state_after_step`, like `script_template` and
            # `tts_metadata`: that function replaces the step entry wholesale,
            # so a key written into it here is discarded before the state is
            # saved.
            ctx.state["captions"] = "disabled"
            return

        voiceover_path = ctx.run_paths["voiceover_file"]
        if not voiceover_path.exists():
            raise FileNotFoundError(f"Missing voiceover file at {voiceover_path}.")
        if ctx.script is None:
            script_path = ctx.run_paths["script_file"]
            if not script_path.exists():
                raise FileNotFoundError(f"Missing script file at {script_path}.")
            ctx.script = script_path.read_text(encoding="utf-8")
        if ctx.voiceover_duration is None:
            duration_path = ctx.run_paths["voiceover_duration_file"]
            if not duration_path.exists():
                raise FileNotFoundError(f"Missing duration file at {duration_path}.")
            ctx.voiceover_duration = float(duration_path.read_text())

        # Get merged profile settings (similar to assembler approach)
        merged_profile_settings = ctx.config.get_profile_merged_settings(
            ctx.profile_name, ctx.cli_overrides
        )
        subtitle_settings = merged_profile_settings.subtitle_settings

        # Derive product_id for randomization
        from src.utils import sanitize_filename

        product_id = ctx.product.asin or sanitize_filename(ctx.product.title[:30])

        # Subtitle engine dispatch: "pycaps" path skips SRT/ASS emission, saves
        # a raw Whisper transcript for the downstream burn step, and disables
        # two-part (upper+lower) which is FFmpeg-only in this iteration.
        two_part_enabled = subtitle_settings.two_part_subtitles.enabled

        # Resolved before superseding, not after. The overlay only draws when
        # its source resolves, so turning two-part's line off on `enabled`
        # alone loses the line entirely on a render whose source is empty --
        # a topic under `affiliate_link`, or `link_in_bio` with no URL set --
        # and six bundled profiles have two-part's upper line on.
        upper_settings = merged_profile_settings.video_settings.upper_line
        vs = ctx.config.video_settings
        upper_text, upper_reason = drawable_upper_line(
            upper_settings,
            ctx.product,
            frame_width=vs.resolution[0],
            subtitle_font_size_pixels=max(
                8, int(round(vs.resolution[1] * vs.base_font_height_percent))
            ),
        )
        # On the context, not in `ctx.state`: the state is persisted to
        # pipeline_state.json and survives the run, so a later
        # `--step assemble_video` after an edit to `custom_text` would draw
        # the previous run's text with nothing to detect it. A plain
        # attribute is scoped to the process, and a step run on its own
        # resolves for itself.
        ctx.upper_line_text = upper_text
        if supersede_two_part_upper_line(upper_settings, subtitle_settings, upper_text):
            logger.info(
                "Two-part upper line disabled: video_settings.upper_line "
                "renders the static line on both engines"
            )
        elif upper_settings.enabled and not upper_text:
            logger.info(
                "Upper line not rendered: %s; two-part's own line is untouched",
                upper_reason,
            )

        # One resolved decision, recorded where every later consumer reads it,
        # and passed explicitly to everything that acts on it. Config is not
        # the answer: on an install without pycaps a config-built dict still
        # says "pycaps", which is how a fallback run used to write a transcript
        # and no subtitle file whatever branch the caller took.
        resolved = resolve_subtitle_engine(subtitle_settings)
        if resolved is None:
            # `warn_and_skip` with pycaps absent: no captions, by policy.
            # Recorded for the same reason as the disabled case, or a resume
            # cannot tell it from a step that produced nothing by accident.
            ctx.state["captions"] = "engine_unavailable"
            return
        subtitle_engine = resolved
        ctx.state["subtitle_engine_resolved"] = subtitle_engine

        if subtitle_engine == "pycaps":
            if two_part_enabled:
                logger.debug(
                    "Two-part subtitles are not supported in pycaps mode. "
                    "Disabling two-part for this run; re-enable by switching "
                    "subtitle_engine back to 'ffmpeg'."
                )
                two_part_enabled = False

            subtitle_dict = subtitle_settings.model_dump()
            subtitle_dict["subtitle_engine"] = subtitle_engine
            transcript_path = ctx.run_paths["whisper_transcript_file"]
            result_path = await create_unified_subtitles(
                voiceover_path,
                ctx.run_paths["subtitle_file"],
                subtitle_dict,
                ctx.config.whisper_settings,
                ctx.config.google_cloud_stt_settings,
                ctx.secrets,
                spoken_script(ctx.script, ctx.config.tts_config),
                ctx.voiceover_duration,
                ctx.debug_mode,
                ctx.config,
                Path(ctx.run_paths["run_root"])
                / ctx.config.output_structure.product_subdirs.temp,
                product_id,
                transcript_out_path=transcript_path,
                engine=subtitle_engine,
                vocal_events=read_windows(ctx.run_paths.get("vocal_events_file")),
            )
            if not result_path or not result_path.exists():
                raise PipelineError(
                    "Pycaps transcript generation failed (no whisper_json " "produced)."
                )
            logger.info("Pycaps transcript ready: %s", result_path.name)
            ctx.state.setdefault("generate_subtitles", {})["engine"] = "pycaps"
            return

        logger.debug(
            "two_part_subtitles_enabled=%s (now two_part_subtitles.enabled)",
            two_part_enabled,
        )

        if two_part_enabled:
            logger.info("Two-part subtitle system enabled, generating dual subtitles")

            from src.video.producer.two_part_subtitles import TwoPartSubtitleHandler

            handler = TwoPartSubtitleHandler(
                ctx=ctx,
                merged_profile_settings=merged_profile_settings,
                engine=subtitle_engine,
            )

            lower_path, upper_path = await handler.generate(voiceover_path, product_id)

            lower_failed = not lower_path or not lower_path.exists()
            if handler.config.lower_line.enabled and lower_failed:
                raise PipelineError("Lower subtitle generation failed.")

            if upper_path:
                ctx.run_paths["subtitle_upper_file"] = upper_path
                ctx.subtitle_upper_written = upper_path

        else:
            # Standard single-line subtitle generation
            subtitle_dict = subtitle_settings.model_dump()
            subtitle_dict["subtitle_engine"] = subtitle_engine
            srt_path = await create_unified_subtitles(
                voiceover_path,
                ctx.run_paths["subtitle_file"],
                subtitle_dict,
                ctx.config.whisper_settings,
                ctx.config.google_cloud_stt_settings,
                ctx.secrets,
                spoken_script(ctx.script, ctx.config.tts_config),
                ctx.voiceover_duration,
                ctx.debug_mode,
                ctx.config,
                Path(ctx.run_paths["run_root"])
                / ctx.config.output_structure.product_subdirs.temp,
                product_id,
                engine=subtitle_engine,
                vocal_events=read_windows(ctx.run_paths.get("vocal_events_file")),
            )
            if not srt_path or not srt_path.exists():
                raise PipelineError("Subtitle generation process failed.")
            logger.info("Subtitles file created: %s", srt_path.name)

        # Whichever branch ran, this step exists to produce a caption source,
        # and it must not report success without one (#396). The branches each
        # check their own path, but neither covers every way of arriving here
        # with nothing written -- a two-part run whose lower line is disabled
        # is the shape in the tree today -- and the state recorder registers
        # both subtitle artifacts *conditionally*, so a step that produced
        # neither is marked done with no artifacts at all. Verification then
        # has nothing to check and the run continues to an assembler with no
        # captions to burn.
        _require_subtitle_artifact(ctx)


def _require_subtitle_artifact(ctx: PipelineContext) -> None:
    """Fail unless the subtitle step left something for the assembler.

    Named per candidate rather than reporting a bare failure, because the
    symptom this replaces was a silent one: the only sign was the absence of
    a file nothing mentioned.
    """
    candidates = {
        key: ctx.run_paths.get(key)
        for key in ("subtitle_file", "whisper_transcript_file", "subtitle_upper_file")
    }
    if any(path is not None and Path(path).exists() for path in candidates.values()):
        return

    missing = ", ".join(
        f"{key}={path}" for key, path in candidates.items() if path is not None
    )
    raise PipelineError(
        f"Subtitle step produced no caption source; none of these exist: {missing}"
    )


async def step_download_music(ctx: PipelineContext):
    async with ctx.performance.measure_step(
        "download_music",
        required_duration=ctx.voiceover_duration or 0.0,
        freesound_enabled=bool(
            ctx.secrets.get(ctx.config.audio_settings.freesound_api_key_env_var)
        ),
        search_query=ctx.config.audio_settings.freesound_search_query,
    ):
        logger.info("Executing step: DOWNLOAD_MUSIC")
        if ctx.voiceover_duration is None:
            duration_file = ctx.run_paths["voiceover_duration_file"]
            if not duration_file.exists():
                raise FileNotFoundError(f"Missing required file: {duration_file.name}.")
            ctx.voiceover_duration = float(duration_file.read_text())

        vo_duration = ctx.voiceover_duration
        logger.info("Required music duration is at least %.2f seconds.", vo_duration)

        music_info = await _library_music(ctx)
        if music_info is not None:
            _write_music_info(ctx, music_info)
            _stamp_music_credit(ctx, music_info)
            return

        providers = _build_audio_providers(ctx.config, ctx.secrets)
        manager = AudioManager(
            providers=providers,
            local_paths=[
                p
                for p in ctx.config.audio_settings.background_music_paths
                if p.exists()
            ],
            budget_sec=ctx.config.audio_settings.music_search_budget_sec,
            allowed_licences=ctx.config.audio_settings.allowed_music_licenses,
        )

        music_info = await manager.find_music(
            query=ctx.config.audio_settings.freesound_search_query,
            min_duration=vo_duration,
            max_duration=ctx.config.audio_settings.freesound_max_search_duration_sec,
            max_results=ctx.config.audio_settings.freesound_max_results,
            output_dir=ctx.run_paths["assets_dir"],
            session=ctx.session,
        )

        if music_info:
            _write_music_info(ctx, music_info)
        else:
            logger.warning("No background music could be found from any source.")
            # The assembler mixes whatever the record names; a record left by
            # an earlier attempt would mix a track the caption no longer credits.
            Path(ctx.run_paths["music_info_file"]).unlink(missing_ok=True)
        _stamp_music_credit(ctx, music_info or None)


def _write_music_info(ctx: PipelineContext, music_info: dict[str, Any]) -> None:
    if isinstance(music_info.get("path"), Path):
        music_info["path"] = str(music_info["path"])
    ensure_dirs_exist(ctx.run_paths["music_info_file"].parent)
    ctx.run_paths["music_info_file"].write_text(
        json.dumps(music_info, indent=2), encoding="utf-8"
    )
    logger.info("Music info saved. Selected track: %s", music_info.get("name", "N/A"))


def _stamp_music_credit(ctx: PipelineContext, music: dict[str, Any] | None) -> None:
    """Record the run's music credit in the product's metadata files.

    The publisher adds `music_credit` after the description (REQ-CMP-027).
    Written into every metadata file the description step left, and cleared
    when the run has no track, the track needs no credit, or
    `description_settings.music_credit` is off, so a re-render never
    publishes the last track's credit.
    """
    from src.audio.licence import credit_line

    credit = ""
    if music is not None and ctx.config.description_settings.music_credit:
        credit = credit_line(music)
    _stamp_metadata(ctx, "music_credit", credit)
    if credit:
        logger.info("Music credit: %s", credit)


def _stamp_metadata(ctx: PipelineContext, key: str, value: str) -> None:
    """Set `key` in every metadata file the description step left.

    An empty value removes the key, so a re-render never publishes a line
    the run no longer carries.
    """
    product_root = Path(ctx.run_paths["run_root"])
    names = ["metadata.json"] + [f"metadata_{p}.json" for p in SUPPORTED_PLATFORMS]
    for path in (product_root / name for name in names):
        if not path.exists():
            continue
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            logger.warning("%s not written to %s: %s", key, path.name, e)
            continue
        if not isinstance(record, dict) or record.get(key, "") == value:
            continue
        if value:
            record[key] = value
        else:
            record.pop(key, None)
        path.write_text(
            json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8"
        )


async def _library_music(ctx: PipelineContext) -> dict[str, Any] | None:
    """A track from the music library, or None when this run doesn't use it.

    Used when the kind's identity names the library (REQ-CNT-208) or
    `--music-track` names a track (REQ-CNT-210).
    """
    from src.audio.music_library import (
        pick_track,
        recent_uses,
        track_gain_db,
    )

    requested = ctx.cli_overrides.get("music_track") if ctx.cli_overrides else None
    identity = ctx.config.narrator_identity.for_kind(content_kind(ctx.product))
    if not requested and not identity.music_library:
        return None
    library = ctx.config.audio_settings.music_library
    if library is None or library.manifest is None:
        raise PipelineError(
            "The music library is named for this run, but "
            "audio_settings.music_library is not set"
        )
    manifest = library.manifest
    t0 = time.monotonic()
    if requested:
        try:
            track = manifest.track(str(requested))
        except ValueError as e:
            raise PipelineError(f"--music-track {e}") from e
        if track is None:
            raise PipelineError(
                f"--music-track {requested!r} is not in the music library"
            )
        mood, mood_source = track.mood, "override"
    else:
        mood = identity.music_mood or manifest.default_mood
        mood_source = "kind" if identity.music_mood else "default"
        if library.mood_from_script:
            picked = await _mood_from_script(ctx, manifest.moods())
            if picked is not None:
                mood, mood_source = picked, "script"
        outputs_dir = Path(ctx.run_paths["run_root"]).parent
        track = pick_track(manifest, mood, recent_uses(outputs_dir))
    ffmpeg = ctx.config.ffmpeg_settings.executable_path or "ffmpeg"
    gain = await asyncio.to_thread(
        track_gain_db, library.path, track, library.track_lufs, ffmpeg
    )
    source = library.path / track.file
    dest = Path(ctx.run_paths["assets_dir"]) / Path(track.file).name
    ensure_dirs_exist(dest.parent)
    shutil.copy(source, dest)
    music_info: dict[str, Any] = {
        "source": "Library",
        "type": "Music",
        "path": str(dest),
        "name": Path(track.file).stem,
        "author": track.attribution,
        "license": track.license,
        "url": track.license_url,
        "id": track.file,
        "library_track": track.file,
        "mood": track.mood,
        "mood_source": mood_source,
        "gain_db": gain,
    }
    AudioManager._log_summary(
        music_info, f"library mood {mood} ({mood_source})", [], time.monotonic() - t0
    )
    return music_info


def _music_gain_db(music_record: dict[str, Any]) -> float:
    """A library track's gain to the shared loudness (REQ-CNT-209); 0 for others."""
    gain = music_record.get("gain_db")
    if isinstance(gain, bool) or not isinstance(gain, int | float):
        return 0.0
    return float(gain)


async def _mood_from_script(ctx: PipelineContext, moods: list[str]) -> str | None:
    """One of `moods`, picked by a model from the script (REQ-CNT-211).

    None, so the kind's mood applies, when the call fails or the answer is not
    one of the moods.
    """
    from src.ai.llm_client import LLMCallError, call_llm

    script = ctx.script
    if not script and Path(ctx.run_paths["script_file"]).exists():
        script = Path(ctx.run_paths["script_file"]).read_text(encoding="utf-8")
    llm = ctx.config.llm_settings
    api_key = ctx.secrets.get(llm.api_key_env_var) if ctx.secrets else None
    if not script or not api_key:
        logger.warning("Music mood from the script skipped: no script or no API key")
        return None
    library = ctx.config.audio_settings.music_library
    model = (library.mood_model if library else "") or llm.models[0]
    prompt = (
        "Pick the background music mood for this short video's narration. "
        f"Answer with exactly one word from this list: {', '.join(moods)}.\n\n"
        f"Narration:\n{script}"
    )
    try:
        answer = await call_llm(prompt, model, llm, api_key, ctx.session)
    except (
        LLMCallError,
        aiohttp.ClientError,
        TimeoutError,
        ValueError,
        # A reply missing the shape the client indexes into.
        IndexError,
        KeyError,
        TypeError,
    ) as e:
        logger.warning("Music mood from the script failed: %s", e)
        return None
    words = (answer or "").strip().lower().split()
    # Punctuation around the word only: a mood may hold `_` or digits.
    mood = words[0].strip(".,;:!?\"'*`()[]") if words else ""
    if mood not in moods:
        logger.warning(
            "Music mood answer %r is not one of %s; using the kind's mood",
            (answer or "").strip()[:40],
            ", ".join(moods),
        )
        return None
    logger.info("Music mood from the script: %s", mood)
    return mood


def _build_audio_providers(config: Any, secrets: dict[str, str]) -> list:
    """Build audio provider instances from config.

    If audio_providers is configured, uses that list. Otherwise falls back
    to creating a single FreesoundProvider from legacy freesound_* fields.
    """
    from src.audio.base import BaseAudioProvider

    providers: list[BaseAudioProvider] = []
    audio_settings = config.audio_settings
    provider_configs = getattr(audio_settings, "audio_providers", [])

    if provider_configs:
        for pc in provider_configs:
            if not pc.enabled:
                continue
            try:
                provider = create_audio_provider(
                    pc.name,
                    config=config,
                    secrets=secrets,
                    settings=pc.settings,
                )
                providers.append(provider)
                logger.info("Audio provider loaded: %s", pc.name)
            except ValueError as exc:
                logger.warning("Skipping audio provider '%s': %s", pc.name, exc)
    elif getattr(audio_settings, "freesound_api_key_env_var", ""):
        # Legacy mode: auto-create FreesoundProvider from freesound_* fields.
        # An empty key variable means no provider (a narrator identity's
        # pinned music files set it so, REQ-CNT-168).
        try:
            provider = create_audio_provider(
                "freesound",
                config=config,
                secrets=secrets,
            )
            providers.append(provider)
            logger.info("Audio provider loaded: freesound (legacy config)")
        except ValueError:
            pass

    return providers


def _recorded_upper_subtitle(ctx: PipelineContext) -> Path | None:
    """The upper subtitle path, only when this run vouches for it.

    The registered run path always resolves and temp/ survives failed and
    --debug runs, so handing the assembler the bare path would let a stale
    file from a previous run satisfy its existence check (#413). Two
    vouchers, one per execution shape. When the subtitle step ran this
    session it sets `ctx.subtitle_upper_written`; the recorded state entry
    cannot serve here, because on the parallel path state is recorded only
    after the whole pipeline runs. On a resume that skipped the step, the
    recorded artifacts vouch instead -- the loader has already verified the
    recorded path against this run's.
    """
    written = ctx.subtitle_upper_written
    if written is not None:
        return written
    entry = ctx.state.get("generate_subtitles")
    if not isinstance(entry, dict):
        return None
    if "subtitle_upper_file" not in entry.get("artifacts", {}):
        return None
    return ctx.run_paths.get("subtitle_upper_file")


async def _curate_images(
    ctx: PipelineContext,
    images: list[Path],
    videos: list[Path],
    other_media: int = 0,
) -> list[Path]:
    """The scraped images with text-heavy infographics dropped (design 0012).

    Off, or with no judge available, the images come back as they were. Never
    below `min_clean_images`, the image minimum media validation asks of a
    render like this one, or what `min_total_media` leaves to images after the
    clips and the `other_media` stock items, so curation cannot fail a render
    validation passed. The scores and the choice are recorded in the state.
    """
    curation = ctx.config.video_settings.image_curation
    if not curation.enabled or not images:
        return images
    llm = ctx.config.llm_settings
    api_key = ctx.secrets.get(llm.api_key_env_var) if ctx.secrets else None
    if not api_key:
        logger.warning("Image curation skipped: no API key (%s)", llm.api_key_env_var)
        return images
    from src.video.image_curation import curate, score_images

    judge = llm.stock_relevance
    scores = await score_images(
        images,
        api_key=api_key,
        model=curation.model,
        concurrency=judge.concurrency,
        timeout_seconds=judge.timeout_seconds,
    )
    vs = ctx.config.video_settings
    floor = max(
        vs.min_images_with_video if videos else vs.min_images_if_no_video,
        # The total minimum counts every medium, so the images need only make
        # up what the clips and stock media don't.
        vs.min_total_media - len(videos) - other_media,
    )
    kept, dropped = curate(
        images,
        scores,
        curation.max_text_share,
        max(curation.min_clean_images, floor),
    )
    ctx.state["image_curation"] = {
        "scores": {
            path.name: {"text_share": s.text_share, "composite": s.composite}
            for path, s in zip(images, scores, strict=True)
        },
        "kept": [path.name for path in kept],
        "dropped": [path.name for path in dropped],
    }
    logger.info(
        "Image curation: kept %d of %d images, dropped %d text-heavy",
        len(kept),
        len(images),
        len(dropped),
    )
    return kept


def _recent_stock_ids(ctx: PipelineContext) -> dict[str, int] | None:
    """Stock ids from recent renders, when the reuse guard is on."""
    guard = ctx.config.stock_media_settings.stock_reuse_guard
    if not guard.enabled:
        return None
    from src.utils.render_choices_store import recent_stock_ids

    # The outputs root, where each render's choices row is recorded.
    return recent_stock_ids(Path(ctx.run_paths["run_root"]).parent, guard.window)


def _spoken_words(ctx: PipelineContext) -> list[dict[str, Any]] | None:
    """Whisper's word timings for this run, when sound effects need them."""
    if not ctx.config.audio_settings.sound_effects.enabled:
        return None
    return _word_timings(ctx)


def _motif_times(ctx: PipelineContext) -> list[float] | None:
    """When the motif plays: under the first spoken word and under the turn
    sentence's first word, as the motif's `at` lists (REQ-CNT-192).

    The turn comes from the script-shape labels (REQ-CNT-189): a missing or
    stale label skips the turn copy; without word timings nothing is mixed.
    """
    motif = ctx.config.audio_settings.motif
    if motif is None:
        return None
    words = _word_timings(ctx) or []
    if not words:
        logger.info("Motif: no word timings, mixing none")
        return None
    from src.video.script_structure import measure_starts, sentences_of

    times: list[float] = []
    if "first_word" in motif.at:
        first = measure_starts(["x"], {"first": 0}, words)["first"]
        if first is not None:
            times.append(first)
    if "turn" in motif.at:
        raw = ctx.state.get("structure") or (
            ctx.state.get(STEP_GENERATE_SCRIPT) or {}
        ).get("structure")
        try:
            record = json.loads(raw) if raw else {}
        except ValueError:
            record = {}
        if not isinstance(record, dict):
            record = {}
        turn = (record.get("labels") or {}).get("turn")
        # Labels for a script edited since are stale, as the row reads them.
        if record.get("script") and record["script"] != script_digest(ctx.script):
            turn = None
        start = (
            measure_starts(sentences_of(ctx.script or ""), {"turn": turn}, words)[
                "turn"
            ]
            if isinstance(turn, int)
            else None
        )
        if start is None:
            logger.info("Motif: no turn sentence, skipping that placement")
        elif start not in times:
            times.append(start)
    return times or None


def _step_cards(ctx: PipelineContext) -> list[Any] | None:
    """A topic render's step cards, when graphics are on (REQ-VID-124).

    Read from the step list the script step recorded beside the script, and
    timed from Whisper's words, which only the pycaps caption engine writes;
    none without either. Cards start after the hook overlay, which holds the
    same place on the frame.
    """
    settings = ctx.config.video_settings.graphics
    script_file = ctx.run_paths.get("script_file")
    if not settings.enabled or script_file is None:
        return None
    from src.video.step_cards import load_step_cards

    hook = ctx.config.video_settings.hook_overlay
    return load_step_cards(
        Path(script_file).with_name("step_list.json"),
        _word_timings(ctx),
        not_before=hook.duration_sec if hook.enabled else 0.0,
        min_sec=settings.min_sec,
        max_sec=settings.max_sec,
        max_path_words=settings.max_path_words,
        checklist=_checklist_on(settings),
    )


def _step_visuals(
    ctx: PipelineContext, total_duration: float
) -> list[tuple[Path, float, float]] | None:
    """A topic render's step screens, when step visuals are on (REQ-VID-123).

    Drawn from the step list beside the script and timed from Whisper's
    words, like the step cards; none without either, or when any step's
    narration can't be found.
    """
    settings = ctx.config.video_settings.step_visuals
    script_file = ctx.run_paths.get("script_file")
    if not settings.enabled or script_file is None:
        return None
    from src.video.step_visuals import load_step_visuals

    return load_step_visuals(
        Path(script_file).with_name("step_list.json"),
        _word_timings(ctx),
        Path(ctx.run_paths["intermediate_base"]),
        size=ctx.config.video_settings.resolution,
        video_end=total_duration,
        opening_max_sec=settings.opening_max_sec,
        recap_sec=settings.recap_sec,
        short_labels=settings.short_labels,
    )


def _listing_video(ctx: PipelineContext) -> Path | None:
    """The product's first scraped clip, the listing's own when it has one.

    The scraper downloads the listing's videos ahead of the clips its page
    scans find (REQ-SCR-086), and the gathered list keeps download order.
    None without a scraped clip or a gathered-visuals record.
    """
    path = ctx.run_paths.get("gathered_visuals_file")
    if path is None or not Path(path).exists():
        return None
    _, scraped_videos, _ = load_visuals_info(Path(path))
    return scraped_videos[0] if scraped_videos else None


def beat_plan_is_stale(ctx: Any) -> bool:
    """Whether the topic's beats differ from the plan its visuals came from."""
    beats = _render_beats(ctx)
    if not beats:
        return False
    record = _beat_plan_record(ctx.run_paths["beat_plan_file"])
    return record is None or record.get("plan") != [b.to_dict() for b in beats]


def _beat_media(ctx: PipelineContext) -> list[Path]:
    """The beat plan's visuals in plan order, from `temp/beat_plan.json`."""
    record = _beat_plan_record(ctx.run_paths["beat_plan_file"])
    if record is None:
        raise PipelineError(
            "The topic has beats but no beat plan record: run gather_visuals"
        )
    return [Path(b["media"]) for b in record.get("beats", [])]


def _beat_timeline(
    ctx: PipelineContext, beats: list[Beat], total: float
) -> tuple[list[tuple[Path, float]], dict[str, Any]]:
    """Each shown beat's visual and length, timed from the word timings.

    Each beat's resolved start, length and media go back into the plan's
    record (REQ-VID-179); the summary for the render record names the beats
    whose words weren't heard and those merged away (REQ-VID-177, 178).
    """
    plan_file = ctx.run_paths["beat_plan_file"]
    record = _beat_plan_record(plan_file) or {}
    rows = record.get("beats", [])
    if beat_plan_is_stale(ctx) or len(rows) != len(beats):
        raise PipelineError(
            "The beat plan changed since its visuals were gathered: "
            "run gather_visuals again"
        )
    script = _beat_script(ctx)
    settings = ctx.config.get_profile_merged_settings(
        ctx.profile_name, ctx.cli_overrides
    ).video_settings
    # A beat must outlast its own fade, or two fades overlap.
    min_length = max(
        settings.min_visual_segment_duration_sec, settings.transition_duration_sec
    )
    spoken = _word_timings(ctx)
    starts = _checked_beats(beats, script, ctx.config.charts.max_points)
    timed = time_beats(beats, starts, script, spoken, total, min_length)
    for row, beat in zip(rows, timed, strict=True):
        row.update(
            start=round(beat.start, 3),
            length=round(beat.length, 3),
            matched=beat.matched,
            merged_into=None if beat.merged_into is None else beat.merged_into + 1,
        )
    heard = script_word_times(check_words(script), spoken or [])
    for beat in shown(timed):
        spec = beats[beat.index].chart
        if spec is None:
            continue
        nxt = beat.index + 1
        words = (starts[beat.index], starts[nxt] if nxt < len(starts) else 10**9)
        rows[beat.index]["media"] = str(
            _chart_clip(
                ctx, spec, beat, rows[beat.index], (script, words, heard), settings
            )
        )
    plan_file.write_text(json.dumps(record, indent=2), encoding="utf-8")
    summary = {
        "beats": len(beats),
        "word_timings": bool(spoken),
        "unmatched": [b.index + 1 for b in timed if not b.matched],
        "merged": [b.index + 1 for b in timed if b.merged_into is not None],
    }
    logger.info(
        "Beat plan timed: %d beats, unmatched %s, merged %s",
        len(beats),
        summary["unmatched"] or "none",
        summary["merged"] or "none",
    )
    return [(Path(rows[b.index]["media"]), b.length) for b in shown(timed)], summary


def _chart_clip(
    ctx: PipelineContext,
    spec: Any,
    beat: Any,
    row: dict[str, Any],
    said: tuple[str, tuple[int, int], dict[int, float]],
    settings: Any,
) -> Path:
    """Draw a chart beat's reveal over its time on screen (REQ-VID-186).

    The clip runs one fade past the beat, so the crossfade into the next
    visual never runs out of frames. Each value's reveal time and the points
    drawn go into the plan's record.
    """
    charts = ctx.config.charts
    data = load_chart(spec, charts.max_points)
    if row.get("data_sha256") not in (None, data.digest):
        raise PipelineError(
            f"Beat {beat.index + 1}: {Path(spec.data).name} changed since the "
            "plan was gathered: run gather_visuals again"
        )
    script, words, heard = said
    named = named_times(data, spec, script, words, heard, beat.start)
    rows_drawn, times = plan_reveal(data, spec, named, beat.length, charts.reveal_sec)
    path: Path = ctx.run_paths["intermediate_base"] / f"beat_chart_{beat.index + 1}.mp4"
    try:
        render_chart(
            data,
            spec,
            tuple(ctx.config.video_settings.resolution),  # type: ignore[arg-type]
            beat.length + settings.transition_duration_sec,
            times,
            charts.reveal_sec,
            path,
            ctx.config.ffmpeg_settings.executable_path or "ffmpeg",
        )
    except ChartError as exc:
        raise PipelineError(f"Beat {beat.index + 1}: {exc}") from exc
    row["points"] = [
        {"x": data.labels[r], "y": data.texts[r], "shown_at": round(t, 3)}
        for r, t in zip(rows_drawn, times, strict=True)
    ]
    row["named"] = [data.labels[r] for r in sorted(named)]
    return path


# The cover frame sits this far inside a chart beat's end, on its last frame.
_CHART_COVER_LEAD_SEC = 0.1


def chart_cover_time(beat_plan_file: Path) -> float | None:
    """When the last shown chart with `cover: true` ends, or None (REQ-VID-189).

    A frame just before the beat ends: the chart fully drawn, before the
    crossfade into the next visual starts.
    """
    record = _beat_plan_record(beat_plan_file) or {}
    times = [
        float(row["start"]) + max(0.0, float(row["length"]) - _CHART_COVER_LEAD_SEC)
        for row in record.get("beats", [])
        if isinstance(row.get("chart"), dict)
        and row["chart"].get("cover")
        and row.get("merged_into") is None
        and "start" in row
        and "length" in row
    ]
    return times[-1] if times else None


def chart_holds(beat_plan_file: Path) -> list[tuple[float, float]]:
    """Each shown chart beat's span: its values hold still between reveals."""
    record = _beat_plan_record(beat_plan_file) or {}
    return [
        (float(row["start"]), float(row["start"]) + float(row["length"]))
        for row in record.get("beats", [])
        if isinstance(row.get("chart"), dict)
        and row.get("merged_into") is None
        and "start" in row
        and "length" in row
    ]


def _word_timings(ctx: PipelineContext) -> list[dict[str, Any]] | None:
    """Whisper's word timings for this run, or None when there are none."""
    path = ctx.run_paths.get("whisper_transcript_file")
    if path is None or not Path(path).exists():
        return None
    try:
        from src.video.stt_functions import _extract_word_timings

        return _extract_word_timings(json.loads(Path(path).read_text("utf-8")))
    except (OSError, ValueError) as exc:
        logger.warning("Word timings: unreadable transcript %s: %s", path, exc)
        return None


async def _render_duration(
    ctx: PipelineContext,
) -> tuple[float, float | None, float | None]:
    """The render's length, music fade and speech end, from the ending.

    `outro` keeps `outro_duration_sec` after the voiceover file. `peak` and
    `loop` end `peak_margin_sec` after the last spoken word and fade the music
    within that margin, so nothing trails the last word (design 0002). The
    speech end is None where it was not measured.
    """
    voiceover = ctx.voiceover_duration or 0.0
    settings = ctx.config.get_profile_merged_settings(
        ctx.profile_name, ctx.cli_overrides
    ).video_settings
    if settings.ending == "outro":
        return voiceover + ctx.config.outro_duration_sec, None, None
    ffmpeg_path = ctx.config.ffmpeg_settings.executable_path or "ffmpeg"
    speech_end = await speech_end_sec(
        ctx.run_paths["voiceover_file"], ffmpeg_path, voiceover
    )
    margin = settings.peak_margin_sec
    logger.info(
        "Ending %s: last word at %.2fs of %.2fs, render %.2fs",
        settings.ending,
        speech_end,
        voiceover,
        speech_end + margin,
    )
    return speech_end + margin, margin, speech_end


async def step_assemble_video(ctx: PipelineContext):
    # Handle both dict and object forms of subtitle_settings for performance tracking
    subtitle_enabled_value = (
        ctx.config.subtitle_settings.enabled
        if hasattr(ctx.config.subtitle_settings, "enabled")
        else ctx.config.subtitle_settings.get("enabled", True)
    )

    async with ctx.performance.measure_step(
        "assemble_video",
        visual_count=len(ctx.visuals) if ctx.visuals else 0,
        target_duration=ctx.voiceover_duration or 0.0,
        has_music=ctx.run_paths["music_info_file"].exists(),
        has_subtitles=ctx.run_paths["subtitle_file"].exists()
        and subtitle_enabled_value,
    ):
        logger.info("Executing step: ASSEMBLE_VIDEO")
        if ctx.voiceover_duration is None:
            path = ctx.run_paths["voiceover_duration_file"]
            if not path.exists():
                raise FileNotFoundError(f"Missing required file: {path.name}.")
            ctx.voiceover_duration = float(path.read_text())

        _refuse_an_outdated_model_plan(ctx)
        beats = _render_beats(ctx)
        if beats:
            # In plan order, from the plan's own record: the gathered-visuals
            # record holds only the stock items.
            ctx.visuals = _beat_media(ctx)
        elif ctx.visuals is None:
            path = ctx.run_paths["gathered_visuals_file"]
            scraped_imgs, scraped_vids, stock_media = load_visuals_info(path)
            ctx.visuals = scraped_imgs + scraped_vids
            ctx.visuals.extend([item.path for item in stock_media])

        if not ctx.visuals:
            raise PipelineError(
                "No visual files available for assembly after selection process."
            )

        if not beats:
            random.shuffle(ctx.visuals)
        logger.info("Final timeline contains %d visual elements.", len(ctx.visuals))
        music_path_str = None
        music_gain_db = 0.0
        music_info_path = ctx.run_paths["music_info_file"]
        if music_info_path.exists():
            music_record = json.loads(music_info_path.read_text())
            music_path_str = music_record["path"]
            music_gain_db = _music_gain_db(music_record)
        music_path = (
            Path(music_path_str)
            if music_path_str and Path(music_path_str).exists()
            else None
        )

        # Use the same value for subtitle check
        subtitle_path = (
            ctx.run_paths["subtitle_file"]
            if ctx.run_paths["subtitle_file"].exists() and subtitle_enabled_value
            else None
        )

        assembler = VideoAssembler(ctx.config, debug_mode=ctx.debug_mode)
        # The engine that burns this run's captions decides where the caption
        # block sits, and the image branch keeps the product image above it.
        # Read the recorded decision; re-derive it only when the state lacks
        # one, the same way the burn step does.
        engine = ctx.state.get("subtitle_engine_resolved")
        if engine is None:
            merged = ctx.config.get_profile_merged_settings(
                ctx.profile_name, ctx.cli_overrides
            )
            engine = resolve_subtitle_engine(merged.subtitle_settings)
        # Before `set_profile_settings`, which constructs the visual builder
        # and hands it this value. Assigned after, the builder captured None
        # and reserved no rows, so the image was drawn under the line -- the
        # defect the band exists to prevent.
        recorded = ctx.upper_line_text
        if recorded is None:
            # A `--step assemble_video` run, which never executed the subtitle
            # step. Resolving here rather than reading a persisted value is
            # what keeps an edited `custom_text` from being ignored on a
            # re-render of a finished product.
            upper = ctx.config.get_profile_merged_settings(
                ctx.profile_name, ctx.cli_overrides
            ).video_settings.upper_line
            vs = ctx.config.video_settings
            recorded, reason = drawable_upper_line(
                upper,
                ctx.product,
                frame_width=vs.resolution[0],
                subtitle_font_size_pixels=max(
                    8, int(round(vs.resolution[1] * vs.base_font_height_percent))
                ),
            )
            if upper.enabled and not recorded:
                logger.info("Upper line not rendered: %s", reason)
        # Written back, not only handed to the assembler: `ctx.upper_line_text`
        # is what `step_burn_pycaps_subtitles` reads through
        # `TwoPartSubtitleHandler._image_band`, and on a `--step assemble_video`
        # re-run that step executes in the same process without
        # `generate_subtitles` having set it. Left None there, the burn's
        # caption bounds describe an image position the assembler did not
        # draw -- inert while pycaps ignores the bounds, live on the FFmpeg
        # caption fallback, which places captions against them.
        ctx.upper_line_text = recorded or None
        assembler.upper_line_text = recorded or None

        assembler.set_profile_settings(
            ctx.profile_name, ctx.cli_overrides, subtitle_engine=engine
        )  # Apply profile settings with CLI overrides

        # Set product_id for randomization (derive from product data)
        from src.utils import sanitize_filename

        product_id = ctx.product.asin or sanitize_filename(ctx.product.title[:30])
        assembler.set_product_id(product_id)
        assembler.carries_affiliate_content = carries_affiliate_content(ctx.product)
        assembler.reply_comment = getattr(ctx.product, "reply_comment", None)
        assembler.reply_author = getattr(ctx.product, "reply_author", None)

        # Hook overlay text source: the rendered spoken script. extract_hook_line
        # in overlay_builder pulls the first sentence and caps to max_words.
        # When the script file doesn't exist (rare), the assembler treats the
        # overlay as disabled — same behaviour as `hook_overlay.enabled: false`.
        hook_text: str | None = None
        script_path = ctx.run_paths.get("script_file")
        if script_path and script_path.exists():
            try:
                hook_text = script_path.read_text(encoding="utf-8")
            except OSError as e:
                logger.warning("Could not read script for hook overlay: %s", e)

        # Phase 1.2e: pick a cold-open variant deterministically and persist
        # it for downstream analytics. Variant name lands in pipeline_state.json
        # via _update_state_for_completed_step (state.py).
        from src.video.cold_open_selector import select_cold_open_variant

        cold_open_variant = select_cold_open_variant(
            product_id, ctx.config.video_settings.cold_open_variant_pool
        )
        ctx.state["cold_open_variant"] = cold_open_variant
        logger.info("Cold-open variant for %s: %s", product_id, cold_open_variant)

        total_duration, music_fade_out_sec, speech_end = await _render_duration(ctx)
        timeline, beat_summary = (
            _beat_timeline(ctx, beats, total_duration) if beats else (None, None)
        )
        try:
            final_video_path = await assembler.assemble_video(
                visual_inputs=ctx.visuals,
                voiceover_audio_path=ctx.run_paths["voiceover_file"],
                music_track_path=music_path,
                music_gain_db=music_gain_db,
                output_path=ctx.run_paths["final_video_output"],
                subtitle_path=subtitle_path,
                total_video_duration=total_duration,
                temp_dir=ctx.run_paths["intermediate_base"],
                debug_mode=ctx.debug_mode,
                # Only when this run's subtitle step recorded it (#413): the
                # registered path always resolves and the assembler gates on
                # existence, so an unvetted read would draw a stale file.
                subtitle_upper_path=_recorded_upper_subtitle(ctx),
                hook_text=hook_text,
                hook_headline=_hook_headline(ctx),
                music_fade_out_sec=music_fade_out_sec,
                speech_end_sec=speech_end,
                spoken_words=_spoken_words(ctx),
                motif_times=_motif_times(ctx),
                verdict_card=_verdict_card(ctx),
                credit_line=_credit_line(ctx),
                step_cards=_step_cards(ctx),
                step_visuals=_step_visuals(ctx, total_duration),
                lead_video=_listing_video(ctx),
                timeline=timeline,
            )
            if not final_video_path:
                raise PipelineError("Video assembly process failed.")
            ctx.state["assembly_choices"] = assembler.assembly_choices()
            if beat_summary is not None:
                ctx.state["assembly_choices"]["beat_plan"] = beat_summary
        except PipelineError:
            raise
        except (RuntimeError, OSError, subprocess.CalledProcessError) as e:
            raise PipelineError(f"Video assembly process failed: {e}") from e

        if ctx.script is None and ctx.run_paths["script_file"].exists():
            ctx.script = ctx.run_paths["script_file"].read_text(encoding="utf-8")

        results = assembler.verify_video(
            video_path=final_video_path,
            # The length the render was asked for, which the ending decides.
            expected_duration=total_duration,
            should_have_subtitles=(subtitle_path is not None),
            script=ctx.script,
            subtitle_path=subtitle_path,
        )
        record_video_duration(
            ctx.state,
            results,
            music_info_path if music_path is not None else None,
            ctx.config.video_settings.music_claim_ceiling_sec,
        )
    logger.info("Verification results: %s", results["message"])
    if not results["success"]:
        logger.warning("Verification for %s reported issues.", final_video_path.name)
    logger.info("Video successfully created: %s", final_video_path)


def record_video_duration(
    state: dict[str, Any],
    results: dict[str, Any],
    music_info_path: Path | None,
    ceiling_sec: float,
) -> None:
    """Record the final video's length, and warn past the music ceiling.

    REQ-VID-159, REQ-VID-160: YouTube blocks a Short over a minute that carries
    a Content ID claim, and the pipeline can't tell whether a track is
    registered. Measurement only; it never fails the render.
    """
    # A re-render must not inherit the previous render's length or flag.
    state.pop("video_duration_sec", None)
    state.pop("over_music_claim_ceiling", None)
    probe = (results.get("details") or {}).get("probe_info") or {}
    raw = (probe.get("format") or {}).get("duration")
    try:
        duration = float(raw) if raw is not None else 0.0
    except (TypeError, ValueError):
        duration = 0.0
    if duration <= 0:
        logger.warning("No final video duration to record")
        return
    state["video_duration_sec"] = round(duration, 2)
    if music_info_path is None or ceiling_sec <= 0 or duration <= ceiling_sec:
        return
    try:
        source = json.loads(music_info_path.read_text(encoding="utf-8")).get(
            "source", "unknown"
        )
    except (OSError, ValueError, AttributeError):
        source = "unknown"
    logger.warning(
        "Render with music runs %.1fs, past the %.0fs ceiling for a Short "
        "that a Content ID claim would block (music source: %s)",
        duration,
        ceiling_sec,
        source,
    )
    state["over_music_claim_ceiling"] = True


def _build_gemini_adapter_for_pycaps(ctx: PipelineContext, pycaps_settings: Any) -> Any:
    """Construct a GeminiLlm adapter when AI tagging is enabled and the key is present.

    Returns ``None`` when AI tagging is off or the Gemini key is missing.
    Caller registers the adapter via ``LlmProvider.set()`` only when non-None.
    """
    if not getattr(pycaps_settings, "enable_ai_tagging", False):
        return None
    api_key_var = ctx.config.llm_settings.api_key_env_var
    api_key = ctx.secrets.get(api_key_var)
    if not api_key:
        logger.warning(
            "pycaps enable_ai_tagging=true but %s is not set; AI tagger rules "
            "will silently no-op for this run.",
            api_key_var,
        )
        return None

    from src.video.pycaps_engine import GeminiLlm

    return GeminiLlm(
        api_key=api_key,
        model=pycaps_settings.llm_model,
        on_error=pycaps_settings.ai_tagging_on_error,
        # The same budget the script and caption calls use. This is the only
        # flash-tier call the pipeline makes, so it is the one that pays for
        # the default: several hundred thinking tokens to tag a few words.
        thinking_budget=ctx.config.llm_settings.thinking_budget,
    )


@register_artifact_loader("burn_pycaps_subtitles")
def _load_artifacts_burn_pycaps_subtitles(ctx: PipelineContext) -> None:
    """Load artifacts from completed burn_pycaps_subtitles step (no-op)."""
    pass


def _handle_pycaps_burn_failure(
    fallback_policy: Literal["raise", "fallback_ffmpeg", "warn_and_skip"],
    msg: str,
) -> None:
    """Resolve a pycaps burn-step failure that cannot degrade to FFmpeg.

    ``warn_and_skip`` logs and returns, so the caller keeps the caption-less
    video. ``raise`` and ``fallback_ffmpeg`` both raise ``PipelineError``: a
    burn-step failure must not silently ship a caption-less video reported as
    success.

    Two of the four burn failures land here *because a fallback is
    impossible*, not because it is unwanted: a missing transcript leaves
    nothing to build captions from, and a missing assembled video leaves
    nothing to burn them onto. The other two have both.

    Of those two, a render failure still reaches here under every policy
    unless its FFmpeg fallback succeeds -- the fall-through below the
    fallback block is deliberate, so a fallback that returns False cannot
    ship a caption-less video as a completed burn. Pycaps having gone
    missing is the one that never reaches here: it resolves the policy
    inline -- raising under ``raise``, burning the captions with FFmpeg
    under ``fallback_ffmpeg`` and raising only if that fails, and keeping
    the caption-less video under ``warn_and_skip``.

    Call sites use ``return _handle_pycaps_burn_failure(...)`` so the caller
    can't accidentally continue past a skipped burn.
    """
    if fallback_policy == "warn_and_skip":
        logger.warning(
            "%s Keeping caption-less video (fallback_policy='warn_and_skip').", msg
        )
        return
    raise PipelineError(msg)


async def _burn_with_ffmpeg_fallback(
    ctx: PipelineContext,
    transcript_path: Path,
    final_video_path: Path,
    subtitle_settings: Any,
    visual_bounds: Any = None,
) -> bool:
    """Burn captions with FFmpeg after a pycaps burn failure.

    `fallback_ffmpeg` used to abort here, which made the policy's name a
    promise it kept only for the pycaps-*unavailable* case. A render failure
    is the one a default install actually hits: pycaps installs fine and then
    the CSS renderer cannot rasterize without a display.

    Nothing is re-transcribed. The Whisper transcript this step already
    requires is the same dict `generate_subtitles_with_whisper` produced, so
    its word timings go straight to the subtitle generator. Re-running STT
    would cost minutes and could time out on the same box that just failed
    the burn.

    Returns True when the video now carries captions. A False return leaves
    the caller to fail loudly rather than ship a caption-less video: this is
    a best-effort improvement on aborting, not a second thing that can hide.
    """
    from src.utils.async_io import async_run_ffmpeg, ffmpeg_semaphore
    from src.video.stt_functions import _extract_word_timings
    from src.video.unified_subtitle_generator import UnifiedSubtitleGenerator

    try:
        whisper_result = json.loads(transcript_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("FFmpeg fallback: could not read transcript: %s", exc)
        return False

    timings = _extract_word_timings(whisper_result)
    if not timings:
        logger.warning("FFmpeg fallback: transcript carries no word timings.")
        return False

    # `.ass` regardless of the configured subtitle_format: this burns through
    # the `ass` filter, and SRT text in a file the filter is told is ASS
    # aborts the render.
    subtitle_path = final_video_path.parent / f"{final_video_path.stem}_fallback.ass"
    # Constructed the way the FFmpeg engine constructs it, so the fallback's
    # captions are styled like the ones this profile would have produced had
    # it selected that engine, rather than like some third thing.
    frame_size = getattr(ctx.config.video_settings, "resolution", (1080, 1920))
    generator = UnifiedSubtitleGenerator(
        subtitle_settings,
        frame_size,
        ctx.product.asin,
        video_config=ctx.config,
    )
    # `visual_bounds` forwarded, as the FFmpeg engine forwards it. Without it
    # a `below_content` anchor falls back to the non-content-aware branch and
    # sits at the safe-zone floor -- measured ~290px lower on a 1920 frame
    # than the position the bounds give, which would make these captions
    # placed unlike the ones the profile would otherwise have produced.
    # `voiceover_duration` forwarded for the same reason as `visual_bounds`:
    # the FFmpeg engine passes it, and the generator uses it to hold the last
    # cue to the end of the narration instead of cutting it at the final
    # word's timestamp. Without it a fallback render's closing caption is
    # shorter than the same profile would otherwise produce.
    result = generator.generate_from_timings(
        timings,
        subtitle_path,
        format_type="ass",
        voiceover_duration=getattr(ctx, "voiceover_duration", None),
        visual_bounds=visual_bounds,
    )
    if not result.success or not subtitle_path.exists():
        logger.warning("FFmpeg fallback: subtitle generation failed.")
        return False

    # A valid ASS with no dialogue burns cleanly and draws nothing, and
    # `result.success` cannot see that -- so the one thing that makes the
    # `True` below mean "captions" is checked here rather than inferred.
    if "\nDialogue:" not in subtitle_path.read_text(encoding="utf-8"):
        logger.warning("FFmpeg fallback: the generated subtitle file has no lines.")
        return False

    # In temp/, not beside the output (#411): a kill that never reaches the
    # rename would leave a sibling the publisher's video_{asin}_*.mp4
    # discovery glob matches, same hazard as the assembler's partial file.
    burned = ctx.run_paths["intermediate_base"] / (
        f"{final_video_path.stem}_ffmpeg_burn.mp4"
    )
    escaped = str(subtitle_path).replace("\\", "\\\\").replace(":", "\\:")
    # The configured binary, not the name: an install that sets
    # `ffmpeg_settings.executable_path` (documented in troubleshooting for a
    # box where ffmpeg is off PATH) would otherwise get FileNotFoundError out
    # of a function whose whole job is to degrade rather than raise.
    ffmpeg_settings = ctx.config.ffmpeg_settings
    command = [
        ffmpeg_settings.executable_path or "ffmpeg",
        "-y",
        "-v",
        "error",
        "-i",
        str(final_video_path),
        "-vf",
        f"ass='{escaped}'",
        "-c:a",
        "copy",
        str(burned),
    ]
    # Through the shared helper: it bounds the run with a timeout and turns a
    # missing binary into a False rather than an exception. A hand-rolled
    # subprocess here had neither, so a wedged ffmpeg hung the render.
    success, _, stderr = await ffmpeg_semaphore.run_with_limit(
        async_run_ffmpeg(
            command,
            timeout_sec=ffmpeg_settings.final_assembly_timeout_sec,
        )
    )
    if not success or not burned.exists():
        logger.warning("FFmpeg fallback burn failed: %s", stderr[-400:])
        burned.unlink(missing_ok=True)
        return False

    burned.replace(final_video_path)
    logger.info(
        "Burned captions with FFmpeg after the pycaps burn failed: %s",
        final_video_path.name,
    )
    return True


def _video_fingerprint(path: Path) -> str:
    """Identity of a rendered file, cheap enough to check on every entry."""
    stat = path.stat()
    return f"{stat.st_size}:{stat.st_mtime_ns}"


def _already_burned(marker_path: Path | None, final_video_path: Path) -> bool:
    """Whether the final video is one this step already produced.

    Burning is destructive: the burned file replaces the assembler's output,
    so burning a second time draws new captions over the old ones. Both
    ``--step burn_pycaps_subtitles`` and a resume re-enter the step with the
    burned video already in place, and neither can tell it apart from a fresh
    assembly. The marker records what the burn produced; a later assembly
    changes the fingerprint, so a genuine re-render still burns.
    """
    if marker_path is None or not marker_path.exists():
        return False
    try:
        recorded = json.loads(marker_path.read_text()).get("fingerprint")
    except (OSError, json.JSONDecodeError):
        return False
    return bool(recorded) and recorded == _video_fingerprint(final_video_path)


def _clear_pycaps_metadata(ctx: PipelineContext) -> None:
    """Drop metadata describing a pycaps burn that no longer applies.

    The fallback returns before the metadata block, so a `pycaps_metadata.json`
    left by an earlier successful burn survived a re-assembly and was then
    re-recorded as this run's artifact -- naming a template that was never
    applied. Same reasoning as recording the engine on the burn marker.
    """
    metadata_path = ctx.run_paths.get("pycaps_metadata_file")
    if metadata_path is not None:
        try:
            metadata_path.unlink(missing_ok=True)
        except OSError as exc:
            logger.warning("Could not clear stale pycaps metadata: %s", exc)
    ctx.state.pop("pycaps_metadata", None)


def _recorded_burn_engine(marker_path: Path | None) -> str:
    """Which burn produced the captions the marker describes.

    Markers written before the engine was recorded name none, and those were
    all pycaps burns, so that is the right answer for them.
    """
    if marker_path is None or not marker_path.exists():
        return "pycaps"
    try:
        return str(json.loads(marker_path.read_text()).get("engine", "pycaps"))
    except (OSError, json.JSONDecodeError):
        return "pycaps"


def _record_burn(
    marker_path: Path | None,
    final_video_path: Path,
    engine: str = "pycaps",
) -> None:
    """Note that ``final_video_path`` now holds burned captions.

    ``engine`` records *which* burn produced them. The skip on re-entry is
    right either way -- drawing pycaps captions over FFmpeg ones doubles them
    -- but without this the log told an operator who had just installed a
    display and re-run ``--step burn_pycaps_subtitles`` that the file
    "already carries pycaps captions" when it carried FFmpeg ones.
    """
    if marker_path is None:
        return
    try:
        marker_path.parent.mkdir(parents=True, exist_ok=True)
        marker_path.write_text(
            json.dumps(
                {
                    "fingerprint": _video_fingerprint(final_video_path),
                    "engine": engine,
                }
            )
        )
    except OSError as e:
        # Losing the marker costs a redundant burn on the next entry, not
        # the render: never fail a finished video over it.
        logger.warning("Could not record the pycaps burn marker: %s", e)


async def step_burn_pycaps_subtitles(ctx: PipelineContext):
    """Burn pycaps animated captions onto the assembled video.

    Runs after ``assemble_video``. Short-circuits when the profile's
    ``subtitle_engine`` is not ``"pycaps"``. Any failure that would leave the
    video without captions (missing transcript, missing assembled video, or a
    runtime render failure) goes through ``_handle_pycaps_burn_failure``:
    ``warn_and_skip`` keeps the caption-less video. Under ``fallback_ffmpeg``
    the two failures that leave both a transcript and an assembled video on
    disk -- a pycaps render failure, and pycaps having vanished since the run
    that recorded the engine -- burn captions with FFmpeg instead of
    aborting. A missing transcript or a missing assembled video cannot
    degrade and still abort, as does ``raise`` throughout. The
    pycaps-unavailable case is normally caught earlier still, in
    ``step_generate_subtitles``, before the assembler runs.
    """
    merged_profile_settings = ctx.config.get_profile_merged_settings(
        ctx.profile_name, ctx.cli_overrides
    )
    subtitle_settings = merged_profile_settings.subtitle_settings

    # The engine this run actually used, not the one config asks for.
    # `step_generate_subtitles` records its decision; when that record is
    # absent -- a resumed run whose state was truncated, or a state file
    # written before this key existed -- re-derive it the same way rather
    # than trusting config, which would import a library that is not there
    # and kill a render whose captions FFmpeg has already burned.
    engine = ctx.state.get("subtitle_engine_resolved")
    if engine is None:
        engine = resolve_subtitle_engine(subtitle_settings)
    if engine != "pycaps":
        logger.debug("Skipping burn_pycaps_subtitles (subtitle_engine=%s)", engine)
        return

    pycaps_settings = subtitle_settings.pycaps
    if pycaps_settings is None:
        # Engine is pycaps but no sub-settings object — construct defaults.
        # All PycapsSettings fields have defaults; mypy warns because the
        # pydantic plugin isn't configured for this project.
        from src.video.config.subtitle_models import PycapsSettings

        pycaps_settings = PycapsSettings()  # type: ignore[call-arg]

    async with ctx.performance.measure_step(
        "burn_pycaps_subtitles",
        pycaps_renderer=pycaps_settings.renderer,
        pycaps_template_pool_size=len(pycaps_settings.template_pool or []),
    ):
        logger.info("Executing step: BURN_PYCAPS_SUBTITLES")

        transcript_path = ctx.run_paths.get("whisper_transcript_file")
        final_video_path = ctx.run_paths["final_video_output"]

        if transcript_path is None or not transcript_path.exists():
            msg = (
                f"Pycaps mode requested but whisper transcript is missing at "
                f"{transcript_path}. Did generate_subtitles run in pycaps mode?"
            )
            _clear_pycaps_metadata(ctx)
            return _handle_pycaps_burn_failure(pycaps_settings.fallback_policy, msg)

        if not final_video_path.exists():
            msg = (
                f"Assembled video not found at {final_video_path}, cannot "
                f"burn pycaps captions."
            )
            _clear_pycaps_metadata(ctx)
            return _handle_pycaps_burn_failure(pycaps_settings.fallback_policy, msg)

        burn_marker = ctx.run_paths.get("pycaps_burn_marker_file")
        if _already_burned(burn_marker, final_video_path):
            logger.info(
                "Skipping burn_pycaps_subtitles: %s already carries %s "
                "captions. Re-run assemble_video first to burn again.",
                final_video_path.name,
                _recorded_burn_engine(burn_marker),
            )
            return

        # Reuse the two-part helper's visual bounds calculation even though
        # two-part is disabled in pycaps mode. The helper is standalone.
        from src.video.producer.two_part_subtitles import TwoPartSubtitleHandler

        bounds_handler = TwoPartSubtitleHandler(
            ctx=ctx, merged_profile_settings=merged_profile_settings
        )
        visual_bounds = bounds_handler.calculate_visual_bounds()

        # Derive product id and output target.
        from src.utils import sanitize_filename

        product_id = ctx.product.asin or sanitize_filename(ctx.product.title[:30])
        # In temp/, not beside the output (#411): a kill that never reaches
        # the rename would leave a sibling the publisher's discovery glob
        # matches. Same filesystem as the output, so the rename stays atomic.
        burned_output = ctx.run_paths["intermediate_base"] / (
            final_video_path.stem + "_pycaps.mp4"
        )

        # Run the renderer in a worker thread — the library itself is sync.
        from src.video.pycaps_engine import (
            PycapsRenderer,
            PycapsUnavailableError,
        )

        # Extract safe zone from subtitle settings (flows via extra="allow"
        # from _build_subtitle_base). Clamps pycaps max_width_ratio so
        # captions stay inside platform UI overlay boundaries.
        safe_zone = getattr(subtitle_settings, "safe_zone", None)

        # Wire Gemini into pycaps' LlmProvider when AI tagging is enabled and
        # the key is present. LlmProvider is a process-wide singleton, so set
        # it once per render. Skipped silently when the key is missing —
        # pycaps' tagger then falls back to the default Gpt provider, which
        # is itself disabled without PYCAPS_OPENAI_API_KEY, so AI rules just
        # no-op (matches today's behavior).
        gemini_adapter = _build_gemini_adapter_for_pycaps(ctx, pycaps_settings)

        renderer = PycapsRenderer()
        try:
            # Inside the `try`, because this import is a second way for
            # pycaps to be missing and it used to sit outside. The bundled
            # config enables AI tagging and every production run carries the
            # Gemini key, so on the resume this branch exists for -- an
            # environment rebuilt without the optional group -- the step died
            # here with ModuleNotFoundError before reaching the handler that
            # was supposed to degrade. The test missed it by patching
            # `render` rather than blocking the import.
            if gemini_adapter is not None:
                try:
                    from pycaps.ai import LlmProvider
                except ImportError as exc:
                    raise PycapsUnavailableError(str(exc)) from exc

                LlmProvider.set(gemini_adapter)
                logger.info(
                    "pycaps AI word tagging enabled (model=%s, on_error=%s)",
                    pycaps_settings.llm_model,
                    pycaps_settings.ai_tagging_on_error,
                )

            result = await asyncio.to_thread(
                renderer.render,
                final_video_path,
                transcript_path,
                burned_output,
                product_id,
                visual_bounds,
                pycaps_settings,
                safe_zone=safe_zone,
            )
        except PycapsUnavailableError as e:
            msg = (
                f"pycaps library is not installed: {e}. Install with "
                f"`poetry install --with pycaps`."
            )
            # Reachable despite the availability check in
            # `step_generate_subtitles`: a run that recorded
            # `subtitle_engine_resolved: pycaps` and was then resumed in an
            # environment rebuilt without the optional group gets here, and
            # the resume trusts that state key by design. Both preconditions
            # for degrading hold -- the transcript and the assembled video
            # are on disk -- so this falls back like a render failure rather
            # than aborting a render that is one FFmpeg pass from done.
            # Cleared before branching on policy: any burn that did not run
            # leaves a stale pycaps_metadata.json naming a template that was
            # never applied, and warn_and_skip reaches that state too.
            _clear_pycaps_metadata(ctx)
            if pycaps_settings.fallback_policy == "fallback_ffmpeg":
                logger.warning("%s Falling back to an FFmpeg caption burn.", msg)
                if await _burn_with_ffmpeg_fallback(
                    ctx,
                    transcript_path,
                    final_video_path,
                    subtitle_settings,
                    visual_bounds,
                ):
                    _record_burn(
                        burn_marker, final_video_path, engine="ffmpeg_fallback"
                    )
                    return
            if pycaps_settings.fallback_policy in ("raise", "fallback_ffmpeg"):
                raise PipelineError(msg) from e
            logger.warning("%s Skipping burn; keeping FFmpeg output.", msg)
            return

        if not result.success:
            msg = (
                f"pycaps render failed: {result.error}. "
                f"template={result.template_used}, renderer={result.renderer_used}"
            )
            # One of the two burn failures that can degrade rather than
            # abort: the transcript and the assembled video both exist here,
            # which the missing-transcript and missing-video sites lack. The
            # other is pycaps having gone missing, handled above.
            # Cleared before branching on policy: any burn that did not run
            # leaves a stale pycaps_metadata.json naming a template that was
            # never applied, and warn_and_skip reaches that state too.
            _clear_pycaps_metadata(ctx)
            if pycaps_settings.fallback_policy == "fallback_ffmpeg":
                logger.warning("%s Falling back to an FFmpeg caption burn.", msg)
                if await _burn_with_ffmpeg_fallback(
                    ctx,
                    transcript_path,
                    final_video_path,
                    subtitle_settings,
                    visual_bounds,
                ):
                    _record_burn(
                        burn_marker, final_video_path, engine="ffmpeg_fallback"
                    )
                    return
                # Fall through: a failed fallback must not ship a
                # caption-less video reported as success.
            return _handle_pycaps_burn_failure(pycaps_settings.fallback_policy, msg)

        # Swap the burned output over the original final video atomically.
        # Path.replace is atomic on POSIX when source and dest are on the
        # same filesystem.
        burned_output.replace(final_video_path)
        _record_burn(burn_marker, final_video_path)
        ai_call_count = gemini_adapter.call_count if gemini_adapter is not None else 0
        logger.info(
            "Replaced %s with pycaps-burned video "
            "(template=%s, renderer=%s, wall=%.2fs, peak=%.0f MB, ai_calls=%d)",
            final_video_path.name,
            result.template_used,
            result.renderer_used,
            result.wall_time_sec,
            result.peak_rss_mb,
            ai_call_count,
        )

        # Save per-run metadata for audit / pipeline_state.json.
        metadata_path = ctx.run_paths.get("pycaps_metadata_file")
        if metadata_path is not None:
            metadata = {
                "engine": "pycaps",
                "template": result.template_used,
                "renderer": result.renderer_used,
                "wall_time_sec": round(result.wall_time_sec, 3),
                "peak_rss_mb": round(result.peak_rss_mb, 1),
            }
            metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
            ctx.state["pycaps_metadata"] = metadata


def _length_target_seconds(ctx: PipelineContext) -> tuple[int, int]:
    """The spoken length the script was written to, as low-high seconds."""
    target = _target_length(ctx)
    if target is None:
        lengths = ctx.config.llm_settings.script_templates.target_length
        is_topic = bool(getattr(ctx.product, "topic", None))
        target = lengths.topic if is_topic else lengths.product
    return target.seconds


def _planned_holds(ctx: PipelineContext) -> list[Stretch]:
    """Stills and step screens from the timeline, and chart beats from the plan."""
    holds: list[Stretch] = []
    path = ctx.run_paths["intermediate_base"] / VISUAL_TIMELINE
    try:
        holds = holds_from_timeline(json.loads(path.read_text(encoding="utf-8")))
    except FileNotFoundError:
        logger.warning("No visual timeline at %s; no planned holds", path.name)
    except (OSError, ValueError) as e:
        logger.warning("Unreadable visual timeline %s: %s", path.name, e)
    plan_file = ctx.run_paths.get("beat_plan_file")
    if plan_file is not None and Path(plan_file).exists() and _render_beats(ctx):
        holds += [Stretch(a, b) for a, b in chart_holds(Path(plan_file))]
    return holds


def _summarise_checks(report: dict[str, Any]) -> str:
    parts = []
    for name, entry in report["checks"].items():
        text = f"{name} {entry['result']}"
        if name == "loudness" and entry.get("corrected_lufs") is not None:
            text += f" ({entry['measured_lufs']} -> {entry['corrected_lufs']} LUFS)"
        elif entry.get("findings"):
            text += f" ({len(entry['findings'])} found)"
        parts.append(text)
    return ", ".join(parts)


async def step_check_render(ctx: PipelineContext):
    """Measure the finished file and correct what can be (design 0049).

    Runs after the captions are burned. Writes `temp/render_report.json`; a
    check listed in `render_checks.fail_on` that does not pass fails the run.
    A correction rewrites the final file, so the burn marker is moved onto it,
    or a later `--step burn_pycaps_subtitles` would burn the captions twice.
    """
    settings = ctx.config.render_checks
    if not settings.enabled:
        logger.debug("Skipping check_render (render_checks.enabled is off)")
        return

    async with ctx.performance.measure_step("check_render"):
        logger.info("Executing step: CHECK_RENDER")
        final_video_path = ctx.run_paths["final_video_output"]
        if not final_video_path.exists():
            raise PipelineError(f"No finished video to check at {final_video_path}")

        ffmpeg_path = ctx.config.ffmpeg_settings.executable_path or "ffmpeg"
        audio = ctx.config.audio_settings
        loudness_target = (
            LoudnessTarget(
                lufs=audio.loudness_target_lufs,
                true_peak_db=audio.loudness_true_peak_db,
                range_lu=audio.loudness_range_lu,
                sample_rate=audio.output_audio_sample_rate,
                codec=audio.output_audio_codec,
                bitrate=audio.output_audio_bitrate,
            )
            if audio.loudness_normalization_enabled
            else None
        )
        limits = CheckLimits(
            correct=settings.correct,
            loudness_tolerance_lu=settings.loudness_tolerance_lu,
            min_black_sec=settings.min_black_sec,
            max_freeze_sec=settings.max_freeze_sec,
            length_tolerance_sec=settings.length_tolerance_sec,
            timeout_sec=settings.timeout_sec,
        )
        burn_marker = ctx.run_paths.get("pycaps_burn_marker_file")
        burned = _already_burned(burn_marker, final_video_path)
        work_dir = ctx.run_paths["intermediate_base"]
        ensure_dirs_exist(work_dir)

        report = await asyncio.to_thread(
            run_checks,
            final_video_path,
            ffmpeg_path,
            limits,
            work_dir,
            loudness_target=loudness_target,
            holds=_planned_holds(ctx),
            duration=await _get_video_duration(final_video_path, ffmpeg_path),
            length_seconds=_length_target_seconds(ctx),
        )
        if burned and not _already_burned(burn_marker, final_video_path):
            _record_burn(
                burn_marker, final_video_path, _recorded_burn_engine(burn_marker)
            )

        report_path = work_dir / REPORT
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        logger.info("Render checks: %s", _summarise_checks(report))
        failed = failing(report, settings.fail_on)
        if failed:
            raise PipelineError(
                f"Render checks failed: {', '.join(failed)}; see {report_path}"
            )
