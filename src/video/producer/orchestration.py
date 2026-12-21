# src/video/producer/orchestration.py
"""Pipeline orchestration and high-level execution logic."""

import asyncio
import json
import logging
from pathlib import Path
from typing import Any

import aiohttp

from src.scraper.amazon.models import ProductData
from src.utils import cleanup_temp_dirs, ensure_dirs_exist, sanitize_filename
from src.utils.async_io import ffmpeg_semaphore, transcode_semaphore
from src.utils.background_processing import (
    ResourcePreloader,
    TTSWarmer,
    cleanup_global_background_processor,
    get_background_processor,
)
from src.utils.connection_pool import get_http_session
from src.utils.logging_setup import current_run_id, log_context, setup_debug_logging
from src.utils.performance import (
    RUN_KIND_RENDER,
    RUN_KIND_STEP,
    PerformanceHistoryManager,
    PerformanceMonitor,
)
from src.utils.render_record import keep_render_files
from src.utils.script_signoff import keep_script_record
from src.video.config import (
    DebugSettings,
    OptimizationSettings,
    VideoConfig,
    VideoProfile,
)
from src.video.config.identity_models import content_kind
from src.video.config_adapter import load_video_config_modular
from src.video.config_validator import validate_config_and_exit_on_error
from src.video.cover import cover_time_sec, write_cover
from src.video.pipeline_graph import PipelineGraph, StepStatus
from src.video.producer.artifact_registry import load_artifacts_for_step
from src.video.producer.context import (
    InsufficientMediaError,
    PipelineContext,
    PipelineError,
)
from src.video.producer.state import (
    STEP_ASSEMBLE_VIDEO,
    STEP_BURN_PYCAPS_SUBTITLES,
    STEP_CHECK_RENDER,
    STEP_CREATE_VOICEOVER,
    STEP_DOWNLOAD_MUSIC,
    STEP_GATHER_VISUALS,
    STEP_GENERATE_DESCRIPTION,
    STEP_GENERATE_SCRIPT,
    STEP_GENERATE_SUBTITLES,
    _clean_producer_files,
    _load_artifacts_from_state,
    _load_pipeline_state,
    _save_pipeline_state,
    _update_state_after_step,
    get_video_run_paths,
    resolved_step_order,
)
from src.video.producer.steps import (
    chart_cover_at,
    refresh_stale_hook_headline,
    step_assemble_video,
    step_burn_pycaps_subtitles,
    step_check_render,
    step_create_voiceover,
    step_download_music,
    step_gather_visuals,
    step_generate_description,
    step_generate_script,
    step_generate_subtitles,
)
from src.video.producer.utils import (
    draws_visuals_from_script,
    setup_logging,
    validate_media_requirements,
)
from src.video.render_choices import choices_from_context, record_render_choices
from src.video.series import mark_rendered, series_for, write_series_record

logger = logging.getLogger(__name__)

FAILED_PREFIX = "FAILED:"


def step_runners() -> dict[str, Any]:
    """Every step name mapped to the coroutine that runs it.

    One table for both execution paths. The parallel graph and the
    sequential ``--step`` path used to name their steps separately, so a step
    added to the graph alone was accepted on the command line, ran nothing,
    and was still recorded as done.
    """
    return {
        STEP_GATHER_VISUALS: step_gather_visuals,
        STEP_GENERATE_SCRIPT: step_generate_script,
        STEP_GENERATE_DESCRIPTION: step_generate_description,
        STEP_CREATE_VOICEOVER: step_create_voiceover,
        STEP_GENERATE_SUBTITLES: step_generate_subtitles,
        STEP_DOWNLOAD_MUSIC: step_download_music,
        STEP_ASSEMBLE_VIDEO: step_assemble_video,
        STEP_BURN_PYCAPS_SUBTITLES: step_burn_pycaps_subtitles,
        STEP_CHECK_RENDER: step_check_render,
    }


def completed_steps_from_state(state_data: dict[str, Any]) -> set[str]:
    """Names of the steps a saved state file records as done.

    The file is not only step entries: it also holds top-level scalars
    (`script_template`, `hook_headline`, `subtitle_engine_resolved`, ...).
    Calling ``.get`` on those raises, and the caller's broad handler then
    reports a corrupt state and re-runs a completed pipeline from scratch.
    """
    return {
        name
        for name, info in state_data.items()
        if isinstance(info, dict) and info.get("status") == "done"
    }


def step_dependencies(profile: VideoProfile) -> dict[str, set[str]]:
    """Each step's declared prerequisites under this profile's step order.

    The single source of truth for the pipeline DAG. Both the parallel
    executor and the ``--step`` prerequisite check read it, so a partial run
    can never be refused for a step the graph does not actually require.

    Which of the first two runs first depends on where the visuals come from.
    A scraped product has its photography before anything is written, and
    gathering first also rejects a product with too few images before an LLM
    call is paid for. A profile rendering entirely from stock has no such
    imagery: its search terms are the whole visual layer, so the script has
    to exist first for the footage to match the narration.

    ``generate_script`` reads nothing ``gather_visuals`` writes, which is what
    makes the edge safe to reverse.
    """
    script_first = draws_visuals_from_script(profile)

    # Both of the paid steps spend money: captions call the LLM once per
    # platform and the voiceover synthesises audio. On the product path
    # `gather_visuals` has already run and rejected a product with too few
    # images before either starts. Under the script-first order it would
    # otherwise run *alongside* them, and `fail_fast` only stops between
    # levels, so a render destined to be skipped would pay for both first.
    # Naming it here restores the ordering property at the cost of one
    # serialised level.
    paid_step_deps = {STEP_GENERATE_SCRIPT}
    if script_first:
        paid_step_deps = {STEP_GENERATE_SCRIPT, STEP_GATHER_VISUALS}

    return {
        STEP_GATHER_VISUALS: {STEP_GENERATE_SCRIPT} if script_first else set(),
        STEP_GENERATE_SCRIPT: set() if script_first else {STEP_GATHER_VISUALS},
        STEP_GENERATE_DESCRIPTION: set(paid_step_deps),
        STEP_CREATE_VOICEOVER: set(paid_step_deps),
        STEP_GENERATE_SUBTITLES: {STEP_CREATE_VOICEOVER},
        STEP_DOWNLOAD_MUSIC: {STEP_CREATE_VOICEOVER},
        # `gather_visuals` is named explicitly because it is no longer always
        # an ancestor: on the script-first order it is a leaf, and without
        # this edge the assembler could start before the footage is
        # downloaded.
        STEP_ASSEMBLE_VIDEO: {
            STEP_GENERATE_SUBTITLES,
            STEP_DOWNLOAD_MUSIC,
            STEP_GATHER_VISUALS,
        },
        # Pycaps engine: post-assembly burn-in. Short-circuits at runtime when
        # the resolved subtitle engine is not "pycaps", so depending on it
        # unconditionally is safe -- no extra cost in the default ffmpeg path.
        STEP_BURN_PYCAPS_SUBTITLES: {STEP_ASSEMBLE_VIDEO},
        # Measures, and may correct, the file the burn finished. It records
        # no artifact: the report is absent when the step is switched off.
        STEP_CHECK_RENDER: {STEP_BURN_PYCAPS_SUBTITLES},
    }


def data_dependencies(profile: VideoProfile) -> dict[str, set[str]]:
    """The subset of the graph that carries data, not just ordering.

    Two of the graph's edges exist to order execution rather than to move
    anything. On the scraped-product order `generate_script` is placed after
    `gather_visuals` so a product with too few images is rejected before an
    LLM call is paid for, and on the script-first order the same reasoning
    names `gather_visuals` as a prerequisite of the two paid steps. Neither
    means the later step has to be redone when the earlier one runs again.

    Anything reasoning about correctness -- which steps a `--step` run really
    needs, and which recorded steps a re-run invalidates -- reads this.
    Scheduling reads `step_dependencies`. Treating an ordering edge as data
    deletes a script and a voiceover because the footage was re-fetched.
    """
    dependencies = step_dependencies(profile)
    if draws_visuals_from_script(profile):
        for paid in (STEP_GENERATE_DESCRIPTION, STEP_CREATE_VOICEOVER):
            dependencies[paid] = dependencies[paid] - {STEP_GATHER_VISUALS}
    else:
        dependencies[STEP_GENERATE_SCRIPT] = dependencies[STEP_GENERATE_SCRIPT] - {
            STEP_GATHER_VISUALS
        }
    return dependencies


def transitive_prereqs(dependencies: dict[str, set[str]], target: str) -> set[str]:
    """Every step ``target`` transitively depends on, itself excluded.

    Walks the declared DAG rather than the positional step order. A step
    sitting earlier in the order is not a prerequisite unless an edge says so:
    `create_voiceover` reads the script and nothing else, so a `--step` run of
    it must not be blocked on `generate_description`.
    """
    seen: set[str] = set()
    pending = list(dependencies.get(target, set()))
    while pending:
        step = pending.pop()
        if step in seen:
            continue
        seen.add(step)
        pending.extend(dependencies.get(step, set()))
    return seen


def log_threshold_warnings(monitor: Any, config: Any) -> None:
    """Warn for each step past the configured time or memory threshold."""
    debug_settings = config.debug_settings or DebugSettings.model_validate({})
    for warning in monitor.check_thresholds(
        timing_threshold_sec=debug_settings.operation_timing_threshold_sec,
        memory_warning_mb=debug_settings.memory_usage_warning_mb,
    ):
        logger.warning("Performance threshold exceeded: %s", warning)


async def execute_pipeline_parallel(
    ctx: PipelineContext,
) -> tuple[bool, str | None]:
    """Execute pipeline steps using parallel execution framework.

    Args:
    ----
        ctx: Pipeline context with all necessary data

    Returns:
    -------
        Tuple of (success, failed_step_name). ``failed_step_name`` is the
        first failed step when success is False, or None when the failure
        happened outside any step.

    """
    logger.info("Using parallel pipeline execution framework")

    # Check which steps are already completed
    completed_steps = set()
    if ctx.run_paths["state_file"].exists():
        try:
            state_data = json.loads(ctx.run_paths["state_file"].read_text())
            completed_steps = completed_steps_from_state(state_data)
            logger.info(
                "Found %s already completed steps: %s",
                len(completed_steps),
                completed_steps,
            )
        except Exception as e:
            logger.warning("Could not load existing pipeline state: %s", e)
            completed_steps = set()

    # Create pipeline graph from the shared dependency map, walked in run
    # order so a step is always added after the steps it depends on.
    # A media rejection is a skip, not a step failure: it must reach
    # `create_video_for_product`, which reports the product SKIPPED.
    pipeline = PipelineGraph(propagate=(InsufficientMediaError,))
    dependencies = step_dependencies(ctx.profile)
    runners = step_runners()
    for step_name in resolved_step_order(ctx.profile):
        pipeline.add_step(step_name, runners[step_name], dependencies[step_name])

    # Skip already completed steps
    if completed_steps:
        for step_name in completed_steps:
            if pipeline.has_step(step_name):
                pipeline.skip_step(step_name)
                logger.info("Skipping already completed step: %s", step_name)

                # Load artifacts for skipped steps via registry
                load_artifacts_for_step(step_name, ctx)
        # A script edited between runs keeps no stale hook (REQ-VID-165).
        if STEP_GENERATE_SCRIPT in completed_steps:
            await refresh_stale_hook_headline(ctx)

    # Execute pipeline with parallel execution
    try:
        results = await pipeline.execute_pipeline(context=ctx)

        # Check results and update pipeline state
        failed_steps = [r for r in results if r.status == StepStatus.FAILED]
        if failed_steps:
            for failed_result in failed_steps:
                logger.error(
                    "Step '%s' failed: %s", failed_result.step_name, failed_result.error
                )
            return False, failed_steps[0].step_name

        # Update state for newly completed steps with synchronization
        async with ctx._state_lock:
            for result in results:
                if result.status == StepStatus.COMPLETED:
                    step_name = result.step_name
                    await _update_state_after_step(ctx, step_name)
                    logger.info("Step '%s' completed successfully", step_name)

            await _save_pipeline_state(ctx)
        return True, None

    except InsufficientMediaError:
        # Re-raise InsufficientMediaError so main handler can process it cleanly
        raise
    except Exception as e:
        logger.exception("Pipeline execution failed: %s", e)
        return False, None


def failed_step_from_result(result: str | Path | None) -> str | None:
    """Return the failing step name if a producer result signals a step failure.

    ``create_video_for_product`` returns the final video path on success,
    ``"SKIPPED"`` for insufficient media, or ``"FAILED:<step>"`` when a
    pipeline step raised. Callers may also hold ``None`` when their own
    exception handling (timeout, unexpected error) produced no result. This
    parses the failure sentinel so callers count it as a failure and name the
    step, instead of mistaking it for a skip or a success.
    """
    if isinstance(result, str) and result.startswith(FAILED_PREFIX):
        return result[len(FAILED_PREFIX) :] or "unknown"
    return None


def apply_script_template_overrides(
    config: Any, cli_overrides: dict[str, Any] | None
) -> None:
    """Fold the per-run script overrides into the loaded settings.

    A function rather than two lines inline, so a test can drive the real
    apply. Asserting the substring `fixed_cta` appears in this file passes on
    an apply that writes a neighbouring attribute, and a test that sets
    `fixed_cta` itself never touches this code at all -- both of which is how
    `--cta` shipped parsed, forwarded, and inert.

    This is also the batch's only route to these settings: it builds an
    overrides dict and never runs the producer CLI's own apply block, so an
    override applied only there does nothing on the path `make batch-lowpri`
    takes.
    """
    if not cli_overrides:
        return
    templates = config.llm_settings.script_templates
    if cli_overrides.get("script_template"):
        templates.fixed_template = cli_overrides["script_template"]
    if cli_overrides.get("cta"):
        templates.fixed_cta = cli_overrides["cta"]


def config_for_record(config: Any, product: Any) -> Any:
    """The config a record renders with: its kind's family and identity.

    A commentary topic (REQ-CNT-166) is a topic record, so every consumer that
    branches on "is a topic" already does the right thing for disclosure and
    voice. What differs is which topic family it draws: the commentary
    templates, narrator, CTAs and length replace the topic ones, task-title
    routing is off, and the sourced step list, which the step cards and screens
    read, is off.

    Then the kind's narrator identity (REQ-CNT-168) pins what it sets: the
    voice, the sign-off, the sting, the music and the caption template.

    Both happen on a copy for this record only, so the shared config is
    untouched for the next record in a batch. A record with nothing to change
    gets the config itself.

    Raises
    ------
        PipelineError: A commentary record with no commentary templates; a
            tutorial template would write a how-to under a take's title.

    """
    kind = content_kind(product)
    identity = config.narrator_identity.for_kind(kind)
    _check_series(config, product)
    pins = identity.model_dump(exclude_defaults=True)
    look = _cold_open_look(config, product)
    if kind != "commentary" and not pins and look is None:
        return config
    topic_kind = getattr(product, "topic_kind", None)
    correction = topic_kind == "correction"
    reply = topic_kind == "reply"
    if (
        kind == "commentary"
        and not (correction or reply)
        and not config.llm_settings.script_templates.commentary_templates
    ):
        raise PipelineError(
            "A commentary topic needs script_templates.commentary_templates"
        )
    if correction and not config.llm_settings.script_templates.correction_templates:
        raise PipelineError(
            "A correction topic needs script_templates.correction_templates"
        )
    if reply and not config.llm_settings.script_templates.reply_templates:
        raise PipelineError("A reply video needs script_templates.reply_templates")
    record = config.model_copy(deep=True)
    if kind == "commentary":
        t = record.llm_settings.script_templates
        t.topic_templates = list(t.commentary_templates)
        if t.narrator_profile_commentary:
            t.narrator_profile_topic = t.narrator_profile_commentary
        if t.narrator_rules_commentary:
            t.narrator_rules_topic = t.narrator_rules_commentary
        if t.cta_options_commentary:
            t.cta_options_topic = list(t.cta_options_commentary)
        t.target_length.topic = t.target_length.commentary
        t.topic_routing.enabled = False
        record.llm_settings.topic_scripts.step_list.enabled = False
        if correction:
            # The commentary voice and length, with its own template and CTAs.
            t.topic_templates = list(t.correction_templates)
            if t.cta_options_correction:
                t.cta_options_topic = list(t.cta_options_correction)
        if reply:
            t.topic_templates = list(t.reply_templates)
            if t.cta_options_reply:
                t.cta_options_topic = list(t.cta_options_reply)
    if pins:
        _apply_identity(record, identity, is_topic=kind != "product")
        logger.info("Narrator identity for %s pins %s", kind, ", ".join(sorted(pins)))
    if look is not None:
        _apply_cold_open_look(record, look)
    return record


def _record_id(product: Any) -> str:
    """The id a render seeds its draws with, as the steps derive it."""
    return product.asin or sanitize_filename(product.title[:30])


def _cold_open_look(config: Any, product: Any) -> Any:
    """The look of the record's cold-open variant, or None (REQ-VID-090)."""
    from src.video.cold_open_selector import select_cold_open_variant

    settings = config.video_settings
    pool = settings.cold_open_variant_pool
    if not settings.cold_open_looks.enabled or not pool:
        return None
    variant = select_cold_open_variant(_record_id(product), pool)
    return settings.cold_open_looks.looks[variant]


def _apply_cold_open_look(record: Any, look: Any) -> None:
    """Set the first image's motion over every profile; hide the card."""
    record.video_settings.first_frame_pre_motion = look.pre_motion
    record.video_settings.first_image_static = not look.pre_motion
    for profile in record.video_profiles.values():
        profile.first_frame_pre_motion = look.pre_motion
    if not look.title_card:
        record.video_settings.hook_overlay.enabled = False


def _check_series(config: Any, product: Any) -> None:
    """Refuse a series topic the config can't render (REQ-CNT-193)."""
    series_id = getattr(product, "series", None)
    if not series_id:
        return
    series = config.series.get(series_id)
    if series is None:
        raise PipelineError(f"Topic names series {series_id!r}, which isn't configured")
    verdict = getattr(product, "verdict", None)
    if verdict not in series.verdicts:
        raise PipelineError(
            f"Verdict {verdict!r} isn't one of series {series_id!r}'s verdicts "
            f"({', '.join(series.verdicts) or 'none configured'})"
        )


def _apply_identity(record: Any, identity: Any, is_topic: bool) -> None:
    """Write a narrator identity's pins into a record's config copy."""
    if identity.voice_profile:
        # The pinned default with an empty pool is how a voice is pinned
        # (REQ-CNT-066); `--voice-profile` still wins over it.
        record.tts_config.default_voice_profile = identity.voice_profile
        record.tts_config.voice_profile_pool = []
    if identity.signoff:
        signature = record.llm_settings.script_templates.signature
        signature.pools(is_topic).pinned_signoff = identity.signoff
    if identity.sting is not None:
        record.audio_settings.signature_sting = identity.sting
    if identity.motif is not None:
        record.audio_settings.motif = identity.motif
    if identity.music_files:
        # The beds come from the list only: every provider is switched off
        # rather than removed, since an empty list makes the music step
        # build a legacy Freesound provider instead.
        record.audio_settings.background_music_paths = list(identity.music_files)
        for provider in record.audio_settings.audio_providers:
            provider.enabled = False
        # With no provider list at all the music step falls back to a legacy
        # Freesound provider; with no key variable it refuses to build one.
        record.audio_settings.freesound_api_key_env_var = ""
    elif identity.music_queries:
        for provider in record.audio_settings.audio_providers:
            if "search_queries" in provider.settings:
                provider.settings["search_queries"] = list(identity.music_queries)
        record.audio_settings.freesound_search_query = identity.music_queries[0]
    if identity.virtual:
        record.llm_settings.script_templates.virtual_narrator = True
    if identity.opening == "claim_first":
        record.llm_settings.script_templates.claim_first_opening = True
    if identity.self_intro_patterns:
        record.llm_settings.script_templates.self_intro_patterns = list(
            identity.self_intro_patterns
        )
    if identity.title_card is False:
        record.video_settings.hook_overlay.enabled = False
    if identity.caption_template:
        pycaps = record.subtitle_settings.setdefault("pycaps", {})
        pycaps["template_name"] = identity.caption_template
        pycaps["template_pool"] = []


async def create_video_for_product(
    config: VideoConfig,
    product: ProductData,
    profile_name: str,
    secrets: dict,
    session: aiohttp.ClientSession,
    debug_mode: bool,
    clean_run: bool,
    debug_step_target: str | None,
    cli_overrides: dict[str, Any] | None = None,
):
    product_id = _record_id(product)
    with log_context(product_id=product_id):
        logger.info(
            "--- Starting video for '%s' profile '%s' ---", product_id, profile_name
        )

        # The settings models carry the defaults; an absent section means the
        # model's own values, not a second copy of them here.
        # `model_validate({})` rather than `Model()`: the fields declare their
        # defaults positionally, which mypy's plugin reads as required.
        opt = config.optimization_settings or OptimizationSettings.model_validate({})
        ffmpeg_semaphore.set_limit(opt.async_ffmpeg_max_concurrent)
        transcode_semaphore.set_limit(opt.async_transcode_max_concurrent)
        history_manager = PerformanceHistoryManager(
            history_dir=config.global_output_root_path / "performance_history",
            max_runs=opt.performance_history_max_runs,
        )
        monitor = PerformanceMonitor(
            history_manager=history_manager,
            memory_monitor_interval=opt.performance_monitoring_interval_sec,
        )

        # Generate run ID for this pipeline execution
        import uuid

        # The entry point's run id, so the history row and the log lines share
        # one; a fresh one only when nothing bound it (a direct call).
        run_id = current_run_id() or str(uuid.uuid4())[:8]

        # A `--step` run records only that step; the history marks it so the
        # reports can keep it out of the render averages.
        monitor.start_pipeline(
            run_id=run_id,
            product_id=product_id,
            profile_name=profile_name,
            kind=RUN_KIND_STEP if debug_step_target else RUN_KIND_RENDER,
        )

        step = ""
        run_paths = get_video_run_paths(config, product_id, profile_name, cli_overrides)
        successful_run = False
        skipped_run = False

        if clean_run and run_paths["run_root"].exists():
            logger.info(
                "--clean flag set. Removing producer-generated files from: %s",
                run_paths["run_root"],
            )
            try:
                _clean_producer_files(run_paths, config, product_id, profile_name)
            except OSError as e:
                logger.error("Error cleaning producer files: %s", e)
                raise PipelineError(
                    "Could not clean producer files for fresh run."
                ) from e

        try:
            config = config_for_record(config, product)
            profile = config.get_profile(profile_name)
            ensure_dirs_exist(run_paths["run_root"])

            apply_script_template_overrides(config, cli_overrides)

            ctx = PipelineContext(
                product,
                profile,
                profile_name,
                config,
                secrets,
                session,
                run_paths,
                debug_mode,
                cli_overrides,
                performance=monitor,
            )

            # Initialize background processing with configuration
            opt_settings = config.optimization_settings
            bg_processor_params = {}
            if opt_settings:
                bg_processor_params = {
                    "max_concurrent_tasks": (
                        opt_settings.background_max_concurrent_tasks
                    ),
                    "thread_pool_workers": opt_settings.background_thread_pool_workers,
                    "max_recent_completed": (
                        opt_settings.background_max_recent_completed
                    ),
                }

            async with get_background_processor(**bg_processor_params) as bg_processor:
                ctx.background_processor = bg_processor
                ctx.resource_preloader = ResourcePreloader(bg_processor)
                ctx.tts_warmer = TTSWarmer(bg_processor)

                await _load_pipeline_state(ctx)

                # Resolve the pillar once, on every run, and record it here.
                # CLI --pillar wins; otherwise the product's own value, which the
                # scraper writes into `data.json`.
                #
                # This has to sit after the state load rather than inside
                # `step_generate_script`: a resume that truncates the state drops
                # every non-step key and then skips the steps it kept, so a
                # product-level pillar recorded inside the step would be lost on
                # exactly the runs that reload it. A repeat render then draws
                # from a different template pool, preamble and audience than the
                # script already on disk was written for.
                # CLI, then what a previous run recorded, then the product's own
                # value. The middle term matters on a resume: without it the
                # product record overwrites a `--pillar` the earlier run resolved
                # and already wrote the script under, and the flag is not repeated
                # on the rerun.
                resolved_pillar = (
                    (cli_overrides or {}).get("pillar")
                    or ctx.state.get("pillar")
                    or getattr(product, "pillar", None)
                )
                if resolved_pillar:
                    ctx.state["pillar"] = resolved_pillar

            if debug_step_target:
                # This profile's real order, not the storage order: on a
                # script-first render `gather_visuals` runs after the script, so
                # demanding it as a prerequisite of `generate_script` would refuse
                # a run that is in a perfectly good state.
                step_order = resolved_step_order(ctx.profile)
                # Only the requested step's transitive prerequisites are
                # required. The positional walk this replaces blocked
                # `--step create_voiceover` on `generate_description`, which
                # feeds it nothing. Iterated in run order so artifacts load in
                # the order they were produced.
                required = transitive_prereqs(
                    data_dependencies(ctx.profile), debug_step_target
                )
                for step_to_load in step_order[: step_order.index(debug_step_target)]:
                    if step_to_load not in required:
                        continue
                    if ctx.state.get(step_to_load, {}).get("status") == "done":
                        logger.info(
                            "Loading prerequisites for '%s': "
                            "Loading artifacts from '%s'.",
                            debug_step_target,
                            step_to_load,
                        )
                        if not _load_artifacts_from_state(ctx, step_to_load):
                            raise PipelineError(
                                f"Cannot run step '{debug_step_target}': "
                                "failed to load required artifacts from "
                                f"preceding step '{step_to_load}'."
                            )
                    else:
                        raise PipelineError(
                            f"Cannot run step '{debug_step_target}': preceding step "
                            f"'{step_to_load}' "
                            f"is not complete. Run it first."
                        )
                # The same stale-hook check the full run makes (REQ-VID-165).
                if STEP_GENERATE_SCRIPT in required and ctx.script is not None:
                    await refresh_stale_hook_headline(ctx)
                steps_to_run = [debug_step_target]
            else:
                steps_to_run = resolved_step_order(ctx.profile)

            # Use parallel pipeline execution unless debugging specific step
            if debug_step_target:
                # For debugging specific steps, use sequential execution
                for current_step in steps_to_run:
                    step = current_step

                    if (
                        debug_step_target is None
                        and ctx.state.get(current_step, {}).get("status") == "done"  # type: ignore[unreachable]
                    ):
                        logger.info(  # type: ignore[unreachable]
                            "Skipping step '%s': Already completed.", current_step
                        )
                        _load_artifacts_from_state(ctx, current_step)
                        continue

                    # Ensure directories for the step's outputs exist
                    for path in run_paths.values():
                        if isinstance(path, Path):
                            ensure_dirs_exist(path.parent)

                    runner = step_runners().get(step)
                    if runner is None:
                        raise PipelineError(f"No handler for step '{step}'.")
                    await runner(ctx)

                    async with ctx._state_lock:
                        await _update_state_after_step(ctx, step)
                        await _save_pipeline_state(ctx)
            else:
                # Use parallel pipeline execution for normal runs
                successful_run, parallel_failed_step = await execute_pipeline_parallel(
                    ctx
                )
                if not successful_run:
                    # Record the failing step so the FAILED:<step> sentinel names
                    # it instead of reporting 'unknown'.
                    step = parallel_failed_step or ""
                    raise PipelineError("Parallel pipeline execution failed")

            successful_run = True
            logger.info(
                "<<< SUCCESS: Video for '%s': %s",
                product_id,
                run_paths.get("final_video_output", "N/A"),
            )

            # The cover (REQ-VID-014): a frame of the finished video with the
            # hook on screen. A whole render writes it, and so does a `--step`
            # run of the final step, which is how topic batches finish a video.
            final_video = run_paths.get("final_video_output")
            finishes_video = debug_step_target in (
                None,
                resolved_step_order(ctx.profile)[-1],
            )
            if finishes_video and final_video:
                hook = ctx.config.video_settings.hook_overlay
                # A chart beat marked as the cover wins (REQ-VID-189).
                chart_at = chart_cover_at(ctx)
                await write_cover(
                    Path(final_video),
                    cover_time_sec(hook.duration_sec) if chart_at is None else chart_at,
                    ctx.config.ffmpeg_settings.executable_path or "ffmpeg",
                )

            # One row per finished render for the variety report (REQ-PUB-083).
            # A `--step` run did not make a whole video, so it records nothing.
            if debug_step_target is None:
                record_render_choices(
                    Path(run_paths["run_root"]).parent, choices_from_context(ctx)
                )
                series = series_for(ctx.config, ctx.product)
                if series is not None:
                    # The claim queue row (REQ-CNT-195).
                    mark_rendered(series, ctx.product, Path(run_paths["run_root"]).name)
                    write_series_record(
                        series, ctx.product, Path(run_paths["run_root"])
                    )

            # Save performance metrics for successful runs
            if debug_mode:
                monitor.save_metrics(run_paths["performance"])

            # Mark pipeline as successful for history tracking
            monitor.finish_pipeline(success=True)

            # Clean up background processing
            if ctx.background_processor:
                summary = ctx.background_processor.get_summary()
                logger.debug("Background processing summary: %s", summary)
                await cleanup_global_background_processor()

            return run_paths.get("final_video_output")

        except InsufficientMediaError as e:
            skipped_run = True
            logger.warning("Product skipped: %s", e)
            # Mark as skipped, not failed - this is expected for some products
            monitor.finish_pipeline(success=False, error_message=str(e), skipped=True)
            # Clean up background processing on skip
            await cleanup_global_background_processor()
            # Return special value to indicate skip
            return "SKIPPED"
        except (FileNotFoundError, PipelineError, KeyError) as e:
            logger.error(
                "Pipeline stopped at step '%s': %s", step, e, exc_info=debug_mode
            )
            # Mark pipeline as failed for history tracking
            monitor.finish_pipeline(success=False, error_message=str(e))
            # Clean up background processing on failure
            await cleanup_global_background_processor()
            # Signal a step failure, distinct from "SKIPPED" and from a partial
            # None return, naming the step so callers can report it.
            return f"{FAILED_PREFIX}{step or 'unknown'}"
        except Exception as e:
            logger.exception(
                "An unexpected error occurred in pipeline for '%s': %s",
                product_id,
                e,
            )
            # Mark pipeline as failed for history tracking
            monitor.finish_pipeline(success=False, error_message=str(e))
            # Clean up background processing on failure
            await cleanup_global_background_processor()
            return f"{FAILED_PREFIX}{step or 'unknown'}"
        finally:
            # Every render, not only a successful one: a slow or memory-heavy
            # step is worth a warning most of all on the run it broke.
            log_threshold_warnings(monitor, config)

            # Log performance summary
            summary = monitor.get_pipeline_summary()
            if summary:
                logger.info(
                    "Pipeline performance: %.2fs total, %s steps, Memory: %+.1fMB",
                    summary.get("total_duration", 0),
                    summary.get("steps_completed", 0),
                    summary.get("total_memory_delta_mb", 0),
                )

            if (
                successful_run
                and not debug_mode
                and run_paths
                and run_paths["intermediate_base"].exists()
            ):
                logger.info("Successful run; cleaning up intermediate files.")
                keep_script_record(
                    run_paths["run_root"], run_paths["intermediate_base"]
                )
                # The timings a kept record needs live in temp/ (REQ-VID-203).
                # A --step run holds one step's files; the record stays as is.
                if not debug_step_target:
                    keep_render_files(
                        run_paths["run_root"], run_paths["intermediate_base"]
                    )
                cleanup_temp_dirs(run_paths["intermediate_base"])
            elif debug_mode:
                if successful_run and run_paths and not debug_step_target:
                    # temp/ stays, but an earlier render's record/ must not.
                    keep_render_files(
                        run_paths["run_root"], run_paths["intermediate_base"]
                    )
                logger.info(
                    "Debug mode: Intermediate files preserved in %s",
                    run_paths.get("run_root"),
                )
            elif skipped_run:
                # Not a failure: nothing broke, the product just had too little
                # media. Saying otherwise sends an operator looking for a step
                # that never went wrong.
                logger.info(
                    "Product skipped. Files preserved in %s.", run_paths.get("run_root")
                )
            elif not successful_run:
                logger.warning(
                    "Run failed. Files preserved in %s for resume.",
                    run_paths.get("run_root"),
                )
