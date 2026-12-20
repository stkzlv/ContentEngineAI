r"""CLI interface for Late.dev publisher.

Provides command-line access to publish videos to social media platforms via Late.dev.

Usage:
    # Publish single product (auto-schedules to next slot)
    python -m src.publisher.late single B0ABC123 --debug

    # Schedule all videos to calendar slots
    python -m src.publisher.late schedule --debug

    # Publish all videos immediately
    python -m src.publisher.late schedule --immediate --debug
"""

import argparse
import asyncio
import contextlib
import json
import logging
import shutil
import sys
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import aiohttp
import httpx
from aiohttp.client_exceptions import ClientError
from dotenv import load_dotenv
from late import LateError, LateRateLimitError

from src.publisher.analytics import (
    TRIAL_PLATFORM,
    duration_band,
    first_comment_readout,
    load_metrics,
    posting_time_readout,
    publish_time,
    quality_metrics,
    rank_by_durability,
    readout_by_arm,
    save_metrics,
    segment_quality,
    summarize_post,
    timeline_resource,
    trial_posts,
)
from src.publisher.audience import (
    instagram_profile_views_per_1k,
    load_audience,
    median_view_percentage,
    platform_rates,
    save_audience,
    summed_rates,
    sweep_audience,
    youtube_early_retention,
    youtube_leg,
    youtube_retention,
)
from src.publisher.base import PublisherError
from src.publisher.batch import BatchPublisher
from src.publisher.blob_retention import run_blob_retention
from src.publisher.cleanup import CleanupManager
from src.publisher.comment_verify import verify_post_first_comments
from src.publisher.config import load_publisher_config
from src.publisher.inbox import (
    check_changes,
    compare,
    format_line,
    load_state,
    save_state,
    to_json,
)
from src.publisher.inbox_comments import (
    ACTIONS_LOG,
    ReplyRefusedError,
    ReplyUnconfirmedError,
    list_unanswered,
    listing_json,
    moderate,
)
from src.publisher.inbox_comments import reply as inbox_reply
from src.publisher.inbox_dms import dm_react, dm_reply, dms_json, list_waiting
from src.publisher.link_in_bio.latest import update_latest_link_safe
from src.publisher.link_in_bio.manager import update_link_in_bio_safe
from src.publisher.models import Platform, PublisherConfig
from src.publisher.partial_post_sweep import (
    run_delivery_sweep,
    sweep_partial_posts,
)
from src.publisher.product_registry import (
    add_to_registry,
    load_registry,
    rebuild_registry,
    summarize_by_content_format,
)
from src.publisher.publish_modes import accounts_for_platforms
from src.publisher.registry import create_publisher_from_config
from src.publisher.schedule import (
    NoSlotForKindError,
    ScheduleManager,
    parse_schedule_time,
    record_scheduled_posts,
    resolve_schedule_time,
)
from src.publisher.tracking import (
    get_retry_queue,
    is_already_published,
    record_publish_results,
)
from src.publisher.video_selector import sole_render_for_product
from src.publisher.viewer_comments import list_viewer_comments, record_posts
from src.utils.logging_setup import dated_log_path, log_context, setup_debug_logging
from src.utils.outputs_paths import (
    durable_state_path,
    get_project_root,
    resolve_outputs_dir,
)
from src.utils.render_record import list_records, records_older_than, records_root

logger = logging.getLogger(__name__)


# Both live in the publisher package now, shared with the global batch; the
# underscore names stay bound here because tests patch and import them on
# this module.
_record_publish_results = record_publish_results


def _create_publisher_from_config(config, session: aiohttp.ClientSession):
    """The shared factory; untyped here so the commands that hand the result
    to Late-only helpers keep type-checking as they did.
    """
    return create_publisher_from_config(config, session)


async def _provider_upcoming_count(publisher: Any) -> int | None:
    """How many posts the provider holds from now on, or None if unreachable.

    `calendar` reads local state, which only the paths that write it can
    keep current. Putting the provider's own count beside the local one
    turns a silent gap into a visible one. `PublisherError` is the base of
    the client's exceptions: a rotated key raises `AuthenticationError`,
    which is not a `PublishError`, and the command listed fine before the
    provider was consulted, so it must keep listing.
    """
    try:
        posts = await publisher.list_posts()
    except (PublisherError, OSError, TimeoutError, ClientError) as e:
        logger.warning("Could not read the provider's posts: %s", e)
        return None
    now = datetime.now(UTC)
    upcoming = 0
    for post in posts:
        scheduled_for = post.get("scheduledFor")
        if not scheduled_for:
            continue
        if isinstance(scheduled_for, str):
            try:
                scheduled_dt = datetime.fromisoformat(scheduled_for)
            except ValueError:
                continue
        else:
            scheduled_dt = scheduled_for
        if scheduled_dt.tzinfo is None:
            scheduled_dt = scheduled_dt.replace(tzinfo=UTC)
        if scheduled_dt >= now:
            upcoming += 1
    return upcoming


async def cmd_list_accounts(
    args: argparse.Namespace, config, session: aiohttp.ClientSession
):
    """Execute list-accounts command.

    Args:
    ----
        args: Parsed command-line arguments
        config: PublisherConfig instance
        session: aiohttp ClientSession

    """
    logger.info("Listing connected social media accounts...")

    publisher = _create_publisher_from_config(config, session)

    try:
        # Authenticate first
        is_authenticated = await publisher.authenticate()
        if not is_authenticated:
            logger.error("Authentication failed - check your API key")
            sys.exit(1)

        logger.info("Authentication successful")

        # Get accounts
        accounts = await publisher.get_accounts()

        if not accounts:
            logger.warning("No connected accounts found")
            return

        logger.info("Found %d connected account(s):", len(accounts))

        for account in accounts:
            logger.info("Platform: %s", account["platform"])
            logger.info("Account ID: %s", account["account_id"])
            logger.info("Username: %s", account.get("username", "N/A"))

    except Exception as e:
        logger.error("Failed to list accounts: %s", e, exc_info=args.debug)
        sys.exit(1)


def _log_quality_segments(outputs_dir: Path, duration_bands: list[float]) -> None:
    """Every stored post's quality metrics by format, render choice and length."""
    from src.publisher.product_registry import load_registry
    from src.utils.render_choices_store import latest_per_product, load_recent

    labels: dict[str, dict[str, str]] = {}
    for row in latest_per_product(load_recent(outputs_dir, 0)):
        labels[str(row.get("product_id"))] = {
            k: str(v) for k, v in row.items() if isinstance(v, str | int | float)
        }
    for entry in load_registry(outputs_dir):
        labels.setdefault(entry.product_id, {})["content_format"] = (
            entry.content_format or "unlabelled"
        )
    for label in labels.values():
        label["duration_band"] = duration_band(
            label.get("video_duration_sec"), duration_bands
        )
    lines = segment_quality(
        load_metrics(outputs_dir), _load_product_map(outputs_dir), labels
    )
    if lines:
        logger.info("Quality metrics by segment (mean, unknowns left out):")
        for line in lines:
            logger.info("  %s", line)


def _iso_date(value: str) -> datetime:
    """A YYYY-MM-DD argument as a naive datetime at midnight."""
    try:
        return datetime.strptime(value, "%Y-%m-%d")
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"expected YYYY-MM-DD, got {value!r}") from e


def _log_arm_readout(
    outputs_dir: Path,
    since: datetime | None,
    analytics_config,
    until: datetime | None = None,
    trial: frozenset[str] = frozenset(),
) -> None:
    """The reach-test readout over stored metrics (REQ-PUB-150)."""
    from src.publisher.product_registry import load_registry

    arms = {
        entry.product_id: entry.content_format
        for entry in load_registry(outputs_dir)
        if entry.content_format
    }
    arm_by_post = {
        post_id: arm
        for post_id, product_id in _load_product_map(outputs_dir).items()
        if (arm := arms.get(product_id))
    }
    for line in readout_by_arm(
        load_metrics(outputs_dir),
        arm_by_post,
        since=since,
        until=until,
        platforms=analytics_config.readout_platforms,
        breakout_multiple=analytics_config.breakout_multiple,
        trial=trial,
    ):
        logger.info("%s", line)


def _log_posting_time_readout(
    outputs_dir: Path,
    since: datetime | None,
    analytics_config,
    slots,
    until: datetime | None = None,
    trial: frozenset[str] = frozenset(),
) -> None:
    """The posting-time section of the `--by-arm` readout (REQ-PUB-171)."""
    arms = list(dict.fromkeys(arm.name for slot in slots for arm in slot.time_arms))
    for line in posting_time_readout(
        load_metrics(outputs_dir),
        _load_time_arm_map(outputs_dir),
        arms=arms,
        since=since,
        until=until,
        platforms=analytics_config.readout_platforms,
        min_posts=analytics_config.min_posts_per_arm,
        trial=trial,
    ):
        logger.info("%s", line)


def _log_first_comment_readout(
    outputs_dir: Path,
    since: datetime | None,
    analytics_config,
    first_comment_config,
    until: datetime | None = None,
    trial: frozenset[str] = frozenset(),
) -> None:
    """The first-comment section of the `--by-arm` readout (REQ-PUB-173)."""
    for line in first_comment_readout(
        load_metrics(outputs_dir),
        _load_variant_map(outputs_dir),
        variants={
            platform: list(named)
            for platform, named in first_comment_config.variants.items()
        },
        since=since,
        until=until,
        min_posts=analytics_config.min_posts_per_arm,
        trial=trial,
    ):
        logger.info("%s", line)


def _load_variant_map(outputs_dir: Path) -> dict[tuple[str, str], str]:
    """Map post id and platform to the first-comment variant recorded for it.

    From publish_history.json alone: the local schedule holds one entry per
    post, not per platform, so it keeps no variant. Every value is checked
    as text, since the file can be edited by hand.
    """
    from src.publisher.tracking import get_tracking_path

    out: dict[tuple[str, str], str] = {}
    try:
        posts = json.loads(get_tracking_path(outputs_dir).read_text())["posts"]
        rows = list(posts.values())
    except (OSError, KeyError, ValueError, TypeError, AttributeError):
        return out
    for row in rows:
        if not isinstance(row, dict):
            continue
        post_id, platform = row.get("post_id"), row.get("platform")
        name = row.get("first_comment_variant")
        if (
            isinstance(post_id, str)
            and isinstance(platform, str)
            and isinstance(name, str)
            and post_id
            and platform
            and name
        ):
            out[(post_id, platform)] = name
    return out


def _load_trial_posts(outputs_dir: Path) -> set[str]:
    """The posts whose Instagram history row is marked a trial reel.

    From publish_history.json alone: the schedule keeps one entry per post,
    not per platform, so it holds no mark. Values are checked as text, since
    the file can be edited by hand.
    """
    from src.publisher.tracking import get_tracking_path

    try:
        posts = json.loads(get_tracking_path(outputs_dir).read_text())["posts"]
        rows = list(posts.values())
    except (OSError, KeyError, ValueError, TypeError, AttributeError):
        return set()
    out: set[str] = set()
    for row in rows:
        if not isinstance(row, dict) or row.get("platform") != TRIAL_PLATFORM:
            continue
        post_id, mark = row.get("post_id"), row.get("trial_reel")
        if isinstance(post_id, str) and post_id and isinstance(mark, str) and mark:
            out.add(post_id)
    return out


def _names_an_arm(row: Any) -> bool:
    """Whether a history or schedule row holds a post id and an arm name.

    Both are checked as text: these files can be edited by hand, and an arm
    that is a list or a number would fail the readout's grouping or sort.
    """
    if not isinstance(row, dict):
        return False
    post_id, arm = row.get("post_id"), row.get("time_arm")
    return isinstance(post_id, str) and isinstance(arm, str) and bool(post_id and arm)


def _load_time_arm_map(outputs_dir: Path) -> dict[str, str]:
    """Map post id to the posting-time arm recorded for it (best effort).

    From publish_history.json, then schedule.json, for the reason
    `_load_product_map` reads both: a `--force` republish overwrites the
    history row, and the schedule keeps one entry per post.
    """
    from src.publisher.tracking import get_tracking_path

    out: dict[str, str] = {}
    try:
        posts = json.loads(get_tracking_path(outputs_dir).read_text())["posts"]
        for value in posts.values():
            if _names_an_arm(value):
                out[value["post_id"]] = value["time_arm"]
    except (OSError, KeyError, ValueError, TypeError, AttributeError):
        pass
    try:
        schedule = json.loads(
            durable_state_path(outputs_dir, "schedule.json").read_text()
        )["entries"]
        for entry in schedule:
            if _names_an_arm(entry):
                out.setdefault(entry["post_id"], entry["time_arm"])
    except (OSError, KeyError, ValueError, TypeError, AttributeError):
        pass
    return out


def _post_and_product(row: Any) -> tuple[str, str]:
    """A row's post id and product id, each empty unless it is text.

    One hand-edited row is skipped this way without dropping the rows after it.
    """
    if not isinstance(row, dict):
        return "", ""
    post_id, product_id = row.get("post_id"), row.get("product_id")
    return (
        post_id if isinstance(post_id, str) else "",
        product_id if isinstance(product_id, str) else "",
    )


def _load_product_map(outputs_dir: Path) -> dict[str, str]:
    """Map Zernio post_id to product_id (best effort).

    From publish_history.json, then schedule.json for posts history no longer
    names: a `--force` republish overwrites a product's history row with the
    new post, while the schedule keeps one entry per post (REQ-PUB-151). A
    history row with no usable product id leaves the post to the schedule,
    and the post id stands in only when neither file names the product.
    """
    from src.publisher.tracking import get_tracking_path

    out: dict[str, str] = {}
    unnamed: list[str] = []
    try:
        posts = json.loads(get_tracking_path(outputs_dir).read_text())["posts"]
        for value in posts.values():
            post_id, product_id = _post_and_product(value)
            if post_id and product_id:
                out[post_id] = product_id
            elif post_id:
                unnamed.append(post_id)
    except (OSError, KeyError, ValueError, TypeError, AttributeError):
        pass
    try:
        schedule = json.loads(
            durable_state_path(outputs_dir, "schedule.json").read_text()
        )["entries"]
        for entry in schedule:
            post_id, product_id = _post_and_product(entry)
            if post_id and product_id:
                out.setdefault(post_id, product_id)
    except (OSError, KeyError, ValueError, TypeError, AttributeError):
        pass
    for post_id in unnamed:
        out.setdefault(post_id, post_id)
    return out


# Under the repo's outputs/logs whatever the outputs root: the status target
# and the OnFailure handler both read this path, and neither knows OUTPUTS_DIR.
ANALYTICS_FAILURES_LOG = (
    get_project_root() / "outputs" / "logs" / "analytics-failures.log"
)


def _record_regression(regressed: list[str], measured: int) -> None:
    """Append a regression to the file `make analytics-timer-status` reads.

    A log line is not enough on its own. The status target shows the last five
    journal lines, and the sweep prints a header plus one line per measured
    post after this point, so at the shipped size the warning is fifty lines
    out of reach. The one command the docs tell an operator to run would keep
    reporting no failures while the capture was dead.

    Shares the file the OnFailure handler writes, so both reasons to look at
    this timer surface in one place. Best effort: a sweep that captured
    figures must not fail because it could not write a note about them.
    """
    log = ANALYTICS_FAILURES_LOG
    sample = ", ".join(regressed[:5])
    more = f" (+{len(regressed) - 5} more)" if len(regressed) > 5 else ""
    # Local time with an offset, matching `date` in the OnFailure handler that
    # appends to this same file. Stamping one writer UTC and the other local
    # puts entries out of order in the tail the status target prints.
    when = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %z")
    try:
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a", encoding="utf-8") as fh:
            fh.write(
                f"{when}  every post with a stored view count returned none: "
                f"{len(regressed)} of {measured} measured, including "
                f"{sample}{more}\n"
                f"    Posts age out one at a time, never all at once. Check "
                f"the timeline response shape.\n\n"
            )
    except OSError as e:
        logger.warning("Could not record the regression to %s: %s", log, e)


def _analytics_limit(args: argparse.Namespace, config: PublisherConfig) -> int:
    """Resolve the sweep size: the CLI flag if given, else the configured one.

    ``--limit`` defaults to None rather than to a number so that "not passed"
    stays distinguishable from "passed the value the config already holds".
    With an argparse default the configured value could never win, and the
    scheduled run -- which passes no flag, deliberately, so the size lives in
    one place -- would silently ignore it while appearing to honour it.
    """
    # int() because a Namespace attribute is untyped; argparse has already
    # applied type=int, so this converts nothing at runtime.
    if args.limit is not None:
        return int(args.limit)
    return config.analytics_config.limit


@dataclass
class _YouTubeQuota:
    """Whether YouTube Analytics refused this sweep, and how many posts it cost.

    The provider reads YouTube Analytics through a Google project whose daily
    quota it shares between customers. Once that quota is spent every later
    call is refused until it resets, so one refusal ends the calls for the
    rest of the sweep instead of repeating it once per post.
    """

    exhausted: bool = False
    skipped: int = 0


def _with_youtube_retention(
    resource: Any,
    measured: Any,
    platforms: Any,
    published: str,
    quota: _YouTubeQuota | None = None,
) -> Any:
    """Add YouTube watch figures from the per-video daily stats (REQ-PUB-163).

    A failed call keeps the post's other figures; the fields stay as stored.
    After a rate-limit refusal the call is skipped for the rest of the sweep.
    """
    leg = youtube_leg(platforms)
    if leg is None:
        return measured
    if quota is not None and quota.exhausted:
        quota.skipped += 1
        return measured
    video_id, account_id = leg
    start = (published or "")[:10] or None
    try:
        raw = resource.get_you_tube_daily_views(
            video_id=video_id,
            account_id=account_id,
            start_date=start,
            end_date=str(datetime.now(UTC).date()),
        )
    except LateRateLimitError as exc:
        logger.warning(
            "YouTube Analytics refused %s with a rate limit (%s). The provider "
            "shares a daily Google quota that resets at midnight Pacific time; "
            "skipping the YouTube watch figures for the rest of this sweep, "
            "stored values kept",
            measured.post_id,
            exc,
        )
        if quota is not None:
            quota.exhausted = True
        return measured
    except (LateError, httpx.HTTPError, ValueError) as exc:
        logger.warning("No YouTube daily stats for %s: %s", measured.post_id, exc)
        return measured
    rows = raw.get("dailyViews") if isinstance(raw, dict) else None
    figures = dict(measured.platform_metrics)
    figures["youtube"] = {**figures.get("youtube", {}), **youtube_retention(rows)}
    return replace(measured, platform_metrics=figures)


def _with_youtube_early_retention(
    resource: Any,
    measured: Any,
    platforms: Any,
    published: str,
    stored: dict[str, Any],
    settings: Any,
    quota: _YouTubeQuota,
) -> Any:
    """Add the YouTube early-retention reading, once per video (REQ-PUB-084).

    Read only once the video is `retention_curve_min_age_days` old and only
    while no reading is stored, since each call spends the provider's shared
    YouTube Analytics quota. A failed call or an unusable curve leaves the
    fields unknown, to be tried again on the next sweep.
    """
    leg = youtube_leg(platforms)
    if leg is None or quota.exhausted:
        return measured
    previous = stored.get(measured.post_id)
    if (
        previous is not None
        and previous.platform_metrics.get("youtube", {}).get("earlyWatchingPct")
        is not None
    ):
        return measured
    try:
        published_on = datetime.fromisoformat((published or "")[:10]).date()
    except ValueError:
        return measured
    today = datetime.now(UTC).date()
    if (today - published_on).days < settings.retention_curve_min_age_days:
        return measured
    video_id, account_id = leg
    try:
        raw = resource.get_you_tube_video_retention(
            video_id=video_id,
            account_id=account_id,
            start_date=str(published_on),
            end_date=str(today),
        )
    except LateRateLimitError as exc:
        logger.warning(
            "YouTube Analytics refused the retention curve for %s with a rate "
            "limit (%s); skipping the YouTube figures for the rest of this sweep",
            measured.post_id,
            exc,
        )
        quota.exhausted = True
        return measured
    except (LateError, httpx.HTTPError, ValueError) as exc:
        logger.warning("No YouTube retention curve for %s: %s", measured.post_id, exc)
        return measured
    reading = youtube_early_retention(raw, settings.early_retention_sec)
    if reading["earlyWatchingPct"] is None:
        note = raw.get("note") if isinstance(raw, dict) else None
        logger.info(
            "No early-retention reading for %s%s",
            measured.post_id,
            f": {note}" if note else "",
        )
    figures = dict(measured.platform_metrics)
    figures["youtube"] = {**figures.get("youtube", {}), **reading}
    return replace(measured, platform_metrics=figures)


def _sweep_audience(publisher: Any, outputs_dir: Path) -> None:
    """Store account-level audience figures (REQ-PUB-162, REQ-PUB-164).

    Never fails the sweep: the per-post figures are already saved.
    """
    from late.resources._generated.accounts import AccountsResource

    def guard(label: str, call: Any) -> Any:
        try:
            result = call()
        except (LateError, httpx.HTTPError, ValueError) as exc:
            logger.warning("No %s: %s", label, exc)
            return None
        return result if isinstance(result, dict) else None

    fresh = sweep_audience(
        AccountsResource(publisher.client),
        timeline_resource(publisher.client),
        datetime.now(UTC).date(),
        guard,
    )
    try:
        save_audience(fresh, outputs_dir)
    except OSError as exc:
        logger.warning("Audience figures not saved: %s", exc)
        return
    logger.info(
        "Stored audience figures: %s",
        ", ".join(sorted(fresh)) or "none returned",
    )


def cmd_audience(args: argparse.Namespace) -> None:
    """Print audience rates for a date range from stored figures (no network)."""
    since, until = args.since.date(), args.until.date()
    if since > until:
        logger.error("--since %s is after --until %s", since, until)
        sys.exit(2)
    try:
        store = load_audience(args.outputs_dir)
    except (OSError, ValueError) as exc:
        logger.error("Can't read the audience figures: %s", exc)
        sys.exit(1)
    if not store:
        logger.warning("No stored audience figures; run `analytics` first")
        return
    platforms = sorted(
        set(store.get("followers") or {}) | set(store.get("daily") or {})
    )

    def fmt(value: Any) -> str:
        return "-" if value is None else f"{value:g}"

    def count(value: Any) -> str:
        return "-" if value is None else f"{value:.0f}"

    logger.info(
        "Audience %s to %s (views of posts published in the range)", since, until
    )
    logger.info(
        "%-10s %8s %8s %12s %14s %12s",
        "platform",
        "views",
        "net",
        "follows/1k",
        "shares+saves/1k",
        "comments/1k",
    )
    rows = [platform_rates(store, p, since, until) for p in platforms]
    rows.append(summed_rates(store, platforms, since, until))
    for r in rows:
        logger.info(
            "%-10s %8s %8s %12s %14s %12s",
            r.platform,
            count(r.views),
            count(r.net_follows),
            fmt(r.follows_per_1k),
            fmt(r.shares_saves_per_1k),
            fmt(r.comments_per_1k),
        )
    if rows[-1].shares_saves_over and len(rows[-1].shares_saves_over) < len(platforms):
        logger.info(
            "Summed shares+saves/1k counts %s only (views of those platforms)",
            ", ".join(rows[-1].shares_saves_over),
        )
    logger.info(
        "YouTube median average view percentage: %s",
        fmt(median_view_percentage(load_metrics(args.outputs_dir), since, until)),
    )
    logger.info(
        "Instagram profile views per 1k views: %s",
        fmt(instagram_profile_views_per_1k(store, since, until)),
    )


async def cmd_analytics(
    args: argparse.Namespace, config, session: aiohttp.ClientSession
):
    """Capture day-N views and a durability ratio for published posts.

    Ranking by total views answers a different question from ranking by
    durability, and for a format comparison it answers the wrong one: a post
    that spiked and stopped outranks one still earning months later. The day-7
    figure has the same problem, since at day 7 both look like their launch
    curve.
    """
    outputs_dir = args.outputs_dir
    if args.rank_only:
        # No client and no authentication: the flag promises no network call.
        # Config still loads before dispatch, so a key must be configured even
        # though this path never uses one.
        metrics = load_metrics(outputs_dir)
        if not metrics:
            logger.warning(
                "No stored metrics in %s; run without --rank-only", outputs_dir
            )
            return
    else:
        publisher = _create_publisher_from_config(config, session)
        if not await publisher.authenticate():
            logger.error("Authentication failed - check your API key")
            sys.exit(1)
        limit = _analytics_limit(args, config)
        posts = await publisher.list_posts(status="published")
        # Logged because on the scheduled run this line is the only evidence
        # of which source supplied the size.
        logger.info(
            "Measuring the %d most recent of %d published post(s)", limit, len(posts)
        )
        resource = timeline_resource(publisher.client)
        metrics = []
        # Count what was listed, not what turned out to be usable. Counting
        # inside the loop would put the tally behind the id check below, so a
        # release that renamed the id field again -- it has moved once already,
        # which is why two keys are read -- would skip every post, leave the
        # count at zero, and slip past the guard the count exists to feed.
        attempted = len(posts[:limit])
        quota = _YouTubeQuota()
        stored = {m.post_id: m for m in load_metrics(outputs_dir)}
        marked = _load_trial_posts(outputs_dir)
        for post in posts[:limit]:
            post_id = post.get("id") or post.get("_id")
            if not post_id:
                logger.warning("Skipping a listed post with no id: %s", post)
                continue
            try:
                raw = resource.get_post_timeline(post_id=post_id)
                # The SDK returns the parsed JSON body, a plain dict, not a
                # model. Reading it with getattr yields None for every key and
                # stores an empty record while reporting success.
                if isinstance(raw, dict):
                    rows = raw.get("timeline") or raw.get("data") or []
                else:
                    rows = (
                        getattr(raw, "timeline", None)
                        or getattr(raw, "data", None)
                        or []
                    )
                rows = [r if isinstance(r, dict) else r.model_dump() for r in rows]
            except Exception as exc:
                # One post's analytics failing must not lose the rest of the
                # sweep; a partial reading is still usable.
                logger.warning("No timeline for %s: %s", post_id, exc)
                continue
            measured = summarize_post(post_id, publish_time(post), rows)
            # The per-platform figures come from a second call. Its failure
            # keeps the views: an empty dict merges as "nothing new".
            platforms = None
            try:
                detail = resource.get_analytics(post_id=post_id)
                platforms = (
                    detail.get("platformAnalytics")
                    if isinstance(detail, dict)
                    else None
                )
                measured = replace(
                    measured, platform_metrics=quality_metrics(platforms)
                )
            # The SDK raises its own error for an API failure, but a dropped
            # connection escapes as httpx's and an HTML error page as a
            # JSON decode error.
            except (LateError, httpx.HTTPError, ValueError) as exc:
                logger.warning("No per-platform analytics for %s: %s", post_id, exc)
            measured = _with_youtube_retention(
                resource, measured, platforms, publish_time(post), quota
            )
            measured = _with_youtube_early_retention(
                resource,
                measured,
                platforms,
                publish_time(post),
                stored,
                config.analytics_config,
                quota,
            )
            metrics.append(measured)
        if quota.skipped:
            logger.warning(
                "Skipped the YouTube daily stats for %d more post(s) after the "
                "rate limit",
                quota.skipped,
            )
        # Every post failing is a broken sweep, not a quiet one, and the whole
        # scheduled setup detects trouble only through a failed unit: exiting 0
        # here would satisfy the installer's proof-of-life, keep the timer
        # green, and let the figures expire. A per-post error stays a warning
        # (a partial reading is still worth storing) and an account with no
        # published posts is not an error at all, so the test is specifically
        # "posts were there to measure and none of them yielded anything".
        #
        # Deliberately NOT covered: calls that all succeed with no rows.
        # `summarize_post` stores a stub for an empty timeline, so `metrics` is
        # non-empty and this guard stays quiet. A renamed timeline key would
        # look exactly like an account whose posts are simply too young to have
        # rows, and failing on it would make a new account fail daily until its
        # first rows land -- which teaches the operator to ignore the alarm,
        # the one outcome worse than the gap. Stubs cannot erase stored figures
        # (`_combine` merges per field), so the cost is a missed signal, not
        # corruption. That break is caught across sweeps instead, by the
        # regression check in `save_metrics`, whose result is recorded below.
        if attempted and not metrics:
            logger.error(
                "Measured %d post(s) and captured none. Every timeline call "
                "failed; see the warnings above. Nothing written.",
                attempted,
            )
            sys.exit(1)
        regressed = save_metrics(metrics, outputs_dir, trial=marked)
        if regressed:
            _record_regression(regressed, len(metrics))
        _sweep_audience(publisher, outputs_dir)
        await update_latest_link_safe(publisher, config.link_in_bio_config, outputs_dir)
        logger.info("Captured metrics for %d post(s) in %s", len(metrics), outputs_dir)

    _log_quality_segments(outputs_dir, config.analytics_config.duration_bands_sec)
    # The stored rows too: a mark outlives the history row it came from.
    trial = trial_posts(load_metrics(outputs_dir), _load_trial_posts(outputs_dir))
    if args.by_arm:
        _log_arm_readout(
            outputs_dir,
            args.since,
            config.analytics_config,
            until=args.until,
            trial=trial,
        )
        _log_posting_time_readout(
            outputs_dir,
            args.since,
            config.analytics_config,
            config.schedule_config.slots,
            until=args.until,
            trial=trial,
        )
        _log_first_comment_readout(
            outputs_dir,
            args.since,
            config.analytics_config,
            config.first_comment_config,
            until=args.until,
            trial=trial,
        )

    logger.info("%-26s %8s %8s %8s %10s", "post", "day2", "day7", "total", "durability")
    for m in rank_by_durability(metrics):
        ratio = "-" if m.durability_ratio is None else f"{m.durability_ratio:.2f}"
        logger.info(
            "%-26s %8s %8s %8s %10s%s",
            m.post_id[:26],
            m.views_day_2 if m.views_day_2 is not None else "-",
            m.views_day_7 if m.views_day_7 is not None else "-",
            m.views_total if m.views_total is not None else "-",
            ratio,
            "  trial" if m.post_id in trial else "",
        )


async def cmd_verify_comments(
    args: argparse.Namespace, config, session: aiohttp.ClientSession
):
    """Check recent published posts for a missing first comment.

    Sweeps the most recent published posts and WARNs when a YouTube or
    Instagram post is missing its owner first comment. Run after posts go live;
    the comment is the affiliate-link surface and can fail silently.
    """
    publisher = _create_publisher_from_config(config, session)
    if not await publisher.authenticate():
        logger.error("Authentication failed - check your API key")
        sys.exit(1)

    posts = (await publisher.list_posts(status="published"))[: args.limit]
    product_map = _load_product_map(args.outputs_dir)
    logger.info("Checking first comments on %d recent published post(s)", len(posts))

    checked = 0
    missing = 0
    unsent = 0
    for post in posts:
        post_id = post.get("id")
        if not post_id:
            continue
        product = product_map.get(post_id, post_id)
        try:
            checks = await verify_post_first_comments(publisher, post_id)
        except Exception as exc:
            logger.warning("Could not check post %s (%s): %s", product, post_id, exc)
            continue
        for check in checks:
            if not check.sent:
                # Not a miss: the post went out without one. A run of these on
                # posts that should carry one means templates are being skipped.
                unsent += 1
                logger.info(
                    "No first comment sent: %s on %s (post %s)",
                    product,
                    check.platform,
                    post_id,
                )
                continue
            checked += 1
            if not check.present:
                missing += 1
                logger.warning(
                    "First comment MISSING: %s on %s (post %s)",
                    product,
                    check.platform,
                    post_id,
                )
    logger.info(
        "First-comment check: %d missing of %d checked across %d post(s); "
        "%d leg(s) sent without one",
        missing,
        checked,
        len(posts),
        unsent,
    )


async def cmd_comments(
    args: argparse.Namespace, config, session: aiohttp.ClientSession
):
    """List viewer comments on a published record's posts (REQ-PUB-167).

    Read-only. The operator picks one to answer with a reply video.
    """
    outputs_dir = args.outputs_dir
    platforms = [args.platform] if args.platform else None
    posts = record_posts(args.record_id, outputs_dir, platforms)
    if not posts:
        logger.error(
            "No published post recorded for %s%s in %s",
            args.record_id,
            f" on {args.platform}" if args.platform else "",
            outputs_dir,
        )
        sys.exit(1)

    publisher = _create_publisher_from_config(config, session)
    if not await publisher.authenticate():
        logger.error("Authentication failed - check your API key")
        sys.exit(1)

    for result in await list_viewer_comments(publisher, posts, args.limit):
        if result.skipped:
            logger.info("%s: skipped, %s", result.platform, result.skipped)
            continue
        logger.info("%s: %d viewer comment(s)", result.platform, len(result.comments))
        for comment in result.comments:
            logger.info(
                "  %s  %s: %s",
                comment.comment_id,
                comment.author or "(no handle)",
                comment.text,
            )


async def _authenticated_publisher(config, session: aiohttp.ClientSession):
    publisher = _create_publisher_from_config(config, session)
    if not await publisher.authenticate():
        logger.error("Authentication failed - check your API key")
        sys.exit(1)
    return publisher


async def cmd_inbox_comments(
    args: argparse.Namespace, config, session: aiohttp.ClientSession
) -> None:
    """List viewer comments no reply from the account follows (REQ-PUB-188).

    Read-only.
    """
    publisher = await _authenticated_publisher(config, session)
    checked_at = datetime.now(UTC)
    listing = await list_unanswered(
        publisher, config.engagement_config, checked_at, args.platform
    )
    if args.json:
        print(listing_json(listing, checked_at))
        return
    logger.info("%d unanswered viewer comment(s)", len(listing.comments))
    for c in listing.comments:
        logger.info(
            "  %s %s post=%s comment=%s%s %s: %s",
            c.created_at,
            c.platform,
            c.post_id,
            c.comment_id,
            f" (reply in {c.parent_id})" if c.parent_id else "",
            c.author or "(no handle)",
            c.text,
        )
    for platform, reason in sorted(listing.skipped.items()):
        logger.warning("%s: not fully read, %s", platform, reason)


async def _account_for(publisher, platform: str, account_id: str | None) -> str:
    """The connected account to answer from: given, or the platform's only one."""
    if account_id:
        return account_id
    rows = (await publisher.list_connected_accounts()).get("accounts") or []
    ids = [
        str(row.get("_id") or row.get("id"))
        for row in rows
        if str(row.get("platform") or "").lower() == platform
    ]
    if len(ids) != 1:
        logger.error("%d connected %s accounts; pass --account-id", len(ids), platform)
        sys.exit(1)
    return ids[0]


async def cmd_inbox_reply(
    args: argparse.Namespace, config, session: aiohttp.ClientSession
) -> None:
    """Answer one viewer comment once, guarded (REQ-PUB-189 to REQ-PUB-194).

    Exit codes: 0 sent (or a clean dry run), 2 sent but not read back,
    3 refused by a guard.
    """
    publisher = await _authenticated_publisher(config, session)
    account_id = await _account_for(publisher, args.platform, args.account_id)
    log_path = durable_state_path(args.outputs_dir, ACTIONS_LOG)
    try:
        result = await inbox_reply(
            publisher,
            config.engagement_config,
            log_path,
            platform=args.platform,
            account_id=account_id,
            post_id=args.post,
            comment_id=args.comment,
            text=args.text,
            dry_run=args.dry_run,
        )
    except ReplyRefusedError as exc:
        logger.error("Refused: %s", exc)
        sys.exit(3)
    except ReplyUnconfirmedError as exc:
        logger.error("%s", exc)
        sys.exit(2)
    if result.status == "dry-run":
        logger.info(
            "Dry run: every guard passed; would reply to %s on %s%s",
            result.comment.comment_id,
            args.platform,
            f" after waiting {result.waited_sec:.0f}s" if result.waited_sec else "",
        )
        return
    logger.info("Reply posted and read back: %s", result.reply_id)


async def cmd_inbox_moderate(
    args: argparse.Namespace, config, session: aiohttp.ClientSession
) -> None:
    """Hide, unhide, hold or release one comment (REQ-PUB-192).

    Exit codes: 0 sent (or a clean dry run), 3 refused by a guard.
    """
    action = args.inbox_command
    if action == "hold" and args.release:
        action = "release"
    publisher = await _authenticated_publisher(config, session)
    account_id = await _account_for(publisher, args.platform, args.account_id)
    try:
        result = await moderate(
            publisher,
            durable_state_path(args.outputs_dir, ACTIONS_LOG),
            action=action,
            platform=args.platform,
            account_id=account_id,
            post_id=args.post,
            comment_id=args.comment,
            dry_run=args.dry_run,
        )
    except ReplyRefusedError as exc:
        logger.error("Refused: %s", exc)
        sys.exit(3)
    if result.status == "dry-run":
        logger.info(
            "Dry run: every guard passed; would %s %s on %s",
            action,
            args.comment,
            args.platform,
        )
        return
    logger.info("%s sent for %s on %s", action, args.comment, args.platform)


async def cmd_inbox_dms(
    args: argparse.Namespace, config, session: aiohttp.ClientSession
) -> None:
    """List conversations whose last message is the other person's (REQ-PUB-195).

    Read-only.
    """
    publisher = await _authenticated_publisher(config, session)
    checked_at = datetime.now(UTC)
    listing = await list_waiting(
        publisher, config.engagement_config, checked_at, args.platform
    )
    if args.json:
        print(dms_json(listing, checked_at))
        return
    logger.info("%d conversation(s) waiting on the account", len(listing.conversations))
    for c in listing.conversations:
        last = c.messages[-1]
        logger.info(
            "  %s %s conversation=%s %s (%.1fh left): %s",
            last.created_at,
            c.platform,
            c.conversation_id,
            c.participant or "(no handle)",
            c.hours_left,
            last.text or f"[{len(last.attachments)} attachment(s)]",
        )
    for platform, reason in sorted(listing.skipped.items()):
        logger.warning("%s: not fully read, %s", platform, reason)


async def cmd_inbox_dm_write(
    args: argparse.Namespace, config, session: aiohttp.ClientSession
) -> None:
    """Answer one conversation or react to one message (REQ-PUB-196, 198).

    Exit codes: 0 sent (or a clean dry run), 2 sent but not read back,
    3 refused by a guard.
    """
    publisher = await _authenticated_publisher(config, session)
    account_id = await _account_for(publisher, args.platform, args.account_id)
    log_path = durable_state_path(args.outputs_dir, ACTIONS_LOG)
    try:
        if args.inbox_command == "dm-reply":
            result = await dm_reply(
                publisher,
                config.engagement_config,
                log_path,
                platform=args.platform,
                account_id=account_id,
                conversation_id=args.conversation,
                text=args.text,
                dry_run=args.dry_run,
            )
        else:
            result = await dm_react(
                publisher,
                log_path,
                platform=args.platform,
                account_id=account_id,
                conversation_id=args.conversation,
                message_id=args.message,
                emoji=args.emoji,
                dry_run=args.dry_run,
            )
    except ReplyRefusedError as exc:
        logger.error("Refused: %s", exc)
        sys.exit(3)
    except ReplyUnconfirmedError as exc:
        logger.error("%s", exc)
        sys.exit(2)
    if result.status == "dry-run":
        logger.info(
            "Dry run: every guard passed; would %s in %s on %s%s",
            args.inbox_command,
            args.conversation,
            args.platform,
            f" after waiting {result.waited_sec:.0f}s" if result.waited_sec else "",
        )
        return
    if args.inbox_command == "dm-reply":
        logger.info("Message sent and read back: %s", result.message_id)
    else:
        logger.info("Reaction sent to %s", result.message_id)


async def cmd_inbox_changes(
    args: argparse.Namespace, config, session: aiohttp.ClientSession
) -> None:
    """Report what changed in the provider inbox since the last look.

    Read-only (REQ-PUB-182 to REQ-PUB-187); `--save` writes only the local
    state file.
    """
    publisher = _create_publisher_from_config(config, session)
    if not await publisher.authenticate():
        logger.error("Authentication failed - check your API key")
        sys.exit(1)

    checked_at = datetime.now(UTC)
    previous = load_state(args.since_state) if args.since_state else {}
    results = await check_changes(publisher, checked_at, known=previous)
    if args.since_state:
        compare(results, previous)
        if args.save:
            save_state(args.since_state, results, previous)

    if args.json:
        print(to_json(results, checked_at))
    else:
        for result in results:
            logger.info("%s", format_line(result))
    if all(r.signature is None for r in results):
        # REQ-PUB-186: nothing read is a failure, not an all-clear.
        logger.error("No platform could be read from the inbox")
        sys.exit(1)


async def cmd_link_in_bio_latest(
    args: argparse.Namespace, config, session: aiohttp.ClientSession
):
    """Point the pinned latest-video link at the newest live video once.

    Runs the sweep's update on its own (REQ-PUB-207); `--dry-run` reads both
    sides and prints the change without editing the entry.
    """
    from src.publisher.link_in_bio.latest import update_latest_link
    from src.publisher.link_in_bio.manager import create_link_in_bio_provider

    cfg = config.link_in_bio_config
    if not cfg.latest.enabled:
        logger.error("link_in_bio.latest.enabled is off; nothing to update")
        sys.exit(1)
    publisher = _create_publisher_from_config(config, session)
    if not await publisher.authenticate():
        logger.error("Authentication failed - check your API key")
        sys.exit(1)
    outcome = await update_latest_link(
        publisher,
        create_link_in_bio_provider(cfg.provider),
        cfg,
        args.outputs_dir,
        dry_run=args.dry_run,
    )
    if outcome == "no-link-id":
        sys.exit(1)


async def cmd_verify_delivery(
    args: argparse.Namespace, config, session: aiohttp.ClientSession
):
    """Sweep recent posts for silently-failed platform legs.

    Zernio leaves a post ``partial`` when one platform fails at publish time
    and flags it nowhere. This WARNs on every partial/failed recent post with
    its failing platform and error. Fix a flagged post with
    ``posts.retry(post_id)`` (re-publishes only the failed leg, no re-render).
    """
    publisher = _create_publisher_from_config(config, session)
    if not await publisher.authenticate():
        logger.error("Authentication failed - check your API key")
        sys.exit(1)

    results = await sweep_partial_posts(publisher, args.limit)
    product_map = _load_product_map(args.outputs_dir)
    logger.info("Swept %d recent post(s) for incomplete delivery", args.limit)

    for post in results:
        product = product_map.get(post.post_id, post.post_id)
        legs = (
            ", ".join(
                f"{leg.platform} ({leg.error_category or leg.status})"
                for leg in post.failed_legs
            )
            if post.failed_legs
            else "no per-leg detail"
        )
        logger.warning(
            "Delivery incomplete: %s post %s status=%s failing: %s",
            product,
            post.post_id,
            post.top_status,
            legs,
        )
        for leg in post.failed_legs:
            if leg.error_message:
                logger.warning("  %s error: %s", leg.platform, leg.error_message)
    logger.info("Delivery sweep: %d post(s) with failed/partial delivery", len(results))
    if results:
        logger.info(
            "Retry a failed leg with posts.retry(<post_id>): re-publishes only "
            "the failed platform from Zernio's CDN, no re-render"
        )


async def cmd_single(args: argparse.Namespace, config, session: aiohttp.ClientSession):
    """Execute single video publish command.

    Args:
    ----
        args: Parsed command-line arguments
        config: PublisherConfig instance
        session: aiohttp ClientSession

    """
    with log_context(product_id=args.product_id):
        product_id = args.product_id
        outputs_dir = args.outputs_dir
        product_dir = outputs_dir / product_id

        if not product_dir.exists():
            logger.error("Product directory not found: %s", product_dir)
            sys.exit(1)

        if not args.platforms:
            args.platforms = list(config.default_platforms)

        # Link-in-bio enablement (CLI flags override config)
        link_in_bio_enabled = config.link_in_bio_config.enabled
        if getattr(args, "no_link_in_bio", False):
            link_in_bio_enabled = False
        elif getattr(args, "link_in_bio", None):
            link_in_bio_enabled = True

        # A fully-published product needs no video or upload: keep its bio link
        # fresh and exit. This also works after cleanup removed the rendered
        # video (only data.json is needed for the link).
        if not args.force and all(
            is_already_published(product_id, p.value, outputs_dir)
            for p in args.platforms
        ):
            logger.warning(
                "Product %s already published to all requested platforms. "
                "Use --force to republish.",
                product_id,
            )
            if link_in_bio_enabled:
                await update_link_in_bio_safe(
                    product_id,
                    outputs_dir,
                    replace(config.link_in_bio_config, enabled=True),
                )
            return

        # Auto-discover video file. If profiles are configured, prefer the
        # render for the first platform in the list. The unified upload path
        # uses one file for all platforms; full per-platform uploads are a
        # follow-up after multi-profile renders ship.
        from src.publisher.video_selector import select_video_for_platform

        first_platform = (
            args.platforms[0].value
            if hasattr(args.platforms[0], "value")
            else str(args.platforms[0])
        )
        video_path = select_video_for_platform(
            product_dir, product_id, first_platform, config.profiles
        )
        if video_path is None:
            logger.error("No video files found in %s", product_dir)
            sys.exit(1)
        logger.info("Auto-discovered video: %s", video_path.name)

        logger.info("Publishing single video: %s", video_path.name)
        logger.info("Target platforms: %s", [p.value for p in args.platforms])

        publisher = _create_publisher_from_config(config, session)

        try:
            # Authenticate
            is_authenticated = await publisher.authenticate()
            if not is_authenticated:
                logger.error("Authentication failed - check your API key")
                sys.exit(1)

            # Get accounts for mapping
            accounts = await publisher.get_accounts()
            if not accounts:
                logger.error("No connected accounts found")
                sys.exit(1)

            # Auto-discover next slot if --schedule not provided (and not --immediate)
            schedule_time: datetime | None = None
            if args.schedule:
                try:
                    schedule_time = resolve_schedule_time(
                        args.schedule, config.schedule_config.timezone
                    )
                except ValueError as e:
                    logger.error("%s", e)
                    sys.exit(1)
            slot_index: int | None = None
            schedule_mgr: ScheduleManager | None = None
            if not schedule_time and not args.immediate:
                logger.info("Auto-discovering next available schedule slot...")
                schedule_mgr = ScheduleManager(
                    schedule_path=_schedule_path(args), config=config.schedule_config
                )
                slots = config.schedule_config.slots
                if not slots:
                    logger.error("No recurring slots configured for auto-discovery")
                    sys.exit(1)

                # The same read `schedule` and the batch make: the provider's
                # posts and the local schedule, as one set.
                now = datetime.now(UTC)
                occupied_slot_times = await schedule_mgr.build_occupancy(publisher, now)
                try:
                    schedule_time, slot_index = schedule_mgr.next_free_slot(
                        product_id,
                        now,
                        0,
                        occupied_slot_times,
                        schedule_mgr.kind_of(product_id, outputs_dir),
                    )
                except NoSlotForKindError as e:
                    logger.error("%s; pass --schedule or add the kind to a slot", e)
                    sys.exit(1)
                except ValueError:
                    logger.error("Could not find available slot within search range")
                    sys.exit(1)
                logger.info("Found available slot: %s", schedule_time.isoformat())
                arm_name = schedule_mgr.arm_name_at(schedule_time)
                if arm_name:
                    logger.info("Posting-time arm: %s", arm_name)

            if schedule_time:
                logger.info("Scheduled time: %s", schedule_time)
            else:
                logger.info("Publishing immediately")

            # Upload video
            logger.info("Uploading video...")
            media_url = await publisher.upload_media(video_path)
            logger.info("Upload complete: %s", media_url)

            # Build platforms list (filter duplicates and validate accounts)
            wanted: list[Platform] = []
            skipped_already_published = False
            for platform in args.platforms:
                # Check for duplicates (unless --force)
                if not args.force and is_already_published(
                    product_id, platform.value, outputs_dir
                ):
                    logger.warning(
                        "Product %s already published to %s. Use --force to republish.",
                        product_id,
                        platform.value,
                    )
                    skipped_already_published = True
                    continue
                wanted.append(platform)

            platforms_to_publish, missing = accounts_for_platforms(wanted, accounts)
            for platform in missing:
                logger.warning("No connected account for %s, skipping", platform.value)

            if not platforms_to_publish:
                logger.warning("No platforms to publish to after filtering")
                # The product is already live; make sure its bio link exists so
                # `single <id>` on a published product isn't a link-in-bio no-op.
                if skipped_already_published and link_in_bio_enabled:
                    await update_link_in_bio_safe(
                        product_id,
                        outputs_dir,
                        replace(config.link_in_bio_config, enabled=True),
                    )
                await run_delivery_sweep(
                    publisher,
                    config.delivery_sweep_config,
                    args.outputs_dir,
                    config.link_in_bio_config,
                )
                return

            # Publish (unified or platform-specific mode)
            from src.publisher.publish_modes import publish_product

            platform_specific = (
                getattr(args, "platform_specific", False)
                or config.use_platform_specific_content
            )

            disclosure_phrase = _disclosure_phrase(config)
            publish_results = await publish_product(
                publisher=publisher,
                media_id=media_url,
                product_id=product_id,
                platforms=platforms_to_publish,
                outputs_dir=outputs_dir,
                platform_specific=platform_specific,
                schedule_time=schedule_time,
                disclosure_phrase=disclosure_phrase,
            )

            # Record successful publish for each result
            _record_publish_results(
                product_id,
                publish_results,
                platforms_to_publish,
                outputs_dir,
                # Only a slot the command found carries an arm.
                time_arm=(
                    schedule_mgr.arm_name_at(schedule_time)
                    if schedule_mgr is not None
                    and schedule_time is not None
                    and slot_index is not None
                    else None
                ),
            )

            # A scheduled post also goes into the local schedule, so `calendar`
            # sees it. An explicit --schedule reaches here with no manager yet.
            if schedule_time:
                if schedule_mgr is None:
                    schedule_mgr = ScheduleManager(
                        schedule_path=_schedule_path(args),
                        config=config.schedule_config,
                    )
                record_scheduled_posts(
                    product_id,
                    publish_results,
                    platforms_to_publish,
                    schedule_time,
                    slot_index,
                    schedule_mgr,
                )

            logger.info("Single video publishing complete")

            # Add to published products registry
            try:
                add_to_registry(product_id, outputs_dir)
            except Exception as exc:
                logger.warning("Failed to update product registry: %s", exc)

            # Link-in-bio update if enabled (flags resolved above)
            if link_in_bio_enabled:
                await update_link_in_bio_safe(
                    product_id,
                    outputs_dir,
                    replace(config.link_in_bio_config, enabled=True),
                )

            # Automatic cleanup if enabled
            if config.cleanup_config.enabled and not args.no_cleanup:
                logger.info("Running automatic cleanup...")

                try:
                    cleanup_mgr = CleanupManager(
                        outputs_dir=outputs_dir,
                        config=config.cleanup_config,
                        publisher=publisher,
                    )

                    cleanup_result = await cleanup_mgr.cleanup(
                        product_id=product_id,
                        platforms=args.platforms,
                        dry_run=False,
                    )

                    if cleanup_result["success"]:
                        logger.info("Cleanup complete: %s", cleanup_result["message"])
                        disk_freed = cleanup_result["disk_freed"]
                        if isinstance(disk_freed, int) and disk_freed > 0:
                            logger.info(
                                "  Disk space freed: %s", format_bytes(disk_freed)
                            )
                    else:
                        logger.warning("Cleanup skipped: %s", cleanup_result["message"])

                except Exception as cleanup_error:
                    logger.warning(
                        "Cleanup failed but publish was successful: %s", cleanup_error
                    )

            elif args.no_cleanup:
                logger.info("Cleanup disabled via --no-cleanup flag")
            else:
                logger.debug("Cleanup not configured in config file")

            # Trim the Vercel Blob upload store (non-blocking)
            await run_blob_retention(publisher, config.blob_retention_config)

            # Sweep recent posts for silently-failed legs (non-blocking)
            await run_delivery_sweep(
                publisher,
                config.delivery_sweep_config,
                args.outputs_dir,
                config.link_in_bio_config,
            )

        except Exception as e:
            logger.error("Failed to publish video: %s", e, exc_info=args.debug)
            sys.exit(1)


def _log_slot_kinds(slots) -> None:
    """List each recurring slot with its kinds and posting-time arms.

    Nothing is listed while no slot names a kind or an arm.
    """
    if not any(slot.kinds or slot.time_arms for slot in slots):
        return
    for index, slot in enumerate(slots):
        logger.info(
            "Slot %d: %s %s %s, kinds: %s",
            index,
            slot.day_of_week,
            slot.time,
            slot.timezone,
            ", ".join(slot.kinds) or "any",
        )
        if slot.time_arms:
            logger.info(
                "Slot %d time arms: %s",
                index,
                ", ".join(f"{arm.name} {arm.time}" for arm in slot.time_arms),
            )


async def cmd_calendar(
    args: argparse.Namespace, config, session: aiohttp.ClientSession
):
    """Execute calendar list command.

    Args:
    ----
        args: Parsed command-line arguments
        config: PublisherConfig instance
        session: aiohttp ClientSession

    """
    logger.info("Listing scheduled posts...")

    # Create schedule manager
    schedule_mgr = ScheduleManager(schedule_path=_schedule_path(args))
    _log_slot_kinds(config.schedule_config.slots)

    # The local file is only as current as the paths that write it. Show
    # the provider's own count beside it so a gap is visible rather than
    # reported as "nothing scheduled".
    now = datetime.now(UTC)
    local_upcoming = len(schedule_mgr.list_scheduled(date_from=now))
    publisher = _create_publisher_from_config(config, session)
    provider_upcoming = await _provider_upcoming_count(publisher)
    if provider_upcoming is None:
        logger.warning(
            "Provider unreachable; the %d upcoming post(s) below are local "
            "state only and may be incomplete",
            local_upcoming,
        )
    elif provider_upcoming != local_upcoming:
        logger.warning(
            "Provider holds %d upcoming post(s); local state holds %d. The "
            "list below is local state and is missing %d",
            provider_upcoming,
            local_upcoming,
            max(provider_upcoming - local_upcoming, 0),
        )
    else:
        logger.info(
            "Provider and local state agree: %d upcoming post(s)", provider_upcoming
        )

    # Parse date filters if provided
    date_from = None
    date_to = None

    if args.date_from:
        try:
            date_from = datetime.fromisoformat(args.date_from)
            if date_from.tzinfo is None:
                date_from = date_from.replace(tzinfo=UTC)
        except ValueError as e:
            logger.error("Invalid date-from format: %s", e)
            sys.exit(1)

    if args.date_to:
        try:
            date_to = datetime.fromisoformat(args.date_to)
            if date_to.tzinfo is None:
                date_to = date_to.replace(tzinfo=UTC)
        except ValueError as e:
            logger.error("Invalid date-to format: %s", e)
            sys.exit(1)

    # List scheduled posts
    entries = schedule_mgr.list_scheduled(
        platform=args.platform,
        status=args.status,
        date_from=date_from,
        date_to=date_to,
    )

    if not entries:
        logger.info("No scheduled posts found")
        return

    logger.info("Found %d scheduled post(s):", len(entries))

    for entry in entries:
        logger.info("Product: %s", entry.product_id)
        logger.info("Scheduled: %s (UTC)", entry.scheduled_time.isoformat())
        logger.info("Platforms: %s", ", ".join([p.value for p in entry.platforms]))
        logger.info("Status: %s", entry.status)
        if entry.post_id:
            logger.info("Post ID: %s", entry.post_id)
        if entry.slot_index is not None:
            logger.info("Slot Index: %d", entry.slot_index)


async def cmd_schedule_auto(
    args: argparse.Namespace, config, session: aiohttp.ClientSession
):
    """Execute schedule command (calendar slots or immediate).

    Handles both scheduled and immediate publishing. When --immediate is set,
    delegates to BatchPublisher for direct publishing with stagger delays.
    Otherwise uses ScheduleManager to assign calendar slots.

    Args:
    ----
        args: Parsed command-line arguments
        config: PublisherConfig instance
        session: aiohttp ClientSession

    """
    immediate = getattr(args, "immediate", False)
    mode = "IMMEDIATE PUBLISH" if immediate else "AUTO-SCHEDULING"

    logger.info("%s mode", mode)
    logger.info("Target platforms: %s", [p.value for p in args.platforms])
    logger.info("Outputs directory: %s", args.outputs_dir)
    if getattr(args, "dry_run", False):
        logger.info("DRY RUN MODE - nothing will be published or scheduled")
        if immediate:
            # The immediate path has no preview of its own, and it used to
            # ignore the flag and publish. Answered from disk, before the
            # provider is contacted at all.
            if getattr(args, "retry_failed", False):
                queued = get_retry_queue(args.outputs_dir)
                product_ids = [item["product_id"] for item in queued]
            else:
                videos = _scan_and_filter_videos(args, config)
                product_ids = [video.parent.name for video in videos]
            for product_id in product_ids:
                logger.info("[DRY RUN] Would publish %s now", product_id)
            return

    # Create publisher and authenticate
    publisher = _create_publisher_from_config(config, session)

    try:
        is_authenticated = await publisher.authenticate()
        if not is_authenticated:
            logger.error("Authentication failed - check your API key")
            sys.exit(1)

        logger.info("Authentication successful")

        # Immediate mode: delegate to BatchPublisher
        if immediate:
            await _run_immediate_batch(args, config, publisher)
            return

        # Scheduled mode: scan, filter, and assign calendar slots
        unpublished_videos = _scan_and_filter_videos(args, config)

        # Sweep before the early return: a run with nothing new to schedule
        # is the day earlier posts fire, which is what the sweep is for.
        if not args.dry_run:
            await run_delivery_sweep(
                publisher,
                config.delivery_sweep_config,
                args.outputs_dir,
                config.link_in_bio_config,
            )

        if not unpublished_videos:
            return

        schedule_mgr = ScheduleManager(
            schedule_path=_schedule_path(args), config=config.schedule_config
        )
        # `--no-cleanup` says "do not clean up", which is not the same as
        # "no config supplied". `auto_schedule` reads `None` as the latter and
        # substitutes a default `CleanupConfig()` whose `enabled` is True, so
        # the flag was a no-op and a scheduled run cleaned up anyway.
        cleanup_config = (
            replace(config.cleanup_config, enabled=False)
            if args.no_cleanup
            else config.cleanup_config
        )

        summary = await schedule_mgr.auto_schedule(
            videos=unpublished_videos,
            platforms=args.platforms,
            publisher=publisher,
            start_slot=0,
            dry_run=args.dry_run,
            cleanup_config=cleanup_config,
            outputs_dir=args.outputs_dir,
            auto_resolve=getattr(args, "auto_resolve", False),
            force=getattr(args, "force", False),
            link_in_bio_config=_link_in_bio_config(args, config),
            disclosure_phrase=_disclosure_phrase(config),
        )

        logger.info("--- PUBLISHER SUMMARY ---")
        logger.info(
            "Products: %d attempted, %d scheduled, %d failed, %d skipped",
            len(unpublished_videos),
            summary["scheduled"],
            summary["failed"],
            summary["skipped"],
        )
        if summary.get("conflicts_resolved", 0) > 0:
            logger.info("Conflicts auto-resolved: %d", summary["conflicts_resolved"])
        logger.info("---")

        if not args.dry_run and summary["scheduled"] > 0:
            # Blob retention was documented on every publish path but ran
            # only on `single` and the immediate batch. The delivery sweep
            # for this path ran above, before the empty-scan return.
            await run_blob_retention(publisher, config.blob_retention_config)

        if args.dry_run:
            logger.info(
                "[DRY RUN] No actual scheduling occurred - "
                "run without --dry-run to schedule"
            )

        if summary["failed"] > 0:
            sys.exit(1)

    except Exception as e:
        logger.error("Publishing failed: %s", e, exc_info=args.debug)
        sys.exit(1)


def _scan_and_filter_videos(
    args: argparse.Namespace, config: Any | None = None
) -> list[Path]:
    """Scan outputs dir for videos, optionally filtering published ones.

    Args:
    ----
        args: Parsed CLI args (needs outputs_dir, force, platforms)
        config: Loaded publisher config, for the per-platform render profile

    Returns:
    -------
        List of video file paths to process

    """
    logger.info("Scanning %s for videos...", args.outputs_dir)
    video_paths = []

    # One video per product, not one per file. A product rendered under a
    # second profile keeps both files, and taking each of them scheduled the
    # same product twice -- two posts on different days, each carrying a
    # different render, burning two slots. `single` has always resolved one
    # video per product; this makes the two paths agree.
    # The configured per-platform profile decides which render goes out, so
    # the scanner has to consult it too. Reading only the alphabetically
    # first file sent a different cut than `single` would have chosen.
    profiles = getattr(config, "profiles", None)
    first_platform = ""
    platform_args = getattr(args, "platforms", None)
    if platform_args:
        first = platform_args[0]
        first_platform = getattr(first, "value", str(first))

    for product_dir in sorted(args.outputs_dir.iterdir()):
        if not product_dir.is_dir():
            continue
        renders = sorted(product_dir.glob("video_*.mp4"))
        if not renders:
            continue
        chosen = sole_render_for_product(product_dir, profiles, first_platform)
        if chosen is None:
            continue
        video_paths.append(chosen)
        if len(renders) > 1:
            ignored = [r.name for r in renders if r != chosen]
            logger.info(
                "%s has %d renders; scheduling %s and ignoring %s",
                product_dir.name,
                len(renders),
                chosen.name,
                ", ".join(ignored),
            )

    if not video_paths:
        logger.warning("No video files found in %s", args.outputs_dir)
        return []

    logger.info("Found %d video(s)", len(video_paths))

    if getattr(args, "force", False):
        logger.info("Force mode - including already published videos")
        return video_paths

    logger.info("Filtering already published videos...")
    unpublished = []

    for video_path in video_paths:
        product_id = video_path.parent.name

        already_published = all(
            is_already_published(product_id, platform.value, args.outputs_dir)
            for platform in args.platforms
        )

        if not already_published:
            unpublished.append(video_path)
        else:
            logger.debug(
                "Skipping %s - already published to all target platforms",
                product_id,
            )

    if not unpublished:
        logger.info("No unpublished videos to process")
        return []

    logger.info("Found %d unpublished video(s) ready to process", len(unpublished))
    return unpublished


def _link_in_bio_config(args: argparse.Namespace, config):
    """The configured link-in-bio settings, with this run's flag applied."""
    cfg = config.link_in_bio_config
    # `is True`: the flags are store_true, so anything else is "not passed".
    if getattr(args, "no_link_in_bio", None) is True:
        return replace(cfg, enabled=False)
    if getattr(args, "link_in_bio", None) is True:
        return replace(cfg, enabled=True)
    return cfg


def _disclosure_phrase(config) -> str | None:
    """The affiliate program phrase, or None when the setting is off."""
    disc_cfg = config.affiliate_disclosure_config
    return disc_cfg.phrase if disc_cfg.enabled else None


async def _run_immediate_batch(
    args: argparse.Namespace,
    config,
    publisher,
) -> None:
    """Run immediate batch publishing via BatchPublisher.

    Args:
    ----
        args: Parsed CLI args
        config: PublisherConfig instance
        publisher: Authenticated publisher instance

    """
    batch_publisher = BatchPublisher(
        publisher=publisher,
        outputs_dir=args.outputs_dir,
        platforms=args.platforms,
        profiles=getattr(config, "profiles", None),
        stagger_delay_min=config.stagger_delay_min,
        stagger_delay_max=config.stagger_delay_max,
        fail_fast=getattr(args, "fail_fast", False),
        retry_failed=getattr(args, "retry_failed", False),
        link_in_bio_config=_link_in_bio_config(args, config),
        force=getattr(args, "force", False),
        disclosure_phrase=_disclosure_phrase(config),
    )

    summary = await batch_publisher.publish_batch()

    # Automatic cleanup if enabled
    if config.cleanup_config.enabled and not args.no_cleanup and summary.successful > 0:
        logger.info("Running automatic cleanup for successfully published products...")

        try:
            cleanup_mgr = CleanupManager(
                outputs_dir=args.outputs_dir,
                config=config.cleanup_config,
                publisher=publisher,
            )

            cleanup_summary = await cleanup_mgr.cleanup_all(
                platforms=args.platforms,
                dry_run=False,
            )

            logger.info("Cleanup complete")
            logger.info("  Products cleaned: %d", cleanup_summary["cleaned"])
            logger.info("  Products skipped: %d", cleanup_summary["skipped"])
            logger.info(
                "  Total disk space freed: %s",
                format_bytes(cleanup_summary["disk_freed"]),
            )

        except Exception as cleanup_error:
            logger.warning(
                "Cleanup failed but publishing was successful: %s",
                cleanup_error,
            )

    elif args.no_cleanup:
        logger.info("Cleanup disabled via --no-cleanup flag")
    elif summary.successful == 0:
        logger.debug("No successful publishes - skipping cleanup")
    else:
        logger.debug("Cleanup not configured in config file")

    # Trim the Vercel Blob upload store (non-blocking)
    if summary.successful > 0:
        await run_blob_retention(publisher, config.blob_retention_config)

    # Sweep recent posts for silently-failed legs (non-blocking)
    await run_delivery_sweep(
        publisher,
        config.delivery_sweep_config,
        args.outputs_dir,
        config.link_in_bio_config,
    )

    if summary.failed > 0:
        sys.exit(1)


def format_bytes(bytes_value: int | float) -> str:
    """Format bytes to human-readable string (KB, MB, GB).

    Args:
    ----
        bytes_value: Size in bytes

    Returns:
    -------
        Formatted string (e.g., "1.5 GB")

    """
    value = float(bytes_value)
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if value < 1024.0:
            return f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{value:.2f} PB"


async def cmd_cleanup(args: argparse.Namespace, config, session: aiohttp.ClientSession):
    """Execute cleanup command.

    Args:
    ----
        args: Parsed command-line arguments
        config: PublisherConfig instance
        session: aiohttp ClientSession

    """
    logger.info("Cleanup mode")

    # Validate --all requires --confirm (unless dry-run)
    if args.all and not args.confirm and not args.dry_run:
        logger.error(
            "ERROR: --all mode requires --confirm flag to prevent accidental deletion"
        )
        logger.info("Use: --all --confirm (or add --dry-run to preview)")
        sys.exit(1)

    if args.dry_run:
        logger.info("DRY RUN MODE - No actual deletion will occur")

    # Determine platforms
    if args.platforms:
        platforms = [Platform[p.upper()] for p in args.platforms]
    else:
        # Use default platforms from config
        platforms = config.default_platforms or [
            Platform.YOUTUBE,
            Platform.TIKTOK,
            Platform.INSTAGRAM,
        ]

    logger.info("Target platforms: %s", [p.value for p in platforms])
    logger.info("Outputs directory: %s", args.outputs_dir)

    # Create publisher
    publisher = _create_publisher_from_config(config, session)

    try:
        # Authenticate
        is_authenticated = await publisher.authenticate()
        if not is_authenticated:
            logger.error("Authentication failed - check your API key")
            sys.exit(1)

        logger.info("Authentication successful")

        # Create cleanup manager
        cleanup_mgr = CleanupManager(
            outputs_dir=args.outputs_dir,
            config=config.cleanup_config,
            publisher=publisher,
        )

        if args.product_id:
            # Single product cleanup
            logger.info("Cleaning up product: %s", args.product_id)

            result = await cleanup_mgr.cleanup(
                product_id=args.product_id,
                platforms=platforms,
                dry_run=args.dry_run,
            )

            if result["success"]:
                logger.info("%s", result["message"])
                disk_freed = result["disk_freed"]
                if isinstance(disk_freed, int) and disk_freed > 0:
                    logger.info("  Disk space freed: %s", format_bytes(disk_freed))
            else:
                logger.warning("%s", result["message"])
                sys.exit(1)

        elif args.all:
            # Batch cleanup
            logger.info("Cleaning up all successfully published products...")

            summary = await cleanup_mgr.cleanup_all(
                platforms=platforms,
                dry_run=args.dry_run,
            )

            # Display summary
            logger.info("--- CLEANUP SUMMARY ---")
            logger.info(
                "Products: %d cleaned, %d skipped, %s freed",
                summary["cleaned"],
                summary["skipped"],
                format_bytes(summary["disk_freed"]),
            )
            logger.info("---")

            if args.dry_run:
                logger.info(
                    "[DRY RUN] No actual deletion occurred - "
                    "run without --dry-run to cleanup"
                )

    except Exception as e:
        logger.error("Cleanup failed: %s", e, exc_info=args.debug)
        sys.exit(1)


async def cmd_delete(args: argparse.Namespace, config, session: aiohttp.ClientSession):
    """Delete a post from Late.dev."""
    publisher = _create_publisher_from_config(config, session)

    try:
        # Authenticate
        is_authenticated = await publisher.authenticate()
        if not is_authenticated:
            logger.error("Authentication failed - check your API key")
            sys.exit(1)

        logger.info("Deleting post: %s", args.post_id)
        success = await publisher.delete_post(args.post_id)

        if success:
            logger.info("Successfully deleted post: %s", args.post_id)
            # Otherwise the local schedule keeps the freed slot taken. The post
            # is gone either way, so a failed write is a warning: exit 1 means
            # the provider refused (REQ-PUB-115).
            schedule_path = _schedule_path(args)
            try:
                ScheduleManager(
                    schedule_path=schedule_path, config=config.schedule_config
                ).remove_post(args.post_id)
            except OSError as e:
                logger.warning(
                    "Post %s deleted, but the local schedule was not updated "
                    "(%s): %s; rerun delete to free its slot",
                    args.post_id,
                    schedule_path,
                    e,
                )
        else:
            logger.error("Failed to delete post: %s", args.post_id)
            sys.exit(1)

    except Exception as e:
        logger.error("Delete failed: %s", e, exc_info=args.debug)
        sys.exit(1)


def cmd_registry(args: argparse.Namespace) -> None:
    """Manage published products registry."""
    outputs_dir = args.outputs_dir

    if args.rebuild:
        scan_dir = getattr(args, "scan_dir", None)
        count = rebuild_registry(outputs_dir, scan_dir=scan_dir)
        if count < 0:
            # The rebuild refused rather than emptying a registry it could not
            # read. Reporting success here would put an INFO line saying it
            # happened directly under the ERROR saying it did not.
            sys.exit(1)
        logger.info("Registry rebuilt: %d products in %s", count, outputs_dir)
    elif getattr(args, "summary", False):
        entries = load_registry(outputs_dir)
        counts = summarize_by_content_format(entries)
        logger.info("Registry: %d entries in %s", len(entries), outputs_dir)
        for arm, count in sorted(counts.items()):
            logger.info("  %-12s %d", arm, count)
    else:
        logger.error(
            "No action specified. Use --rebuild or --summary.",
        )
        sys.exit(1)


def cmd_records(args: argparse.Namespace, config) -> None:
    """List the records cleanup kept, or prune old ones (REQ-PUB-213)."""
    root = records_root(config.cleanup_config.archive_dir)
    if args.prune_days is None:
        records = list_records(root)
        for r in records:
            logger.info(
                "  %-40s %-10s %-10s %8.2f MB",
                r.record_id,
                r.kind or "unknown",
                r.kept_at.date().isoformat() if r.kept_at else "unknown",
                r.size_bytes / 1024 / 1024,
            )
        logger.info(
            "Records: %d in %s (%.2f MB)",
            len(records),
            root,
            sum(r.size_bytes for r in records) / 1024 / 1024,
        )
        return
    if args.prune_days < 0:
        logger.error("--prune-days must be 0 or more")
        sys.exit(1)
    if not args.confirm and not args.dry_run:
        logger.error("--prune-days needs --confirm, or --dry-run to preview")
        sys.exit(1)
    old = records_older_than(root, args.prune_days)
    for r in old:
        if args.dry_run:
            logger.info("[DRY RUN] Would remove record %s", r.record_id)
            continue
        try:
            shutil.rmtree(r.path)
        except OSError as e:
            logger.error("Could not remove record %s: %s", r.record_id, e)
            continue
        logger.info("Removed record %s", r.record_id)
    logger.info(
        "%s %d record(s) older than %d days",
        "Would remove" if args.dry_run else "Removed",
        len(old),
        args.prune_days,
    )


def build_argument_parser() -> argparse.ArgumentParser:
    """The publisher's command line, built apart from `main` so tests can parse."""
    parser = argparse.ArgumentParser(
        description="Late.dev Publisher - Publish videos to social media platforms",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Publish single product (auto-schedules to next available slot)
  python -m src.publisher.late single B0ABC123 --debug

  # Publish to specific platforms
  python -m src.publisher.late single B0ABC123 --platform youtube --platform tiktok

  # Republish a product already posted (bypass the duplicate guard; default is off)
  python -m src.publisher.late single B0ABC123 --force --debug

  # Schedule all unpublished videos to calendar slots
  python -m src.publisher.late schedule --dry-run --debug

  # Force-schedule already published products
  python -m src.publisher.late schedule --force --debug

  # Publish all videos immediately (no scheduling)
  python -m src.publisher.late schedule --immediate --debug

  # Retry failed items only
  python -m src.publisher.late schedule --immediate --retry-failed --debug

  # Use specific account (multi-account mode)
  python -m src.publisher.late --account secondary single B0ABC123

  # Did comments or messages change since the last check? (read-only)
  python -m src.publisher.late inbox changes --since-state inbox.json --save --json

  # Unanswered viewer comments, then one guarded reply (try it with --dry-run)
  python -m src.publisher.late inbox comments --json
  python -m src.publisher.late inbox reply --platform youtube --post VIDEO_ID \\
      --comment COMMENT_ID --text "Thanks for asking." --dry-run

  # Hide an Instagram comment; hold a YouTube one for review, then release it
  python -m src.publisher.late inbox hide --platform instagram --post POST_ID \\
      --comment COMMENT_ID --dry-run
  python -m src.publisher.late inbox hold --platform youtube --post VIDEO_ID \\
      --comment COMMENT_ID --release

  # Conversations waiting on the account, then one guarded answer
  python -m src.publisher.late inbox dms --json
  python -m src.publisher.late inbox dm-reply --platform instagram \\
      --conversation CONVERSATION_ID --text "Thanks for writing." --dry-run

  # Point the pinned latest-video link at the newest live video
  python -m src.publisher.late link-in-bio latest --dry-run
        """,
    )

    # Global argument for multi-account support
    parser.add_argument(
        "--account",
        type=str,
        metavar="NAME",
        help="Account name to use (from config/publisher.yaml accounts section)",
    )

    subparsers = parser.add_subparsers(dest="command", help="Command to execute")
    subparsers.required = True

    # list-accounts command
    list_parser = subparsers.add_parser(
        "list-accounts",
        help="List connected social media accounts",
    )
    list_parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug logging",
    )

    # single command
    single_parser = subparsers.add_parser(
        "single",
        help="Publish a single product (auto-discovers video, schedules to next slot)",
    )
    single_parser.add_argument(
        "product_id",
        type=str,
        help="Product ID (e.g., B00TF9E6XE) - video is auto-discovered from outputs/",
    )
    single_parser.add_argument(
        "--platform",
        action="append",
        dest="platforms",
        choices=["youtube", "tiktok", "instagram", "facebook", "twitter", "linkedin"],
        help="Target platform(s) (default: youtube, tiktok, instagram)",
    )
    single_parser.add_argument(
        "--schedule",
        type=str,
        metavar="DATETIME",
        help=(
            "Schedule for this time, ISO 8601 ('2025-01-20 14:00' or "
            "'2025-01-20T14:00:00+01:00'). A time without an offset is read in "
            "recurring_schedule.timezone. Without this, uses the next free slot"
        ),
    )
    single_parser.add_argument(
        "--immediate",
        action="store_true",
        help="Publish immediately (requires explicit flag to prevent accidents)",
    )
    single_parser.add_argument(
        "--force",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Republish even if already published (default: off; --force to republish)",
    )
    single_parser.add_argument(
        "--no-cleanup",
        action="store_true",
        help="Disable automatic cleanup after publish (default: cleanup enabled)",
    )
    single_parser.add_argument(
        "--link-in-bio",
        action="store_true",
        default=None,
        help="Enable link-in-bio update after publish (overrides config)",
    )
    single_parser.add_argument(
        "--no-link-in-bio",
        action="store_true",
        help="Disable link-in-bio update after publish (overrides config)",
    )
    single_parser.add_argument(
        "--platform-specific",
        action="store_true",
        help=(
            "Create separate posts per platform with optimized metadata. "
            "Default: single post for all platforms."
        ),
    )
    single_parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug logging",
    )

    # calendar command
    calendar_parser = subparsers.add_parser(
        "calendar",
        help="View scheduled posts calendar",
    )
    calendar_parser.add_argument(
        "action",
        nargs="?",
        default="list",
        choices=["list"],
        help="Calendar action (default: list)",
    )
    calendar_parser.add_argument(
        "--platform",
        help="Filter by platform (e.g., youtube, tiktok)",
    )
    calendar_parser.add_argument(
        "--status",
        choices=["pending", "scheduled", "failed"],
        help="Filter by status",
    )
    calendar_parser.add_argument(
        "--date-from",
        help="Start date filter (YYYY-MM-DD)",
    )
    calendar_parser.add_argument(
        "--date-to",
        help="End date filter (YYYY-MM-DD)",
    )
    calendar_parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug logging",
    )

    # schedule command
    schedule_parser = subparsers.add_parser(
        "schedule",
        help="Publish all videos (scheduled to calendar slots or immediately)",
    )
    schedule_parser.add_argument(
        "action",
        nargs="?",
        default="auto",
        choices=["auto"],
        help="Schedule action (default: auto)",
    )
    schedule_parser.add_argument(
        "--platform",
        action="append",
        dest="platforms",
        choices=["youtube", "tiktok", "instagram", "facebook", "twitter", "linkedin"],
        help="Target platform(s) (default: youtube, tiktok, instagram)",
    )
    schedule_parser.add_argument(
        "--outputs-dir",
        type=Path,
        default=None,
        help=(
            "Directory to scan for videos "
            "(default: OUTPUTS_DIR, else the repo outputs/)"
        ),
    )
    schedule_parser.add_argument(
        "--immediate",
        action="store_true",
        help="Publish immediately instead of scheduling to calendar slots",
    )
    schedule_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview scheduling without making changes",
    )
    schedule_parser.add_argument(
        "--no-cleanup",
        action="store_true",
        help="Disable automatic cleanup after publishing (default: cleanup enabled)",
    )
    schedule_parser.add_argument(
        "--auto-resolve",
        action="store_true",
        help="Automatically resolve slot conflicts by using first available",
    )
    schedule_parser.add_argument(
        "--link-in-bio",
        action="store_true",
        default=None,
        help="Enable link-in-bio updates after publish (overrides config)",
    )
    schedule_parser.add_argument(
        "--no-link-in-bio",
        action="store_true",
        help="Disable link-in-bio updates after publish (overrides config)",
    )
    schedule_parser.add_argument(
        "--force",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Include already published products (default: off; --force to include)",
    )
    schedule_parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop on first failure",
    )
    schedule_parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="Only retry previously failed items from the retry queue",
    )
    schedule_parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug logging",
    )

    # cleanup command
    cleanup_parser = subparsers.add_parser(
        "cleanup",
        help="Cleanup published product directories",
    )
    cleanup_group = cleanup_parser.add_mutually_exclusive_group(required=True)
    cleanup_group.add_argument(
        "--product-id",
        help="Clean up specific product by ID",
    )
    cleanup_group.add_argument(
        "--all",
        action="store_true",
        help="Clean up all successfully published products",
    )
    cleanup_parser.add_argument(
        "--platform",
        action="append",
        dest="platforms",
        choices=["youtube", "tiktok", "instagram", "facebook", "twitter", "linkedin"],
        help="Target platform(s) (default: all platforms)",
    )
    cleanup_parser.add_argument(
        "--outputs-dir",
        type=Path,
        default=None,
        help=(
            "Directory to scan for products "
            "(default: OUTPUTS_DIR, else the repo outputs/)"
        ),
    )
    cleanup_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview cleanup without deleting anything",
    )
    cleanup_parser.add_argument(
        "--confirm",
        action="store_true",
        help="Required for --all mode to prevent accidents",
    )
    cleanup_parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug logging",
    )

    records_parser = subparsers.add_parser(
        "records",
        help="List the render records cleanup kept, or prune old ones",
    )
    records_parser.add_argument(
        "--prune-days",
        type=int,
        default=None,
        metavar="N",
        help="Remove records kept more than N days ago",
    )
    records_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="With --prune-days, list what would be removed",
    )
    records_parser.add_argument(
        "--confirm",
        action="store_true",
        help="Required for --prune-days unless --dry-run",
    )
    records_parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug logging",
    )

    # delete command
    delete_parser = subparsers.add_parser(
        "delete",
        help="Delete a post from Late.dev",
    )
    delete_parser.add_argument(
        "post_id",
        help="The ID of the post to delete",
    )
    delete_parser.add_argument(
        "--outputs-dir",
        type=Path,
        default=None,
        help=(
            "Outputs root whose local schedule drops the post "
            "(default: OUTPUTS_DIR, else the repo outputs/)"
        ),
    )
    delete_parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug logging",
    )

    # registry command
    registry_parser = subparsers.add_parser(
        "registry",
        help="Manage published products registry (JSON + CSV)",
    )
    registry_parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Rebuild registry from all data.json files in outputs directory",
    )
    registry_parser.add_argument(
        "--summary",
        action="store_true",
        help="Count published products per content-format arm (one row per product)",
    )
    registry_parser.add_argument(
        "--outputs-dir",
        type=Path,
        default=None,
        help=(
            "Directory to save registry files "
            "(default: OUTPUTS_DIR, else the repo outputs/)"
        ),
    )
    registry_parser.add_argument(
        "--scan-dir",
        type=Path,
        default=None,
        help="Directory to scan for product data (default: same as --outputs-dir)",
    )
    registry_parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug logging",
    )

    analytics_parser = subparsers.add_parser(
        "analytics",
        help="Capture day-N views and a durability ratio per published post",
    )
    analytics_parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help=(
            "How many recent published posts to measure "
            "(default: analytics.limit in config/publisher.yaml)"
        ),
    )
    analytics_parser.add_argument(
        "--by-arm",
        action="store_true",
        help=(
            "Also report median day-2 and day-7 views by format arm, their "
            "ratio and the reach-test verdict"
        ),
    )
    analytics_parser.add_argument(
        "--since",
        type=_iso_date,
        default=None,
        help="With --by-arm, only posts published on or after DATE (YYYY-MM-DD)",
    )
    analytics_parser.add_argument(
        "--until",
        type=_iso_date,
        default=None,
        help="With --by-arm, only posts published on or before DATE (YYYY-MM-DD)",
    )
    analytics_parser.add_argument(
        "--rank-only",
        action="store_true",
        help="Rank stored metrics without fetching (no network)",
    )
    analytics_parser.add_argument(
        "--outputs-dir",
        type=Path,
        default=None,
        help=(
            "Outputs root; post_metrics.json lives under its state/ "
            "subdirectory (default: OUTPUTS_DIR, else the repo outputs/)"
        ),
    )
    analytics_parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug logging",
    )

    audience_parser = subparsers.add_parser(
        "audience",
        help="Print follow, share and watch rates for a date range (no network)",
    )
    audience_parser.add_argument(
        "--since", type=_iso_date, required=True, help="First day (YYYY-MM-DD)"
    )
    audience_parser.add_argument(
        "--until", type=_iso_date, required=True, help="Last day (YYYY-MM-DD)"
    )
    audience_parser.add_argument(
        "--outputs-dir",
        type=Path,
        default=None,
        help=(
            "Outputs root; audience_metrics.json lives under its state/ "
            "subdirectory (default: OUTPUTS_DIR, else the repo outputs/)"
        ),
    )
    audience_parser.add_argument(
        "--debug", action="store_true", help="Enable debug logging"
    )

    verify_parser = subparsers.add_parser(
        "verify-comments",
        help="Check that first comments landed on recent published posts",
    )
    verify_parser.add_argument(
        "--limit",
        type=int,
        default=25,
        help="Number of recent published posts to check (default: 25)",
    )
    verify_parser.add_argument(
        "--outputs-dir",
        type=Path,
        default=None,
        help="Directory holding publish_history.json for product names",
    )
    verify_parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug logging",
    )

    comments_parser = subparsers.add_parser(
        "comments",
        help="List viewer comments on a published record's posts",
    )
    comments_parser.add_argument(
        "record_id", help="The published record (product or topic id)"
    )
    comments_parser.add_argument(
        "--platform",
        choices=["youtube", "instagram", "tiktok"],
        default=None,
        help="One platform only (default: every platform the record went out on)",
    )
    comments_parser.add_argument(
        "--limit",
        type=int,
        default=20,
        help="Comments per platform (default: 20)",
    )
    comments_parser.add_argument(
        "--outputs-dir",
        type=Path,
        default=None,
        help="Directory holding the publish history (default: outputs)",
    )
    comments_parser.add_argument(
        "--debug", action="store_true", help="Enable debug logging"
    )

    inbox_parser = subparsers.add_parser(
        "inbox",
        help="Read the provider's comment and message inbox",
    )
    inbox_sub = inbox_parser.add_subparsers(dest="inbox_command")
    inbox_sub.required = True
    comments_inbox_parser = inbox_sub.add_parser(
        "comments",
        help="List viewer comments the account has not answered",
    )
    comments_inbox_parser.add_argument(
        "--platform",
        choices=["youtube", "instagram", "tiktok"],
        default=None,
        help="One platform only (default: every connected platform)",
    )
    comments_inbox_parser.add_argument(
        "--json", action="store_true", help="Print one JSON document"
    )
    comments_inbox_parser.add_argument(
        "--debug", action="store_true", help="Enable debug logging"
    )

    reply_parser = inbox_sub.add_parser(
        "reply",
        help="Answer one viewer comment, with guards against a repeat",
    )
    reply_parser.add_argument(
        "--platform",
        choices=["youtube", "instagram", "tiktok"],
        required=True,
        help="The comment's platform",
    )
    reply_parser.add_argument(
        "--post", required=True, help="The platform post id from inbox comments"
    )
    reply_parser.add_argument(
        "--comment", required=True, help="The comment id from inbox comments"
    )
    reply_parser.add_argument("--text", required=True, help="The reply text")
    reply_parser.add_argument(
        "--account-id",
        default=None,
        help="Provider account id (default: the platform's only connected one)",
    )
    reply_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run every guard and stop before sending",
    )
    reply_parser.add_argument(
        "--outputs-dir",
        type=Path,
        default=None,
        help="Directory holding state/engagement_actions.jsonl (default: outputs)",
    )
    reply_parser.add_argument(
        "--debug", action="store_true", help="Enable debug logging"
    )

    for action, help_text in (
        ("hide", "Hide one comment (Instagram, TikTok)"),
        ("unhide", "Unhide one hidden comment (Instagram, TikTok)"),
        ("hold", "Hold one YouTube comment for review, or --release it"),
    ):
        moderation_parser = inbox_sub.add_parser(action, help=help_text)
        moderation_parser.add_argument(
            "--platform",
            choices=["youtube", "instagram", "tiktok"],
            required=True,
            help="The comment's platform",
        )
        moderation_parser.add_argument(
            "--post", required=True, help="The platform post id from inbox comments"
        )
        moderation_parser.add_argument(
            "--comment", required=True, help="The comment id from inbox comments"
        )
        moderation_parser.add_argument(
            "--account-id",
            default=None,
            help="Provider account id (default: the platform's only connected one)",
        )
        if action == "hold":
            moderation_parser.add_argument(
                "--release",
                action="store_true",
                help="Publish a held comment instead of holding it",
            )
        moderation_parser.add_argument(
            "--dry-run",
            action="store_true",
            help="Run every guard and stop before sending",
        )
        moderation_parser.add_argument(
            "--outputs-dir",
            type=Path,
            default=None,
            help="Directory holding state/engagement_actions.jsonl "
            "(default: outputs)",
        )
        moderation_parser.add_argument(
            "--debug", action="store_true", help="Enable debug logging"
        )

    dms_parser = inbox_sub.add_parser(
        "dms",
        help="List conversations whose last message is the other person's",
    )
    dms_parser.add_argument(
        "--platform",
        choices=["instagram", "facebook", "tiktok"],
        default=None,
        help="One platform only (default: every connected platform)",
    )
    dms_parser.add_argument(
        "--json", action="store_true", help="Print one JSON document"
    )
    dms_parser.add_argument("--debug", action="store_true", help="Enable debug logging")

    for action, help_text in (
        ("dm-reply", "Answer one conversation inside its reply window"),
        ("dm-react", "React to one message of the other person's"),
    ):
        dm_parser = inbox_sub.add_parser(action, help=help_text)
        dm_parser.add_argument(
            "--platform",
            choices=["instagram", "facebook", "tiktok"],
            required=True,
            help="The conversation's platform",
        )
        dm_parser.add_argument(
            "--conversation",
            required=True,
            help="The conversation id from inbox dms",
        )
        if action == "dm-reply":
            dm_parser.add_argument("--text", required=True, help="The message text")
        else:
            dm_parser.add_argument(
                "--message", required=True, help="The message id from inbox dms"
            )
            dm_parser.add_argument(
                "--emoji", required=True, help="The reaction, one emoji"
            )
        dm_parser.add_argument(
            "--account-id",
            default=None,
            help="Provider account id (default: the platform's only connected one)",
        )
        dm_parser.add_argument(
            "--dry-run",
            action="store_true",
            help="Run every guard and stop before sending",
        )
        dm_parser.add_argument(
            "--outputs-dir",
            type=Path,
            default=None,
            help="Directory holding state/engagement_actions.jsonl "
            "(default: outputs)",
        )
        dm_parser.add_argument(
            "--debug", action="store_true", help="Enable debug logging"
        )

    changes_parser = inbox_sub.add_parser(
        "changes",
        help="Report per platform whether comments or messages changed",
    )
    changes_parser.add_argument(
        "--since-state",
        type=Path,
        default=None,
        help="Compare against the signatures stored in this file",
    )
    changes_parser.add_argument(
        "--save",
        action="store_true",
        help="Write this run's signatures to the --since-state file",
    )
    changes_parser.add_argument(
        "--json", action="store_true", help="Print one JSON document"
    )
    changes_parser.add_argument(
        "--debug", action="store_true", help="Enable debug logging"
    )

    link_in_bio_parser = subparsers.add_parser(
        "link-in-bio", help="Maintain link-in-bio entries"
    )
    link_in_bio_sub = link_in_bio_parser.add_subparsers(
        dest="link_in_bio_command", required=True
    )
    latest_parser = link_in_bio_sub.add_parser(
        "latest",
        help="Point the pinned latest-video entry at the newest live video",
    )
    latest_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the change without editing the entry",
    )
    latest_parser.add_argument(
        "--outputs-dir",
        type=Path,
        default=None,
        help="Directory holding publish_history.json",
    )
    latest_parser.add_argument(
        "--debug", action="store_true", help="Enable debug logging"
    )

    verify_delivery_parser = subparsers.add_parser(
        "verify-delivery",
        help="Sweep recent posts for silently-failed platform legs",
    )
    verify_delivery_parser.add_argument(
        "--limit",
        type=int,
        default=25,
        help="Number of recent posts to sweep (default: 25)",
    )
    verify_delivery_parser.add_argument(
        "--outputs-dir",
        type=Path,
        default=None,
        help="Directory holding publish_history.json for product names",
    )
    verify_delivery_parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug logging",
    )

    return parser


def _schedule_path(args: argparse.Namespace) -> Path:
    """The local schedule under the run's outputs root, not the repo's."""
    return durable_state_path(args.outputs_dir, "schedule.json")


async def main():
    """Main entry point for CLI."""
    parser = build_argument_parser()
    args = parser.parse_args()

    # Validate argument combinations
    if args.command == "calendar":
        # No special validation needed for calendar command
        pass

    elif args.command == "schedule":
        # Convert platform strings to Platform enums. Without --platform the
        # run takes `default_platforms` once the config is loaded.
        if args.platforms:
            args.platforms = [Platform[p.upper()] for p in args.platforms]

    elif args.command == "inbox" and args.inbox_command == "changes":
        if args.save and not args.since_state:
            parser.error("--save needs --since-state")

    elif args.command == "cleanup":
        # Platform conversion handled in cmd_cleanup for better defaults
        pass

    elif args.command == "single":
        if args.schedule:
            # Format check only: the time is read in the schedule's zone once
            # the config is loaded (cmd_single).
            try:
                parse_schedule_time(args.schedule, "UTC")
            except ValueError as e:
                parser.error(str(e))
        # Note: If neither --schedule nor --immediate, auto-discover next slot

        # Convert platform strings to Platform enums (if provided)
        if args.platforms:
            args.platforms = [Platform[p.upper()] for p in args.platforms]
        # Else: cmd_single takes `default_platforms` from the config

        # Initialize force if not set (default off; safe duplicate guard)
        if not hasattr(args, "force"):
            args.force = False

    # Load .env
    project_root = get_project_root()
    load_dotenv(project_root / ".env")
    # After .env, which may set OUTPUTS_DIR. Every command, flag or not:
    # `single` and `calendar` read the same root as the rest.
    args.outputs_dir = resolve_outputs_dir(getattr(args, "outputs_dir", None))

    # Setup logging. With --json the document owns stdout, so the console
    # handler is built on stderr, the run marker included.
    console = (
        contextlib.redirect_stdout(sys.stderr)
        if getattr(args, "json", False)
        else contextlib.nullcontext()
    )
    with console:
        setup_debug_logging(
            log_file=dated_log_path(
                project_root / "outputs" / "logs" / "publisher.log"
            ),
            debug_mode=args.debug,
            verbose=args.debug,
            component_name="Publisher",
        )

    if args.debug:
        logger.info("Debug mode enabled")

    # Load configuration
    try:
        # Build CLI overrides
        cli_overrides = {}
        if hasattr(args, "platforms") and args.platforms:
            cli_overrides["default_platforms"] = args.platforms
        if hasattr(args, "immediate") and args.immediate:
            cli_overrides["immediate_publish"] = True
        if hasattr(args, "fail_fast") and args.fail_fast:
            cli_overrides["fail_fast"] = args.fail_fast
        if hasattr(args, "account") and args.account:
            cli_overrides["account"] = args.account

        config = load_publisher_config(
            config_path=project_root / "config" / "publisher.yaml",
            cli_overrides=cli_overrides,
        )

        account_info = (
            f", account={config.active_account}" if config.active_account else ""
        )
        logger.info(
            "Configuration loaded: provider=%s%s",
            config.provider,
            account_info,
        )

    except Exception as e:
        logger.error("Configuration loading failed: %s", e, exc_info=args.debug)
        sys.exit(1)

    # A publishing command given no --platform targets the configured
    # `default_platforms` (REQ-PUB-117).
    if args.command in ("single", "schedule") and not args.platforms:
        args.platforms = list(config.default_platforms)

    # Create aiohttp session
    async with aiohttp.ClientSession() as session:
        # Execute command
        if args.command == "list-accounts":
            await cmd_list_accounts(args, config, session)
        elif args.command == "single":
            await cmd_single(args, config, session)
        elif args.command == "calendar":
            await cmd_calendar(args, config, session)
        elif args.command == "schedule":
            await cmd_schedule_auto(args, config, session)
        elif args.command == "cleanup":
            await cmd_cleanup(args, config, session)
        elif args.command == "delete":
            await cmd_delete(args, config, session)
        elif args.command == "registry":
            cmd_registry(args)
        elif args.command == "records":
            cmd_records(args, config)
        elif args.command == "analytics":
            await cmd_analytics(args, config, session)
        elif args.command == "audience":
            cmd_audience(args)
        elif args.command == "verify-comments":
            await cmd_verify_comments(args, config, session)
        elif args.command == "comments":
            await cmd_comments(args, config, session)
        elif args.command == "verify-delivery":
            await cmd_verify_delivery(args, config, session)
        elif args.command == "link-in-bio":
            await cmd_link_in_bio_latest(args, config, session)
        elif args.command == "inbox":
            handler = {
                "changes": cmd_inbox_changes,
                "comments": cmd_inbox_comments,
                "reply": cmd_inbox_reply,
                "hide": cmd_inbox_moderate,
                "unhide": cmd_inbox_moderate,
                "hold": cmd_inbox_moderate,
                "dms": cmd_inbox_dms,
                "dm-reply": cmd_inbox_dm_write,
                "dm-react": cmd_inbox_dm_write,
            }[args.inbox_command]
            await handler(args, config, session)


if __name__ == "__main__":
    asyncio.run(main())
