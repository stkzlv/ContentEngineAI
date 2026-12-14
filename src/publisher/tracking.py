"""Track published posts to prevent duplicates."""

import json
import logging
from datetime import UTC, datetime
from pathlib import Path

from src.publisher.constants import DEFAULT_OUTPUTS_DIR
from src.publisher.content_kind import content_kind_for
from src.utils.outputs_paths import durable_state_path

logger = logging.getLogger(__name__)

TRACKING_FILE = "publish_history.json"


def get_tracking_path(outputs_dir: Path = DEFAULT_OUTPUTS_DIR) -> Path:
    """Get path to tracking file (under outputs/state/, migrating legacy copies)."""
    return durable_state_path(outputs_dir, TRACKING_FILE)


def load_tracking(
    outputs_dir: Path = DEFAULT_OUTPUTS_DIR,
) -> dict[str, dict[str, dict]]:
    """Load publish tracking data."""
    path = get_tracking_path(outputs_dir)
    if path.exists():
        try:
            data = json.loads(path.read_text())
            if isinstance(data, dict):
                return data
        except (json.JSONDecodeError, OSError) as e:
            logger.warning("Failed to load tracking: %s", e)
    return {"posts": {}}


def save_tracking(data: dict, outputs_dir: Path = DEFAULT_OUTPUTS_DIR) -> None:
    """Save publish tracking data atomically via temp-file + rename."""
    path = get_tracking_path(outputs_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(".tmp")
    try:
        temp_path.write_text(json.dumps(data, indent=2, default=str))
        temp_path.replace(path)
    except OSError:
        if temp_path.exists():
            temp_path.unlink()
        raise


def is_already_published(
    product_id: str,
    platform: str,
    outputs_dir: Path = DEFAULT_OUTPUTS_DIR,
) -> bool:
    """Check if product was already published to platform."""
    tracking = load_tracking(outputs_dir)
    key = f"{product_id}:{platform}"
    return key in tracking.get("posts", {})


def record_publish(
    product_id: str,
    platform: str,
    post_id: str,
    outputs_dir: Path = DEFAULT_OUTPUTS_DIR,
    time_arm: str | None = None,
    first_comment_variant: str | None = None,
    trial_reel: str | None = None,
) -> None:
    """Record a successful publish to prevent duplicates.

    `time_arm` names the posting-time arm the slot took (REQ-PUB-170), and
    `first_comment_variant` the first-comment variant this platform's
    comment used (REQ-PUB-172). `trial_reel` is the graduation strategy of a
    leg sent as an Instagram trial reel (REQ-PUB-174).
    """
    tracking = load_tracking(outputs_dir)
    if "posts" not in tracking:
        tracking["posts"] = {}

    from src.publisher.series_queue import (
        mark_scheduled,
        series_groups,
        series_record,
    )

    key = f"{product_id}:{platform}"
    row: dict[str, object] = {
        "product_id": product_id,
        "platform": platform,
        "post_id": post_id,
        "published_at": datetime.now(UTC).isoformat(),
    }
    # The claim and queue, kept in durable history: cleanup removes the
    # render directory, and the delivery sweep reads them later (REQ-PUB-168).
    found = series_record(product_id, outputs_dir)
    series: dict[str, object] = {}
    if found:
        series = {"claim": found[1], "queue_file": str(found[0])}
    groups = series_groups(product_id, outputs_dir)
    if groups:
        series["groups"] = groups
    if series:
        row["series"] = series
    if time_arm:
        row["time_arm"] = time_arm
    if first_comment_variant:
        row["first_comment_variant"] = first_comment_variant
    if trial_reel:
        row["trial_reel"] = trial_reel
    # Kept in durable history because cleanup removes data.json; the
    # latest-video link reads it once the post is live (REQ-PUB-200).
    kind = _record_kind(product_id, outputs_dir)
    if kind:
        row["content_kind"] = kind
    tracking["posts"][key] = row
    save_tracking(tracking, outputs_dir)
    logger.info("Recorded publish: %s -> %s", key, post_id)
    if found:
        mark_scheduled(found, post_id)


def _record_kind(product_id: str, outputs_dir: Path) -> str | None:
    """The record's content kind, or None when its data.json is gone."""
    if not (outputs_dir / product_id / "data.json").is_file():
        return None
    return content_kind_for(product_id, outputs_dir)


def has_any_publish_record(
    product_id: str, outputs_dir: Path = DEFAULT_OUTPUTS_DIR
) -> bool:
    """Whether the history holds a row, queued or published, for the record.

    Read from the key (`<product_id>:<platform>`): a row backfilled from the
    provider carries no `product_id` field.
    """
    posts = load_tracking(outputs_dir).get("posts", {})
    return any(key.rpartition(":")[0] == product_id for key in posts)


def get_publish_record(
    product_id: str,
    platform: str,
    outputs_dir: Path = DEFAULT_OUTPUTS_DIR,
) -> dict[str, str] | None:
    """Get publish record for product/platform."""
    tracking = load_tracking(outputs_dir)
    key = f"{product_id}:{platform}"
    posts = tracking.get("posts", {})
    record = posts.get(key)
    if isinstance(record, dict):
        return record
    return None


# =============================================================================
# RETRY QUEUE FUNCTIONS
# =============================================================================


def add_to_retry_queue(
    product_id: str,
    platforms: list[str],
    error: str,
    scheduled_time: str | None = None,
    outputs_dir: Path = DEFAULT_OUTPUTS_DIR,
) -> None:
    """Add a failed product to the retry queue.

    Args:
    ----
        product_id: Product identifier
        platforms: List of platform names that failed
        error: Error message describing the failure
        scheduled_time: Original scheduled time (ISO format) to preserve
        outputs_dir: Outputs directory path

    """
    tracking = load_tracking(outputs_dir)
    if "retry_queue" not in tracking:
        tracking["retry_queue"] = {}

    # Use product_id as key (one entry per product, may have multiple platforms)
    tracking["retry_queue"][product_id] = {
        "product_id": product_id,
        "platforms": platforms,
        "error": error,
        "scheduled_time": scheduled_time,
        "failed_at": datetime.now(UTC).isoformat(),
        "retry_count": tracking["retry_queue"].get(product_id, {}).get("retry_count", 0)
        + 1,
    }
    save_tracking(tracking, outputs_dir)
    logger.info("Added to retry queue: %s (platforms: %s)", product_id, platforms)


def get_retry_queue(outputs_dir: Path = DEFAULT_OUTPUTS_DIR) -> list[dict]:
    """Get all items in the retry queue.

    Returns
    -------
        List of retry queue entries with product_id, platforms, error, etc.

    """
    tracking = load_tracking(outputs_dir)
    queue = tracking.get("retry_queue", {})
    return list(queue.values())


def get_retry_queue_item(
    product_id: str,
    outputs_dir: Path = DEFAULT_OUTPUTS_DIR,
) -> dict | None:
    """Get a specific item from the retry queue.

    Args:
    ----
        product_id: Product identifier
        outputs_dir: Outputs directory path

    Returns:
    -------
        Retry queue entry or None if not found

    """
    tracking = load_tracking(outputs_dir)
    queue = tracking.get("retry_queue", {})
    return queue.get(product_id)


def remove_from_retry_queue(
    product_id: str,
    outputs_dir: Path = DEFAULT_OUTPUTS_DIR,
) -> bool:
    """Remove a product from the retry queue after successful publish.

    Args:
    ----
        product_id: Product identifier
        outputs_dir: Outputs directory path

    Returns:
    -------
        True if item was removed, False if not found

    """
    tracking = load_tracking(outputs_dir)
    queue = tracking.get("retry_queue", {})

    if product_id in queue:
        del queue[product_id]
        tracking["retry_queue"] = queue
        save_tracking(tracking, outputs_dir)
        logger.info("Removed from retry queue: %s", product_id)
        return True

    return False


def clear_retry_queue(outputs_dir: Path = DEFAULT_OUTPUTS_DIR) -> int:
    """Clear all items from the retry queue.

    Returns
    -------
        Number of items cleared

    """
    tracking = load_tracking(outputs_dir)
    queue = tracking.get("retry_queue", {})
    count = len(queue)

    if count > 0:
        tracking["retry_queue"] = {}
        save_tracking(tracking, outputs_dir)
        logger.info("Cleared retry queue: %d item(s)", count)

    return count


def get_retry_queue_count(outputs_dir: Path = DEFAULT_OUTPUTS_DIR) -> int:
    """Get number of items in retry queue.

    Returns
    -------
        Number of items in the retry queue

    """
    tracking = load_tracking(outputs_dir)
    return len(tracking.get("retry_queue", {}))


def record_publish_results(
    product_id: str,
    publish_results: list[dict],
    platforms_to_publish: list[dict],
    outputs_dir: Path,
    time_arm: str | None = None,
) -> int:
    """Write each publish result to publish_history.json.

    A unified-mode result (`platform == "all"`) is one post carrying every
    target platform, so it is recorded once per target; a platform-specific
    result is recorded for its own platform. Each write is wrapped so a
    tracking write that fails for one platform doesn't drop the others.
    A result's `first_comment_variants` names, per platform, the variant
    its first comment used, and its `trial_reel` the strategy of an Instagram
    leg sent as a trial. Returns the number of platforms recorded
    successfully.
    """
    recorded = 0
    for pub_result in publish_results:
        result_data = pub_result["result"]
        variants = pub_result.get("first_comment_variants") or {}
        trial = pub_result.get("trial_reel")
        post_id = str(result_data.get("post_id", ""))
        logger.info(
            "Published: post_id=%s, status=%s",
            post_id,
            result_data.get("status"),
        )

        targets = (
            [p["platform"] for p in platforms_to_publish]
            if pub_result["platform"] == "all"
            else [pub_result["platform"]]
        )
        for plat in targets:
            try:
                record_publish(
                    product_id,
                    plat,
                    post_id,
                    outputs_dir,
                    time_arm=time_arm,
                    first_comment_variant=variants.get(plat),
                    trial_reel=trial if plat == "instagram" else None,
                )
                recorded += 1
            except OSError as e:
                logger.error(
                    "Failed to record publish %s:%s to history: %s",
                    product_id,
                    plat,
                    e,
                )
    return recorded
