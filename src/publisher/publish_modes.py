"""Publishing mode helpers for unified and platform-specific posts."""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from src.publisher.first_comment import (
    build_first_comment,
    resolve_correction_links,
    sent_variants,
)
from src.publisher.metadata import METADATA_PLATFORM_ORDER, load_platform_metadata
from src.publisher.models import Platform
from src.publisher.series_queue import series_groups, with_playlist
from src.publisher.trial_reel import trial_strategy, with_trial
from src.publisher.youtube_caption import youtube_metadata

if TYPE_CHECKING:
    from src.publisher.base import BasePublisher

logger = logging.getLogger(__name__)


def _build_platform_contents_with_comments(
    publisher: BasePublisher,
    platforms: list[dict[str, str]],
    product_id: str,
    outputs_dir: Path,
    metadata_by_platform: dict[str, Any] | None = None,
    correction_links: dict[str, tuple[str, str | None]] | None = None,
) -> dict[str, dict[str, str]] | None:
    """Build platform_contents dict with first comments injected.

    Each entry carries the full per-platform payload the publisher reads, not
    only the comment: ``content`` and ``title`` come from that platform's
    metadata. A partial entry is not safe, because the consumer treats the
    dict as authoritative and reads ``content`` and ``title`` from it, so a
    missing key silently blanks the field rather than falling back.

    The payload does not depend on a comment existing. It used to: a platform
    with no comment got no entry, and a run where none was generated returned
    None, so the caller skipped per-platform contents altogether and no
    YouTube title was sent. The platform then derived one from the caption,
    whose first line is the `#ad` disclosure. Title and content come from the
    metadata; the comment is attached when there is one.

    Returns None only when there is nothing to say per platform.
    """
    fc_config = getattr(publisher, "first_comment_config", None)
    comments_enabled = bool(fc_config and fc_config.enabled)

    platform_contents: dict[str, dict[str, str]] = {}

    for p_info in platforms:
        platform_name = p_info["platform"]
        meta = metadata_by_platform.get(platform_name) if metadata_by_platform else None
        entry: dict[str, str] = {}
        if meta is not None:
            title = getattr(meta, "title", None)
            if not title:
                # Unified mode maps one platform's metadata onto every
                # platform, and it is whichever one came first. TikTok's
                # title is None by design, so a list starting with TikTok
                # left YouTube's real title unread on disk beside it. Fall
                # back to the platform's own file for the title only.
                own = load_platform_metadata(product_id, platform_name, outputs_dir)
                title = getattr(own, "title", None) if own else None
            if platform_name == Platform.YOUTUBE.value:
                meta = youtube_metadata(
                    meta,
                    product_id,
                    pointer=getattr(publisher, "youtube_profile_pointer", False),
                    title=title,
                )
            entry["content"] = meta.format_content()
            if title:
                entry["title"] = title
        if fc_config is not None and comments_enabled:
            comment = build_first_comment(
                fc_config,
                platform_name,
                product_id,
                outputs_dir,
                metadata=meta,
                correction_links=correction_links,
            )
            if comment:
                entry["first_comment"] = comment
        if entry:
            platform_contents[platform_name] = entry

    return platform_contents if platform_contents else None


def _variants_sent(
    publisher: BasePublisher,
    platform_contents: dict[str, dict[str, str]] | None,
    product_id: str,
    outputs_dir: Path,
    correction_links: dict[str, tuple[str, str | None]] | None,
) -> dict[str, str]:
    """The first-comment variant per platform whose payload carries a comment."""
    return sent_variants(
        getattr(publisher, "first_comment_config", None),
        [
            p
            for p, entry in (platform_contents or {}).items()
            if "first_comment" in entry
        ],
        product_id,
        outputs_dir,
        correction_links,
    )


def _target_platforms(platforms: list[dict[str, str]]) -> list[Platform]:
    """Resolve publish specs to the platforms the caption will actually reach.

    Unknown names are dropped with a warning rather than raising: the caller
    is mid-publish and a caption clamped against the platforms we do
    recognise is better than no post at all.
    """
    resolved: list[Platform] = []
    for spec in platforms:
        try:
            platform = Platform(spec["platform"])
        except (KeyError, ValueError):
            logger.warning("Unrecognised publish target, not clamped for: %r", spec)
            continue
        if platform not in resolved:
            resolved.append(platform)
    return resolved


async def publish_product(
    publisher: BasePublisher,
    media_id: str,
    product_id: str,
    platforms: list[dict[str, str]],
    outputs_dir: Path | str,
    platform_specific: bool = False,
    schedule_time: datetime | None = None,
    disclosure_phrase: str | None = None,
) -> list[dict]:
    """Publish a product video in unified or platform-specific mode.

    Args:
    ----
        publisher: Authenticated publisher instance with publish() method.
        media_id: Uploaded media ID.
        product_id: Product identifier.
        platforms: List of {"platform": "...", "account_id": "..."} dicts.
        outputs_dir: Base outputs directory for metadata loading.
        platform_specific: If True, create separate posts per platform
            with per-platform optimized metadata.
        schedule_time: Optional scheduled time.
        disclosure_phrase: Optional affiliate program literal phrase to
            include in the caption between the disclosure and description.

    Returns:
    -------
        List of publish results. Each item has:
            - "result": dict from publisher.publish()
            - "platform": platform name or "all" for unified mode
            - "trial_reel": the graduation strategy when the Instagram leg
              went out as a trial reel, else None
            - "first_comment_variants": platform -> the variant its first
              comment used, for the platforms that drew one

    """
    outputs_dir = Path(outputs_dir)
    results: list[dict] = []

    if platform_specific:
        results = await _publish_platform_specific(
            publisher,
            media_id,
            product_id,
            platforms,
            outputs_dir,
            schedule_time,
            disclosure_phrase=disclosure_phrase,
        )
    else:
        results = await _publish_unified(
            publisher,
            media_id,
            product_id,
            platforms,
            outputs_dir,
            schedule_time,
            disclosure_phrase=disclosure_phrase,
        )

    return results


async def _publish_unified(
    publisher: BasePublisher,
    media_id: str,
    product_id: str,
    platforms: list[dict[str, str]],
    outputs_dir: Path,
    schedule_time: datetime | None,
    disclosure_phrase: str | None = None,
) -> list[dict]:
    """Single post for all platforms with unified metadata."""
    # Load metadata from first available platform
    metadata = None
    for try_platform in platforms:
        metadata = load_platform_metadata(
            product_id, try_platform["platform"], outputs_dir
        )
        if metadata:
            break

    if not metadata:
        raise ValueError(f"No metadata found for {product_id}")

    # Gated on the same recorded decision as `#ad`. The phrase asserts
    # membership of an affiliate program, so on a render with no material
    # connection it is the same false statement the `#ad` gate removes, and it
    # would land in the slot the cleared `#ad` line just vacated.
    if disclosure_phrase and metadata.carries_affiliate_content:
        metadata.affiliate_disclosure = disclosure_phrase

    # One caption reaches every target, so it is clamped against the tightest
    # of them and measured on the composed caption. Clamping against the
    # first-loaded platform's description limit sent a 2576-character caption
    # to Instagram's 2200 cap and lost the post on all three (#403).
    targets = _target_platforms(platforms) or [metadata.platform]
    trimmed = metadata.clamp_for_platforms(targets)
    if trimmed:
        logger.info(
            "Clamped %s to the tightest limit across %s",
            ", ".join(trimmed),
            ", ".join(p.value for p in targets),
        )

    content = metadata.format_content()
    logger.info("Publishing to %d platform(s) in single post...", len(platforms))

    # Build first comments for each platform
    correction_links = await resolve_correction_links(
        publisher, product_id, outputs_dir, [p["platform"] for p in platforms]
    )
    platform_contents = _build_platform_contents_with_comments(
        publisher,
        platforms,
        product_id,
        outputs_dir,
        correction_links=correction_links,
        metadata_by_platform={p["platform"]: metadata for p in platforms},
    )

    trial = trial_strategy(
        getattr(publisher, "instagram_trial_reel", None),
        product_id,
        outputs_dir,
        [p["platform"] for p in platforms],
    )
    result = await publisher.publish(
        media_id=media_id,
        platforms=platforms,
        content=content,
        scheduled_time=schedule_time,
        platform_contents=with_trial(
            with_playlist(platform_contents, series_groups(product_id, outputs_dir)),
            trial,
        ),
        carries_affiliate_content=metadata.carries_affiliate_content,
    )

    return [
        {
            "result": result,
            "platform": "all",
            "trial_reel": trial,
            "first_comment_variants": _variants_sent(
                publisher, platform_contents, product_id, outputs_dir, correction_links
            ),
        }
    ]


async def _publish_platform_specific(
    publisher: BasePublisher,
    media_id: str,
    product_id: str,
    platforms: list[dict[str, str]],
    outputs_dir: Path,
    schedule_time: datetime | None,
    disclosure_phrase: str | None = None,
) -> list[dict]:
    """Separate post per platform with platform-specific metadata."""
    results: list[dict] = []

    for p_info in platforms:
        platform_name = p_info["platform"]

        # Load platform-specific metadata
        metadata = load_platform_metadata(product_id, platform_name, outputs_dir)

        if not metadata:
            # Fallback: try any available platform metadata
            for fallback in METADATA_PLATFORM_ORDER:
                metadata = load_platform_metadata(product_id, fallback, outputs_dir)
                if metadata:
                    logger.info(
                        "Using %s metadata as fallback for %s",
                        fallback,
                        platform_name,
                    )
                    break

        if not metadata:
            raise ValueError(f"No metadata found for {product_id}/{platform_name}")

        # Gated on the same recorded decision as `#ad`; see the unified path.
        if disclosure_phrase and metadata.carries_affiliate_content:
            metadata.affiliate_disclosure = disclosure_phrase

        # The post goes to this platform, which is not necessarily the one
        # whose metadata was loaded: the fallback above can hand back another
        # platform's file. Clamp for the destination, on the composed caption.
        targets = _target_platforms([p_info]) or [metadata.platform]
        trimmed = metadata.clamp_for_platforms(targets)
        if trimmed:
            logger.info(
                "Clamped %s for %s to platform limits",
                ", ".join(trimmed),
                ", ".join(p.value for p in targets),
            )

        content = metadata.format_content()

        # Build first comment for this platform
        correction_links = await resolve_correction_links(
            publisher, product_id, outputs_dir, [platform_name]
        )
        platform_contents = _build_platform_contents_with_comments(
            publisher,
            [p_info],
            product_id,
            outputs_dir,
            correction_links=correction_links,
            metadata_by_platform={platform_name: metadata},
        )

        logger.info("Publishing to %s (platform-specific post)...", platform_name)

        trial = trial_strategy(
            getattr(publisher, "instagram_trial_reel", None),
            product_id,
            outputs_dir,
            [platform_name],
        )
        result = await publisher.publish(
            media_id=media_id,
            platforms=[p_info],
            content=content,
            scheduled_time=schedule_time,
            platform_contents=with_trial(
                with_playlist(
                    platform_contents, series_groups(product_id, outputs_dir)
                ),
                trial,
            ),
            carries_affiliate_content=metadata.carries_affiliate_content,
        )

        results.append(
            {
                "result": result,
                "platform": platform_name,
                "trial_reel": trial,
                "first_comment_variants": _variants_sent(
                    publisher,
                    platform_contents,
                    product_id,
                    outputs_dir,
                    correction_links,
                ),
            }
        )

    return results


def accounts_for_platforms(
    platforms: list[Platform], accounts: list[dict[str, Any]]
) -> tuple[list[dict[str, str]], list[Platform]]:
    """Pair each target platform with the connected account for it.

    Returns the `{"platform", "account_id"}` targets a publish call takes,
    and the platforms with no connected account, which the caller reports
    the way its own path does (the CLI warns and goes on; the batch counts
    the platform as failed for that product).
    """
    targets: list[dict[str, str]] = []
    missing: list[Platform] = []
    for platform in platforms:
        account = next(
            (acc for acc in accounts if acc["platform"].lower() == platform.value),
            None,
        )
        if account is None:
            missing.append(platform)
            continue
        targets.append(
            {"platform": platform.value, "account_id": account["account_id"]}
        )
    return targets, missing
