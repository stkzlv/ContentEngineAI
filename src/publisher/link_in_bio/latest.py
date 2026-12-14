"""Keep one pinned link-in-bio entry on the newest video (REQ-PUB-200 to 207).

The entry is edited in place, never added, deleted or moved, so it keeps its
pin and position. The newest video is read from the provider once it is live,
because its YouTube URL does not exist at schedule time.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from src.publisher.tracking import load_tracking
from src.utils.outputs_paths import durable_state_path

if TYPE_CHECKING:
    from src.publisher.link_in_bio.base import BaseLinkInBioProvider
    from src.publisher.models import LinkInBioConfig

logger = logging.getLogger(__name__)

SHORTS_URL = "https://www.youtube.com/shorts/{video_id}"
# Matching history rows are read newest first. Queued posts are skipped, so
# the walk stops after a few live ones or a bounded number of reads.
LIVE_ENOUGH = 3
MAX_READS = 30
STATE_FILE = "link_in_bio_latest.json"
YOUTUBE = "youtube"


class PostSource(Protocol):
    async def get_post_platforms(self, post_id: str) -> list[dict[str, Any]]: ...


@dataclass(frozen=True)
class LatestVideo:
    post_id: str
    video_id: str
    url: str
    title: str
    published_at: str


def candidate_post_ids(outputs_dir: Path, kinds: list[str]) -> list[str]:
    """Post ids of the YouTube history rows of `kinds`, newest first.

    A row recorded without a content kind matches no kind.
    """
    rows = [
        row
        for key, row in load_tracking(outputs_dir).get("posts", {}).items()
        if key.endswith(f":{YOUTUBE}")
        and isinstance(row, dict)
        and row.get("content_kind") in kinds
        and row.get("post_id")
    ]
    rows.sort(key=lambda r: str(r.get("published_at", "")), reverse=True)
    ids: list[str] = []
    for row in rows:
        post_id = str(row["post_id"])
        if post_id not in ids:
            ids.append(post_id)
    return ids


async def find_latest(
    source: PostSource, outputs_dir: Path, kinds: list[str]
) -> LatestVideo | None:
    """The live YouTube video of `kinds` that went live last, or None.

    Rows are queued in roughly the order they go live, so the newest few
    live ones hold the last to go live; queued rows ahead of them are read
    and skipped.
    """
    found: list[LatestVideo] = []
    for post_id in candidate_post_ids(outputs_dir, kinds)[:MAX_READS]:
        if len(found) >= LIVE_ENOUGH:
            break
        try:
            legs = await source.get_post_platforms(post_id)
        except Exception as exc:  # noqa: BLE001 - one unreadable post is skipped
            logger.warning("Latest link: post %s unreadable: %s", post_id, exc)
            continue
        for leg in legs:
            video_id = leg.get("platform_post_id")
            if (
                leg.get("platform") != YOUTUBE
                or leg.get("status") != "published"
                or not video_id
                or not leg.get("title")
                or not leg.get("published_at")
            ):
                continue
            found.append(
                LatestVideo(
                    post_id=post_id,
                    video_id=str(video_id),
                    url=SHORTS_URL.format(video_id=video_id),
                    title=str(leg["title"]),
                    published_at=str(leg["published_at"]),
                )
            )
    return max(found, key=lambda v: v.published_at) if found else None


def entry_title(template: str, title: str, max_length: int) -> str:
    """The template filled with the video's title, cut with an ellipsis."""
    text = template.replace("{title}", title)
    if len(text) <= max_length:
        return text
    return text[: max_length - 3] + "..."


def _state_path(outputs_dir: Path) -> Path:
    return durable_state_path(outputs_dir, STATE_FILE)


def _stored_url(outputs_dir: Path, link_id: str) -> str | None:
    """The URL this feature last set on the entry, when it was this entry."""
    try:
        state = json.loads(_state_path(outputs_dir).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(state, dict) or str(state.get("link_id")) != link_id:
        return None
    url = state.get("url")
    return url if isinstance(url, str) else None


def _save_state(outputs_dir: Path, link_id: str, video: LatestVideo) -> None:
    path = _state_path(outputs_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {"link_id": link_id, "url": video.url, "post_id": video.post_id}
    path.write_text(json.dumps(state, indent=2), encoding="utf-8")


async def update_latest_link(
    source: PostSource,
    provider: BaseLinkInBioProvider,
    config: LinkInBioConfig,
    outputs_dir: Path,
    dry_run: bool = False,
) -> str:
    """Point the pinned entry at the newest video; returns the outcome.

    Outcomes: `off`, `no-link-id`, `no-video`, `current`, `dry-run`, `updated`.
    The entry's own URL decides whether it is current, so a hand-edited
    title stays until a newer video goes live. An entry past the provider's list window
    is compared with the URL this feature last set.
    """
    latest = config.latest
    if not latest.enabled:
        return "off"
    link_id = latest.link_id
    if not link_id:
        logger.warning("Latest link: link_in_bio.latest.link_id is not set")
        return "no-link-id"
    video = await find_latest(source, outputs_dir, latest.kinds)
    if video is None:
        logger.info("Latest link: no live YouTube video of %s", latest.kinds)
        return "no-video"
    await provider.authenticate()
    links = await provider.list_links()
    entry = next(
        (
            link
            for link in links
            if str(link.get("link_id", link.get("id", ""))) == link_id
        ),
        None,
    )
    current = (
        str(entry.get("link", entry.get("url", "")))
        if entry is not None
        else _stored_url(outputs_dir, link_id)
    )
    if current == video.url:
        logger.info("Latest link: entry %s already on %s", link_id, video.url)
        return "current"
    title = entry_title(latest.title_template, video.title, config.max_title_length)
    if dry_run:
        logger.info(
            "Latest link (dry run): entry %s would change %s -> %s (%s)",
            link_id,
            current or "unknown",
            video.url,
            title,
        )
        return "dry-run"
    await provider.edit_link(link_id, title, video.url)
    _save_state(outputs_dir, link_id, video)
    logger.info("Latest link: entry %s now on %s (%s)", link_id, video.url, title)
    return "updated"


async def update_latest_link_safe(
    source: PostSource,
    config: LinkInBioConfig | None,
    outputs_dir: Path,
) -> None:
    """The sweep hook: update the entry when switched on; never raises."""
    from src.publisher.link_in_bio.manager import create_link_in_bio_provider

    try:
        if config is None or not config.latest.enabled:
            return
        provider = create_link_in_bio_provider(config.provider)
        await update_latest_link(source, provider, config, outputs_dir)
    except Exception as exc:  # noqa: BLE001 - a hook must not fail the sweep
        logger.warning("Latest link update failed: %s", exc)
