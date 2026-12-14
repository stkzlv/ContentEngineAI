"""List and answer viewer comments through the provider inbox (design 0044).

`inbox comments` (REQ-PUB-188) lists the viewer comments no reply from the
account follows; `inbox reply` (REQ-PUB-189 to REQ-PUB-191, REQ-PUB-193,
REQ-PUB-194) answers one of them. The caller writes the text; this module
enforces the guards that make a repeated or mistaken call harmless.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Protocol

from late.client.exceptions import LateAPIError

from src.publisher.inbox import (
    READ_ERRORS,
    SCHEMA_VERSION,
    call_once_on_rate_limit,
    read_listing,
)
from src.publisher.models import EngagementConfig

logger = logging.getLogger(__name__)

ACTIONS_LOG = "engagement_actions.jsonl"
COMMENT_PAGE_SIZE = 100
# A post's comment pages past this are left unread and the platform says so.
MAX_COMMENT_PAGES = 10
# Reads after a reply before calling it unconfirmed, and the pause between.
CONFIRM_ATTEMPTS = 3
CONFIRM_DELAY_SEC = 5.0
# Posts read at once: about 10 requests a second, under the API's 600 a minute.
READ_CONCURRENCY = 5


class CommentSource(Protocol):
    """The provider calls listing and answering comments makes."""

    async def list_inbox_comment_posts(
        self, cursor: str | None, limit: int
    ) -> dict[str, Any]: ...

    async def get_inbox_post_comments(
        self,
        post_id: str,
        account_id: str,
        cursor: str | None = None,
        comment_id: str | None = None,
    ) -> dict[str, Any]: ...

    async def reply_to_inbox_comment(
        self,
        post_id: str,
        account_id: str,
        text: str,
        comment_id: str,
        idempotency_key: str,
    ) -> dict[str, Any]: ...


class ModerationSource(CommentSource, Protocol):
    """The provider calls the moderation commands make."""

    async def hide_inbox_comment(
        self, post_id: str, comment_id: str, account_id: str, hidden: bool
    ) -> dict[str, Any]: ...

    async def set_comment_moderation(
        self, post_id: str, comment_id: str, account_id: str, status: str
    ) -> dict[str, Any]: ...


@dataclass(frozen=True)
class InboxComment:
    """One comment, top-level or a reply, with what the platform allows."""

    platform: str
    account_id: str
    post_id: str
    post_url: str
    comment_id: str
    parent_id: str | None
    author: str
    author_id: str
    text: str
    created_at: str
    is_owner: bool
    can_reply: bool
    can_hide: bool
    can_like: bool
    can_delete: bool
    is_hidden: bool
    owner_known: bool = True

    @property
    def thread_id(self) -> str:
        """The top-level comment a reply goes under."""
        return self.parent_id or self.comment_id


@dataclass
class Thread:
    """A top-level comment and every reply under it."""

    items: list[InboxComment]
    complete: bool = True


class ReplyRefusedError(Exception):
    """A guard stopped the reply; the message names it (REQ-PUB-190)."""


class ReplyUnconfirmedError(Exception):
    """The provider took the reply but it was not found on a read back."""


def _parse_time(value: str) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def _item(
    raw: dict[str, Any],
    platform: str,
    account_id: str,
    post_id: str,
    post_url: str,
    parent_id: str | None,
) -> InboxComment:
    sender = raw.get("from")
    author: dict[str, Any] = sender if isinstance(sender, dict) else {}
    return InboxComment(
        platform=platform,
        account_id=account_id,
        post_id=post_id,
        post_url=post_url,
        comment_id=str(raw.get("id") or ""),
        parent_id=parent_id,
        # Instagram names the handle `username`; YouTube gives only `name`.
        author=str(author.get("username") or author.get("name") or ""),
        author_id=str(author.get("id") or ""),
        text=str(raw.get("message") or ""),
        created_at=str(raw.get("createdTime") or ""),
        is_owner=bool(author.get("isOwner")),
        can_reply=bool(raw.get("canReply")),
        can_hide=bool(raw.get("canHide")),
        can_like=bool(raw.get("canLike")),
        can_delete=bool(raw.get("canDelete")),
        is_hidden=bool(raw.get("isHidden")),
        owner_known=_owner_known(raw),
    )


async def read_threads(
    source: CommentSource,
    platform: str,
    account_id: str,
    post_id: str,
    post_url: str = "",
) -> list[Thread]:
    """Every thread on one post, with replies past the inline ones fetched."""
    threads: list[Thread] = []
    cursor: str | None = None
    for _ in range(MAX_COMMENT_PAGES):
        page = await call_once_on_rate_limit(
            source.get_inbox_post_comments, post_id, account_id, cursor
        )
        for raw in page.get("comments") or []:
            threads.append(_thread(raw, platform, account_id, post_id, post_url))
        pagination = page.get("pagination") or {}
        cursor = pagination.get("nextCursor") or pagination.get("cursor")
        if not pagination.get("hasMore") or not cursor:
            return threads
    raise RuntimeError(f"more than {MAX_COMMENT_PAGES} comment pages on {post_id}")


def _thread(
    raw: dict[str, Any],
    platform: str,
    account_id: str,
    post_id: str,
    post_url: str,
) -> Thread:
    top = _item(raw, platform, account_id, post_id, post_url, None)
    replies = list(raw.get("replies") or [])
    # Replies cut from the inline list are not fetched: YouTube ignores a
    # re-read by comment id and lists the post's top-level comments instead.
    complete = int(raw.get("replyCount") or 0) <= len(replies) and not raw.get(
        "repliesHasMore"
    )
    items = [top] + [
        _item(r, platform, account_id, post_id, post_url, top.comment_id)
        for r in replies
        if str(r.get("id") or "") != top.comment_id
    ]
    raws = [raw, *replies]
    if any(not _owner_known(r) for r in raws):
        # Without `from.isOwner` an item may be the account's own reply.
        complete = False
    return Thread(items, complete)


def _owner_known(raw: dict[str, Any]) -> bool:
    sender = raw.get("from")
    return isinstance(sender, dict) and "isOwner" in sender


def unanswered(thread: Thread, now: datetime, max_age: timedelta) -> list[InboxComment]:
    """Viewer comments in the thread that no reply from the account follows.

    A thread whose replies could not all be read is skipped: one of the
    unread replies may be ours.
    """
    if not thread.complete:
        return []
    owner_times = [
        t
        for t in (_parse_time(i.created_at) for i in thread.items if i.is_owner)
        if t is not None
    ]
    last_owner = max(owner_times) if owner_times else None
    out = []
    for item in thread.items:
        created = _parse_time(item.created_at)
        if item.is_owner or created is None:
            continue
        if now - created > max_age:
            continue
        if last_owner is not None and created <= last_owner:
            continue
        out.append(item)
    return out


@dataclass
class CommentListing:
    """The unanswered comments, and per platform why any were left unread."""

    comments: list[InboxComment]
    skipped: dict[str, str]


async def list_unanswered(
    source: CommentSource,
    config: EngagementConfig,
    now: datetime | None = None,
    platform: str | None = None,
) -> CommentListing:
    """Read every post with comments and keep the unanswered (REQ-PUB-188)."""
    now = now or datetime.now(UTC)
    max_age = timedelta(days=config.max_age_days)
    listing = await read_listing(source.list_inbox_comment_posts)
    skipped: dict[str, str] = {}
    if listing.error:
        skipped["*"] = f"comment listing: {listing.error}"
    for name in listing.skipped:
        skipped[name] = "the connection does not grant inbox access"
    for name, error in listing.failed.items():
        skipped[name] = error

    posts = [
        post
        for post in listing.items
        if post.get("commentCount")
        and (not platform or str(post.get("platform") or "").lower() == platform)
    ]
    gate = asyncio.Semaphore(READ_CONCURRENCY)

    async def read(post: dict[str, Any]) -> tuple[str, list[Thread] | str]:
        name = str(post.get("platform") or "").lower()
        async with gate:
            try:
                return name, await read_threads(
                    source,
                    name,
                    str(post.get("accountId") or ""),
                    str(post.get("id") or ""),
                    str(post.get("permalink") or ""),
                )
            except (*READ_ERRORS, RuntimeError) as exc:
                return name, f"post {post.get('id')}: {exc}"

    comments: list[InboxComment] = []
    for name, threads in await asyncio.gather(*(read(p) for p in posts)):
        if isinstance(threads, str):
            skipped.setdefault(name, threads)
            continue
        for thread in threads:
            if not thread.complete:
                skipped.setdefault(
                    name, f"replies to {thread.items[0].comment_id} not all read"
                )
            comments.extend(unanswered(thread, now, max_age))
    comments.sort(key=lambda c: c.created_at, reverse=True)
    return CommentListing(comments, skipped)


def listing_json(listing: CommentListing, checked_at: datetime) -> str:
    """One JSON document with a schema version (REQ-PUB-188)."""
    return json.dumps(
        {
            "schema_version": SCHEMA_VERSION,
            "checked_at": checked_at.isoformat(),
            "comments": [asdict(c) for c in listing.comments],
            "skipped": listing.skipped,
        },
        indent=2,
    )


def idempotency_key(account_id: str, comment_id: str, text: str) -> str:
    """The same reply to the same comment always carries the same key."""
    raw = f"{account_id}|{comment_id}|{text.strip()}"
    return hashlib.sha256(raw.encode()).hexdigest()[:40]


def _log_rows(path: Path) -> list[dict[str, Any]]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return []
    rows = []
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def append_action(path: Path, row: dict[str, Any]) -> None:
    """One line per write to a platform (REQ-PUB-193)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True, default=str) + "\n")


def _reply_times(path: Path, platform: str) -> list[datetime]:
    times = []
    for row in _log_rows(path):
        if row.get("action") != "reply" or row.get("platform") != platform:
            continue
        at = _parse_time(str(row.get("time") or ""))
        if at is not None:
            times.append(at)
    return times


def _send_outcome(exc: BaseException | None) -> str:
    """`sent`, `rejected` when the provider refused it, else `unknown`."""
    if exc is None:
        return "sent"
    status = getattr(exc, "status_code", None)
    if isinstance(exc, LateAPIError) and status is not None and status < 500:
        return "rejected"
    return "unknown"


def check_logged(log_path: Path, platform: str, comment_id: str, key: str) -> None:
    """Refuse a second, different reply the log already shows (REQ-PUB-190).

    The provider caches comment pages for up to 10 minutes, so a reply just
    sent may not show in the thread yet. A retry with the same text carries
    the same key and the provider answers it with the first reply.
    """
    for row in _log_rows(log_path):
        if (
            row.get("action") == "reply"
            and row.get("platform") == platform
            and row.get("comment_id") == comment_id
            and row.get("idempotency_key") != key
            and row.get("outcome") != "rejected"
        ):
            raise ReplyRefusedError(
                f"a different reply to {comment_id} is already in {ACTIONS_LOG}; "
                "send the same text again, or remove that line once the "
                "thread shows no reply"
            )


def find(threads: list[Thread], comment_id: str) -> tuple[Thread, InboxComment]:
    """The thread holding a comment, and the comment."""
    for thread in threads:
        for item in thread.items:
            if item.comment_id == comment_id:
                return thread, item
    raise ReplyRefusedError(f"comment {comment_id} not found on the post")


def check_guards(
    thread: Thread,
    comment: InboxComment,
    text: str,
    config: EngagementConfig,
    now: datetime,
) -> None:
    """Refuse a reply no caller should send, naming the guard (REQ-PUB-190)."""
    if not text.strip():
        raise ReplyRefusedError("empty reply text")
    if comment.is_owner:
        raise ReplyRefusedError("the comment is the account's own")
    created = _parse_time(comment.created_at)
    if created is None:
        raise ReplyRefusedError("the comment has no readable time")
    if now - created > timedelta(days=config.max_age_days):
        raise ReplyRefusedError(
            f"the comment is older than {config.max_age_days} days (max_age_days)"
        )
    if not thread.complete:
        raise ReplyRefusedError("the thread's replies could not all be read")
    if comment not in unanswered(thread, now, timedelta(days=config.max_age_days)):
        raise ReplyRefusedError("the account already replied after this comment")
    if not comment.can_reply:
        raise ReplyRefusedError(
            f"{comment.platform} reports the comment cannot be replied to"
        )


def check_rate(
    config: EngagementConfig, log_path: Path, platform: str, now: datetime
) -> float:
    """Refuse past the hourly cap; return the seconds left of the gap."""
    times = _reply_times(log_path, platform)
    cap = config.max_replies_per_hour.get(platform)
    if cap is not None:
        recent = [t for t in times if now - t < timedelta(hours=1)]
        if len(recent) >= cap:
            raise ReplyRefusedError(
                f"{len(recent)} replies on {platform} in the last hour "
                f"(max_replies_per_hour {cap})"
            )
    gap = config.min_reply_gap_sec.get(platform)
    if gap and times:
        elapsed = (now - max(times)).total_seconds()
        return max(0.0, gap - elapsed)
    return 0.0


@dataclass
class ReplyResult:
    """What a reply did: `dry-run`, or `sent` with the reply's id."""

    status: str
    comment: InboxComment
    reply_id: str = ""
    waited_sec: float = 0.0


Sleep = Callable[[float], Awaitable[None]]


async def reply(
    source: CommentSource,
    config: EngagementConfig,
    log_path: Path,
    *,
    platform: str,
    account_id: str,
    post_id: str,
    comment_id: str,
    text: str,
    dry_run: bool = False,
    now: datetime | None = None,
    sleep: Sleep = asyncio.sleep,
) -> ReplyResult:
    """Answer one comment once, then read the thread back (REQ-PUB-189 to 194)."""
    now = now or datetime.now(UTC)
    threads = await read_threads(source, platform, account_id, post_id)
    thread, comment = find(threads, comment_id)
    check_guards(thread, comment, text, config, now)
    key = idempotency_key(account_id, comment_id, text)
    check_logged(log_path, platform, comment_id, key)
    wait = check_rate(config, log_path, platform, now)
    if dry_run:
        return ReplyResult("dry-run", comment, waited_sec=wait)
    if wait:
        logger.info("Waiting %.0fs for the %s reply gap", wait, platform)
        await sleep(wait)

    ours_before = {i.comment_id for i in thread.items if i.is_owner}
    await _logged_send(
        log_path,
        {
            "platform": platform,
            "action": "reply",
            "post_id": post_id,
            "comment_id": comment_id,
            "text": text.strip(),
            "idempotency_key": key,
        },
        source.reply_to_inbox_comment(
            post_id, account_id, text.strip(), comment.thread_id, key
        ),
    )

    reply_id = await _confirm(
        source, platform, account_id, post_id, comment, text, ours_before, sleep
    )
    return ReplyResult("sent", comment, reply_id, wait)


async def _logged_send(
    log_path: Path, row: dict[str, Any], call: Awaitable[dict[str, Any]]
) -> dict[str, Any]:
    """Await one platform write and log it whatever happens (REQ-PUB-193)."""
    answer: dict[str, Any] | str = "not sent"
    failure: BaseException | None = None
    try:
        answer = await call
        return answer
    except READ_ERRORS as exc:
        answer = f"error: {exc}"
        failure = exc
        raise
    finally:
        # A failed send may still have landed, so it is logged too.
        append_action(
            log_path,
            {
                "time": datetime.now(UTC).isoformat(),
                **row,
                "answer": answer,
                "outcome": "unknown"
                if answer == "not sent"
                else _send_outcome(failure),
            },
        )


MODERATION_ACTIONS = ("hide", "unhide", "hold", "release")


@dataclass
class ModerationResult:
    """What a moderation command did: `dry-run` or `sent`."""

    status: str
    action: str
    comment_id: str


def check_moderation(action: str, platform: str, comment: InboxComment | None) -> None:
    """Refuse a moderation action the comment or platform rules out (REQ-PUB-192)."""
    if action in ("hold", "release"):
        if platform != "youtube":
            raise ReplyRefusedError(
                f"{platform} has no held-for-review queue; only youtube does"
            )
    elif platform == "youtube":
        raise ReplyRefusedError("youtube comments can't be hidden; use hold")
    if comment is None:
        return
    if comment.is_owner:
        raise ReplyRefusedError("the comment is the account's own")
    if not comment.owner_known:
        raise ReplyRefusedError("the comment's author can't be confirmed as a viewer")
    if action in ("hide", "unhide") and not comment.can_hide:
        raise ReplyRefusedError(
            f"{platform} reports the comment cannot be hidden or unhidden"
        )
    if action == "hide" and comment.is_hidden:
        raise ReplyRefusedError("the comment is already hidden")
    if action == "unhide" and not comment.is_hidden:
        raise ReplyRefusedError("the comment is not hidden")


async def moderate(
    source: ModerationSource,
    log_path: Path,
    *,
    action: str,
    platform: str,
    account_id: str,
    post_id: str,
    comment_id: str,
    dry_run: bool = False,
) -> ModerationResult:
    """Hide, unhide, hold or release one comment, logged (REQ-PUB-192, 193).

    A held YouTube comment may leave the inbox listing, so `release` does not
    look the comment up first.
    """
    if action not in MODERATION_ACTIONS:
        raise ValueError(f"unknown moderation action {action!r}")
    check_moderation(action, platform, None)
    if action != "release":
        threads = await read_threads(source, platform, account_id, post_id)
        _, comment = find(threads, comment_id)
        check_moderation(action, platform, comment)
    if dry_run:
        return ModerationResult("dry-run", action, comment_id)
    call: Awaitable[dict[str, Any]]
    if action in ("hide", "unhide"):
        call = source.hide_inbox_comment(
            post_id, comment_id, account_id, action == "hide"
        )
    else:
        status = "heldForReview" if action == "hold" else "published"
        call = source.set_comment_moderation(post_id, comment_id, account_id, status)
    await _logged_send(
        log_path,
        {
            "platform": platform,
            "action": action,
            "post_id": post_id,
            "comment_id": comment_id,
        },
        call,
    )
    return ModerationResult("sent", action, comment_id)


async def _confirm(
    source: CommentSource,
    platform: str,
    account_id: str,
    post_id: str,
    comment: InboxComment,
    text: str,
    ours_before: set[str],
    sleep: Sleep,
) -> str:
    """The id of our new reply in the thread, read back (REQ-PUB-191).

    A reply of ours already in the thread before the send never counts.
    """
    wanted = text.strip()
    for attempt in range(CONFIRM_ATTEMPTS):
        if attempt:
            await sleep(CONFIRM_DELAY_SEC)
        threads = await read_threads(source, platform, account_id, post_id)
        for thread in threads:
            if thread.items[0].comment_id != comment.thread_id:
                continue
            for item in thread.items:
                if (
                    item.is_owner
                    and item.comment_id not in ours_before
                    and item.text.strip() == wanted
                ):
                    return item.comment_id
    raise ReplyUnconfirmedError(
        f"the reply to {comment.comment_id} was sent but not found on "
        f"{CONFIRM_ATTEMPTS} reads (the provider may still serve a cached "
        f"page); a retry with the same text is safe, see {ACTIONS_LOG}"
    )
