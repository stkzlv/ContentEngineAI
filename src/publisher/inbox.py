"""Read the provider's inbox without a browser (design 0044).

`inbox changes` (REQ-PUB-182 to REQ-PUB-187) answers one question for an
unattended engagement run: did anything change since the last look? It reads
the provider's comment and conversation listings and the account health, and
makes no write to any platform.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Protocol

import httpx
from late.client.exceptions import LateError, LateRateLimitError

from src.publisher.base import PublisherError

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
PAGE_SIZE = 100
# A listing still paging past this is reported unknown rather than half-read.
MAX_PAGES = 40
# The longest wait on a 429 before the platform is reported unknown.
MAX_RATE_LIMIT_WAIT_SEC = 60
TOKEN_EXPIRY_WARNING = timedelta(hours=24)
# Tokens issued for no longer than this are short-lived access tokens the
# provider refreshes (YouTube's hour, TikTok's day): their expiry is no signal.
REFRESHED_TOKEN_LIFETIME_SEC = 86400
# YouTube has no direct messages; the provider skips it in that listing.
NO_MESSAGES = frozenset({"youtube"})

CHANGED, UNCHANGED, UNKNOWN = "changed", "unchanged", "unknown"

# What a failed read can raise: the SDK wraps timeouts and refused connections
# only, so other transport errors and a non-JSON body arrive unwrapped.
READ_ERRORS = (PublisherError, LateError, httpx.HTTPError, OSError, ValueError)


Read = Callable[..., Awaitable[dict[str, Any]]]


class InboxSource(Protocol):
    """The provider calls the change check makes."""

    async def list_inbox_comment_posts(
        self, cursor: str | None, limit: int
    ) -> dict[str, Any]: ...

    async def list_inbox_conversations(
        self, cursor: str | None, limit: int
    ) -> dict[str, Any]: ...

    async def get_accounts_health(self) -> dict[str, Any]: ...

    async def list_connected_accounts(self) -> dict[str, Any]: ...


@dataclass
class PlatformChanges:
    """What one platform's inbox holds now, and how it compares."""

    platform: str
    account: list[str] = field(default_factory=list)
    comment_posts: int | None = None
    comments: int | None = None
    conversations: int | None = None
    unread_messages: int | None = None
    newest_message_at: str | None = None
    signature: str | None = None
    status: str | None = None
    error: str = ""


@dataclass
class _Listing:
    items: list[dict[str, Any]]
    failed: dict[str, str]
    skipped: set[str]
    error: str = ""


async def call_once_on_rate_limit(
    fn: Callable[..., Awaitable[dict[str, Any]]], *args: Any
) -> dict[str, Any]:
    """Run one provider call, waiting once on a 429 (REQ-PUB-187)."""
    try:
        return await fn(*args)
    except LateRateLimitError as exc:
        wait = MAX_RATE_LIMIT_WAIT_SEC
        if exc.reset_time:
            # The SDK builds the reset with a naive `fromtimestamp`, which is
            # local time; `astimezone` reads a naive value the same way.
            reset = exc.reset_time.astimezone(UTC)
            wait = int((reset - datetime.now(UTC)).total_seconds()) + 1
        if wait > MAX_RATE_LIMIT_WAIT_SEC:
            raise
        logger.warning("Inbox read rate limited, waiting %ds", max(wait, 1))
        await asyncio.sleep(max(wait, 1))
        return await fn(*args)


async def read_listing(fn: Read) -> _Listing:
    """Page through one listing; a failed or unfinished read sets `error`."""
    items: list[dict[str, Any]] = []
    failed: dict[str, str] = {}
    skipped: set[str] = set()
    cursor: str | None = None
    try:
        for _ in range(MAX_PAGES):
            page = await call_once_on_rate_limit(fn, cursor, PAGE_SIZE)
            items.extend(page.get("data") or [])
            meta = page.get("meta") or {}
            for row in meta.get("failedAccounts") or []:
                name = str(row.get("platform") or "").lower()
                failed[name] = str(row.get("error") or "read failed")
            for row in meta.get("accountsSkipped") or []:
                skipped.add(str(row.get("platform") or "").lower())
            pagination = page.get("pagination") or {}
            cursor = pagination.get("nextCursor")
            if not pagination.get("hasMore"):
                return _Listing(items, failed, skipped)
            if not cursor:
                error = "the listing reported more pages without a cursor"
                return _Listing(items, failed, skipped, error)
        return _Listing(items, failed, skipped, f"more than {MAX_PAGES} pages")
    except READ_ERRORS as exc:
        return _Listing(items, failed, skipped, str(exc))


def _signature(lines: list[str]) -> str:
    return hashlib.sha256("\n".join(sorted(lines)).encode()).hexdigest()[:16]


def _parse_time(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def account_states(
    health: dict[str, Any], accounts: dict[str, Any], now: datetime
) -> dict[str, list[str]]:
    """Each connected platform's account state (REQ-PUB-185), `ok` when clean.

    A token's expiry counts only for a long-lived token: a short-lived one
    always expires within the day and the provider refreshes it.
    """
    states: dict[str, list[str]] = {}
    lifetimes: dict[str, int] = {}
    for row in accounts.get("accounts") or []:
        platform = str(row.get("platform") or "").lower()
        notes = states.setdefault(platform, [])
        lifetime = (row.get("metadata") or {}).get("expires_in")
        if isinstance(lifetime, int | float):
            lifetimes[platform] = int(lifetime)
        if row.get("needsReconnection"):
            notes.append("needs reconnect")
        until = _parse_time(row.get("rateLimitedUntil"))
        if until and until > now:
            notes.append(f"rate limited until {until.isoformat()}")
    for row in health.get("accounts") or []:
        platform = str(row.get("platform") or "").lower()
        notes = states.setdefault(platform, [])
        needs = row.get("needsReconnect") or row.get("tokenValid") is False
        if needs and "needs reconnect" not in notes:
            notes.append("needs reconnect")
        expires = _parse_time(row.get("tokenExpiresAt"))
        long_lived = lifetimes.get(platform, 0) > REFRESHED_TOKEN_LIFETIME_SEC
        if long_lived and expires and expires - now < TOKEN_EXPIRY_WARNING:
            notes.append("token expires within 24 h")
    return states


def _summarise(
    platform: str, comments: _Listing, conversations: _Listing
) -> PlatformChanges:
    result = PlatformChanges(platform)
    errors: list[str] = []
    lines: list[str] = []

    if comments.error:
        errors.append(f"comments: {comments.error}")
    elif platform in comments.failed:
        errors.append(f"comments: {comments.failed[platform]}")
    elif platform in comments.skipped:
        errors.append("comments: the connection does not grant inbox access")
        result.account.append("missing scope: inbox")
    else:
        posts = [c for c in comments.items if _platform(c) == platform]
        result.comment_posts = sum(1 for p in posts if p.get("commentCount"))
        result.comments = sum(int(p.get("commentCount") or 0) for p in posts)
        lines += [f"c|{p.get('id')}|{p.get('commentCount')}" for p in posts]

    if platform not in NO_MESSAGES:
        if conversations.error:
            errors.append(f"messages: {conversations.error}")
        elif platform in conversations.failed:
            errors.append(f"messages: {conversations.failed[platform]}")
        elif platform in conversations.skipped:
            errors.append("messages: the connection does not grant inbox access")
            if "missing scope: inbox" not in result.account:
                result.account.append("missing scope: inbox")
        else:
            threads = [c for c in conversations.items if _platform(c) == platform]
            result.conversations = len(threads)
            result.unread_messages = sum(
                int(t.get("unreadCount") or 0) for t in threads
            )
            times = sorted(str(t.get("updatedTime") or "") for t in threads)
            result.newest_message_at = times[-1] if times and times[-1] else None
            for t in threads:
                text = hashlib.sha256(str(t.get("lastMessage") or "").encode())
                lines.append(
                    f"m|{t.get('id')}|{t.get('updatedTime')}|"
                    f"{t.get('unreadCount')}|{text.hexdigest()[:12]}"
                )

    if errors:
        result.error = "; ".join(errors)
    else:
        result.signature = _signature(lines)
    return result


def _platform(item: dict[str, Any]) -> str:
    return str(item.get("platform") or "").lower()


async def check_changes(
    source: InboxSource,
    now: datetime | None = None,
    known: Iterable[str] = (),
) -> list[PlatformChanges]:
    """Read every connected platform's inbox once and summarise it.

    `known` names platforms to report even when no read names them (those in
    the state file), so a platform whose every read failed shows as unknown
    rather than dropping out (REQ-PUB-186).
    """
    now = now or datetime.now(UTC)
    comments = await read_listing(source.list_inbox_comment_posts)
    conversations = await read_listing(source.list_inbox_conversations)
    try:
        health = await call_once_on_rate_limit(source.get_accounts_health)
        accounts = await call_once_on_rate_limit(source.list_connected_accounts)
        states = account_states(health, accounts, now)
        health_error = ""
    except READ_ERRORS as exc:
        states, health_error = {}, str(exc)

    platforms = sorted(
        set(states)
        | {_platform(i) for i in comments.items + conversations.items}
        | comments.skipped
        | set(comments.failed)
        | conversations.skipped
        | set(conversations.failed)
        | set(known)
    )
    results = []
    for platform in platforms:
        result = _summarise(platform, comments, conversations)
        notes = result.account + states.get(platform, [])
        if health_error:
            notes.append(f"account state unknown: {health_error}")
        result.account = notes or ["ok"]
        results.append(result)
    return results


def compare(
    results: list[PlatformChanges], previous: dict[str, str]
) -> list[PlatformChanges]:
    """Mark each platform changed, unchanged or unknown (REQ-PUB-184)."""
    for result in results:
        if result.signature is None:
            result.status = UNKNOWN
        elif previous.get(result.platform) == result.signature:
            result.status = UNCHANGED
        else:
            result.status = CHANGED
    return results


def load_state(path: Path) -> dict[str, str]:
    """The stored signatures, or none when the file is absent or unreadable."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        logger.warning("Ignoring unreadable inbox state %s: %s", path, exc)
        return {}
    signatures = data.get("signatures") if isinstance(data, dict) else None
    if not isinstance(signatures, dict):
        return {}
    return {str(k): str(v) for k, v in signatures.items() if v is not None}


def save_state(
    path: Path, results: list[PlatformChanges], previous: dict[str, str]
) -> None:
    """Store this run's signatures; an unknown platform keeps its old one."""
    signatures = dict(previous)
    for result in results:
        if result.signature is not None:
            signatures[result.platform] = result.signature
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"schema_version": SCHEMA_VERSION, "signatures": signatures}
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def to_json(results: list[PlatformChanges], checked_at: datetime) -> str:
    """One JSON document with a schema version (REQ-PUB-186)."""
    return json.dumps(
        {
            "schema_version": SCHEMA_VERSION,
            "checked_at": checked_at.isoformat(),
            "platforms": [asdict(r) for r in results],
        },
        indent=2,
    )


def format_line(result: PlatformChanges) -> str:
    """One human-readable line per platform."""

    def show(value: int | None) -> str:
        return "?" if value is None else str(value)

    parts = [f"{result.platform}: {result.status or '-'}"]
    parts.append(
        f"comments {show(result.comments)} on {show(result.comment_posts)} posts"
    )
    if result.platform not in NO_MESSAGES:
        parts.append(
            f"messages: {show(result.conversations)} threads, "
            f"{show(result.unread_messages)} unread"
        )
    parts.append(f"account: {', '.join(result.account)}")
    if result.error:
        parts.append(f"error: {result.error}")
    return " | ".join(parts)
