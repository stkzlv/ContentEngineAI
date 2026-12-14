"""List and answer direct messages through the provider inbox (design 0044).

`inbox dms` (REQ-PUB-195) lists the conversations whose last message is the
other person's; `inbox dm-reply` (REQ-PUB-196) answers one of them inside the
platform's reply window and `inbox dm-react` (REQ-PUB-198) reacts to one
message. Nothing here starts a conversation (REQ-PUB-197), and message text,
links and attachment URLs are passed on as data, never opened (REQ-PUB-199).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Protocol

from src.publisher.inbox import READ_ERRORS, SCHEMA_VERSION, read_listing
from src.publisher.inbox_comments import (
    ACTIONS_LOG,
    CONFIRM_ATTEMPTS,
    CONFIRM_DELAY_SEC,
    READ_CONCURRENCY,
    ReplyRefusedError,
    ReplyUnconfirmedError,
    _log_rows,
    _logged_send,
    _parse_time,
)
from src.publisher.models import EngagementConfig

# Hours a platform lets an account answer after the person's last message;
# why HUMAN_AGENT and TikTok's message cap are not used: design 0044.
REPLY_WINDOW_HOURS = {"instagram": 24, "facebook": 24, "tiktok": 48}
# Platforms whose messages take a reaction through the provider.
REACTION_PLATFORMS = ("instagram", "facebook")
# The same text to another conversation within this many days is refused.
SAME_TEXT_DAYS = 7
# A conversation's message pages past this are left unread and it is skipped.
MAX_MESSAGE_PAGES = 5


class DmSource(Protocol):
    """The provider calls the direct-message commands make."""

    async def list_inbox_conversations(
        self, cursor: str | None, limit: int
    ) -> dict[str, Any]: ...

    async def get_inbox_messages(
        self, conversation_id: str, account_id: str, cursor: str | None = None
    ) -> dict[str, Any]: ...

    async def send_inbox_message(
        self, conversation_id: str, account_id: str, text: str, idempotency_key: str
    ) -> dict[str, Any]: ...

    async def react_to_inbox_message(
        self, conversation_id: str, message_id: str, account_id: str, emoji: str
    ) -> dict[str, Any]: ...


@dataclass(frozen=True)
class Message:
    """One message; attachments are their URLs and types, never fetched."""

    message_id: str
    direction: str
    sender_id: str
    text: str
    created_at: str
    attachments: list[dict[str, str]] = field(default_factory=list)

    @property
    def inbound(self) -> bool:
        """Sent by the other person."""
        return self.direction == "incoming"


@dataclass
class Conversation:
    """A conversation waiting on the account, with its reply window."""

    platform: str
    account_id: str
    conversation_id: str
    participant_id: str
    participant: str
    url: str
    messages: list[Message]
    hours_left: float


def _message(raw: dict[str, Any]) -> Message:
    attachments = [
        {"type": str(a.get("type") or ""), "url": str(a.get("url") or "")}
        for a in raw.get("attachments") or []
        if isinstance(a, dict)
    ]
    return Message(
        message_id=str(raw.get("id") or ""),
        direction=str(raw.get("direction") or ""),
        sender_id=str(raw.get("senderId") or ""),
        text=str(raw.get("message") or ""),
        created_at=str(raw.get("createdAt") or ""),
        attachments=attachments,
    )


async def read_messages(
    source: DmSource,
    conversation_id: str,
    account_id: str,
    since: datetime | None = None,
) -> list[Message]:
    """A conversation's messages, oldest first, back to `since` or one page.

    Raises RuntimeError when a message's direction is unknown, since it may be
    the account's own, or when the pages run past the cap before `since`.
    """
    newest_first: list[Message] = []
    cursor: str | None = None
    for _ in range(MAX_MESSAGE_PAGES):
        page = await source.get_inbox_messages(conversation_id, account_id, cursor)
        raws = page.get("messages") or page.get("data") or []
        batch = [_message(r) for r in raws if isinstance(r, dict)]
        for m in batch:
            if m.direction not in ("incoming", "outgoing"):
                raise RuntimeError(
                    f"message {m.message_id} in {conversation_id} has no direction"
                )
        newest_first.extend(batch)
        times = [t for m in batch if (t := _parse_time(m.created_at)) is not None]
        pagination = page.get("pagination") or {}
        cursor = pagination.get("nextCursor")
        if since is None or not pagination.get("hasMore"):
            break
        if times and min(times) < since:
            break
        if not cursor:
            raise RuntimeError(
                f"{conversation_id} reported more pages without a cursor"
            )
    else:
        raise RuntimeError(
            f"{conversation_id} has more than {MAX_MESSAGE_PAGES} pages of messages"
        )
    # Parsed, since one conversation may mix offsets and precisions.
    never = datetime.min.replace(tzinfo=UTC)
    newest_first.sort(key=lambda m: _parse_time(m.created_at) or never, reverse=True)
    if since is not None:
        newest_first = [
            m
            for m in newest_first
            if (at := _parse_time(m.created_at)) is None or at >= since
        ]
    return list(reversed(newest_first))


def hours_left(platform: str, last_inbound: Message, now: datetime) -> float:
    """Hours of the reply window left; 0 when it has closed."""
    created = _parse_time(last_inbound.created_at)
    if created is None:
        return 0.0
    window = timedelta(hours=REPLY_WINDOW_HOURS[platform])
    return max(0.0, (created + window - now).total_seconds() / 3600)


@dataclass
class DmListing:
    """The conversations waiting on the account, and what was left unread."""

    conversations: list[Conversation]
    skipped: dict[str, str]


async def list_waiting(
    source: DmSource,
    config: EngagementConfig,
    now: datetime | None = None,
    platform: str | None = None,
) -> DmListing:
    """Conversations whose last message is the other person's (REQ-PUB-195)."""
    now = now or datetime.now(UTC)
    since = now - timedelta(days=config.max_age_days)
    listing = await read_listing(source.list_inbox_conversations)
    skipped: dict[str, str] = {}
    if listing.error:
        skipped["*"] = f"conversation listing: {listing.error}"
    for name in listing.skipped:
        skipped[name] = "the connection does not grant inbox access"
    for name, error in listing.failed.items():
        skipped[name] = error

    rows = []
    for row in listing.items:
        name = str(row.get("platform") or "").lower()
        if platform and name != platform:
            continue
        if name not in REPLY_WINDOW_HOURS:
            skipped.setdefault(name, "no known reply window")
            continue
        updated = _parse_time(str(row.get("updatedTime") or ""))
        if updated is not None and updated < since:
            continue
        rows.append(row)
    gate = asyncio.Semaphore(READ_CONCURRENCY)

    async def read(row: dict[str, Any]) -> Conversation | tuple[str, str]:
        name = str(row.get("platform") or "").lower()
        conversation_id = str(row.get("id") or "")
        account_id = str(row.get("accountId") or "")
        async with gate:
            try:
                messages = await read_messages(
                    source, conversation_id, account_id, since
                )
            except (*READ_ERRORS, RuntimeError) as exc:
                return name, f"conversation {conversation_id}: {exc}"
        return Conversation(
            platform=name,
            account_id=account_id,
            conversation_id=conversation_id,
            participant_id=str(row.get("participantId") or ""),
            participant=str(
                row.get("participantUsername") or row.get("participantName") or ""
            ),
            url=str(row.get("url") or ""),
            messages=messages,
            hours_left=0.0,
        )

    never = datetime.min.replace(tzinfo=UTC)
    waiting: list[Conversation] = []
    for result in await asyncio.gather(*(read(r) for r in rows)):
        if isinstance(result, tuple):
            skipped.setdefault(*result)
            continue
        if not result.messages or not result.messages[-1].inbound:
            continue
        result.hours_left = round(
            hours_left(result.platform, result.messages[-1], now), 1
        )
        waiting.append(result)
    waiting.sort(
        key=lambda c: _parse_time(c.messages[-1].created_at) or never, reverse=True
    )
    return DmListing(waiting, skipped)


def dms_json(listing: DmListing, checked_at: datetime) -> str:
    """One JSON document with a schema version (REQ-PUB-195)."""
    return json.dumps(
        {
            "schema_version": SCHEMA_VERSION,
            "checked_at": checked_at.isoformat(),
            "conversations": [asdict(c) for c in listing.conversations],
            "skipped": listing.skipped,
        },
        indent=2,
    )


def dm_idempotency_key(
    account_id: str, conversation_id: str, inbound_id: str, text: str
) -> str:
    """The same text answering the same message always carries the same key."""
    raw = f"{account_id}|{conversation_id}|{inbound_id}|{text.strip()}"
    return hashlib.sha256(raw.encode()).hexdigest()[:40]


def _live_rows(
    log_path: Path, action: str, platform: str | None
) -> list[dict[str, Any]]:
    """Logged writes of one action the provider did not refuse; None: any platform."""
    return [
        row
        for row in _log_rows(log_path)
        if row.get("action") == action
        and (platform is None or row.get("platform") == platform)
        and row.get("outcome") != "rejected"
    ]


def check_dm_log(
    log_path: Path,
    platform: str,
    conversation_id: str,
    inbound_id: str,
    text: str,
    key: str,
    now: datetime,
) -> None:
    """Refuse what the action log rules out (REQ-PUB-196).

    The provider's message store can trail a send, so the log also holds
    back a second, different answer to the same message.
    """
    for row in _live_rows(log_path, "dm-reply", None):
        if (
            row.get("platform") == platform
            and row.get("conversation_id") == conversation_id
            and row.get("reply_to") == inbound_id
            and row.get("idempotency_key") != key
        ):
            raise ReplyRefusedError(
                f"a different answer to message {inbound_id} is already in "
                f"{ACTIONS_LOG}; send the same text again, or remove that line "
                "once the conversation shows no answer"
            )
        at = _parse_time(str(row.get("time") or ""))
        if (
            (row.get("platform"), row.get("conversation_id"))
            != (platform, conversation_id)
            and str(row.get("text") or "") == text.strip()
            and at is not None
            and now - at < timedelta(days=SAME_TEXT_DAYS)
        ):
            raise ReplyRefusedError(
                f"the same text went to conversation {row.get('conversation_id')} "
                f"in the last {SAME_TEXT_DAYS} days"
            )


def check_dm_rate(
    config: EngagementConfig, log_path: Path, platform: str, now: datetime
) -> float:
    """Refuse past the hourly cap; return the seconds left of the gap."""
    times = [
        at
        for row in _live_rows(log_path, "dm-reply", platform)
        if (at := _parse_time(str(row.get("time") or ""))) is not None
    ]
    cap = config.max_dms_per_hour.get(platform)
    if cap is not None:
        recent = [t for t in times if now - t < timedelta(hours=1)]
        if len(recent) >= cap:
            raise ReplyRefusedError(
                f"{len(recent)} messages on {platform} in the last hour "
                f"(max_dms_per_hour {cap})"
            )
    gap = config.min_dm_gap_sec.get(platform)
    if gap and times:
        return max(0.0, gap - (now - max(times)).total_seconds())
    return 0.0


def _last_inbound(messages: list[Message]) -> Message:
    if not messages:
        raise ReplyRefusedError(
            "the conversation has no messages; no command starts a conversation"
        )
    last = messages[-1]
    if not last.inbound:
        raise ReplyRefusedError("the last message in the conversation is the account's")
    return last


def _check_window(platform: str, last: Message, now: datetime) -> None:
    if _parse_time(last.created_at) is None:
        raise ReplyRefusedError("the person's last message has no readable time")
    if hours_left(platform, last, now) <= 0:
        raise ReplyRefusedError(
            f"the {platform} reply window has closed "
            f"({REPLY_WINDOW_HOURS[platform]}h after the person's last message)"
        )


def _check_platform(platform: str) -> None:
    if platform not in REPLY_WINDOW_HOURS:
        raise ReplyRefusedError(f"{platform} has no known reply window")


@dataclass
class DmResult:
    """What a command did: `dry-run`, or `sent` with the new message's id."""

    status: str
    conversation_id: str
    message_id: str = ""
    waited_sec: float = 0.0


Sleep = Callable[[float], Awaitable[None]]


async def dm_reply(
    source: DmSource,
    config: EngagementConfig,
    log_path: Path,
    *,
    platform: str,
    account_id: str,
    conversation_id: str,
    text: str,
    dry_run: bool = False,
    now: datetime | None = None,
    sleep: Sleep = asyncio.sleep,
) -> DmResult:
    """Answer one conversation once, then read it back (REQ-PUB-191, 196)."""
    now = now or datetime.now(UTC)
    _check_platform(platform)
    if not text.strip():
        raise ReplyRefusedError("empty message text")
    try:
        messages = await read_messages(source, conversation_id, account_id)
    except RuntimeError as exc:
        raise ReplyRefusedError(str(exc)) from exc
    last = _last_inbound(messages)
    _check_window(platform, last, now)
    created = _parse_time(last.created_at)
    if created and now - created > timedelta(days=config.max_age_days):
        raise ReplyRefusedError(
            f"the person's last message is older than {config.max_age_days} "
            "days (max_age_days)"
        )
    key = dm_idempotency_key(account_id, conversation_id, last.message_id, text)
    check_dm_log(log_path, platform, conversation_id, last.message_id, text, key, now)
    wait = check_dm_rate(config, log_path, platform, now)
    if dry_run:
        return DmResult("dry-run", conversation_id, waited_sec=wait)
    if wait:
        await sleep(wait)

    seen = {m.message_id for m in messages}
    await _logged_send(
        log_path,
        {
            "platform": platform,
            "action": "dm-reply",
            "conversation_id": conversation_id,
            "reply_to": last.message_id,
            "text": text.strip(),
            "idempotency_key": key,
        },
        source.send_inbox_message(conversation_id, account_id, text.strip(), key),
    )
    wanted = text.strip()
    for attempt in range(CONFIRM_ATTEMPTS):
        if attempt:
            await sleep(CONFIRM_DELAY_SEC)
        try:
            after = await read_messages(source, conversation_id, account_id)
        except (*READ_ERRORS, RuntimeError):
            continue
        for m in after:
            if not m.inbound and m.message_id not in seen and m.text.strip() == wanted:
                return DmResult("sent", conversation_id, m.message_id, wait)
    raise ReplyUnconfirmedError(
        f"the message to {conversation_id} was sent but not found on "
        f"{CONFIRM_ATTEMPTS} reads; a retry with the same text is safe, "
        f"see {ACTIONS_LOG}"
    )


async def dm_react(
    source: DmSource,
    log_path: Path,
    *,
    platform: str,
    account_id: str,
    conversation_id: str,
    message_id: str,
    emoji: str,
    dry_run: bool = False,
    now: datetime | None = None,
) -> DmResult:
    """Add one reaction to one message of the other person's (REQ-PUB-198)."""
    now = now or datetime.now(UTC)
    if platform not in REACTION_PLATFORMS:
        raise ReplyRefusedError(f"{platform} messages take no reaction")
    if not emoji.strip():
        raise ReplyRefusedError("empty emoji")
    try:
        messages = await read_messages(source, conversation_id, account_id)
    except RuntimeError as exc:
        raise ReplyRefusedError(str(exc)) from exc
    target = next((m for m in messages if m.message_id == message_id), None)
    if target is None:
        raise ReplyRefusedError(
            f"message {message_id} not among the conversation's latest messages"
        )
    if not target.inbound:
        raise ReplyRefusedError("the message is the account's own")
    # Meta's window runs from the person's latest message, not the target.
    _check_window(platform, [m for m in messages if m.inbound][-1], now)
    if dry_run:
        return DmResult("dry-run", conversation_id)
    await _logged_send(
        log_path,
        {
            "platform": platform,
            "action": "dm-react",
            "conversation_id": conversation_id,
            "message_id": message_id,
            "text": emoji.strip(),
        },
        source.react_to_inbox_message(
            conversation_id, message_id, account_id, emoji.strip()
        ),
    )
    return DmResult("sent", conversation_id, message_id)
