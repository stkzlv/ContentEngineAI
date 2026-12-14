"""The inbox change check (REQ-PUB-182 to REQ-PUB-187, design 0044)."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest
from late.client.exceptions import LateAPIError, LateRateLimitError

from src.publisher import inbox
from src.publisher.inbox import (
    CHANGED,
    UNCHANGED,
    UNKNOWN,
    account_states,
    check_changes,
    compare,
    load_state,
    save_state,
    to_json,
)

NOW = datetime(2026, 1, 15, 12, 0, tzinfo=UTC)


def _post(pid: str, platform: str, count: int) -> dict[str, Any]:
    return {"id": pid, "platform": platform, "commentCount": count}


def _thread(cid: str, platform: str, updated: str, unread: int = 0, last: str = "hi"):
    return {
        "id": cid,
        "platform": platform,
        "updatedTime": updated,
        "unreadCount": unread,
        "lastMessage": last,
    }


def _page(data, skipped=(), failed=(), cursor=None):
    return {
        "data": list(data),
        "pagination": {"hasMore": cursor is not None, "nextCursor": cursor},
        "meta": {
            "accountsSkipped": [{"platform": p} for p in skipped],
            "failedAccounts": [{"platform": p, "error": "boom"} for p in failed],
        },
    }


class FakeSource:
    """A provider whose listings come from plain lists."""

    def __init__(
        self,
        posts=(),
        threads=(),
        skipped_comments=("tiktok",),
        skipped_messages=("youtube", "tiktok"),
        health=None,
        accounts=None,
    ):
        self.posts = list(posts)
        self.threads = list(threads)
        self.skipped_comments = skipped_comments
        self.skipped_messages = skipped_messages
        self.health = health or {
            "accounts": [
                {"platform": p, "tokenValid": True, "needsReconnect": False}
                for p in ("youtube", "instagram", "tiktok")
            ]
        }
        self.accounts = accounts or {
            "accounts": [{"platform": p} for p in ("youtube", "instagram", "tiktok")]
        }
        self.calls: list[str] = []

    async def list_inbox_comment_posts(self, cursor, limit):
        self.calls.append(f"comments:{cursor}")
        return _page(self.posts, self.skipped_comments)

    async def list_inbox_conversations(self, cursor, limit):
        self.calls.append(f"conversations:{cursor}")
        return _page(self.threads, self.skipped_messages)

    async def get_accounts_health(self):
        return self.health

    async def list_connected_accounts(self):
        return self.accounts


def _by_platform(results):
    return {r.platform: r for r in results}


async def test_counts_per_platform_from_the_listings():
    """REQ-PUB-182: comment and message counts per platform, no per-post reads."""
    source = FakeSource(
        posts=[
            _post("p1", "youtube", 3),
            _post("p2", "youtube", 0),
            _post("p3", "instagram", 2),
        ],
        threads=[
            _thread("t1", "instagram", "2026-01-14T10:00:00Z", unread=2),
            _thread("t2", "instagram", "2026-01-15T09:00:00Z"),
        ],
    )
    results = _by_platform(await check_changes(source, NOW))

    yt, ig = results["youtube"], results["instagram"]
    assert (yt.comments, yt.comment_posts) == (3, 1)
    assert yt.conversations is None  # YouTube has no direct messages
    assert (ig.comments, ig.comment_posts) == (2, 1)
    assert (ig.conversations, ig.unread_messages) == (2, 2)
    assert ig.newest_message_at == "2026-01-15T09:00:00Z"
    assert source.calls == ["comments:None", "conversations:None"]


async def _signature(**kwargs) -> dict[str, str | None]:
    results = await check_changes(FakeSource(**kwargs), NOW)
    return {r.platform: r.signature for r in results}


@pytest.mark.parametrize(
    "after",
    [
        # A new comment, or our reply, raises the post's count.
        {"posts": [_post("p1", "youtube", 2)]},
        # A comment removed lowers it.
        {"posts": []},
    ],
)
async def test_youtube_signature_moves_with_its_comments(after):
    """REQ-PUB-183: a comment added, answered or removed changes the signature."""
    before = await _signature(posts=[_post("p1", "youtube", 1)])
    assert before["youtube"] != (await _signature(**after))["youtube"]


@pytest.mark.parametrize(
    "thread",
    [
        _thread("t1", "instagram", "2026-01-15T11:00:00Z"),
        _thread("t1", "instagram", "2026-01-14T10:00:00Z", unread=1),
        _thread("t1", "instagram", "2026-01-14T10:00:00Z", last="thanks"),
    ],
)
async def test_instagram_signature_moves_with_its_messages(thread):
    """REQ-PUB-183: a message arriving or answered changes the signature."""
    base = _thread("t1", "instagram", "2026-01-14T10:00:00Z")
    before = await _signature(threads=[base])
    assert before["instagram"] != (await _signature(threads=[thread]))["instagram"]


async def test_signature_ignores_listing_order_and_other_platforms():
    """REQ-PUB-183: the same inbox gives the same signature."""
    posts = [_post("p1", "youtube", 1), _post("p2", "youtube", 4)]
    first = await _signature(posts=posts)
    second = await _signature(posts=[*reversed(posts), _post("p9", "instagram", 7)])
    assert first["youtube"] == second["youtube"]


def _result(platform: str, signature: str | None):
    return inbox.PlatformChanges(platform, signature=signature)


def test_compare_marks_changed_unchanged_and_unknown():
    """REQ-PUB-184: against stored signatures; no stored one counts as changed."""
    results = compare(
        [
            _result("youtube", "aaa"),
            _result("instagram", "new"),
            _result("tiktok", None),
            _result("facebook", "zzz"),
        ],
        {"youtube": "aaa", "instagram": "old", "tiktok": "ttt"},
    )
    assert [r.status for r in results] == [UNCHANGED, CHANGED, UNKNOWN, CHANGED]


def test_save_keeps_the_old_signature_of_an_unread_platform(tmp_path: Path):
    """REQ-PUB-184: an unknown run never resets a platform to unchanged later."""
    path = tmp_path / "inbox.json"
    previous = {"youtube": "old-yt", "tiktok": "old-tt"}
    save_state(path, [_result("youtube", "new-yt"), _result("tiktok", None)], previous)

    stored = json.loads(path.read_text())
    assert stored["schema_version"] == inbox.SCHEMA_VERSION
    assert load_state(path) == {"youtube": "new-yt", "tiktok": "old-tt"}


def test_missing_or_corrupt_state_reads_as_empty(tmp_path: Path):
    """REQ-PUB-184: a first run, or a broken file, compares against nothing."""
    assert load_state(tmp_path / "absent.json") == {}
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    assert load_state(bad) == {}


async def test_unknown_when_a_listing_fails_or_skips_the_platform():
    """REQ-PUB-186: a failed, skipped or unfinished read is unknown."""
    source = FakeSource(posts=[_post("p1", "instagram", 1)])

    async def failing(cursor, limit):
        raise LateAPIError("server error", status_code=500)

    source.list_inbox_conversations = failing  # type: ignore[method-assign]
    results = _by_platform(compare(await check_changes(source, NOW), {}))

    assert results["instagram"].status == UNKNOWN
    assert "messages: " in results["instagram"].error
    # YouTube needs no message listing, so it still reads.
    assert results["youtube"].status == CHANGED
    assert results["tiktok"].status == UNKNOWN
    assert "missing scope: inbox" in results["tiktok"].account


async def test_unknown_when_the_provider_reports_a_failed_account():
    """REQ-PUB-186: an account the provider could not read is unknown."""
    source = FakeSource(posts=[_post("p1", "youtube", 1)])
    source.list_inbox_comment_posts = lambda cursor, limit: _async(  # type: ignore[method-assign]
        _page(source.posts, ("tiktok",), failed=("youtube",))
    )
    results = _by_platform(await check_changes(source, NOW))
    assert results["youtube"].signature is None
    assert "boom" in results["youtube"].error


async def _async(value):
    return value


async def test_pages_until_done_and_gives_up_past_the_cap(monkeypatch):
    """REQ-PUB-186: every page is read; a listing that never ends is unknown."""
    pages = {
        None: _page([_post("p1", "youtube", 1)], ("tiktok",), cursor="c2"),
        "c2": _page([_post("p2", "youtube", 2)], ("tiktok",)),
    }
    source = FakeSource()
    source.list_inbox_comment_posts = lambda cursor, limit: _async(pages[cursor])  # type: ignore[method-assign]
    assert _by_platform(await check_changes(source, NOW))["youtube"].comments == 3

    endless = FakeSource()
    endless.list_inbox_comment_posts = lambda cursor, limit: _async(  # type: ignore[method-assign]
        _page([_post("p1", "youtube", 1)], cursor="again")
    )
    monkeypatch.setattr(inbox, "MAX_PAGES", 3)
    result = _by_platform(await check_changes(endless, NOW))["youtube"]
    assert result.signature is None
    assert "more than 3 pages" in result.error


def _health(platform: str, **row) -> dict[str, Any]:
    return {"accounts": [{"platform": platform, "tokenValid": True, **row}]}


def _accounts(platform: str, **row) -> dict[str, Any]:
    return {"accounts": [{"platform": platform, **row}]}


@pytest.mark.parametrize(
    ("health", "accounts", "expected"),
    [
        (_health("instagram"), _accounts("instagram"), []),
        (
            _health("instagram", needsReconnect=True),
            _accounts("instagram"),
            ["needs reconnect"],
        ),
        (
            _health("instagram", tokenValid=False),
            _accounts("instagram"),
            ["needs reconnect"],
        ),
        (
            _health("instagram"),
            _accounts("instagram", needsReconnection=True),
            ["needs reconnect"],
        ),
        (
            _health("instagram", tokenExpiresAt="2026-01-16T06:00:00Z"),
            _accounts("instagram", metadata={"expires_in": 5_184_000}),
            ["token expires within 24 h"],
        ),
        # A one-hour token the provider refreshes is no warning.
        (
            _health("youtube", tokenExpiresAt="2026-01-15T12:30:00Z"),
            _accounts("youtube", metadata={"expires_in": 3599}),
            [],
        ),
        (
            _health("instagram", tokenExpiresAt="2026-01-17T13:00:00Z"),
            _accounts("instagram", metadata={"expires_in": 5_184_000}),
            [],
        ),
        (
            _health("tiktok"),
            _accounts("tiktok", rateLimitedUntil="2026-01-15T13:00:00Z"),
            ["rate limited until 2026-01-15T13:00:00+00:00"],
        ),
        (
            _health("tiktok"),
            _accounts("tiktok", rateLimitedUntil="2026-01-15T11:00:00Z"),
            [],
        ),
    ],
)
def test_account_states(health, accounts, expected):
    """REQ-PUB-185: each account's state, from health and the account list."""
    platform = health["accounts"][0]["platform"]
    assert account_states(health, accounts, NOW)[platform] == expected


async def test_account_state_unknown_when_health_fails():
    """REQ-PUB-185: a failed health read is said, and the counts still come."""
    source = FakeSource(posts=[_post("p1", "youtube", 1)])

    async def failing():
        raise LateAPIError("down", status_code=503)

    source.get_accounts_health = failing  # type: ignore[method-assign]
    result = _by_platform(await check_changes(source, NOW))["youtube"]
    assert result.account[0].startswith("account state unknown")
    assert result.signature is not None


async def test_waits_once_on_a_rate_limit(monkeypatch):
    """REQ-PUB-187: a 429 is waited out once before the read counts as failed."""
    sleeps: list[float] = []

    async def fake_sleep(seconds):
        sleeps.append(seconds)

    monkeypatch.setattr(inbox.asyncio, "sleep", fake_sleep)
    calls = {"n": 0}

    async def limited(cursor, limit):
        calls["n"] += 1
        if calls["n"] == 1:
            raise LateRateLimitError(
                reset_time=datetime.now(UTC) + timedelta(seconds=5)
            )
        return _page([_post("p1", "youtube", 1)], ("tiktok",))

    source = FakeSource()
    source.list_inbox_comment_posts = limited  # type: ignore[method-assign]
    result = _by_platform(await check_changes(source, NOW))["youtube"]
    assert result.comments == 1
    assert len(sleeps) == 1 and 1 <= sleeps[0] <= 6


async def test_a_long_rate_limit_reports_unknown_without_waiting(monkeypatch):
    """REQ-PUB-187: a reset further away than the cap is not slept through."""

    async def no_sleep(seconds):
        raise AssertionError("slept")

    monkeypatch.setattr(inbox.asyncio, "sleep", no_sleep)

    async def limited(cursor, limit):
        raise LateRateLimitError(reset_time=datetime.now(UTC) + timedelta(hours=1))

    source = FakeSource()
    source.list_inbox_comment_posts = limited  # type: ignore[method-assign]
    result = _by_platform(await check_changes(source, NOW))["youtube"]
    assert result.signature is None
    assert "429" in result.error


def test_json_document_has_a_schema_version():
    """REQ-PUB-187: one JSON document a script can read."""
    doc = json.loads(to_json([_result("youtube", "abc")], NOW))
    assert doc["schema_version"] == inbox.SCHEMA_VERSION
    assert doc["platforms"][0]["platform"] == "youtube"
    assert doc["platforms"][0]["signature"] == "abc"


def test_the_change_check_calls_no_write():
    """REQ-PUB-187: the source protocol exposes reads only."""
    names = [n for n in vars(inbox.InboxSource) if not n.startswith("_")]
    assert names and all(n.startswith(("list_", "get_")) for n in names)


def _args(*argv: str):
    from src.publisher.late.cli import build_argument_parser

    return build_argument_parser().parse_args(["inbox", "changes", *argv])


async def test_cli_prints_json_and_saves_state(tmp_path, monkeypatch, capsys):
    """REQ-PUB-184, REQ-PUB-187: the command wires the check to its flags."""
    from src.publisher.late import cli

    source = FakeSource(posts=[_post("p1", "youtube", 1)])

    async def authenticate():
        return True

    source.authenticate = authenticate
    monkeypatch.setattr(
        "src.publisher.late.cli._create_publisher_from_config", lambda c, s: source
    )
    state = tmp_path / "inbox.json"

    await cli.cmd_inbox_changes(
        _args("--since-state", str(state), "--save", "--json"), None, None
    )
    first = json.loads(capsys.readouterr().out)
    assert {p["platform"]: p["status"] for p in first["platforms"]}["youtube"] == (
        CHANGED
    )
    assert "youtube" in load_state(state)

    await cli.cmd_inbox_changes(
        _args("--since-state", str(state), "--json"), None, None
    )
    second = json.loads(capsys.readouterr().out)
    assert {p["platform"]: p["status"] for p in second["platforms"]}["youtube"] == (
        UNCHANGED
    )


def test_cli_parses_the_inbox_flags():
    """REQ-PUB-184: --save and --since-state reach the command."""
    args = _args("--since-state", "x.json", "--save")
    assert (args.inbox_command, str(args.since_state), args.save) == (
        "changes",
        "x.json",
        True,
    )


def test_json_mode_keeps_stdout_to_the_document(tmp_path, monkeypatch, capfd):
    """REQ-PUB-187: with --json, stdout holds only the JSON document."""
    import asyncio

    from src.publisher.late import cli

    source = FakeSource(posts=[_post("p1", "youtube", 1)])

    async def authenticate():
        return True

    source.authenticate = authenticate
    monkeypatch.setattr(
        "src.publisher.late.cli._create_publisher_from_config", lambda c, s: source
    )
    monkeypatch.setattr(
        "src.publisher.late.cli.dated_log_path", lambda p: tmp_path / "publisher.log"
    )
    monkeypatch.setenv("LATE_API_KEY", "sk_test_0000000000000000")
    monkeypatch.setattr("sys.argv", ["publisher", "inbox", "changes", "--json"])

    asyncio.run(cli.main())

    out = capfd.readouterr().out
    assert json.loads(out)["schema_version"] == inbox.SCHEMA_VERSION


@pytest.mark.parametrize("tz", ["Europe/Madrid", "America/New_York", "UTC"])
async def test_rate_limit_reset_is_read_as_local_time(monkeypatch, tz):
    """REQ-PUB-187: the SDK's naive reset time is local, in any zone."""
    import os
    import time

    monkeypatch.setenv("TZ", tz)
    time.tzset()
    try:
        sleeps: list[float] = []

        async def fake_sleep(seconds):
            sleeps.append(seconds)

        monkeypatch.setattr(inbox.asyncio, "sleep", fake_sleep)
        calls = {"n": 0}

        async def limited(cursor, limit):
            calls["n"] += 1
            if calls["n"] == 1:
                # Built the way the SDK builds it: naive, from a Unix stamp.
                reset = datetime.fromtimestamp(int(time.time()) + 10)
                raise LateRateLimitError(reset_time=reset)
            return _page([_post("p1", "youtube", 1)], ("tiktok",))

        source = FakeSource()
        source.list_inbox_comment_posts = limited  # type: ignore[method-assign]
        result = _by_platform(await check_changes(source, NOW))["youtube"]
        assert result.comments == 1
        assert len(sleeps) == 1 and 8 <= sleeps[0] <= 12
    finally:
        os.environ.pop("TZ", None)
        time.tzset()


async def test_a_platform_named_only_by_a_failed_read_is_kept():
    """REQ-PUB-186: no platform drops out because its reads failed."""
    source = FakeSource(skipped_comments=(), skipped_messages=("youtube",))

    async def failing():
        raise LateAPIError("down", status_code=503)

    async def conversations(cursor, limit):
        return _page([], ("facebook",), failed=("instagram",))

    source.get_accounts_health = failing  # type: ignore[method-assign]
    source.list_inbox_conversations = conversations  # type: ignore[method-assign]
    results = _by_platform(await check_changes(source, NOW, known=["tiktok"]))

    assert {"instagram", "facebook", "tiktok"} <= set(results)
    assert results["instagram"].signature is None
    assert results["tiktok"].signature is not None  # nothing names it failing


async def test_a_platform_in_the_state_file_stays_when_every_read_fails():
    """REQ-PUB-186: a stored platform reads unknown, not absent."""
    source = FakeSource()

    async def failing(*args):
        raise LateAPIError("offline", status_code=503)

    for name in (
        "list_inbox_comment_posts",
        "list_inbox_conversations",
        "get_accounts_health",
    ):
        setattr(source, name, failing)
    results = compare(await check_changes(source, NOW, known=["tiktok"]), {})
    assert [(r.platform, r.status) for r in results] == [("tiktok", UNKNOWN)]


async def test_more_pages_without_a_cursor_is_unknown():
    """REQ-PUB-186: a listing that says it has more but gives no cursor."""
    source = FakeSource()
    page = _page([_post("p1", "youtube", 1)], ("tiktok",))
    page["pagination"] = {"hasMore": True, "nextCursor": None}
    source.list_inbox_comment_posts = lambda cursor, limit: _async(page)  # type: ignore[method-assign]
    result = _by_platform(await check_changes(source, NOW))["youtube"]
    assert result.signature is None
    assert "without a cursor" in result.error


@pytest.mark.parametrize("signatures", ['"abc"', "[1]", "null"])
def test_a_state_file_with_odd_signatures_reads_as_empty(tmp_path, signatures):
    """REQ-PUB-184: a hand-edited state file never crashes the check."""
    path = tmp_path / "inbox.json"
    path.write_text(f'{{"signatures": {signatures}}}')
    assert load_state(path) == {}


async def test_cli_exits_non_zero_when_no_platform_reads(monkeypatch):
    """REQ-PUB-186: an empty report is a failure, not an all-clear."""
    from src.publisher.late import cli

    source = FakeSource()

    async def failing(*args):
        raise LateAPIError("offline", status_code=503)

    async def authenticate():
        return True

    for name in (
        "list_inbox_comment_posts",
        "list_inbox_conversations",
        "get_accounts_health",
    ):
        setattr(source, name, failing)
    source.authenticate = authenticate
    monkeypatch.setattr(
        "src.publisher.late.cli._create_publisher_from_config", lambda c, s: source
    )
    with pytest.raises(SystemExit) as exc:
        await cli.cmd_inbox_changes(_args("--json"), None, None)
    assert exc.value.code == 1


async def test_cli_exits_non_zero_when_every_platform_is_unknown(monkeypatch, capsys):
    """REQ-PUB-186: listings down while health answers still fails the run."""
    from src.publisher.late import cli

    source = FakeSource()

    async def failing(cursor, limit):
        raise LateAPIError("down", status_code=503)

    async def authenticate():
        return True

    source.list_inbox_comment_posts = failing  # type: ignore[method-assign]
    source.list_inbox_conversations = failing  # type: ignore[method-assign]
    source.authenticate = authenticate
    monkeypatch.setattr(
        "src.publisher.late.cli._create_publisher_from_config", lambda c, s: source
    )
    with pytest.raises(SystemExit) as exc:
        await cli.cmd_inbox_changes(_args("--json"), None, None)
    assert exc.value.code == 1
    # The report still prints, so the caller sees which reads failed.
    doc = json.loads(capsys.readouterr().out)
    assert {p["platform"] for p in doc["platforms"]} == {
        "youtube",
        "instagram",
        "tiktok",
    }


@pytest.mark.parametrize(
    "error",
    [
        httpx.ReadError("connection reset"),
        httpx.RemoteProtocolError("bad frame"),
        json.JSONDecodeError("Expecting value", "<html>", 0),
    ],
)
async def test_unwrapped_transport_errors_read_as_unknown(error):
    """REQ-PUB-186: errors the SDK does not wrap still give unknown, not a crash."""
    source = FakeSource()

    async def failing(cursor, limit):
        raise error

    source.list_inbox_comment_posts = failing  # type: ignore[method-assign]
    result = _by_platform(await check_changes(source, NOW))["youtube"]
    assert result.signature is None
    assert result.error.startswith("comments: ")
