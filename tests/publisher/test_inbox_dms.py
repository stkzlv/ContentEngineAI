"""Listing and answering direct messages (REQ-PUB-191, REQ-PUB-195 to 199)."""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from late.client.exceptions import LateAPIError

from src.publisher import inbox_comments, inbox_dms
from src.publisher.inbox_comments import (
    ReplyRefusedError,
    ReplyUnconfirmedError,
    append_action,
)
from src.publisher.inbox_dms import (
    dm_idempotency_key,
    dm_react,
    dm_reply,
    dms_json,
    list_waiting,
)
from src.publisher.models import EngagementConfig

NOW = datetime(2026, 1, 15, 12, 0, tzinfo=UTC)
ACCOUNT = "acc-test"
CONV = "conv-test"


def _at(hours_ago: float) -> str:
    return (NOW - timedelta(hours=hours_ago)).isoformat()


def _m(mid: str, hours_ago: float, incoming: bool = True, text: str = "hi", **kw):
    raw: dict[str, Any] = {
        "id": mid,
        "conversationId": CONV,
        "message": text,
        "senderId": "them" if incoming else "us",
        "direction": "incoming" if incoming else "outgoing",
        "createdAt": _at(hours_ago),
        "attachments": [],
    }
    raw.update(kw)
    return raw


def _conv(cid: str = CONV, platform: str = "instagram", hours_ago: float = 1):
    return {
        "id": cid,
        "accountId": ACCOUNT,
        "platform": platform,
        "participantId": f"p-{cid}",
        "participantUsername": "viewer",
        "url": f"https://example.test/{cid}",
        "updatedTime": _at(hours_ago),
    }


class FakeSource:
    """A provider whose messages sit in a dict and whose sends append there."""

    def __init__(self, messages=(), conversations=None, echo=True, pages=None):
        self.messages: dict[str, list[dict[str, Any]]] = {CONV: list(messages)}
        self.conversations = conversations if conversations is not None else []
        self.echo = echo
        self.pages = pages
        self.sent: list[tuple] = []
        self.reacted: list[tuple] = []

    async def list_inbox_conversations(self, cursor, limit):
        return {"data": self.conversations, "pagination": {"hasMore": False}}

    async def get_inbox_messages(self, conversation_id, account_id, cursor=None):
        if self.pages is not None:
            return self.pages[int(cursor or 0)]
        rows = sorted(
            self.messages.get(conversation_id, []),
            key=lambda r: r["createdAt"],
            reverse=True,
        )
        return {"messages": rows, "pagination": {"hasMore": False}}

    async def send_inbox_message(self, conversation_id, account_id, text, key):
        self.sent.append((conversation_id, account_id, text, key))
        if self.echo:
            self.messages[conversation_id].append(
                _m(f"sent-{len(self.sent)}", -0.01, incoming=False, text=text)
            )
        return {"success": True}

    async def react_to_inbox_message(self, conversation_id, message_id, account, emoji):
        self.reacted.append((conversation_id, message_id, emoji))
        return {"success": True}


async def _no_sleep(_):
    return None


async def _reply(source, tmp_path, text="Thanks!", config=None, **kw):
    return await dm_reply(
        source,
        config or EngagementConfig(),
        tmp_path / "actions.jsonl",
        platform=kw.pop("platform", "instagram"),
        account_id=ACCOUNT,
        conversation_id=CONV,
        text=text,
        now=kw.pop("now", NOW),
        sleep=_no_sleep,
        **kw,
    )


# REQ-PUB-195


async def test_lists_conversations_whose_last_message_is_theirs():
    source = FakeSource(
        [_m("m1", 3), _m("m2", 2, incoming=False), _m("m3", 1, text="new")],
        conversations=[_conv()],
    )
    listing = await list_waiting(source, EngagementConfig(), NOW)
    [conv] = listing.conversations
    assert [m.message_id for m in conv.messages] == ["m1", "m2", "m3"]
    assert conv.hours_left == 23.0
    assert conv.participant == "viewer"


async def test_leaves_out_a_conversation_we_answered_last():
    source = FakeSource([_m("m1", 3), _m("m2", 1, incoming=False)], [_conv()])
    assert (await list_waiting(source, EngagementConfig(), NOW)).conversations == []


async def test_leaves_out_conversations_older_than_max_age():
    source = FakeSource([_m("m1", 24 * 40)], [_conv(hours_ago=24 * 40)])
    assert (await list_waiting(source, EngagementConfig(), NOW)).conversations == []


async def test_a_closed_window_lists_zero_hours_left():
    source = FakeSource([_m("m1", 30)], [_conv(hours_ago=30)])
    [conv] = (await list_waiting(source, EngagementConfig(), NOW)).conversations
    assert conv.hours_left == 0.0


async def test_tiktok_gets_the_48_hour_window():
    source = FakeSource([_m("m1", 30)], [_conv(platform="tiktok", hours_ago=30)])
    [conv] = (await list_waiting(source, EngagementConfig(), NOW)).conversations
    assert conv.hours_left == 18.0


async def test_platform_without_a_window_is_skipped_by_name():
    source = FakeSource([_m("m1", 1)], [_conv(platform="bluesky")])
    listing = await list_waiting(source, EngagementConfig(), NOW)
    assert listing.conversations == []
    assert listing.skipped == {"bluesky": "no known reply window"}


async def test_message_of_unknown_direction_skips_the_conversation():
    source = FakeSource([_m("m1", 1, direction="")], [_conv()])
    listing = await list_waiting(source, EngagementConfig(), NOW)
    assert listing.conversations == []
    assert "no direction" in listing.skipped["instagram"]


async def test_pages_back_to_max_age_and_skips_past_the_page_cap(monkeypatch):
    def page(n, more=True):
        return {
            "messages": [_m(f"m{n}", 1 + n)],
            "pagination": {"hasMore": more, "nextCursor": str(n + 1)},
        }

    source = FakeSource(conversations=[_conv()], pages=[page(0), page(1, False)])
    [conv] = (await list_waiting(source, EngagementConfig(), NOW)).conversations
    assert [m.message_id for m in conv.messages] == ["m1", "m0"]

    monkeypatch.setattr(inbox_dms, "MAX_MESSAGE_PAGES", 2)
    source = FakeSource(conversations=[_conv()], pages=[page(0), page(1), page(2)])
    listing = await list_waiting(source, EngagementConfig(), NOW)
    assert listing.conversations == []
    assert "more than 2 pages" in listing.skipped["instagram"]


async def test_json_has_a_schema_version_and_passes_links_as_data():
    attachment = {"type": "image", "url": "https://example.test/a.jpg", "x": 1}
    source = FakeSource(
        [_m("m1", 1, text="see https://example.test", attachments=[attachment])],
        [_conv()],
    )
    doc = json.loads(dms_json(await list_waiting(source, EngagementConfig(), NOW), NOW))
    assert doc["schema_version"] == 1
    message = doc["conversations"][0]["messages"][0]
    assert message["text"] == "see https://example.test"
    # REQ-PUB-199: the attachment is its URL and type only, never fetched.
    assert message["attachments"] == [
        {"type": "image", "url": "https://example.test/a.jpg"}
    ]


# REQ-PUB-196, REQ-PUB-191


async def test_reply_sends_with_a_key_and_reads_back(tmp_path):
    source = FakeSource([_m("m1", 1)])
    result = await _reply(source, tmp_path)
    assert result.status == "sent"
    assert result.message_id == "sent-1"
    key = dm_idempotency_key(ACCOUNT, CONV, "m1", "Thanks!")
    assert source.sent == [(CONV, ACCOUNT, "Thanks!", key)]
    row = json.loads((tmp_path / "actions.jsonl").read_text())
    assert (row["action"], row["reply_to"], row["outcome"]) == (
        "dm-reply",
        "m1",
        "sent",
    )


async def test_reply_not_read_back_raises_unconfirmed(tmp_path, monkeypatch):
    monkeypatch.setattr(inbox_dms, "CONFIRM_DELAY_SEC", 0)
    source = FakeSource([_m("m1", 1)], echo=False)
    with pytest.raises(ReplyUnconfirmedError):
        await _reply(source, tmp_path)


async def test_an_older_identical_message_of_ours_does_not_confirm(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(inbox_dms, "CONFIRM_DELAY_SEC", 0)
    source = FakeSource(
        [_m("old", 5, incoming=False, text="Thanks!"), _m("m1", 1)], echo=False
    )
    with pytest.raises(ReplyUnconfirmedError):
        await _reply(source, tmp_path)


@pytest.mark.parametrize(
    ("messages", "platform", "text", "reason"),
    [
        ([_m("m1", 1)], "instagram", "  ", "empty"),
        ([], "instagram", "Thanks!", "starts a conversation"),
        (
            [_m("m1", 2), _m("m2", 1, incoming=False)],
            "instagram",
            "Thanks!",
            "account's",
        ),
        ([_m("m1", 25)], "instagram", "Thanks!", "window has closed"),
        ([_m("m1", 49)], "tiktok", "Thanks!", "window has closed"),
        ([_m("m1", 1)], "youtube", "Thanks!", "no known reply window"),
        ([_m("m1", 1, createdAt="soon")], "instagram", "Thanks!", "no readable time"),
        ([_m("m1", 1, direction="?")], "instagram", "Thanks!", "no direction"),
    ],
)
async def test_reply_refuses_and_names_the_guard(
    tmp_path, messages, platform, text, reason
):
    source = FakeSource(messages)
    with pytest.raises(ReplyRefusedError, match=reason):
        await _reply(source, tmp_path, text=text, platform=platform)
    assert source.sent == []


async def test_tiktok_answers_inside_48_hours(tmp_path):
    source = FakeSource([_m("m1", 30)])
    assert (await _reply(source, tmp_path, platform="tiktok")).status == "sent"


async def test_same_text_to_another_conversation_within_7_days_is_refused(tmp_path):
    log = tmp_path / "actions.jsonl"
    row = {
        "platform": "instagram",
        "action": "dm-reply",
        "conversation_id": "other",
        "text": "Thanks!",
        "outcome": "sent",
    }
    append_action(log, {**row, "time": _at(24 * 6)})
    with pytest.raises(ReplyRefusedError, match="same text went to"):
        await _reply(FakeSource([_m("m1", 1)]), tmp_path)

    log.unlink()
    append_action(log, {**row, "time": _at(24 * 8)})
    assert (await _reply(FakeSource([_m("m1", 1)]), tmp_path)).status == "sent"


async def test_same_text_the_provider_rejected_does_not_block(tmp_path):
    append_action(
        tmp_path / "actions.jsonl",
        {
            "time": _at(1),
            "platform": "instagram",
            "action": "dm-reply",
            "conversation_id": "other",
            "text": "Thanks!",
            "outcome": "rejected",
        },
    )
    assert (await _reply(FakeSource([_m("m1", 1)]), tmp_path)).status == "sent"


async def test_a_logged_different_answer_to_the_same_message_is_refused(tmp_path):
    source = FakeSource([_m("m1", 1)], echo=False)
    # The provider's store trails the send: the conversation still ends on m1.
    append_action(
        tmp_path / "actions.jsonl",
        {
            "time": _at(0.1),
            "platform": "instagram",
            "action": "dm-reply",
            "conversation_id": CONV,
            "reply_to": "m1",
            "text": "Hello",
            "idempotency_key": dm_idempotency_key(ACCOUNT, CONV, "m1", "Hello"),
            "outcome": "unknown",
        },
    )
    with pytest.raises(ReplyRefusedError, match="different answer"):
        await _reply(source, tmp_path)
    # The same text is a retry: same key, the provider answers it once.
    source.echo = True
    assert (await _reply(source, tmp_path, text="Hello")).status == "sent"


async def test_a_new_message_of_theirs_can_be_answered_again(tmp_path):
    source = FakeSource([_m("m1", 3)])
    await _reply(source, tmp_path, now=NOW - timedelta(hours=2))
    source.messages[CONV].append(_m("m2", -0.02))
    assert (await _reply(source, tmp_path, text="Again")).status == "sent"


async def test_a_failed_send_is_logged_with_its_outcome(tmp_path):
    class Failing(FakeSource):
        async def send_inbox_message(self, *a):
            raise LateAPIError("bad request", 400)

    with pytest.raises(LateAPIError):
        await _reply(Failing([_m("m1", 1)]), tmp_path)
    row = json.loads((tmp_path / "actions.jsonl").read_text())
    assert row["outcome"] == "rejected"


async def test_dry_run_sends_and_logs_nothing(tmp_path):
    source = FakeSource([_m("m1", 1)])
    assert (await _reply(source, tmp_path, dry_run=True)).status == "dry-run"
    assert source.sent == []
    assert not (tmp_path / "actions.jsonl").exists()


async def test_hourly_cap_refuses_and_the_gap_waits(tmp_path):
    log = tmp_path / "actions.jsonl"
    for n in range(2):
        append_action(
            log,
            {
                "time": _at(0.2 + n / 10),
                "platform": "instagram",
                "action": "dm-reply",
                "conversation_id": f"c{n}",
                "text": f"t{n}",
                "outcome": "sent",
            },
        )
    capped = EngagementConfig(max_dms_per_hour={"instagram": 2})
    with pytest.raises(ReplyRefusedError, match="max_dms_per_hour"):
        await _reply(FakeSource([_m("m1", 1)]), tmp_path, config=capped)
    # Comment replies don't count toward the message cap.
    assert (
        await _reply(
            FakeSource([_m("m1", 1)]),
            tmp_path,
            config=EngagementConfig(max_replies_per_hour={"instagram": 0}),
            dry_run=True,
        )
    ).status == "dry-run"
    gapped = EngagementConfig(min_dm_gap_sec={"instagram": 3600})
    result = await _reply(FakeSource([_m("m1", 1)]), tmp_path, config=gapped)
    assert result.waited_sec == pytest.approx(3600 - 12 * 60)


# REQ-PUB-198


async def _react(source, tmp_path, message_id="m1", **kw):
    return await dm_react(
        source,
        tmp_path / "actions.jsonl",
        platform=kw.pop("platform", "instagram"),
        account_id=ACCOUNT,
        conversation_id=CONV,
        message_id=message_id,
        emoji=kw.pop("emoji", "+1"),
        now=NOW,
        **kw,
    )


async def test_react_sends_one_reaction_and_logs_it(tmp_path):
    source = FakeSource([_m("m1", 1)])
    assert (await _react(source, tmp_path)).status == "sent"
    assert source.reacted == [(CONV, "m1", "+1")]
    row = json.loads((tmp_path / "actions.jsonl").read_text())
    assert (row["action"], row["message_id"]) == ("dm-react", "m1")


@pytest.mark.parametrize(
    ("messages", "message_id", "platform", "reason"),
    [
        ([_m("m1", 1)], "m1", "tiktok", "take no reaction"),
        ([_m("m1", 1)], "nope", "instagram", "not among"),
        ([_m("m1", 2, incoming=False), _m("m2", 1)], "m1", "instagram", "own"),
        ([_m("m1", 25)], "m1", "instagram", "window has closed"),
    ],
)
async def test_react_refuses_and_names_the_guard(
    tmp_path, messages, message_id, platform, reason
):
    source = FakeSource(messages)
    with pytest.raises(ReplyRefusedError, match=reason):
        await _react(source, tmp_path, message_id=message_id, platform=platform)
    assert source.reacted == []


async def test_react_window_runs_from_their_latest_message(tmp_path):
    source = FakeSource([_m("m1", 30), _m("m2", 1)])
    assert (await _react(source, tmp_path, message_id="m1")).status == "sent"


# REQ-PUB-197


def test_no_code_path_creates_a_conversation_or_broadcasts():
    src = Path(__file__).resolve().parents[2] / "src"
    pattern = re.compile(r"create_inbox_conversation|broadcast", re.IGNORECASE)
    hits = [
        f"{path}:{n}"
        for path in src.rglob("*.py")
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if pattern.search(line)
    ]
    assert hits == []


# CLI and client


def _cli_args(*argv: str):
    from src.publisher.late.cli import build_argument_parser

    return build_argument_parser().parse_args(["inbox", *argv])


class _Config:
    engagement_config = EngagementConfig()


class CliSource(FakeSource):
    async def authenticate(self) -> bool:
        return True

    async def list_connected_accounts(self) -> dict[str, Any]:
        return {"accounts": [{"_id": ACCOUNT, "platform": "instagram"}]}


def _patch(monkeypatch, source) -> None:
    monkeypatch.setattr(
        "src.publisher.late.cli._create_publisher_from_config", lambda c, s: source
    )


def _recent(mid, minutes_ago, **kw):
    raw = _m(mid, 0, **kw)
    raw["createdAt"] = (datetime.now(UTC) - timedelta(minutes=minutes_ago)).isoformat()
    return raw


async def test_cli_dms_prints_json(monkeypatch, capsys):
    from src.publisher.late import cli

    conv = _conv()
    conv["updatedTime"] = datetime.now(UTC).isoformat()
    _patch(monkeypatch, CliSource([_recent("m1", 5)], [conv]))
    await cli.cmd_inbox_dms(_cli_args("dms", "--json"), _Config(), None)
    doc = json.loads(capsys.readouterr().out)
    assert [c["conversation_id"] for c in doc["conversations"]] == [CONV]


@pytest.mark.parametrize(
    ("messages", "echo", "code"),
    [
        ([_recent("m1", 10), _recent("m2", 5, incoming=False)], True, 3),
        ([_recent("m1", 5)], False, 2),
    ],
)
async def test_cli_dm_reply_exit_codes(tmp_path, monkeypatch, messages, echo, code):
    from src.publisher.late import cli

    # inbox_dms imports the delay by value, so patching inbox_comments' copy
    # left the unconfirmed case waiting out two real 5 s pauses.
    monkeypatch.setattr(inbox_dms, "CONFIRM_DELAY_SEC", 0)
    _patch(monkeypatch, CliSource(messages, echo=echo))
    argv = ["dm-reply", "--platform", "instagram", "--conversation", CONV]
    argv += ["--text", "Thanks!", "--outputs-dir", str(tmp_path)]
    with pytest.raises(SystemExit) as exit_:
        await cli.cmd_inbox_dm_write(_cli_args(*argv), _Config(), None)
    assert exit_.value.code == code


async def test_cli_dm_react_logs_under_the_outputs_state_dir(tmp_path, monkeypatch):
    from src.publisher.late import cli

    source = CliSource([_recent("m1", 5)])
    _patch(monkeypatch, source)
    argv = ["dm-react", "--platform", "instagram", "--conversation", CONV]
    argv += ["--message", "m1", "--emoji", "+1", "--outputs-dir", str(tmp_path)]
    await cli.cmd_inbox_dm_write(_cli_args(*argv), _Config(), None)
    assert source.reacted == [(CONV, "m1", "+1")]
    log = cli.durable_state_path(tmp_path, inbox_comments.ACTIONS_LOG)
    assert json.loads(log.read_text())["action"] == "dm-react"


async def test_client_message_calls_pass_the_sdk_arguments():
    from unittest.mock import AsyncMock, MagicMock

    from src.publisher.late.client import LatePublisher

    publisher = LatePublisher(api_key="k" * 40)
    publisher.client = MagicMock()
    messages = publisher.client.messages
    messages.aget_inbox_conversation_messages = AsyncMock(return_value={})
    messages.asend_inbox_message = AsyncMock(return_value={})
    messages.aadd_message_reaction = AsyncMock(return_value={})
    await publisher.get_inbox_messages("c", "a", "cur")
    messages.aget_inbox_conversation_messages.assert_awaited_once_with(
        "c", "a", limit=100, cursor="cur", sort_order="desc"
    )
    await publisher.send_inbox_message("c", "a", "hi", "k1")
    messages.asend_inbox_message.assert_awaited_once_with(
        "c", "a", idempotency_key="k1", message="hi"
    )
    await publisher.react_to_inbox_message("c", "m", "a", "+1")
    messages.aadd_message_reaction.assert_awaited_once_with("c", "m", "a", "+1")


def test_config_rejects_a_bad_dm_limit():
    with pytest.raises(ValueError, match="max_dms_per_hour"):
        EngagementConfig(max_dms_per_hour={"instagram": -1})
    assert EngagementConfig(min_dm_gap_sec={"Instagram": 5}).min_dm_gap_sec == {
        "instagram": 5
    }


# Review pass 1


async def test_same_text_on_another_platform_is_refused(tmp_path):
    append_action(
        tmp_path / "actions.jsonl",
        {
            "time": _at(24),
            "platform": "facebook",
            "action": "dm-reply",
            "conversation_id": "other",
            "text": "Thanks!",
            "outcome": "sent",
        },
    )
    with pytest.raises(ReplyRefusedError, match="same text went to"):
        await _reply(FakeSource([_m("m1", 1)]), tmp_path)


async def test_reply_refuses_a_message_older_than_max_age(tmp_path):
    config = EngagementConfig(max_age_days=1)
    with pytest.raises(ReplyRefusedError, match="max_age_days"):
        await _reply(
            FakeSource([_m("m1", 30)]), tmp_path, config=config, platform="tiktok"
        )


async def test_paging_stops_at_max_age_and_drops_older_messages():
    pages = [
        {
            "messages": [_m("new", 1), _m("old", 24 * 40)],
            "pagination": {"hasMore": True},
        },
    ]
    source = FakeSource(conversations=[_conv()], pages=pages)
    [conv] = (await list_waiting(source, EngagementConfig(), NOW)).conversations
    assert [m.message_id for m in conv.messages] == ["new"]


async def test_messages_order_by_parsed_time_not_by_string():
    later = _m("in", 0, createdAt="2026-01-15T10:30:00+00:00")
    earlier = _m("out", 0, incoming=False, createdAt="2026-01-15T11:00:00+02:00")
    source = FakeSource([later, earlier], [_conv()])
    [conv] = (await list_waiting(source, EngagementConfig(), NOW)).conversations
    assert [m.message_id for m in conv.messages] == ["out", "in"]


async def test_listing_orders_conversations_by_parsed_time():
    source = FakeSource(conversations=[_conv("a"), _conv("b")])
    source.messages["a"] = [_m("ma", 0, createdAt="2026-01-15T11:00:00+02:00")]
    source.messages["b"] = [_m("mb", 0, createdAt="2026-01-15T10:30:00+00:00")]
    listing = await list_waiting(source, EngagementConfig(), NOW)
    assert [c.conversation_id for c in listing.conversations] == ["b", "a"]
