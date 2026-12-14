"""Listing and answering comments (REQ-PUB-188 to REQ-PUB-191, 193, 194)."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest

from src.publisher import inbox_comments
from src.publisher.inbox_comments import (
    ReplyRefusedError,
    ReplyUnconfirmedError,
    append_action,
    idempotency_key,
    list_unanswered,
    listing_json,
    reply,
)
from src.publisher.models import EngagementConfig

NOW = datetime(2026, 1, 15, 12, 0, tzinfo=UTC)
ACCOUNT = "acc-test"
POST = "post-test"


def _at(hours_ago: float) -> str:
    return (NOW - timedelta(hours=hours_ago)).isoformat()


def _c(cid: str, hours_ago: float, owner: bool = False, text: str = "hi", **extra):
    raw = {
        "id": cid,
        "message": text,
        "createdTime": _at(hours_ago),
        "from": {"id": f"u-{cid}", "name": "Viewer", "isOwner": owner},
        "canReply": True,
        "replies": [],
    }
    raw.update(extra)
    return raw


class FakeSource:
    """A provider whose comments sit in a dict and whose replies append there."""

    def __init__(self, comments=(), posts=None, platform="youtube", echo=True):
        self.comments = {POST: list(comments)}
        self.posts = posts
        self.platform = platform
        self.echo = echo
        self.sent: list[tuple] = []
        self.reads: list[tuple] = []

    async def list_inbox_comment_posts(self, cursor, limit):
        posts = self.posts
        if posts is None:
            posts = [
                {
                    "id": POST,
                    "platform": self.platform,
                    "accountId": ACCOUNT,
                    "commentCount": len(self.comments[POST]),
                }
            ]
        return {"data": posts, "pagination": {"hasMore": False}, "meta": {}}

    async def get_inbox_post_comments(
        self, post_id, account_id, cursor=None, comment_id=None
    ):
        self.reads.append((post_id, comment_id))
        if comment_id is not None:
            top = next(c for c in self.comments[post_id] if c["id"] == comment_id)
            return {"comments": list(top.get("_all_replies") or top["replies"])}
        return {"comments": self.comments.get(post_id, [])}

    async def reply_to_inbox_comment(
        self, post_id, account_id, text, comment_id, idempotency_key
    ):
        self.sent.append((post_id, account_id, text, comment_id, idempotency_key))
        if self.echo:
            top = next(c for c in self.comments[post_id] if c["id"] == comment_id)
            top["replies"].append(_c("mine", 0, owner=True, text=text))
            top["replyCount"] = len(top["replies"])
        return {"success": True}


def _config(**kw) -> EngagementConfig:
    return EngagementConfig(**kw)


async def _no_sleep(_sec: float) -> None:
    return None


async def _reply(source, tmp_path, comment_id="c1", text="Thanks!", **kw):
    config = kw.pop("config", _config())
    return await reply(
        source,
        config,
        tmp_path / "actions.jsonl",
        platform=source.platform,
        account_id=ACCOUNT,
        post_id=POST,
        comment_id=comment_id,
        text=text,
        now=NOW,
        sleep=kw.pop("sleep", _no_sleep),
        **kw,
    )


# REQ-PUB-188: the listing


async def test_lists_viewer_comments_no_owner_reply_follows():
    answered = _c("a", 5, replies=[_c("a-r", 4, owner=True)])
    open_ = _c("b", 3)
    after_ours = _c("c", 6, replies=[_c("c-r", 5, owner=True), _c("c-v", 2)])
    source = FakeSource([answered, open_, after_ours])
    listing = await list_unanswered(source, _config(), NOW)
    assert [c.comment_id for c in listing.comments] == ["c-v", "b"]
    assert listing.comments[0].thread_id == "c"


async def test_listing_drops_comments_past_the_age_limit():
    source = FakeSource([_c("old", 24 * 31), _c("new", 1)])
    listing = await list_unanswered(source, _config(max_age_days=30), NOW)
    assert [c.comment_id for c in listing.comments] == ["new"]


async def test_a_thread_with_replies_past_the_inline_ones_is_unknown():
    # Three replies inline, five in all: the owner's answer may be among the rest.
    hidden = [_c(f"r{i}", 9 - i) for i in range(4)] + [_c("r-own", 1, owner=True)]
    top = _c("t", 10, replies=hidden[:3], replyCount=5)
    listing = await list_unanswered(FakeSource([top]), _config(), NOW)
    assert listing.comments == []
    assert "not all read" in listing.skipped["youtube"]


async def test_replies_has_more_alone_makes_the_thread_unknown():
    top = _c("t", 10, replies=[_c("r", 5)], replyCount=1, repliesHasMore=True)
    listing = await list_unanswered(FakeSource([top]), _config(), NOW)
    assert listing.comments == []


async def test_listing_skips_a_thread_whose_replies_could_not_be_read():
    top = _c("t", 10, replies=[_c("r1", 2)], replyCount=4)
    source = FakeSource([top])
    listing = await list_unanswered(source, _config(), NOW)
    assert listing.comments == []
    assert "not all read" in listing.skipped["youtube"]


async def test_a_failed_post_read_names_the_platform_and_keeps_the_rest():
    source = FakeSource([_c("ok", 1)])
    source.posts = [
        {"id": POST, "platform": "youtube", "accountId": ACCOUNT, "commentCount": 1},
        {
            "id": "gone",
            "platform": "instagram",
            "accountId": ACCOUNT,
            "commentCount": 2,
        },
    ]

    real = source.get_inbox_post_comments

    async def flaky(post_id, account_id, cursor=None, comment_id=None):
        if post_id == "gone":
            raise httpx.ConnectError("down")
        return await real(post_id, account_id, cursor, comment_id)

    source.get_inbox_post_comments = flaky  # type: ignore[method-assign]
    listing = await list_unanswered(source, _config(), NOW)
    assert [c.comment_id for c in listing.comments] == ["ok"]
    assert "gone" in listing.skipped["instagram"]


async def test_listing_json_carries_a_schema_version():
    listing = await list_unanswered(FakeSource([_c("x", 1)]), _config(), NOW)
    doc = json.loads(listing_json(listing, NOW))
    assert doc["schema_version"] == 1
    assert doc["comments"][0]["comment_id"] == "x"


# REQ-PUB-189, REQ-PUB-191: the reply and its read-back


async def test_reply_sends_under_the_thread_and_reads_it_back(tmp_path):
    source = FakeSource([_c("t", 5, replies=[_c("v", 2)])])
    result = await _reply(source, tmp_path, comment_id="v", text=" Thanks! ")
    assert result.status == "sent"
    assert result.reply_id == "mine"
    post, account, text, parent, key = source.sent[0]
    assert (post, account, text, parent) == (POST, ACCOUNT, "Thanks!", "t")
    assert key == idempotency_key(ACCOUNT, "v", "Thanks!")


async def test_the_idempotency_key_is_stable_per_comment_and_text():
    assert idempotency_key("a", "c", "Hi ") == idempotency_key("a", "c", "Hi")
    assert idempotency_key("a", "c", "Hi") != idempotency_key("a", "d", "Hi")
    assert idempotency_key("a", "c", "Hi") != idempotency_key("a", "c", "Hey")


async def test_a_reply_not_found_on_read_back_is_unconfirmed(tmp_path):
    source = FakeSource([_c("c1", 2)], echo=False)
    with pytest.raises(ReplyUnconfirmedError):
        await _reply(source, tmp_path)
    assert len(source.sent) == 1


async def test_dry_run_checks_the_guards_and_sends_nothing(tmp_path):
    source = FakeSource([_c("c1", 2)])
    result = await _reply(source, tmp_path, dry_run=True)
    assert result.status == "dry-run"
    assert source.sent == []
    assert not (tmp_path / "actions.jsonl").exists()


async def test_a_second_identical_reply_is_refused(tmp_path):
    source = FakeSource([_c("c1", 2)])
    await _reply(source, tmp_path)
    with pytest.raises(ReplyRefusedError, match="already replied"):
        await _reply(source, tmp_path)
    assert len(source.sent) == 1


# REQ-PUB-190: the guards


@pytest.mark.parametrize(
    ("comment", "text", "reason"),
    [
        (_c("c1", 2), "   ", "empty reply text"),
        (_c("c1", 2, owner=True), "Hi", "account's own"),
        (_c("c1", 24 * 40), "Hi", "max_age_days"),
        (_c("c1", 2, canReply=False), "Hi", "cannot be replied to"),
        (
            _c("c1", 5, replies=[_c("own", 1, owner=True)]),
            "Hi",
            "already replied",
        ),
        (_c("c1", 2, replies=[_c("r", 1)], replyCount=3), "Hi", "could not all"),
    ],
)
async def test_guards_refuse_and_name_the_reason(tmp_path, comment, text, reason):
    source = FakeSource([comment])
    with pytest.raises(ReplyRefusedError, match=reason):
        await _reply(source, tmp_path, text=text)
    assert source.sent == []


async def test_an_unknown_comment_is_refused(tmp_path):
    with pytest.raises(ReplyRefusedError, match="not found"):
        await _reply(FakeSource([_c("c1", 2)]), tmp_path, comment_id="nope")


async def test_the_hourly_cap_refuses_past_the_limit(tmp_path):
    log = tmp_path / "actions.jsonl"
    for minutes in (10, 20):
        append_action(
            log,
            {
                "time": (NOW - timedelta(minutes=minutes)).isoformat(),
                "platform": "youtube",
                "action": "reply",
            },
        )
    append_action(
        log,
        {"time": _at(2), "platform": "youtube", "action": "reply"},
    )
    config = _config(max_replies_per_hour={"YouTube": 2})
    with pytest.raises(ReplyRefusedError, match="max_replies_per_hour 2"):
        await _reply(FakeSource([_c("c1", 2)]), tmp_path, config=config)


async def test_the_gap_waits_out_the_rest_since_the_last_reply(tmp_path):
    append_action(
        tmp_path / "actions.jsonl",
        {
            "time": (NOW - timedelta(seconds=40)).isoformat(),
            "platform": "youtube",
            "action": "reply",
        },
    )
    waits: list[float] = []

    async def sleep(sec: float) -> None:
        waits.append(sec)

    config = _config(min_reply_gap_sec={"youtube": 100})
    result = await _reply(
        FakeSource([_c("c1", 2)]), tmp_path, config=config, sleep=sleep
    )
    assert waits[0] == pytest.approx(60)
    assert result.waited_sec == pytest.approx(60)


# REQ-PUB-193: the action log


async def test_every_send_is_logged_even_when_it_fails(tmp_path):
    source = FakeSource([_c("c1", 2)])

    async def broken(*_a, **_k) -> dict[str, Any]:
        raise httpx.ReadTimeout("slow")

    source.reply_to_inbox_comment = broken  # type: ignore[method-assign]
    with pytest.raises(httpx.ReadTimeout):
        await _reply(source, tmp_path)
    rows = [
        json.loads(x) for x in (tmp_path / "actions.jsonl").read_text().splitlines()
    ]
    assert rows[0]["comment_id"] == "c1"
    assert rows[0]["answer"].startswith("error:")
    assert rows[0]["idempotency_key"] == idempotency_key(ACCOUNT, "c1", "Thanks!")


async def test_a_sent_reply_logs_the_provider_answer(tmp_path):
    await _reply(FakeSource([_c("c1", 2)]), tmp_path)
    row = json.loads((tmp_path / "actions.jsonl").read_text())
    assert row["answer"] == {"success": True}
    assert row["action"] == "reply"


# Config


@pytest.mark.parametrize(
    "bad",
    [
        {"max_age_days": 0},
        {"max_age_days": "30"},
        {"max_age_days": True},
        {"min_reply_gap_sec": {"youtube": -1}},
        {"max_replies_per_hour": ["youtube"]},
    ],
)
def test_bad_engagement_values_fail_the_load(bad):
    with pytest.raises(ValueError, match="engagement"):
        EngagementConfig(**bad)


def test_platform_keys_are_lowercased():
    config = EngagementConfig(min_reply_gap_sec={"YouTube": 5})
    assert config.min_reply_gap_sec == {"youtube": 5}


def test_a_malformed_log_line_is_skipped(tmp_path):
    log = tmp_path / "actions.jsonl"
    log.write_text('not json\n["list"]\n')
    assert inbox_comments._log_rows(log) == []


# The CLI


def _cli_args(*argv: str):
    from src.publisher.late.cli import build_argument_parser

    return build_argument_parser().parse_args(["inbox", *argv])


class _Config:
    engagement_config = EngagementConfig()


class CliSource(FakeSource):
    """A FakeSource the CLI can authenticate and list accounts on."""

    def __init__(self, *a, accounts=None, **kw):
        super().__init__(*a, **kw)
        self.accounts = accounts or [{"_id": ACCOUNT, "platform": "youtube"}]

    async def authenticate(self) -> bool:
        return True

    async def list_connected_accounts(self) -> dict[str, Any]:
        return {"accounts": self.accounts}


def _patch(monkeypatch, source) -> None:
    monkeypatch.setattr(
        "src.publisher.late.cli._create_publisher_from_config", lambda c, s: source
    )


def _reply_argv(tmp_path, *extra: str) -> list[str]:
    return [
        "reply",
        "--platform",
        "youtube",
        "--post",
        POST,
        "--comment",
        "c1",
        "--text",
        "Thanks!",
        "--outputs-dir",
        str(tmp_path),
        *extra,
    ]


async def test_cli_comments_prints_json(monkeypatch, capsys):
    from src.publisher.late import cli

    recent = (datetime.now(UTC) - timedelta(hours=1)).isoformat()
    _patch(monkeypatch, CliSource([_c("c1", 0, createdTime=recent)]))
    await cli.cmd_inbox_comments(_cli_args("comments", "--json"), _Config(), None)
    doc = json.loads(capsys.readouterr().out)
    assert [c["comment_id"] for c in doc["comments"]] == ["c1"]


@pytest.mark.parametrize(
    ("comment", "echo", "code"),
    [
        (_c("c1", 0, owner=True), True, 3),
        (_c("c1", 0), False, 2),
    ],
)
async def test_cli_reply_exit_codes(tmp_path, monkeypatch, comment, echo, code):
    from src.publisher.late import cli

    comment["createdTime"] = (datetime.now(UTC) - timedelta(hours=1)).isoformat()
    _patch(monkeypatch, CliSource([comment], echo=echo))
    monkeypatch.setattr(inbox_comments, "CONFIRM_DELAY_SEC", 0)
    with pytest.raises(SystemExit) as exit_:
        await cli.cmd_inbox_reply(_cli_args(*_reply_argv(tmp_path)), _Config(), None)
    assert exit_.value.code == code


async def test_cli_reply_logs_under_the_outputs_state_dir(tmp_path, monkeypatch):
    from src.publisher.late import cli

    comment = _c("c1", 0, createdTime=datetime.now(UTC).isoformat())
    source = CliSource([comment])
    _patch(monkeypatch, source)
    await cli.cmd_inbox_reply(_cli_args(*_reply_argv(tmp_path)), _Config(), None)
    assert source.sent[0][1] == ACCOUNT
    log = cli.durable_state_path(tmp_path, inbox_comments.ACTIONS_LOG)
    assert json.loads(log.read_text())["comment_id"] == "c1"


async def test_cli_reply_needs_an_account_id_when_two_are_connected(
    tmp_path, monkeypatch
):
    from src.publisher.late import cli

    accounts = [
        {"_id": "a1", "platform": "youtube"},
        {"_id": "a2", "platform": "youtube"},
    ]
    _patch(monkeypatch, CliSource([_c("c1", 0)], accounts=accounts))
    with pytest.raises(SystemExit) as exit_:
        await cli.cmd_inbox_reply(_cli_args(*_reply_argv(tmp_path)), _Config(), None)
    assert exit_.value.code == 1


# Review findings: a stale page, an older identical reply, YouTube's re-read


async def test_a_different_reply_after_a_logged_send_is_refused(tmp_path):
    # The provider's page is cached: the first reply never shows in it.
    source = FakeSource([_c("c1", 2)], echo=False)
    with pytest.raises(ReplyUnconfirmedError):
        await _reply(source, tmp_path, text="Thanks!")
    with pytest.raises(ReplyRefusedError, match="different reply"):
        await _reply(source, tmp_path, text="Thank you!")
    assert len(source.sent) == 1


async def test_a_retry_with_the_same_text_reuses_the_key(tmp_path):
    source = FakeSource([_c("c1", 2)], echo=False)
    for _ in range(2):
        with pytest.raises(ReplyUnconfirmedError):
            await _reply(source, tmp_path, text="Thanks!")
    assert len(source.sent) == 2
    assert source.sent[0][4] == source.sent[1][4]


async def test_an_older_identical_reply_does_not_confirm_a_new_one(tmp_path):
    thread = _c(
        "t",
        9,
        replies=[_c("old-own", 8, owner=True, text="Thanks!"), _c("v", 2)],
    )
    source = FakeSource([thread], echo=False)
    with pytest.raises(ReplyUnconfirmedError):
        await _reply(source, tmp_path, comment_id="v", text="Thanks!")


async def test_a_reread_that_lists_top_level_comments_keeps_the_thread_apart():
    # YouTube ignores the comment id and returns the post's top-level list.
    top = _c("t", 10, replies=[_c("r1", 5)], replyCount=6)
    other = _c("x", 3)
    source = FakeSource([top, other])
    real = source.get_inbox_post_comments

    async def youtube(post_id, account_id, cursor=None, comment_id=None):
        return await real(post_id, account_id, cursor, None)

    source.get_inbox_post_comments = youtube  # type: ignore[method-assign]
    listing = await list_unanswered(source, _config(), NOW)
    assert [(c.comment_id, c.parent_id) for c in listing.comments] == [("x", None)]
    assert "not all read" in listing.skipped["youtube"]


async def test_a_comment_without_an_owner_flag_makes_the_thread_unknown():
    reply_ = _c("r", 1)
    del reply_["from"]
    source = FakeSource([_c("t", 5, replies=[reply_])])
    listing = await list_unanswered(source, _config(), NOW)
    assert listing.comments == []
    assert "not all read" in listing.skipped["youtube"]


async def test_a_comment_with_no_readable_time_is_refused(tmp_path):
    comment = _c("c1", 2)
    comment["createdTime"] = "yesterday"
    with pytest.raises(ReplyRefusedError, match="no readable time"):
        await _reply(FakeSource([comment]), tmp_path)


async def test_a_reply_after_a_top_level_reread_goes_under_its_own_comment(tmp_path):
    top = _c("t", 10, replies=[_c("r1", 5)], replyCount=6)
    source = FakeSource([top, _c("x", 3)])
    real = source.get_inbox_post_comments

    async def youtube(post_id, account_id, cursor=None, comment_id=None):
        return await real(post_id, account_id, cursor, None)

    source.get_inbox_post_comments = youtube  # type: ignore[method-assign]
    await _reply(source, tmp_path, comment_id="x")
    assert source.sent[0][3] == "x"


async def test_a_rejected_send_does_not_lock_the_comment(tmp_path):
    from late.client.exceptions import LateAPIError

    source = FakeSource([_c("c1", 2)])
    real = source.reply_to_inbox_comment

    async def refuse_once(*args):
        if not source.sent:
            source.sent.append(args)
            raise LateAPIError("text too long", status_code=400)
        return await real(*args)

    source.reply_to_inbox_comment = refuse_once  # type: ignore[method-assign]
    with pytest.raises(LateAPIError):
        await _reply(source, tmp_path, text="A long reply")
    result = await _reply(source, tmp_path, text="Short")
    assert result.status == "sent"
    rows = [
        json.loads(x) for x in (tmp_path / "actions.jsonl").read_text().splitlines()
    ]
    assert [r["outcome"] for r in rows] == ["rejected", "sent"]


async def test_a_timed_out_send_still_locks_other_text(tmp_path):
    source = FakeSource([_c("c1", 2)])

    async def slow(*_a) -> dict[str, Any]:
        raise httpx.ReadTimeout("slow")

    source.reply_to_inbox_comment = slow  # type: ignore[method-assign]
    with pytest.raises(httpx.ReadTimeout):
        await _reply(source, tmp_path, text="One")
    with pytest.raises(ReplyRefusedError, match="different reply"):
        await _reply(source, tmp_path, text="Two")


# REQ-PUB-192: moderation


class ModSource(CliSource):
    """A provider that records moderation calls."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.moderated: list[tuple] = []

    async def hide_inbox_comment(self, post_id, comment_id, account_id, hidden):
        self.moderated.append(("hide" if hidden else "unhide", comment_id))
        return {"success": True}

    async def set_comment_moderation(self, post_id, comment_id, account_id, status):
        self.moderated.append((status, comment_id))
        return {"success": True}


async def _moderate(source, tmp_path, action, **kw):
    return await inbox_comments.moderate(
        source,
        tmp_path / "actions.jsonl",
        action=action,
        platform=source.platform,
        account_id=ACCOUNT,
        post_id=POST,
        comment_id=kw.pop("comment_id", "c1"),
        **kw,
    )


@pytest.mark.parametrize(
    ("action", "hidden", "call"),
    [("hide", False, ("hide", "c1")), ("unhide", True, ("unhide", "c1"))],
)
async def test_hide_and_unhide_send_and_log(tmp_path, action, hidden, call):
    source = ModSource(
        [_c("c1", 2, canHide=True, isHidden=hidden)], platform="instagram"
    )
    result = await _moderate(source, tmp_path, action)
    assert result.status == "sent"
    assert source.moderated == [call]
    row = json.loads((tmp_path / "actions.jsonl").read_text())
    assert (row["action"], row["comment_id"], row["outcome"]) == (action, "c1", "sent")


@pytest.mark.parametrize(
    ("platform", "action", "comment", "reason"),
    [
        ("instagram", "hide", _c("c1", 2, canHide=False), "cannot be hidden"),
        ("instagram", "hide", _c("c1", 2, canHide=True, isHidden=True), "already"),
        ("instagram", "unhide", _c("c1", 2, canHide=True), "not hidden"),
        ("instagram", "hide", _c("c1", 2, owner=True, canHide=True), "own"),
        ("youtube", "hide", _c("c1", 2, canHide=True), "use hold"),
        ("instagram", "hold", _c("c1", 2), "only youtube"),
        ("tiktok", "release", _c("c1", 2), "only youtube"),
        ("youtube", "hold", _c("c1", 2, owner=True), "own"),
        ("instagram", "hide", _c("c1", 2, canHide=True, **{"from": {}}), "author"),
        ("youtube", "hold", {**_c("c1", 2), "from": None}, "author"),
    ],
)
async def test_moderation_refuses_and_names_the_reason(
    tmp_path, platform, action, comment, reason
):
    source = ModSource([comment], platform=platform)
    with pytest.raises(ReplyRefusedError, match=reason):
        await _moderate(source, tmp_path, action)
    assert source.moderated == []
    assert not (tmp_path / "actions.jsonl").exists()


async def test_hold_and_release_set_the_youtube_status(tmp_path):
    source = ModSource([_c("c1", 2)])
    await _moderate(source, tmp_path, "hold")
    # A held comment may be gone from the listing: release does not look it up.
    source.comments[POST] = []
    await _moderate(source, tmp_path, "release")
    assert source.moderated == [("heldForReview", "c1"), ("published", "c1")]


async def test_moderation_dry_run_sends_nothing(tmp_path):
    source = ModSource([_c("c1", 2, canHide=True)], platform="instagram")
    result = await _moderate(source, tmp_path, "hide", dry_run=True)
    assert result.status == "dry-run"
    assert source.moderated == []


async def test_a_moderation_of_a_missing_comment_is_refused(tmp_path):
    source = ModSource([_c("c1", 2, canHide=True)], platform="instagram")
    with pytest.raises(ReplyRefusedError, match="not found"):
        await _moderate(source, tmp_path, "hide", comment_id="nope")


async def test_moderation_does_not_count_toward_the_reply_limits(tmp_path):
    source = ModSource([_c("c1", 2, canHide=True), _c("c2", 1)], platform="instagram")
    await _moderate(source, tmp_path, "hide")
    config = _config(max_replies_per_hour={"instagram": 1})
    result = await _reply(source, tmp_path, comment_id="c2", config=config)
    assert result.status == "sent"


async def test_cli_hold_release_and_refusal_exit(tmp_path, monkeypatch):
    from src.publisher.late import cli

    source = ModSource([_c("c1", 0, createdTime=datetime.now(UTC).isoformat())])
    _patch(monkeypatch, source)
    argv = ["--platform", "youtube", "--post", POST, "--comment", "c1"]
    argv += ["--outputs-dir", str(tmp_path)]
    await cli.cmd_inbox_moderate(_cli_args("hold", *argv, "--release"), _Config(), None)
    assert source.moderated == [("published", "c1")]
    with pytest.raises(SystemExit) as exit_:
        await cli.cmd_inbox_moderate(_cli_args("hide", *argv), _Config(), None)
    assert exit_.value.code == 3


# The client wrappers pass the SDK what it expects


@pytest.mark.parametrize(
    ("hidden", "method"),
    [(True, "ahide_inbox_comment"), (False, "aunhide_inbox_comment")],
)
async def test_client_hide_calls_the_matching_sdk_method(hidden, method):
    from unittest.mock import AsyncMock, MagicMock

    from src.publisher.late.client import LatePublisher

    publisher = LatePublisher(api_key="k" * 40)
    publisher.client = MagicMock()
    sdk = AsyncMock(return_value={"success": True})
    setattr(publisher.client.comments, method, sdk)
    assert await publisher.hide_inbox_comment("p", "c", "a", hidden) == {
        "success": True
    }
    sdk.assert_awaited_once_with("p", "c", "a")


async def test_client_moderation_names_youtube_and_the_status():
    from unittest.mock import AsyncMock, MagicMock

    from src.publisher.late.client import LatePublisher

    publisher = LatePublisher(api_key="k" * 40)
    publisher.client = MagicMock()
    sdk = AsyncMock(return_value={"success": True})
    publisher.client.comments.aset_comment_moderation = sdk
    await publisher.set_comment_moderation("p", "c", "a", "heldForReview")
    sdk.assert_awaited_once_with("p", "c", "a", "youtube", "heldForReview")
