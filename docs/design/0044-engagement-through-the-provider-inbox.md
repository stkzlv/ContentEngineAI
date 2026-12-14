# 0044. Engagement through the provider inbox

- **Status:** Implemented
- **Issue:** #926, #924, #925
- **Requirements:** REQ-PUB-182 to REQ-PUB-199

## Context

An installation answers viewer comments and direct messages by hand or through a browser session on each platform. An unattended engagement run first checks whether anything changed since its last look, and that check also needs the browser: when the browser isn't available or a page doesn't load, the run either does a full pass for nothing or raises an alert.

The provider the publisher already uses has an inbox API that reads and writes comments on YouTube, Instagram and TikTok, and direct messages on Instagram and TikTok, including posts it did not publish. The `comments` command (REQ-PUB-167) reads one published record's comments and writes nothing.

What the provider returns, read from the API with an installation's key (grade A, the provider's own responses):

- `GET /v1/inbox/comments` lists **posts**, not comments: each post's id, platform, creation time and `commentCount`, paged by cursor. Its `since` filter is on the post's creation time, so a new comment on an old post shows only as a changed count. The provider caches the listing for up to 10 minutes.
- `GET /v1/inbox/conversations` lists conversations with the last message's text, the platform's `updatedTime` and `unreadCount`. Its `updatedAt` moves on every provider sync, so it is no signal.
- Both listings name in `meta.accountsSkipped` the accounts whose connection grants no inbox access (a TikTok account not connected through TikTok's Business app), and in `meta.failedAccounts` the ones whose read failed. YouTube is always skipped in the conversation listing: it has no direct messages.
- `GET /v1/accounts/health` reports `needsReconnect`, `tokenValid` and `tokenExpiresAt`; `GET /v1/accounts` adds `rateLimitedUntil` and the token's lifetime (`metadata.expires_in`). YouTube's access token lives an hour and TikTok's a day, and the provider refreshes both, so their expiry is always within the day.
- The API allows 600 requests a minute per key; a 429 surfaces in the SDK as `LateRateLimitError` with the reset time.

## Goals

- Tell an unattended run, without a browser, which platforms have new comment or message activity since its last check (#926).
- Read and answer viewer comments, and moderate them where the platform allows, with guards that make a repeated or mistaken call harmless (#924).
- Read and answer direct messages inside each platform's reply window, never starting a conversation (#925).

## Non-goals

- Writing reply text. The caller decides what to say; the pipeline enforces the mechanics and the guards.
- Webhooks. The provider can push `comment.received` and `message.received`, but a local installation has no public HTTPS endpoint that answers within 5 seconds.
- Comment-to-DM automation (#728), creator hearts on YouTube, and blocking accounts (the provider has no call for either).

## Design

All commands sit under `python -m src.publisher.late inbox` and live in `src/publisher/inbox.py`. They read and write through `LatePublisher` methods that call the SDK's async inbox calls directly; the inbox module handles a 429 itself, waiting once until the reset when that is at most 60 seconds away.

### `inbox changes` (shipped)

Reads the comment listing and the conversation listing once each, every page, and the account health and account list. Per connected platform it reports:

- the comment total and the number of posts with comments;
- for Instagram and TikTok, the conversation count, unread messages and the newest message time;
- the account state: `ok`, `needs reconnect`, `token expires within 24 h` (only for a token issued for longer than a day), `rate limited until <time>`, or `missing scope: inbox` when the provider skips the account;
- a signature: a short hash over each post's `id|commentCount` and each conversation's `id|updatedTime|unreadCount|<hash of the last message>`, sorted. A comment added, answered (our reply counts) or removed moves a post's count; a message arriving, read or answered moves its conversation. An edited comment moves nothing, since the listing carries no comment text.

A platform whose listing failed, was skipped, ran past 40 pages or reported more pages without a cursor has no signature and is `unknown`, never `unchanged`. Platforms stored in the state file are always reported, so one whose every read failed reads `unknown` instead of dropping out, and the command exits non-zero when it could read no platform at all. The provider's rate-limit reset arrives as a naive local time from the SDK and is converted as such. With `--since-state <file>` the command compares each signature with the stored one (`changed` when none is stored); with `--save` it writes the new signatures, keeping the stored one for a platform it could not read, so an unknown run doesn't make the next run say `unchanged` falsely. `--json` prints one document with `schema_version`, and the log lines go to stderr so stdout holds only the document. The command writes nothing to any platform.

Tests: `tests/publisher/test_inbox_changes.py` covers the counts, each signature input, order independence, the three statuses, the state file, failed, skipped and unfinished listings, each account state, the 429 wait and its cap, and the CLI's JSON and state round trip.

### `inbox comments`, `inbox reply`, `inbox hide|unhide|hold` (#924)

`inbox comments` reads each post with comments from the listing, then its comments (`GET /v1/inbox/comments/{postId}`), and keeps the viewer comments from the last `engagement.max_age_days` days that have no reply from the account. Each carries the provider's capability flags (`canReply`, `canHide`, `canLike`, `canDelete`), which the write commands read before acting. `inbox reply` sends an `Idempotency-Key` derived from the account, comment and text; refuses the account's own comment, an old one, an answered one or one with `canReply: false`; and reads the thread back before reporting success. Every write appends one line to `engagement_actions.jsonl` in the outputs state directory. Config, all optional:

```yaml
engagement:
  max_age_days: 30
  min_reply_gap_sec: {}      # per platform, e.g. instagram: 350
  max_replies_per_hour: {}   # per platform
```

### `inbox dms`, `inbox dm-reply`, `inbox dm-react` (#925)

`inbox dms` lists conversations whose last message is the other person's, with the hours left in the platform's reply window: Instagram 24 hours from the person's last message (the 7-day `HUMAN_AGENT` tag is for a reply a person wrote, so an unattended run never sends it), TikTok at most 10 messages within 48 hours. `inbox dm-reply` answers an existing conversation only; no command starts one. It refuses when the window has closed, when the last message is ours, or when the same text went to someone else in the last 7 days. Message text and links reach the caller as data; the pipeline opens no link and downloads no attachment.

## Alternatives considered

- **Per-post comment reads for the change check.** Reading every post's comments would give exact unanswered counts, at one call per post with comments (hundreds per run). The listing's counts answer "did anything change" in a few calls; the unanswered count belongs to `inbox comments`, which a run calls only after a change.
- **Webhooks.** Lower latency, but they need a public endpoint; the handler in `src/publisher/webhooks.py` can take them later.
- **Keep the browser check.** It works when the browser does, and fails as described above.

## Rollout

No switch. `inbox changes` is read-only and changes no output; nothing runs it unless an operator or a scheduled run calls it. The write commands ship the same way, since nothing writes unless a caller names one comment or conversation. Each command is a lasting operator tool, not a switch to remove.

## Open questions

- Whether a TikTok Business connection is worth making for an installation: until then TikTok reads as `missing scope: inbox`.

## As built

`inbox changes` shipped as designed (REQ-PUB-182 to REQ-PUB-187). On a live inbox it paged every post in a few pages per platform and reported a TikTok account connected without inbox access as `missing scope: inbox`.

`inbox comments` and `inbox reply` shipped as designed (REQ-PUB-188 to REQ-PUB-191, REQ-PUB-193, REQ-PUB-194); the moderation commands (REQ-PUB-192) followed. Hiding is Instagram and TikTok only and holding YouTube only, as the provider documents; a hide, unhide or hold also refuses the account's own comment and one without `from.isOwner`, and a hide or unhide refuses `canHide: false` and a comment already in the wanted state. A held YouTube comment may leave the inbox listing, so `inbox hold --release` sets it `published` without looking it up. Three details the design left open:

- A thread whose inline replies fall short of its reply count is left out of the listing and refused by `inbox reply`, since an unread reply may be the account's own; the listing names the platform under `skipped`. The provider's re-read by comment id was not used: YouTube ignores the id and lists the post's top-level comments again. Reading these threads whole is #929.
- A reply to a reply goes under the top-level comment, since the platforms nest one level.
- The provider caches comment pages for up to 10 minutes, so the thread is not the only record of a reply: `inbox reply` also refuses a comment the action log shows a different reply to, and the read-back counts only a reply of the account's that was not in the thread before the send. A send the provider refused with a 4xx is logged `rejected` and does not block other text.
- The listing reads five posts at a time, which keeps a full read inside the provider's 600 requests a minute and took under a minute on a live inbox.

The direct-message commands shipped as designed (REQ-PUB-195 to REQ-PUB-199), with these changes:

- No `inbox dm-accept`. The provider can't list Instagram's requests folder, and Meta has no accept call: its accept is the first reply, which `inbox dm-reply` already sends on a listed conversation.
- The per-run DM cap became `max_dms_per_hour`, since each command sends one message and a per-run count would never bind.
- TikTok's 10 messages per 48 hours needs no check: `inbox dm-reply` answers only a conversation whose last message is the other person's, so each send follows a new message of theirs. The provider's conversation listing documents no TikTok support, so TikTok rows appear only if it lists them.
- A message whose direction is neither incoming nor outgoing may be the account's own, so its conversation is left out of the listing and refused.
- The provider's message store can trail a send, so `inbox dm-reply` also refuses a conversation the action log shows a different answer to for the same message of theirs.
