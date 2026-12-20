# Publisher reference

This page lists the publisher's commands, configuration keys, environment variables, file formats, webhook payloads and Python API. The publisher posts rendered videos through the Zernio scheduling service, formerly named Late; the code still uses the `late-sdk` package, the `LATE_API_KEY` variable and the `src/publisher/late/` package.

For step-by-step tasks, see [the publishing guide](../guides/publishing.md). For why the publisher behaves as it does, see [the publishing explanation](../explanation/publishing.md). The requirements are in [the publisher requirements](../requirements/publisher.md), and direct SDK and REST usage is in [the Zernio client reference](zernio-client.md).

## Command line

Every command runs as `python -m src.publisher.late <command> [options]`. The `make publish` and `make publish-lowpri` targets run the same entry point with `ARGS="<command> [options]"`.

### Global options

| Option | Description |
|---|---|
| `--account NAME` | Use the named account from the `accounts` section of `config/publisher.yaml`. Goes before the command name. An unknown name stops the run with the list of configured accounts. |

Every command takes `--debug`, which turns on debug logging. It goes after the command name. Logs are written to `outputs/logs/publisher-<date>.log`.

### `list-accounts`

Lists the social accounts connected to the provider account.

```bash
python -m src.publisher.late list-accounts [--debug]
```

### `single`

Publishes one product. The video is found in `<outputs root>/<product_id>/`; every command takes the outputs root (`OUTPUTS_DIR`, else `CONTENT_ENGINE_OUTPUT`, else the repository's `outputs/`) when `--outputs-dir` is not passed.

```bash
python -m src.publisher.late single <product_id> [options]
```

| Option | Default | Description |
|---|---|---|
| `product_id` | required | Product id, such as an ASIN. The product directory must exist under the outputs root. |
| `--platform NAME` | `default_platforms` | Target platform. Repeat for several. One of `youtube`, `tiktok`, `instagram`, `facebook`, `twitter`, `linkedin`. |
| `--schedule DATETIME` | none | Publish at this time, in ISO 8601 with a space or a `T`, seconds optional (`2025-01-20 14:00`, `2025-01-20T14:00:00+01:00`). A date with no time is refused. A time with an offset or `Z` keeps it; one without is read in `recurring_schedule.timezone`. The log shows the time in UTC and in that zone. Takes precedence over `--immediate`. |
| `--immediate` | off | Publish at once. |
| `--force` / `--no-force` | `--no-force` | Republish a product that is already published to every requested platform. Without it, the command skips platforms already published. |
| `--no-cleanup` | off | Skip post-publication cleanup for this run. |
| `--link-in-bio` | from config | Update the link-in-bio page even when `link_in_bio.enabled` is off. |
| `--no-link-in-bio` | from config | Skip the link-in-bio update. Wins over `--link-in-bio`. |
| `--platform-specific` | off | Create one post per platform with that platform's metadata. Same as `use_platform_specific_content: true`. |

With neither `--schedule` nor `--immediate`, the command schedules the post into the next free slot from `recurring_schedule.slots`, and fails if no slot is configured. Where slots list `kinds`, it takes the next free slot that accepts the post's kind, and fails if none does (`REQ-PUB-176`). Where the slot lists `time_arms`, the post goes out at the arm of that date and the arm's name is logged and recorded; a `--schedule` time records no arm (`REQ-PUB-170`).

When every requested platform is already published and `--force` is not passed, the command refreshes the product's link-in-bio entry (unless link-in-bio is off) and exits without uploading.

After a publish, the command records the post in `publish_history.json` and, for a scheduled post, in `schedule.json`; adds the product to the registry; updates the link-in-bio page; runs cleanup; then runs blob retention and the delivery sweep.

### `schedule`

Publishes every product in the outputs directory that is not already published to every target platform, either into recurring slots or at once. `schedule` and `schedule auto` are the same command.

```bash
python -m src.publisher.late schedule [auto] [options]
```

| Option | Default | Applies to | Description |
|---|---|---|---|
| `--platform NAME` | `default_platforms` | both modes | Target platform. Repeat for several. Same choices as `single`. |
| `--outputs-dir PATH` | the outputs root | both modes | Directory to scan for product directories. |
| `--immediate` | off | | Publish at once instead of scheduling into slots. |
| `--dry-run` | off | both modes | Publish nothing. Scheduled mode shows the slot each product would take; immediate mode lists the products it would publish and contacts no provider. |
| `--no-cleanup` | off | both modes | Skip post-publication cleanup for this run. |
| `--auto-resolve` | off | scheduled mode | When a slot fails schedule validation, use the first free alternative. |
| `--force` / `--no-force` | `--no-force` | both modes | Include products already published to every target platform. |
| `--link-in-bio`, `--no-link-in-bio` | `link_in_bio.enabled` | both modes | Update, or skip, the link-in-bio page after each publish. With both, `--no-link-in-bio` wins. |
| `--fail-fast` | off | immediate mode | Stop at the first failed product. |
| `--retry-failed` | off | immediate mode | Publish only the products in the retry queue. |

Each product is posted once, even when it has renders under several profiles: the scanner picks one render per product, honouring `profiles`. Scheduled mode creates one unified post, or one per platform with `use_platform_specific_content`; immediate mode creates one post per platform, each with that platform's metadata, or another platform's where it has none. Both attach the first comment and, where `affiliate_disclosure` is on, the program phrase, and write each post to the publish history. `--dry-run` with `--retry-failed` lists the retry queue.

The command exits with status 1 when any product fails. `recurring_schedule.enabled: false` or an empty slot list stops scheduled mode with an error. A product whose kind no slot accepts fails, and the rest are scheduled.

### `calendar`

Lists the posts in the local schedule (`outputs/state/schedule.json`). `calendar` and `calendar list` are the same command. Where any recurring slot lists `kinds` or `time_arms`, it first lists each slot with its kinds and its arms.

```bash
python -m src.publisher.late calendar [list] [options]
```

| Option | Description |
|---|---|
| `--platform NAME` | Show only posts for this platform. |
| `--status STATUS` | Show only posts with this status: `pending`, `scheduled` or `failed`, the statuses the local schedule records. Whether a post went live is on the provider; `verify-delivery` checks it. |
| `--date-from DATE` | Show only posts at or after this date. ISO 8601, read as UTC when no offset is given. |
| `--date-to DATE` | Show only posts at or before this date. Same format. |

Before listing, the command reads the provider's count of upcoming posts and warns when it differs from the local count, naming the number missing. Posts scheduled through `single` or the global batch before 0.121.5 were never written locally and appear only in that warning.

Each post prints its product id, scheduled time in UTC, platforms, status, and, when known, its post id and slot index.

### `cleanup`

Removes the directories of published products from the outputs directory.

```bash
python -m src.publisher.late cleanup (--product-id ID | --all) [options]
```

| Option | Description |
|---|---|
| `--product-id ID` | Clean up one product. Exactly one of `--product-id` and `--all` is required. |
| `--all` | Clean up every published product. Requires `--confirm` unless `--dry-run` is passed. |
| `--platform NAME` | Platform whose publication cleanup checks. Repeat for several. Defaults to `default_platforms`. |
| `--outputs-dir PATH` | Directory to scan. Defaults to the outputs root. |
| `--dry-run` | Show what would be removed and remove nothing. With `keep_record` on, it also names the files a record would keep and their size. |
| `--confirm` | Confirm an `--all` run. |

The summary line reads `Products: <n> cleaned, <n> skipped, <size> freed`.

### `records`

Lists the render records cleanup kept under `<archive_dir>/records/`, with each one's kind, date and size, or removes old ones.

```bash
python -m src.publisher.late records [--prune-days N (--dry-run | --confirm)]
```

| Option | Description |
|---|---|
| `--prune-days N` | Remove records kept more than N days ago. A record with no date in its `record.json` is never removed. |
| `--dry-run` | With `--prune-days`, list what would be removed. |
| `--confirm` | Required for `--prune-days` unless `--dry-run` is passed. |

### `delete`

Deletes a post from the provider, then removes its upcoming entries from the local schedule so its slot is free for the next `single` or `schedule`. A past entry stays for the readouts. If the local schedule can't be written, the command warns and still exits 0, since the post is gone; rerunning it frees the slot.

```bash
python -m src.publisher.late delete <post_id> [--outputs-dir DIR] [--debug]
```

| Option | Description |
|---|---|
| `post_id` | The provider's post id. |
| `--outputs-dir` | Outputs root whose local schedule drops the post (default: `OUTPUTS_DIR`, else the repo `outputs/`). |

### `registry`

Maintains the published-products registry.

```bash
python -m src.publisher.late registry (--rebuild | --summary) [options]
```

| Option | Description |
|---|---|
| `--rebuild` | Rebuild the registry from every `<product_id>/data.json` under the scan directory, merging into the existing registry. Wins when both actions are given. |
| `--summary` | Count published products per content-format arm. Rows written before the arm existed count as `unlabelled`. |
| `--outputs-dir PATH` | Outputs root whose `state/` directory holds the registry files. Defaults to the outputs root. |
| `--scan-dir PATH` | Directory to scan for product data. Defaults to `--outputs-dir`. |

One of `--rebuild` and `--summary` is required.

### `analytics`

Captures day-2 and day-7 views and a durability ratio for recent published posts, and each post's per-platform quality metrics; reports those metrics by content format, render choice and duration band, and ranks posts by durability.

```bash
python -m src.publisher.late analytics [options]
```

| Option | Default | Description |
|---|---|---|
| `--limit N` | `analytics.limit` (50) | How many recent published posts to measure. |
| `--rank-only` | off | Rank stored figures without contacting the provider. Publisher config still loads first, so an API key must be configured. |
| `--by-arm` | off | Also print the reach readout: median day-2 and day-7 views per format arm over `analytics.readout_platforms`, the topic-over-product ratio with its verdict, the median durability ratio per arm, the posts with no arm, and secondary per-platform and breakout lines. Where a slot lists `time_arms` or a post carries one, it then prints the posting-time section: the post count per arm and, per platform in `analytics.readout_platforms`, the median day-2 and day-7 views per arm, or the counts alone while any arm is below `analytics.min_posts_per_arm`. Where a platform lists `first_comment.variants` or a post carries a variant, the first-comment section follows: per platform, each variant's comments per 1,000 views over its posts, or the counts alone while any variant is below the same minimum. A post whose Instagram leg was a trial reel is left out of every Instagram figure in these sections, each of which then states how many posts it left out, and the ranking marks the post `trial` (REQ-PUB-180). |
| `--since DATE` | none | With `--by-arm`, only posts published on or after `DATE` (`YYYY-MM-DD`). |
| `--until DATE` | none | With `--by-arm`, only posts published on or before `DATE` (`YYYY-MM-DD`), any time that day. |
| `--outputs-dir PATH` | the outputs root | Outputs root; `post_metrics.json` lives under its `state/` directory. |

`make analytics` runs the same command with no `--limit`. A sweep that measured posts and captured none of them exits with status 1.

Per-platform quality metrics come from the provider's per-post analytics and are stored under `platform_metrics` in `post_metrics.json`. The provider returns 0 for a field a platform doesn't expose, so only these fields keep their value; every other is stored as `null`, unknown:

| Platform | Stored | Stored as unknown |
|---|---|---|
| YouTube | `views`, `likes`, `comments`; from the per-video daily stats, `avgViewPercentage` and `avgViewDurationSec` (view-weighted) and `subscribersGained` (unknown until the video has views; after a rate-limit refusal the sweep stops asking and keeps the stored values) | `engagedViews`, `viewedVsSwipedAway`, `averageViewDuration` |
| TikTok | `views`, `likes`, `comments`, `shares` | `averageWatchTime`, `completionRate` |
| Instagram | `views`, `reach`, `likes`, `comments`, `shares`, `saves`, `igReelsAvgWatchTime` (ms), `igReelsVideoViewTotalTime` (ms), `reelsSkipRate` (%) | |

After the per-post figures, the sweep stores account-level figures in `audience_metrics.json` (design 0029): daily followers per platform (accounts on one platform added up) and views plus the interactions each platform exposes, per platform by publish day, both for the last 30 days, and Instagram profile views and link taps per day for the last 7, for the first connected Instagram account. A failed call keeps the other readings and never fails the sweep. A failed per-post analytics call keeps the post's views and stored metrics, and so does a platform whose figures are not synced yet or whose post failed. The sweep then logs the mean of each stored metric for every value of `content_format` and of the recorded render choices (`profile`, `script_template`, `voice_profile`, `caption_template`, `cold_open_variant`, from `state/render_choices.jsonl`), leaving unknown readings out and showing how many posts each mean rests on.

### `audience`

Prints audience rates for a date range from the figures `analytics` stored, with no network call.

```bash
python -m src.publisher.late audience --since YYYY-MM-DD --until YYYY-MM-DD [--outputs-dir PATH]
```

Per platform and summed: views of posts published in the range, net follows (followers at `--until` minus the day before `--since`), follows per 1,000 views, shares plus saves per 1,000 views (of those the platform exposes: none on YouTube, shares only on TikTok; the summed row counts only the platforms that expose either, over their views, and a line after the table names them when one is left out) and comments per 1,000 views. Then the median YouTube average view percentage of posts published in the range, and Instagram profile views per 1,000 Instagram views, unknown unless every day of the range has profile figures. A figure whose inputs are missing prints `-`; the summed row is unknown when any platform's input is, except shares plus saves as above, which is unknown only when a platform has no stored day in the range or none reports either.

| Option | Default | Description |
|---|---|---|
| `--since DATE` | required | First day. |
| `--until DATE` | required | Last day. |
| `--outputs-dir PATH` | the outputs root | Outputs root; `audience_metrics.json` and `post_metrics.json` live under its `state/` directory. |

### `verify-comments`

Checks the most recent published posts and warns on every YouTube or Instagram post that is missing its first comment. A leg the provider reports as sent without a first comment is logged at INFO and counted apart in the summary, not as missing: a post's `first_comment` set to null lands there, and so does a template skipped for missing data, so a rising count on posts that should carry a comment is the sign to read the publish log.

```bash
python -m src.publisher.late verify-comments [--limit N] [--outputs-dir PATH]
```

| Option | Default | Description |
|---|---|---|
| `--limit N` | 25 | Number of recent published posts to check. |
| `--outputs-dir PATH` | the outputs root | Directory holding `publish_history.json`, used to name products in the output. |

### `comments`

Lists the viewer comments on a published record's posts, one platform at a time, each with its id, author handle and text. The account's own comments, such as the first comment, are left out. Read-only. TikTok's API exposes no comments, so a TikTok leg is reported as skipped, and a platform whose read fails is reported with the error while the others still list. A record with no post in the publish history is refused.

```bash
python -m src.publisher.late comments RECORD_ID [--platform P] [--limit N] [--outputs-dir PATH]
```

| Option | Default | Description |
|---|---|---|
| `RECORD_ID` | required | The published record: a product or topic id. |
| `--platform P` | every platform the record went out on | One of `youtube`, `instagram`, `tiktok`. |
| `--limit N` | 20 | Viewer comments per platform. |
| `--outputs-dir PATH` | the outputs root | Directory holding `publish_history.json`. |

### `inbox changes`

Reports, per connected platform, whether comments or direct messages changed since the last check, from the provider's inbox and without a browser. Read-only towards every platform. Each line gives the comment total and the posts with comments, for Instagram and TikTok the conversations and unread messages, and the account state: `ok`, `needs reconnect`, `token expires within 24 h` (long-lived tokens only), `rate limited until <time>` or `missing scope: inbox`, the last for an account whose connection grants no inbox access, such as TikTok without a Business connection. A platform whose read failed, was skipped or did not finish paging is `unknown` with the error, never `unchanged`, and a platform in the state file is reported even when no read names it. The command exits 1 when no platform could be read. The provider caches its comment listing for up to 10 minutes, and an edited comment does not count as a change. Design: [0044](../design/0044-engagement-through-the-provider-inbox.md).

```bash
python -m src.publisher.late inbox changes [--since-state FILE [--save]] [--json]
```

| Option | Default | Description |
|---|---|---|
| `--since-state FILE` | none | Compare each platform's signature with the one stored in `FILE` and report `changed`, `unchanged` or `unknown`; `changed` when none is stored. |
| `--save` | off | Write this run's signatures to `FILE`, keeping the stored one for a platform this run could not read. Needs `--since-state`. |
| `--json` | off | Print one JSON document (`schema_version`, `checked_at`, `platforms`) on stdout; log lines go to stderr. |

### `inbox comments`

Lists the viewer comments, top-level or replies, from the last `engagement.max_age_days` days that no reply from the account follows in the same thread, newest first. Each carries the platform, account, post id and URL, comment id, parent id, author, text, time and the platform's `can_reply`, `can_hide`, `can_like`, `can_delete` and `is_hidden` flags. A thread whose replies could not all be read is left out, since an unread reply may be the account's own, and a platform with an unread post or thread, or one the provider skipped, is named under `skipped`. Read-only. Design: [0044](../design/0044-engagement-through-the-provider-inbox.md).

```bash
python -m src.publisher.late inbox comments [--platform PLATFORM] [--json]
```

| Option | Default | Description |
|---|---|---|
| `--platform` | every connected platform | `youtube`, `instagram` or `tiktok`. |
| `--json` | off | Print one JSON document (`schema_version`, `checked_at`, `comments`, `skipped`) on stdout; log lines go to stderr. |

### `inbox reply`

Answers one comment from `inbox comments`, under its top-level comment. It reads the post's comments first and refuses, naming the guard, empty text, the account's own comment, a comment older than `engagement.max_age_days`, a thread whose replies could not all be read, a comment the account already answered, one the platform reports cannot be replied to, and a comment the action log shows a different reply to that the provider did not refuse, since the provider's page can lag a reply by up to 10 minutes. Past `engagement.max_replies_per_hour` it refuses; inside `engagement.min_reply_gap_sec` of the previous reply on the platform it waits out the rest. The reply carries an idempotency key derived from the account, the comment and the text, is logged to `state/engagement_actions.jsonl` whatever the provider answers, and counts as sent only once a re-read of the thread finds a new reply of the account's with that text. A reply not found yet may only be behind the cached page; running the same command again is safe, because the same text carries the same key. Exit codes: 0 sent or a clean dry run, 1 a failed login, a failed send or no single account to answer from, 2 sent but not found on three re-reads, 3 refused.

```bash
python -m src.publisher.late inbox reply --platform PLATFORM --post POST_ID --comment COMMENT_ID --text TEXT [--account-id ID] [--dry-run]
```

| Option | Default | Description |
|---|---|---|
| `--platform` | required | The comment's platform. |
| `--post` | required | The post id from `inbox comments`. |
| `--comment` | required | The comment id from `inbox comments`. |
| `--text` | required | The reply text. |
| `--account-id` | the platform's only connected account | The provider account to answer from. |
| `--dry-run` | off | Run every guard and stop before sending. |
| `--outputs-dir` | `outputs` | Directory holding the action log. |

### `inbox hide`, `inbox unhide`, `inbox hold`

Moderate one comment from `inbox comments`. `hide` and `unhide` work on Instagram and TikTok and need the comment's `can_hide` flag; `hold` sends a YouTube comment to the held-for-review queue, and `hold --release` publishes it again. Each reads the post's comments first and refuses, naming the guard, the account's own comment, a comment whose author the provider doesn't mark as owner or viewer, a platform the action doesn't apply to, a comment the platform won't hide, and a hide of a hidden comment or an unhide of a visible one. `--release` skips that read, since a held comment may leave the listing. Each write is logged to `state/engagement_actions.jsonl` and doesn't count toward the reply limits. Exit codes: 0 sent or a clean dry run, 1 a failed login, a failed send or no single account to act from, 3 refused.

```bash
python -m src.publisher.late inbox hide|unhide --platform instagram|tiktok --post POST_ID --comment COMMENT_ID [--account-id ID] [--dry-run]
python -m src.publisher.late inbox hold --platform youtube --post VIDEO_ID --comment COMMENT_ID [--release] [--account-id ID] [--dry-run]
```

| Option | Default | Description |
|---|---|---|
| `--platform` | required | The comment's platform. |
| `--post` | required | The post id from `inbox comments`. |
| `--comment` | required | The comment id from `inbox comments`. |
| `--release` | off | `hold` only: publish a held comment instead of holding it. |
| `--account-id` | the platform's only connected account | The provider account to act from. |
| `--dry-run` | off | Run every guard and stop before sending. |
| `--outputs-dir` | `outputs` | Directory holding the action log. |

### `inbox dms`

Lists the conversations whose last message is the other person's and newer than `engagement.max_age_days`, newest first. Each carries the platform, account, conversation id, participant id and handle, URL, the messages from that period oldest first (id, direction, sender, text, time, and attachments as their type and URL), and `hours_left` in the platform's reply window: 24 hours after the person's last message on Instagram and Facebook, 48 on TikTok, 0 once closed. Message text, links and attachment URLs are data: nothing opens or downloads them. A platform without a known window, a conversation whose messages could not all be read or that holds a message of unknown direction, and a platform the provider skipped are named under `skipped`. Read-only. Design: [0044](../design/0044-engagement-through-the-provider-inbox.md).

```bash
python -m src.publisher.late inbox dms [--platform PLATFORM] [--json]
```

| Option | Default | Description |
|---|---|---|
| `--platform` | every connected platform | `instagram`, `facebook` or `tiktok`. |
| `--json` | off | Print one JSON document (`schema_version`, `checked_at`, `conversations`, `skipped`) on stdout; log lines go to stderr. |

### `inbox dm-reply`, `inbox dm-react`

`dm-reply` sends one text message to one conversation from `inbox dms`; no command starts a conversation. It reads the latest messages first and refuses, naming the guard, empty text, a conversation with no messages, one whose last message is the account's, a closed reply window, a last message older than `engagement.max_age_days`, a message of unknown direction, the same text sent to another conversation on any platform in the last 7 days, and a conversation the action log shows a different answer to for the same message of theirs. Past `engagement.max_dms_per_hour` it refuses; inside `engagement.min_dm_gap_sec` of the previous message on the platform it waits out the rest. The message carries an idempotency key derived from the account, the conversation, the message it answers and the text, and counts as sent only once a re-read finds a new message of the account's with that text; running the same command again is safe.

`dm-react` adds one reaction to one of the other person's messages on Instagram or Facebook, inside the reply window counted from their latest message.

Each write is logged to `state/engagement_actions.jsonl` whatever the provider answers. Exit codes: 0 sent or a clean dry run, 1 a failed login, a failed send or no single account to act from, 2 sent but not found on three re-reads, 3 refused.

```bash
python -m src.publisher.late inbox dm-reply --platform PLATFORM --conversation CONVERSATION_ID --text TEXT [--account-id ID] [--dry-run]
python -m src.publisher.late inbox dm-react --platform PLATFORM --conversation CONVERSATION_ID --message MESSAGE_ID --emoji EMOJI [--account-id ID] [--dry-run]
```

| Option | Default | Description |
|---|---|---|
| `--platform` | required | The conversation's platform: `instagram`, `facebook` or `tiktok`. |
| `--conversation` | required | The conversation id from `inbox dms`. |
| `--text` | required | `dm-reply`: the message text. |
| `--message` | required | `dm-react`: the message id from `inbox dms`. |
| `--emoji` | required | `dm-react`: the reaction. |
| `--account-id` | the platform's only connected account | The provider account to act from. |
| `--dry-run` | off | Run every guard and stop before sending. |
| `--outputs-dir` | `outputs` | Directory holding the action log. |

### `link-in-bio latest`

Points the pinned latest-video entry at the YouTube Shorts URL of the newest live video of a `link_in_bio.latest.kinds` kind, the same update the delivery and analytics sweeps run (`REQ-PUB-207`). Exits with an error while `link_in_bio.latest.enabled` is off or `link_id` is unset.

```bash
python -m src.publisher.late link-in-bio latest [--dry-run] [--outputs-dir PATH]
```

| Option | Default | Description |
|---|---|---|
| `--dry-run` | off | Read the newest video and the entry, and print the change without editing the entry. |
| `--outputs-dir PATH` | the outputs root | Directory holding `publish_history.json`, which names the candidate posts. |

### `verify-delivery`

Checks the most recent posts and warns on every post whose status is `partial` or `failed`, naming the failing platform and its error.

```bash
python -m src.publisher.late verify-delivery [--limit N] [--outputs-dir PATH]
```

| Option | Default | Description |
|---|---|---|
| `--limit N` | 25 | Number of recent posts to check. |
| `--outputs-dir PATH` | the outputs root | Directory holding `publish_history.json`, used to name products in the output. |

## Environment variables

Settings resolve in this order, highest first: command-line options, environment variables, `config/publisher.yaml`. The environment carries only the two credentials below; every other setting, the provider, platforms, retries, timeout and immediate publishing included, is set in `config/publisher.yaml`.

| Variable | Setting | Notes |
|---|---|---|
| `LATE_API_KEY`, then `PUBLISHER_API_KEY` | `api_key` | Required. At least 10 characters. Keys start with `sk_live_` or `sk_test_`. |
| `BLOB_READ_WRITE_TOKEN`, then `LATE_VERCEL_TOKEN`, then `PUBLISHER_VERCEL_TOKEN` | `vercel_token` | Vercel Blob token. Required to upload videos over 4 MB. |

The link-in-bio provider reads `LNKBIO_CLIENT_ID` and `LNKBIO_CLIENT_SECRET`; both are required while `link_in_bio.enabled` is on.

`config/publisher.yaml` does no variable expansion, so `${LATE_API_KEY}` there is stored literally and is long enough to pass the key-length check. Set credentials in the environment or `.env`.

## Configuration file

The file is `config/publisher.yaml`. A missing file is allowed, and everything then comes from the environment and the defaults below; a file that exists and cannot be parsed stops the publisher (`REQ-PUB-012`), and so does an on/off key holding anything but `true` or `false`, such as a quoted `"false"`, or a section of such keys written as a single value (`cleanup: false`) (`REQ-PUB-160`).

In the tables, "Default" is the value used when the key is absent, and "Bundled" is the value in the shipped file where it differs.

### Top-level keys

| Key | Type | Default | Bundled | Description |
|---|---|---|---|---|
| `provider` | string | `late` | | Publishing provider. Only `late` is implemented. |
| `api_key` | string | none | | Single-account key. Prefer `LATE_API_KEY`. |
| `vercel_token` | string | none | | Single-account Blob token. Prefer `LATE_VERCEL_TOKEN`. |
| `immediate_publish` | bool | `true` | `false` | Publish at once instead of scheduling. Read by the global batch only; the publisher CLI publishes at once only with `--immediate`. |
| `default_platforms` | list | `youtube`, `tiktok`, `instagram` | | Platforms every command uses when none are given. |
| `use_platform_specific_content` | bool | `false` | | One post per platform with that platform's metadata, instead of one post for all. |
| `profiles` | map | `{}` | commented out | Platform name to video profile. See [`profiles`](#profiles). |
| `schedule_time` | string | none | | Fixed ISO 8601 publish time the global batch uses when it is given none. |
| `max_retries` | int | `3` | | Attempts per API call, including the first. Must be 0 or more. |
| `timeout` | float | `120.0` | | Seconds per API request. Must be above 0. |
| `stagger_delay_min` | int | `30` | | Minimum seconds between posts in an immediate batch. Must be 0 or more. |
| `stagger_delay_max` | int | `60` | | Maximum seconds between posts. Must be at least `stagger_delay_min`. |
| `youtube_profile_pointer` | bool | `false` | | Says the installation's profiles carry a link. On, a product video's YouTube description ends on "Link in bio." when it names no profile link already, in both metadata modes, and the metadata and caption prompts ask for and show that line. Off, the prompts name no bio link and a description line that is only a bio-link pointer is removed (a description that was nothing else becomes the YouTube title, when there is one). Only a YAML `true` turns it on, for the render and the publisher alike. URLs are removed from every YouTube description whatever it says, except a description that is nothing but a URL when no pointer applies, which is kept, since an empty description is refused. |
| `synthetic_media_disclosure` | bool | `false` | | Sends YouTube's altered-or-synthetic-content flag (`containsSyntheticMedia`) on every YouTube post. See [Compliance](../explanation/compliance.md). |
| `instagram_ai_label` | bool | `true` | | Sends Instagram's AI-generated-media label (`isAiGenerated`) on every Instagram post, merged with its first comment and cover. Only set at creation: a published post can't be labelled. A value that isn't a boolean is refused at load. See [Compliance](../explanation/compliance.md). |
| `instagram_paid_partnership` | bool | `false` | | Sends Instagram's paid-partnership label (`isPaidPartnership`) on every Instagram post: true for a render with a material connection, false for one without. Needs the account connected through Facebook Login; a refused label is dropped and the post sent again, with a warning. See [Compliance](../explanation/compliance.md). |

### `accounts`

Named provider accounts (`REQ-PUB-009`). With an `accounts` section, the chosen account's `api_key` and `vercel_token` replace the top-level ones. Without `--account`, a set `LATE_API_KEY` still overrides the default account's key; `--account` overrides both.

| Key | Type | Description |
|---|---|---|
| `accounts.<name>.api_key` | string | Required. An account without it is skipped with a warning. |
| `accounts.<name>.vercel_token` | string | Optional Blob token. |
| `accounts.<name>.description` | string | Free text. |
| `default_account` | string | Account used without `--account`. Defaults to the first account listed. |

```yaml
accounts:
  production:
    api_key: sk_live_prod_key_12345
    vercel_token: vercel_prod_token
    description: Production account
  staging:
    api_key: sk_live_staging_key_123
    description: Staging/test account
default_account: production
```

### `recurring_schedule`

| Key | Type | Default | Bundled | Description |
|---|---|---|---|---|
| `enabled` | bool | `false` | `true` | `schedule` refuses to run in scheduled mode when off. `single` reads the slots either way. |
| `timezone` | string | `UTC` | `UTC` | IANA timezone for the slots. |
| `slots` | list | `[]` | one example slot, Wednesday at `17:00:00`; an installation lists its own in its overlay | Each slot has `day_of_week` (`monday` to `sunday`), `time` (`HH:MM:SS`, 24-hour), an optional `timezone` that defaults to the section's, and an optional `kinds` list: the content kinds the slot accepts (`product`, `tutorial`, or a topic's own kind: `commentary`, `correction`, `reply`). A slot without `kinds` accepts every kind, and a name outside those five loads with a warning. A slot can also list `time_arms`, two to six entries of `name` and `time` with distinct names and times: the slot then posts at the arm whose index is the date's day count modulo the number of arms, and `time` is the time without arms (`REQ-PUB-170`). Loading warns when an arm sits at a time of another slot on the same weekday and timezone. An invalid slot is skipped with a warning (`REQ-PUB-013`). When the slots times five weeks exceed `analytics.limit`, loading warns (`REQ-PUB-178`). |

The number of alternatives suggested on a conflict is fixed at 5 and is not read from the file.

### `schedule_validation`

| Key | Type | Default | Description |
|---|---|---|---|
| `min_post_spacing_hours` | int | `2` | Minimum hours between posts on the same platform. 0 turns the check off. |
| `prevent_duplicates` | bool | `true` | Refuse the same product, platform and time twice. |
| `allow_past_schedules` | bool | `false` | Accept a time in the past. |
| `max_posts_per_day` | int | `10` | Posts per calendar day, counted across platforms. 0 means no limit. |

### `cleanup`

| Key | Type | Default | Description |
|---|---|---|---|
| `enabled` | bool | `true` | Remove a product's directory after it is published. |
| `verify_before_delete` | bool | `true` | Check each post's status with the provider first, whatever the local record says. A published post counts as successful, and so does a scheduled one that still carries its media. |
| `require_all_platforms` | bool | `true` | Remove a product only when every target platform succeeded. |
| `settle_timeout_sec` | float | `300` | Seconds to keep re-checking a platform that reports `publishing`. 0 or less checks once. |
| `settle_initial_delay_sec` | float | `30` | Delay before the second check. Each later delay doubles, and the last is trimmed so the delays sum to `settle_timeout_sec`. 0 or less checks once. |
| `keep_published_days` | int | `0` | Days after publication before a product is removed. 0 removes it at once. |
| `archive_before_delete` | bool | `false` | Write a ZIP of the product directory before removing it. |
| `archive_dir` | path | `outputs/archive` | Where archives go, as `<product_id>_<timestamp>.zip`, and kept records, under `records/`. |
| `keep_record` | bool | `false` | Copy a record of the render into `<archive_dir>/records/<product_id>/` before removing the directory. A directory whose copy fails, or whose record would lack the final video, is kept. |
| `record_files` | list | the final video, `*.cover.json`, `data.json`, `metadata.json`, `script.json`, and the script, word timings, caption timings, assembly command, beat plan, model decisions and render report from `record/` or `temp/` | Patterns, relative to the product directory, of the files a record keeps. An absolute pattern or one with `..` is refused. |
| `record_kinds` | list | `[]` | Content kinds that keep a record. Empty keeps one for every kind; a record whose kind can't be read keeps one too. A kind the pipeline does not write is warned about at load. |

If the section is invalid, the loader falls back to the defaults but keeps `enabled`, `archive_before_delete` and `keep_record` (`REQ-PUB-014`).

### `link_in_bio`

| Key | Type | Default | Description |
|---|---|---|---|
| `enabled` | bool | `true` (the bundled config sets `false`) | Add the product's link to the bio page after each publish. |
| `provider` | string | `lnkbio` | Provider. Only `lnkbio` is implemented. |
| `max_links` | int | `0` | When above 0, remove the oldest link once the page holds this many. 0 means no limit. |
| `max_title_length` | int | `80` | Truncate link titles past this length, ending in `...`. At least 10. |
| `latest.enabled` | bool | `false` | Keep one entry on the newest live YouTube video of `latest.kinds`. Works whether `enabled` is on or off. |
| `latest.link_id` | string | none | The provider's id of the entry to edit. Set it in `config/publisher.private.yaml`. |
| `latest.kinds` | list | `[commentary]` | Content kinds whose videos the entry may point at. |
| `latest.title_template` | string | `"{title}"` | The entry's title; `{title}` is the video's YouTube title. Cut to `max_title_length`. |

The delivery sweep and the analytics sweep edit the entry in place when the newest live video differs from the one it points at (`REQ-PUB-204`), keeping its position and image; a failure only warns. The candidates are the newest publish-history rows of those kinds, so rows recorded before the history kept a content kind are not considered. `link-in-bio latest` runs the same update by hand. An invalid `latest` section stops the config load and names the key, rather than falling back to defaults (`REQ-PUB-160`).

The Lnk.Bio protocol is described in [the Lnk.Bio API notes](lnkbio-api.md).

### `instagram_trial_reel`

| Key | Type | Default | Description |
|---|---|---|---|
| `enabled` | bool | `false` | Send each post's Instagram leg as a trial reel, which Instagram shows to people who don't follow the account first. A post's `metadata.json` can set `instagram_trial_reel` to turn it on or off for that post. |
| `graduation_strategy` | str | `MANUAL` | `MANUAL` leaves sharing the reel with followers to the account owner, in the Instagram app; `SS_PERFORMANCE` lets Instagram share it when it performs well. Any other value is reported at load, and the section then reads as its defaults: the switch off and `MANUAL`, which a post that asks for a trial itself still gets. |

### `first_comment`

| Key | Type | Default | Bundled | Description |
|---|---|---|---|---|
| `enabled` | bool | `false` | `true` | Post a first comment on each YouTube and Instagram post. TikTok is always skipped. |
| `move_hashtags_to_comment` | bool | `false` | | Move Instagram hashtags from the caption into the comment, as `{hashtags}`. |
| `platforms` | map | `{}` | see below | Platform name to comment template. |
| `variants` | map | `{}` | | Platform name to a map of variant name to template. A platform listed here draws one variant per product, the same on every run, uses it in place of the platform's `platforms` template, and records its name as `first_comment_variant` in the publish history. A post with its own `first_comment` and a correction take no variant. Names and templates are non-empty text. An empty `variants` key, or a platform with no names under it, counts as no variants; a malformed map is refused with a warning and the whole `first_comment` section falls back to its defaults (REQ-PUB-172). |
| `correction_template` | str | `Corrects: {original_title} {original_url}` | same | A correction's first comment, used instead of the platform template: the corrected post's title from the product registry and its URL on that platform, read from the provider through the publish history. Without a URL yet (the original still scheduled) it posts the title alone and logs a warning. A post's own `first_comment` still wins (REQ-PUB-166). |

Bundled templates: `{closing_line}` for both `youtube` and `instagram`. An installation with a bio link sets its own Instagram template in `config/publisher.private.yaml`, such as the product title followed by a link-in-bio pointer.

| Placeholder | Source |
|---|---|
| `{affiliate_link}` | `shortened_affiliate_link`, else `affiliate_link`, from `data.json` |
| `{product_title}` | `title` from `data.json` |
| `{hashtags}` | The metadata hashtags, only when `move_hashtags_to_comment` is on, Instagram only |
| `{closing_line}` | The script's closing line |

A template needs data only for the placeholders it uses (`REQ-PUB-039`).

### `affiliate_disclosure`

| Key | Type | Default | Description |
|---|---|---|---|
| `enabled` | bool | `false` | Put the phrase in the caption of every post that carries a material connection. Off when the section is absent or empty. |
| `phrase` | string | `As an Amazon Associate I earn from qualifying purchases` | The literal phrase. |
| `program` | string | `amazon` | Program name. Metadata only; it does not change how the phrase renders. |

### `blob_retention`

| Key | Type | Default | Bundled | Description |
|---|---|---|---|---|
| `enabled` | bool | `false` | `true` | Trim the Vercel Blob store after each publish run. |
| `max_age_days` | int | `30` | | Delete blobs older than this. |
| `max_total_mb` | int | `500` | | Then delete the oldest until the store is under this size. |

### `covers`

| Key | Type | Default | Bundled | Description |
|---|---|---|---|---|
| `enabled` | bool | `false` | `true` | Send each render's cover (`<video>.cover.jpg` and `<video>.cover.json` beside the video) with its post: the image as an Instagram Reel's cover, the same frame's time as a TikTok post's cover, nothing to YouTube Shorts. A video with no usable cover, or a cover that fails to upload, is published without one and a warning names it. See [design 0011](../design/0011-cover-frames.md). |

### `delivery_sweep`

| Key | Type | Default | Description |
|---|---|---|---|
| `enabled` | bool | `true` | Check recent posts for failed platform legs after each publish run. |
| `limit` | int | `25` | Number of recent posts to check. |

### `engagement`

Limits for the inbox commands. A value that isn't a whole number of the right range fails the load.

| Key | Type | Default | Description |
|---|---|---|---|
| `max_age_days` | int | `30` | Comments and conversations older than this are neither listed nor answered. At least 1. |
| `min_reply_gap_sec` | map | `{}` | Platform to the least seconds between two replies there; a reply sooner waits. A platform left out has no gap. |
| `max_replies_per_hour` | map | `{}` | Platform to the most replies in any hour there; past it `inbox reply` refuses. A platform left out has no cap. |
| `min_dm_gap_sec` | map | `{}` | Platform to the least seconds between two direct messages there; a message sooner waits. A platform left out has no gap. |
| `max_dms_per_hour` | map | `{}` | Platform to the most direct messages in any hour there; past it `inbox dm-reply` refuses. A platform left out has no cap. |

A series render leaves `series.json` (its claim, absolute queue path and grouping) beside its video. Every publish path adds the series' `youtube_playlist_id` to the YouTube leg, which the provider adds to that playlist on upload (REQ-PUB-169). Recording such a post moves its claim queue row to `scheduled` with the post id and copies the claim into the publish history row, since cleanup removes the render directory. The sweep then moves each series post the provider reports `published` or `partial` to `live`, reading the run's outputs directory (REQ-PUB-168), and logs a manual step with the leg's URL for a TikTok leg when a TikTok playlist is configured, and for an Instagram leg when `instagram_link` is on, once per leg, once the leg reports its URL or, for a TikTok leg that never does, once the whole post is published, with a note to find the post on the account; the logged post-and-platform keys are kept in `state/series_grouping_logged.json`. The publisher reads none of the video config.

### `tiktok_settings`

Shipped commented out. A section with an unknown key falls back to all defaults with a warning.

| Key | Type | Default | Description |
|---|---|---|---|
| `privacy_level` | string | `PUBLIC_TO_EVERYONE` | TikTok privacy level. |
| `allow_comment` | bool | `true` | Allow comments. |
| `allow_duet` | bool | `false` | Allow duets. |
| `allow_stitch` | bool | `false` | Allow stitches. |
| `commercial_content_type` | string | `brand_organic` | `brand_organic`, `brand_content` or `none`. A render with no material connection always sends `none`. |
| `is_brand_organic_post` | bool | `true` | A render with no material connection always sends `false`. |
| `content_preview_confirmed` | bool | `true` | Sent on every post. |
| `express_consent_given` | bool | `true` | Sent on every post. |
| `video_made_with_ai` | bool | `true` (the bundled config keeps it on; an installation may turn it off in its overlay under decision 0013) | TikTok's AI-generated-content label, sent as `videoMadeWithAi` beside `tiktokSettings` rather than inside it. |

### `analytics`

| Key | Type | Default | Description |
|---|---|---|---|
| `limit` | int | `50` | Posts each `analytics` sweep measures. A whole number of at least 1. A value that is not a mapping, or is refused, falls back to 50 with a warning. |
| `duration_bands_sec` | list of numbers | `[20, 30, 45, 60]` | Upper edges, in seconds, of the duration bands the quality report groups posts by: under 20, 20-30, 30-45, 45-60 and over 60. Increasing and positive, or the section falls back to its defaults with a warning. A post whose render recorded no length is in an `unknown` band. |
| `readout_platforms` | list of strings | `[youtube, tiktok]` | The platforms the `--by-arm` readout's medians and verdict count. A post missing any of them is left out of the medians. A non-empty list, or the section falls back to its defaults with a warning. |
| `breakout_multiple` | number | `2.0` | In the `--by-arm` readout, a post at this multiple of the pooled median day-7 views or more counts as a breakout. Above 1, or the section falls back to its defaults with a warning. |
| `min_posts_per_arm` | int | `10` | In the `--by-arm` readout's posting-time section, the posts with a day's figure on a platform that every arm needs before that line prints medians; in its first-comment section, the posts with a comment and a view reading on a platform that every variant needs before that line prints rates. A whole number of at least 1, or the section falls back to its defaults with a warning. |
| `retention_curve_min_age_days` | int | `7` | Days after publication before the sweep reads a YouTube video's retention curve, once per video. A whole number of at least 1, or the section falls back to its defaults with a warning. |
| `early_retention_sec` | number | `3.0` | The second of the video at which the retention curve's reading is taken (`earlyWatchingPct`, `earlyRelativeRetention`). Above 0, or the section falls back to its defaults with a warning. |

### `profiles`

Maps a platform to a video profile from `config/video_production.yaml::video_profiles`. The publisher picks `video_<asin>_<profile>.mp4` for that platform when it exists, and the first `video_<asin>_*.mp4` otherwise. A post uploads one file for all its platforms: the render routed to the first platform in its target list.

```yaml
profiles:
  youtube: slideshow_short_20s
  tiktok: slideshow_images1
  instagram: slideshow_images1
```

## Platform limits

`PLATFORM_LIMITS` in `src/publisher/models.py` holds each platform's hard cap. A title or description over the cap is trimmed on a word boundary with `...` before publishing; a hashtag count outside the range is logged as a warning and kept.

| Platform | Title | Caption or description | Hashtags |
|---|---|---|---|
| YouTube | 100 | 5,000 | 3 to 15 |
| TikTok | none | 2,200, hashtags included | 3 to 5 |
| Instagram | none | 2,200 | 5 to 30 |

## Product directory files

### Metadata files

For each platform, the publisher reads the first of these that it can load from `outputs/<product_id>/`:

1. `metadata.json`, written by the producer in unified metadata mode (the default). A file with no `description` is passed over on every publish path, and its per-post fields (`instagram_trial_reel`, `first_comment`) are still read.
2. `metadata_<platform>.json`, written by the producer with `--metadata-mode optimized`.

The producer's `UPLOAD_INSTRUCTIONS.txt` is a guide for uploading by hand; the publisher does not read it.

In unified publishing mode the post uses the first metadata found among its platforms; in platform-specific mode a platform with no metadata of its own uses another platform's. A product with no metadata at all fails with `No metadata found for <product_id>`. `schedule` auto-scheduling borrows another platform's file in either mode, taking the listing title (or a generic one) when the borrowed file has none, and with no metadata at all posts the scraped listing from `data.json` rather than failing.

The JSON fields the publisher reads:

| Field | Type | Description |
|---|---|---|
| `title` | string | Video title. Required for YouTube. |
| `description` | string | Required. Trailing hashtags are stripped from it. |
| `hashtags` | list | Hashtags, with or without the leading `#`. |
| `keywords` | list | Keywords. |
| `carries_affiliate_content` | bool | Whether the render has a material connection to disclose. Absent means `true`. |
| `instagram_trial_reel` | bool | Read from `metadata.json` only: `true` sends this post's Instagram leg as a trial reel and `false` sends it as an ordinary reel, whatever `instagram_trial_reel.enabled` says. Any other value is ignored with a warning. |
| `first_comment` | object | This post's own first comment per platform, read from `metadata.json` only: `{"instagram": null, "youtube": "Which one would you keep?"}`. A string replaces the template, `null` or `""` posts none, and a platform it doesn't name keeps the template. Applies only where first comments are on, and never on TikTok. A value that isn't a map of text or null is ignored with a warning. |

```json
{
  "platform": "youtube",
  "title": "Amazing Wireless Earbuds - Premium Sound Quality",
  "description": "Check out these incredible wireless earbuds! 30-hour battery life, active noise cancellation and premium sound.",
  "hashtags": ["WirelessEarbuds", "TechReview", "AudioGear"],
  "keywords": ["wireless earbuds", "tech review"],
  "product_id": "B0CTTZJRL6",
  "carries_affiliate_content": true
}
```

## State files

The publisher keeps its state in `outputs/state/`. A legacy copy at the outputs root is moved there the first time it is read.

| File | Contents |
|---|---|
| `publish_history.json` | One record per product and platform (`product_id`, `platform`, `post_id`, `published_at`, `time_arm` where the slot took a posting-time arm, `first_comment_variant` where the platform's comment used a variant, `trial_reel`, the graduation strategy, on an Instagram leg sent as a trial reel, and `content_kind` where the record's data file was readable), the retry queue, and webhook state. Backs the duplicate guard. `published_at` is the time the post was queued, not the time it went live. |
| `schedule.json` | The local schedule `calendar` lists. Written by `single`, `schedule` and the global batch. Each entry carries `time_arm`, the posting-time arm its slot took, or `null`. |
| `post_metrics.json` | Figures captured by `analytics`, merged per field, with `trial_reel` true for a post whose Instagram leg was a trial reel. A key the running release doesn't know is dropped at the next sweep. |
| `audience_metrics.json` | Account-level figures captured by `analytics` (followers, daily totals, Instagram profile views), overlaid by day. |
| `engagement_actions.jsonl` | One line per inbox write (`time`, `platform`, `action`, `post_id` and `comment_id`, or `conversation_id` with `reply_to` or `message_id`, `text`, `idempotency_key`, the provider's `answer` and `outcome`: `sent`, `rejected` for a 4xx from the provider, or `unknown`), written whether the send succeeded or not. The gaps and hourly caps count its rows, replies and direct messages apart. |
| `link_in_bio_latest.json` | The entry id, URL and post id the latest-video update last set, compared with when the entry is past the provider's 50-link list window. |
| `published_products.json`, `published_products.csv` | The published-products registry. Each write keeps the previous file as `<name>.bak`. |

The producer adds `render_choices.jsonl` there, one row per finished render ([Render choices](video-producer.md#render-choices)).

Cleanup appends a record per removed product to `outputs/cleanup_audit.json`, with the archive path and the kept record's path when one was written. A kept record holds its files at their paths in the product directory, plus a `record.json` naming the record id, kind, the time it was kept, its files and their size.

The retry queue sits under `retry_queue` in `publish_history.json`:

```json
{
  "retry_queue": {
    "B0ABC123": {
      "product_id": "B0ABC123",
      "platforms": ["youtube", "tiktok"],
      "error": "Rate limit exceeded",
      "scheduled_time": "2025-01-20T10:00:00Z",
      "failed_at": "2025-01-17T14:30:00Z",
      "retry_count": 1
    }
  }
}
```

Each registry row holds the product id, title, canonical URL (`https://www.amazon.com/dp/<ASIN>`), affiliate URL and `content_format`.

## API retry policy

Each API call makes up to `max_retries` attempts. The delay between attempts is `2 ** (attempt - 1)` seconds: 1 second, then 2, then 4.

| Response | Behaviour |
|---|---|
| 401, 403 | Fails at once with an authentication error naming the first four characters of the key. |
| 400, 422 | Fails at once with a validation error. |
| 429 | Waits the `Retry-After` header's seconds, or 60 without one, then retries. |
| 5xx, other 4xx | Retries with the delay above. |
| Connection error, timeout | Retries with the delay above. |

Videos over 4 MB upload through the Vercel Blob store, up to 500 MB.

## Webhooks

`WebhookHandler` in `src/publisher/webhooks.py` processes the provider's webhook calls and records the results in `publish_history.json`.

### Events

| Event | Description |
|---|---|
| `post.scheduled` | Post scheduled. |
| `post.published` | Post published. |
| `post.failed` | Post failed on all platforms. |
| `post.partial` | Post succeeded on some platforms. |
| `account.disconnected` | A social account's token expired. |

The event type is read from the payload's `event` or `type` field, and the event id from `eventId` or `id`. Without an id, the handler builds one from the event type, post id and timestamp.

### Signature

Payloads are signed with HMAC-SHA256 of the raw body, keyed by the webhook secret, hex-encoded and sent in the `X-Late-Signature` header. Without a secret the handler logs a warning and skips verification.

```python
import hmac, hashlib
signature = hmac.new(
    key=secret.encode("utf-8"),
    msg=payload_bytes,
    digestmod=hashlib.sha256
).hexdigest()
```

### Handler

```python
from pathlib import Path
from src.publisher import WebhookHandler

handler = WebhookHandler(
    secret="your-webhook-secret",
    outputs_dir=Path("outputs")
)
```

Flask:

```python
from flask import Flask, request, jsonify
from src.publisher import WebhookHandler, WebhookVerificationError

app = Flask(__name__)
handler = WebhookHandler(secret="your-webhook-secret")

@app.route("/webhooks/late", methods=["POST"])
def handle_late_webhook():
    try:
        event = handler.process_webhook(
            payload=request.data,
            signature=request.headers.get("X-Late-Signature")
        )
        return jsonify({
            "status": "ok",
            "event_id": event.event_id,
            "event_type": event.event_type.value
        })
    except WebhookVerificationError as e:
        return jsonify({"error": str(e)}), 401
```

FastAPI:

```python
from fastapi import FastAPI, Request, HTTPException
from src.publisher import WebhookHandler, WebhookVerificationError

app = FastAPI()
handler = WebhookHandler(secret="your-webhook-secret")

@app.post("/webhooks/late")
async def handle_late_webhook(request: Request):
    try:
        body = await request.body()
        event = handler.process_webhook(
            payload=body,
            signature=request.headers.get("X-Late-Signature")
        )
        return {
            "status": "ok",
            "event_id": event.event_id,
            "event_type": event.event_type.value
        }
    except WebhookVerificationError as e:
        raise HTTPException(status_code=401, detail=str(e))
```

### Idempotency

The handler records each processed `event_id` and skips an event it has seen. It keeps the last 1,000 events (`WEBHOOK_EVENT_HISTORY_LIMIT`).

### Webhook state

```python
from src.publisher.webhooks import (
    get_post_status,
    get_disconnected_accounts,
)

status = get_post_status("post_123", outputs_dir)
if status:
    print(f"Status: {status['status']}")
    print(f"URLs: {status['published_urls']}")

disconnected = get_disconnected_accounts(outputs_dir)
for acc in disconnected:
    print(f"Account {acc['account_id']} disconnected")
```

`clear_webhook_events(outputs_dir)` clears the processed-event history.

## Python API

### Publish programmatically

```python
import asyncio
from pathlib import Path
import aiohttp
from src.publisher import create_publisher, PublisherProvider

async def publish_video():
    async with aiohttp.ClientSession() as session:
        publisher = create_publisher(
            provider=PublisherProvider.LATE,
            api_key="sk_live_your_key",
            session=session,
            vercel_token="your_vercel_token",  # Optional
            timeout=30.0,
            max_retries=3,
        )

        if not await publisher.authenticate():
            print("Authentication failed")
            return

        accounts = await publisher.get_accounts()
        youtube_account = next(
            acc for acc in accounts if acc["platform"] == "youtube"
        )

        media_id = await publisher.upload_media(Path("outputs/B0ABC/video.mp4"))

        result = await publisher.publish(
            media_id=media_id,
            platforms=[{
                "platform": "youtube",
                "account_id": youtube_account["account_id"],
            }],
            content="Amazing product video! #viral",
            scheduled_time=None,  # Immediate
        )
        print(f"Published: {result['post_id']}")

asyncio.run(publish_video())
```

`create_publisher_from_config(config, session)` in `src/publisher/registry.py` builds a publisher carrying every setting of a loaded `PublisherConfig`.

### `BasePublisher`

`BasePublisher` in `src/publisher/base.py` is the interface every provider implements. A subclass missing any of these eight abstract members cannot be instantiated:

| Member | Signature |
|---|---|
| `provider` | property returning a `PublisherProvider` |
| `authenticate` | `async () -> bool` |
| `get_accounts` | `async () -> list[dict[str, str]]` |
| `upload_media` | `async (file_path, progress_callback=None) -> str` (media id) |
| `publish` | `async (media_id, platforms, content, scheduled_time=None, ...) -> dict` |
| `get_status` | `async (post_id) -> dict` |
| `list_posts` | `async (status=None) -> list[dict]` |
| `delete_post` | `async (post_id) -> bool` |

`LatePublisher.publish` also takes `platform_contents`, a per-platform payload of `content`, `title` and first comment, and `carries_affiliate_content`.

### `publish_product`

`src/publisher/publish_modes.py` holds the publish orchestration the CLI, the global batch and the scheduler share:

```python
from src.publisher.publish_modes import publish_product

results = await publish_product(
    publisher=publisher,
    media_id="media_123",
    product_id="B0ABC",
    platforms=[{"platform": "youtube", "account_id": "acc_123"}],
    outputs_dir="outputs",
    platform_specific=False,   # True for per-platform metadata
    schedule_time=None,        # datetime for scheduled posts
    disclosure_phrase=None,    # affiliate phrase, when enabled
)
```

### Tracking and the retry queue

`src/publisher/tracking.py` writes `publish_history.json` atomically (temporary file, then rename). Its functions include `record_publish()`, `is_already_published()`, `load_tracking()` and `save_tracking()`, and for the retry queue:

```python
from src.publisher.tracking import (
    get_retry_queue,
    get_retry_queue_count,
    clear_retry_queue,
)

items = get_retry_queue(outputs_dir)
print(f"Failed items: {len(items)}")

cleared = clear_retry_queue(outputs_dir)
print(f"Cleared {cleared} items")
```

### Constants

`src/publisher/constants.py`:

| Constant | Value | Use |
|---|---|---|
| `DEFAULT_OUTPUTS_DIR` | the repository's `outputs/` | Default outputs directory for library calls given none; the CLI resolves the outputs root instead |
| `SDK_LIST_PAGE_SIZE` | `100` | Page size for SDK list calls |
| `MAX_CONCURRENT_CLEANUPS` | `3` | Concurrent cleanup operations |
| `LATE_DIRECT_UPLOAD_MAX_BYTES` | 4 MB | Largest direct upload; larger files go through Vercel Blob |
| `LATE_MAX_UPLOAD_SIZE_BYTES` | 500 MB | Largest upload |
| `LATE_DEFAULT_RETRY_AFTER_SEC` | `60` | Wait after a 429 with no `Retry-After` |
| `LATE_API_KEY_MIN_LENGTH` | `10` | Shortest accepted API key |
| `DEFAULT_EXPONENTIAL_BACKOFF_BASE` | `2` | Base of the retry delay |
| `WEBHOOK_EVENT_HISTORY_LIMIT` | `1000` | Webhook events kept for idempotency |
| `SCHEDULE_MAX_SLOT_SEARCH_ATTEMPTS` | `100` | Slots tried before a product counts as failed |

### Link-in-bio providers

A provider implements `BaseLinkInBioProvider` from `src/publisher/link_in_bio/base.py`:

```python
class BaseLinkInBioProvider(ABC):
    async def authenticate(self) -> bool: ...
    async def add_link(
        self,
        title: str,
        url: str,
        image: str | None = None,
        image_file: Path | None = None,
    ) -> dict[str, object]: ...
    async def list_links(self) -> list[dict[str, object]]: ...
    async def delete_link(self, link_id: str | int) -> bool: ...
    async def edit_link(self, link_id: str | int, title: str, url: str) -> bool: ...
```

Register a provider in `create_link_in_bio_provider()` in `src/publisher/link_in_bio/manager.py`.

## External resources

- [Zernio documentation](https://docs.zernio.com) and [API reference](https://docs.zernio.com/api)
- [Zernio dashboard](https://zernio.com/dashboard)
- [Zernio pricing](https://zernio.com/pricing)
- [Zernio status](https://zernio.com/status)
