# Publisher requirements

Ids use the prefix `REQ-PUB`. The format and the statuses are described in [the requirements index](README.md).

## Service integration

- **REQ-PUB-001** `shipped` The publisher publishes through the Zernio scheduling service (formerly Late).
- **REQ-PUB-002** `shipped` The publisher posts to YouTube, TikTok and Instagram.
- **REQ-PUB-003** `shipped` The publisher uploads each video through the provider's API and reads each post's status back from it.
- **REQ-PUB-004** `shipped` If a published platform leg reports no post URL, status checks, first-comment verification, slot-occupancy detection and upload-store retention still complete.
- **REQ-PUB-005** `shipped` Where `delivery_sweep.enabled` is on (default on), the publisher checks recent posts after each publish run and reports every post whose status is `partial` or that has a failed platform leg, naming the platform and its error.
- **REQ-PUB-006** `shipped` The delivery sweep inspects the `delivery_sweep.limit` most recent posts (default 25).
- **REQ-PUB-007** `shipped` The `verify-delivery` command runs the delivery check on demand over the `--limit` most recent posts (default 25).
- **REQ-PUB-008** `shipped` Where `description_settings.short_product_titles` is on, product videos publish to YouTube with a short written title within `platform_metadata.youtube.title_length_max`, keyword first (the search phrase; a product scraped from its id has none and gets the headline alone), not the store listing title.
- **REQ-PUB-112** `shipped` The `list-accounts` command lists each connected social account with its platform, account id and username.
- **REQ-PUB-113** `shipped` If authentication with the provider fails, `list-accounts` exits non-zero.
- **REQ-PUB-114** `shipped` The `delete POST_ID` command deletes that post from the provider and, once the provider has deleted it, removes its upcoming entries from the local schedule; a past entry stays, so the reach readouts still map the post to its product.
- **REQ-PUB-115** `shipped` If the provider refuses a `delete`, the command exits non-zero.

## Accounts and configuration

- **REQ-PUB-009** `shipped` The publisher config can define several named provider accounts under `accounts`, with `default_account` naming the one used when none is chosen.
- **REQ-PUB-010** `shipped` The `--account NAME` option selects the provider account a run uses.
- **REQ-PUB-011** `shipped` The number of API retries (`max_retries`, default 3) and the request timeout (`timeout`, default 120 seconds) are set in the publisher config. A direct upload (a video up to 4 MB, or a cover) that times out is retried; a timed-out post creation is not, because the provider may already have created the post and a replay could publish it twice.
- **REQ-PUB-012** `shipped` If `config/publisher.yaml` exists and cannot be read or parsed, the publisher stops instead of applying defaults.
  - Why: the defaults publish immediately, so falling back on a parse error turns a scheduled run into a live one.
- **REQ-PUB-013** `shipped` If one recurring slot in the config is invalid, the publisher skips that slot with a warning and keeps the others.
- **REQ-PUB-014** `shipped` If the `cleanup` section is invalid, the publisher keeps that section's `enabled`, `archive_before_delete` and `keep_record` values.
- **REQ-PUB-160** `shipped` If any on/off setting in the publisher config, top level or in a section, holds anything but `true` or `false` (a quoted `"false"`, a number), the publisher stops and names the key instead of reading the value as on; so it does for a section holding such settings that is written as anything but a mapping (`cleanup: "false"`), and for an empty `recurring_schedule` or `cleanup`, whose defaults would publish on the spot or turn cleanup on, or an empty `schedule_validation`, which shares the schedule's parser; any other empty section loads its defaults.
- **REQ-PUB-116** `shipped` The repeatable `--platform` option on `single` and `schedule` selects the target platforms for that run.
- **REQ-PUB-117** `shipped` When no `--platform` is given, every publish path targets the platforms in `default_platforms`, which default to YouTube, TikTok and Instagram.
- **REQ-PUB-118** `shipped` If a target platform has no connected account, the publisher skips that platform with a warning and publishes to the others.

## Per-platform profile routing

- **REQ-PUB-015** `shipped` Where `profiles` maps a platform to a video profile, the publisher picks that profile's render for the post.
- **REQ-PUB-016** `shipped` If the mapping is unset or the routed profile has no render for the product, the publisher falls back to the first render in the product directory.
- **REQ-PUB-017** `shipped` Each post uploads one file to all its platforms: the render routed to the first platform in its target list.

## Scheduling

- **REQ-PUB-018** `shipped` The `single` command publishes a product immediately with `--immediate`, or at a given time with `--schedule`: an ISO 8601 time, read in `recurring_schedule.timezone` when it carries no offset.
- **REQ-PUB-019** `shipped` Recurring slots are configured under `recurring_schedule.slots` as a day of the week, a time and a timezone, which defaults to `recurring_schedule.timezone`.
- **REQ-PUB-020** `shipped` When no publish time is given, the publisher schedules the post into the next free recurring slot.
- **REQ-PUB-021** `shipped` The `schedule` command schedules every unpublished product in the outputs directory into recurring slots.
- **REQ-PUB-022** `shipped` When `--immediate` is passed, the `schedule` command publishes those products at once instead of scheduling them.
- **REQ-PUB-023** `shipped` The `schedule` command posts each product once, even when the product has renders under several profiles.
- **REQ-PUB-024** `shipped` When `--dry-run` is passed, the `schedule` command shows the slot each product would take and publishes nothing.
- **REQ-PUB-025** `shipped` A slot counts as taken when either the provider or the local schedule holds a post at that time; a slot with `time_arms` counts as taken at any of its times that day (`REQ-PUB-170`).
- **REQ-PUB-026** `shipped` If the provider's post list cannot be read, the publisher schedules around the local schedule alone.
- **REQ-PUB-027** `shipped` When `--auto-resolve` is passed and the chosen slot fails schedule validation, the publisher moves the post to the first free alternative slot.
- **REQ-PUB-028** `shipped` If the chosen slot fails schedule validation without `--auto-resolve`, the publisher reports alternative slots and skips the product.
- **REQ-PUB-029** `shipped` Every post scheduled through `single`, `schedule` or the batch is recorded in the local schedule.
- **REQ-PUB-030** `shipped` The `calendar` command lists the local schedule, filtered by `--platform`, `--status`, `--date-from` and `--date-to`.
- **REQ-PUB-031** `shipped` If the provider holds a different number of upcoming posts than the local schedule, `calendar` warns with both counts.
- **REQ-PUB-032** `shipped` If `schedule --immediate` fails or skips a product, the publisher adds the product to a retry queue.
- **REQ-PUB-033** `shipped` When `--retry-failed` is passed, `schedule --immediate` publishes only the products in the retry queue and removes each one that succeeds.
- **REQ-PUB-034** `shipped` Between posts, `schedule --immediate` waits a random delay between `stagger_delay_min` and `stagger_delay_max` seconds (default 30 to 60).
- **REQ-PUB-119** `shipped` Where `schedule_validation.allow_past_schedules` is off (the default), a slot in the past fails schedule validation.
- **REQ-PUB-120** `shipped` Where `schedule_validation.prevent_duplicates` is on (default on), a slot fails schedule validation when the same product is already scheduled at that time on a shared platform.
- **REQ-PUB-121** `shipped` A slot fails schedule validation when it lies within `schedule_validation.min_post_spacing_hours` (default 2, 0 disables the rule) of another post on the same platform.
- **REQ-PUB-122** `shipped` A slot fails schedule validation when the local schedule already holds `schedule_validation.max_posts_per_day` posts (default 10, 0 sets no limit) on that calendar day.
- **REQ-PUB-123** `shipped` If any product fails, the `schedule` command exits non-zero, with or without `--immediate`.
- **REQ-PUB-124** `shipped` If the provider cannot be reached, `calendar` warns that the list is local state only and may be incomplete.
- **REQ-PUB-168** `shipped` Where a series sets `queue_file`, the publisher sets a series post's claim row to `scheduled` with the post id when it records the post, and to `live` when the delivery sweep sees the post live on any platform; a live row is never moved back, and a queue it can't read or write never fails a publish.
- **REQ-PUB-169** `shipped` Where a series configures playlists, the publisher sends a series post's YouTube leg with the series' YouTube playlist id, so the post joins the playlist on upload. The provider has no call for TikTok playlists or Instagram links, so the TikTok playlist step and the link to the previous Instagram episode are each logged once, for the post's TikTok or Instagram leg, when that leg is live with its URL, or, for a TikTok leg that reports none, when the whole post is published.
- **REQ-PUB-175** `shipped` A recurring slot can list `kinds`, the content kinds it accepts, where a post's kind is its record's `topic_kind`, `tutorial` for a topic record without one, and `product` otherwise; a slot without `kinds` accepts every kind, a post whose record can't be read takes any slot, and the loader warns on a kind name the pipeline does not write.
  - Why: two kinds of content posted on one day each need a time of their own ([design 0043](../design/0043-slots-per-content-kind.md)).
- **REQ-PUB-176** `shipped` Where any slot lists `kinds`, `single`, `schedule` and the global batch place a post only in a slot that accepts its kind, a time stays occupied whatever kind holds it, and `schedule` places two kinds on one day in their own slots whichever video comes first. If no slot accepts the kind, `single` exits with an error naming `--schedule`, and `schedule` and the batch count the product as failed without publishing it.
- **REQ-PUB-177** `shipped` Where any slot lists `kinds`, `calendar` lists each slot with its kinds, or `any`.
- **REQ-PUB-170** `shipped` Where a recurring slot lists `time_arms`, two to six named times with distinct names and times that differ to the minute, the publisher schedules a post in that slot at the arm whose index is the day count (proleptic ordinal) of the slot's date in the slot's timezone modulo the number of arms, counts the date as occupied by a post at the slot's `time` or at any arm's time, and records the arm's name in the publish history and the local schedule, in `single`, `schedule` and the global batch alike; today's date is still ahead while its arm's time is, `calendar` lists each slot's arms, a slot without `time_arms` keeps its one time, and an explicit `--schedule` time records no arm.
  - Why: YouTube states that publish time affects early viewership and not long-term performance, and best-hour tables are correlational, so the hour is compared on the installation's own posts ([design 0042](../design/0042-distribution-experiments.md)).
- **REQ-PUB-174** `shipped` Where `instagram_trial_reel.enabled` is on (off by default), the publisher sends a post's Instagram leg as a trial reel, with the provider's `trialParams` field and the configured `graduation_strategy` (`MANUAL` or `SS_PERFORMANCE`), and marks the leg as a trial in the publish history; a post's `metadata.json` can turn the trial on or off for that post.
  - Why: Instagram shows a trial reel to non-followers first and reports its metrics after about a day, which tests a video outside the follower audience.

## First comment

- **REQ-PUB-035** `shipped` Where `first_comment.enabled` is on, the publisher posts a first comment on each post, built from that platform's template.
- **REQ-PUB-036** `shipped` First comments are off unless the config enables them, and the bundled config enables them.
- **REQ-PUB-037** `shipped` The bundled config posts the script's closing line as the first comment on YouTube and on Instagram; an installation with a bio link sets its own Instagram template in its overlay.
- **REQ-PUB-038** `shipped` The publisher posts first comments on YouTube and Instagram, and never on TikTok.
- **REQ-PUB-153** `shipped` A successful render keeps its script and sign-off in the product directory (`script.json`) before removing its intermediate files, and the first comment reads the closing line from there when `temp/` is gone.
  - Why: the publisher runs after the render's cleanup, so every batch publish and every publish of a render made with `--skip-publish` skipped the YouTube first comment.
- **REQ-PUB-039** `shipped` A first-comment template can use the placeholders `{affiliate_link}`, `{product_title}`, `{hashtags}` and `{closing_line}`, and needs data only for the placeholders it uses.
- **REQ-PUB-040** `shipped` The `{affiliate_link}` placeholder takes the shortened affiliate link when one exists, and the full link otherwise.
- **REQ-PUB-041** `shipped` Where `first_comment.move_hashtags_to_comment` is on, the publisher moves Instagram hashtags from the caption into the first comment.
- **REQ-PUB-042** `shipped` If the data a template needs is missing, the publisher skips that first comment with a warning and still publishes the post.
- **REQ-PUB-043** `shipped` The publisher posts first comments in both unified and platform-specific publishing modes.
- **REQ-PUB-161** `shipped` Where first comments are on, a post's `metadata.json` can set its own first comment per platform in `first_comment`: a string replaces the template, and `null` or an empty string posts none; a platform it doesn't name keeps the template, in both publishing modes.
- **REQ-PUB-172** `shipped` Where `first_comment.variants.<platform>` names alternative templates, the publisher draws one per product, the same on every run, posts it as that platform's first comment in place of the platform's template, and records its name in that platform's publish-history row, in `single`, `schedule` and the global batch alike; a post whose `metadata.json` sets its own first comment takes no variant, and neither does a correction's comment, and a variant whose comment was not built records none.
  - Why: no audited source measures what a question in the first comment does, so variants are compared on comments per 1,000 views.
- **REQ-PUB-166** `shipped` A correction's first comment, on each platform that takes one, names the post it corrects by title (its product id when no title is recorded) and gives its URL on that platform, read through the publish history; while that post is still scheduled, or its URL can't be read, the comment names it by title alone. On YouTube Shorts the URL shows as plain text.
- **REQ-PUB-044** `shipped` The `verify-comments` command checks recent published posts on each platform and warns on every YouTube or Instagram post missing its first comment; a leg the provider reports as sent without one is counted apart, as sent without a comment, not as missing.
  - Why: the provider reports a post published without confirming that its comment posted.

## Duplicate publish protection

- **REQ-PUB-045** `shipped` The publisher records each post it publishes, per product and platform.
- **REQ-PUB-046** `shipped` If a product is already published to a target platform, the publisher warns and skips it.
- **REQ-PUB-047** `shipped` When `--force` is passed, the publisher republishes an already-published product.

## Post-publication cleanup

- **REQ-PUB-048** `shipped` Where `cleanup.enabled` is on (default on), the publisher removes a product's directory after the product is published.
- **REQ-PUB-049** `shipped` When `--no-cleanup` is passed, the publisher skips cleanup for that run.
- **REQ-PUB-050** `shipped` The `cleanup --all` command refuses to run without `--confirm`, unless `--dry-run` is passed.
- **REQ-PUB-051** `shipped` The `cleanup --platform` option limits the platforms whose publication cleanup checks.
- **REQ-PUB-052** `shipped` Where `cleanup.verify_before_delete` is on (default on), cleanup confirms each post's status with the provider before deleting, a local `scheduled` record included; a post the provider reports as published, or as scheduled with at least one media item, counts as successful, and one the provider does not return keeps its directory.
- **REQ-PUB-053** `shipped` Where `cleanup.require_all_platforms` is on (default on), cleanup deletes a product only when every target platform succeeded.
- **REQ-PUB-054** `shipped` While a platform reports that it is still publishing, cleanup re-checks it until every platform is final or `cleanup.settle_timeout_sec` (default 300) runs out.
- **REQ-PUB-055** `shipped` Where `cleanup.keep_published_days` is above 0, cleanup waits that many days after publication before deleting.
- **REQ-PUB-056** `shipped` Where `cleanup.archive_before_delete` is on, cleanup writes a ZIP archive of the product directory to `cleanup.archive_dir` before deleting it.
- **REQ-PUB-057** `shipped` Before a product directory is removed, the publisher writes the product's publish history and registry entry on every publish path.
- **REQ-PUB-125** `shipped` The `cleanup --product-id ID` command cleans up one product and exits non-zero when that product is not eligible for cleanup.
- **REQ-PUB-126** `shipped` When `--dry-run` is passed, `cleanup` reports each product it would remove and the disk space each would free, and deletes nothing.
- **REQ-PUB-127** `shipped` A `cleanup --dry-run` preview checks each platform's status once and does not wait for platforms still publishing.
- **REQ-PUB-128** `shipped` While cleanup re-checks a platform that is still publishing, the first wait is `cleanup.settle_initial_delay_sec` (default 30) and each later wait doubles, with the total held within `cleanup.settle_timeout_sec`.
- **REQ-PUB-211** `shipped` Where `cleanup.keep_record` is on (default off), cleanup copies the files matching `cleanup.record_files` into `<archive_dir>/records/<id>/` before it deletes the directory; the default list is the final video, the record data, the metadata, the script, the cover record, the word timings, the caption timings, the assembly command, and the beat plan, the model decisions and the render report where the render has them.
- **REQ-PUB-212** `shipped` `cleanup.record_kinds` limits the kept records to the content kinds it lists, and empty means all, a record whose kind cannot be read keeping one; if the copy fails or the record lacks the final video, the directory is not deleted, and `cleanup --dry-run` names what would be kept and its size.
- **REQ-PUB-213** `shipped` The `records` command lists the kept records, and `records --prune-days N` removes those older than N days, refusing to run without `--confirm` unless `--dry-run` is passed.

## Upload store retention

- **REQ-PUB-058** `shipped` After each publish run, the publisher deletes Vercel Blob uploads older than `blob_retention.max_age_days`, then deletes the oldest until the store is within `blob_retention.max_total_mb`.
- **REQ-PUB-059** `shipped` Upload retention keeps every upload referenced by a post that is not fully published.
- **REQ-PUB-060** `shipped` If upload retention fails, the publisher logs a warning and the publish result is unchanged.
- **REQ-PUB-061** `shipped` Upload retention is skipped when `blob_retention.enabled` is off or no Blob token is configured.

## Link-in-bio

- **REQ-PUB-062** `shipped` Where `link_in_bio.enabled` is on (the bundled config ships it off), after publishing a product the publisher adds the product's affiliate link to a link-in-bio page.
- **REQ-PUB-063** `shipped` The publisher supports Lnk.Bio as the link-in-bio provider.
- **REQ-PUB-064** `shipped` Where `link_in_bio.max_links` is above 0, the publisher removes the oldest link when the page reaches that count; 0 (the default) sets no limit.
- **REQ-PUB-065** `shipped` If the link-in-bio update fails, the publisher logs a warning and the publish result is unchanged.
- **REQ-PUB-066** `shipped` Link-in-bio updates are on by default in code (the bundled config ships them off), and `--no-link-in-bio` skips them for one run.
- **REQ-PUB-067** `shipped` When `single` is run without `--force` on a product already published to every target platform, the publisher exits without publishing, refreshing the product's link-in-bio entry first where link-in-bio updates are on.
- **REQ-PUB-129** `shipped` When `single --link-in-bio` is passed, the publisher updates the link-in-bio page even where `link_in_bio.enabled` is off.
- **REQ-PUB-130** `shipped` If a link the provider lists for the bio page already contains the product id, the publisher skips the update as a duplicate.
- **REQ-PUB-131** `shipped` Each link-in-bio entry carries the product title, cut to `link_in_bio.max_title_length` characters (default 80) with an ellipsis, and the product's first image.
- **REQ-PUB-132** `shipped` A link-in-bio entry points at the product's affiliate link, or at the product URL when there is none.
- **REQ-PUB-133** `shipped` If the product record is missing or lacks a title or URL, the publisher skips the link-in-bio update with a warning.
- **REQ-PUB-200** `shipped` Where `link_in_bio.latest.enabled` is on (default off), the publisher keeps one link-in-bio entry, named by `link_in_bio.latest.link_id`, pointing at the live YouTube video of a kind in `link_in_bio.latest.kinds` (default `[commentary]`) that went live last, among the newest publish-history rows of those kinds; a row recorded without a content kind matches none.
- **REQ-PUB-201** `shipped` The entry points at the video's YouTube Shorts URL, `https://www.youtube.com/shorts/<video id>`.
- **REQ-PUB-202** `shipped` The entry's title is `link_in_bio.latest.title_template` (default `"{title}"`) filled with the video's YouTube title, cut to `link_in_bio.max_title_length` with an ellipsis.
- **REQ-PUB-203** `planned #923` The entry's image is the video's YouTube thumbnail; if the provider refuses the image, the publisher keeps the entry's image and still updates the title and URL.
  - Gap: the provider's image field for an edit is unconfirmed, so no image is sent and the entry keeps the one it has.
- **REQ-PUB-204** `shipped` When the delivery sweep or the analytics sweep runs, the publisher edits the entry if its URL differs from the newest video's, and makes no edit when it already matches; an entry past the provider's list window is compared with the URL the publisher last set.
- **REQ-PUB-205** `shipped` The publisher edits only the configured entry in place, and never adds, deletes or reorders links for it, so the entry keeps its pin and position.
- **REQ-PUB-206** `shipped` If the update fails, or `link_id` is unset or no longer exists, the publisher logs a warning and the sweep's result is unchanged.
- **REQ-PUB-207** `shipped` `link-in-bio latest` runs the same update once, and `--dry-run` prints the change without editing the entry.
- **REQ-PUB-208** `shipped` `link_in_bio.latest` works whether `link_in_bio.enabled` (the per-product adds) is on or off.
- **REQ-PUB-209** `shipped` The shipped config leaves the feature off and carries no `link_id`; an installation sets them in its private overlay (REQ-OPS-121).

## Affiliate program phrase

- **REQ-PUB-068** `shipped` Where `affiliate_disclosure.enabled` is on, the publisher places the configured phrase in the caption of every post that carries a material connection, in both unified and platform-specific modes, from the publisher CLI and the batch alike.
- **REQ-PUB-069** `shipped` The affiliate phrase is off by default, including when the `affiliate_disclosure` section is absent or empty.
  - Why: the phrase asserts membership of the named program, so an unconfigured install must not publish it.
- **REQ-PUB-070** `shipped` The affiliate phrase sits between the leading disclosure line and the description.
- **REQ-PUB-071** `shipped` The phrase and the program name are configurable, and the default phrase is the Amazon Associates identification phrase.

## Post analytics

- **REQ-PUB-072** `shipped` The `analytics` command stores, for each published post, its cumulative views at day 2 and day 7 and a durability ratio.
- **REQ-PUB-073** `shipped` The durability ratio is the views after the first 30 days divided by the views within them.
- **REQ-PUB-074** `shipped` If a post has not reached a day-N window, that figure is unknown, not the running total.
- **REQ-PUB-075** `shipped` If a post has no views in the first 30 days, its durability ratio is unknown, not 0.0.
- **REQ-PUB-076** `shipped` If any platform leg had not started reporting by a day-N cutoff, that day-N figure is unknown.
- **REQ-PUB-077** `shipped` When a later sweep finds that a stored day-N figure was taken before every leg reported, it withdraws that figure.
- **REQ-PUB-078** `shipped` A later measurement never replaces a stored figure with an unknown one, except a figure withdrawn under the leg-reporting rule.
- **REQ-PUB-079** `shipped` Analytics reports can rank posts by durability, and sort unknown figures last.
- **REQ-PUB-080** `shipped` When `--rank-only` is passed, the `analytics` command ranks stored figures without contacting the provider.
- **REQ-PUB-081** `shipped` Each analytics sweep measures the `analytics.limit` most recent published posts (default 50).
  - Check: the limit exceeds the number of posts published within the provider's retention window of about five weeks.
- **REQ-PUB-178** `shipped` When the publisher config loads with the recurring schedule on, and the number of slots times five weeks is larger than `analytics.limit`, the loader warns and names the limit to set.
- **REQ-PUB-082** `shipped` The `make install-analytics-timer` target installs a daily analytics sweep that runs a missed sweep after downtime and can notify the operator on failure.
- **REQ-PUB-134** `shipped` When `--limit N` is passed, the `analytics` command measures the N most recent published posts instead of `analytics.limit`.
- **REQ-PUB-135** `shipped` If posts were listed and every timeline call failed, the `analytics` command writes nothing and exits non-zero.
- **REQ-PUB-136** `shipped` When every measured post that had a stored view count returns none, the sweep appends a note to the repository's `outputs/logs/analytics-failures.log`, wherever the outputs root is.
- **REQ-PUB-137** `shipped` The scheduled sweep's timing and failure reporting are set in `deploy/schedule.env` by `ON_CALENDAR` (default `daily`), `RANDOMIZED_DELAY_SEC` (default 900), `TIMEOUT_START_SEC` (default `30min`) and `NOTIFY_ON_FAILURE` (default 1).
- **REQ-PUB-138** `shipped` A sweep setting exported in the environment overrides `deploy/schedule.env`, which overrides the built-in default.
- **REQ-PUB-139** `shipped` If a scheduled sweep runs past `TIMEOUT_START_SEC`, it is marked failed and later sweeps still run.
  - Why: without a start timeout a hung sweep blocks every later firing and never reports a failure.
- **REQ-PUB-140** `shipped` Where `NOTIFY_ON_FAILURE` is on, a failed sweep is written to the journal, appended to `outputs/logs/analytics-failures.log` and shown as a desktop notification when a desktop session is available.
- **REQ-PUB-141** `shipped` The scheduled sweep runs at reduced CPU and I/O priority.
- **REQ-PUB-142** `shipped` The `make install-analytics-timer` target runs one sweep after installing and fails if `state/post_metrics.json` under the outputs root was not updated.
- **REQ-PUB-143** `shipped` The `make uninstall-analytics-timer` target removes the timer and its units, and keeps the captured figures and `deploy/schedule.env`.
- **REQ-PUB-144** `shipped` The `make analytics-timer-status` target shows the last and next sweep, the recorded failures and when the figures were last written.
- **REQ-PUB-149** `shipped` The analytics sweep stores each platform's own day-2 and day-7 views beside the summed figures, records a platform with no row by a cutoff as unknown, and never replaces a stored per-platform figure with an unknown one.
- **REQ-PUB-150** `shipped` When `--by-arm` is passed, the `analytics` command reports median day-2 and day-7 views per format arm over the platforms in `analytics.readout_platforms` (default YouTube and TikTok), the topic-over-product ratio, the reach-test verdict for the day-7 ratio rounded to two places (at least 0.7 proceed, 0.4 to 0.7 re-forecast, below 0.4 the premise fails), the median durability ratio per arm, and how many posts it could not place, by id. `--since DATE` limits it to posts published on or after that date, and `--until DATE` to posts published on or before it, counting the posts each leaves out.
  - Why: the reach-test protocol reads medians over YouTube and TikTok only; a sum over every platform gives a different ratio.
- **REQ-PUB-151** `shipped` The readout maps a post to its product through the publish history and, for a post the history no longer names or names without a product, through the local schedule.
  - Why: a `--force` republish overwrites the product's history row with the new post, which left the earlier post with no arm.
- **REQ-PUB-152** `shipped` The `--by-arm` readout adds per-platform day-7 medians per arm and, per arm, how many posts reached `analytics.breakout_multiple` (default 2) times the pooled median day-7 views, as secondary lines that do not change the verdict.
- **REQ-PUB-171** `partial` Where a slot lists posting-time arms or a post carries one, the `--by-arm` readout adds, per arm, the post count and, for each platform in `analytics.readout_platforms`, the median day-2 and day-7 views, using engaged views where the platform exposes them; a day's line prints the counts with no medians while any arm has fewer than `analytics.min_posts_per_arm` posts (default 10) with that day's figure on that platform. A configured arm with no post counts as an arm, and `--since` and `--until` bound the posts.
  - Gap: every platform is compared on views, since the provider exposes engaged views on none (REQ-PUB-084).
- **REQ-PUB-173** `shipped` Where a platform lists first-comment variants or a post carries one, the `--by-arm` readout adds, per platform, each variant's comments per 1,000 views, pooled over its posts that hold both readings; a platform's line prints the counts with no rates while any variant has fewer than `analytics.min_posts_per_arm` such posts. A listed variant with no post counts as a variant, and `--since` and `--until` bound the posts.
- **REQ-PUB-180** `shipped` Where the publish history marks a post's Instagram leg as a trial reel (REQ-PUB-174), the `--by-arm` readout leaves that leg out of every Instagram figure: the per-platform day-7 medians, the posting-time medians (REQ-PUB-171), the first-comment rate (REQ-PUB-173), and, where `analytics.readout_platforms` names Instagram, the post from the medians and ratio summed over those platforms. The post still counts on its other platforms, each section that shows an Instagram figure states how many posts in the window it left out, and the ranking marks the post `trial`. Each sweep stores the mark with the figures of every stored post the history marks, so it holds after a republish overwrites the history row. The post-level totals (the ranking's views and durability, the durability median) and the quality segments still count the leg.
  - Why: Instagram shows a trial reel to people who don't follow the account, so its views and comments are not comparable with an ordinary leg's.
- **REQ-PUB-181** `shipped` The analytics sweep reads and rewrites a stored figures file whose records carry keys it doesn't know, dropping those keys; if the file is not a list of records with a post id, the sweep reads it as empty and refuses to overwrite it.
  - Why: a file written by a newer release has to stay writable after a rollback, and a file that can't be read must not be replaced by one sweep's posts.
- **REQ-PUB-083** `shipped` The choices that shape each render (script template, script model, pillar, CTA, hook headline, voice, caption engine and template, music, cold-open variant, assembly mode, pre-motion, transition, and where they are on the still-motion moves, the cuts beat snapping moved, the sound-effect files and the step-card layout) are recorded, and a report shows their distribution over recent renders (the hook headline, unique to each product, is recorded but not counted), with an alert when one value dominates or two scripts are near-identical.
- **REQ-PUB-084** `partial` The analytics sweep stores each first-seconds and quality metric a platform exposes (engaged views and viewed-vs-swiped on YouTube, watch time or completion on TikTok, sends or shares per reach on Instagram), records an unavailable metric as unknown, and segments them by format arm, render choice and duration band.
  - Gap: YouTube engaged views and viewed-vs-swiped-away and TikTok watch time and completion are stored as unknown, since the provider exposes none of them (TikTok's need its TikTok for Business connection); YouTube's nearest stand-in, the share still watching at `analytics.early_retention_sec` and its relative score, is read once per video from the retention curve, and average view percentage comes from the daily stats (REQ-PUB-163); Instagram watch time and skip rate are stored (#551).
- **REQ-PUB-162** `shipped` Each analytics sweep stores the daily follower count per platform for the last 30 days, and the provider's views, comments and exposed shares and saves per platform by publish day; a day the provider omits keeps its stored value, and a share or save count the platform doesn't expose is left out rather than stored as 0. Two accounts on one platform add up.
- **REQ-PUB-163** `shipped` Each analytics sweep stores, per post with a YouTube leg, the view-weighted average view percentage and average view duration and the subscribers gained, from the per-video daily stats; a video with no views yet has them unknown. A rate-limit refusal from these stats ends the calls for the rest of that sweep, and every post keeps its stored values.
- **REQ-PUB-164** `shipped` Each analytics sweep stores Instagram profile views and profile link taps per day for the last 7 days, for the first connected Instagram account.
- **REQ-PUB-165** `shipped` The `audience` command prints, for a `--since`/`--until` range and without contacting the provider, net follows per 1,000 views per platform and summed, shares plus saves and comments per 1,000 views, the median YouTube average view percentage, and Instagram profile views per 1,000 views, which is unknown unless every day of the range is stored; a rate with a missing input is unknown, except that the summed shares plus saves rate counts only the platforms that report either, over those platforms' views, and names them when it leaves one out.
- **REQ-PUB-167** `shipped` The `comments` command lists the recent comments on a published record's post on YouTube and Instagram, each with its id, author handle and text, leaving out the account's own comments; a TikTok leg is reported as skipped, since its API exposes no comments, and a record with no post in the publish history is refused.

## Readout by kind

- **REQ-PUB-214** `planned #956` The `readout --since DATE [--until DATE] [--format table|csv|md]` command prints one row per post with its date, title, content kind, length, views per platform, likes, comments, shares and saves per 1,000 views, and the YouTube average percentage viewed, and makes no API call.
- **REQ-PUB-215** `planned #956` A row's title, kind and length come from the publish history, the registry and the render record, so the row survives cleanup; a figure that was never stored is shown as unknown, and a post with no entry in the history is listed under its post id.
- **REQ-PUB-216** `planned #956` The readout ends with the median of each rate per content kind and per week, with the number of posts behind each, and `--tags FILE` adds a label per record and groups the summary by it.

## Inbox

- **REQ-PUB-182** `shipped` The `inbox changes` command prints, per connected platform and without a browser, the comment total and the number of posts with comments from the provider's comment listing, and for Instagram and TikTok the conversation count, the unread messages and the newest message time from its conversation listing.
  - Why: an unattended engagement run first checks whether anything changed, and a browser check fails whenever the browser or a page does (design 0044).
- **REQ-PUB-183** `shipped` For each platform the `inbox changes` command computes a signature over each post's comment count and each conversation's update time, unread count and last message, which changes when a comment is added, answered or removed, or a message arrives, is read or is answered, and does not change with the listing's order.
  - Why: the provider lists posts with comment counts, not comments, so an edited comment does not move the signature.
- **REQ-PUB-184** `shipped` When `--since-state <file>` is passed, the `inbox changes` command reports each platform `changed`, `unchanged` or `unknown` against the signature stored in that file, `changed` when none is stored, and writes this run's signatures only when `--save` is also passed, keeping the stored signature of a platform this run could not read.
- **REQ-PUB-185** `shipped` The `inbox changes` command reports each connected account as `ok`, `needs reconnect`, `token expires within 24 h` (for a token issued for longer than a day), `rate limited until <time>`, or `missing scope: inbox` when the provider skips the account's inbox, and says when the account state could not be read.
  - Why: the provider refreshes YouTube's hourly and TikTok's daily tokens, so their expiry is no warning.
- **REQ-PUB-186** `shipped` If a listing fails, the provider reports the account's read as failed or skipped, or the listing pages past 40 pages or reports more pages without a cursor, the `inbox changes` command reports that platform `unknown` with the error, never `unchanged`; a platform stored in the state file is reported even when no read names it, and the command exits non-zero when no platform could be read.
- **REQ-PUB-187** `shipped` The `inbox changes` command makes no write to any platform, prints one JSON document with a schema version and its log lines on stderr when `--json` is passed, and waits out a 429 once when its reset is at most 60 seconds away before reporting the platform `unknown`.
- **REQ-PUB-188** `shipped` The `inbox comments` command lists, for every connected account, the viewer comments from the last `engagement.max_age_days` days (default 30) that have no reply from the account, each with platform, post id and URL, comment id, parent id, author, text, time and the platform's capability flags, and `--json` prints one document with a schema version.
- **REQ-PUB-189** `shipped` The `inbox reply` command posts one reply to one comment with an idempotency key derived from the account, the comment and the text, so a retried call never posts twice.
- **REQ-PUB-190** `shipped` If the comment is the account's own, is older than the age limit, already has a reply from the account, or reports `canReply: false`, the `inbox reply` command refuses and names the guard; it also refuses empty text, a thread whose replies could not all be read, and a comment the action log shows a different reply to.
- **REQ-PUB-191** `shipped` After a reply or a direct message is sent, the command reads the thread again and reports its id only when it is there, and otherwise exits non-zero.
- **REQ-PUB-192** `shipped` The `inbox hide`, `inbox unhide` and `inbox hold` commands apply one moderation action to one comment where the platform supports it, and refuse with the platform's name where it does not; `inbox hold --release` publishes a held YouTube comment without looking it up.
- **REQ-PUB-193** `shipped` Every inbox write appends one line to `engagement_actions.jsonl` in the outputs state directory with the time, platform, action, post or conversation id, comment or message id, text and the provider's answer.
- **REQ-PUB-194** `shipped` Where `engagement.min_reply_gap_sec` is set for a platform, a reply sent sooner after the previous one there waits for the rest of the gap, and where `engagement.max_replies_per_hour` is set, the command refuses past the cap.
- **REQ-PUB-195** `shipped` The `inbox dms` command lists the conversations on every connected account whose last message is from the other person and newer than `engagement.max_age_days`, each with platform, conversation id, participant, the thread and the hours left in the platform's reply window, and `--json` prints one document with a schema version.
- **REQ-PUB-196** `shipped` The `inbox dm-reply` command sends one text message to one existing conversation with an idempotency key derived from the conversation, the last inbound message and the text, and refuses, naming the guard, when the platform's reply window has closed, the last message is the account's, or the same text went to another conversation, on any platform, in the last 7 days.
- **REQ-PUB-197** `shipped` The pipeline has no command or code path that creates a conversation, sends to a contact list or sends a broadcast.
- **REQ-PUB-198** `shipped` The `inbox dm-react` command adds one reaction to one inbound message where the platform supports it, and where `engagement.max_dms_per_hour` or `engagement.min_dm_gap_sec` is set for a platform, `inbox dm-reply` refuses past the cap or waits out the rest of the gap.
- **REQ-PUB-199** `shipped` Message text and links reach the caller as data: the pipeline never opens a link in a message or downloads its attachments.

## Published products registry

- **REQ-PUB-085** `shipped` The publisher keeps a registry of published products in the outputs directory, as `published_products.json` and `published_products.csv`.
- **REQ-PUB-086** `shipped` Each registry row holds the product id, product title, canonical URL, affiliate URL and content-format arm.
- **REQ-PUB-087** `shipped` After each successful publish, the publisher adds the product to the registry, with one row per product.
- **REQ-PUB-088** `shipped` When a product is republished, the publisher refreshes its registry row with the latest data.
- **REQ-PUB-089** `shipped` If a refresh carries identical data, the registry files are not rewritten.
- **REQ-PUB-090** `shipped` The registry loader gives a row missing a field that field's default, and ignores columns the registry no longer has.
- **REQ-PUB-091** `shipped` If one registry row cannot be read, the loader skips that row and keeps the rest.
- **REQ-PUB-092** `shipped` If the registry file cannot be parsed, adding an entry keeps the existing rows.
- **REQ-PUB-093** `shipped` The content-format arm records whether the video came from a topic or a scraped product, read from the product record.
- **REQ-PUB-094** `shipped` The `registry --summary` command counts published products per content-format arm, and counts rows written before the arm existed as `unlabelled`.
- **REQ-PUB-095** `shipped` The registry CSV has one column per registry field.
- **REQ-PUB-096** `shipped` The `registry --rebuild` command rebuilds the registry from scraped data directories (`--scan-dir`), merging the rows it finds into the existing registry.
- **REQ-PUB-097** `shipped` A rebuild keeps the rows of products whose directories were cleaned up after publishing.
- **REQ-PUB-098** `shipped` Before each registry write, the publisher keeps the previous JSON and CSV files as `<name>.bak`.
- **REQ-PUB-145** `shipped` If the registry file holds rows and none of them can be read, `registry --rebuild` refuses, leaves the file unchanged and exits non-zero.
- **REQ-PUB-146** `shipped` The `registry` command exits non-zero when neither `--rebuild` nor `--summary` is passed.

## Captions and platform limits

- **REQ-PUB-099** `shipped` In unified mode (the default), the publisher sends one post with one metadata set to every target platform.
- **REQ-PUB-179** `shipped` A `metadata.json` with no description is not a post's metadata on any publish path (`single`, `schedule` and the batches): the publisher reads `metadata_<platform>.json` in its place, and still reads the file's per-post fields.
  - Why: a file that held only a per-post field replaced every caption with a placeholder on the scheduler path.
- **REQ-PUB-100** `shipped` In platform-specific mode (`--platform-specific` or `use_platform_specific_content: true`), the publisher sends one post per platform, each with that platform's title, description and hashtags.
- **REQ-PUB-101** `shipped` The publisher checks each caption against the platform's character limits.
- **REQ-PUB-102** `shipped` If a title or description exceeds a platform's hard cap, the publisher trims it on a word boundary and adds an ellipsis.
- **REQ-PUB-103** `shipped` The cap applied to a caption is the smallest cap among the platforms the caption reaches.
- **REQ-PUB-104** `shipped` The cap applies to the composed caption: the disclosure line, the affiliate phrase, the description, the sources line, the music credit, the hashtag block and the blank lines between them.
- **REQ-PUB-105** `shipped` Every publish path (`single`, `schedule`, `schedule --immediate` and the batch) applies the caption cap rules.
- **REQ-PUB-106** `shipped` If a caption's hashtag count is outside the platform's range, the publisher logs a warning; it drops tags only past a platform's hard cap (REQ-PUB-108).
- **REQ-PUB-107** `shipped` The publisher appends the product id as the last hashtag of each product caption, and no id to a topic caption, whose slug is no valid hashtag.
- **REQ-PUB-108** `shipped` A composed caption's hashtags, the disclosure tag and the id included, stay within each target platform's hard cap (Instagram 5, YouTube 60), the generated tags dropped last first.
- **REQ-PUB-109** `shipped` The publisher sends a distinct video title to every platform that accepts one.
- **REQ-PUB-110** `shipped` If a YouTube post has no title, the publisher refuses to publish it.
  - Why: without one the platform titles the video from the caption's first line, which is the disclosure.
- **REQ-PUB-111** `shipped` The title sent to each platform is the trimmed title.
- **REQ-PUB-147** `shipped` The TikTok privacy level and whether comments, duets and stitches are allowed are set under `tiktok_settings`, defaulting to public with comments on and duets and stitches off.
- **REQ-PUB-148** `shipped` A YouTube Shorts description carries no URL, since one there can't be clicked: a URL the model writes anyway is removed in both metadata modes (a description that is nothing but a URL becomes the pointer, or stays when no pointer applies, since an empty one is refused), and a product video's description ends on a pointer to the profile link when `youtube_profile_pointer` is on (bundled off); with it off, a line that is only such a pointer is removed.

## Covers

- **REQ-PUB-154** `shipped` Where `covers.enabled` is on (bundled on) and a video has a cover record (`<video>.cover.json`), the publisher sends that video's cover to every target platform that accepts one, and to no other.
- **REQ-PUB-155** `shipped` An Instagram Reel's cover is the cover image, uploaded through the provider's media upload and sent as the Reel's cover image URL (`instagramThumbnail`).
  - Check: the image is a JPEG of at most 8 MB at 9:16, the platform's Reels cover specification.
- **REQ-PUB-156** `shipped` A TikTok post's cover is the frame at the record's time, sent as the cover timestamp in milliseconds (`videoCoverTimestampMs`), never as a cover image.
  - Why: on accounts connected through TikTok's developer app the provider stitches a cover image into the video as a still frame at its start, which changes the feed video; the frame at the record's time is the same picture without that.
- **REQ-PUB-157** `shipped` A YouTube Shorts post is sent no cover.
  - Why: the provider sets custom thumbnails on regular videos only, and a Shorts thumbnail is not shown in the Shorts feed.
- **REQ-PUB-158** `shipped` Every publish path (`single`, `schedule`, `schedule --immediate` and the batch), in both metadata modes, sets the cover the same way.
- **REQ-PUB-159** `shipped` If a video has no cover record, or its cover image is missing or fails to upload, the publisher publishes the post without a cover and logs a warning naming the video.
- **REQ-PUB-210** `planned #957` Where a render chose a title and a cover beat from script options (REQ-CNT-212), the publisher takes them for the post's title and cover frame.
