# 0042. Distribution experiments

- **Status:** Accepted
- **Issue:** #894
- **Requirements:** REQ-PUB-170 to REQ-PUB-174, REQ-PUB-180, REQ-CNT-199

## Context

The publisher posts each video at one configured time, with one first-comment template per platform, to the whole Instagram audience. The script-shape targets (design 0041) place the turn in seconds. None of these choices can be compared on an installation's own posts: the `--by-arm` readout (REQ-PUB-150) compares format arms only.

Common advice on all four points is weaker than it sounds. Evidence, graded per [evidence grades](README.md#evidence-grades):

- **Posting time moves early viewership, not the long run.** "Publish time is not known to impact a video's long-term performance"; publishing when the audience is active "can be beneficial for early viewership" (A: [YouTube Help](https://support.google.com/youtube/answer/141805)). The Shorts feed "may tune up on the recency of content" (A: [YouTube Help](https://support.google.com/youtube/answer/16559651)). Across 52 million posts the best hours differ by platform, and the authors call timing "one small piece of a pretty complex puzzle" (B: [Buffer](https://buffer.com/resources/best-time-to-post-social-media/), correlation).
- **Replying goes with higher engagement; nothing ties it to the first hour.** Across 700,000 Instagram posts from 68,000 accounts, posts whose author replied to comments had about 21% higher engagement, "correlation, not causation", with no timing data (B: [Buffer](https://buffer.com/resources/instagram-comments-engagement/)). No platform page states that an early reply widens distribution. Lifts claimed for a pinned question come from vendors with no method (C).
- **Trial reels reach non-followers first.** Instagram shows a trial reel to people who don't follow the account, reports its metrics after about 24 hours, and lets the creator share it with everyone or have it shared automatically when it performs well (A: [Instagram for Creators](https://creators.instagram.com/blog/instagram-trial-reels)). The Graph API takes `trial_params` with a `graduation_strategy` of `MANUAL` or `SS_PERFORMANCE` on a reel (A: [Meta developer docs](https://developers.facebook.com/docs/instagram-platform/instagram-graph-api/reference/ig-user/media)), and the publishing provider documents the matching `trialParams` field for the Instagram entry (A: provider docs).
- **A view is not a held viewer.** YouTube counts a view "the moment a video starts to play" and reports engaged views as viewers who "stayed to watch past the initial seconds" (A: [YouTube Help](https://support.google.com/youtube/answer/12220281)). An experiment judged on raw views measures impressions.
- **No study tests where the turn falls** in a short script, in seconds or in sentences (design 0041).

So each choice is an experiment, off by default, read on the installation's own numbers.

## Goals

- Two to six posting times on one recurring slot, taken in turn week by week, with the arm recorded per post.
- Alternative first-comment templates per platform, drawn per post and recorded.
- An Instagram trial-reel switch with a graduation strategy.
- A sentence-position target for the turn, beside the seconds targets.
- A readout per arm that gives no comparison on too few posts.

## Non-goals

- Picking a winner automatically. The readout reports; a person changes the config.
- Replying to comments, or timing a reply. The publisher posts only the first comment.
- Posting comments on other accounts' videos. YouTube's spam policy names "high-volume, repetitive, or deceptive comments" and "automated tools or AI to churn out high volumes of similar content" (A: [YouTube Help](https://support.google.com/youtube/answer/2801973)).
- A significance test. Samples on a small account are too small for one; the readout shows counts and medians.

## Design

**Posting-time arms (REQ-PUB-170).** A slot in `recurring_schedule.slots` may list `time_arms`, two to six entries, each a name and a time. The publisher picks the arm by index: the day count of the slot's date in the slot's timezone (the proleptic ordinal), modulo the number of arms, in the listed order. A slot's dates are seven days apart and no allowed count divides seven, so a weekly slot meets every arm once in as many weeks as it has arms, though not always in the listed order, and with two arms it alternates week by week. Slots on neighbouring weekdays that list the same arms start on different ones. The slot's `time` stays required and is the time without arms. A slot date counts as occupied by a post at `time` or at any arm's time, so a post queued before the arms were set still fills its date. The arm's name goes into the publish history and the local schedule. A slot without `time_arms` behaves as before. An explicit `--schedule` time records no arm.

**First-comment variants (REQ-PUB-172).** `first_comment.variants.<platform>` maps a name to a template, beside the single template in `first_comment.platforms`. The publisher draws one per product with the stable draw the script-structure variants use (REQ-CNT-191), renders it with the usual placeholders, and records the name per platform. A post whose `metadata.json` sets its own comment (REQ-PUB-161) takes no variant and records none, and neither does a correction's comment (REQ-PUB-166), which keeps its own template. A variant whose data is missing is skipped like any template (REQ-PUB-042).

**Trial reels (REQ-PUB-174).** `instagram_trial_reel.enabled` (off) and `instagram_trial_reel.graduation_strategy` (`MANUAL` or `SS_PERFORMANCE`). When on, the Instagram entry's `platformSpecificData` carries `trialParams: {graduationStrategy}`. A post's `metadata.json` can turn the trial on or off for that post. The publish history marks the leg as a trial, so analytics can keep trial legs out of medians that assume a follower audience.

**Readout (REQ-PUB-171, REQ-PUB-173).** With `--by-arm`, the `analytics` command adds a section per recorded dimension. For posting time: the post count and median day-2 and day-7 views per arm and platform. For first-comment variants: comments per 1,000 views per variant and platform. While any arm of a dimension has fewer than `analytics.min_posts_per_arm` posts (default 10), the section prints the counts and no comparison. Where a platform exposes engaged views (REQ-PUB-084), the section uses them in place of views. The posting-time section covers the platforms in `analytics.readout_platforms`, like the format section.

**Turn by sentence (REQ-CNT-199).** `script_structure.<kind>.turn_by_sentence` takes a sentence position counted from the opening line. The labelling call already names the turn sentence (REQ-CNT-189); the producer compares its position with the target, logs a miss, and records both in the render-choices row beside the seconds targets. A variant under `variants` may set its own `turn_by_sentence`, as it may the seconds targets.

Tests pin: the arm index across a month end, a year and a timezone boundary, for two and three arms; a refused arm count; a slot's occupancy with arms, with a post already queued at the plain time; the recorded arm on every scheduling path, the standalone command and the global batch alike; the stable variant draw and the per-post override; the trial field in the payload on and off; the readout's minimum count; the sentence-position miss.

## As built

**Posting-time arms (REQ-PUB-170)**, their readout (REQ-PUB-171), **first-comment variants (REQ-PUB-172)**, their readout (REQ-PUB-173), **trial reels (REQ-PUB-174)** and the **turn by sentence (REQ-CNT-199)** are built.

- The arm of a date is read from the slot (`RecurringSlot.arm_for`), and the slot's next occurrence is that arm's time, so every finder path (`single`, `schedule`, the global batch, the conflict alternatives) gets the arm with no change of its own, and keeps the content-kind filter of design 0043.
- Today's date is still ahead while its arm's time is. The plain `time` plays no part in that on a slot with arms: the arm is when the post would go out.
- The recorded arm is derived from the scheduled time (`ScheduleManager.arm_name_at`), not carried from the slot index, so a conflict resolved to another slot records that slot's arm.
- Arm names differ and arm times differ to the minute within a slot; an arm may repeat the slot's `time`. Loading warns when an arm sits at a time of another slot on the same weekday and timezone: a post there fills both slots' dates, and the recorded arm is the first matching slot's.
- A date is held by a post at the plain `time` or at a listed arm's time. A post queued at a time that later leaves the list no longer holds its date, so arms are removed or retimed after their queued posts have gone out. A slot whose arms are refused is skipped with a warning, like any unreadable slot.
- Changing the number of arms changes which arm the dates still ahead take. Posts already recorded keep the arm they went out under.
- The readout groups posts by the recorded arm name, read from the publish history and then the local schedule. Arms are listed in configured order, then any name only the records carry, so an arm that has left the config still counts until `--since` leaves its posts out. Two slots that use one arm name are read as one arm.
- The minimum is counted per platform and per day, on the posts that hold that day's figure: day 2 prints its medians as soon as every arm has the count, without waiting for day 7. One arm alone prints its counts and no median.
- Every platform is compared on views, labelled as views. The provider exposes engaged views on none, so the comparison follows impressions more than the choice to watch.
- A first-comment variant is drawn per product and platform (`first_comment_variant`): an MD5 of the product id, a fixed salt and the platform name picks from the variant names in sorted order, the method of the script-structure draw with its own salt. The order the names are listed in changes no draw; adding or removing a name changes the draws of posts still ahead, and recorded posts keep the name they went out under.
- The two platforms draw independently, so a product's variant on one platform says nothing about the other.
- A platform that lists variants uses them in place of its `first_comment.platforms` template; to keep that template in the comparison, list it as a variant.
- The name is recorded only for a platform whose payload carried a comment. A variant whose data was missing built none and records none, so the readout counts only comments that were sent. The provider can still drop a comment it accepted (`verify-comments`, REQ-PUB-044).
- The name is kept in the publish history only, per platform row, since the local schedule holds one entry for all of a post's platforms.
- The first-comment section covers every platform that lists variants or has a recorded one, not `analytics.readout_platforms`: a variant exists only where a platform was given some, so the list is already the installation's choice.
- A variant's rate pools its posts on a platform: their comments over their views, times 1,000, from each post's latest readings. Comments are too few per post for a median of per-post rates to say anything; the cost is that one widely seen post weighs on its variant's rate.
- A post counts once it holds a comment reading and a view reading above zero on the platform, and the minimum is counted on those posts. The comment count is the platform's own, so it includes the first comment itself where the platform counts the owner's comments.
- The variant is read from the publish history alone, by post id and platform. A republished product's earlier post loses its row, and with it its variant.
- A trial is decided per post (`trial_strategy`): the post's `metadata.json` field `instagram_trial_reel`, when it is a JSON `true` or `false`, wins over the switch in either direction; any other value is logged and ignored. A post with no Instagram leg is never a trial.
- The strategy travels in the Instagram entry of the per-platform contents, and the provider client turns it into `trialParams`, so the standalone command, the scheduler and the global batch send it through the one call they already share.
- An unknown `graduation_strategy` is reported at load and the section reads as its defaults, the switch off and `MANUAL`, rather than sending a value the platform refuses when the post goes out. A post whose `metadata.json` asks for a trial still gets one, as `MANUAL`.
- The publish history keeps the strategy as `trial_reel` on the Instagram row only; a leg that was no trial has no such key.
- The provider's post record carries `isTrialReel` and `trialGraduationStrategy`, which state what the post was created with. Neither says whether the reel has since been shared with followers, so the history can't follow graduation.
- The `--by-arm` readout leaves a trial leg out of its Instagram figures and the ranking marks the post (REQ-PUB-180). The mark is read from the Instagram history row and stored as `trial_reel` at each sweep in every metrics row the history marks, measured that sweep or not, since a republish overwrites the history row; a row never loses it. Each section's note counts the posts it placed and left out, not every trial in the window. The post-level sums, which the stored figures don't split by platform, still count the leg.
- `turn_by_sentence` sits with the seconds targets, so a variant overrides it the same way and the record's `targets` carries it. It takes a whole number of 1 or more; `true` and `2.0` are refused at load.
- The position is read once, when the script is labelled: `turn_sentence` is the labelled sentence's number and `sentence_misses` holds the miss, both in the script-shape record the render-choices row carries. It doesn't wait for the voiceover, as the measured seconds do, and it is recorded with no target set, so positions can be compared before a target is chosen. A failed labelling call records neither.
- A turn at the target sentence is no miss; one sentence later is.

## Alternatives considered

- **Random time per post.** Simpler, but small samples can put most of one arm on weekends. The day-count index gives each arm every weekday in turn.
- **Separate slots per arm.** Works with no code, but the slot list then encodes the experiment and nothing records which arm a post was in.
- **A first-comment A/B through `metadata.json` by hand.** Possible today (REQ-PUB-161); nothing records the variant, so the readout can't group by it.
- **Graduating a trial reel from the publisher.** The provider documents no call for it; the strategy field covers the automatic case.

## Rollout

Everything ships off: no slot has `time_arms`, `first_comment.variants` is empty, `instagram_trial_reel.enabled` is false, and `turn_by_sentence` is unset. An installation turns one on in its overlay when it wants the comparison.

Remove the switch when: never. Each is a lasting option, since the answer differs per account and changes over time.

## Open questions

- Is 10 posts per arm the right default, given how wide the spread between posts on a small account is?
