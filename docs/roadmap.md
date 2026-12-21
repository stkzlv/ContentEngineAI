# Roadmap

Where ContentEngineAI is going, grouped into phases by horizon: **Now**, **Next** and **Later**. Items are aspirational, not commitments, and the order within a phase is rough priority. Each item states the outcome and links to where the detail lives: its issue, its [design doc](design/README.md) and its [requirements](requirements/README.md). What has shipped is in the [CHANGELOG](../CHANGELOG.md).

Issues and pull requests are welcome on any item. To pick one up, open an issue first so the scope can be agreed.

Output-changing items ship behind a switch, so each can be turned off and introduced one at a time ([decision 0002](decisions/0002-output-changes-ship-off-by-default.md), amended by [decision 0014](decisions/0014-the-reach-test-hold-ends-when-its-posts-are-queued.md)).

## Phase 0: Disclosure compliance baseline (Now, gates 1.0.0)

Affiliate creators carry disclosure obligations under the FTC Endorsement Guides, the Amazon Associates Operating Agreement and each platform's policy, so compliance is the default render output rather than a per-video checklist. The on-frame overlay, caption disclosure, platform tags, the affiliate phrase and the language-matched disclosure have shipped; see [docs/explanation/compliance.md](explanation/compliance.md).

## Phase H: Recurring narrator format (Now)

Short commentary videos on any subject, voiced by one recurring narrator, beside the product and tutorial videos. The pieces are a commentary template, a narrator identity that stays the same across renders, audience metrics that show whether viewers come back, a script review before voiceover, slots per content kind, narrator rules an installation's own narrator keeps, a guard for a virtual narrator, a comparison and a contrast in each take, corrections of published videos, and replies to viewer comments.

### H.1 Commentary script template

A commentary template family for topic records, with its own narrator profile, call-to-action list and length target, and without the tutorial-only steps. #782. Shipped: `kind: commentary` on a topic ([design 0030](design/0030-commentary-topics.md)).

**Done when:** a topic entry marked as commentary renders with its own template and no step visuals, and publishes with no disclosure overlay.

### H.2 Narrator identity

One identity block per content kind (voice, a sign-off on every render, sting, music, caption template), with shipped defaults left empty and the variety report treating pinned dimensions as intentional. #783. Shipped: `narrator_identity` ([design 0031](design/0031-narrator-identity.md)).

**Done when:** two renders of the kind on different subjects share every pinned element, and the variety report doesn't alert on them.

The opening rule, motif, running bits and script-shape targets per kind are specified in [design 0041](design/0041-signature-style-and-series.md), #857.

### H.3 Audience metrics

Daily follower counts and views per account, YouTube average percentage viewed and subscribers gained, and Instagram profile views, reported as rates per 1,000 views over a date range. #781.

**Done when:** the report prints the rates for a `--since` / `--until` range, with a figure the provider doesn't return shown as unknown.

### H.4 Script review before voiceover

Stop a run after the script, edit it, and resume, with every later step following the edit. #784.

**Done when:** an edited script is what the voiceover speaks and the captions show, and the producer guide describes the procedure.

### H.5 Slots per content kind (Next)

A recurring slot names a content kind, so an additional post never takes the main kind's slot. More than one post a day also needs the analytics sweep sized to it (`REQ-PUB-081`). #897, [design 0043](design/0043-slots-per-content-kind.md). Shipped: `kinds` on a slot, and a warning when the slots outrun `analytics.limit`.

**Done when:** two kinds scheduled on one day each land in their own slot.

### H.6 Narrator rules apart from the profile

The rules every script of a kind follows (length target, anti-AI phrases, no invention) move out of the narrator profiles, so an installation's own narrator keeps them, and config loading warns on a narrator text with no length target or with a quoted example a script could reuse. #804, [design 0032](design/0032-narrator-rules.md). Shipped: `narrator_rules` and its topic and commentary keys.

**Done when:** an overlay that sets only a narrator profile still gets the rules, and the bundled prompts are byte-identical.

### H.7 Virtual narrator

A narrator identity marked virtual never claims a physical act: its prompt says so, and the script step refuses a first-person claim of one, whatever the lint setting. #805, [design 0033](design/0033-virtual-narrator.md). Shipped: `narrator_identity.<kind>.virtual`, off.

**Done when:** a virtual kind's scripts are retried on a claim and ship without it, and other kinds are unchanged.

### H.8 Comparison and contrast in commentary scripts

A switch that asks commentary scripts for one comparison built from the detail's numbers and one contrast between the common assumption and the fact. #806, [design 0034](design/0034-commentary-devices.md). Shipped: `script_templates.commentary_devices`, off; the sample read before turning it on is still to do.

**Done when:** the switch adds both rules to the commentary prompt, and a sample read with it on is recorded in the design.

### H.9 Correction topics (Next)

A topic kind that corrects a published record: a short correction in the commentary identity, with a first comment naming the original post and giving its URL. #807, [design 0035](design/0035-correction-topics.md). Shipped: `kind: correction` with `corrects`.

**Done when:** a correction of a published record renders and its first comment names the original, and a correction of a record never queued is refused.

### H.10 Comment-reply videos (Next)

List a published record's viewer comments and render a reply to one in the commentary identity, opening on a card showing the comment, into a drafts folder. #808, [design 0036](design/0036-comment-reply-videos.md). Shipped: the `comments` listing and `--reply-to-comment` with `--reply-record`.

**Done when:** the producer renders a reply from a comment into the drafts folder with the card, and the publisher lists a record's comments.

### H.11 Supplied scripts

A topic carries the script it is rendered from, so a reviewed script is voiced as written and the fact check reports without revising. #948, [design 0046](design/0046-authored-topics.md). First of the authored-topics set that #960 tracks. Shipped: `script` and `script_file` on a topic entry, and `--script-file` beside `--topic`.

**Done when:** a topic with `script` renders with that exact text in the voice and the captions, and no script model call is logged.

### H.12 Render records

Cleanup keeps a small record of a render (the final video, the script, the timings) before it deletes the directory, and a reply reads the parent's script and title from it afterwards. #955, [design 0050](design/0050-render-records-and-reports.md). Shipped: `cleanup.keep_record`, off, with `record_kinds` and the `records` command.

**Done when:** cleanup with `keep_record` on leaves a record that holds the final video and the word timings, and a reply to that record carries the parent's script after the directory is gone.

### H.13 Music library

A content kind draws its bed from a local library with moods, least recently used first, each track at a measured level; a model can pick the mood from the script. #952, [design 0048](design/0048-music-library.md). Shipped: `audio_settings.music_library`, used only where an identity names it, with `--music-track`; the mood pick ships off.

**Done when:** three renders of one kind in one mood use three different library tracks, and the fourth takes the first again.

### H.14 Beat plans

A topic says what is on screen for each part of its script: beats tied to the script's own words, timed from the word timings. #949, [design 0046](design/0046-authored-topics.md). Shipped: `beats` on a topic entry with `stock`, `file` and `card` sources; `chart` shipped with H.17.

**Done when:** a topic with five beats renders with each beat starting within one word of its `at`, and a plan naming words the script lacks is refused.

### H.15 Topic sources (Next)

A topic lists its sources; the script's numbers are checked against them, the fact check grades each claim against them, and the description credits them. #953, [design 0046](design/0046-authored-topics.md). Shipped: `sources` on a topic entry, the number check, the description line and the fact check's grades.

**Done when:** a script whose number differs from its source's value is reported before voicing, and the description of a topic with two sources names both.

### H.16 Render checks (Next)

A step after the captions are burned measures the finished file: loudness, black and frozen frames, streaming layout, caption overlap, the spoken words and the length, with a vision review of sampled frames as an option. #954, [design 0049](design/0049-render-checks.md). Shipped: the step, loudness with its correction, black and frozen stretches, the index-first remux, the length and `fail_on`.

**Done when:** a render 3 LU under target is corrected and the report shows both measurements, and a file with a two-second black stretch is reported with its time.

### H.17 Chart beats (Next)

A beat can be a chart drawn from a data file, with each value appearing on the word that says it and every number read from the file. #951, [design 0047](design/0047-chart-beats.md). Shipped: `bars`, `line` and `count` charts drawn from a CSV, revealed on the words that name them, the number check under the beat and the chart cover.

**Done when:** a topic with a ten-row CSV renders a bar chart whose highlighted value appears within one word of its mention, and a script number that differs from the file is reported.

### H.18 Model-written beat plans and clip picks (Next)

Where a topic has no beat plan, a model writes one from the script and a vision model picks each beat's clip from the candidates' frames; code checks both and falls back to the strategy order. #950, [design 0046](design/0046-authored-topics.md). Shipped: the model-written plan, its checks and fallback, and its record; the clip pick from frames is still to build.

**Done when:** a commentary topic renders with a model-written plan that passes the checks, and a plan the checks refuse falls back without failing the render.

### H.19 Script options (Next)

The script step returns openings, closing questions, a title and a cover beat to choose from before voicing. #957, [design 0046](design/0046-authored-topics.md).

**Done when:** a commentary topic with the switch on writes three openings that pass the lint, and a resumed run voices the one marked.

### H.20 Readout by kind (Later)

One command reports each post since a date with its title, kind, length and rates, and the medians per kind, from stored files alone. #956, [design 0050](design/0050-render-records-and-reports.md).

**Done when:** the command prints rows for a range that includes posts whose directories were cleaned, each with a title and a length.

### H.21 Retention notes (Later)

Given the times where viewers left a published video, a command names the words and the beat at each time, and a model names the likely cause from a fixed list. #958, [design 0050](design/0050-render-records-and-reports.md).

**Done when:** the command prints, for three drop times, the words and the beat at each, with a cause from the list.

## Phase 1: Hook and retention (Now)

Hold the viewer past the opening seconds and keep output varied enough that platforms don't treat it as mass-produced: vary the subject and the script, keep a recurring narrator's identity constant (H.2).

### 1.4 High-density cut profile

An optional profile with 1.5-3 s slides and a transition between each, built as an option to test rather than a default. The creator research finds stimulation follows an inverted U, so faster is not assumed better.

**Done when:** a high-density profile renders without subtitle desync and is selectable per platform. No issue yet.

### 1.7 Hook-variant A/B measurement

The registry records each video's hook variant and a report segments retention by it. It needs the first-seconds metrics of 5.6. Instagram Trial Reels, shown to non-followers first, are the one native A/B lever; check whether the publishing provider can post them.

**Done when:** the registry carries the hook variant per video and a report segments retention by it. No issue yet.

### 1.8 Loop-friendly ending

End on the peak, with an optional seamless loop to the opening frame. [Design 0002](design/0002-end-on-the-peak.md), #543.

**Done when:** a profile with the loop flag renders a last frame that matches its first within a tolerance.

### 1.10 Output-variety guard

Selection spreads renders across the variant dimensions a content kind doesn't pin (hook, template, voice, cut density, cold open), and a report shows recent-render variety. [Design 0006](design/0006-render-choices-and-variety-report.md), #547.

**Done when:** a batch spreads renders across the variant dimensions and a report shows their distribution.

### 1.11 Humanization layer

Conversational naturalism, context-varied pauses and an author signature are on (#540).

Performed delivery, a style per group of sentences and a few vocal events planned from the script, is specified in [design 0040](design/0040-performed-voice-delivery.md), #855. The Cloud TTS Gemini models retire in 2027; the 3.8 models that replace them are reachable through Vertex AI ([design 0045](design/0045-gemini-voices-through-vertex-ai.md)), and the bundled profiles move there next, #935.

**Done when:** each piece is enabled with a measured setting or left off with the reason recorded.

### 1.12 Motion on every still

Slow, varied, jitter-free motion on every still image. [Design 0001](design/0001-motion-on-every-still.md), #542.

**Done when:** a still-image profile renders motion on every still, varied between products, with the default unchanged.

### 1.13 Sound design

Sparse event sound effects (#544), a voice processing chain (#545) and beat-snapped cuts (#546), each optional. Designs [0003](design/0003-sparse-sound-effects.md), [0004](design/0004-voice-processing-chain.md) and [0005](design/0005-beat-snapped-cuts.md).

**Done when:** each option renders as designed and a batch comparison decides which to enable.

### 1.14 Remove AI-slop signals

Clean product images (#554), no stock-clip reuse (#555), TTS text normalisation (#556), a narrator-voice evaluation (#557) and the TikTok AI-label decision (#558). Designs [0012](design/0012-clean-product-images.md) to [0016](design/0016-tiktok-ai-label.md) carry the evidence.

**Done when:** each item is enabled on measured results or left off with the reason recorded, and the label decision is written down.

## Phase 2: Non-affiliate and tutorial content (Now/Next)

Topic renders and per-profile stock keywords have shipped. What remains is making tutorials useful and letting a pillar opt out of affiliate links.

### 2.2 Non-affiliate pillar mode

A pillar flag that skips the affiliate URL and the link-in-bio registration, so an educational track runs beside the affiliate one.

**Done when:** a video under a non-affiliate pillar publishes with no affiliate URL and no bio link, while still naming products in the script. No issue yet.

### 2.5 Useful tutorials

Scripts built from a sourced step list and sized by step count (#559), a visual per step timed to its narration (#560), and templated explanatory graphics (#561). Designs [0017](design/0017-tutorial-step-lists.md), [0018](design/0018-tutorial-step-visuals.md) and [0019](design/0019-tutorial-graphics.md).

**Done when:** a topic render shows each step as it is spoken, with sourced steps, a length set by their count, and graphics that encode script facts, enabled on measured results.

## Phase 3: Conversion infrastructure (Next)

Make attribution and calls to action measurable. These items serve product and affiliate renders.

### 3.1 UTM tagging at publish

Platform- and pillar-keyed UTM parameters on affiliate URLs, configurable per platform, skipped for the link-in-bio destination.

**Done when:** every post ships with platform-tagged links that the analytics layer can attribute. No issue yet.

### 3.2 Price-anchored calls to action

Call-to-action wording chosen by price band, with an end-of-video arrow pointing at the bio link.

**Done when:** every video ends with a band-appropriate call to action in voice, on-screen text and the arrow overlay. No issue yet.

### 3.3 A/B caption variants

A reproducible per-product caption variant, recorded in the registry for per-variant conversion.

**Done when:** the registry records the variant per post and one A/B test is running. No issue yet.

### 3.4 Hashtag pools per pillar

Pillar- and platform-keyed hashtag pools, within each platform's own cap. Builds on the hashtag rework in #567.

**Done when:** every post carries a pillar-appropriate, platform-capped hashtag set without manual curation.

### 3.5 Cross-platform watermark check

A test that every platform publishes the source render, never a re-downloaded copy carrying another platform's watermark.

**Done when:** the test exists and each platform path provably uses the source render. No issue yet.

### 3.6 Instagram Reels delivery audit

The Instagram path posts as a Reel, guarded by a payload test.

**Done when:** Instagram posts publish as Reels, confirmed end to end, with a test against drift. No issue yet.

### 3.7 Pre-production conversion gate

The scraper drops weak candidates (low rating, thin reviews, out of stock, price outside a band) before rendering, with the reason logged.

**Done when:** a scrape rejects below-threshold products before the producer stage. No issue yet.

### 3.8 Bait-free closing lines

No configured call to action or closing line matches an engagement-bait pattern, guarded by a test. [Design 0008](design/0008-bait-free-closing-lines.md), #549.

**Done when:** no configured call to action or closing-line example matches a bait pattern.

### 3.9 Script lint and search-phrase placement

A lint for machine-writing tells and pace, and a report of where the search phrase lands. [Design 0007](design/0007-script-lint.md), #548.

**Done when:** the lint rejects the listed shapes when enabled and the report counts placement per render.

### 3.10 Scraper block resilience

The scraper recognises the site's block pages after every navigation, retries a captcha or bare-title page once in a fresh browser session and stops browsing when it comes back, the batch makes only the searches it needs, waits on a non-results page are bounded, and an optional consistent browser identity replaces the random one. [Design 0037](design/0037-scraper-block-resilience.md), #812, #813, #814, #815. Shipped: the keyword encoding (#811), the one-input batch (#813), the page classifier (#812), the bounded waits (#815) and the identity switch, off (#814); the gallery and listing videos read from the page's image data (#816).

**Done when:** a blocked search is reported as a block within seconds, a one-product batch run whose first input validates makes one search, and a week with the identity switch on is compared with the week before.

## Phase 4: Per-platform optimisations (Next)

### 4.1 Instagram Stories re-share with link sticker

Each Reel is re-shared as a Story with a link sticker, opt-in per pillar.

**Done when:** every Reel triggers a Story re-share with a link sticker. No issue yet.

### 4.4 Amazon Influencer Storefront target

Upload each render to a configured Amazon Influencer Storefront beside the social platforms.

**Done when:** the publisher uploads each render to the storefront. No issue yet.

### 4.5 Amazon OneLink localisation

Wrap affiliate URLs with OneLink so non-US viewers reach their local store with the tracking id kept.

**Done when:** non-US clicks reach the local store with the tracking id preserved. No issue yet.

### 4.6 Link-in-bio funnel hygiene

A new product rotates the featured slot rather than appending, so the bio carries two or three links.

**Done when:** the bio shows at most three links, with the newest product featured. No issue yet.

### 4.7 Cover frames

A cover image per render, set as the poster where the platform accepts one: an image on Instagram and the same frame by timestamp on TikTok. YouTube Shorts get none, since the publishing provider sets custom thumbnails on regular videos only. [Design 0011](design/0011-cover-frames.md), #552.

**Done when:** every render produces a cover and the publish payload sets it on the platforms that accept one.

### 4.8 Episodic series framing

A named recurring series as config, with a title prefix, an opening line, a verdict beat and optional numbering, chosen per topic, with each episode standing alone. [Design 0041](design/0041-signature-style-and-series.md), #857.

**Done when:** a series name, its opening line and, where numbering is on, an episode number reach the script, the title and the caption.

### 4.9 Product titles per platform

A short written YouTube title for product videos, keyword first. [Design 0009](design/0009-product-titles.md), #550. Hashtag caps per platform are #567.

**Done when:** product videos carry a written YouTube title within the configured maximum.

### 4.10 Engagement without a browser

List, answer and moderate viewer comments and direct messages through the provider's inbox API, and check for new ones, with no browser session. [Design 0044](design/0044-engagement-through-the-provider-inbox.md), #924, #925. Shipped: the `inbox changes`, `comments`, `reply`, `hide`, `unhide`, `hold`, `dms`, `dm-reply` and `dm-react` commands, every write with a dry run.

**Done when:** one reply, its repeat and one direct-message answer are sent live and read back, the repeat posting nothing, on each platform whose connection grants inbox access.

### 4.11 Link-in-bio entry for the newest video

One pinned link-in-bio entry follows the newest live YouTube video of the configured content kinds, edited by the delivery and analytics sweeps, off by default. #923. Shipped: the entry's URL and title.

**Done when:** a sweep edits the entry's URL, title and image once a newer video is live, and makes no edit when the entry already matches.

## Phase 5: Analytics and learning (Next)

### 5.1 Analytics module

A local store owns per-post performance history, captured on a schedule that follows each source's expiry. [Design 0020](design/0020-analytics-history.md).

**Done when:** a scheduled capture writes readings without losing figures already taken, and one command reports performance by content kind.

### 5.2 Listing drift diagnostic

Flag published products whose listing drifted (price up, out of stock, rating down), with a hook to drop them from the bio.

**Done when:** a report flags drifted listings and offers a remove-from-bio action. No issue yet.

### 5.3 Segmented performance reports

Reports per pillar, template, voice, caption variant and hook style over rolling four-week windows.

**Done when:** one command answers which pillar converts best on a platform over the last four weeks. No issue yet.

### 5.6 First-seconds metrics

Store every first-seconds and quality metric the platforms expose, segmented by content kind and render choice. [Design 0010](design/0010-first-seconds-metrics.md), #551.

**Done when:** the store carries each available metric per post, unavailable ones as unknown, and the reports segment them.

### 5.7 Distribution experiments

Posting-time arms on a slot, first-comment variants, an Instagram trial-reel switch and a sentence-position target for the turn, each off by default and read per arm. [Design 0042](design/0042-distribution-experiments.md), #894. Shipped: a slot's `time_arms`, `first_comment.variants`, `instagram_trial_reel.enabled` and `script_structure.<kind>.turn_by_sentence`, each off or unset.

**Done when:** a post records its arm for each dimension in use, and the readout reports each arm with its post count and gives no comparison under the minimum.

## Phase 6: Threshold-gated unlocks (Later)

Blocked on platform features, eligibility, or earlier items.

- **6.1 Long-form profile (60-120 s)**, for YouTube long-form and TikTok's 60-second Creator Rewards threshold.
- **6.2 TikTok Shop product tags**, once the account is Shop-approved.
- **6.3 Instagram native affiliate tags**, once the account and market qualify.
- **6.4 YouTube end-screen subscribe overlay**, which needs 6.1, since Shorts have no end screens.
- **6.5 Zernio SDK migration**, from `late-sdk` to `zernio-sdk`, with the publisher's next substantive change.
- **6.6 Pycaps follow-ups**, tracked as issues with the `pycaps` label.

## Toward 1.0.0

Most of the feature surface is built. What stands between the pre-production line and 1.0.0 is consolidation: API stability, test coverage, distribution, and proof that the pipeline runs reliably at volume.

**API stability**
- Config schema frozen for one full minor cycle. New fields are additive with sensible defaults.
- CLI flags stable across producer, scraper, publisher and global batch. Removals go through a one-release deprecation with a `DeprecationWarning`.
- Public Python entry points (`src/pipeline.global_batch`, `src/video.producer.cli`, `src/scraper.amazon.scraper`, `src/publisher.late.cli`) treated as a stable surface; signature changes need a major bump.
- Every flag pair shared between a standalone module CLI and the global batch stays in sync, enforced in CI by a parity test.

**Test coverage on the critical paths**
- Critical-path coverage is the gate, not a global percentage: scraper, producer and per-platform publisher each covered by unit and integration tests, at 80% or more on those modules.
- Overall line coverage holds the `--cov-fail-under=50` floor and trends up. The 90% target in `docs/testing.md` is post-1.0.0.
- One real-API smoke test in CI that runs scrape, produce and publish on a fixture product with sandbox credentials, optional so forks without secrets stay green.

**Documentation completeness**
- The installation guide is tested from a clean Linux box and a clean macOS box by someone new to the project.
- The configuration reference covers every YAML field with type, default and an example.
- The troubleshooting guide covers the top issues from the tracker.
- A quickstart takes a fresh clone to a published video on a sandbox account in under 5 minutes of human time.

**Operational maturity**
- A documented performance baseline (seconds per product, peak RSS, API cost per video), tracked in CI with an alert at a 20% slowdown over 10 runs.
- Structured logging with consistent field names across modules.
- Every external integration has a circuit breaker and retry policy, with defaults documented and overrides in YAML.

**Distribution**
- A PyPI package installable in a clean venv and runnable with documented system dependencies (FFmpeg, Playwright Chromium), with a decision on extras-gating pycaps.
- A Docker image with all system dependencies, ideally CPU-only and CUDA variants.
- `docs/versioning.md` updated for the 1.0.0 promise.

**Security and dependencies**
- Bandit and Safety stay clean.
- Secret masking covers every log path, with a test that no env-var value appears in a log file.
- No HIGH or CRITICAL CVE in pinned dependencies for more than 7 days.

**Roadmap items in scope**
- Every Phase 0 item.
- Every Phase H item, and every Phase 1, 2 and 3 item, except the optional experiments (1.4, 1.8, 1.11, 1.12, 1.13, 1.14, 2.5, 3.8 and 3.9), which ship behind switches and are enabled only on measured results.
- At least half of Phase 4 shipped or in review.
- Phase 6 is out of scope.

**Real-world proof**
- 100 or more videos produced and published end to end across all three platforms.
- Subtitled videos render correctly under manual QA on each platform's safe-zone overlays.
- Affiliate links land in the link-in-bio destination with no manual cleanup.

## Update rules

- An item is an outcome with a horizon, a "done when" and a link to its issue or design doc. Detail goes in the design doc or the issue, not here.
- A shipped item leaves the roadmap; the CHANGELOG records it. A dropped item leaves with a one-line reason on its issue.
- An item that sits in Phase 6 for two quarters without movement is pruned or rewritten to name its real blocker.
