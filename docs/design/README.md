# Design docs

A design doc says how a feature works and why it works this way. It sits between a requirement, which says what must be true ([the requirements index](../requirements/README.md)), and the code. Where each kind of document belongs is in [the documentation map](../README.md).

## When to write one

Open an issue first; most work is specified in the issue alone. Write a design doc when the work:

- takes more than a few days,
- adds an external dependency, or
- changes config or a data schema.

## Format

One numbered file per feature, `NNNN-short-title.md`, copied from [0000-template.md](0000-template.md): a status header (status, issue, requirement ids) and the sections Context, Goals, Non-goals, Design, Alternatives considered, Rollout and Open questions. A section with nothing to say reads "None recorded."

Rollout names what ships off, the setting that turns it on and the condition for doing so, and ends with `Remove the switch when:`, the condition for deleting the switch and the off path once the feature is proven. A switch that is a lasting operator choice says so instead. Removing a config key is a breaking change, so the removal ships as a minor release.

## Statuses

| Status | Meaning |
|---|---|
| `Draft` | The design itself is undecided, for example an evaluation. |
| `Accepted` | Specified and agreed, not built (or only part of it built). |
| `Held` | Built behind a switch that stays off; its requirements are `held` ([decision 0002](../decisions/0002-output-changes-ship-off-by-default.md)). |
| `Implemented` | The feature has shipped. |
| `Superseded by NNNN` | A later design doc replaces this one. |

The pull request that builds a feature behind an off switch sets its design doc to `Held` and appends an `As built` section: what the code does where it differs from the design, and the measurements taken. The pull request that turns the switch on, or ships a feature with no switch, sets the doc to `Implemented` and its requirements to `shipped`. The doc is frozen from then on, and a later change to the feature gets a design doc of its own that supersedes it. A correction that makes the record true (a stale rollout line, a renamed function) is not a change to the feature and may be made in place. `tools/check_docs.py` checks each status against the requirements the doc names and against the doc's row in the index below.

## Rules that apply to every design

A feature that changes rendered output ships off by default ([decision 0002](../decisions/0002-output-changes-ship-off-by-default.md)). The designs below follow these rules on top of it:

- **A switch when it changes output.** Anything that changes what a render looks or sounds like ships behind a config switch, so it can be turned off. The reach-test hold that kept such switches off ended once the test's posts were queued ([decision 0014](../decisions/0014-the-reach-test-hold-ends-when-its-posts-are-queued.md)); a switch still off is `held`, and `tests/test_reach_test_holdout.py` checks it.
- **Byte-identical when off.** Each design's off state must leave the FFmpeg command, the prompt or the payload exactly as it is today, pinned by a test.
- **Seeded variation.** A choice drawn per render uses a salted MD5 of the product id (`<product_id>:<purpose>`), the pattern the CTAs and pauses already use (fonts and voices hash the bare product id with different slices). A product renders the same way every time, and a batch varies.
- **Record what was chosen.** Every drawn choice goes into `pipeline_state.json` beside `script_template` and `cta`, and is mirrored into the step entry so a truncating resume keeps it. [0006](0006-render-choices-and-variety-report.md) turns these records into a variety report, and [0010](0010-first-seconds-metrics.md) segments metrics by them.
- **Measure before enabling.** Each production design lists, under Rollout, the check that decides whether to enable it. Most of the evidence is creator opinion or ad research, so the pipeline's own analytics decide.

## Evidence grades

Each design's Context lists the evidence behind it, and the best-practice guides cite theirs the same way. Most "technique X adds N% retention" figures online come from tool vendors and publish no method, so every claim carries a grade:

| Grade | Meaning |
|---|---|
| **A** | Peer-reviewed or registered research, or a platform's own policy or documentation |
| **B** | A large observational dataset with a stated method, a preprint or working paper, agency research, or a platform's first-party ad research. Correlation, not cause. |
| **C** | A creator's or vendor's claim, often with one data point or no method |

Two cautions apply throughout:

- **Ad research is not organic research.** TikTok's creative studies measure paid ads (recall, awareness), not how organic posts are distributed.
- **Several key sources predate 2025.** Each is flagged with its year where it is cited.

The evidence was gathered in September 2026. The tutorial designs draw on [the tutorials explanation](../explanation/tutorials.md).

## Index

| Number | Title | Issue | Status |
|---|---|---|---|
| [0001](0001-motion-on-every-still.md) | Motion on every still | #542 | Implemented |
| [0002](0002-end-on-the-peak.md) | End on the peak, with an optional seamless loop | #543 | Implemented |
| [0003](0003-sparse-sound-effects.md) | Sparse event sound effects | #544 | Implemented |
| [0004](0004-voice-processing-chain.md) | Optional voice processing chain | #545 | Implemented |
| [0005](0005-beat-snapped-cuts.md) | Snap visual cuts to music beats | #546 | Implemented |
| [0006](0006-render-choices-and-variety-report.md) | Record render choices and report output variety | #547 | Implemented |
| [0007](0007-script-lint.md) | Script lint and search-phrase placement | #548 | Implemented |
| [0008](0008-bait-free-closing-lines.md) | Remove engagement-bait lines from the CTA pools | #549 | Implemented |
| [0009](0009-product-titles.md) | YouTube titles for products | #550 | Implemented |
| [0010](0010-first-seconds-metrics.md) | First-seconds metrics in the analytics sweep | #551 | Accepted |
| [0011](0011-cover-frames.md) | Cover frames, including YouTube Shorts thumbnails | #552 | Accepted |
| [0012](0012-clean-product-images.md) | Prefer clean product images over seller infographics | #554 | Implemented |
| [0013](0013-stock-clip-reuse-guard.md) | Do not reuse stock clips across recent renders | #555 | Implemented |
| [0014](0014-tts-text-normalisation.md) | Normalise numbers, units and model names before TTS | #556 | Implemented |
| [0015](0015-narrator-voice-evaluation.md) | Evaluate a distinctive or owned narrator voice | #557 | Draft |
| [0016](0016-tiktok-ai-label.md) | Revisit the TikTok AI label | #558 | Implemented |
| [0017](0017-tutorial-step-lists.md) | Sourced step list | #559 | Implemented |
| [0018](0018-tutorial-step-visuals.md) | A visual per step | #560 | Implemented |
| [0019](0019-tutorial-graphics.md) | Explanatory graphics | #561 | Held |
| [0020](0020-analytics-history.md) | Analytics history | none | Accepted |
| [0021](0021-caption-outline.md) | A black outline round pycaps captions | #591 | Implemented |
| [0022](0022-signature-lines.md) | Signature lines per video type | #440 | Implemented |
| [0023](0023-content-research.md) | Repeatable content research | #686 | Implemented |
| [0024](0024-researcher-voice.md) | Product scripts in the researcher's voice | #700 | Implemented |
| [0025](0025-video-length.md) | Video length: recorded, bounded and configurable | #705 | Implemented |
| [0026](0026-private-config-overlays.md) | Private config overlays | #754 | Implemented |
| [0027](0027-instagram-ai-label.md) | Instagram AI label | #787 | Implemented |
| [0028](0028-music-licence-filter.md) | Music licence filter | #786 | Implemented |
| [0029](0029-audience-metrics.md) | Audience metrics | #781 | Implemented |
| [0030](0030-commentary-topics.md) | Commentary topics | #782 | Implemented |
| [0031](0031-narrator-identity.md) | Narrator identity | #783 | Implemented |
| [0032](0032-narrator-rules.md) | Narrator rules apart from the narrator profile | #804 | Implemented |
| [0033](0033-virtual-narrator.md) | Virtual narrator | #805 | Implemented |
| [0034](0034-commentary-devices.md) | A comparison and a contrast in commentary scripts | #806 | Implemented |
| [0035](0035-correction-topics.md) | Correction topics | #807 | Implemented |
| [0036](0036-comment-reply-videos.md) | Comment-reply videos | #808 | Implemented |
| [0037](0037-scraper-block-resilience.md) | Scraper block resilience | #812 | Implemented |
| [0038](0038-music-lift.md) | Music that rises between voice lines | #592 | Held |
| [0039](0039-instagram-paid-partnership.md) | Instagram's paid-partnership label from the material connection | #789 | Held |
| [0040](0040-performed-voice-delivery.md) | Performed voice delivery aligned with the script | #855 | Held |
| [0041](0041-signature-style-and-series.md) | Signature style and recurring series | #857 | Accepted |
| [0042](0042-distribution-experiments.md) | Distribution experiments | #894 | Accepted |
| [0043](0043-slots-per-content-kind.md) | Slots per content kind | #897 | Implemented |
| [0044](0044-engagement-through-the-provider-inbox.md) | Engagement through the provider inbox | #926 | Implemented |
| [0045](0045-gemini-voices-through-vertex-ai.md) | Gemini voices through Vertex AI | #935 | Held |
| [0046](0046-authored-topics.md) | Authored topics: supplied scripts, beat plans and sources | #960 | Accepted |
| [0047](0047-chart-beats.md) | Chart beats drawn from a data file | #951 | Accepted |
| [0048](0048-music-library.md) | A music library with moods and rotation | #952 | Implemented |
| [0049](0049-render-checks.md) | Checks on the finished render | #954 | Accepted |
| [0050](0050-render-records-and-reports.md) | Render records, a readout by kind and retention notes | #955 | Accepted |
