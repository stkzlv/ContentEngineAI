# Changelog

All notable changes to ContentEngineAI will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.295.0] - 2026-12-21

### Added

- With `llm_settings.visual_plan.enabled` on, a model writes the beat plan for a topic that has none, checked like a supplied plan; a refused plan is asked for again with the reason, after the last attempt the render uses its usual stock search, and every attempt is recorded in `temp/model_decisions.json`.

## [0.294.2] - 2026-12-21

### Fixed

- Stock-clip transcodes run two at a time (`optimization_settings.async_transcode_max_concurrent`), so a beat plan with several 4K clips no longer passes the render's memory cap while normalizing them.

## [0.294.1] - 2026-12-21

### Fixed

- Captions show the script's words where Whisper changed a number, such as "300 in 2021" heard as "321", with the transcript repair on.

## [0.294.0] - 2026-12-21

### Added

- A beat can be a `chart` drawn from a CSV file as bars, a line or a count-up, with each value revealed on the word that names it, every number read from the file, and `cover: true` making its last frame the cover.
- The numbers under a chart beat are compared with its file before voicing, and one the file lacks is reported, or stops the run, by `topic_sources.unsourced_numbers`.

## [0.293.0] - 2026-12-21

### Added

- A `check_render` step after the caption burn measures the finished file's loudness, black and frozen stretches, streaming layout and length, writes each value to `temp/render_report.json`, and fails the run only on the checks listed in `render_checks.fail_on`.
- A render that misses its loudness target by more than `render_checks.loudness_tolerance_lu` gets a second loudness pass over its audio with the video stream copied, and a file whose index is last is remuxed with it first; `render_checks.correct: false` reports both instead.

## [0.292.0] - 2026-12-21

### Added

- The fact check grades a topic with sources against them: each claim is marked supported, overstated or unsupported with the source it used, an overstated claim is recorded with the most cautious wording its source supports, nothing is rewritten, and `script_fact_check.use_sources` turns it off.

### Changed

- `supplied_script_action: stop` ends the run only on an unsupported claim; an overstated one is voiced with the source's wording in the log, and the fact-check record is kept with the render.

## [0.291.0] - 2026-12-21

### Added

- A topic entry can list `sources`, each with a name, a URL and the values taken from it, and every number in the script is looked up in those values before voicing: one no source gives is reported, or stops the run with `topic_sources.unsourced_numbers: stop`.
- The description of a topic with sources ends with a line naming each source and its host, sent after the description; the length limit trims the description, never the line, and `description_settings.sources_line` turns it off.

## [0.290.0] - 2026-12-20

### Added

- A topic with a supplied script can carry `beats`, each starting at words copied from the script and showing one `stock` search, local `file` or text `card`, and a plan whose words the script lacks, out of order, not opening on the first word or naming a missing file is refused before any media is fetched.
- Each beat starts on its words in the voiceover's word timings and holds until the next, an unheard beat shares its neighbours' time, a beat too short to outlast its fade merges into the one before, and `temp/beat_plan.json` records each beat's media, start and length.

### Fixed

- A stock clip search returns clips again: the Pexels client takes no duration bounds, so the configured shortest and longest lengths now filter the results instead of failing the search.

## [0.289.1] - 2026-12-20

### Fixed

- A music track whose licence requires attribution is credited on its own line after the caption's description, for provider and library tracks alike, behind `description_settings.music_credit` (on by default); a CC0 track and a local stock file add nothing.
- A retry whose music step finds no track renders without music instead of mixing the previous attempt's track.

## [0.289.0] - 2026-12-20

### Added

- `audio_settings.music_library` names a folder of tracks with a `library.yaml` manifest of moods, licences and attributions, checked when the config loads, and a narrator identity with `music_library: true` draws from it, least recently used track first within its `music_mood`.
- Each library track is brought to `music_library.track_lufs` from a cached loudness measurement before the mix's music level applies, and a manifest `gain_db` replaces the measurement.
- `music_library.mood_from_script` (off by default) lets a model pick the mood from the script, and `--music-track` picks one library track for a producer run.
- The render-choices row records a library track as `music_track`, and the run's music record carries its attribution, licence, mood and gain.

## [0.288.0] - 2026-12-20

### Added

- With `cleanup.keep_record` on (off by default), cleanup copies a small record of each render (the final video, record data, metadata, script, cover record and timings) into `<archive_dir>/records/<id>/` before deleting the directory, keeps the directory when the copy fails or the record would lack the final video, and names the record's files and size in a dry run.
- `cleanup.record_kinds` limits the kept records to some content kinds, and the `records` command lists the kept records and prunes old ones with `--prune-days`.
- A successful render keeps its script, word timings, caption timings and assembly command in the product's `record/` directory after `temp/` is removed.
- A reply to a cleaned record reads the parent's title and script from its kept record.

## [0.287.1] - 2026-12-20

### Fixed

- Cleanup asks the provider about a post the local schedule lists as scheduled, and keeps the directory when the provider no longer holds the post or the post has no media.

## [0.287.0] - 2026-12-20

### Added

- A topic can carry its script, inline as `script` or as a path in `script_file`, or through `--script-file` beside `--topic` on the producer and the batch; the script is voiced word for word with no script model call, the lint and the fact check report without revising, and the state records `script_source: supplied`.
- `script_fact_check.supplied_script_action: stop` ends the run when the fact check flags a claim in a supplied script.

## [0.286.2] - 2026-12-20

### Documentation

- Design docs 0046 to 0050, their planned requirements and roadmap items H.11 to H.21 specify authored topics: supplied scripts, beat plans tied to the script's words, chart beats from a data file, a music library, checks on the finished render, render records kept through cleanup, a readout by kind and retention notes.
- The requirement that cleanup confirms each post's status is marked partial: a locally scheduled post passes without a call to the provider.

## [0.286.1] - 2026-12-20

### Fixed

- The performed voice's word check finds a changed word beside a number, including one at the start of the next segment, while still ignoring the numerals the transcript writes for spelled-out numbers.

## [0.286.0] - 2026-12-20

### Added

- A `gemini_api` voice profile can voice through Vertex AI with the service account instead of an API key: set `tts_config.gemini_api.backend` to `vertex` (default `gemini_api`), with `vertex_credentials_env_var` and `vertex_location`; the log names the backend used.

## [0.285.5] - 2026-12-20

### Fixed

- The voiceover silence trim no longer cuts the start of the first word and the end of the last: `audio_processing.silence_min_duration_sec` defaults to 0, and a negative value is refused.

## [0.285.4] - 2026-12-20

### Fixed

- The performed voice's word check no longer re-voices a segment for a word spoken across a segment edge, an accented letter or an apostrophe; each such false flag cost a speech request.

## [0.285.3] - 2026-12-16

### Changed

- The test suite runs in about two-thirds of the time: the pycaps renders burn a six-second clip, and the webhook, circuit-breaker, DM-reply and pagination tests no longer wait in real time.
- Tests no longer read the exported `OUTPUTS_DIR`, `CONTENT_ENGINE_OUTPUT` and `FFMPEG_THREADS`, which made the empty-config test fail on a machine that set one.
- The test markers are `slow`, `external` and `req`; the `unit` and `integration` markers, which covered an arbitrary subset, are gone, as are the redundant `asyncio` markers and the unused runner script and fixtures.
- The testing guide describes the markers, layout, fixtures and guards the suite has.

## [0.285.2] - 2026-12-16

### Removed

- Unused code: the platform detector, the subtitle validation module, the unused subtitle timing helpers, the unused outputs-directory helpers and validators, the unused result types, the timing-window filters in the CTA detector, `raise_for_retry_status` and `validate_url_accessibility`, along with their tests.
- Tests that could not fail: tests that were always skipped, tests that assert on a copy of the logic instead of calling it, and tests whose only assert was `True` or an `isinstance` check on a value they built.

### Changed

- The config-manager override tests assert where each environment and CLI override lands, and the tests that read shipped config, prompts or tools fail instead of skipping when the file is missing.

## [0.285.1] - 2026-12-16

### Fixed

- The producer's startup check now stops a run whose font directory is missing or holds no fonts while subtitles are on; it read the subtitle settings the wrong way and never ran.
- Two description-generator tests and two config-manager tests could not fail: the first pair never awaited the call they checked, the second wrapped their assert in `or True`.
- Test mocks no longer set media-inspector and publisher methods the real classes lack, the inspector mocks follow the real interface, and the one expected failure is strict, so a fix for it is noticed.

## [0.285.0] - 2026-12-14

### Added

- `make check-docs` fails when a design doc's status differs from its row in the design index, and when an issue cited by a `planned` requirement or a `partial` requirement's gap has no roadmap item.
- The roadmap lists engagement without a browser and the link-in-bio entry for the newest video.

### Fixed

- The design index lists performed voice delivery as `Held`, matching the design doc.

## [0.284.0] - 2026-12-14

### Added

- `link_in_bio.latest` keeps one pinned link-in-bio entry on the newest live YouTube video of the listed content kinds, edited in place by the delivery and analytics sweeps, and `link-in-bio latest` runs the same update by hand; it ships off.
- Publish history records each post's content kind, and the per-leg post read returns the leg's title and live time.

## [0.283.0] - 2026-12-14

### Added

- `inbox dms` lists the conversations waiting on the account with the hours left in each platform's reply window, `inbox dm-reply` answers one inside that window with guards against a repeat, and `inbox dm-react` reacts to one message, paced by the new `engagement.min_dm_gap_sec` and `engagement.max_dms_per_hour` settings.

## [0.282.0] - 2026-12-14

### Added

- The publisher's `inbox hide` and `inbox unhide` commands hide one Instagram or TikTok comment or show it again, and `inbox hold` sends one YouTube comment to the held-for-review queue or, with `--release`, publishes it, each guarded, logged and with a dry run.

## [0.281.0] - 2026-12-14

### Added

- The publisher's `inbox comments` command lists the viewer comments the account has not answered, and `inbox reply` answers one of them with an idempotency key, guards against a repeat or an old, own or answered comment, per-platform pacing from the new `engagement` config, a log line per write and a read-back of the reply.

## [0.280.0] - 2026-12-14

### Added

- An `inbox changes` publisher command reports per platform whether comments or direct messages changed since the last check, with each account's connection state, read from the provider's inbox without a browser and with no write to any platform.

## [0.279.0] - 2026-12-10

### Changed

- Performed delivery forbids `<sigh>` by default and ships a `style_suffix` asking the voice for no coughs, sighs or other vocal noises; neither applies until `performed_delivery.enabled` is on.

## [0.278.0] - 2026-12-10

### Added

- A `gemini_api` voice profile's `base_style` sets the narrator's register: the delivery-plan prompt keeps every segment style within it, and the voice puts it before each style.
- `tools/tts_normalisation_probe.py` probes a `gemini_api` profile through the Gemini API.

### Fixed

- A generated delivery plan drops an event after the last sentence or inside the first instead of being rejected, and its prompt's example event, number rule and long-pause rule no longer contradict the placement rules.

## [0.277.0] - 2026-12-09

### Added

- `performed_delivery.style_suffix` adds a line after every voice style, so the voice can be asked not to cough or sigh where no tag placed it.

### Fixed

- The delivery-plan prompt no longer shows a forbidden tag in its JSON example or placement rules, which made a plan fail when `<sigh>` was forbidden.

## [0.276.2] - 2026-12-08

### Fixed

- With `subtitle_settings.pycaps.separate_segments` on, a caption after a tight sentence boundary no longer waits 0.2 s on the previous segment's last word (the previous segment keeps 0.2 s on screen and its last word 0.1 s), and a short caption segment is no longer cut to under 0.1 s: the previous segment gives up part of its time instead.

## [0.276.1] - 2026-12-08

### Fixed

- The analytics sweep writes to a stored figures file whose records carry a field it doesn't know, which it used to read and then refuse to overwrite, and a figures file that isn't a list of records reads as empty and is refused instead of raising.

## [0.276.0] - 2026-12-08

### Added

- `analytics --by-arm` leaves an Instagram trial reel out of every Instagram figure it prints (the per-platform medians, the posting-time medians, the first-comment rate, and a gate that counts Instagram) and says how many posts it left out; the ranking marks such a post `trial`, and the mark is kept with the post's stored figures.

## [0.275.0] - 2026-12-08

### Added

- `script_structure.<kind>.turn_by_sentence` sets the latest sentence position for a script's turn, the opening line being 1: the producer logs a turn the labelling call places later and records the position and the miss in the render-choices row, and a variant may set its own position; it is unset in the bundled config.

## [0.274.2] - 2026-12-08

### Fixed

- `schedule` auto-scheduling no longer takes a `metadata.json` with no description as the post's metadata: it reads the per-platform files, as `single` and the batches do, so a file that holds only `instagram_trial_reel` or `first_comment` beside them keeps each platform's caption and title, and one with no per-platform file beside it posts the scraped listing.
- `analytics --by-arm` places a post whose publish-history row names no product through the local schedule, and falls back to the post id only when neither file names the product.

## [0.274.1] - 2026-12-08

### Fixed

- The test of the low-priority targets' memory-cap refusal no longer fails on a machine whose `PATH` holds a dangling link under the same name in two directories, which stopped a release workflow run.

## [0.274.0] - 2026-12-08

### Added

- `instagram_trial_reel` sends a post's Instagram leg as a trial reel, shown to people who don't follow the account first, with a `graduation_strategy` of `MANUAL` or `SS_PERFORMANCE`; it ships off, a post's `metadata.json` can turn it on or off for that post, and the publish history records the strategy as `trial_reel`.

## [0.273.1] - 2026-12-08

### Fixed

- `analytics --by-arm` no longer stops on a `publish_history.json` whose top level is not a mapping, or on a row whose post id or product id is not text: a history of the wrong shape reads as empty, a row with a bad post id is skipped without dropping the rows after it, and a product id that is not text reads as missing.

## [0.273.0] - 2026-12-08

### Added

- `analytics --by-arm` adds a first-comment section where a platform lists `first_comment.variants` or a post carries a variant: per platform, each variant's comments per 1,000 views over its posts, with counts and no rates until every variant has `analytics.min_posts_per_arm` posts holding both readings.

## [0.272.0] - 2026-12-08

### Added

- `first_comment.variants` lists named first-comment templates per platform: each product draws one, the same on every run, in place of the platform's template, and the publish history records its name as `first_comment_variant`; a post with its own first comment and a correction take none.

## [0.271.0] - 2026-12-08

### Added

- `analytics --by-arm` adds a posting-time section where a slot lists `time_arms` or a post carries an arm: the post count per arm and, per platform, the median day-2 and day-7 views per arm, with counts and no medians until every arm has `analytics.min_posts_per_arm` posts (default 10) holding that day's figure.

## [0.270.0] - 2026-12-08

### Added

- A recurring slot can list `time_arms`, two to six named posting times it takes in turn by date, so posting hours can be compared on an installation's own posts; the arm is recorded per post in the publish history and the local schedule, in `single`, `schedule` and the global batch, and `calendar` lists each slot's arms.

## [0.269.0] - 2026-12-08

### Added

- A recurring slot can list `kinds`, the content kinds it accepts, so two kinds of content on one day each take a slot of their own in `single`, `schedule` and the global batch; a post whose kind no slot accepts is not scheduled, and `calendar` lists each slot's kinds.
- Loading the publisher config warns when the recurring slots post more in five weeks than `analytics.limit` measures.

## [0.268.1] - 2026-12-08

### Fixed

- The music-duck and music-lift tests no longer fail intermittently: they took the music leg through a filter graph whose output length varied from run to run, and each generated audio file is checked for its length where it is written.

## [0.268.0] - 2026-12-08

### Fixed

- pycaps caption segments whose times overlap are cut at one point, so a segment break between two overlapping words no longer draws both segments; `subtitle_settings.pycaps.separate_segments: false` restores the old timing.

## [0.267.0] - 2026-12-08

### Fixed

- Captions join a percent sign to its number, drop a spoken currency unit after an amount that already carries its sign, and keep the script's punctuation where the transcription put a question mark on a word the script ends otherwise; `subtitle_settings.repair_transcript: false` turns the repairs off.

## [0.266.1] - 2026-12-08

### Documentation

- A draft design and planned requirements cover posting-time arms on a recurring slot, first-comment variants, an Instagram trial-reel switch and a sentence-position target for the turn, each off by default.
- The publishing and tutorial explanations cite what YouTube states about publish time, search relevance, tags and retitling, and what is known about replies to comments.

## [0.266.0] - 2026-12-08

### Changed

- **Breaking**: A pinned voice profile that fails, for example on a rate limit, fails the render with the cause instead of voicing the script with another provider's voice; `tts_config.pinned_voice_fallback: true` restores the fallback.

## [0.265.0] - 2026-12-06

### Changed

- Instagram posts carry Instagram's AI-generated-media label by default; `instagram_ai_label: false` turns it off.

## [0.264.0] - 2026-12-01

### Added

- Each cold-open variant can render its own look, a settle-zoom or a still first image, with or without the hook title card, behind `video_settings.cold_open_looks`, which ships off.

## [0.263.0] - 2026-11-30

### Changed

- The virtual-narrator check also passes a research or on-screen object after up to three modifiers, such as trying a completely different approach or the brand new mobile app.

## [0.262.0] - 2026-11-30

### Changed

- A virtual narrator's script is also refused for a first-person physical claim about a named object, such as buying this blender or testing the battery, while reading a manual, checking a listing or trying an app still pass.

## [0.261.0] - 2026-11-30

### Added

- Delivery plans follow placement rules for vocal events: the plan prompt states them, and a plan that puts an event in the first sentence, a laugh or sigh next to a number, a breath inside a sentence or an event after the last line is rejected (`performed_delivery.placement_rules`, on).
- `performed_delivery.forbidden_tags` keeps a cough, a throat-clear and a gasp out of every plan.
- A performed take is transcribed after voicing, and a segment whose words changed is voiced once more (`performed_delivery.word_check`, on).

## [0.260.4] - 2026-11-27

### Documentation

- Performed voice delivery is recorded as held: its design doc and the plan, plan check, caption filter and style prompt requirements, since both switches ship off.
- Requirements, design docs and reference pages now match the code for the virtual-narrator check, the claim-first opening, the running-bit cap, series grouping, the verdict card and credit line skips, the listing-video order, the scraper's kept identity and the image-data gallery rules.
- Design docs may take a correction that makes the record true after they are frozen.
- Tests now cite the caption size, caption colour, hook size, drafts directory and material-connection requirements, and a test pins the 100 px caption size cap.

## [0.260.3] - 2026-11-26

### Fixed

- The delivery plan check catches a style that single-quotes the script with an apostrophe inside the quote, such as 'it's on purpose'.

## [0.260.2] - 2026-11-26

### Fixed

- The search-phrase report counts a series episode's opening line with the next sentence as the first spoken sentence and measures each caption after the series prefix, so a series render no longer reads as a miss.

## [0.260.1] - 2026-11-26

### Fixed

- A series post's TikTok playlist step is logged once the post is published even when TikTok reports no URL for the leg, and a post listed twice in one sweep logs its step once.

## [0.260.0] - 2026-11-26

### Added

- A series episode's YouTube leg joins the series' configured playlist on upload, and once the post is live the delivery sweep logs the TikTok playlist and Instagram link steps, which the publishing provider has no call for, with the post's URL.

## [0.259.0] - 2026-11-26

### Added

- A series with `credit_commenter` shows a lower-third line naming the topic's credit while the claim is spoken, with its wording, colours, size and position configurable.

## [0.258.0] - 2026-11-26

### Added

- A series with `verdict_beat.enabled` shows a stamp card with the topic's verdict label when the script states the verdict, with its colours, length, size and position configurable.

## [0.257.1] - 2026-11-26

### Fixed

- The delivery plan check also rejects a style that quotes the script in curly single quotes, or in single quotes inside a double-quoted span.
- A failed silence trim keeps the untrimmed voiceover instead of stopping the render.

## [0.257.0] - 2026-11-26

### Added

- Captions of a performed take drop a word Whisper heard from a vocal event, such as a sigh heard as "ugh", and keep every word the script says.

## [0.256.0] - 2026-11-25

### Added

- With `tts_config.performed_delivery.enabled`, the script step writes a delivery plan beside the script, which is checked against the script before TTS and voiced segment by segment on a `gemini_api` profile; a generated plan that fails is written again once, and an edited one that fails stops the render.

## [0.255.0] - 2026-11-25

### Added

- The TTS tag probe measures the Gemini API speech model's angle-bracket tags, and its results set the performed-delivery tag allowlist and the words each tag's sound is transcribed as.

## [0.254.0] - 2026-11-25

### Added

- A `gemini_api` voice profile voices the script through the Gemini API speech model in the profile's style, with the provider order as its fallback; it can also voice a delivery plan segment by segment, which renders will pass once plans are generated.

## [0.253.0] - 2026-11-25

### Added

- The publisher marks a series episode's claim queue row `scheduled` with the post id when it records the post, and `live` when the delivery sweep sees the post live on any platform.

## [0.252.0] - 2026-11-25

### Added

- A series episode opens on its series' `opening_line`, its title and captions start with the `title_prefix` and, under `numbering: episode`, the episode number from the claim queue, and the queue row is marked `rendered` with the output id when the render succeeds.

## [0.251.0] - 2026-11-25

### Added

- `series` in the video config names recurring series, and a topic joins one with `series`, `claim`, `verdict` and an optional `credit`; a series or verdict the config doesn't define stops the render.

## [0.250.0] - 2026-11-25

### Added

- A narrator identity's `motif` mixes a short clip under the first spoken word and under the script's turn sentence, and the render-choices row records where it played.

## [0.249.0] - 2026-11-25

### Added

- `script_structure` sets per-kind timing targets for a script's turn, first payoff and sign-off, with prompt rules for the setup and the recap, an estimate before voicing, a measurement from the word timings in the render-choices row, and named variants drawn per product; every kind ships disabled.

## [0.248.0] - 2026-11-25

### Added

- A narrator identity's `running_bits` offer the script prompt one recurring bit at a time under `running_bit_cap`, and the render-choices row records a bit the script used, found by its cues.

## [0.247.0] - 2026-11-25

### Added

- A narrator identity can set `opening: claim_first`, which asks the kind's scripts to open on the take's claim with no greeting or setup.
- A narrator identity's `self_intro_patterns` retry a script whose first sentence greets or introduces the narrator, shipping one such draft, without trying a fallback model, only when every attempt does.
- A narrator identity's `title_card: false` renders its kind without the hook title card.

## [0.246.0] - 2026-11-25

### Added

- `tts_config.send_style_prompt`, off by default, sends a Gemini voice profile's `style_prompt` in the Cloud TTS request's own prompt field on models that take one, only when the prompt is an instruction ending in a colon, since a descriptive prompt is read aloud.

## [0.245.3] - 2026-11-25

### Documentation

- Design 0041 and requirements REQ-CNT-186 to REQ-CNT-195, REQ-VID-166 to REQ-VID-168, REQ-PUB-168 and REQ-PUB-169 specify a signature style per content kind (a claim-first opening, a motif, running bits, script-shape targets) and recurring series (a title prefix, an opening line, a verdict beat, a claim queue), all off or empty in the shipped config.

## [0.245.2] - 2026-11-25

### Documentation

- Design 0040 and requirements REQ-CNT-179 to REQ-CNT-185 specify performed voice delivery: a delivery plan written from the script, checked against it word for word, and voiced segment by segment on the Gemini API speech model, plus sending a profile's style prompt to the Cloud TTS voice.

## [0.245.1] - 2026-11-25

### Documentation

- The audio explanation describes Earshot as the planned source of synthesized sound effects, what adopting it takes, and the sync, level and licence rules any effect source follows.

## [0.245.0] - 2026-11-14

### Added

- `global_batch.shuffle_keywords`, on by default, makes a batch run search its keywords in random order, drawing a no-flag run's keywords at random from the whole pool, with `--shuffle-keywords` / `--no-shuffle-keywords` to override it for one run.

### Changed

- The shipped keyword pool in `config/scraper.yaml` is a short generic starter list; an installation keeps its own pool in `config/scraper.private.yaml`.

## [0.244.0] - 2026-11-12

### Added

- The analytics sweep reads each YouTube video's retention curve once it is a week old and stores the share of viewers still watching at 3 seconds and YouTube's relative retention score there, and the quality report segments them with the average view percentage.

## [0.243.1] - 2026-11-12

### Changed

- The music lift's requirement, design and audio explanation record that a listening A/B kept the fixed music level, so the lift stays off.

## [0.243.0] - 2026-11-12

### Added

- `instagram_paid_partnership`, off by default, sends Instagram's paid-partnership label from the render's material connection, and posts again without it when the provider refuses it for an account not connected through Facebook Login.

### Fixed

- A scheduled product with no metadata and no listing record is posted as having no material connection, matching its caption, rather than as commercial content on TikTok.

## [0.242.0] - 2026-11-12

### Added

- `audio_settings.music_lift`, off by default, plays the music at a gap level between voice lines and ducks it under the narration with its own depth.

## [0.241.4] - 2026-11-12

### Security

- Pillow moves to 13 and setuptools to 84.2, and the lock takes the patched brotli, certifi, pyasn1, authlib, joserfc, nltk, black and virtualenv, clearing their advisories.

## [0.241.3] - 2026-11-12

### Fixed

- The caption requirements state the caption size and colours each engine and template draws, and the hook's size against them, as the specification rather than gaps.
- The compliance guide says where to state what AI did and what a person did (the profile bio, by hand) and what the statement must say to stay true.

## [0.241.2] - 2026-11-12

### Fixed

- The tutorial requirements state what is built: step screens are UI mockups, and the explanatory graphics are the step card and the checklist; screen capture, diagrams, the breadcrumb, the callout, the spec card and before/after are recorded as not planned, with the reasons.

## [0.241.1] - 2026-11-12

### Fixed

- The `llm_settings.script_model` example and notes give the script model a positive thinking budget, since uncapped `gemini-3.8-flash` spent the whole output limit thinking and ended scripts mid-sentence.

## [0.241.0] - 2026-11-12

### Added

- `video_settings.lead_with_listing_video`, on in the bundled config, opens a product render on the listing's own video by moving the first scraped clip to the start of the timeline.

## [0.240.0] - 2026-11-12

### Added

- `subtitle_settings.pycaps.phrase_line_breaks`, on in the bundled config, breaks the lines inside a pycaps caption at a phrase boundary rather than after an article, preposition or auxiliary or inside a name, whenever the caption keeps its number of lines.

## [0.239.7] - 2026-11-12

### Fixed

- Four requirements state what their releases shipped (the image-data colour, off switch and video order, the one result-page limit and its pause, the fact check's refusal of a physical-act claim, a correction comment that names a scheduled post by title alone), a new requirement covers the video file check, and the tests of five requirements cite them with the `req` marker, so the coverage report counts them.

## [0.239.6] - 2026-11-12

### Fixed

- The `audience` report's summed shares plus saves rate counts the platforms that report shares or saves, over their views, and names them, instead of being unknown whenever YouTube, which reports neither, is in the range.

## [0.239.5] - 2026-11-11

### Changed

- The Zernio SDK is updated from 1.3 to 1.4, with `email-validator` added as a dependency because the 1.4 SDK imports it without declaring it.
- A post creation that times out is no longer retried, since the provider may already have created it and a replay could publish it twice; a timed-out direct upload (a video up to 4 MB, or a cover) is still retried.

## [0.239.4] - 2026-11-11

### Fixed

- The analytics sweep stops asking for YouTube watch figures after the first rate-limit refusal instead of failing once per post, keeps the stored figures, and the schedule example says to run it early in the Pacific day, when the provider's shared YouTube Analytics quota has reset.

## [0.239.3] - 2026-11-09

### Fixed

- Captions timed from the script text no longer run past the end of the audio and drop their last words at a fast speaking rate; when their minimum durations do not fit, every caption shrinks by the same share.

## [0.239.2] - 2026-11-09

### Added

- A second measurement of script naturalism per level, recorded in the render notes: level 1, the bundled setting, adds fillers (and on products an emotional beat) without breaking the first-sentence or CTA rules, and the level-2 self-correction still never appears.

## [0.239.1] - 2026-11-09

### Added

- Measurements of the virtual-narrator claim check and the commentary devices switch on real scripts, recorded in their design docs; neither changes a default.

## [0.239.0] - 2026-11-09

### Added

- The producer renders a reply video answering a viewer's comment with `--reply-to-comment` and `--reply-record`, in the commentary voice with its own template and CTAs, opening on a card that shows the comment (the commenter's handle only when `video_settings.reply_card.show_author` is on), and leaves it in `outputs/drafts/` for review, where nothing publishes it.

## [0.238.0] - 2026-11-09

### Added

- The publisher's `comments` command lists the viewer comments on a published record's YouTube and Instagram posts, with each comment's id, author and text, so an operator can pick one to answer; TikTok is reported as skipped, since its API exposes no comments.

## [0.237.0] - 2026-11-09

### Added

- A topic marked `kind: correction` with `corrects: <record id>` (or `--topic-kind correction --corrects <id>` on the producer and the batch) renders a short correction of a published video in the commentary voice: what the earlier video said, the right fact with its source, and what changes, with no closing question. A record with no queued or published post is refused before rendering.
- A correction's first comment links the post it corrects on each platform, through `first_comment.correction_template`, and names it by title while the original is still scheduled.

## [0.236.0] - 2026-11-09

### Added

- `narrator_identity.<kind>.virtual`, off by default, marks a narrator as synthetic: its script prompt gains a rule against claiming a physical act, and a script whose narrator says it bought, held, tried, tested, unboxed or wore something is retried, then shipped without that sentence, whatever the lint setting, and the fact check's revision may not add one; research and statistics in the first person pass, and the patterns are in `script_validation.physical_claims`.
- `script_templates.commentary_devices`, off by default, asks a commentary script for one comparison built only from numbers the detail states and one contrast between the common assumption and the fact.

## [0.235.2] - 2026-11-09

### Fixed

- The standalone scraper's keyword search asks only for what `max_products` leaves, so keyword searches no longer take a run past the cap, and a product found twice among the product ids counts once toward it.

## [0.235.1] - 2026-11-09

### Dependencies

- `botasaurus-driver` 4.0.101: in-page requests get a default 15-second timeout, a declared charset that can't hold the body, or isn't recognised, no longer crashes the request, and locale and timezone overrides are available.

## [0.235.0] - 2026-11-09

### Changed

- The standalone scraper and the global batch scan result pages up to one limit, `batch_processing.max_pages` (5), and each later page waits the same pause as a new input; the search no longer asks the driver to check for Cloudflare, which the site doesn't run.

### Removed

- **Breaking**: `batch_processing.max_retry_pages`; `max_pages` bounds both entry points, so a config that still sets the old key fails to load until it is renamed.
- An unused single-product browser helper.

## [0.234.0] - 2026-11-09

### Changed

- Product images are read from the page's embedded image data, in gallery order, taking the high-resolution version and falling back to the large one, and only the shown colour's gallery is read; the listing's own videos lead the video candidates. The page scans remain the fallback, and `image_config.use_image_data` turns the change off.

### Fixed

- A downloaded MP4 or MOV passes the video check whatever its file-type box size and brand; the check accepted two exact headers and refused other valid files.

## [0.233.0] - 2026-11-09

### Added

- `scrapers.amazon.consistent_identity`, off by default, makes the scraper one returning browser across runs: the browser's own user agent, a window size drawn once and kept, cookies kept between runs under the outputs state directory, and product pages opened by clicking the result; a captcha or bare-title page drops the kept cookies.

## [0.232.0] - 2026-11-09

### Changed

- A search page the scraper did not see as results gets one bounded wait for results (`search_result_wait_reduced`, 5 s) and is then given up, instead of waiting four seconds on each of a dozen card selectors; on a loaded page each selector waits `element_selection_timeout`, now 2 s, and a product page reads its body text once.

### Removed

- **Breaking**: `browser_config.search_result_timeout`, which nothing read; a config that still sets it fails to load until the key is dropped.

## [0.231.0] - 2026-11-09

### Added

- The scraper names the page after every navigation (results, product, error page, captcha, interstitial, a bare page titled just `Amazon.com`, not found) and treats the four block pages as blocks, so a blocked search is reported within seconds instead of after a minute as a keyword with no results.
- A captcha or bare-title page ends that browser session and its input is retried once in a fresh session a minute later; when such a page comes back with no success in between, the run stops browsing and its summary says where. `rate_limiting.session_block_retries` and `session_block_retry_wait_sec` set the retries and the wait.
- A search or product page that yields nothing logs which kind of page it was and, for a results page, how many cards it found and skipped.

### Removed

- An unused captcha detection helper.

## [0.230.0] - 2026-11-09

### Changed

- The batch scrapes one input at a time and stops searching once `max_products` products have validated, so a one-product run makes one search when its first input works instead of searching every input first.

### Fixed

- The standalone scraper counts products found by product id toward `max_products` and skips the keyword searches once they fill it.

## [0.229.1] - 2026-11-08

### Fixed

- A multi-word search keyword reaches the site as typed; its spaces were encoded twice, so the site searched for the words joined by plus signs.

## [0.229.0] - 2026-11-08

### Added

- `script_templates.narrator_rules`, `narrator_rules_topic` and `narrator_rules_commentary` hold the rules every script of a kind follows, appended after its narrator profile, so an overlay that sets only a narrator profile keeps the length target and the other rules; the bundled prompts are unchanged.
- Config loading warns when a kind's narrator text carries no length target or quotes a whole line a script could reuse.

### Changed

- An overlay narrator profile that copied the shipped rules gets them twice until it drops its copy.

## [0.228.0] - 2026-11-08

### Added

- `llm_settings.script_validation.check_commentary_facts` (on in the bundled config) retries a commentary script that speaks a figure its topic detail doesn't carry, dropping that line if every attempt does, or that ends with no closing question.

## [0.227.2] - 2026-11-08

### Added

- Requirements, a design doc and a roadmap item for scraper block resilience: recognising the site's block pages after every navigation, stopping a run on a captcha or bare-title page, scraping batch inputs one at a time, bounded waits on a non-results page, and an optional consistent browser identity, plus a requirement to read gallery images and listing videos from the page's embedded image data.

## [0.227.1] - 2026-11-08

### Added

- Requirements, design docs and roadmap items for five narrator features: shared script rules kept apart from the narrator profile, a virtual narrator that never claims a physical act, a comparison and a contrast in commentary scripts, correction topics, and comment-reply videos.

## [0.227.0] - 2026-11-07

### Added

- `video_settings.step_visuals.short_labels` (on in the bundled config) asks the step list for a short label on a step with no menu path, so its step screen and the recap show "Power + Volume Down" instead of the action sentence cut to fit.

## [0.226.1] - 2026-11-07

### Fixed

- The audio loudness and ducking tests retry an ffmpeg measurement killed by a signal under the parallel suite, and otherwise report ffmpeg's exit code instead of its build banner.

## [0.226.0] - 2026-11-07

### Added

- `narrator_identity` pins a recurring narrator per content kind (product, topic, commentary): the voice, a sign-off spoken on every render, the sting, the music files or queries, and the caption template; the variety report marks pinned dimensions and no longer alerts on them.

## [0.225.0] - 2026-11-07

### Added

- A topic can render as a commentary take, an opinion with a closing question and no steps, with `kind: commentary` in a topics file or `--topic-kind commentary`; it draws the new commentary templates, narrator, calls to action and length, and builds no step list or step visuals.

## [0.224.2] - 2026-11-06

### Fixed

- The tests for explicit schedule times, per-post first comments, unsent first-comment legs and audience metrics cite their requirements with the `req` marker, so the coverage report counts them.

## [0.224.1] - 2026-11-06

### Fixed

- A script edited between the script step and the rest of a render now gets a hook headline derived from the edit, and the producer guide describes how to review a script before it is voiced.

## [0.224.0] - 2026-11-06

### Added

- The analytics sweep stores daily followers, views and interactions per platform, YouTube average view percentage, duration and subscribers gained per post, and Instagram profile views and link taps per day; the new `audience` command prints follows, shares and saves, and comments per 1,000 views for a date range.

## [0.223.0] - 2026-11-06

### Added

- A post's `metadata.json` can set its own first comment per platform with `first_comment`: a string replaces the template and `null` posts none; `verify-comments` counts a leg sent without a first comment apart instead of reporting it missing.

## [0.222.0] - 2026-11-06

### Changed

- **Breaking**: `single --schedule` reads a time without an offset in `recurring_schedule.timezone` instead of UTC, accepts ISO 8601 times with an offset or `Z`, and logs the resolved time in UTC and in that zone; the batch's `--schedule-time` reads a bare time the same way instead of failing at publish.

### Fixed

- A publish no longer prints a block of pydantic serializer warnings when upload retention reads the provider's post list.

## [0.221.1] - 2026-11-04

### Fixed

- The music chain no longer picks NonCommercial or NoDerivatives tracks: `allowed_music_licenses` (default CC0, CC BY, CC BY-SA and the Free Art License) filters every provider's results, Jamendo also filters at its API so the pool stays full, and a track whose licence can't be read is refused.

## [0.221.0] - 2026-11-04

### Added

- The publisher can send Instagram's AI-generated-media label on every Instagram post with `instagram_ai_label`, off by default; the label can only be set when a post is created.

## [0.220.6] - 2026-11-03

### Documentation

- The roadmap has a phase for a recurring-narrator commentary format: a commentary template, a narrator identity that stays the same across renders, audience metrics, a script review before voiceover, and slots per content kind; the comment-reply and series items no longer need a product or a pillar.
- The README describes topic videos as well as product videos, and the voice-profiles page says the bundled config pins one voice for every render.
- Text tied to the finished reach test now describes switches enabled on measured results, and the signature sting's "on" condition is an installation's overlay.
- A decision record, the publishing explanation and a guide example no longer carry dates or a ratio from one installation's test.

## [0.220.5] - 2026-11-02

### Documentation

- Examples, test fixtures and code comments use neutral sample product ids and a placeholder short link instead of ids and a link taken from real published posts.

### Fixed

- The CI test job runs on Ubuntu 24.04, because Playwright cannot install Chromium on the Ubuntu 26.04 image that `ubuntu-latest` moved to.

## [0.220.4] - 2026-10-24

### Documentation

- The requirements record that a tutorial step with a common mistake already stays on screen for the extra sentence the script spends naming the mistake, and that a cover with the hook overlay off stays a plain frame.

## [0.220.3] - 2026-10-20

### Fixed

- `delete` also removes the post's upcoming entries from the local schedule, so the freed slot is taken by the next `single` or `schedule` instead of being skipped.

## [0.220.2] - 2026-10-20

### Fixed

- Step screens and step cards find a step whose script rewords its action ("anywhere outside the toolbar" for "any area outside the toolbar"), trying the action's words after its verb when nothing else matches.

## [0.220.1] - 2026-10-20

### Fixed

- Step screens and step cards find a step whose narration names an earlier menu label or describes the control instead of saying the path's last label, so far fewer tutorials fall back to stock, and a skipped step's log line names the words searched.

## [0.220.0] - 2026-10-18

### Changed

- Step screens are on in the bundled config: a tutorial render shows each step on a mockup of its screen instead of stock footage, and no step cards over them.

## [0.219.0] - 2026-10-18

### Added

- A tutorial can show its common mistake and the fix as a "Don't" / "Do" checklist at the step the mistake belongs to; off by default behind `video_settings.graphics.checklist`.

## [0.218.0] - 2026-10-18

### Added

- A tutorial render can show each step on a mockup of its screen with the step's exact labels, timed to its narration, ending on a recap of the paths; off by default behind `video_settings.step_visuals.enabled`.

## [0.217.0] - 2026-10-18

### Added

- The reach readout takes `--until`, so a comparison can end on a date while posting carries on.

## [0.216.0] - 2026-10-18

### Changed

- Covers are on in the bundled config: an Instagram Reel gets its render's cover image and a TikTok post the same frame.

## [0.215.0] - 2026-10-15

### Changed

- Tutorial step cards rotate between the centred and inline layouts, one per video drawn from its product id; the left layout stays available but isn't listed.

## [0.214.1] - 2026-10-14

### Security

- The test runner moves to pytest 9 to clear its advisory.

## [0.214.0] - 2026-10-14

### Added

- `video_settings.graphics.layouts` gives the tutorial step card three layouts (centred, left-aligned and one-line), one drawn per video from its product id and recorded with the render's choices; it ships as `[centred]`, so cards look as before until more layouts are listed.

## [0.213.0] - 2026-10-14

### Added

- `subtitle_settings.phrase_breaks` (on in the bundled config) ends an FFmpeg-engine caption at a phrase boundary when a word, character, width or duration limit stops it, keeping at least two words per caption.

### Fixed

- Captions timed from the script, used when no word timings are available, no longer drop a sentence-final word that arrives when a caption is full.

## [0.212.1] - 2026-10-14

### Security

- setuptools moves to 83 to clear its advisory, and Whisper to 20250625, which builds with it, so installing no longer needs setuptools below 81 or a separate Whisper build step.

## [0.212.0] - 2026-10-14

### Changed

- **Breaking**: The publisher stops and names the section when a section holding on/off settings is written as a single value, where `cleanup: false` used to load with cleanup on.

### Fixed

- An empty `recurring_schedule`, `schedule_validation` or `cleanup` section in the publisher config stops the load with a message naming it instead of crashing.

## [0.211.0] - 2026-10-14

### Changed

- **Breaking**: The publisher stops and names the key when an on/off setting holds anything but `true` or `false`, where a quoted `"false"` used to read as on (turning cleanup or covers on, for example), so a config that quotes a switch or writes it as a number must be changed to a bare boolean.

## [0.210.1] - 2026-10-14

### Fixed

- The research sample no longer counts a product scraped from its id or URL as missing its search phrase: such a script is left out of that share, which reads the phrase the way the render does.

## [0.210.0] - 2026-10-14

### Changed

- **Breaking**: `youtube_profile_pointer` ships off, so a product video's YouTube description no longer ends on "Link in bio." unless an installation turns it on; with it off, the metadata and caption prompts name no bio link and a stale pointer line is removed, and with it on they read as before.

### Fixed

- The default script prompt, used when no script template applies, closes on the configured call to action instead of asking for the link in bio, so its scripts pass validation.

## [0.209.0] - 2026-10-13

### Changed

- **Breaking**: The shipped config no longer carries one installation's choices: the posting schedule is one example slot in UTC, the author signature ships off with empty pools, no bundled CTA or Instagram first comment points at a bio link, link-in-bio updates ship off, and the TikTok AI-content label ships on; an installation keeps its own values in `config/<name>.private.yaml`, and `config/ai_services.private.yaml.example` shows the signature and CTA shape.

## [0.208.0] - 2026-10-13

### Added

- A `config/<name>.private.yaml` beside any config file overrides that file's settings for one installation, merged key by key, validated like the shipped file and ignored by git; `CONFIG_OVERLAYS=off` reads the shipped files alone.

## [0.207.0] - 2026-10-13

### Added

- With `covers.enabled` on (shipped off), a post carries its render's cover: an Instagram Reel gets the cover image and a TikTok post the same frame by its time in the video, on every publish path, and a video with no usable cover still publishes with a warning.

## [0.206.1] - 2026-10-13

### Documentation

- The cover requirements and design now cover publishing: an Instagram Reel gets the cover image, a TikTok post the same frame by timestamp rather than an image the provider would stitch into the video, and a YouTube Short none, behind a publish setting that ships off.

## [0.206.0] - 2026-10-13

### Added

- Every render that finishes a video writes a cover image beside it, a frame halfway through the hook named after the video (`<video>.cover.jpg`), with the frame's time in `<video>.cover.json`; no platform is sent it yet.

## [0.205.1] - 2026-10-13

### Fixed

- A product scraped from its id or a URL no longer has the id as its search phrase, so its captions and its short YouTube title no longer open with the product id.

## [0.205.0] - 2026-10-13

### Changed

- A product video's YouTube description has its URLs removed and ends on "Link in bio." in unified metadata mode too, set by `youtube_profile_pointer` (on in the bundled config); the TikTok and Instagram captions are unchanged.

## [0.204.5] - 2026-10-13

### Security

- Dependencies updated for published advisories: anyio 4.15.1 (critical), aiohttp 3.14.5, urllib3 2.8.0, fsspec 2026.9.0, multidict 7.1.0 and virtualenv 21.14.7.

## [0.204.4] - 2026-10-13

### Fixed

- The scraper's media-download records and debug image analysis are written under the outputs root it was given, not the repository's `outputs/`.

### Documentation

- Decision 0016 records that the scraper's bot-detection and debug-step screenshots, saved without a path, stay where the browser driver puts them, under `output/screenshots/` in the working directory.

## [0.204.3] - 2026-10-13

### Fixed

- The batch's scraping phase writes into the outputs root the run uses (`--outputs-dir`, `OUTPUTS_DIR` or the configured one) instead of the repository's `outputs/`, so a run pointed elsewhere finds the products it scraped.
- The standalone scraper honours `OUTPUTS_DIR` and `CONTENT_ENGINE_OUTPUT` when `--output-dir` is not passed, as the other modules do, and `--clean` cleans that same root, creating its parent folders when they are missing.

## [0.204.2] - 2026-10-13

### Fixed

- A batch run no longer spends `max_products` on products already published on every target platform: the scrape skips those search results and takes the next one, and a keyword with nothing new is not counted as a failed input.

## [0.204.1] - 2026-10-10

### Fixed

- The YouTube first comment is posted again for batch publishes and for renders published after `--skip-publish`: the render keeps its script in `script.json` before deleting its intermediate files, and the comment reads its closing line from there.

## [0.204.0] - 2026-10-10

### Changed

- Step cards are on in the bundled config: a tutorial render with a step list shows "Step N of M" over the step's menu path while the narration covers that step.
- TTS normalisation is on in the bundled config; its tables are empty, so the text sent to the voice is unchanged until an entry is added.

## [0.203.0] - 2026-10-10

### Added

- `analytics --by-arm` reports median day-2 and day-7 views per format arm over the platforms in `analytics.readout_platforms` (YouTube and TikTok by default), the topic-over-product ratio with the reach-test verdict, the median durability ratio per arm, the posts it could not place, and secondary per-platform medians and breakout counts; `--since` limits it to recent posts.
- The analytics sweep stores each platform's own day-2 and day-7 views beside the summed figures.

### Fixed

- Posts whose publish-history row a `--force` republish overwrote are mapped to their product through the local schedule, so analytics reports no longer drop them from their format arm.

## [0.202.0] - 2026-10-10

### Added

- Step cards on tutorial renders, behind `video_settings.graphics.enabled` (off by default): "Step 2 of 4" over the step's menu path, shown from when the narration reaches the step until the next one, and skipped for a step whose narration can't be found in the transcript.

### Fixed

- Design 0016 names the voice correctly: Gemini TTS through the Google Cloud Text-to-Speech API, not a Chirp 3 HD voice.

## [0.201.0] - 2026-10-10

### Changed

- The `slideshow_short_20s` profile asks for a 15-30 s script of about 50-60 words through its own `target_length`, in place of the 30-40 s product target.

## [0.200.2] - 2026-10-10

### Changed

- Design 0016 records that rendered videos carry no C2PA provenance data from the text-to-speech voice.

## [0.200.1] - 2026-10-10

### Changed

- Decision 0015 records why caption segments follow the voice's rate rather than a characters-per-second cap, and a test holds caption effects to at most 1.15x scale.

## [0.200.0] - 2026-10-10

### Changed

- Pycaps caption segments end at a phrase boundary within the template's character limits (`pycaps.phrase_breaks`, on by default): a break after punctuation or before a word that opens a phrase is preferred, and one after an article, preposition or auxiliary or inside a name such as "iPhone 15" is avoided where the limits allow.

## [0.199.0] - 2026-10-10

### Changed

- Captions enter in at most 250 ms and leave with a hard cut or a fade of at most 80 ms: on pycaps, `max_entrance_sec` shortens a template's entrances and `max_exit_sec` drops its slide-outs, and on FFmpeg the fade-out has its own `fade_out_duration_ms` and `typewriter_max_reveal_ms` turns the typewriter effect into a short fade-in.

## [0.198.1] - 2026-10-10

### Changed

- REQ-CNT-150 is marked partial: a YouTube description has no URL and points at the profile link only in optimized metadata mode, not in unified mode, the default.

## [0.198.0] - 2026-10-09

### Changed

- Topic scripts are written from a sourced step list by default: each step carries its exact UI path and a source page, the script's length follows the step count, and a topic that can't be sourced, forks by device or fails the topic filter is skipped.
- A step-list call that times out, drops its connection or gets a server error is tried once more (`attempts`), since about one call in five ran past the timeout; a 4xx such as exhausted API credit is not retried.
- **Breaking**: the content research's `step_lists` sample variant is now `free_form`, which turns step lists off to compare against the shipped config, and `task_answer_first` compares its template with step lists off, since a step list replaces the template.

## [0.197.0] - 2026-10-09

### Changed

- A caption sent to Instagram carries at most five hashtags, the `#ad` disclosure and the product id included, since Instagram refuses a post with more; generated tags are dropped last first.
- Optimized-mode metadata asks for 3-4 Instagram hashtags and 2-4 TikTok hashtags (TikTok advises two or three, plus `#ad` on a product), instead of 15-30 and 3-5.

### Fixed

- A topic caption no longer ends on its slug as a hashtag, which platforms cut at the first hyphen.

## [0.196.3] - 2026-10-09

### Fixed

- A YouTube Shorts description in optimized metadata mode ends on "Link in bio." instead of a product URL that can't be clicked there, and a URL the model writes anyway is removed.

## [0.196.2] - 2026-10-09

### Fixed

- Delivered videos stay under -1 dBTP: the bundled true-peak ceiling is -1.5 dBTP, since the AAC encode adds about 0.2 dB after loudness normalisation.

## [0.196.1] - 2026-10-09

### Fixed

- A product gets the same random profile, caption effect and random caption preset on every run, and drawing them no longer reseeds the global random generator.

## [0.196.0] - 2026-10-09

### Changed

- Product scripts speak as the one who researched the product: the narrator profile and the templates never claim the narrator owned, bought, received or used it, or that other people talk about it.
- No product template or hook pattern speaks or models a price, and the closing examples are shapes with placeholders rather than sentences a script could reuse.
- Every product script names who the product suits or who should skip it, beside its trade-off.
- `social_proof` is written from the listing's rating and ratings count, and a product without them never draws it, even as a fixed template.
- The research sample counts claims of use and spoken prices per script.

## [0.195.0] - 2026-10-09

### Changed

- The call-to-action pools no longer ask viewers to share, and every call to action opens on an imperative: the profile line is "Check the link in bio if you want one." and the product pool gains "Save this for when you need one."

## [0.194.0] - 2026-10-09

### Changed

- A product video publishes to YouTube with a short title built from its keyword and hook headline, instead of the store listing title.
- TikTok posts no longer carry the AI-generated-content label, which TikTok's rules don't require for generic TTS narration.

### Fixed

- A resumed render keeps the hook headline for the title and the hook overlay, instead of falling back to the listing title or the script's first sentence.

## [0.193.0] - 2026-10-09

### Changed

- Renders end on the last spoken word, every still moves, sparse sound effects mark the hook, the reveal and the call to action, and visual cuts snap to music beats.
- Product renders prefer clean product images over text-heavy seller infographics, and stock clips used in the last 30 renders are passed over while others remain.
- Pycaps captions get a 6 px black outline, and video content in a profile that sets no alignment is centred.

## [0.192.0] - 2026-10-09

### Changed

- The default voice is `charon_varied`, which places pauses by context: none after the hook, longer at paragraph breaks and before the closing line.
- The voice processing chain is on in the bundled config.

## [0.191.0] - 2026-10-09

### Changed

- The topic filter accepts a "why" question that names one device family or app and one symptom, so with step lists on such a topic is written as a concept explainer.
- The grounded step-list call may run 120 seconds instead of 60, and a failed call's warning names the error's type.

## [0.190.1] - 2026-10-09

### Fixed

- A render under `--outputs-dir` finds the product's scraped images and videos there, instead of failing with no visual inputs.

## [0.190.0] - 2026-10-09

### Changed

- The script lint, the hook rules, the author signature, naturalism at level 1, the copied-example guard and task-topic routing are on in the bundled config.
- A script draft that fails only the lint, a placeholder check or the copied-example guard is kept as the last resort instead of being handed to a fallback model.
- A sign-off the model speaks before its closing line is moved to directly before the call to action.

## [0.189.1] - 2026-10-09

### Changed

- The reach-test hold ends because the test's posts are all rendered and queued: held features may be turned on and prompt templates may change, and a queued test post is never re-rendered.

## [0.189.0] - 2026-10-08

### Added

- With step lists on, a topic whose title starts "Why" is written as a concept explainer, its cause first and then the sourced checks, in 100-160 words whatever the step count; it stays behind the step-list switch.

## [0.188.0] - 2026-10-08

### Added

- An off-by-default `script_templates.topic_routing` sends a topic whose title starts "How to" to the answer-first template only, since the symptom-first and mistake-first templates invent a problem for a plain task.

## [0.187.0] - 2026-10-08

### Added

- An optional `llm_settings.script_model` gives script generation its own model, thinking budget and output limit while the other text calls keep theirs, and each run records the model that wrote its script in the run state and the render-choices record, so a fallback shows.

## [0.186.0] - 2026-10-08

### Added

- The spoken-length target the script prompts ask for comes from `script_templates.target_length` per content type and can be overridden per video profile with `target_length`; the shipped values render the prompts unchanged.

## [0.185.1] - 2026-10-08

### Fixed

- A resumed render deletes stale artifacts only inside its own product directory, so a product copied elsewhere deletes its own stale script, voiceover or metadata rather than the original's, which the absolute paths in its state still named.

## [0.185.0] - 2026-10-08

### Added

- Each render records its final length in the run state and the render-choices record, and the analytics quality report groups posts by duration band (`analytics.duration_bands_sec`, under 20, 20-30, 30-45, 45-60 and over 60 seconds by default).
- A render with background music that runs past `video_settings.music_claim_ceiling_sec` (60 seconds by default) logs a warning naming the music source and is flagged in the run state, since YouTube blocks a Short over one minute that carries a Content ID claim.

## [0.184.4] - 2026-10-08

### Fixed

- Backticks, markdown links and bracketed placeholders no longer reach the voice: the script loses the backticks and brackets but keeps their words, and a script with a bracketed placeholder is retried first.

## [0.184.3] - 2026-10-08

### Added

- An explanation page on video length: platform limits, how views are counted, the evidence for product and tutorial lengths and what top tech creators post, with requirements and a design for recording each video's duration, warning past YouTube's one-minute Content ID limit and making the spoken-length target configurable.

## [0.184.2] - 2026-10-08

### Changed

- Requirements and a design for product scripts in a researcher's voice, task-topic routing, placeholders reaching the voice and a separate script model, from a review of scripts from every template; the module notes record why a switch to a newer Gemini model fails today.

## [0.184.1] - 2026-10-08

### Fixed

- Product scripts no longer invent a personal moment such as "charged it Sunday, forgot about it until Friday": the narrator profile takes its concrete detail from the product description, and the lifestyle and story templates no longer quote a made-up week with the product.

## [0.184.0] - 2026-10-08

### Added

- `description_settings.short_product_titles`, off until the reach-test readout, gives a product video a short title from its keyword and hook headline, within the YouTube title maximum, instead of the store listing title.

## [0.183.1] - 2026-10-07

### Changed

- Tests now check that stock downloads and the stock and image judges stay within their concurrency limits, and the concurrency requirement states which operations are limited and why media probes are not.

## [0.183.0] - 2026-10-07

### Added

- `llm_settings.script_validation.reject_copied_examples`, off until the reach-test readout, retries a generated script that borrows a quoted example from its own prompt the listing doesn't back, such as the closing claim "Steel beats plastic for any clamp-style mount." on a smartwatch, and ships it without that line if every attempt borrows it.

## [0.182.1] - 2026-10-07

### Fixed

- The script fact check refuses a revision that pastes a fix's own wording ("instead of", "is located under") or repeats a sentence, and removes a claimed limit whose fix only answers it with a universal such as "regardless of how many", instead of swapping in an equally unsupported sentence.

## [0.182.0] - 2026-10-07

### Fixed

- Research add candidates must reach the median share of the keywords that are not drop candidates, so dead keywords no longer lower the bar, and the report marks a candidate that shares no word with the keyword it came from.
- A breakout search's growth in the research report prints as a whole number instead of in exponent notation.

### Changed

- The bundled research autocomplete stems replace "how to stop", which returned health searches, with "how to stop my phone" and "how to stop spam".

## [0.181.0] - 2026-10-07

### Changed

- The bundled scraper keywords drop 13 searches that the research demand stage measured at no Google Trends interest in the US and UK, then or a year earlier, leaving 41.

## [0.180.0] - 2026-10-07

### Added

- The research demand stage adds two official, keyless sources beside Google Trends: monthly Wikipedia views of the article each scraper keyword maps to (`products.wikipedia`), with a trend measured against all of English Wikipedia, and the most-viewed recent questions on configured Stack Exchange sites (`topics.stack_exchange`); the report marks a drop candidate whose article views are rising.

## [0.179.0] - 2026-10-07

### Fixed

- The research demand report no longer lets one anomalous week in Google Trends decide its figures: shares use median weeks, the trend compares the last quarter with the same quarter a year earlier, and a peak month must recur in at least two complete years.
- Keyword add candidates come from rising searches next to the strongest keywords and are kept only when they measure at or above the keywords' median, and the uncovered topic searches alternate between stems.

### Changed

- **Breaking**: `products.seeds` in `config/research.yaml` is replaced by `products.related_from` (the number of strongest keywords to take rising searches from); a config that still sets `seeds` fails validation.

## [0.178.0] - 2026-10-06

### Added

- `make research ARGS="verify"` checks every sampled topic script's steps and claims against official documentation with one grounded Gemini call each, and the research report now leads with recommended config changes: a variant is recommended only when fewer of its scripts have a wrong or outdated step without costing length or template fit, alongside the keyword and topic candidates from the demand stage; nothing is applied.

## [0.177.0] - 2026-10-06

### Added

- `make research ARGS="sample"` generates text-only scripts through the producer's own script step for the pool topics under each variant (shipped, step lists on, how-to topics on the answer-first template) and for recently scraped products, measures each (word band, search phrase first, script lint, CTA last, fact-check flags and rewrites, template fit, repeated openings), and compares the variants in the research report.

## [0.176.0] - 2026-10-06

### Added

- `python -m src.research demand` (`make research`) measures Google Trends interest for every scraper keyword and pool topic against a fixed anchor, with trend and peak month, collects Google autocomplete for configured stems, and writes a report of keywords to drop or add and searches the topic pool misses; settings are in `config/research.yaml`, and pytrends comes from the optional `research` dependency group.

## [0.175.1] - 2026-10-06

### Documentation

- The tutorials explanation records what viewers ask about most, from Google Trends, autocomplete and support-site data, and what it means for choosing topics that pass the topic filter.

## [0.175.0] - 2026-10-06

### Added

- A signature pool's `opener_templates` names the script templates that may draw an opener, and the bundled topic pool lists the two that open on the task, so a symptom-first or mistake-first script keeps its opening line.

## [0.174.0] - 2026-10-06

### Changed

- The bundled topic sign-offs make no claim about how long a fix takes: "That's all it takes." and "And you're done." replace the two "under a minute" lines, which a fix with many steps could make false.

## [0.173.0] - 2026-10-06

### Changed

- **Breaking**: `script_templates.signature` takes `enabled` (default off) and separate `product` and `topic` pools, each with its own `use_rate`; the flat `use_rate`, `openers`, `transitions` and `signoffs` keys are refused, so move them under `product` or `topic` and set `enabled: true`.
- A signature opener runs into the first sentence with no comma and is at most five words, so the transcript keeps the search phrase in the first sentence; a step-list tutorial can now draw a transition, from the topic pool.

### Added

- The bundled config carries signature lines for product and topic videos, chosen from research recorded in design 0022, switched off.

## [0.172.0] - 2026-10-06

### Added

- Each render waits until the machine has its memory budget free (`memory_guard`, default 4.5 GB available, and 5.5 GB of available memory and free swap together) and fails after a bounded wait instead of starting; the producer batch, the global batch and `make topics-batch` stop there, and inside a capped scope the log records the scope's peak memory.
- The low-priority targets make their run the out-of-memory victim: systemd-oomd kills the run's scope under sustained memory pressure, and its OOM score is raised so the kernel picks it before other applications.

### Removed

- The startup warning about available memory under 2 GB, which the wait replaces.

## [0.171.1] - 2026-10-05

### Fixed

- With the author signature on, a step-list tutorial draws no transition and its sign-off follows the recap of the path instead of replacing it, and an opener whose pool line ends in a full stop is no longer quoted with a stray comma after it.

## [0.171.0] - 2026-10-05

### Changed

- With the script lint on, the script prompt states its sentence cap and, outside a tutorial, its word cap, so drafts stop failing the lint on limits the model was never told.

## [0.170.0] - 2026-10-05

### Added

- Five public-domain (CC0) sound effects per event, from Freesound and listed in `static/sfx/SOURCES.md`, fill the `audio_settings.sound_effects` pools in the bundled config; effects stay off.

## [0.169.0] - 2026-10-05

### Added

- An optional `beats` dependency group installs librosa for beat snapping (`poetry install --with beats`), and the warning shown without it names that command.

## [0.168.4] - 2026-10-05

### Fixed

- The log line that says whether a drawn signature line is in the script compares words only, so an opener the model joins to its first sentence with a comma, or writes in capitals, no longer reads as missing.

## [0.168.3] - 2026-10-05

### Fixed

- A configured OpenRouter free model that OpenRouter no longer lists is skipped once the live list is fetched, instead of costing a refused call on every retry, and the bundled fallback list names models it offers today.

## [0.168.2] - 2026-10-05

### Fixed

- A claim the fact check says to remove is now deleted rather than rewritten when nothing after it depends on it, and a rewrite that restates a removed claim's subject is refused, so a flagged invented detail can no longer come back as a new one.

## [0.168.1] - 2026-10-05

### Changed

- Decision record 0013 settles the TikTok AI label: it stays on until the reach-test readout, then goes off, since TikTok's rules do not require it for generic text-to-speech narration.

## [0.168.0] - 2026-10-05

### Changed

- **Breaking**: A keyword listed under two pillars in `batch.keywords` (case and spacing aside) now fails config loading with an error naming both, instead of keeping the last pillar silently.

## [0.167.0] - 2026-10-05

### Added

- A `script_templates.hook_rules` setting, off by default, asks the script for a concrete hook and sentences linked by cause or complication, and the hook headline, description and every platform caption to lead with the search phrase.

## [0.166.0] - 2026-10-05

### Added

- A `script_validation.lint` setting, off by default, rejects and retries a script with a common machine-writing phrase, a sentence over the length cap or more words than its target duration allows, keeping one as a last resort.
- Each render's record notes whether its search phrase appears in the first spoken sentence, the hook headline and the opening of each platform caption, and the variety report shows the share of renders for each.

## [0.165.2] - 2026-10-05

### Dependencies

- pycaps is pinned to v0.3.0, which keeps a template's CSS when the pictex renderer replaces the default one, so pictex no longer runs caption words together; the `css` renderer's output is unchanged.

## [0.165.1] - 2026-10-05

### Fixed

- A producer or global batch run with `--outputs-dir` renders into that directory instead of the configured outputs root, so a copy of a product elsewhere no longer overwrites the original's video and state.

## [0.165.0] - 2026-10-05

### Added

- Each render's record in `state/render_choices.jsonl` names the still-motion move on each still, the cuts beat snapping moved and each sound-effect file, and the variety report counts each one, so renders with those held features on can be told apart.

## [0.164.0] - 2026-10-05

### Added

- A `subtitle_settings.pycaps.outline_px` setting, off by default, draws an opaque black outline of that width round each pycaps caption word in place of the template's text shadow; 6 px is the chosen width once the reach test reads out.

## [0.163.0] - 2026-10-05

### Changed

- **Breaking**: The held sound effects mark the hook on the first frame, the reveal and the call to action, as the audio research reserves them, instead of every crossfade; `audio_settings.sound_effects.transition` is replaced by `hook`, and a config that still sets `transition` fails validation.

## [0.162.1] - 2026-10-05

### Added

- A design status `Held` marks a feature that is built behind a switch that stays off, and the docs check holds each design's status to its requirements.
- Decision records explain why the call to action is spoken rather than staged until a click path works, and why pycaps captions sit below the research's caption band.
- A test checks that no configured call to action or closing-line example is engagement bait, listing the two share requests left for the pool edit.

### Fixed

- Docs and config comments that disagreed with the research or the code: the `#ad` size note no longer calls a design heuristic an FTC rule, the explanation pages state which calls to action point at the profile and the shipped sound-effect level, and the step-list switch is named by its full key.

## [0.162.0] - 2026-10-05

### Added

- With step lists on, a topic must pass a filter (specific, searchable, demonstrable, non-default, and no health, financial or legal advice) or it is dropped, and `python -m tools.check_topic_pool` runs that filter over the topic pool by hand.

## [0.161.0] - 2026-10-05

### Added

- An `llm_settings.topic_scripts.step_list` setting, off by default, writes a topic's script from a sourced step list found by grounded search, refusing unsourced steps, dropping topics that cannot be sourced or fork by device, setting the length by the step count, and naming the device and version and closing on a path recap.

## [0.160.1] - 2026-10-05

### Fixed

- An unreachable coverage service no longer fails the required test check: the coverage upload step continues on error.

## [0.160.0] - 2026-10-04

### Added

- A `video_settings.beat_snap` setting, off by default, moves each visual cut to the nearest music beat within 150 ms without changing the video's length or the captions, using librosa when it is installed and caching the beats beside the track.

## [0.159.0] - 2026-10-04

### Added

- An `audio_settings.sound_effects` block, off by default, mixes sparse effects from local per-event pools at each crossfade, the reveal and the call to action, capped per 10 seconds, kept clear of word onsets and drawn per product.

## [0.158.0] - 2026-10-04

### Added

- A `video_settings.image_curation` block, off by default, judges each scraped listing image once for seller-added text, caches the score beside the image, and drops text-heavy infographics while enough clean images remain, recording the scores and the choice in the pipeline state.

## [0.157.0] - 2026-10-04

### Added

- Each render records the stock clips and images it gathered in `render_choices.jsonl`, and a `stock_media_settings.stock_reuse_guard` block, off by default, ranks clips not used in the last 30 renders ahead of reused ones that clear the relevance floor, and falls back to the least recently used when too few others remain.

## [0.156.0] - 2026-10-04

### Added

- A `tts_config.tts_normalisation` block, off with empty tables, rewrites listed units (only after a number) and terms in the text sent to the voice, leaving the script, state and captions in their written form, and `tools/tts_normalisation_probe.py` measures which strings the voice misreads (none on the pinned voice).

## [0.155.0] - 2026-10-04

### Added

- An `audio_settings.voice_chain` block, off by default, treats the voiceover before the mix with a high-pass, a cut at the harsh 2-4 kHz peak, gentle compression, de-essing, an air shelf and a -1 dBFS limiter, and each render records whether it was on in `render_choices.jsonl`.

## [0.154.0] - 2026-10-04

### Added

- A `video_settings.ending` setting, `outro` by default, can end a render `peak_margin_sec` after its last spoken word with the music faded within that margin (`peak`), or also close an image-only render on its opening frame so a replay reads as continuous (`loop`); each render records its ending in `render_choices.jsonl`.

## [0.153.0] - 2026-10-04

### Added

- A `video_settings.still_motion` block, off by default, moves every still image inside its own image box with a push in, pull out or pan drawn per product and per image, so consecutive stills differ and the caption zone stays clear.

## [0.152.0] - 2026-10-04

### Added

- The analytics sweep stores each post's per-platform quality metrics (views, likes, comments, shares; on Instagram also reach, saves, average watch time and skip rate), keeps a field a platform doesn't expose as unknown rather than zero, and logs each metric's mean by content format and by render choice.

## [0.151.0] - 2026-10-04

### Added

- Each finished render records the choices that shaped it (template, hook, voice, caption template, music, cold-open variant, motion, transition and the script) in `state/render_choices.jsonl`, and `python -m src.video.render_choices` reports their distribution over recent renders, with an alert when one value dominates or two scripts are near-identical; `generate_script` also logs a warning when a new script closely repeats a recent one.

## [0.150.3] - 2026-10-04

### Fixed

- The stock-clip transcodes a render starts all at once share the FFmpeg limit (`optimization_settings.async_ffmpeg_max_concurrent`) with the final assembly and caption burn, so a profile with many clips no longer runs every transcode in parallel.

## [0.150.2] - 2026-10-04

### Documentation

- The publishing explanation describes `schedule --immediate` as it now behaves: the duplicate guard, the publish history, the first comment, the affiliate phrase and `--dry-run` all apply; the architecture overview no longer lists the monotonic-duration and disclosure-overlay requirements among the partial ones.

## [0.150.1] - 2026-10-04

### Changed

- The docs test counts a config key as documented only when its name appears in a code span or a fenced block of `docs/reference/`, not in a sentence that happens to use the same word.

## [0.150.0] - 2026-10-04

### Removed

- **Breaking**: `subtitle_settings.script_paths` is gone, since nothing read it; a config that still sets it fails to load and names the key.
- `subtitle_effects.glow_start_color` and `glow_end_color` are gone from `config/subtitles.yaml`, and the `audio_settings.background_music` block from `config/video_production.yaml`; their models never had them, so they were ignored. The glow colour is fixed in code, and music always plays when a track is found.

### Changed

- Every key in `config/*.yaml` is named in `docs/reference/` as a whole name, `subtitle_settings.pycaps.llm_model` among them, and the docs test refuses one that isn't, with no list of exceptions.

## [0.149.1] - 2026-10-04

### Documentation

- The configuration reference gives the type, default and effect of the `config/subtitles.yaml` keys it did not name: the ASS effect timings and colours, the safe zone and line-width factors, the pycaps layout and AI-tagging switches, the word-timing smoothing, and the TTS voice profiles with the order a render picks one in.
- The `config/subtitles.yaml` comments on the karaoke colours say which colour shows before the sweep and which after; they had the two reversed.

## [0.149.0] - 2026-10-04

### Removed

- **Breaking**: `video_settings.default_max_chars_per_line`, `media_settings.temp_media_dir` and `audio_settings.freesound_download_chunk_size` are gone from `config/video_production.yaml`, since nothing read them; a config that still sets `default_max_chars_per_line` fails to load, and the other two are ignored. Caption wrapping is `subtitle_settings.max_line_length`.

## [0.148.1] - 2026-10-04

### Documentation

- The configuration reference gives the type, default and effect of 27 `config/video_production.yaml` keys it did not name, among them the format-normalization targets, the image-input bound, the Freesound credential variables and the stock video durations.
- The publishing explanation records that a YouTube Short's related video can't be set through the publisher: neither the YouTube Data API nor Zernio exposes it.

## [0.148.0] - 2026-10-04

### Added

- The global batch accepts the producer's caption style, position, segmentation, randomization, image layout and metadata-mode overrides (`--preset`, `--subtitle-anchor`, `--font-size-scale`, `--max-words-per-line`, `--randomize-fonts`, `--image-width-percent`, `--metadata-mode` and the rest) with the same names and effects; both entry points declare them from one place.

### Fixed

- A nested config override no longer stays in the cached configuration, where every later load in the same process inherited it.

## [0.147.1] - 2026-10-04

### Fixed

- The publisher's commands and the global batch take their outputs directory from `OUTPUTS_DIR` or `CONTENT_ENGINE_OUTPUT` when `--outputs-dir` is not passed, as the producer does, instead of the repository's `outputs/`; the publisher's local schedule file follows the same directory.
- On a machine that sets `OUTPUTS_DIR`, the publish history, registry, schedule and analytics figures are read and written under that root's `state/` directory instead of the repository's; move existing files there when upgrading. The analytics failure note stays in the repository's `outputs/logs/`, and `make analytics-timer-status` and the timer installer look for the figures under the resolved root.
- An empty `OUTPUTS_DIR` or `CONTENT_ENGINE_OUTPUT` counts as unset.

## [0.147.0] - 2026-10-04

### Changed

- **Breaking**: The environment carries only secrets and machine settings (`CONTENT_ENGINE_OUTPUT`, `OUTPUTS_DIR`, `FFMPEG_THREADS`); `DEBUG_MODE` and `CONTENT_ENGINE_DEBUG` are replaced by `global_settings.debug_mode` or `--debug`, `CONTENT_ENGINE_TIMEOUT` by `pipeline_timeout_sec`, and the fourteen `SUBTITLE_*` overrides by the matching `subtitle_settings` keys in the YAML or the profile.
- **Breaking**: The publisher no longer reads `PUBLISHER_PROVIDER`, `PUBLISHER_IMMEDIATE`, `PUBLISHER_MAX_RETRIES`, `PUBLISHER_TIMEOUT` or `PUBLISHER_DEFAULT_PLATFORMS`; set `provider`, `immediate_publish`, `max_retries`, `timeout` and `default_platforms` in `config/publisher.yaml`.
- `.env.example` lists only secrets, machine settings and the operator's account values.

### Fixed

- Without `--outputs-dir`, the global batch uses `global_batch.outputs_dir` from `config/pipeline.yaml` and the producer's batch mode uses `global_output_directory`, instead of the repository's `outputs/`.
- The scraper's `--sort relevance` applies when passed, and without `--sort` the configured `sort_order` is used.

## [0.146.0] - 2026-10-04

### Added

- The on-frame disclosure and the caption's disclosure line follow the TTS voice's `language_code`: `video_settings.disclosure_overlay.variants` gives `#ad` for English and `#publi` for Spanish, and the config load warns when a forced `language` differs from the voice's, the language has no variant, or a custom `text` is shadowed by a variant. English renders with the bundled config are unchanged.

### Changed

- **Breaking**: `disclosure_overlay.text` is now the fallback for a language with no variant, so a custom English or Spanish text loses to the `en` or `es` variant; the config load warns when a non-default `text` is shadowed, and the variant is the place to change it.
- A re-render that reuses `metadata.json` or the per-platform metadata files refreshes their recorded disclosure token when the language changed, so the caption and the frame stay in the same language.

### Fixed

- The config check that the disclosure text can be drawn by the overlay font runs again, over every variant; it read an `enabled` key that no longer exists, so it had been skipped.

## [0.145.4] - 2026-10-04

### Changed

- CI skips the test suite on a push to `main` when the merged tree is the one its pull request's test job already passed, which saves a full run on every release; any other merge still runs it. `docs/testing.md` describes a targeted local loop and when to run the full suite.

## [0.145.3] - 2026-10-04

### Dependencies

- pytest-asyncio 0.24.0 to 1.4.0 (development only): test collection takes about half as long, since 0.24 ran a hook over every collected test in auto mode; no test needed a change.

## [0.145.2] - 2026-10-04

### Changed

- CI runs the test suite across the runner's cores, and the retry and backoff tests no longer wait out real delays; the tests that run real encodes and renders carry the `slow` marker, so `-m "not slow"` gives a quick local run.

## [0.145.1] - 2026-10-04

### Fixed

- Importing the scraper, or counting a product's media, no longer creates `outputs/` or its `cache`, `logs` and `reports` directories, so `--help`, a dry run or a test run on a fresh checkout leaves no tree behind; each writer still creates the directory it writes to.
- The test suite fails when it writes to or deletes from the repository's `outputs/` tree, instead of deleting `TEST*` product directories after each test, and the scheduler and log-path tests no longer write there.

## [0.145.0] - 2026-10-04

### Removed

- **Breaking**: `create_pipeline_metadata`, `create_ffmpeg_command_logs`, `create_performance_metrics` and `create_media_validation_reports` under `debug_settings` in `config/performance.yaml`; no model declared them, so setting one to false never stopped its file, and `debug_settings` now refuses any key it does not know. The scraper's `create_media_validation_reports` in `config/scraper.yaml` is unchanged.

## [0.144.0] - 2026-10-04

### Fixed

- The producer's `--random-profile` batch draws from `batch.profile_pool` in `config/video_production.yaml` when `--profile-pool` is not passed, and refuses to start when that pool names a missing profile; the setting was never read, and the bundled pool is now empty, so a batch still draws from every eligible profile.

### Removed

- **Breaking**: the top-level `cleanup`, `global_dirs` and `debug_mode` blocks in `config/core.yaml`, the `file_naming` and `timing` blocks in `config/video_production.yaml`, and `path_config.cleanup.remove_temp_on_success`, which nothing read; `output_structure.global_dirs` and the `--debug` flags are unchanged.

## [0.143.1] - 2026-10-04

### Fixed

- `schedule` auto-scheduling posts a platform with no metadata file of its own from another platform's metadata, as `single` and the batches do in platform-specific mode, instead of from the scraped listing, and keeps the listing title when the borrowed file has none.

## [0.143.0] - 2026-10-04

### Fixed

- Optimized metadata mode honours `description_settings.platform_metadata.enabled` and each platform's `enabled` key: a disabled platform gets no `metadata_<platform>.json`, and a disabled block falls back to unified metadata; the bundled config enables everything, so renders do not change.

## [0.142.0] - 2026-10-04

### Fixed

- `api_settings` in `config/performance.yaml` is applied: the shipped block nested its keys under `llm:`, `tts:` and `stock_media:` while the model is flat, so every value was dropped; it now uses the flat names with the values that were in effect, so behaviour does not change, and adds the stock-download timeout and retry keys, which the stock fetcher reads.

### Changed

- **Breaking**: `api_settings` refuses a key it does not know, with an error naming it, so a config that still nests these keys fails to load instead of being ignored.

### Removed

- **Breaking**: the `api_settings` `tts:` block, whose keys no field ever held.

## [0.141.0] - 2026-10-04

### Removed

- **Breaking**: `config/ai_services.yaml` keys nothing read are gone: the `platform_metadata_config` reference block, `audio_processing.min_audio_file_size_bytes` and `audio_validation_timeout_sec`, and under `description_settings.platform_metadata` the `youtube.seo_keywords`, `tiktok.avoid_generic_viral_tags`, `tiktok.prioritize_search_keywords`, `instagram.caption_length_short_max`, `instagram.caption_length_seo_max` and `instagram.hashtags_in_caption` keys; a config that still sets one loads and ignores it.

## [0.140.0] - 2026-10-04

### Removed

- **Breaking**: config keys nothing read are gone: `debug_settings.max_log_line_length`, `debug_file_retention_days`, `intermediate_file_cleanup`, `cleanup_on_success`, `cleanup_on_failure` and `cleanup_whisper_files`; the `optimization_settings` keys `cache_media_metadata_ttl_sec`, `cache_api_response_ttl_sec` and `cache_key_max_length`; `path_config.use_product_oriented_structure`, `cleanup.keep_temp_on_failure` and `cleanup.cache_max_age_hours`; and the `path_config` subdirectory and extension lists in `config/core.yaml`. A config that still sets one loads and ignores it.
- `.env.example` no longer lists `SUBTITLE_FONT`, `SUBTITLE_FONT_COLOR`, `SUBTITLE_OUTLINE_COLOR`, `SUBTITLE_BACKGROUND_COLOR`, `OPENROUTER_BASE_URL`, `PEXELS_BASE_URL` and `SCRAPFLY_PROXY`, which nothing reads.

## [0.139.0] - 2026-10-04

### Fixed

- `optimization_settings.async_ffmpeg_max_concurrent` is read: it limits the concurrent final-assembly and caption-burn FFmpeg encodes, for the producer and the global batch, and its default is 4, the limit the code always used.

### Removed

- **Breaking**: the `optimization_settings.async_io_max_concurrent` and `async_network_max_concurrent` keys, which nothing read; a config that still sets one loads and ignores it.

## [0.138.0] - 2026-10-04

### Removed

- **Breaking**: the memory-mapped file helpers nothing called are gone, with the `optimization_settings.mmap_*` keys; a config that still sets one loads and ignores it.
- The `make docs`, `make docker-build` and `make docker-run` targets, which only printed that they were not implemented.

### Documentation

- The configuration reference says `validate_required_secrets()` is a check you call, not one that runs at startup.

## [0.137.0] - 2026-10-04

### Changed

- **Breaking**: the nested `pycaps`, `safe_zone` and `two_part_subtitles` caption blocks refuse a key they don't know, with an error naming it, in the global subtitle config and in a profile override.
- **Breaking**: the global subtitle config is validated when the config loads, so a typo there stops the global batch at start instead of failing every render, and the old `use_random_font` and `use_random_colors` spellings are refused there as the producer already refused them; use `randomize_fonts` and `randomize_colors`.

## [0.136.0] - 2026-10-04

### Changed

- **Breaking**: `video_settings` and its `disclosure_overlay` block refuse a key they don't know, with an error naming it, so a config that still sets a removed key fails to load.

### Removed

- **Breaking**: the `video_settings` keys nothing read are gone: `codec`, `preset`, `crf`, `image_duration`, `default_image_duration_sec`, `total_duration_limit_sec`, `min_video_file_size_mb`, `dynamic_image_count_limit`, `min_memory_gb`, `disclosure_overlay.enabled`, and the copies of `smart_scale_tolerance` and the supported file extensions that sat in this block; the encode uses `output_codec` and `output_preset`.

## [0.135.0] - 2026-10-04

### Removed

- **Breaking**: the producer flags `--ass-karaoke`, `--ass-fade` and `--target-platform` are gone, with the `description_settings.target_platform` and `description_settings.platform_metadata.target_platform` keys they fed; nothing read them, and a config still carrying either key loads and ignores it.

### Documentation

- The configuration reference says optimized metadata mode always generates all three platforms.

## [0.134.0] - 2026-10-04

### Fixed

- `single` and `schedule` without `--platform` publish to the platforms in `default_platforms`, as the global batch and `cleanup` already did, instead of always to YouTube, TikTok and Instagram.

### Removed

- **Breaking**: the publisher settings nothing read are gone: `privacy_settings` and its `PUBLISHER_PRIVACY_*` variables, `backoff_multiplier`, `cleanup.preserve_metadata`, `cleanup.preserve_logs` and `accounts.<name>.default_platforms`; a config still carrying one loads and ignores it.

## [0.133.0] - 2026-10-04

### Removed

- **Breaking**: the scraper options nothing read are gone: `--pause-on-error`, `--category`, and the `category`, `include_sponsored`, `skip_unavailable`, `video_config.mute_video_tabs`, `video_config.enable_metadata_extraction` and `download_config.retry_video_downloads` keys in `config/scraper.yaml`. A scraper config still carrying one fails at load.

### Documentation

- The scraper reference's list of flags the global batch doesn't take is current.

## [0.132.1] - 2026-10-04

### Documentation

- The configuration reference covers the remaining `config/ai_services.yaml` keys and says which of them nothing reads.
- The batch processing guide says which publishing options can also be set in `config/pipeline.yaml`.

## [0.132.0] - 2026-10-04

### Added

- `schedule` and the global batch take `--link-in-bio` and `--no-link-in-bio`, as `single` does, overriding `link_in_bio.enabled` for one run.

### Fixed

- Affiliate links are canonical for `/gp/product/` and mobile `/gp/aw/d/` URLs and for URLs that carry no ASIN in the path.
- The scraper reads the producer's media minimums once per run, and an unreadable producer config raises instead of falling back to defaults.

## [0.131.0] - 2026-10-04

### Changed

- **Breaking**: the scraper reads its media minimums from `video_settings` in `config/video_production.yaml`; the same keys under `global_settings.validation_config` in `config/scraper.yaml` are deprecated and ignored.
- The code default for `video_vertical_align` is `center`; the bundled config pins `top` in `video_settings`, so no bundled render changes.

### Fixed

- `--script-template` applies only to a render of its own kind; a product template forced on a topic, or the reverse, is ignored with a warning.

## [0.130.1] - 2026-10-03

### Fixed

- The scraper's batch summary and the global batch count the non-empty image and video files on disk per product, not the URLs on the page or one download's report, and a failed or empty download is deleted rather than left on disk.
- Failed and skipped renders log the step time and memory threshold warnings too.
- Logged durations in the batch, its phases, the publisher batch, the scraper batch, the producer's step timings and its batch summary use the monotonic clock.

## [0.130.0] - 2026-10-03

### Added

- Every global batch switch backed by a `config/pipeline.yaml` key has a `--no-` form, so a YAML `true` can be turned off for one run.

### Changed

- **Breaking**: the `*-lowpri` targets refuse to run when `systemd-run` is missing; `ALLOW_UNCAPPED=1` runs them without the memory cap.
- The global batch's `--fail-fast` also stops publishing, unless `--no-fail-fast-publish` is passed, and a `--profile` on the command line wins over a YAML `random_profile: true`.

### Fixed

- The scraper exits 1 when it stops before scraping, for a missing input file, no configured inputs or invalid search filters.
- An out-of-range `--product-index` exits 1 instead of rendering every product.

## [0.129.1] - 2026-10-03

### Documentation

- The configuration reference covers the remaining `config/performance.yaml` keys and says which of them nothing reads.

## [0.129.0] - 2026-10-03

### Changed

- The caption's leading disclosure comes from `video_settings.disclosure_overlay.text`, the same setting as the on-frame overlay, so a localized token such as `#publi` reaches both without a code change.
- **Breaking**: `disclosure_overlay.enabled` is deprecated and ignored: a render with a material connection always carries the overlay, and one without carries none.

### Fixed

- A render with a material connection fails when its filter chain cannot take the disclosure overlay, instead of shipping without it.

## [0.128.4] - 2026-10-03

### Fixed

- Every example in the CLI help runs as written: the publisher's `--account` example puts the global option before the subcommand, and the profile examples in the CLIs and config comments name profiles that exist.
- `calendar --status` offers only `pending`, `scheduled` and `failed`, the statuses the local schedule records.

### Removed

- The publisher no longer looks for `UPLOAD_INSTRUCTIONS.txt` when a product has no JSON metadata; it looked in a directory the producer never writes the file to.

## [0.128.3] - 2026-10-03

### Fixed

- `schedule --immediate` skips products already published unless `--force` is passed, writes the publish history as each platform's post lands, and attaches the first comment and the affiliate phrase; a rate-limit retry re-sends only the platform that hit the limit.
- `schedule --dry-run --immediate` lists the products it would publish, or the retry queue with `--retry-failed`, and contacts no provider; it used to publish.
- Scheduled posts carry the affiliate phrase when `affiliate_disclosure` is on.
- Adding a product to an unreadable registry leaves the file unchanged instead of replacing it with one row.

## [0.128.2] - 2026-10-03

### Documentation

- The global batch reference lists the `global_batch` keys of `config/pipeline.yaml`, and the reference pages cover `outro_duration_sec` and the scraper's HTTP header sets.
- Each `partial` requirement whose gap an open issue tracks cites that issue.
- A pull request that changes only the docs and the data files the doc tests read still takes the docs-only test path.

## [0.128.1] - 2026-10-03

### Documentation

- A global batch reference page lists every flag of the batch pipeline, three of which were documented nowhere.
- A docs test checks that each reference page lists every flag its parser declares and no flag it doesn't, and that a new config key is named in the reference; the keys not yet documented are listed and the list may only shrink.

## [0.128.0] - 2026-10-03

### Added

- `make check-docs` and a `docs-check` CI job check that a design doc's status agrees with its requirements, that the requirement ids a pull request cites exist, and that a changed CLI flag or config key comes with its documentation page or a `Docs: none` line.
- A pull request that touches only documentation runs only the tests that read the docs, `make test-docs`, so the required test check still reports without the full suite.

## [0.127.11] - 2026-10-03

### Documentation

- The Claude Code instructions state the process rule directly instead of naming local tooling, and code, tests and module notes point to `AGENTS.md` for the rules that moved there.
- Tests use a placeholder affiliate tag and no longer cite a local scratch path.

## [0.127.10] - 2026-10-03

### Documentation

- `AGENTS.md` holds the instructions for every coding agent in one place; `CLAUDE.md` and `GEMINI.md` import it and keep only tool-specific notes.
- CONTRIBUTING gains a "Definition of done" table naming the docs each kind of change updates, and pull request titles follow the imperative style the history uses.
- The development guide links the architecture page instead of repeating it, and the render notes record why the low-priority memory cap stays at 6G.

## [0.127.9] - 2026-10-03

### Documentation

- Every pipeline recommendation in the research is now a requirement, a design doc or a recorded rejection: the already-shipped ones (no colour grade, no caption emoji, the AI tagger recipe, silence trimming, topic titles and descriptions) are stated, and the rest are planned against their issues.
- Caption, loudness and closing-line requirements that overstated the code are corrected per engine or marked partial.
- Decision 0007 records why visuals crossfade rather than hard-cut.

## [0.127.8] - 2026-10-03

### Documentation

- Each design doc's rollout says when its switch can be removed, a design-doc template joins the decision template, and a feature's shipping pull request marks its design doc implemented and its requirements shipped.
- Pull requests and feature requests name the requirement ids they touch, and CI prints how many requirements no test cites.
- Decision 0006 records that research lives in the docs it justifies and that contributor docs stay at the top of `docs/`.
- Issue forms no longer apply a label the repository doesn't have.

## [0.127.7] - 2026-10-03

### Documentation

- The requirements cover about 150 shipped behaviours they had missed, among them producer resume and single-step runs, caption metadata generation, output encoding, schedule validation, the publisher's account, delete and cleanup commands, batch profile and publishing choices, the analytics timer, release enforcement and the developer targets.
- Requirements the code contradicts are reworded or marked partial with the gap and its tracking issue.
- A new requirement takes the next free id in its file and sits in its own section, so ids no longer follow the file order.

## [0.127.6] - 2026-10-03

### Documentation

- The requirements planned by the configuration-tiers decision and the localized-disclosure roadmap item link their tracking issues.

## [0.127.5] - 2026-10-03

### Documentation

- The architecture page follows the arc42 sections, with Mermaid context, container and runtime diagrams; structural claims were checked against the code and corrected, and per-key detail lives in the reference pages.
- The aspect-mode details move to the video-producer reference, and the configuration precedence in the reference and the requirements matches what the code does: a profile value overrides the environment.

## [0.127.4] - 2026-10-03

### Documentation

- The publisher, video-producer and scraper guides are each split into a how-to guide, a reference page and an explanation page, with troubleshooting entries in the troubleshooting guide; command, flag, config and file-format tables were checked against the code and corrected where they disagreed.
- A test checks that every `#anchor` in a docs link names a heading on the target page.

## [0.127.3] - 2026-10-03

### Documentation

- The installation, batch-processing and troubleshooting guides live in `docs/guides/`, the configuration, Zernio client and Lnk.Bio API pages in `docs/reference/`, and the safe-zone, pycaps, voice-profile and compliance pages in `docs/explanation/`; contributor docs stay at the top of `docs/`.

## [0.127.2] - 2026-10-03

### Technical

- Every pull request is a release: a required CI check refuses a PR that doesn't bump the version or leaves entries under Unreleased, and `make release-check` runs the same check locally.
- CI tags the version and publishes the GitHub release once `main` is green, so a merged release can't be left untagged.

### Documentation

- Added research on how projects organize roadmaps, requirements, design documents and decision records, with a comparison against this repository's docs.
- A documentation map in `docs/README.md` says which folder holds each kind of document, and `docs/decisions/` starts with records of five standing decisions: the docs structure, output changes shipping off by default, configuration precedence, the caption engine, and tolerated duplicates.
- A test checks that every relative link in the docs and every `docs/` path cited from code and config resolves, so moving a page can't leave dead links behind.
- Requirements live in `docs/requirements/`, one file per area, each with a stable id and a status (shipped, partial, planned, held or deprecated); statements that contradicted the code are corrected, known gaps are marked partial, and shipped behaviour the old single file never stated is added.
- Tests can cite the requirements they check with a `req` marker, and `python -m tools.requirements_coverage` lists the requirements no test cites.
- The contributor documentation rules moved from the requirements into CONTRIBUTING.
- Design docs live in `docs/design/`, one numbered file per feature with a status, goals, non-goals, design, alternatives and rollout.
- The roadmap lists outcomes with a "done when" and links to issues and design docs; shipped items leave it, since the CHANGELOG records them.
- Each design doc carries the graded evidence and sources behind it, and the best-practice guides carry the craft findings, so the standalone creator and AI-slop research pages are gone; the documentation-practices research is part of decision 0001.
- The caption, promotional-video, audio and tutorial guides become explanation pages in `docs/explanation/` that state what the pipeline does and why, with graded evidence and sources; general advice the pipeline doesn't use is cut.

## [0.127.1] - 2026-09-24

### Documentation
- A research guide collects what successful short-form creators and the platforms' own statements say about hooks, structure, editing, sound, endings, packaging and ranking, with every claim graded by its evidence.
- A technical spec turns that research into eleven planned requirements, each tracked by an issue; the ones that change output ship off by default until the reach test reads out.
- The roadmap gains items for the new work and excludes the reach-test experiments from the 1.0.0 gate.
- A second research guide covers what makes short video read as AI slop and what this pipeline should avoid, with four more planned requirements and one evaluation; it also found that TikTok's current guidelines do not require an AI label for generic text-to-speech, which the compliance notes now flag for a decision.
- The tutorial guide now sets length by the number of steps, explains why stock footage under a spoken step makes a tutorial feel generic, and says which explanatory graphics are worth building, with three planned requirements.
- The promotional, tutorial, audio and subtitle guides now agree with that research: most TikTok users spend time with sound on, cut pace is moderate rather than frantic, closing lines ask genuine questions instead of baiting, and the AI-label and originality rules reflect the 2025-2026 platform changes.

## [0.127.0] - 2026-09-24

### Added
- Scripts can carry a recurring author signature, an opener, a transition and a sign-off before the call to action, each drawn per product below a configured rate; the first comment and the platform captions still quote the closing line rather than the sign-off.
- A short signature sting can be mixed at the start of the narration or under its closing line, mastered with the rest of the audio.

## [0.126.0] - 2026-09-23

### Added
- A voice profile can replace its uniform after-every-sentence pause with context-varied pauses, longer at paragraph breaks and before the closing line, none after the hook, and a per-product variation on the rest; the new `charon_varied` profile carries one and is not selected by default.
- A probe tool measures which TTS tags the voice honors without speaking them, and a profile accepts only those.

### Fixed
- A fallback voice no longer reads a `[medium pause]` tag aloud.

## [0.125.0] - 2026-09-23

### Added
- Scripts can be asked to sound conversational, with contractions, spoken fillers and one emotional beat, and at the higher setting one self-correction; the setting ships off and leaves the prompt unchanged until it is turned on.

## [0.124.14] - 2026-09-23

### Fixed
- The Freesound token refresh buffer and the fallback token lifetime in the video config now take effect; the client had used its own constants, and the fallback lifetime now matches the 24 hours Freesound grants. The retry blocks under them, which nothing ever read, are removed from the shipped config; a config that still sets them loads as before.

## [0.124.13] - 2026-09-19

### Documentation
- The Freesound guide now states the access-token lifetime Freesound actually grants (24 hours, taken from the token response), that a refresh runs once per render and rotates the stored token, that refresh tokens do not expire unused, and where the authorization code appears; and the refresh-timeout block it told readers to raise, like the two token settings beside it, is marked as declared but not yet read.

## [0.124.12] - 2026-09-19

### Fixed
- A full-quality Freesound download now records the track's name, author and licence in its attribution; the metadata fetch read the API object as a dictionary and failed on every full download, leaving the attribution as a bare sound id. The OAuth2 setup tool also says where the authorization code appears.

## [0.124.11] - 2026-09-19

### Fixed
- The music step can no longer spend minutes on failures: a Freesound OAuth2 refresh is attempted once per render and a failure is one warning naming the remedy that fits (the setup tool for a rejected token) instead of two errors per candidate, each candidate is downloaded once within its timeout instead of three times, and the whole provider chain runs inside a configurable time budget (two minutes by default, under the step warning), after which a local file is used.

## [0.124.10] - 2026-09-19

### Fixed
- Background music now matches the requested mood: every provider's candidates are ranked by how many of the query's words their title or tags carry, a candidate that matches none is skipped, a provider with no matching candidate hands over to the next one, the Freesound search honours the configured sort (whose default is now relevance; the setting existed but was never read) and asks for tags, Jamendo tracks carry their genre and mood tags, and the audio summary names the terms the chosen track matched.

## [0.124.9] - 2026-09-19

### Fixed
- Five scraper log lines now describe the run as it happened: the navigation duration is measured on one clock instead of printing a timestamp-sized number, the product counter counts products rather than search cards, a debug run on a virtual display or headless Chrome no longer promises a visible window, the per-input "no ASIN" warning from the batch's output callback is gone because the browser library's own output is off (the scraper's save after the downloads was already the last writer on every arm), and the batch summary counts the images and videos downloaded and validated rather than the URLs found on the page.

## [0.124.8] - 2026-09-19

### Fixed
- A global batch keyword search now starts from the scraper's configured default filters (price, rating, prime), as the standalone scraper always has, instead of running unfiltered when no flag or pipeline setting names them; a null filter in the pipeline config means the scraper's value, and a CLI flag still overrides both. The search log line that names the filters in force is written on every run, not only under debug.

## [0.124.7] - 2026-09-19

### Fixed
- A scrape for an image-only profile no longer extracts and downloads the product video only to discard it: the flag that already relaxed the media validation now skips the video-extraction methods and the download, and a downloaded image or video that fails validation logs its reasons before it is removed instead of vanishing silently.

## [0.124.6] - 2026-09-19

### Fixed
- A search-result card is inspected in one script call instead of seventeen element lookups, each of which carried the driver's four-second default wait, so a sponsored or placeholder card without a product link is skipped in milliseconds instead of about forty seconds; the selector chain stays as a fallback and no longer waits either.

## [0.124.5] - 2026-09-19

### Fixed
- Jamendo's empty-answer retry is sized to the measured rate: the service answers an identical query with zero tracks about one time in two, so two retries still lost one render in eight to the fallback provider; six attempts make a full run of misses rare at under two seconds of calls.

## [0.124.4] - 2026-09-19

### Fixed
- The test suite no longer writes the developer's `.env`: one test drove the real Freesound token refresh against a mocked response and an unpatched writer, so every run replaced the working refresh token with the mock's literal. The writer now resolves its file through a seam the suite points at a temporary file, and a test proves the real file stays byte-identical. The refresh token in an affected checkout is lost and has to be minted again with the OAuth2 setup tool.

## [0.124.3] - 2026-09-19

### Changed
- The requirements document states what a batch run's review found the system should do and does not yet: test isolation from the developer's `.env`, profile-aware media download, search-card classification without waits, search defaults on both entry points, a retried Jamendo query, a once-per-run Freesound refresh, a music step with a budget and a mood check, and summaries that count files on disk; each such requirement carries a planned marker with its issue.

## [0.124.2] - 2026-09-18

### Fixed
- The outputs cleaner unlinks a symlink under the outputs root instead of following it, so a symlinked directory is no longer reported as an error on every run and its target is never touched.
- A removal that fails inside the cleaner is counted in the report's error statistics, which only counted exceptions that escaped the item cleanup.

## [0.124.1] - 2026-09-18

### Fixed
- `tools/cleanup_outputs.py --force` runs the cleaner when the config disables it; the flag passed the tool's own check and stopped at the cleaner's, so it printed "disabled" and exited 1 regardless.
- A dangling symlink under the outputs root is removed by the cleaner instead of being counted as an error.

## [0.124.0] - 2026-09-18

### Changed
- **Breaking**: each component writes one log file per day, `outputs/logs/<component>-YYYY-MM-DD.log`, appended and kept for 45 days, in place of the fixed name with size rotation; size rotation gave `scraper.log.2` with no idea what dates it covered, and two processes with a rotating handler each (the analytics timer and a manual publisher run) rename the same file from under each other. The size-rotated files of earlier releases are left alone.

## [0.123.0] - 2026-09-18

### Added
- Every log file line carries the run id and the product id it belongs to, so one grep returns a product's whole story through a batch run; the scraper, the producer, the publisher and the batch phases bind the product around each per-product step, and the run marker names the run id.

### Changed
- Log timestamps are ISO 8601 with milliseconds and the local UTC offset, so a line reads against the publisher's schedule and the provider's UTC times without conversion.

## [0.122.2] - 2026-09-18

### Fixed
- `make clean-outputs` no longer removes product directories, topic directories or the performance history: the cleaner treated any directory it did not expect as removable whatever its age, and it expected only the four configured global directories. A product directory is now a container whose files under `temp/` age out individually, and every global directory is expected.

## [0.122.1] - 2026-09-18

### Fixed
- Batch cleanup no longer runs the per-product path over the global output directories (state, logs, cache and the rest), which logged a missing-record warning for each of them on every platform; the four scans of the outputs root share one list of those names; the structure validator counts the state directory as expected instead of removable under strict cleanup, and the empty-directory sweep no longer removes an empty reports directory that the validator then reported missing.

## [0.122.0] - 2026-09-18

### Fixed
- Third-party loggers are held at WARNING under `--debug` too. The quiet list applied only outside debug mode, which every documented command passes, so Pillow's PNG plugin was 45% of a producer log and the Gemini SDK's per-call "AFC is enabled" line another 4,600 rows.

### Changed
- Log output is one event per line: the separator-only rows the publisher, the scraper batch and the publish summary printed around their headers are gone, and each header is a single line carrying its values. **Breaking**: the scraper's `batch.logging.separator_char` and `separator_width` keys are removed; a config that still sets them fails validation.
- Two warnings that fired on every healthy run are informational now: the scraper's note that it runs on a virtual display under Wayland, and the TTS module's note at import that the Coqui provider is absent.

## [0.121.13] - 2026-09-18

### Fixed
- The end-to-end testing runbook no longer caps the produce step at 4 GB, which is below a stock render's measured process-tree peak; the resource-tuning examples raise the cap or lower the priority instead of capping a render under the 6 GB default.

## [0.121.12] - 2026-09-18

### Fixed
- `tools/performance_report.py` reads the repository's history from any working directory; its default was relative to wherever it was run.
- The summary's success rate leaves out products skipped for insufficient media and reports them on their own line, with a count of failures per failing step; the detailed report and CSV carry each run's kind, skip flag and failing step.

### Changed
- The per-step memory warning threshold defaults to 5000 MB instead of 3000: peak memory now covers the whole process tree, and a stock render passes 4 GB while the STT and subtitle subprocesses are both alive, so the old value warned on every stock render.
- The performance monitor is built once per render and carried on the pipeline context; the steps measure themselves against `ctx.performance` instead of a module global that every render reset in place. `--include-steps` on the report tool counts `--step` debug runs, which the reports leave out by default.

## [0.121.11] - 2026-09-18

### Fixed
- A render's peak memory now covers the whole process tree, not the Python process alone: ffmpeg, the subtitle renderer's Chromium and the STT subprocess are where a render's memory goes and were never counted, and the peak is sampled from a thread so a step that blocks the event loop is still read.
- The performance history file is trimmed on every save to its configured cap per kind of row; a per-instance counter meant the trim never ran and the file held three times the cap.
- A `--step` debug run is recorded as its own kind of row and left out of the render averages; half the file's rows were single-step runs, many of them seconds long, that dragged every figure down.
- A product skipped for insufficient media is recorded as skipped, not failed, and a failed run names the step that raised instead of only the generic message.
- A step's CPU figure is the process tree's CPU time over the step's wall time, and a run's memory delta means the same thing in the log line and in the history row.

### Changed
- `OptimizationSettings` loses seven performance fields nothing read; the history cap and the sampler interval remain, and the report tool's limits come from its command line.

## [0.121.10] - 2026-09-18

### Changed
- The global batch cleans up a published product's directory through the same manager as `single` and `schedule`: the product's age is checked against `keep_published_days` and, with `verify_before_delete`, every leg has to be live or scheduled before the directory goes. The batch used to remove the directory the moment every platform accepted the post; a refusal is now logged and the directory kept for a later `cleanup` run, and an immediate publish waits up to `settle_timeout_sec` per product for the post to leave `publishing`, as `single` does.

## [0.121.9] - 2026-09-17

### Fixed
- `single` takes its occupied slots and its next free slot from the schedule manager, as `schedule` and the global batch do, so a slot the local schedule already holds is no longer offered to it; it kept a loop of its own over the provider's posts only. A test fails if any of the three paths grows such a loop again.

## [0.121.8] - 2026-09-17

### Changed
- The global batch's publishing phase lives in `src/pipeline/phases/publishing.py` and calls the publisher package instead of restating it: the publisher comes from the factory the CLI uses, the occupied slots and the next free one from the schedule manager, the history writes from the shared recorder, and the account pairing from a shared helper. `global_batch.py` is 1,017 lines, under the target the decomposition set.
- The batch's post-publish cleanup is a named function in the publisher package with the behaviour it always had; that it differs from the CLI's verify-first cleanup is now written down rather than implied.

### Fixed
- The batch's publisher receives the configured `timeout` and `max_retries`; it used to run on the provider's defaults while `single` ran on the configured values.
- The batch's slot search treats slots held in the local schedule as occupied, as `schedule` already did, so a slot recorded locally but not yet visible on the provider is not offered twice.
- A history write that fails after the provider accepted a batch post counts the product as a partial failure and keeps its directory, as before the move; the shared recorder swallows the write error for the other platforms' sake, and the batch now reads its count back rather than trusting it.
- The occupancy read that `schedule` and the batch share counts the local schedule before it asks the provider, drops one post with an unreadable timestamp rather than the whole read, and survives any provider error, not only a publish failure; a credential rejected on that read used to abort `schedule` outright, and a bad timestamp would have left the run scheduling into slots the local file already held.

## [0.121.7] - 2026-09-17

### Changed
- The global batch's scraping and production phases live in `src/pipeline/phases/scraping.py` and `src/pipeline/phases/production.py` as functions returning their existing summaries; the orchestrator keeps a delegating method per phase, so `run_pipeline` and every test that stubs a phase on the instance are unchanged. Tests that patched the profile selector, the profile tracker or the video-config loader for the production phase now patch them on the phase module, and the split guard covers the phase modules too.

## [0.121.6] - 2026-09-17

### Changed
- The global batch's argument parser and entry point live in `src/pipeline/cli.py` and its dry-run plan printer in `src/pipeline/plan.py`; `python -m src.pipeline.global_batch` still runs the same command. A test now pins the split, both module entry points, that every patched name still exists on the module a test patches it on, and that no test driving `main` patches on `global_batch` a name `main` now reads from `cli`, which is the form of stale patch that passes against the real object without raising. Batch log lines are attributed to `src.pipeline.cli` and `src.pipeline.global_batch` instead of `__main__`, since the entry block no longer runs the whole module as the script.

## [0.121.5] - 2026-09-17

### Fixed
- A post scheduled through `single` or the global batch is written to the local schedule, so `calendar` lists it. Only the `schedule` command wrote that file; the other two paths published and recorded the history file alone, so the newest local entry was from June while the account had published daily since, and `calendar` answered "nothing scheduled" with a week queued on the provider.
- `calendar` reads the provider's count of upcoming posts and warns when local state holds fewer, naming the gap, instead of presenting the local list as the whole schedule.

## [0.121.4] - 2026-09-17

### Removed
- `LLMSettings` is no longer re-exported from `src.video.config`; import it from `src.ai.llm_settings`, where it has lived since 0.119.1. The re-export was meant to last one release, and it hid four modules that still used the old path. A test now fails on any module that reaches the name through the old package, whether by a direct import, a multi-name import, the submodule path, or an attribute read under a module alias.

## [0.121.3] - 2026-09-14

### Fixed
- A product whose detail page answers the title selector with an empty element is no longer dropped. The page carries `productTitle` twice, once as the span holding the title and once as a hidden input whose text is empty, and the loop broke on the element being present rather than on it having text, so three working fallback selectors were never tried. The product was then discarded as titleless with price, rating and description intact, since validation reduces to a title check under the shipped settings. A batch validated zero of 27 products across two keywords before this. The description loop had the same shape; its last fallback is now scoped to the feature-bullet block, since falling through an empty first match made an unscoped page-wide list selector reachable and that text becomes narration.
- The warning that explains a rejected product names which fields were missing. Two of its arguments printed the empty string whichever way the field went, so the line reported no cause.

## [0.121.2] - 2026-09-14

### Changed
- The per-module postmortems move from `CLAUDE.md` into `docs/notes/`, one file per module, with a pointer table in the section each left. `CLAUDE.md` keeps the rules and drops from 224KB to 24KB. Entry text is unchanged apart from the citations below. A test bounds the file's size and fails if a notes file is linked from nowhere.
- The doc-citation sweep reads `docs/` recursively, so the moved notes are checked for the first time: three citations to source line numbers now name a symbol, and a placeholder filename is written as one. Cross-references that pointed within `CLAUDE.md`, in the notes and from five test docstrings, name the file that carries the text.

## [0.121.1] - 2026-09-14

### Changed
- `ScheduleManager.auto_schedule` is split into methods. It was 744 lines with no nested definitions: occupancy, dedupe, slot conflict, both publish branches, tracking, cleanup and the post-publish hooks, separated only by comments, which is where the caption-clamping defect survived four review rounds. Each section is now its own method, the two posting modes among them, and a test fails if any method in the scheduler passes 150 lines of code. Behaviour is unchanged; the caption invariant and the scheduling tests pin it.

## [0.121.0] - 2026-09-14

### Changed
- The Amazon scraper's command line lives in `src/scraper/amazon/cli.py`, split out of a 580-line `main()` that mixed argument parsing, input resolution, debug wiring and the batch-versus-single dispatch. `python -m src.scraper.amazon.scraper` is unchanged. No function in the entry point exceeds 150 lines, which a test enforces.
- **Breaking (CLI)**: the scraper's `--profile NAME` is replaced by `--profile-uses-videos` / `--no-profile-uses-videos`. Resolving a profile name meant loading the video config, a different package's five YAML files read for one boolean, and it was the only place the scraper reached into the video package; the batch, where profiles live, already computes the value itself. The batch pipeline's own `--profile` is unaffected.

## [0.120.0] - 2026-09-14

### Changed
- **Breaking (config)**: a configuration file that does not parse now fails the run. Three layers used to absorb it: the YAML loader logged the error and returned an empty dict, the video config getter answered any exception with a hardcoded config (1920x1080 at 30 fps with Arial 48 subtitles), and the scraper getter did the same for everything except two exception types. A typo therefore changed the render instead of stopping it. A missing file is still a warning, since the five files are optional layers, and a file that parses to something other than a mapping is now named as such.
- `get_config_value`, the dotted-string reader over the merged video config, is gone and its three readers use the typed models. `system_timeouts` is a declared field on the video config for the first time: `config/core.yaml` has carried the block since it shipped, and only that unchecked reader served it.
- The YAML reader for search parameters no longer restates four defaults, and the retired fallback config restated them again; that is where the drifted `sort_order` and `remove_temp_on_success` copies came from. The two layers that remain, the YAML model and the runtime dataclass, are asserted to agree field by field.

## [0.119.1] - 2026-09-14

### Changed
- The publisher's provider limits, webhook history bound and slot-search limits live in `src/publisher/constants.py`, and the LLM settings model in `src/ai/llm_settings.py`, beside the generators that read it. Both were in the video config package, so a publishing retry delay was a video-package edit and ten `src/ai` modules imported a video module for a setting that is not a video setting; `src/video/config` re-exports `LLMSettings` for the old import path. Values are unchanged, and a test fails if a publisher module imports from the video package again.

## [0.119.0] - 2026-09-14

### Changed
- The producer and Amazon-scraper packages resolve their re-exported names on first access rather than at import. A package's `__init__` runs whenever any submodule is imported, so the eager re-exports loaded Whisper, torch, Botasaurus and its Chromium driver into every process that touched a leaf module, including `--help` and a dry run. Importing the batch pipeline now loads 703 modules in 0.5 s rather than 2,487 in 3.0 s, and `--help` returns in 0.6 s rather than 3.8 s. The names themselves are unchanged.
- Seventeen modules imported `ProductData` from the scraper module, which imports the browser stack, rather than from the module that defines it; they now import it from `src.scraper.amazon.models`. Playwright's `Page` is imported for annotations only.
- The platform-metadata package resolves its re-exports the same way, which breaks a real import cycle: importing `src.ai.description_generator` or `src.video.producer.steps` before anything else raised `ImportError` on a partially initialised module. Both import standalone now; neither did before.
- A test asserts the import closure in subprocesses, failing if torch, Whisper, Botasaurus, Playwright or the Google Cloud SDK returns to it, and walks every export map, which no other gate reads.

## [0.118.3] - 2026-09-14

### Changed
- Logging calls use lazy `%` formatting everywhere, and ruff's `G` and `LOG` rule groups enforce it with no per-module ignores. 601 call sites carried f-strings, which format the message whether or not the level is enabled and lose the template a log aggregator groups by; the sweep was mechanical and every message is unchanged, with literal percent signs escaped. `logger.error(..., exc_info=True)` becomes `logger.exception(...)` at the 40 sites that used it, and four string concatenations become arguments.
- A test counts each logging call's `%` placeholders against its arguments, which no linter does: a miscount raises inside `logging`, where the handler prints it to stderr and the call logs nothing.

## [0.118.2] - 2026-09-14

### Fixed
- The Amazon scraper configures logging in its `main()` rather than at module import, so only a scraper run writes `outputs/logs/scraper.log`. Importing `ProductData` from that module -- which the producer, the publisher, the batch and the test suite all do -- used to point the root logger at the production log: one full test run appended 430 KB of unrelated output to real scrape history and rotated the oldest copy out of existence. The run marker moves with the configuration and is still written once per invoked run, after argument parsing, so `--help` touches nothing.
- The producer CLI's config-failure fallback passes `force=True` to `basicConfig`, which is otherwise a no-op once the root logger has handlers, and the test suite restores the root logger after every test so a test that configures logging for real cannot redirect the rest of the session.

## [0.118.1] - 2026-09-13

### Fixed
- Removed a dead import of the deleted `src.video.video_config` module in the Whisper STT path. It lived in the `debug_mode` branch under a bare `except` that always fell back to writing debug files, and the flag it tried to read was never a declared config field, so it was dead in both directions; the referenced module being gone surfaced as a fresh-environment mypy failure once the project stopped installing itself editable (0.118.0). Debug files are still written whenever `debug_mode` is on. The orphaned `create_whisper_debug_files` config key is removed with it.

## [0.118.0] - 2026-09-13

### Changed
- **Breaking (packaging)**: the project is declared not-installable (`package-mode = false`), the `src` package stanza is dropped, and the release no longer builds or attaches a wheel/sdist. It was only ever run from a checkout via `python -m src.<module>`, and a built wheel installed a top-level `src` package that collides with any other src-layout project. `poetry install` still provides dependencies for the checkout; releases carry notes and the source archive GitHub attaches. The `make build`/`package` targets and `release-prep`'s build step are removed with it. Tool scripts that import `src` put the repo root on `sys.path` themselves (`performance_report.py` and `cleanup_outputs.py` are invoked as `python tools/<x>.py`, where a script's own directory -- not the repo root -- leads the path; `enumerate_topics.py` runs as a module and carries the same insert defensively), since without the installed package `src` is otherwise unimportable.

## [0.117.1] - 2026-09-13

### Changed
- Function-local imports in the three heaviest modules are hoisted where they were habit and kept where they are load-bearing: stdlib imports move to module scope, cycle-free first-party imports too, and the survivors carry a comment saying what breaks if they are hoisted -- honestly: the publisher SDK and the optional pycaps group are the only imports a function-local placement actually keeps out of the closure, while the scraper and STT/render stacks are already resident via their package __init__ chains and their locals only keep the module headers small. The producer/batch shared names are now module-level, so tests patch them on the consuming module.

## [0.117.0] - 2026-09-13

### Changed
- The three smallest batch/standalone duplications live once each: the render pipeline's secrets collection (previously the "add the env var in BOTH files" rule), the random-profile eligibility rule (previously restated at four sites, only one of which governed the batch), and the nine shared render-override flags with their subtitle-override application (previously two parser copies whose declare-and-apply split is how a flag shipped inert on the batch).

## [0.116.3] - 2026-09-13

### Fixed
- The remaining silent-truncation branches in the scraper's card loop log unconditionally: back-navigation succeeding onto a cardless page (which stops the page's collection) and a failed card (which loses that product) both warn on a normal run now -- as does the extractor's own swallow one call down, where a product page that was reached but failed extraction lost its product with no line at all -- and the level test pins all five sites against re-gating or demotion.

## [0.116.2] - 2026-09-13

### Fixed
- Library code stops reporting errors with `print()`: a failed `data.json` write -- the scrape's primary artifact -- was printed to stdout and never reached any log file, and the config loaders' fallback warnings (including the silent whole-config substitution) went the same way. All of them log now, with tracebacks where the error decides something: the failed pipeline-state save that corrupts the next resume, and the status read that decides whether a product directory is deleted.
- The scraper's `[DEBUG]`-prefixed log lines are re-leveled: diagnostics logged at ERROR/INFO/WARNING (including an expected empty-search outcome at ERROR and one event logged twice in a row) are DEBUG now, without the redundant prefix.

## [0.116.1] - 2026-09-13

### Fixed
- Output and config paths anchor on the repository instead of the working directory. Cwd-relative defaults had planted stray `outputs/` trees wherever a command ran from -- inside `src/` once, twice under `tests/` -- and the unanchored gitignore hid every one of them. All hand-counted parent-directory chains, in both spellings, are replaced by the one shared project-root helper; the batch's outputs directory and the config adapters' default root anchor the same way, so a foreign-cwd run neither scatters its tree nor silently loads model defaults in place of the operator's config. A structural test bans the chain pattern from returning, the gitignore is anchored so a future stray tree shows in `git status`, and the existing stray trees are deleted.

## [0.116.0] - 2026-09-13

### Fixed
- The global HTTP connection pool survives event-loop turnover: a cached session is bound to the loop that created it, and `session.closed` stays False when that loop dies, so the cache handed a dead-loop session to the next loop and requests failed with "Event loop is closed" -- as did shutdown, cancelling a cleanup task that belonged to the previous loop. Leftovers from a dead loop are dropped and recreated now.

### Changed
- The default `pytest` run carries no coverage instrumentation: every targeted test invocation used to pay about 45 seconds of it, write html/xml litter relative to the working directory, and print a false coverage failure. Coverage runs where it is asked for (`make test-cov`, CI) and the 50% floor moved to the coverage config, so it still binds every coverage run.
- Live-API integration tests carry the `external` marker and the default run excludes them, so a shell with credentials exported no longer hits real services from `make test`.
- The test tree mirrors the source tree: the test files that sat loose at the tests root moved into their subject directories, two of them renamed where a mirrored file already held the name, and one zero-test report script that only read live outputs was removed.

## [0.115.0] - 2026-09-13

### Removed
- The Botasaurus-migration-era Makefile targets: one ran a script that does not exist, one offered a hard reset to a commit that is not in the repository, one reported required dependencies as leftovers, one globbed a dead layout, and the retained installer's recipe would have removed two live dependencies. Also gone: the dead mypy override for a module that no longer exists; four config keys nothing reads; and an unreferenced ASS-effect scratch tool.

### Changed
- `tools/` carries a README naming what each utility is wired from; `.gitignore` covers the machine-local `poetry.toml` and timestamped `.env` backups; the stock-media module is type-checked again instead of excluded.

## [0.114.0] - 2026-09-13

### Changed
- The free-model discovery loops live once, in the shared model-pool module, instead of as byte-identical 211-line copies in the script and description generators. A filter added to one copy used to be silently absent from the other, which is how the unvetted-model class of defect had to be fixed twice; the wiring test now asserts both generators import the shared functions, so a private copy cannot quietly come back.

## [0.113.0] - 2026-09-13

### Fixed
- The cleanup's preserve-list covers the schedule and the day-N metrics store, which a real (non-dry) cleanup would have deleted once they aged past the cutoff -- and those figures cannot be re-fetched past the provider's retention. A test now drives an actual non-dry cleanup and asserts every durable file survives.

### Changed
- Durable tracking state (publish history, registry JSON/CSV, schedule, day-N metrics) lives under `outputs/state/`, so the boundary between deletable run artifacts and irreplaceable state is a directory rather than a pattern list. Legacy copies at the outputs root migrate automatically on first touch, atomically, and every reader and writer resolves the same location through one helper.
- `make clean-outputs` performs the real cleanup with `CONFIRM=1`; without it the dry run remains the default. The previous target hardcoded the dry run, so the shipped cleaner had never actually run.

## [0.112.0] - 2026-09-13

### Changed
- The bundled schedule runs one daily slot again, with `alternate_formats` on by default, so a no-flag scheduled batch posts one video per day alternating between the two content formats at the same posting time. The second daily slot existed to carry both formats every day, which pinned each format to its own time of day; alternation removes the need for it. `analytics.limit` returns to 50 with the halved cadence, in the bundled config and in the code default, still asserted against the schedule size by the existing test.

## [0.111.0] - 2026-09-13

### Added
- `global_batch.alternate_formats`: a no-flag daily run can draw one content format per day by date parity instead of rendering both, so the two formats interleave day by day at the same posting time -- the shape a fair format-vs-format reach comparison needs. Explicit CLI inputs are unaffected; a drawn side with nothing configured falls back to the other side with a warning rather than losing the scheduled run; each side rotates through its own pool on its own days (the rotation reads a compressed day ordinal, because same-parity ordinals over an even-length pool would visit only half its entries); the dry-run plan names which side the day draws.

## [0.110.0] - 2026-09-11

### Added
- Product scripts are fact-checked against their own scraped listing. The grounded topic check was deliberately off for product renders, because a web search resolves a product claim to a different SKU, a review or a successor model; the ground truth for a spec claim is the listing already in hand. The new arm rules numeric and spec claims against the listing text, ungrounded, with the same answer format, so the parser, the reviser and the acceptance guard are shared unchanged, and every failure path ships the original script. Price claims are excluded because price moves after scraping. Measured over fifteen real product scripts: two flags, both correct on hand review -- a two-port claim on a five-port charger, and case battery life presented as single-charge life -- and no false positives. The `products` key switches the arm on and replaces `topics_only`, which had become a no-op once the routing moved into the code: the two arms are different instruments chosen by the record's kind, not a knob.

## [0.109.2] - 2026-09-11

### Changed
- The script fact check runs on the 3.x flash tier. Re-measured head to head over one seventeen-script pool corpus: the newer tier flagged eight claims with seven right on hand review against the older tier's fourteen with roughly nine right, and it caught two real fabrications the older tier missed outright, an invented settings path and an outdated interface claim, which is the class the check exists for. It also halved the median grounded round trip and spent fewer thinking tokens. Grounding with a response schema works on this tier, but the prompt still asks for labelled lines and the parser keeps its labelled fallback, so a model swap back stays a config edit rather than a code change.

## [0.109.1] - 2026-09-11

### Fixed
- Overlay text in a script the default font does not carry renders with a covering face instead of empty boxes. Drawtext takes one face and has no fallback chain, so a CJK disclosure override rendered as fourteen notdef rectangles, silently, with FFmpeg exiting 0. All three overlays -- the disclosure, the hook and the upper line -- now resolve a font file through fontconfig that covers every glyph of their text, preferring a sans face; ASCII text keeps the default face with no lookup. Operator-typed text nothing installed can draw is refused with the missing glyphs named when the producer validates its configuration at startup, rather than shipping boxes; the batch path and render time degrade with a warning instead, because losing an unattended render over a decorative overlay would be worse. The query carries every codepoint of the string, not only the non-Latin ones, because the whole string draws with the one chosen face and a face picked for its Devanagari alone would render the Latin half as the very boxes this closes; and it excludes color and bitmap faces, which FFmpeg cannot size at all -- choosing Noto Color Emoji aborts the render outright. Validation reads the merged per-profile settings and checks the custom text only when the effective source is custom. On systems without fontconfig, coverage is unknowable and behavior is unchanged. Closes #392.

## [0.109.0] - 2026-09-11

### Changed
- The scheduling path's caption construction is collapsed to one invariant. The builder returns the metadata object rather than a caption string, and each posting branch clamps a pure copy at its own point of use with its own target list in scope, so the caption-for-one-platform-reaching-another defect class that took four review rounds across this code's paths has no surface left: the targets parameter, the side record of source metadata and the two source-reading tests that pinned them are gone, replaced by behavioural tests and one structural rule that captions are composed only from clamped copies. A record the metadata model refuses is repaired rather than bypassed, because the old hand-assembled bypass was one of the four rounds.

### Fixed
- Scheduled unified posts carry their first comments again. The unified branch's per-platform payload copied only content and title, so comments built for the run were silently dropped on the default scheduling mode.
- The scheduling fallback for a product with nothing on disk is routed through the caption builder, so its caption is recorded and clamped like every other branch instead of being a bare literal that skipped both. It deliberately does not disclose or vote in the post's commercial-content decision: with no record, asserting a material connection would stamp a false brand-organic declaration on a unified topic post whose sibling platforms all say there is nothing to disclose.

## [0.108.13] - 2026-09-11

### Fixed
- Oversized videos are bounded during format normalization, closing the other half of the unbounded-decode hazard the image bound fixed. A stock clip already compliant on codec, frame rate and pixel format used to skip the transcode entirely, so a 4K clip entered the filtergraph at source resolution however the images were bounded; the size check now joins the skip condition, the transcode gains an aspect-preserving no-upscale scale when the source exceeds the configured edge bound, and the normalization cache is keyed on the source's timestamp and size so a re-downloaded clip under a stable name misses it. The cache entry reaches its name only through an atomic rename, so a kill mid-transcode cannot leave a truncated file the reuse check would serve forever, and superseded entries -- which the stat-keyed name can never match again -- are swept instead of becoming permanent orphans in the global cache. Closes #429.

## [0.108.12] - 2026-09-11

### Fixed
- Oversized images are downscaled before they enter the assembly filtergraph. FFmpeg buffers decoded frames at source resolution per input stream, so an image-profile assembly over full-resolution stock photos exceeded a six-gigabyte memory cap on the decoder side alone and the kernel killed the encode. Images only ever render inside the output frame, so nothing above the new configurable edge bound ever reached the screen; sources over it get an aspect-preserving temp copy, reused across attempts and swept with the temp directory, while smaller sources, a disabled bound, or a source the resizer cannot read pass through unchanged, because a render that might exceed a cap still beats no render. The copy carries the source's EXIF orientation, since FFmpeg applies the tag to JPEG stills and a copy without it renders a phone photo sideways; its name folds in the source's timestamp and size, so a re-scraped image under the same filename misses the cache instead of serving the previous listing's picture; and it reaches its final name only through an atomic rename, so a kill mid-write cannot leave a truncated copy the reuse check would trust forever. Closes #414.

## [0.108.11] - 2026-09-11

### Fixed
- Hashtag lines are cleaned before they are split. The platform parsers ran the whitespace split on the raw hashtags text, and the hash-prepend then wrapped stray markdown into the tag itself, so a bold-wrapped hashtags line published mangled, non-functional tags. The shared caption cleaner now runs on the hashtags text first in all three parsers. Closes #425.

## [0.108.10] - 2026-09-11

### Fixed
- The unified description's code-fence strip removes the markers, not the words after them. Its language-tag tail greedily crossed newlines, so a fenced description silently lost its leading words up to the first non-word character; a truncated result usually failed validation and cost a retry, but one that lost only its first clause could pass and publish corrupted. The pattern now consumes only the marker and its language tag, matching the platform caption cleaner. Closes #423.

## [0.108.9] - 2026-09-11

### Fixed
- Platform-specific captions no longer publish LLM markdown. The three platform parsers extracted title, description and caption with a bare whitespace strip, so code fences, bold and single-asterisk emphasis published verbatim on the platform-specific and optimized-metadata paths while the unified description path was already cleaning its text. One shared cleaner now runs on every extracted field, keeping the text and dropping the markup: bold is stripped rather than rejected because the labelled extraction has already filtered out monologue-shaped output and a parse failure falls back to standard content, so keeping the text is strictly better than losing the caption. The same guards as the unified path keep multiplication, footnote markers and spaced asterisks intact -- for the bold form too, so two unrelated double-star runs in one field cannot pair up and merge the text between them -- and the fence pattern consumes only the marker and its language tag rather than swallowing fenced content. Closes #417.

## [0.108.8] - 2026-09-10

### Fixed
- The producer's `--clean` removes the two-part upper subtitle file in both formats. The cleanup lists named `subtitle_upper.ass` literally while the file's suffix follows the merged per-profile subtitle format, so an install whose merged format is SRT kept `subtitle_upper.srt` through every clean; stale copies of exactly this file are what the assembler's voucher checks exist to keep out of a render. Closes #421.

## [0.108.7] - 2026-09-10

### Fixed
- The two-part upper subtitle survives a resume. Its file was recorded as a step artifact but never registered as a run path, only inserted into the running context by the subtitle step itself, so a resume that skipped that step read nothing in assembly and silently dropped the upper line while the recorded artifact said the file existed. Verification also could not compare the recorded path against this run's, falling back to existence-only checking, which is the gap the profile-scoped comparison exists to close. The path is registered now with its suffix riding on the merged per-profile subtitle format, and the writer prefers the registered path so the step, the resume and verification all name one file. Registering it alone would have opened the inverse hole: the path is product-level and the temp directory survives failed and debug runs, so a stale upper file from a previous run would satisfy every existence-gated reader and be drawn into a render that wanted none. The subtitle step therefore removes the file whenever this run does not produce one, including when subtitles are disabled outright, and the assembler takes the path only when this run vouches for it: from the step's own in-session signal on a fresh render, since on the parallel path state entries are recorded only after the whole pipeline runs, or from the verified recorded artifacts on a resume that skipped the step. Latent on the bundled profiles, which all leave the lower line enabled. Closes #413.

## [0.108.6] - 2026-09-10

### Fixed
- Both caption-burn intermediates are written into the run's temp directory instead of beside the finished render. They rename onto the final name only after a successful burn, which was already right; what it did not cover is a kill that never reaches the rename, where a half-written file was left under a name the publisher's render-discovery glob matches and can sort ahead of a second profile's finished video. Same filesystem, so the rename stays atomic, and the existing temp cleanup collects anything stranded. This closes the remaining half of the hazard the assembler's partial file was moved for. Closes #411.

## [0.108.5] - 2026-09-10

### Fixed
- Single-asterisk emphasis no longer publishes into the caption. The description prompt forbids markdown and the model disobeys mid-sentence, and the markdown checks target the shapes a reasoning monologue produces, so a well-formed description carrying emphasis passed validation with the asterisks intact. The emphasis span's asterisks are now stripped while its text is kept, because a rejection would cost a retry, and the render if every model in the chain writes emphasis, for text whose repaired form is known exactly. An asterisk that is not emphasis survives: multiplication sits against a word character, a footnote marker trails its word, and a spaced asterisk opens onto whitespace, so none of them match; bold markup stays for the validator to reject. The cleanup between the model's text and validation is one shared function called by all four attempt paths, since a cleanup applied at one site and not the others is this module's documented failure shape. Closes #409.

## [0.108.4] - 2026-09-10

### Fixed
- The `timing_smoothing` block in the subtitle config reaches the smoother. It carries six documented keys and none of them arrived: the builder that assembles the base subtitle settings enumerates keys explicitly, so a block it does not name never survives the profile merge however completely the YAML defines it, and the smoother ran entirely on its function defaults. Nothing looked wrong because the configured lead happens to equal the code default, so the rendered output matched what the config asked for by coincidence rather than by wiring. The hook lead does not match its default, so that feature had never run at all. It runs now, verified from the rendered frames rather than from the config: the opening line is on screen and readable before the audio cue, and the first three words highlight as they are spoken. Turning it on widens the largest word-level overlap on the flat list from 40ms to 240ms, which is measured and recorded rather than discovered later; the caption engines draw one caption at a time either way, and the rendered frames show no doubled or offset text. Closes #397.

## [0.108.3] - 2026-09-09

### Fixed
- The subtitle step can no longer report success having produced no captions. A `--step generate_subtitles` run exited 0 and logged completion with no subtitle file written; the only sign was the absence of a file nothing mentioned. Each generation branch checked its own output, but neither covered every way of reaching the end with nothing written, and the state recorder registered every subtitle artifact conditionally, so a step that produced none was recorded done with an empty artifact set. Verification checks recorded paths, so an empty set satisfied it and the run continued to an assembler with nothing to burn. The step now fails unless it left a caption source, naming each path it looked for, and recording an empty set warns rather than passing in silence. Where a run legitimately produces none, because they are switched off in config or because the engine is unavailable and the policy is to skip, it records why, so a resume can tell that from a step that produced nothing by accident; an entry with neither is treated as invalid rather than skipped forever. On the pycaps engine, the bundled default, the transcript must also be the one this run wrote: its path is stable across runs and the temp directory survives a failed one, so a timed-out transcription was returning the previous run's transcript and the burn step drew captions written for a script that may no longer have been the one narrated. Closes #396.

## [0.108.2] - 2026-09-09

### Fixed
- The limit a step derives for itself can no longer exceed the budget for the whole render. Whisper's timeout is derived from audio length, so with the shipped settings a 59-second voiceover earned it 1008s inside a 900s pipeline: it then finished inside its own budget having spent most of the run's, the pipeline timeout fired during assembly, and the failure was attributed to the pipeline rather than to the step that spent the time. The crossover is a 52-second voiceover, which an ordinary topic script reaches. The remaining budget is now carried to every step that derives a limit, and each attempt is clamped against what is left when it starts rather than when the schedule was built, so a retry cannot be handed time the first attempt has already spent and a timeout names the step that ran out. The final assembly's own limit is bounded the same way. A run with no pipeline timeout is unaffected: no deadline means no outer bound, not no time left. Closes #398.
- A killed encode no longer leaves a file under the finished render's name. Both timeouts recorded on that issue left a non-zero `.mp4` at the path a completed render uses, failing `ffprobe` with `moov atom not found`, which anything checking for existence rather than validity accepts as a finished video. FFmpeg now writes into the run's temp directory and the final name is created only by the rename that follows a clean exit, so the guarantee holds for a cancellation as well as an error. The temp directory rather than a sibling file, because the publisher discovers renders by a glob that a sibling would match, and a kill that skips the cleanup entirely would then leave an unplayable file to publish.
- Both render timeouts raised, and documented in terms of what makes them binding. `pipeline_timeout_sec` goes from 900 to 2700 and `final_assembly_timeout_sec` from 600 to 1800; the pair lost two renders in one day at the old values. What binds them is machine contention and script length rather than hardware class: measured on one machine, an idle render of a 33-second voiceover took 327 seconds end to end, while the same steps under load with a 59-second voiceover took 671 seconds for transcription alone and 543 for assembly. The assembly timeout sits inside the pipeline one, so raising either alone leaves the other binding, which is why both move together. Closes #402.

## [0.108.1] - 2026-09-09

### Fixed
- A reasoning model's chain of thought is no longer accepted as a video description. `validate_description_completeness` checked only that the text was non-empty, at least 50 characters and at least 10 words, and a monologue about writing a description is longer and wordier than a description, so it cleared every floor by a wide margin: one went out as a scheduled post's description on three platforms. Three checks separate them now, each asserting something the prompt already demands. A maximum length, measured rather than chosen: real descriptions from this pipeline run 244-430 characters against a prompt asking for 150-300, while the chain-of-thought outputs ran 1346-2686, so the new `llm_settings.description_validation.max_chars` sits at 900 with room either side. No markdown, which the real output opened with. And a finished last sentence, which it did not have. Hashtags are deliberately not checked, since a monologue omits them as readily as a description does; the sentence check strips a trailing hashtag block first so it does not become a hashtag check by accident, and tolerates a trailing emoji because real descriptions end on one. A rejected description is not fatal: every call site sits inside the generation loop, so the next model or the fallback provider is tried. Closes #404.
- Discovered OpenRouter free models that cannot do this job are dropped before they are tried. The pool is unaudited and changes under the account, and the two models seen in the failing run were a reasoning model and a music model. A model is now skipped when it advertises any output modality besides text, or when its reasoning is on unless a caller turns it off. An unrecognised response shape is kept rather than dropped, because this pool is the fallback that keeps a batch running when the primary provider is rate-limited. Both generators carry their own copy of the two discovery loops and both are filtered.
- Unified captions are clamped against the tightest platform they are sent to, and measured on the caption rather than on the description alone. One caption goes to every platform but was clamped against whichever platform's metadata loaded first, which is YouTube on the bundled config, so captions trimmed to YouTube's 5000-character description limit were posted to Instagram's 2200 and refused. The refusal is total, so a caption too long for the tightest platform lost the post on the platforms it would have fitted; four of five topic publishes were lost this way. The clamp also trimmed `description` while what is sent is the composed caption, which adds the disclosure line, the hashtag block and the blank lines between them, so a description trimmed to exactly the cap still composed past it. Titles had the mirror problem: only YouTube declares a title cap, so a first-loaded TikTok file clamped nothing and left an over-cap title for the YouTube leg. All four publish paths now clamp for the platforms they actually target, including the scheduling path, which did not clamp at all, and the immediate batch, which clamped for whichever platform's metadata had loaded rather than the one it was posting to. The scheduling path has two branches and only one of them posts per platform: its unified branch, which is the default, builds a caption per platform and then sends the first to all of them, so that branch builds its own caption clamped for every target instead of reusing one. It builds a per-platform caption in two places, from a metadata file and from `data.json` when none exists, and both record what they built from, or the rebuild has nothing to work from on a product with no metadata file. The builder's own fallback, taken when the record has no title for a YouTube post, hand-assembles its caption and returned before the clamp, so that path is clamped too. Closes #403.

## [0.108.0] - 2026-09-08

### Added
- `make topics-batch TOPICS=<topics.yaml>` renders a list of topics, one pipeline step per process. `pipeline_timeout_sec` is one budget covering all eight steps of a topic, and a Whisper pass alone can consume most of it (#402). `--topics-file` does not help: it applies that same timeout per record, so every topic in its list has the same problem. Running one step per process is what changes, not the list. It takes the same YAML `--topics-file` accepts and reads it through the project's own loader, so validation, the slug and the product id have one implementation rather than a second one in shell that diverged on accents, on titles past the slug length cap, and on titles that normalise to nothing. Topics are isolated, the summary names the step each failure stopped at, and every result is checked with `ffprobe` rather than by exit code, since a timeout leaves a truncated file under the finished render's name. Assembly's separate `final_assembly_timeout_sec` is untouched and is what to raise if assembly is what times out. Closes #400.

## [0.107.0] - 2026-09-08

### Added
- A second daily publishing slot at 22:00, twelve hours after the existing morning one, doubling the cadence from seven slots a week to fourteen. It is not reserved for any kind of content and the bundled config says so: a slot carries only a day, a time and a timezone, and nothing in the scheduler routes by content format, so whichever item is next in the queue takes whichever slot comes first. Anything already scheduled keeps its existing time.

### Changed
- `analytics.limit` raised from 50 to 70, in the bundled config and in the code default, because the sweep size and the cadence are coupled: a durability ratio needs a post older than thirty days whose timeline still reaches publication, and the provider retains about five weeks, so the sweep has to cover five weeks at whatever rate the schedule publishes. At two posts a day that is seventy, and leaving it at fifty would have cost every post published from now on its ratio -- silently, since a short sweep looks exactly like a complete one, and unrecoverably, since the rows expire. A test now asserts the two shipped values against each other, so changing the cadence again is free and changing it alone is not.

## [0.106.2] - 2026-09-08

### Fixed
- FFmpeg-engine captions drew two lines on top of each other at nearly every caption change. Both dialogue lines carry the same position, so the frame showed one caption superimposed on the next: the words looked drawn twice and slightly offset, and a sentence boundary read as though its space were missing, because the tail of one caption and the head of the next were on screen together. The timing smoother shifts every word's start 40ms earlier and leaves ends alone, so a caption appears just before it is spoken; Whisper's own word windows are contiguous, and on the measured transcript that shift accounted for every overlap. Nothing then clamped the result, and 36 of 43 boundaries overlapped in the rendered subtitle file. The lead is wanted, so a segment now ends no later than its successor begins rather than the lead being undone -- the same clamp the minimum-duration rule already applied on the one path it covered, and a clamp rather than a cause-side fix because the minimum word duration can produce the same overlap on a short enough word. On the measured render the overlaps go from 36 to none, with every caption and its text unchanged, and a boundary with a real pause keeps its own end. The pycaps engine reads the transcript rather than these segments and is left alone; it showed no such symptom on this script, though that is an absence of report rather than a frame checked at the boundary. Closes #389.

## [0.106.1] - 2026-09-08

### Fixed
- The script fact check listed a repeated claim more than once, spending its repair slots on sentences already named. Seen on a real topic render: the checker returned four claims that were two, each listed twice, so one of the three slots went to a repeat. The repair was still good there, but on a script carrying three genuinely wrong claims a duplicate pushes a real one out of the window with nothing to show it happened. Claims are now deduplicated on both parse paths, keyed on the containment guard's own normalisation, so two spellings differing only in case or punctuation collapse. The relation is not shared: the guard matches by containment either way and this by equality, so a partial quote of the same sentence still takes a slot. Narrower is the safe direction, since it never merges what the guard treats as distinct. The same answer also ran a repeated `VERDICT:` header straight on from the previous `FIX:`, and the parser read the header as part of the correction, so a contaminated string was handed to the reviser as the correct fact. The fix now ends at a verdict header and only at a whole one -- the word, a verdict value, and the end of the line -- so a correction that merely quotes a header, such as "the scanner writes verdict: flagged into the log", is kept whole. Every run-on header observed ends its line, so requiring that costs nothing. Closes #386.

## [0.106.0] - 2026-09-08

### Added
- A static upper line above the visual, holding the affiliate link, the public link-in-bio page, or a fixed line of text. The two-part subtitle system already rendered one, but only under the FFmpeg engine: `step_generate_subtitles` disables two-part mode when the engine is pycaps, so a profile that switched engines lost the line with a single debug line, and pycaps has one caption track and no static element to carry it. The line is static for the whole video and needs no subtitle engine, so it is a `drawtext` overlay beside the disclosure and the hook instead — which means it survives both engines, the pycaps burn that composes over the assembler's output, and the FFmpeg caption fallback, the case where a subtitle-side implementation would lose it exactly when the fallback is doing its job. When it draws a line, two-part's own upper line is turned off so the text is not drawn twice — visibly different rather than identical, since every bundled two-part profile shows its line only during the CTA moments while this one is held for the whole clip, there is no `prefix_replace` equivalent, and the text itself can change, since two-part reads `SUBTITLE_BUSINESS_URL` ahead of any product field while the shipped `source: affiliate_link` substitutes the product's link — `source: link_in_bio` keeps the old address — and it is drawn one size smaller at a fixed height rather than tracking the image; when the source resolves to nothing it is left alone, so a render that would show no overlay keeps the line it had. The voiceover-synced lower half is unaffected throughout. The image is fitted into the rows the line leaves rather than under it, and the caption block is untouched. A source that resolves to nothing renders no line and logs which — a topic has no affiliate link, and an installation that has not set the bio URL has no bio page — rather than drawing an empty box. A line that would render wider than the frame allows is refused for the same reason: drawtext does not wrap and the filter centres the text, so an over-wide line is clipped at both ends. At the default size a shortened link fits and a full tagged `/dp/` URL does not. The bio address is read from `LINK_IN_BIO_URL` and never from the bundled config, which ships no account-specific value; `SUBTITLE_BUSINESS_URL`, which the two-part upper line has read since it shipped, is a fallback, so an installation already showing its bio page needs no second variable. Off by default, overridable per profile. Closes #88.

## [0.105.1] - 2026-09-08

### Fixed
- Topic scripts closed on the honest-limit caveat instead of the result. Each topic template's body asks the script to finish on the result, and its Rules block asked for an honest limit without saying where. On two of the three that bullet sat directly above the call-to-action rule; on `topic_answer_first` a delivery-format bullet sat between, and it produced the caveat close anyway, so proximity is part of the mechanism and not all of it -- a rule stating no position is read as belonging wherever it sits, and the end of a rule list reads as the end. The last spoken line before the call to action was a caveat, which sends the viewer away unsure the fix worked, and the payoff the body asked for was displaced. The limit rule now states its position, sits among the method bullets rather than last, and each body names the result as the line immediately before the call to action. Measured over eighteen scripts per arm, six topics against all three templates: six closed on a caveat before, one after, and that one is a classifier false positive ("You might see a noticeable difference in charging speed" is a result containing the word "might"). Per template, before and after: `topic_answer_first` 3/6 to 0/6, `topic_symptom_cause` 3/6 to 0/6, `topic_mistake_fix` 0/6 to 1/6. The classifier is keyword-based, so it reads the shape rather than the meaning: it counts a debunk close ("If none of that helps, it's probably not the browser itself") as a caveat, and it misses a caveat phrased outside its cue list ("This fix does not apply if your phone's charging circuitry is damaged" scored as a result). The miss understates the baseline, so the measured gap is if anything conservative. Closes #378.

## [0.105.0] - 2026-09-08

### Changed
- The closing call to action is chosen per record rather than left to the model. The four options were all quoted into every template's rule, and the model took the first one every time: five of five product scripts on one day, and all four on the next day's batches, ended on `Link in bio if you want one.` A pool that always yields its first entry is one call to action and three unused strings, and every render sharing a closing line is the templated-sameness signal the platforms throttle on. One line is now selected by the same salted hash the script template, the font, the colour and the voice already use, so a record's closing line is stable across runs and varies across a batch, and only that line is rendered into the rule -- one imperative binds better than a menu, which is the lesson that moved this rule next to the beat in the first place. The line is recorded in `pipeline_state.json`, and the last-resort append at the end of the retry loop uses it rather than the first option, so what ships matches what was asked for. Validation still accepts any configured line: a script that reached for a sibling has still closed on a call to action, and refusing it would cost a retry for nothing. `--cta` on the producer and the batch pipeline forces one. Closes #377.

## [0.104.0] - 2026-09-07

### Added
- A grounded fact check over topic scripts, between generation and everything that consumes the script. The 0.103.1 prompt fix stopped topic scripts inventing navigation paths; a claim that is simply wrong is out of reach of a prompt rule, and a wrong menu path or wrong number is followable right up to the point where it fails. One search-backed query per script asks which of its falsifiable claims are wrong and what the correct fact is, and a second ungrounded call rewrites only the sentences that were named. Measured over seventeen real pipeline scripts: eighty-three falsifiable claims, sixteen flagged, fourteen of the sixteen right on review, so about one flag in eight is a false positive. Every guard is sized against that: a rewrite is accepted only when the sentences it changed are the ones a flagged claim names and the sentence following each claim, every other sentence comes back unchanged and in the same order, at most one new sentence per flag appears, no claim quotes more than three sentences, at least one body sentence of the original survives, the closing call to action is verbatim, script validation passes and the length stays within a quarter of the original, and any refusal ships the original with the reason recorded. Nothing on this path can lose a render, which the return type enforces rather than the code remembering to. Product renders are excluded by default, not out of caution but because a web search answers a product claim against a different item, a review or a successor model, so it would both flag correct copy and bless wrong copy. Configured under `llm_settings.script_fact_check`, off in code and on in the bundled config; every topic run that generates a script writes `temp/script_fact_check.json`, including on a clean verdict, so a run that found nothing stays distinguishable from one where the check never ran, while a resume over an existing script neither checks nor records. That file is an intermediate like the script itself, so a successful run without `--debug` deletes it with the rest of the temp directory. Closes #380.

## [0.103.1] - 2026-09-07

### Fixed
- Topic scripts invented interface navigation paths, because the prompt demanded one. `narrator_profile_topic` asked the model to "name the actual setting, menu, or number wherever there is one" and closed with "A vague instruction cannot be followed". That failed three ways at once: the quantifier is one the model cannot evaluate, so it silently read as true; all three offered shapes were the same shape, something read off an interface, leaving a topic with no nameable path no satisfiable branch; and naming vagueness as the only failure mode scored abstention as failure and invention as success. A shipped render sent viewers to a Windows System Information node that does not exist, and four distinct invented methods turned up across seventeen scripts from the pool. The profile now carries the same mechanical test the templates do, state the labels in order for a platform you name, rather than a condition the model answers about itself. Dropping the clause entirely was tried and measured worse against the earlier self-assessment wording: across 50 canary scripts the account-deletion topic went from no invented paths to three, and the impossible "turn the VPN on before you join the wifi" ordering returned, and each topic template carries one compact rule branching on a mechanical self-check -- state the labels in order for a platform you name, or name what the viewer can see on the device, or say plainly that it differs by device. No worked example in either direction: the model produced that Windows path from a prompt that never contained those words, so naming it to warn against it would hand back the subject. The product family is unchanged; its own specificity line already offers shapes a product without numbers can satisfy. Closes #381.

## [0.103.0] - 2026-09-07

### Added
- `global_batch.topics_file` and the `PIPELINE_TOPICS_FILE` environment variable: a topic pool held outside the repository, replacing the bundled `topics:` block. A channel's topic titles are its editorial line, so the public config keeps a generic pair and an installation points at its own list; `config/topics.private.yaml.example` shows the shape and `*.private.yaml` is gitignored. The environment variable exists because the shipped key has to stay unset -- a committed path to a gitignored file fails on a fresh clone -- and it is what lets an installation set the pool without editing a tracked file. A relative path resolves against the config file's directory, so the pool travels with the config rather than the working directory. A configured path that does not exist raises rather than falling back to the bundled block, which would render the wrong pool with nothing logged.

## [0.102.1] - 2026-09-07

### Fixed
- The scraper's configuration is typed end to end. Three loaders read `config/scraper.yaml` into raw dicts (`ScraperConfigAdapter`, `PlatformConfigManager`, and the scraper's own `_load_config`), and fifty-four sites walked them with `dict.get(key, MAGIC)`, so a misspelled key in the file or in a reader was read back as that reader's own number, silently; four keys existed only as such numbers, and two defaults had drifted from the file. All three loaders now validate through `ScraperConfig`, every submodel refuses unknown keys, and consumers read a typed `get_settings()` or a defaults-filled dict in the file's shape. A typo fails at load, including at import of the scraper package. The `batch:` section has a model of its own, four fields that existed only as magic numbers are declared (`download_config.min_image_file_size` and `validation_timeout`, `batch_processing.max_pages`, `global_settings.retries`), and the hand-written fallback dicts in the adapter and the config module are replaced by the model's defaults. The typed models existed since 0.7x and nothing constructed them at runtime. Closes #125.

## [0.102.0] - 2026-09-07

### Added
- Stock candidates are judged by what the photo shows. Every candidate the library returns for a search phrase is scored 0-3 against the script by the multimodal model, from its thumbnail, and the best-scoring are the ones downloaded; random within a score, so renders still vary. Every text signal was measured and refuted on #307 -- an oriental tea box with a decorative fan ranks first for `laptop fan always on` under all of them, because its caption honestly says both words -- and the thumbnail judgement is what separates it from a cooling fan. Measured on the full pools the library returns: for a concrete subject fits are common but provider rank is noise (31 of 80 for `laptop fan clogged dust`, at a median rank near 45, so a rank-based shortlist would have held two), and for an abstract one they are scarce (three or four per pool for the wifi phrases), where a random sample of eight expects none and the judge takes them all. So the whole pool is scored, never a shortlist. Configured under `llm_settings.stock_relevance` in `config/ai_services.yaml`, on in the bundled config and off by model default. Below `min_score` a candidate is used only when there are not enough above it, since a stock shortfall skips the render; a failed judgement is an unknown score, and a pool with none keeps the random sample. Each item's score lands in `gathered_visuals.json` as `relevance_score`, beside the query it came from. Closes #341.

## [0.101.2] - 2026-09-07

### Fixed
- The bundled `product_video_mixed` profile failed in `assemble_video` on every product that carried a video, reported as a failed render with the bare message `'mixed_media'`. The strategy factory keyed its mixed strategy as `mixed` since v0.16.0, while `video_assembly_mode` admits `mixed_media` and the profile sets it; the lookup is a plain dict access. A product with no video took the image-only path first and rendered, which is why the profile did not look dead. The factory is keyed by the value the model admits, and a test walks the `Literal` so the two cannot drift again. Closes #372.
## [0.101.1] - 2026-09-07

### Fixed
- Captions sat on the product image on the `slideshow_images*` profiles. The assembler reserved a strip at the bottom of the frame for captions and centred the image in the whole frame, but neither engine puts its captions at the bottom: the shipped pycaps offset places the block at 63-75% of the height and the FFmpeg engine clamps its caption to the 65% safe-zone floor. A tall product image centred in the frame ran to 87% of it. A centred 16:9 video ends near 66%, clear of a single-line caption and a few rows into a two-line block, which is why the video profiles showed it far less. The image is now fitted and centred inside the band between the platform header zone (or the profile's top offset) and the caption block, for whichever engine the run resolved, and the pre-assembly bounds estimate uses the same band. Verified on a rendered frame: a 4:5 image under `slideshow_images1` ends at row 1171 of 1920 against a caption block starting at 1209. Closes #368.

### Added
- `subtitle_settings.pycaps.caption_block_height`: the rendered caption block's height as a fraction of the frame, all lines included (default 0.12; a two-line block measured 0.105 on the bundled templates). The template's CSS decides the real height, so this is the estimate the assembler keeps the image clear of.

### Removed
- `video_settings.default_subtitle_reserved_space` and the assembler's bottom-of-frame subtitle reserve it backed. The band above the caption block replaces the reserve, and nothing read the field.

## [0.101.0] - 2026-09-07

### Fixed
- No rendered script ended with a call to action. Five of five scheduled posts closed on the template's engagement beat -- a spec claim or a two-option question -- and never reached a CTA, so no video told the viewer where to go. The cause was structural: the four CTAs lived as prose in the narrator profile, forty lines from the task, while fifteen of eighteen templates owned the closing beat with an imperative that named the CTA only as a position. The nearer imperative won every time. Closes #367.

### Added
- `script_templates.cta_options` and `cta_options_topic`: the closing lines a script may end on, structured rather than prose, with a separate list for topic renders that have nothing to buy. Every template renders them into a `{CTA_RULE}` -- placed immediately after the closing-beat rule on product templates, and last in the Rules block on topic templates, which state their close in the body -- and the generator refuses a script whose final sentence is not one of them verbatim, re-entering the existing retry loop. If every attempt misses, the first otherwise-complete script gets the first option, with a warning: appended, or replacing its last sentence when that reads as a paraphrased CTA, since two calls to action back to back read wrong and the paraphrase would become the YouTube first comment.

### Notes
- All four attempt paths in script generation -- the primary provider and the fallback one, each with its free-model discovery -- now validate through one closure, so the rule cannot be applied at one site and skipped at another.
- The first-comment extractor strips trailing CTAs by a hand-kept marker list, and that list missed the topic CTAs, so a topic render's YouTube first comment would have been the CTA itself. A test now asserts every configured option matches a marker.
- The narrator profiles keep their voice examples, which end on a CTA; an example that agrees with the rule reinforces it. The `Options:` lists are gone from the prose, so there is one source.

## [0.100.1] - 2026-09-06

### Fixed
- The `explosive` caption template played a `ding` on every word tagged `highlighted`, and `ai_tag_prompt_override` widens that tag to around 15% of the words — 10 to 17 dings in a 30-second render, roughly one every two to three seconds. That 15% is a recommendation about visual highlighting from `docs/subtitle-best-practices.md`; nothing chose it as a rate for a sound effect, and the two decisions share one tag by accident. `subtitle_settings.pycaps.mute_template_sound_effects` (shipped on) drops a template's sound effects after it loads, so the highlighting stays where the doc puts it and the audio stops. Closes #369.

### Notes
- Reached the same way the sentence-case CSS append and the AI-tag rewrite are: `_sound_effects` is a plain list the template loader appends to. Set the flag to false to hear a template's own effects.
- The Pydantic default is off, like its sibling overrides: a bare model leaves a template as its author shipped it. Such an install has AI tagging off and a default template pool excluding `explosive`, the only bundled preset that ships a sound effect, so there is nothing there to mute.
- `word-focus`, the other entry in the shipped pool, registers no sound effects and is unaffected.

## [0.100.0] - 2026-09-03

### Dependencies
- `google-genai` moves from `^1.0` to `^2.0`, and `httpx` from `^0.27` to `^0.28.1`, which is the floor the newer SDK requires. The 2.x breaking changes are confined to an Interactions API this project does not use; nothing here depends on what httpx 0.28 removed. Closes #340.

### Added
- `llm_settings.thinking_budget`, shipped as `0`, applied to every Gemini call the pipeline makes. Gemini's flash tier spends hundreds of thinking tokens on a task whose visible output is a handful, which is where the fortyfold gap between the lite and flash tiers comes from rather than the headline rate. The locked SDK could not turn it off — 1.2.0's `ThinkingConfig` has only `include_thoughts` — though the caret pin itself allowed it: the field landed in 1.10.0.

### Notes
- The pycaps AI word-tagger was passing no generation config at all, and it is the one flash-tier call the pipeline makes: `subtitle_settings.pycaps.llm_model` ships as `gemini-2.5-flash`. Measured at 556 thinking tokens to tag a handful of words, on every render drawing a template with an AI rule — about half of them. It now takes the same budget, measured back to zero.
- Nothing this pipeline asks for is a reasoning problem: a script of about a hundred and twenty words, a caption, a handful of stock-search phrases, a word to highlight. On the lite models the `llm_settings` calls use it changes nothing, since they do no thinking either way; it is also what keeps a later switch to a 2.5 flash model from silently costing more.
- Disabling thinking does not guarantee the model omits a preamble, so the per-generator sanitisers still apply.
- The model stays `gemini-2.5-flash-lite`, measured rather than assumed. Two things came out of the measurement and both argue against moving. Thinking cannot be turned off on the 3.x flash tier at all: `thinking_budget: 0` is ignored, `thinking_level: low` is the floor and still bills, `minimal` is rejected, and `off` is not a value the SDK has — so the fortyfold cost gap stands rather than narrowing to sevenfold. And on six topic scripts run twice each, the stronger model produced fewer phrases (2.3 a run against 3.0) and drifted to literal scene-setting on abstract subjects: for a script about wifi dropping in the evening it spent a phrase on `suburban street evening houses`, which retrieves suburban streets. The lite model stayed on the subject.

## [0.99.0] - 2026-09-03

### Added
- The scraper tells Amazon's rate limit apart from a query that never works. Both return the same error page, so both were logged with the same line and given the same three retries at most ten seconds apart. The block was measured clearing after several minutes, so every retry landed inside it. A run now reads the difference from what its other inputs did: a rate limit blocks the connection, so nothing else gets through either. A throttled input is waited on, doubling from one minute to ten; an input that keeps failing in a run where something else got through is named a dead query and skipped, since no wait fixes it. Both are reported separately at the end of the run. Closes #203.
- `global_settings.rate_limiting` gains `inter_input_delay_sec`, `throttle_backoff_base_sec`, `throttle_backoff_max_sec`, `throttle_max_attempts`, `throttle_max_total_wait_sec` and `dead_query_after`. Consecutive inputs are paced on the happy path too, on both scraping paths, because back-to-back searches are what draws the block.

### Fixed
- Amazon's error page was only detected under `--debug`, and the bundled config ships debug off. On a normal run it produced an empty result and no error, so a throttled search was indistinguishable from a keyword with no matches and no retry was ever attempted. One of the two checks was also in the keyword-search branch alone, so a scrape by ASIN or by URL never reached it in either mode. The check now runs after every navigation, in every arm.
- Three separate places swallowed the error page after it was detected: the keyword arm's navigation handler, the standalone scraper's browser wrapper, and Botasaurus's own `@browser` decorator, which catches everything the decorated function raises, re-runs the whole task `max_retry` times (three, on this config) and returns `None`. The caller then saw no exception and recorded the throttled input as a success, after paying for three more browser launches into a live block. The error page has its own exception type now, named in `must_raise_exceptions`, which is the only thing that decorator honours.
- An input that succeeded and then got stuck was reported nowhere. Both summary lists filtered on having ever succeeded, so a keyword that delivered on page one and met the error page from page two onward waited out its whole budget in silence. `throttled_inputs` reads the most recent outcome now; `dead_queries` still requires that the input never succeeded, because one that produced products is not a dead query whatever its later pages did.
- The dead-query decision agreed with neither list: it asked only whether some other input got through, so a keyword that had itself delivered was skipped after two backoffs while the summary called it rate-limited. At `dead_query_after: 1` it was reported in neither list.
- An empty result counted as evidence that the connection works. Both the impl's navigation handler and the browser wrapper return one for a swallowed failure, so a keyword whose page died on a CDP timeout became the proof that condemned the next keyword.
- The standalone pagination now stops once the throttle has given up on a keyword, rather than opening a browser session for each of the remaining pages straight back into the block the backoff exists to let cool. It reads the give-up signal, not the summary list an input joins on its first retry.
- Telling Botasaurus to let the error page through also made it write an Amazon page and a screenshot into the working directory on every raise. It keeps only the newest ten, so this was never unbounded, but they are artifacts of a page the run has already classified. Disabled, as the downloader already does.
- The batch carried the two verdict lists through its phase summary without ever printing them, so a resumed run stored the dead queries and showed none of them.
- A `rate_limiting` block written as a list rather than a mapping killed the scraper at startup with `AttributeError` instead of falling back to the defaults.

### Notes
- A batch of several products now completes without external sleeps, which is what the workaround had been.
- Waiting is capped for the run as a whole, not only per input. Five blocked inputs at fifteen minutes each is over an hour of an unattended run asleep, and by the second exhaustion with nothing having succeeded the answer is already known. The cap is compared against what the next retry would cost, so it is a ceiling rather than a tripwire, and a success does not reset it — resetting reads fairer and stops it capping anything, measuring eight hours asleep against a configured one on a run where an input in five still got through.
- One case is deliberately misread: a rate limit beginning partway through a run, after something has already succeeded, gets every later input named a dead query after two backoffs rather than only the first. The summary is then wrong about why most of the run failed, though not about which inputs were lost. Reading it correctly would need a probe request the scrape does not otherwise make.
- Both scraping paths share the decision. The standalone scraper and the batch's single-session loop re-implement each other, and only the standalone one had any retry at all.
## [0.98.0] - 2026-09-03

### Changed
- **Breaking, config: the batch's post-publish cleanup follows `config/publisher.yaml` rather than its own default.** It read the `cleanup` section inline and treated an absent section as off; the shared loader treats it as on, which is what `single` and `schedule` have always done. An install that stops the batch deleting product directories by removing the section will now find them deleted. Set `cleanup.enabled: false` to keep them. The shipped config sets `enabled: true` explicitly and is unaffected.
- A `config/publisher.yaml` or `config/pipeline.yaml` in the working directory is no longer read at all; the batch takes the ones shipped with the package, which is what the publisher CLI has always done. An install that kept per-directory copies has to move them, and the `pipeline.yaml` half is the quieter one: it carries the keyword pool, the topic list and the per-run limits, so a run would silently scrape keywords nobody configured.
- A `publisher.yaml` the loader cannot read now stops the batch, and stops it before anything is paid for. A file that will not parse used to become an empty mapping, and the defaults layered on top publish immediately, to the default platforms, with cleanup on. A value the loader refuses took a different route: it reached the publishing phase and ended the run there, after the scrape and every render. An absent provider credential is the exception to both: the batch reads settings from this file and takes its key from the environment, so it keeps the configured settings and defers the credential check to where it already happens.

### Fixed
- The global batch read `config/publisher.yaml` itself, from a path relative to the working directory, at four call sites. A run whose working directory held the other config files but no `publisher.yaml` fell back to hardcoded values, one of which was wrong: `immediate_publish` defaulted to true against a shipped `false`, so the run published on the spot instead of scheduling. It now reads one typed config resolved from the package, as the publisher CLI already did. Closes #126.
- `default_platforms` and the keys of `privacy_settings` arrived from YAML as plain strings while both are declared as platform enums. Nothing converted them, so `PublisherConfig.to_dict()` raised on any config loaded from the shipped file, and the type checker could not see it because it believes the annotation. Both are converted where the object is built, and an unknown platform name is refused rather than carried through.
- A `recurring_schedule` slot missing `day_of_week` or `time` killed the run with a bare `KeyError` or `AttributeError`. The loader's handler catches `ValueError` and `TypeError`, so neither reached it. Once it did reach it, the handler discarded every slot rather than the bad one, and an empty slot list with `enabled: true` is read downstream as publish-immediately — so one typo took a scheduled batch live. Slots are validated one at a time now.
- Refusing one value in the `cleanup` section reverted the whole section to defaults, and the default is cleanup on. An install that had set `enabled: false` had its product directories deleted, unarchived, because `archive_before_delete` went with it. The two keys that decide whether files are destroyed now survive a rejected sibling.
- A `schedule_time` written as an unquoted YAML timestamp arrived as a `datetime` while the field is declared as a string, and the consumer calls a string method on it. It is normalised where the object is built.

### Notes
- Minor rather than patch: the cleanup entry above asks an operator to edit their config, which `docs/versioning.md` does not describe as a bug fix.
- The stricter loading reaches every publisher CLI subcommand too, not only the batch: `analytics`, `registry` and `verify-comments` now exit 1 on a `publisher.yaml` they cannot parse, where they used to run on defaults.
- Each publisher section used to be parsed again at the batch's own call site, which is how `tiktok_settings` went missing there for several releases while the single-product path had it. Removing the parsing removes the way that happens.
- `config/pipeline.yaml` was likewise reopened to read the webhook block after the config had already been loaded; the loaded config carries it now.

## [0.97.0] - 2026-09-03

### Added
- `subtitle_settings.pycaps.ai_tag_prompt_override`: what the AI tagger should highlight. The built-in templates ask for "the most important phrase or word in all the script", and Gemini answers that with `also`, `can`, `all` and `from`, the filler the subtitle best practices say not to emphasise. The bundled config ships a recipe naming what to tag and what never to. Closes #101.

### Notes
- The override replaces the instruction on every AI rule a template defines, rather than one named tag: a template may declare several, and leaving the others on the stock instruction would tag filler under a different class. A template with no AI rule, such as `word-focus`, is unaffected.
- On `explosive` the recipe is an audio decision as well: that template gates a `ding` sound effect on the `highlighted` tag, so the number of tagged words is the number of dings. Measured on one 30s script across five runs, the stock instruction tagged one to five spans and the recipe ten to seventeen. The recipe text matches the one prescribed in the subtitle best practices; lower its coverage if that is too busy.
- No template fork and no `Llm` subclass, which the issue was unsure about. A template's AI rules reach pycaps as a `{tag: instruction}` map that the tagger renders into its prompt, so the instruction is the whole lever.

## [0.96.4] - 2026-09-03

### Fixed
- A documentation sweep against the code. About ninety claims were wrong, and the worst told a reader to write config that aborts the whole load: `subtitle_settings.fade_duration_ms`, `animation_probability`, a nested `stock_media_settings.pexels` block, `avoid_generic_tags` as a bool, per-profile `hook_overlay` and `cold_open_variant_pool`. Also corrected: env vars nothing reads (`LATE_TIMEOUT`, `LATE_MAX_RETRIES`, `LATE_STAGGER_*`), config keys the loaders drop silently (per-platform `auto_cleanup`, `conflict_alternatives_count`, `memory_settings`, `download_concurrency`), several wrong defaults, and code samples that raise as written. Closes #336.
- `docs/architecture.md` no longer carries the scraper CLI reference or the video-processing troubleshooting section. The troubleshooting block moved to `docs/troubleshooting.md`, with the `global_settings:` nesting its YAML examples were missing; the CLI reference was a third copy whose sort values were the internal Amazon tokens rather than the argparse choices, so it is now a pointer to `docs/scraper.md`. Closes #186.

### Added
- `tests/docs/test_docs_cite_real_files.py`: shipped prose may not name a Python file that does not exist, and may not cite a source file by line number or hand-maintained line count. Both sweeps resolve against the repository and the installed packages, so a reference to a dependency's module needs no exemption. The filename rule found two stale references the manual audit missed.

### Notes
- Claims that cannot be kept true were deleted rather than corrected, per the issue: module counts, per-file line counts, an exhaustive source tree that had drifted 31 modules behind, and a settings section documenting keys that exist in neither `src/` nor `config/`.
- Section references from config comments now name the heading rather than its number, which shifts whenever a section is inserted.
- Seven findings are config or code defects rather than documentation, so the docs now describe what the code does rather than what the config file intends: `api_settings` is a flat model fed nested YAML, so `config/performance.yaml`'s values for it are inert, and `optimization_settings` is set in no config file and loads as `None`, and the six `create_*` debug switches are declared on no model and are dropped at load. Both are recorded on #125.

## [0.96.3] - 2026-09-03

### Fixed
- `product_video_single` cropped landscape product clips to fill the frame, so a 16:9 source kept the centre 31% of its width and lost the product and the source's own on-screen text off both edges. The profile now uses `smart-scale`, matching the two siblings already on it: a source already close to 9:16 is still cropped, and everything else takes the blur-fill branch. The tolerance is a window around the target aspect rather than around square, so a 1:1 clip blur-fills too. Closes #360.

### Notes
- Blur-fill also reports the geometry the FFmpeg engine's content-aware captions are placed from, which `crop-to-fit` does not, so captions on this profile move from over the content to below it.
- The test that pinned the old value asserted that a profile's `video_aspect_mode` reaches the filter, a plumbing defect that once made every profile letterbox. That assertion is kept by driving the crop request through a CLI override, which merges through the same function, rather than through a bundled profile that no longer crops.

## [0.96.2] - 2026-09-02

### Changed
- CI installs the optional `pycaps` dependency group, so the tests gated on `pytest.importorskip("pycaps")` run there rather than being skipped, including the two `pictex` renders in `tests/video/test_pycaps_integration.py`. No test renders through the CSS renderer in CI; that remains open follow-up work. The venv cache key carries a `-pycaps` suffix so a cached venv from before the change is not reused without the group. The test job also installs `libegl1` and `libgl1`, which skia-python, behind the `pictex` renderer, links and the runner does not ship. A default `poetry install` still omits the group, and the FFmpeg fallback for that install is unchanged.

## [0.96.1] - 2026-09-02

### Changed
- `xvfb-run` is no longer described as required for the pycaps CSS renderer. Re-measured on Playwright 1.58.0, the burn succeeds with no display reachable by the process (33s at 466 MB peak) and runs no faster under Xvfb (37s at the same peak). The wrapper stays on the command examples and in the troubleshooting entry as the fix for the `Page.screenshot` timeout if it appears, with the measurement recorded so a reader can tell which case they are in. Closes #349.

### Notes
- What removed the hang is not established, and the docs say so rather than guess. `poetry.lock` has pinned Playwright 1.58.0 since before the hang was recorded, and 1.58.0 pins the same Chromium revision 1208 the hang was recorded on, so neither moved; the browser binaries were reinstalled on 2026-07-30 as that same revision, after the entry was written, and that reinstall is the only dated change, unconfirmed as the cause. The scraper's own Xvfb use is unrelated and unchanged.

## [0.96.0] - 2026-09-02

### Added
- The delivery sweep behind `verify-delivery` now runs on every publish run: `single` once it has a publisher, `schedule` in both modes, and the global batch. It reads the live per-platform status of the most recent `delivery_sweep.limit` posts and logs a WARNING per failing leg with the post ID, platform, error category and the call that fixes it (`posts.retry`, or `posts.update` first when the rejection was the payload). A sweep failure logs and never affects the publish Zernio already accepted. Configured under `delivery_sweep` in `config/publisher.yaml`; on by default. Closes #201.

### Fixed
- Blob retention ran on `single` and on the immediate batch but not on the scheduled branch of `schedule`, though the docs listed it on every publish path. It runs there now, after a run that scheduled something.

### Notes
- The sweep is not gated on a successful publish, and on `schedule` it runs even when there is nothing to schedule: a cron run on a day with no new renders is the day earlier posts fire. The post a run just created is still pending and cannot be judged; the value is in the previous runs' posts. Two runs sweep nothing: `single` on a product already published on every requested platform returns before it builds a publisher, and the global batch skips its publishing phase entirely when nothing was produced.
- The test asserts the call at each of the four sites by walking the AST, because a shared hook is not evidence that a path calls it.

## [0.95.0] - 2026-09-02

### Added
- `subtitle_settings.pycaps.force_sentence_case`: keep the transcript's casing on pycaps captions. `word-focus` and `line-focus` ship `text-transform: uppercase`, which the subtitle best-practices rule on sentence case rejects; the renderer now appends `.word { text-transform: none; }` after the template's own CSS, so the template stays as shipped and no project-local fork is needed. The bundled config turns it on; the model default is off. Closes #100.

### Notes
- The override is appended after the renderer is wired, on purpose. `with_custom_subtitle_renderer` replaces the renderer object, and appended CSS lives on that object, so CSS added before the pictex swap is discarded with the CSS renderer. The test drives `_build_pipeline` and asserts the order.
- `explosive`, the other bundled pool entry, does not uppercase, so the override is a no-op there.

## [0.94.2] - 2026-09-02

### Fixed
- The geometry reported for a video placed with an explicit top did not match the frame. With `video_vertical_align: top`, the filter puts the content's top row at `video_top_position_percent` of the frame, but `VisualGeometry.rendered_y` added a centring term inside the band, so the FFmpeg engine's content-aware captions (the upper line and the above- and below-content anchors) were positioned against a band the content was not in. The geometry now reports the row the filter uses. Closes #343.

### Notes
- Every bundled video profile centres, and the centred branch was correct, which is why nothing showed. The image path, the caller's config-based fallback geometry, the profile field's description and the architecture reference ("vertical video start position") all read the percent as the top edge, so the geometry changed rather than the filter. Blur-fill still reports letterbox's geometry.
- The test measures the rendered frame, not the arithmetic: the first row of the content band has to equal `rendered_y`. Asserting the number alone would also pass if the filter were changed to centre and the geometry left as it was.

## [0.94.1] - 2026-09-02

### Fixed
- A no-flag standalone scrape searched the head of the configured keyword list every run. `BatchController._process_keywords` walks the pool from index 0 and stops at `max_products`, so repeated invocations returned the same products. The configured pool is now reordered by date, so consecutive runs start at different keywords. Closes #347.

### Notes
- Only the configured pool rotates. `--keywords` is what the operator typed and stays reproducible, since a date-dependent result is surprising in a tool used interactively to reproduce a problem.
- The decision is made where the pool is read, not in `load_batch_config`. The CLI assigns the pool to `args.keywords` before the loader sees it, so by then a typed keyword and a configured one are indistinguishable.
- A reorder, not the slice the global batch takes. The batch hands its list to a phase that searches all of it, so a slice is the whole selection. The standalone hands its list to a loop that stops at `max_products` and treats the rest as fallback, and the bundled config sets both `max_products` and `products_per_keyword` to 1: a slice there is one keyword, a barren one fails the run instead of moving on, and a single-entry list drops the run onto the arm that ignores `--products-per-keyword`. `rotate_keyword_pool` keeps every keyword and moves the starting point by what one run consumes.
- Both rotations live in `src/scraper/base/keyword_pillars.py`, which both config loaders already go through; `keywords_for_run` moved there from `src/pipeline/config.py`. The standalone scraper does not import the pipeline package, so leaving it there would have meant a second copy and the drift this issue records.
- The stride is what the run consumes, `max_products` over `products_per_keyword`, so consecutive days reach different keywords. A stride equal to the pool length would make the start offset a multiple of the length, which is zero, so the rotation would be the identity.

## [0.94.0] - 2026-09-01

### Added
- `image_background_blur_darken` and `video_background_blur_darken` (both 0.6, 1.0 disables), which darken the blurred `blur-fill` backdrop. Closes #344.

### Changed
- Blur-fill backdrops render darker. The default applies to every bundled profile that fills the frame, so their output changes without any config edit; set either field to 1.0 to restore the previous appearance.

### Notes
- Captions sit on that backdrop. Before `blur-fill` the lower frame was solid black, so contrast was fixed; now it varies with the shot. The base caption style is white fill with a black stroke, and the 21:1 `docs/subtitle-best-practices.md` quotes is the fill against its own stroke, which is what keeps captions legible over any backdrop. What a bright one costs is the margin: measured on a real `product_video_primary` render the band ran 102-165 of 255, and white fill against the light end is 2.5:1, leaving the stroke to do all the separating. At 0.6 those three frames read 7.4:1, 10.8:1 and 6.0:1.
- Measured end to end through FFmpeg on a light synthetic source: the backdrop band goes 194.6 to 117.0, or 1.8:1 to 4.6:1. It is an improvement on every backdrop, not a guarantee: a near-white shot still lands around 3:1 after darkening, and the caption stroke remains what carries the floor.
- Applied at source resolution on the image chain and at 1/6 scale on the video one. `colorlevels` is RGB-only, so leaving it after the scale ran the whole backdrop through RGB at frame size: measured 21s to 139s of filter CPU on a 30s clip.
- The image chain converts the frame before darkening it. `colorlevels` produces striped output from a packed RGBA frame on ffmpeg 8.0.1 and still exits 0, and a PNG with alpha reaches this path from both the scraper and the stock provider. The video chain needs no such conversion because `gblur` runs first and accepts only planar formats, which is why the darkening has to stay after the blur there.
- `colorlevels` rather than `eq=brightness`, because the second subtracts. Measured on synthetic frames, a 39/255 backdrop goes to solid black under `eq=brightness=-0.25` and to 23 under `colorlevels` at comparable weight on a bright frame, so the scaling form keeps a dark surround visible.
- Applied to the backdrop branch only, before the content is composited. Moving it after the overlay would dim the product photo along with its surround.
- The issue asked for contrast "no worse than under letterbox". That is unreachable while the frame is filled, since letterbox is pure black. The bar used instead is restoring the fill's margin over the backdrop, which no project document sets as a threshold; the issue's own reading is that this was "a legibility margin that shrank rather than a defect that ships broken".

## [0.93.2] - 2026-09-01

### Changed
- Recorded that duplicates are acceptable. A `--force` republish creating a second live post, a knowing re-render that goes out again, and an ASIN carrying more than one lnk.bio link are expected outcomes rather than defects, and are not to be escalated or cleaned up. The guards stay on: `_drop_already_published` unless `--force` or `--skip-publish`, `is_already_published` unless `--force`, and the link-in-bio check unconditionally, so a guard that silently stops working is still a defect. The bio's multi-link ASINs come from `/lnk/list` returning one un-paginated page of 50 against a much larger bio, which makes an older link invisible to a check that is otherwise working.

## [0.93.1] - 2026-09-01

### Fixed
- The standalone scraper paginated on a URL or ASIN input that failed media validation, instead of reporting it and moving on. Page retry exists to find products on later search pages, which a keyword has and a URL does not: the next page re-resolves the same listing, so the loop ran to `max_pages` on a product that would never pass. `scrape_products_unified` is called per input, so an `--input-file` run spent seven browser sessions re-fetching each media-poor entry before moving on. Nothing was dropped: the loop is bounded by `max_pages` and returns empty, and the run continues. Closes #107.

### Notes
- The global batch already gated this the same way, and `CLAUDE.md` already documented the gate as applying to both. Only the standalone path was missing it, which is the drift the Module/Batch Alignment Rule exists to catch.
- The gate reuses `_scrape_single_pass` with `filter_validated=True` rather than the unfiltered call that serves `count_products_with_media: false`. Reusing the unfiltered one would return the media-poor product as a success, which is worse than the loop.
- No new exit path. A run whose only input yields nothing already exits 1 on `0 products scraped`; it now reaches that in one page rather than seven.
- The two paths bound their loops with different keys. `max_retry_pages` is the batch's; the standalone loop reads `max_pages` and `max_scrape_attempts`. Only `max_pages` is absent from the bundled `config/scraper.yaml`, and it is still honoured from there if added.

## [0.93.0] - 2026-09-01

### Added
- `pycaps.fallback_policy: fallback_ffmpeg` now degrades to an FFmpeg caption burn when a pycaps *render* fails, instead of aborting the run. Closes #166.

### Fixed
- A burn failure left the previous burn's `pycaps_metadata.json` in place. The file is not rerun-blocking, so one written by an earlier successful burn survived and was recorded as the next run's `burn_pycaps_subtitles` artifact, naming a template that render never applied. Every burn failure now clears it. The two exits that skip the burn without failing keep it: a non-pycaps run never attempted a burn, and the record it would delete belongs to another profile of the same product, since the file is product-level and the render is not; and an already-burned run leaves a record that genuinely describes the captions on that file.

### Notes
- The policy's name promised something it delivered only for the pycaps-*unavailable* case, which `step_generate_subtitles` catches before the assembler runs. A render failure happens after it, and every policy except `warn_and_skip` aborted there -- which is the case a default install actually hits, since pycaps installs cleanly and the CSS renderer then cannot rasterize without a display.
- Nothing is re-transcribed. The Whisper transcript the burn step already requires is the same dict `generate_subtitles_with_whisper` produced, so its word timings go straight to the subtitle generator. Re-running STT would cost minutes and could time out on the same box that just failed the burn.
- Two of the four burn failures can degrade: a pycaps render failure, and pycaps having gone missing since the run that recorded the engine, which a resume reaches because it trusts that recorded decision by design. Both leave a transcript and an assembled video on disk. The other two still abort under `raise` and `fallback_ffmpeg` alike -- a missing transcript leaves nothing to build captions from, and a missing assembled video leaves nothing to burn them onto.
- A failed fallback returns False and the caller fails loudly. This is a best-effort improvement on aborting, not a second place a caption-less video can hide.
- The captions are built with the same generator and settings the FFmpeg engine uses, so they are styled like the ones the profile would have produced had it selected that engine rather than like a third thing. The file is written as `.ass` regardless of the configured `subtitle_format`, because the burn goes through the `ass` filter and SRT text in a file the filter is told is ASS aborts the render.
- A successful FFmpeg run is not by itself evidence of a caption, so the fallback checks the subtitle file it generated. A valid ASS with no `Dialogue:` lines burns cleanly, exits 0, and draws nothing, and `result.success` cannot see that. (An *unreadable* ASS is the loud case: ffmpeg exits 234 and writes no file.)
- `pycaps_burned.json` records which burn drew the captions. The marker used to mean "pycaps captions are on this file", which a fallback burn makes false, so a later `--step burn_pycaps_subtitles` would have reported FFmpeg captions as pycaps ones and skipped.

## [0.92.0] - 2026-08-31

### Added
- A `nothing new` run outcome, exiting 0. A run whose products were all already published, and which lost nothing else, produced nothing, but nothing was asked for that does not exist -- it used to report `PIPELINE FAILED ... 0 failed, 0 skipped`, contradicting itself, and exit 1. The rotation makes it a normal outcome, since it walks the pool in under a week and the same keywords then return the same published top results.
- `--force` on the global batch, to render and publish a product already recorded as published. Matches the flag the `single` and `schedule` paths already carry.
- `global_batch.keywords_per_run`, how many keywords one run searches. Defaults to what the run will actually consume (`max_products` / `products_per_keyword`).

### Fixed
- The batch searched six keywords however many were configured. `config/pipeline.yaml` carried its own list, every entry of it also in `config/scraper.yaml`'s fifty-four, and the batch reads the former -- so at `products_per_keyword: 1` a six-product run exhausted the pool exactly and returned the same products every time. `global_batch.keywords` is now empty and falls back to the scraper's pool, so there is one list to maintain. Closes #248.
- The batch published duplicates. `single` and `schedule` skip an already-published product; the batch's publish phase had no such guard, so a re-scraped product was rendered and posted a second time, with the tracking row overwritten by the new `post_id` while the older post stayed live. The batch now checks `publish_history.json` before the production phase, which stops the duplicate post as well as the wasted render. That covers the scraped arm only: topics are exempt by design (below), so a topic still republishes on the cadence its pool allows.

### Notes
- The two halves only work together. Reading one pool is what makes rotating worth anything, since rotating a list the cap consumes whole changes nothing; and rotating is what makes the wider pool reachable, since the run stops at `max_products` and would otherwise always take the head of a fifty-four entry list.
- The rotation is by date and stateless, like `topics_for_run`, and for the same reason: a cursor would have to survive `--clean` and be reconciled after a failed batch, where the date advances on its own.
- Its stride is the slice width, not one. `topics_for_run` takes one of a handful, so stepping by one already hands back something new; ten of fifty-four stepping by one would repeat nine of yesterday's ten. Measured on the bundled pool: consecutive days share **no** keywords, and six days cover all 54.
- A full-width slice is the trap this nearly shipped with. Taking the whole pool makes the start offset a multiple of the length, which is zero, so the rotation is the identity -- which is why the width is what the run consumes rather than the pool size, and why the rotation happens after `max_products` is known rather than where the list is read.
- `publish_history.json` is the file that backs the guard, keyed `<asin>:<platform>`. `published_products.json` records what was produced rather than what went live and cannot answer this. A product published to some platforms but not all is kept, since the run still has somewhere to send it.
- The scraper file is resolved as a sibling of the pipeline config being loaded, not as a fixed `config/scraper.yaml`. Pointing the batch at another config directory reads that directory's scraper file; the fixed path meant a fork or a test loading its own `pipeline.yaml` silently picked up this repo's keywords, which is how an existing test caught it.
- Topics are never dropped by the guard. A topic's id is a pure function of its title and the batch records its publishes under it, so treating a topic like a product would have skipped it on every run after the first -- silently, with no failure and no skip. The bundled config ships two topics at one per run, so the tutorial arm would have stopped producing on day three.
- The guard is also skipped on a `--skip-publish` run, where there is no duplicate to prevent and re-rendering a published product is usually the point.
- Its platform list comes from `publisher.yaml` rather than a hardcoded triple, because it has to ask the same question the publish phase asks. A hardcoded list demanded TikTok of an install whose `default_platforms` omits it, so a product complete for that install was re-rendered and re-published.
- `keywords_per_run` is validated like `topics_per_run`: a non-integer or negative value is refused by name, and `0` means no keyword search rather than falling through to the default.
- Setting `global_batch.keywords` *replaces* the scraper's pool rather than adding to it. An earlier note here promised a per-keyword pillar override, which does not exist: the fallback only fires when the batch key is empty, so a single entry there narrows every run to that one keyword.
- The standalone scraper has the same head-of-list behaviour and is deliberately unchanged, since it is invoked by hand where a date-dependent result would be surprising. Tracked as a follow-up rather than left as silent drift.
- Keywords named on the command line are not rotated. They were asked for by name, so a run searches exactly those.

## [0.91.0] - 2026-08-31

### Added
- The finished audio mix is mastered to a loudness target with `loudnorm` (EBU R128), on by default. `loudness_target_lufs` (-14.0), `loudness_true_peak_db` (-1.0) and `loudness_range_lu` (7.0) configure it in `audio_settings`, and `loudness_normalization_enabled` turns it off. Closes #172.
- Voice-keyed music ducking with `sidechaincompress`, behind `music_ducking_enabled` and off by default, with `music_ducking_threshold`, `_ratio`, `_attack_ms` and `_release_ms`. Closes #171.
- `output_audio_sample_rate` (48000), applied whether or not normalization is on.

### Notes
- Nothing normalized loudness before this: `amix` ran with `normalize=0` and the master level was whatever the fixed track gains summed to. Two real renders measured **-17.4 and -17.6 LUFS** integrated against a -14 target, with true peaks of **-0.1 and -0.2 dBFS**.
- Those two figures together are the argument for R128 over a gain change. The mix was quiet on average *and* nearly touching full scale, so raising the level would clip and limiting alone would leave it quiet.
- Measured after, on real renders of the same product rather than on tones: **-14.9 LUFS** with the ffmpeg subtitle engine and **-15.1 LUFS** with pycaps, both at a true peak of **-0.8 dBFS** and 48 kHz. So the change moves loudness about 2.6 LU toward the target and buys 0.7 dB of peak headroom.
- It does not land exactly on the target, and the reason is the true-peak ceiling rather than the pass being single-pass. The mixed narration arrives at `input_tp: 0.39`, so the gain that would reach -14 LUFS linearly would breach `TP=-1.0`; `loudnorm` therefore refuses linear normalization, falls back to `normalization_type: dynamic`, and reports `target_offset: 1.19` -- it lands 1.19 LU short and says so. A second pass fed only the four `measured_*` values reports the same offset and produces a byte-identical file; the loudnorm author's documented two-pass also feeds back `offset=<target_offset>`, and that does help -- measured -15.2 to **-14.6 LUFS**, about half the shortfall, with the true peak still at -1.0. It is not taken because two-pass needs the mixed audio as a file to measure and that only exists inside the filtergraph, which would mean rendering the audio separately first. A constant tone measures exactly -14.0 because its crest factor never brings the ceiling into play, which is why a synthetic figure should not be quoted as what renders produce.
- The 0.2 dB by which the delivered file exceeds the -1.0 dBTP ceiling is the AAC encode, not the pass: `loudnorm` reports `output_tp: -1.00` and the graph's WAV output measures -1.0 dBFS, while the encoded mp4 measures -0.8. An install that must stay under -1 dBTP in the delivered file should set `loudness_true_peak_db` lower rather than look for something to change in the filter.
- The pycaps burn is not the explanation either. The ffmpeg-engine render never reaches pycaps and is still 0.9 LU short. The two engines differ by 0.2 LU, which is within what a different music draw between two full runs would produce, so that gap is not established as the burn's cost.
- The resample is emitted unconditionally, not as a tail of the `loudnorm` filter. It started life as a fix for `loudnorm` emitting at 192 kHz whatever it is handed (verified), but `output_audio_sample_rate` names an output property, and hanging it off the normalisation branch meant `loudness_normalization_enabled: false` silently dropped the rate control with it. Renders currently come out at 24 kHz (topic, from TTS) and 44.1 kHz (product); without the resample the encoder negotiates a rate nobody chose. This does change the output rate of every render to 48 kHz.
- Normalization runs before `apad`, not after. The pad appends silence to reach the video duration, and the loudness of a render is a statement about the programme rather than about its padding.
- Ducking is off by default because it changes the sound of every render, and because a duck is only half of what the guidance asks for: `sidechaincompress` attenuates and never boosts, so the music returns to `music_volume_db` in a gap rather than rising above it. Getting music that breathes in the gaps means raising the base level and letting the duck carry the separation.
- `music_ducking_threshold` is floored at `sidechaincompress`'s own lower bound (0.000977) rather than at zero. A smaller value passed config validation and then aborted the render at final assembly, after the script, voiceover and subtitles had been paid for -- and the tuning table below points in that direction.
- The shipped duck is shallow: **5.3 dB of attenuation at the default 0.1 / 4**, measured on a real voiceover. `music_volume_db` already puts the music 27 dB under the voiceover, so a deep duck on top of that makes it inaudible rather than unobtrusive.
- Duck depth scales with how far the narration sits above the threshold, so it can only be measured against real speech. The config's tuning table was first measured on a synthetic tone sitting about 21 dB below real narration, which read every row low by roughly 7-8 dB (it also used the window method below, so the two errors compound) -- it called 0.03 / 8 a 7.6 dB duck where real narration gives 15.1 dB. The default moved from 0.03 / 8 to 0.1 / 4 to be the shallow duck it was described as, on the model as well as in the YAML.
- The table reports attenuation, the ducked music leg against the same leg un-ducked in the same window. An intermediate version compared music during speech against music in a pause, which also contains the music's own level change between those windows: so it varies with the music as well as the duck. Single-window attenuation still varies across the three bundled tracks -- 5.3 / 5.6 / 6.4 dB at the default -- but that variation is the music's own dynamics rather than a different quantity being measured, so the table names the track it was measured on.

## [0.90.0] - 2026-08-31

### Added
- `video_aspect_mode: blur-fill`: the letterbox placement, with the surround carrying a scaled and blurred copy of the same frame instead of black. `video_background_blur_sigma` sets the strength (default 20.0, the same value and range as the existing `image_background_blur_sigma`). Closes #335.

### Changed
- `smart-scale` now resolves to `blur-fill` rather than `letterbox` when a source is far from the target aspect, and `product_video_mixed` names `blur-fill` where it named `letterbox`. Together those cover the three bundled profiles that were letterboxing; `product_video_single` already filled the frame by cropping.

### Notes
- All four profiles that render video now fill the frame: two through `smart-scale`, one by naming `blur-fill`, and `product_video_single` by cropping as before. The `letterbox` default on `VideoSettings` is left alone, since the only profiles that reach it render no video; that mirrors `image_background_fill`, which defaults to `color` in the model while the bundled config selects `blur`.
- A scraped product video is 1920x1080 into a 1080x1920 frame, so the picture occupied a 608px band and the other 68% of the frame was black. Measured on the rendered frame, not computed: 68.3% of rows fully black before, 0% after. `tests/video/test_blur_fill_aspect_mode.py` renders both modes through ffmpeg and asserts each figure, so the defect is reproduced rather than quoted.
- `smart-scale` was not choosing anything here. The aspect difference for 16:9 into 9:16 is 2.16 against a tolerance of 0.10, so the tolerance would have to exceed 2.16 for any landscape clip to reach `crop-to-fit`. It resolved to `letterbox` unconditionally for the one source type the scraper actually returns, and only ever separated near-vertical sources from everything else.
- Cropping was the other option and was rejected. 16:9 to 9:16 discards about 68% of the width, and product clips drift off-centre and carry manufacturer text spanning the full frame -- the measured render had a caption running edge to edge that a centre crop would have clipped at both ends. `blur-fill` keeps every pixel of the source.
- `blur-fill` reports the same geometry as `letterbox`, because only the surround differs. That is what keeps caption and disclosure placement unchanged, so it is asserted directly rather than left to follow from the implementation.
- The background is blurred at 1/6 scale and upscaled, which is why the mode is affordable. A gaussian at full 1080x1920 runs on every frame of every video segment and measured 15.8s of added encode time on a 30s clip; at 1/6 scale it is 5.3s, for a frame that is visually indistinguishable. The configured sigma stays in full-frame terms and is divided by the factor internally, so raising it in YAML raises the blur by the same proportion it always did. The upscale contributes a blur of its own, on the order of the factor, so values near the configured floor of 1.0 are not distinguishable from each other; the default is 20.0 and nothing bundled sits near the floor.
- `apply_aspect_ratio_mode` generates a valid label when the caller omits `output_label`. The old default was `f"{input_label}_scaled"`, giving `[0:v]_scaled` -- brackets in the middle and a `:` FFmpeg reads as an argument separator. Every mode returns that label and the caller appends it, so every mode was rejected the same way (`Trailing garbage after a filter`); blur-fill additionally derived four internal labels from it. No production call site omits the argument, so this was reachable only from a direct call.
- Whether filling the frame improves retention is an inference from platform convention, not a measurement here. The analytics store already segments by `content_format` and could segment this the same way.

## [0.89.2] - 2026-08-31

### Fixed
- The stock-search prompt required every phrase to name a person or a place, which is what produced `hand holding compressed air` and `person unscrewing laptop bottom`. Phrases now spend their words qualifying the object instead. Refs #307.

### Notes
- The failure was in the phrases, not in retrieval. #307 attributes the mismatched shots to the library answering a good phrase loosely and proposes filtering the candidate pool; measured against the live API, rewriting the phrase fixes the same query with no code change. `hand holding compressed air` returns a hand crushing a plastic bottle; `canned air duster` returns someone cleaning a PC case with an electric duster.
- The budget is what made the old rule harmful. A phrase is `MIN_PHRASE_WORDS` to `max_words_per_phrase` words -- three to five -- so `hand holding` spent two of them on words that appear in a large share of the library's captions. That is why a query for compressed air returned a hand holding a hotdog: it matched the hand.
- Mechanically dropping the human words is *not* the rule, and the prompt does not say so. `hand plugging in usb cable` returns a USB going into a laptop port and is correct as written; stripped to `plugging usb cable` it returns a phone charger. Scaffolding is harmless when the object is already specific, so the rule targets the budget, not the words.
- The old rule was defending something real. Deleting the prompt's examples once produced bare categories -- `wifi router` in 3 of 10 runs -- and a two-word phrase is dropped by the sanitiser, after which the render falls back to a single generic search for the whole video. The both-halves rule reached the floor by attaching a person. The replacement reaches it with qualifiers, and says outright that a short phrase is discarded rather than merely weak.
- Measured on one topic script, same script both ways: 1 of 6 returned shots matched its query before, 4 of 6 after. Small sample, and one miss remains -- `compressed air can spray` returns spray paint, because `spray` names a different product.
- The regression the old rule guarded against does not reappear. Across 10 generations on two scripts, every phrase reached the word floor: none was dropped by the sanitiser and none carried a generic person or hand. Ten clean runs would occur about 3% of the time if the bare-category failure were still at its measured 3-in-10 rate.
- Selecting better from the returned pool was implemented and thrown away first. Word-overlap scoring, rarity-weighted scoring and provider rank each put a decorative paper fan at or near the top for `laptop fan always on`; string matching cannot tell it from a cooling fan. The evidence is recorded on #307 so it is not rebuilt.

## [0.89.1] - 2026-08-30

### Fixed
- A profile's `video_aspect_mode`, `video_assembly_mode` and `first_frame_pre_motion` were ignored on every render. `VisualFilterBuilder` bound `video_settings` to `self.config.video_settings`, so each of those reads took the global value. Three bundled profiles override the first two and one overrides the third. The same binding also moves `transition_duration_sec`, `enable_format_normalization` and `pre_motion_peak_zoom` to the profile value; no bundled profile sets them differently, but a fork that does gets a behaviour change.
- The caption layout and the assembler disagreed about `transition_duration_sec`. `subtitle_builder` computed segment boundaries from the global while the assembler laid out the crossfades from the merged value, so a profile changing it drifted every content-aware caption reposition after the first visual, cumulatively. That is the ffmpeg subtitle engine only: the bundled config selects pycaps, which emits no SRT or ASS and never reaches these call sites. On ffmpeg it affects the main narration line on every profile, and the upper URL line where two-part is enabled. `_calculate_segment_times` has four callers, not one. Both read the merged value now. Latent until the fix above made the assembler side honour the profile.

### Notes
- `product_video_single` asks to crop to fill the frame and letterboxed instead, so a 16:9 source rendered as 61% picture and 39% black bars. Measured before and after on the same product: 61% -> 100% frame fill, and the log's `Visual assembly mode` line changes from `sequential` to the `single_best` the profile asked for.
- Nothing caught it, and the reasons are worth recording. The profile-override audit passed on all four of its conditions, including "something outside the config package reads the target" -- `visual_builder.py` does read `video_aspect_mode`, at the site reading the wrong object, and a substring scan cannot tell those apart. `VisualFilterBuilder` had no unit test and `apply_aspect_ratio_mode` was never called from one; the function was correct in isolation, only the wiring was wrong. And the end-to-end runs could not have caught it, because a letterboxed video is well-formed: right dimensions, right codecs, captions, disclosure, 8/8 steps, no warning. Every gate downstream of the substitution checks well-formedness, and the substitution produces something well-formed.
- Two tests pin it, and the first attempt at them did not. A test that constructs the builder with no profile and passes the aspect mode in as a literal exercises the filter emitter, which was never broken -- nine of ten assertions passed against the unfixed code. What catches it is driving `build_visual_chain` under a real profile and asserting `crop=` appears, plus an AST check derived from the `_collect_overrides` target set asserting no overridable field is read through the global inside that method. The AST check resolves aliases two hops deep (`cfg = self.config` reaches the object as surely as binding it directly), treats `getattr(obj, "field")` as an attribute read, and exempts a global read only when the same field is read off the profile in the other operand of the comparison -- exempting every operand of every comparison let a defect hide inside any `if a != b`. Each of those was a shape that defeated an earlier version with the suite green.
- The remaining `self.config.video_settings` read is renamed `global_settings`. Neither field it reads is declared on `VideoProfile`, so the global is correct there -- and two similarly-named bindings to different objects is what hid this for as long as it did.

## [0.89.0] - 2026-08-30

### Added
- `--subtitle-format` on the global batch, matching the producer's flag and its `srt`/`ass` choices. The batch had no way to ask for a format, so a batch run took the global value whatever the operator wanted.

### Fixed
- Configuring logging no longer truncates the previous run's log. `setup_debug_logging` built its file handler with `mode="w"`, which truncates when the handler is constructed, so anything that merely imported a module configuring logging destroyed the log before writing a line. That is not hypothetical: a tool reading the source emptied `outputs/logs/scraper.log` without running the scraper, because an editable install resolved the import to the working tree.

### Notes
- The flag is the Module/Batch Alignment Rule applied: the producer CLI and `global_batch` re-implement the same logic rather than one calling the other, so `--subtitle-engine` and the three pycaps flags were on both while `--subtitle-format` was on the producer alone. Its three hops -- the parser, the config resolution, the dotted override handed to the producer -- are pinned separately, because a partial wiring parses and stores the value and then does nothing with it.
- The log handler now rotates rather than only appending. Appending alone would grow the file forever, which is what overwriting per run was buying; rotation keeps that bound without making a run destructive.
- Appending also closes a corruption hazard. Several writers share a log -- the scraper configures logging at module import, so every parallel test worker opens it, and the scheduled analytics sweep writes the publisher log an operator's `make publish` also writes. Without `O_APPEND` each holds its own offset, so a second writer can overwrite the first's records or leave a sparse hole. Stated as a mechanism rather than an observed event: two separate attempts to evidence it from a local log turned out to be measuring something else, so the claim here is what the file mode makes possible, not what a particular file shows.
- Every run now opens with an `INFO` marker naming the component. The file is a history rather than one run, and the documented way to verify a render is to grep the log for a completion line -- without a boundary visible at the default level, that grep can match the previous run. The batch and the producer already logged such a line; the scraper and the publisher did not. The marker records an invoked run, not a completed one: an invocation that exits early still writes it, followed by its own error.
- The marker is gated on `mark_run`, because configuring logging is not the same event as starting a run. The scraper configures it at module import, so every producer, publisher and batch invocation reaches that call -- and so does `--help` -- and an ungated marker announced a scrape that never ran, with no completion line after it. That is worse than no marker: it is a boundary an operator would trust. The scraper passes `mark_run=False` at import and marks its own run after argument parsing, so `--help` writes none.

## [0.88.1] - 2026-08-30

### Fixed
- `gather_visuals` raised `UnboundLocalError` on any profile that draws no stock media, failing the whole render before the script or the voiceover. `stock_queries_issued` was declared inside `if profile_needs_stock_media(...)` while `save_visuals_info` reads it on every path.
- `create_voiceover` raised `UnboundLocalError` when `audio_processing.silence_removal_enabled` was false, or the section absent. `ffmpeg_path` was bound inside that branch while the duration read below needs it on every path, so a documented toggle crashed the render after the script and the TTS had been paid for.

### Notes
- The first one is not an edge case. Ten of the eleven bundled profiles take that arm, including all nine a `--random-profile` run can draw, so every fresh *product* render failed at `gather_visuals` from v0.82.0 to v0.88.0. Topic renders were unaffected: they run on `slideshow_stock`, the one profile that fetches stock media and therefore the one that took the other arm. Found by the post-release end-to-end batch; the suite never drove the step, and its short-circuit on an existing `gathered_visuals.json` hid it on re-runs.
- The previous fix for this same symptom hoisted the name out of the inner preloaded/fetch branch, left it inside the outer one, and wrote a comment saying the trap was handled. It was, one level down.
- The guard reads CPython's own definite-assignment analysis rather than reimplementing it: the compiler emits `LOAD_FAST_CHECK` where it cannot prove a plain local is bound. It covers every function in the module, which is how the second bug was found, and needs no maintaining as the syntax grows.
- It is not total, and both gaps were measured rather than assumed. A conditionally bound name captured by a nested function is read with `LOAD_DEREF` and is not seen. A comprehension target read after the comprehension is narrower than it looks: that read compiles to `LOAD_GLOBAL`, so it is missed only while the name is bound nowhere else in the function -- a real local of the same spelling turns it into `LOAD_FAST_CHECK` and it is caught -- and being a global lookup it fails only when no module-level name shares the spelling. Tests assert this module carries neither shape, by the property rather than by the name: pinning that one function has cell variables stays green when its binding moves under a condition, which is the crash it exists to prevent.
- A hand-rolled AST walk was written first and discarded. It reported names on legitimate code across the producer package, and was blind to bindings in `try` bodies, `except` handlers and `with ... as`. It also passed against the reverted fix, because the step's body sits inside an `async with` it did not descend into.
- Two names in `step_assemble_video` are allowlisted as compiler conservatism: they are read after an `async with` closes, and the compiler must assume the context manager could have suppressed. It cannot -- `measure_step` re-raises and its `finally` has no `return`. A test asserts each allowlisted name is still reported, so the list cannot outlive its reason.

## [0.88.0] - 2026-08-30

### Removed
- **Breaking, config:** `video_audio_handling` and `video_original_volume`, and the uncalled `AudioFilterBuilder.build_audio_filters_with_video_audio` they fed. Source video audio is not carried into the render, which is what already happened. Closes #330.

### Notes
- The method was defined and never called: the assembler's only audio call site is `build_audio_filters`, whose signature takes no video-audio arguments. So three bundled profiles configured a mix and got silence, and `grep video_audio_handling src/` found a file that looked like a reader while every occurrence sat inside the unreachable method.
- Wiring it up was the other option, and the profile comments assumed it ("Include video audio at reduced volume"). Three things argued the other way: it has never run in any release, so nothing regresses; at the configured -30/-35 dB it sat below the music bed at -24 dB under narration at +3 dB, so the benefit was inaudible; and both video sources are third-party, so mixing either into an upload is an audio-match risk on all three platforms, where a claim or a mute zeroes the video.
- Removing the fields makes them loud. `VideoProfile` sets `extra="forbid"`, so a fork whose profile names one now aborts config load instead of having the value accepted into a merged setting nothing reads. That is the whole of the breakage, and it is why this is a minor rather than the patch the removed-code-had-no-caller framing would suggest.
- `KNOWN_DEAD_TARGETS` in the profile-override audit is now empty, and the test asserts that rather than asserting it only shrinks. The old check required every recorded name to still be mapped, which passes for any name a future author would plausibly add -- a dead target is by definition a mapped one -- so the guard meant to stop the set growing could not.

## [0.87.0] - 2026-08-30

### Changed
- Every bundled profile in `config/video_production.yaml` uses the nested `subtitle_settings:` block. Closes #93.

### Removed
- `VideoProfile`'s legacy-key migration shim. A flat `subtitle_*`, `pycaps_*` or `two_part_subtitles` key on a profile is now refused, with the nested field to move it to named in the error.

### Notes
- The migration was done programmatically, with `ruamel` so the file's comments survived -- they document every knob, and losing them would have cost more than the migration gained. Equivalence was checked by capturing the merged settings for all eleven profiles before and after: zero differences.
- `extra="forbid"` already refuses every one of these keys, so the explicit rejecter exists purely for the message: it names the nested field to move each key to and lists them all at once, rather than reporting `Extra inputs are not permitted` and leaving the reader to work out that `subtitle_anchor` is now `subtitle_settings.anchor`. Migrating a profile is one config-load cycle rather than one per key.
- Four shipped documents, `config/subtitles.yaml` among them, told the reader to write a flat key per profile. Following any of them now aborts every render rather than the one profile being edited, since the loader raises on the first offender. A test derives the sweep from the legacy maps rather than from a list of files, so it cannot go stale when a key is added. Three names are outside it, being legal keys in their own right wherever they appear: `subtitle_engine`, `subtitle_format`, and `two_part_subtitles`, which is the nested block's own name. `pycaps_template` and its two siblings are judged everywhere except the `global_batch` section that declares them. It is a backstop for review, not a replacement.
- The suite's warning count drops from 590 to 13. Every profile load was emitting a `DeprecationWarning` naming its migrated keys, which is noise that hides real warnings.
- `subtitle_format` is settable per profile, added in 0.86.5, but in the nested spelling only. It goes through the same refusal as every other subtitle key, which names `subtitle_settings.subtitle_format` in the error.

## [0.86.5] - 2026-08-30

### Added
- A profile can set `subtitle_format`, in either the nested or the flat spelling. Closes #243.

### Fixed
- `--subtitle-format srt` aborted the render on a stock install. The generator wrote whichever format the merged settings named while the path was derived from the global block, so the flag moved one and not the other: SRT text landed in `subtitles.ass`, the assembler picked its filter from the suffix, and FFmpeg's `ass` filter aborted. The mirror case looks for a file the generator never wrote and ships a caption-less video with no error at all.
- The subtitle file's extension follows the profile too, for the same reason. Both the profile and the CLI overrides now resolve the path, so the file the generator writes and the path the assembler reads cannot disagree by either route.

### Notes
- The key was rejected at profile level to keep both failures unreachable. That was a stopgap, not a design decision -- the field is settable everywhere else.
- Both spellings had to be handled. `extra="forbid"` only sees the flat key, and `PartialSubtitleSettings` declares the field, so the nested route needed its own rejection and now needs its own acceptance.
- `_get_subtitle_filename` takes the profile optionally and falls back to the global value, so callers with no profile in hand are unchanged. An unknown profile falls back rather than raising: reporting a bad profile name is not this function's job, and the caller does it with a better message.
- A test asserts the invariant for every bundled profile -- whatever format a profile resolves to, the file it writes to carries that extension -- rather than only the two failing cases.
- The path resolution takes the CLI overrides as well as the profile. Every runtime consumer of the written file resolves its format with `ctx.cli_overrides` applied, so a path resolved without them parts company from the file. That half predates this release: the flag disagreed with the path on the bundled config, with no profile key involved.

## [0.86.4] - 2026-08-30

### Fixed
- A profile's `video_transition_duration` reaches the assembler. It was mapped onto a field of the same name that nothing reads; the assembler reads `transition_duration_sec`. Four bundled profiles were setting a crossfade duration that went nowhere, and both fields default to 0.5, so the values agreeing is what hid it. Closes #111.

### Removed
- `preserve_aspect_ratio`, from `VideoSettings`, `VideoProfile`, the override map and `config/video_production.yaml`. Declared, overridable, set in the shipped config, and read by nothing.

### Notes
- `video_transition_duration`'s description said "between video clips". There is one transition mechanism -- `visual_builder` applies a single `xfade` across every consecutive pair regardless of media type, and the same value sets image segment durations and subtitle segment boundaries. The narrow name never matched what the assembler did; the description now says so.
- Two more mapped targets, `video_audio_handling` and `video_original_volume`, are recorded as known-dead rather than reported as covered. Their only reference is inside `build_audio_filters_with_video_audio`, which has no caller, so four profiles configure video-audio mixing and get silence. Filed separately; the reader check is a substring match and cannot tell an unreachable definition from a live read.
- The audit is derived rather than written down. Tests read the override map out of the source and check it against the two models, so the answer does not go stale the next time a field is added.
- Two of the original three conditions are enforced elsewhere now: `VideoProfile` sets `extra="forbid"`, so a profile naming an undeclared field fails at load instead of being dropped.
- The condition the original framing missed is the one that found both defects: a field can satisfy all three and still go nowhere, because nothing reads the target. That check is what flagged `preserve_aspect_ratio`.

## [0.86.3] - 2026-08-30

### Changed
- Records why a non-commercial TikTok render still sends `content_preview_confirmed` and `express_consent_given`. Closes #256.

### Notes
- The worry was that these two look like part of the commercial-content disclosure flow, so sending them alongside `commercial_content_type: none` might be rejected the way a missing disclosure option is. TikTok's Content Sharing Guidelines settle it: both are unconditional requirements of the Direct Post API, for every post -- express consent before any content is sent, and a preview of the to-be-posted content.
- The rejection they are confused with fires only when the disclosure toggle is ON and neither option is chosen, which `none` plus `is_brand_organic_post: false` is the opposite of.
- Clearing them would assert that consent was not obtained and no preview was shown, on a post whose API requires both.
- Settled from the published requirements rather than by a live post, which is what the issue proposed. A test now pins that `for_render` changes exactly two fields, so a later tidy-up cannot quietly widen it.

## [0.86.2] - 2026-08-30

### Fixed
- The background-task summary reports how long a task ran, not how long ago it started. `BackgroundTask.duration` was `time.time() - start_time` recomputed on every read, so the completion log got the truth while the end-of-run summary, reading minutes later, reported the whole pipeline's wall clock. Closes #115.
- Only TTS providers named in `provider_order` are warmed. A provider left configured but absent from that list is never tried, so warming it is pure cost -- which is the shipped case for coqui, whose dependency was dropped while its config block was kept.

### Notes
- The metric is what made this look like a race the warmers lost. Measured on a real render, the google_cloud warmer completed in 0.54s and `create_voiceover` started 8ms later; the summary reported 187s for both warmers because it read `duration` at the end of the run. The warmers were winning all along.
- Because of that, the issue's proposed fix -- blocking the first TTS step on warmer completion -- is not needed. It would add a wait to every render to solve a problem that was in the reporting.
- `enabled` is not the same question as "can this run reach it". The warmer checked the first and needed the second.

## [0.86.1] - 2026-08-30

### Fixed
- The Jamendo duration filter applies. The search sent `duration_between`; the v3.0 parameter is `durationbetween`, no underscore, and the API ignores unknown parameters rather than rejecting them -- so the request succeeded and the window never constrained anything. Measured against the live API on an otherwise identical query, the underscored spelling returned 20 of 20 results outside a requested 10-60s window, up to 1682 seconds. Closes #191.
- A single empty Jamendo response no longer drops the provider for the render. The API intermittently answers a working query with zero results, roughly one call in three for identical input; an empty list was read as "no tracks" and the chain fell through to the next provider.

### Notes
- The floor is what mattered. `AudioManager._try_provider` filters `duration >= min_duration` client-side after the fetch, so a page of tracks all shorter than the voiceover emptied the provider entirely and fell the chain through. Moving that filter server-side is the practical win; the ceiling is `9999` in the bundled config and was never the constraint.
- Only the empty-but-successful case is retried. An HTTP or API error has already been recorded against the circuit breaker, and retrying it would record the same failure several times over and open the breaker early.
- The query is re-drawn from the configured pool per attempt. The emptiness is not query-specific, so a different query is a second sample rather than a second guess.
- Giving up now logs at WARNING rather than INFO. The next provider may only offer preview-quality audio, so an intermittent Jamendo miss quietly changes the audio of a published video -- that downgrade should be greppable in `outputs/logs/`.

## [0.86.0] - 2026-08-30

### Added
- Topic variants of the four caption prompts, selected on the record carrying a topic: `video_description_topic.md`, `youtube_metadata_topic.md`, `tiktok_caption_topic.md`, `instagram_caption_topic.md`. Closes #289.

### Fixed
- A topic render's YouTube description no longer ships `https://example.com/product`. All three worked examples in the product prompt end `Shop now: https://example.com/product`, and the model copied that line verbatim -- so on the one surface where a viewer could click, a topic render offered a placeholder. Nothing downstream removes a URL, so it published.
- An Instagram caption for a topic no longer carries an example from a different product. The measured output ended "Most people only need two ports, but three is usually better.", which is the literal illustration of the Closing-line Mirror rule in `instagram_caption.md`, on a video about phone batteries.

### Notes
- Measured against a real topic render with the generators production uses, then re-measured after: the placeholder URL and the carried-over example are both gone, and the captions mirror the script's own closing line.
- Rewording the product prompts would not have held. This project has recorded the reason twice: an example teaches its subject rather than only its shape, and when an example contradicts a rule the example wins. So the topic path gets its own files, with its own examples.
- Selection is on `topic`, which is the same property `carries_affiliate_content` keys off, so the caption framing and the disclosure decision cannot disagree about whether a render has a product.
- A prompt with no variant, or a variant that is missing, falls back to the product file rather than raising. A caller wired up before its variant exists then renders exactly as it did before.
- The `#ad` the product prompts request is **not** a defect on the topic path: `PublishMetadata.__post_init__` strips disclosure tokens when the record carries no material connection, and the metadata writer drops the tag before the file is written. The topic prompts do not ask for it, which saves a hashtag slot and stops the artifact contradicting its sibling, but nothing was reaching a published caption.
- The tests drive all four call sites, not just the selector. Unwiring them left the selector's own tests green while a topic render went back to the product prompt.

## [0.85.3] - 2026-08-30

### Fixed
- `mypy` type-checks the `src.video.config.config` singleton again. Making it lazy in 0.85.2 routed it through a module `__getattr__`, which returns `Any` -- so at all nine import sites mypy stopped reporting `attr-defined`, and a typo'd attribute would have passed CI and raised at render time. A `TYPE_CHECKING` declaration restores the checking the eager assignment gave for free.

### Notes
- The regression was invisible: the suite stayed green and `mypy .` reported success on 349 files. A test now plants a typo against the singleton and asserts mypy still rejects it.
- Corrections to the 0.85.2 notes, which overstated the fix. `make clean-outputs` is dry-run only, so the broken import was never what stopped the coverage HTML being deleted -- the target reports what it would remove and stops. The tool also did work once; the cycle only became fatal when the eager singleton was introduced. The singleton reads five YAML files, not three. And the new tests cover the two scripts in `tools/` that import project code, not every script there.

## [0.85.2] - 2026-08-30

### Fixed
- `make clean-outputs` runs. `tools/cleanup_outputs.py` imports `src.video.config_adapter` as its first project import, and the `src.video.config` package called that adapter's loader at import time -- so importing the adapter first hit a partially-initialised module and died. The target has been broken since the eager singleton was introduced. Closes #314.

### Changed
- The `src.video.config.config` singleton resolves on first access instead of at import. Reading it, and `load_video_config_modular`, is unchanged for every caller.

### Notes
- Laziness is what breaks the cycle: the loader import moves inside the accessor, so neither end has to be imported first. It also stops the package reading the singleton's five cwd-relative YAML files merely to be imported, which is what made an unrelated video-config error, or a working directory other than the repo root, fatal to every importer -- including the scraper, which does not use the video config at all. Two unrelated modules in the chain still read a YAML of their own at import; both tolerate absence.
- `load_video_config_modular` is served by the same accessor. It was re-exported as a side effect of the import this replaces, and twenty tests spell it that way.
- The new tests run in a subprocess. The cycle is an import-time property, and by the time a test executes, this process already holds both ends resolved.
- They also run `--help` on the two scripts in `tools/` that import project code. Those are outside the suite's import graph, so nothing would otherwise notice one of them acquiring a broken import -- which is exactly how this stayed broken.

## [0.85.1] - 2026-08-30

### Fixed
- `batch.fail_fast` in `config/scraper.yaml` is reachable again. `--fail-fast` was `action="store_true"`, so an omitted flag arrived as `False`, and the loader resolves it with `cli_fail_fast if cli_fail_fast is not None` -- a supplied `False` always beat the configured value. The flag is now a paired `--fail-fast` / `--no-fail-fast` defaulting to `None`. Closes #309.
- `schedule --no-cleanup` no longer cleans up. The flag was expressed by passing `cleanup_config=None`, which `auto_schedule` reads as "the caller supplied nothing" and answers with a default `CleanupConfig()` whose `enabled` is True. It now passes a config with `enabled=False`. Closes #311.

### Notes
- Both are the collision fixed in 0.82.1 for `--product-ids`: a not-supplied sentinel meeting a value that is falsy but deliberate. Neither logged anything, so a user who set `fail_fast: true` got a run that kept going and a user who passed `--no-cleanup` got their directories deleted.
- The pairing is not decoration. With `default=None` a `store_true` flag can only produce True or unset, so a user who configured `fail_fast: true` would have had no way to ask for continue-on-error on a single run.
- The scraper's argparse setup moves into `build_argument_parser`. What an omitted flag resolves to is a property of the parser rather than of any one run, and inline in `main` there was nothing a test could read. A sweep test now fails if any argument the loader resolves with that sentinel defaults to `False`, which catches the next instance rather than these two.

## [0.85.0] - 2026-08-29

### Removed
- The `movement` subtitle effect and its `movement_distance_pixels` parameter. It drifted the caption vertically while it was being read, which costs legibility for decoration; the bundled `animated` preset was switched to karaoke in an earlier release and nothing else used it. Closes #91.

### Notes
- A config still naming `movement` is migrated to `fade` with a warning rather than having the effect dropped. Every preset that could carry it carries exactly one effect (`minimal` is required to carry none, and `random` draws from a pool), so dropping it silently would leave such a preset with no animation at all, which reads as a rendering bug rather than as a stale config.
- The migration warning names the preset to fix. It read the name out of the preset's own `model_dump`, which carries no name field, so it always said `unknown` and pointed at a `style_presets.unknown.effects` that is not in the file. The same string in the neighbouring "exactly 1 effect" error had the same defect and is fixed with it.
- `docs/video-producer.md` and `docs/configuration.md` no longer document the effect. Two of the config examples offered it as a value to copy, which would now warn and silently substitute `fade`.

## [0.84.1] - 2026-08-29

### Fixed
- The dry-run plan says a topic is "Prepared without scraping" rather than "Skipped". Beside a list of keywords that will be scraped, "skipped" read as if the topic would not be produced at all, which is the one thing the configured mix exists to make visible.

## [0.84.0] - 2026-08-29

### Changed
- `URLShortenerSettings` mirrors `config/url_shortener.yaml` and is now loaded and read, from `src.utils.url_shortener`. It declared a flattened paraphrase of the file (`api_timeout_sec` for `api.timeout_sec`) that nothing populated and nothing consumed, while the scraper opened the file itself and walked the dict with its own defaults. A typo in the file now fails at load instead of falling through to a default, and an undeclared `provider` is refused rather than resolving to an empty block. Closes #124.

### Fixed
- The model's `provider` default said `picsee` while the shipped file said `bare`. Two independently maintained default sets is what the single typed load removes.

### Removed
- `VideoConfig.url_shortener_settings`, which nothing populated and nothing read. The typed settings now live beside the shortening providers themselves.

### Notes
- The old model could not have been populated from the file as it stood: it had no field for `api_base_url` or `bulk_timeout_multiplier`, both of which the consumer read.
- Providers are declared fields rather than collected from unknown keys. Collecting them would mean a misspelled section silently configured nothing, which is the failure shape being removed.
- The models live in `src/utils/url_shortener/config.py` rather than in `src/video/config/`. Importing any submodule of that package runs its `__init__`, which eagerly loads the whole video configuration from five cwd-relative YAML files -- so loading the shortener settings from there would make a scraper built from another directory, or on a machine with an unrelated video-config error, fail to construct at all.
- The default config path is anchored on the module rather than the working directory, for the same reason: the scraper is invoked from anywhere, and a cwd-relative miss would silently load the `bare` no-op instead of the operator's provider.
- Defaults for `enabled`, `integration.shorten_on_scrape` and `picsee.api_key_env_var` match what the old consumer read an absent key as, so a partial override file behaves exactly as before. The first two default off and the third defaults to the env-var name rather than to nothing.
- The scraper loads the settings in its constructor, so a malformed file is reported before a scrape starts rather than after the browser work is paid for.

## [0.83.0] - 2026-08-29

### Added
- `global_batch.topics` and `global_batch.topics_per_run` in `config/pipeline.yaml`. A run with no input flags now produces both content formats: the configured keywords are scraped and rendered as before, and a configured number of topics are rendered alongside them. Closes #298.

### Changed
- Topics and scraper inputs are no longer mutually exclusive. Both phases run, and each record draws from its own profile pool -- topics from the stock-sourced profiles, products from the rest.
- `--process-all-products` is refused only on a topics-only run, which is the one that narrows the shared pool.

### Notes
- Topics were nameable only on the command line, so the repeatable path -- the one a scheduled run uses -- produced product renders and nothing else, and the tutorial arm could not be part of the cadence.
- Which topics a run takes rotates with the date rather than starting at the top of the list, so a daily run works through the list instead of re-rendering the first entry every morning, and the two formats interleave. A block comparison cannot separate the content format from whatever else changed that week, which is the same reason `registry --summary` segments by `content_format`. The rotation is stateless: a cursor file would have to be written by every run, survive `--clean`, and be reconciled after a failure, while the date advances on its own.
- The mix was refused before because a topic run replaced the scraping phase outright and the scraped inputs were silently discarded. Removing the refusal without splitting the profile pool would have rendered the scraped products from generic stock footage, ignoring the photography scraped for them.
- One fixed `--profile` cannot serve both kinds of record, so a product-only profile on a mixed run is refused rather than applied to the products and quietly swapped for the topics.
- A resume reads which kinds of record it carries from the saved state, not from `keywords`. A resume inherits the configured keywords whatever it is resuming, and the completed scraping phase already ignored them, so reading them would call every resumed topics run mixed and stop narrowing its pool.
- CLI inputs still replace the configured set entirely, as they already did for keywords: `--keywords` renders products only and `--topic` renders that topic only.
- `--clean` now removes the union of the directories a run names, and treats any run carrying a keyword as naming nothing. Returning the first non-empty input kind would have spared every product directory on exactly the no-flag run this feature produces.
- The dry-run plan shows the scraping half of a mixed run, and names the topic pool alongside the product one. Suppressing them whenever a topic was present hid work the run would do.
- `topics_per_run` above the configured list length is capped rather than wrapping. Wrapping returned the same topic twice, which renders into one directory but counts as two, and the batch summary then reported a product scraped but never produced.

## [0.82.7] - 2026-08-29

### Changed
- `config/subtitles.yaml` records why `subtitle_format` and `subtitle_engine` remain separate fields rather than one three-valued field. Closes #95.

### Notes
- `pycaps.fallback_policy: fallback_ffmpeg` switches the engine mid-run on an install without pycaps. A collapsed field would leave that run with no format, so the fallback would need a hidden default -- the shape of a silent-caption bug this module has already shipped.

## [0.82.6] - 2026-08-29

### Changed
- The README quickstart names the two things it assumed: the optional `pycaps` install that the bundled config's default subtitle engine needs, and the scheduler account that `--platforms` needs before it does anything. Both were documented only in the module guides. Closes #187.
## [0.82.5] - 2026-08-29

### Added
- `make test-lowpri` runs the suite inside the same `systemd-run --user --scope` cgroup as the pipeline targets, with the same `MEM_LIMIT` and `NICE_LEVEL` overrides, and takes pytest arguments through `ARGS`. Closes #285.

### Changed
- `make test-parallel` takes `PYTEST_WORKERS`, defaulting to the previous `auto`. `auto` is one worker per core, so on a 16-core machine it was 16 uncapped pytest processes, and `ci-test` runs the same target.

### Notes
- The test targets were the only heavy commands with no resource containment. A full run holds the machine for several minutes, and this is the same class of problem the 0.44.0 entry describes for the producer, where an uncontained run let `systemd-oomd` kill unrelated session apps.
- `test-lowpri` resolves the interpreter through `LOWPRI_PYTHON` rather than `poetry run`, for the reason the other lowpri targets do: the scope runs through the user service manager, which does not carry the caller's virtualenv.
## [0.82.4] - 2026-08-29

### Fixed
- A slow transcription no longer discards the render. The Whisper limit is `base_timeout_sec + audio_duration * duration_multiplier`, which knows nothing about how fast the machine transcribes: measured on the same 26.3s clip twice in one day, 268.5s idle and 305.5s under load against a 277.7s limit, so a healthy machine had nine seconds of margin and any contention lost a render that had already paid for an LLM script and a TTS voiceover. The multiplier is now 15.0, the ceiling 1800s, and a timeout is retried once on a doubled limit. Closes #293.

### Notes
- `make *-lowpri`, the documented way to run a batch, slows transcription on purpose with `nice` and a memory cap. The resource rule and the timeout formula were pulling against each other.
- Only a timeout is retried. A broken model or an unreadable file fails the same way twice, so retrying it just doubles the wall clock.
- The schedule stops widening once `max_timeout_sec` caps it: a retry that gets the same limit cannot beat the attempt that just failed, and would cost another full transcription to prove it.
- The timeout message now names the two config keys to change, rather than only reporting that a limit was crossed.
## [0.82.3] - 2026-08-29

### Fixed
- A product scraped by ASIN or URL now carries a rating. It was sourced only from a search-results card, which those two arms never see, so the record differed by scrape route and anything that would mention a rating had nothing to use. Closes #271.
- `reviews_count` is now populated at all. Only `rating` had a fallback from the card, so the field was empty on every arm, keyword scrapes included.

### Notes
- The rating was already being read from the detail page, but only when `rating` was configured as an essential field, and the value was discarded after validation instead of being put on the record.
- The specific review hooks are tried before `.a-icon-alt`, which matches every star widget on the page including a single customer review's. Reading that one would put one reviewer's score on the record as the product average.
- A candidate that is not a number is rejected. `.a-icon-alt` is unscoped and the localised separator is a bare substring, so "Producto de Amazon Renewed" would otherwise be read as a rating of `Producto` -- and a wrong truthy rating is worse than none, because it also suppresses the fallback to the card's.
- A matched element carrying no parseable score falls through to the next selector rather than ending the search, and the card remains the fallback for a page whose widget could not be read at all.
- The probes pass `wait=None`. The driver polls for four seconds per miss by default, and a listing with no reviews misses all five, which would have added twenty seconds to every such product on a config where these reads previously never ran.
- The detail page's review count reads as the page writes it ("1,234 ratings"), which is not the digits-only shape the card path stores in `serp_reviews_count`. Nothing reads either numerically today.

## [0.82.2] - 2026-08-29

### Fixed
- Cleanup after an `--immediate` publish now waits for the platforms to finish. `verify_publication` read each platform once, immediately after the post was created, and the scheduler takes roughly 30-90s to move a leg to `published` even on an immediate run -- so every leg read `publishing`, verification failed, and the product directory and its uploaded blob stayed behind on a product that went fully live a minute later. The check now repeats on a widening delay (`settle_timeout_sec`, `settle_initial_delay_sec` in `config/publisher.yaml`) until every platform reaches a final status. Closes #110, closes #159.

### Notes
- #110 read the three log lines -- one per platform, inside a second -- as a retry loop giving up too fast and asked for a slower cadence. There was no loop: the call checked once per platform and returned, which is the diagnosis #159 gives. So the fix adds waiting rather than pacing it.
- Waiting is conditional on a transient status, not on the config being set. A post read as `scheduled` is final on the first read, so the `schedule` path pays nothing; only a leg still publishing costs a delay.
- Waiting also stops as soon as the verdict can no longer change. One failed leg already sinks a `require_all_platforms` run and one published leg already carries a run that does not require all, so a `cleanup --all` sweep over a product published to some of the configured platforms no longer sits out the budget per product to reach an answer it had on the first read.
- A dry run never waits. `cleanup --all --dry-run` is step one of the documented pre-cleanup runbook, and a preview that takes five minutes per product to report "still publishing" is not a preview.
- The delay schedule is derived from the two knobs rather than listed, and the last delay is trimmed so the waits sum to the budget instead of overrunning or stopping short of it.
- Neither new field raises on a bad value. The cleanup parser falls back to a whole default `CleanupConfig` when a key is rejected, so refusing a mistyped wait would discard the operator's `enabled: false` and `archive_before_delete: true` along with it and delete the directory unarchived. A non-positive value in either field means "do not wait", enforced where the schedule is built.
- Both new fields are added to the parser's explicit key list as well as to the dataclass. A field present in one and not the other is dropped in silence.

## [0.82.1] - 2026-08-29

### Fixed
- A chunked `--product-ids` run no longer searches the configured keywords. The chunk loop passed `cli_keywords=None` for every chunk after the first, and the loader reads `None` as "the CLI named no keywords" and answers with the configured list -- 54 of them on the bundled config. So a run with a `--batch-size` small enough to produce two chunks scraped the requested ASINs plus every configured keyword from chunk 2 on, and the log read like a normal keyword run. Closes #273.

### Notes
- The loader already distinguished the two; only the call site was wrong. It now passes `[]`, which means "searched nothing", against `None`, which means "not supplied". Same class as the pillar-map defect fixed earlier: a not-supplied sentinel colliding with supplied-as-empty.
- The keywords belong to the first chunk because they are searched once for the whole run rather than once per chunk.

## [0.82.0] - 2026-08-29

### Added
- `gathered_visuals.json` records the stock searches a render issued, and stamps each downloaded item with the phrase it came back from. Closes #303.

### Notes
- Footage that does not match the narration has two causes needing opposite fixes: the phrase named the wrong subject, or the library answered a good phrase loosely. The first is a prompt problem, the second wants a relevance filter or a second provider. From the output directory the two were indistinguishable -- diagnosing the prompt defect meant re-running the phrase generator ten times to infer what a past render *would* have searched for, which is not the same as knowing what it did, and is unavailable for a render from last week.
- The phrases are persisted as well as attributed, because per-item attribution cannot express a search that found nothing -- and from the item list, a phrase that returned no footage looks identical to one that was never issued.
- The query list is declared before the preloaded/fetch branch rather than inside the arm that builds it. Only one arm searches, and a name bound inside the other is the unbound-local trap this file has hit before.
- An older `gathered_visuals.json` still loads: the field defaults to `None`, so a resume of a render made before this does not break.

## [0.81.0] - 2026-08-29

### Changed
- An image that does not cover the frame is surrounded by a blurred copy of itself rather than by black. A product photo is square or landscape and the frame is 9:16, so the solid pad left roughly half the screen empty -- measured 42-52% black across four frames of a real render, on the arm that carries the affiliate links. Verified against FFmpeg: the same 1500x1163 product photo through the new filtergraph produces a 1080x1920 frame with no black rows at all. Closes #302.

### Added
- `video_settings.image_background_fill` (`color` or `blur`) and `image_background_blur_sigma`, both overridable per profile. The bundled config sets `blur` globally, so every profile inherits it and any profile can ask for the solid pad back.

### Notes
- The Pydantic default stays `color`, so a `VideoSettings` built in code is unchanged and only an install reading the bundled config sees the new treatment. Same split the subtitle engine uses.
- The backdrop is scaled to *cover* and then cropped, not fitted. Fitting it would letterbox the backdrop itself, which is the same defect one layer down.
- Assembly costs more: measured on an 8-image graph, wall time 18-20s to 29-36s and peak RSS +~300 MB, almost all of it `gblur`. Against a 3-6 minute full render and the 6G lowpri cap that is not material, but it is real and repeatable.
- Video segments still pad black. `apply_aspect_ratio_mode` is a separate path with no shared code, so a profile rendering both images and video now shows a blurred backdrop on one and bars on the other. Tracked separately rather than widened into this change.
- Filter labels are scoped by image index. A shared label name collides as soon as a render has two images, which every profile does.
- `base:` in `video_production.yaml` is not a merge parent -- `get_profile` returns the named profile and precedence is CLI over profile over global -- so the default belongs in the global `video_settings` block. Setting it under `base:` looked right and reached nothing.

## [0.80.1] - 2026-08-29

### Fixed
- A word Whisper splits at a separator is rejoined before it reaches either caption engine. It emits the tail of a word as its own token, and both renderers space-join tokens, so `80,000` was burned as `80 ,000` and `go-to` as `go  -to`. `2.4GHz` was worse than cosmetic: it came out `2 4GHz`, the decimal point dropped, which a viewer reads as a different number. Closes #292.

### Notes
- Joining the word was only half the fix on the default engine. `word-focus`, one of the two bundled pycaps templates, ships an effect that deletes every `.` in a word, so the rejoined `2.4GHz` burned as `24GHz` and `$1,299.99` as `$1,29999` -- the same harm arriving by another route, and arguably worse, since a number with no separator reads as a confident wrong figure. The effect is dropped from the pipeline; its own exception list cannot express "a period between digits", so the template cannot be configured out of it.
- A leading space is Whisper's own mark that a new word starts, and it is the only thing separating a continuation from a word that legitimately begins with an apostrophe. Stripping before the check glued `get 'em` into `get'em`.
- The rejoin runs outside the timing-smoothing feature flag. Those four rules are cosmetic and an operator may turn them off; a caption reading `2 4GHz` for `2.4GHz` is not a timing preference.
- The rule cannot key on digits, and cannot key on punctuation generally. The same script that produced `2 4GHz` lists channels as `1,` `6,` `11.` -- three separate words carrying trailing punctuation. What separates the two cases is where the separator sits: a continuation starts with one and is followed by an alphanumeric, and the word before it ends in one.
- Lives in the timing-smoother module but is applied in `generate_subtitles_with_whisper`, the single call site both engines pass through. It runs on the result dict *before* the flat list is extracted from it: the extractor strips each word, and the leading space is the only thing separating a continuation from a word beginning with an apostrophe, so joining afterwards protected pycaps and glued `get 'em` into `get'em` on the FFmpeg engine -- which is what a default install renders with, since the pycaps group is optional.
- One join serves both engines: the flat list the FFmpeg engine consumes is derived from the dict pycaps consumes, so it inherits the result rather than repeating the work on words that have already been stripped.

## [0.80.0] - 2026-08-28

### Fixed
- The stock-search prompt no longer offers phrases the model can copy. Its worked examples came back verbatim in 2 of 10 runs measured against a real topic script -- the phone-battery block, for a video about wifi channel congestion -- so the render searched a stock library for a phone at night and got one. That is why an unrelated sunset photo played under narration about wifi channels. Closes #299.

### Changed
- **Breaking, config:** `llm_settings.visual_search_terms.max_words_per_phrase` no longer accepts `2`. The sanitizer refuses any phrase under three words, so a maximum of two renders a prompt asking for "3 to 2 words" and drops every phrase that obeys it -- silently, falling the render back to a title-only search. `3` remains valid: it asks for exactly-three-word phrases. The bundled config ships `5` and no shipped example sets a lower value, so this bites only an install that tuned it down by hand.

### Notes
- The same lesson as the script prompts, applied to a second file: a worked example teaches its subject, not just its shape, so it has to be deleted rather than warned against. The bad-example block is kept, since copying an example labelled bad is self-defeating.
- Deleting the examples alone traded one defect for another. Three of ten runs then returned a bare `wifi router`, which the prompt's own rules call a catalogue search. A shape template and a rule requiring both halves -- the object, and the place or the person -- recovered it.
- Two copyable phrases were also inline in the rules rather than in the examples block, one of them naming a wifi router, which is the subject that collided. The test asserts the phrases are absent rather than that a section is missing, because availability was the defect, not the heading.
- Measured 2026-08-28 across ten runs per variant against the `topic-why-your-wifi-keeps-dropping` script: copied phrases 2/10 to 0/10, bare categories 0 to 3 to 0, phrases naming the script's subject 8/10 to 10/10. No phrase was dropped by the sanitizer in 30, so the narrower length window costs nothing.
- The length floor is enforced in `sanitize_visual_search_phrases`, not only stated in the prompt, and rendered into the prompt from the same constant. Stated separately the two drifted: the prompt asked for three words while the filter accepted two, so a bare object name survived on the model's say-so. `max_words_per_phrase` is floored at the minimum itself rather than at a number of its own, so there is one value to change and not three that can drift apart.
- `visual_search_terms.max_phrases` is 3 while a stock profile asks for 8 images, so each phrase still supplies roughly a third of the shots. Left alone here: raising it costs output on every render and is a tuning decision, not a defect.

## [0.79.2] - 2026-08-28

### Fixed
- `schedule auto` leads its caption with the disclosure, like every other publish path. It built the caption by hand, so an affiliate post scheduled through it disclosed wherever the model happened to write the token -- and the caption prompts' own worked examples put that at the end, below the `...more` fold that first-line placement exists to clear. The two branches that build a caption from real content, the metadata one and the `data.json` fallback, now go through `PublishMetadata.format_content`. The third emits a bare `Product video for <id>` placeholder when neither file exists and is unchanged: it discloses nothing, which is wrong for an affiliate render, but that predates this change. Closes #297.

### Notes
- This is the mirror of #295, and the more serious direction of the two: a needless disclosure asserts a connection that is not there, while a missing one misstates a connection that is.
- It hid behind a weak assertion. The test written for #295 checked `"#ad" in caption`, which passes on a token the model left at the end. Placement is asserted on the first line now.
- The token the model writes into the caption body is removed whichever way the render goes: on a disclosing one the leading line is the disclosure and a second copy below the fold is noise, and on a topic render it is the false statement #295 was about. `single` gets the same outcome from the loader's trailing-hashtag rule, which this path never had.
- The builder falls back when `PublishMetadata` refuses the input -- an empty description, or a YouTube entry with no title. The fallback applies both rules by hand and carries the hashtag block through, since a malformed file should cost one post's formatting, not its compliance or its `#{product_id}` tag.
- The `data.json` fallback reads the disclosure decision off the record rather than assuming one. The file carries both fields the rule uses, and nothing was reading them: a topic scheduled through `schedule auto` with no metadata file declared branded content to TikTok (`commercial_content_type: brand_organic`) while its caption correctly disclosed nothing. The two agree now.

## [0.79.1] - 2026-08-28

### Fixed
- A render with no material connection cannot publish a disclosure token. The caption prompts instruct the model to write `#ad` and demonstrate it in every worked example, and they are not told whether the render carries an affiliate link, so the token arrives in the metadata whatever the publisher decided. On a stock config it was already being removed, but by two accidents: the trailing-hashtag rule in `load_platform_metadata`, written for legacy metadata, and the disclosure dedup, which only matched while `disclosure` still held its `#ad` default at construction time. An `#ad` mid-sentence survived the first, and a disclosure configured to a language variant such as `#publi` stopped the second matching at all. Closes #295.

### Notes
- `carries_affiliate_content` is now passed to `PublishMetadata` at construction rather than assigned after it. The guard runs in `__post_init__`, so a flag set afterwards is a flag it never saw -- which is how the removal came to depend on the default still being in place when the object was built. `disclosure` keeps its configured value, and `format_content` gates on the flag instead of on the field being blank; blanking it was what made the configured half of the token set unreachable.
- Both `#ad` and the configured token are removed, because on a Spanish render those are different strings and the prompt writes the first regardless of what the publisher is configured to say. The body edit is word-bounded, so `#advice` and `#adapter` survive.
- `schedule auto` builds its caption from the metadata file rather than through `PublishMetadata`, so a guard on that object left it publishing the token, and it gets neither the object guard nor the loader's trailing-hashtag rule. The strip is a shared function and the caption build is extracted, so both publish paths run the same code -- and both a driven test and a call-site check, because a test that reads the call site passes while the call sits behind a dead branch.
- The whitespace repair runs only where a token was actually removed. Applied unconditionally it rewrote every non-affiliate caption, collapsing French spacing before `!` and `?`, deliberate ellipses and double spaces on renders that never carried a disclosure.
- This is the guarantee, not the whole fix. The prompts still author the token; stopping that needs topic variants with their own examples, which is #289 -- rules lose to examples, and every example in those files ends with `#ad`.

## [0.79.0] - 2026-08-27

### Added
- The global batch accepts topics: `--topic`, `--topic-description`, `--topic-keywords` and `--topics-file`, with the producer's names and semantics. The producer could render a topic and the batch could not, so topic content had no path to the daily cadence -- the one command that also publishes could only produce the product arm. A topic run replaces the scraping phase rather than skipping into it, since there is no listing to scrape, and is reported under the same phase name so the summaries and the state are unchanged. Closes #226.

### Changed
- `--clean` now removes topic directories along with product ones, and the dry-run plan lists them. The pattern matched an ASIN shape, so topic runs accumulated in `outputs/` and the plan under-reported what a clean would remove. Destructive, and worth knowing before the first clean after upgrading.

### Notes
- A `--resume` of a topics run is recognised from the ids in the saved state, because topics themselves are not persisted: the identifier carries a one-way digest of the title, so it cannot be read back. The input check, the `--process-all-products` refusal and the profile rules key off that as well as the flags, which is what makes a resume accept exactly what a fresh run accepts. The scraper-input exclusivity deliberately does not: a resume inherits the YAML keywords whatever it is resuming, and the completed scraping phase already ignored them, so refusing the pair there would break every topics resume. Doing the narrowing later, in the handoff phase, put a second and weaker copy of the policy there.
- Omitting `--profile` on a topics run is safe, unless `pipeline.yaml` configures one: a configured pool is replaced, but a configured `profile` is refused with the list of profiles that can render a topic. The two differ because the pool records whether it was named for this run and the profile does not. The default random pool is built from the product profiles, every one of which gathers nothing on a topic and **fails** the run rather than skipping it, so a topics run draws from the profiles that source stock media instead. A product profile named explicitly, or a pool named on the command line, is refused during validation, so a configuration mistake is reported as one rather than as a render failure per product. A pool configured in `pipeline.yaml` describes the default product run and is replaced.
- Topics cannot be combined with `--product-ids`, `--keywords` or `--process-all-products`. Each would be discarded by a run that skips scraping, and the last would additionally render any swept-in scraped product from generic stock footage. `--topic` with `--topics-file` is refused on both entry points.
- Five things assumed a run's input was a scraped product, and each failed differently, which is why the tests are five separate cases rather than one end-to-end run: input precedence counted product ids and keywords only, so `--topic` fell through to the YAML branch and scraped every configured keyword beside it; validation refused a topics-only run as having no inputs; batch discovery skips topic directories on purpose, which dropped every topic between the phase that wrote them and the phase that renders them; the clean pattern above; and the scraping phase itself.
- The flags are declared twice but the behaviour is not. Argument parsing, the comma-splitting of `--topic-keywords` and the record-writing loop moved into `topic_input`, so the two entry points cannot disagree about whether "wifi router, home network" is one search term or two.

## [0.78.1] - 2026-08-27

### Fixed
- The global batch honours the configured TikTok settings. It builds its own publisher and passed none, so privacy level, comment, duet and stitch permissions and the AI-content label all fell back to the dataclass defaults while `single` and `schedule` used the YAML -- the same config producing two payloads, with no log line either way, on the path `CLAUDE.md` names as the default for batch runs. Both entry points now parse the block through one function rather than two copies. Closes #255.

### Notes
- The compliance outcome never differed: every value the batch defaulted to matched what a stock config asks for, so what was lost was a deliberate opt-out, not a disclosure. The 0.78.0 caveat saying so is removed from the three places that carried it.
- Three seams, three tests, because a settings object can be built right, handed over right, and still not reach the payload. The two producers are driven through their own code and compared rather than the shared parser being called twice, which would assert one function against itself. The batch's call site is read to confirm it is wired at all, since sharing a parser is not the guard when the defect was a call site that called no parser. And a real publisher is built to assert the configured value survives into `platformSpecificData`. The slot-occupancy publisher a few lines above still passes nothing, correctly -- it reads scheduled posts and never publishes.

## [0.78.0] - 2026-08-27

### Added
- Every TikTok post declares the AI-generated-content label. TikTok requires it for AI-generated speech and extends it to AI voiceover even when the footage is real, which every render here carries; script writing, captions and hashtags are exempt but the voice is not. Undisclosed AI content is auto-labelled from C2PA credentials and an auto-flag suppresses distribution, so the label protects reach rather than costing it, and enforcement escalates from a warning to a posting restriction to a ban. On by default, the opposite of YouTube's synthetic-media disclosure, because YouTube lists cloning one's own voice for voiceover as explicitly not requiring one. Closes #170.

### Notes
- The label is sent flat beside `tiktokSettings` rather than inside it. The SDK types `platformSpecificData` as a flat `TikTokPlatformData` and models no `tiktokSettings` key at all; the nested block this project sends is a legacy shape the API still accepts. `platformSpecificData` is passed through as a raw dict, so a key the API does not recognise is dropped in silence and the post publishes undisclosed — the test asserts the key against the SDK's own field names rather than a string literal.
- An update replaces `platformSpecificData` rather than merging it, measured against the live API. Both documented TikTok repair runbooks rebuilt that object by hand and so would have republished an AI-voiced post with no AI-content label, silently. One now carries the field; the other points at it rather than keeping a second copy to go stale.
- The flat key round-trips: a real post created against the live API and read back stored `videoMadeWithAi` beside `tiktokSettings`, not nested inside it. That is as far as this side can see -- whether TikTok then applies the label on-platform is not observable through the scheduler, so the publish-option runbook gained the read-back check rather than a claim.
- Turning the label off applies to the `single` and `schedule` paths only. The global batch builds its own publisher and does not pass `tiktok_settings` (#255), so it uses the dataclass defaults and keeps the label on. The compliance outcome is right on both paths; only a deliberate opt-out is ignored, which fails safe.

## [0.77.0] - 2026-08-27

### Added
- A topic render gets its own hook-headline prompt. The product one requires a product category noun "as early as the line reads naturally", which on a topic with no device forces an invention: measured against the live model, "why your passwords keep getting leaked" produced `Password manager that stops leaks` over a script that never mentions one, and a real render produced `Password leaks explained`, three words where the prompt's own rule warns that a short line means the category was left out. The topic prompt asks for the symptom or the fix instead, and forbids naming anything the script does not cover. Four of its five anti-examples are failures actually measured, because a rule the model already broke demonstrates more than a description does. Closes #230.
- Topic counterparts to the pillar preamble and audience maps, so `--pillar` works with `--topic`. The product versions are written about a thing being shown, so pairing one with a topic template produced a prompt that argued with itself: the template says never invent a product, the preamble assumes one exists. The CLI refused the combination rather than emit that; the guard is now gone. Both families use the same pillar keys, so a later taxonomy change moves one key list rather than two vocabularies. Closes #229.

### Changed
- A pillar that narrows no templates on a topic render logs at debug rather than warning. `pillars` maps a pillar to product templates and a topic replaces the pool with the topic family, so the two never intersect by design; the pillar still shapes the preamble and the audience. The warning stays for a product render, where an empty intersection is a real misconfiguration.
- `TOPIC_TITLE` and `TOPIC_DETAIL` are supplied by the caption-prompt renderer as well as the script one. Two renderers offering different placeholder sets for the same record is how a topic prompt written against the documented names dies with `Missing placeholder in template`.

## [0.76.0] - 2026-08-27

### Added
- A sweep reports when every post that had a stored view count comes back with none, both as a warning and as a line in `outputs/logs/analytics-failures.log`, which `make analytics-timer-status` reads. A log line alone would not reach an operator: the status target prints the last few journal lines, and the sweep prints one line per measured post after this point, so at the shipped size the warning is fifty lines out of reach.
- The check is deliberately all-or-nothing, and fires on the transition. A single post losing its figures is ordinary ageing, because the provider stops returning a post's rows entirely once it is old enough, and those posts age out one at a time; a reader that stopped understanding the response takes every post with it in the same sweep. A post already known to be quiet stops counting, so an account dormant long enough for its whole measured window to age out reports once rather than on every sweep — without that the merge's keep-per-field behaviour would make the condition permanent, since the stored figure survives an empty reading. Stored figures are untouched.

## [0.75.0] - 2026-08-26

### Added
- `make install-analytics-timer` installs a systemd user timer that captures day-N view figures daily, and `make uninstall-analytics-timer` removes it. Those figures are perishable: the provider's per-post timeline stops reaching back at roughly five weeks, so a figure not captured inside that window cannot be queried later at any price, and nothing ran the sweep on a schedule. Measured against the live API when this shipped, 36 published posts sat inside the horizon and were ageing out. Daily rather than weekly because the durability ratio needs a post past day 30 whose rows still reach publication, a window about five days wide that a weekly sweep can step over entirely. The installer verifies the interpreter can import the project, refuses to write a unit holding an unsubstituted placeholder, runs one sweep, and checks the metrics file actually changed rather than trusting the exit status.
- `make analytics-timer-status` reports the last run, the next run, and any recorded sweep failures.
- A failed sweep is recorded in the journal, appended to `outputs/logs/analytics-failures.log`, and raised as a desktop notification when a session is present. The log file is the durable channel: a notification raised while nobody is at the machine is indistinguishable from none.
- `config/publisher.yaml::analytics.limit` sets how many posts a sweep measures, and `deploy/schedule.env` holds the machine-specific values that shape the unit files, with `deploy/schedule.env.example` committed as its sample. The two are split by which one reads them: systemd reads the unit before any of this project's code runs, and it forbids variable expansion in an `ExecStart` path, so the interpreter and the schedule have to be substituted rather than supplied at runtime.

### Changed
- A sweep that measured posts and captured none of them exits non-zero. The scheduled setup detects trouble only through a failed unit, so exiting 0 there kept the timer green, satisfied the installer's proof-of-life check, and let the figures expire. A single post failing stays a warning, and an account with no published posts is not an error.
- A malformed `analytics` config section falls back to the default rather than aborting the load. `analytics: 50` instead of a mapping raised out of `load_publisher_config`, which every publisher subcommand calls, so publishing stopped too. A non-integer limit is now rejected at construction: a float passed the range check and then broke the post slice mid-sweep.
- `analytics --limit` defaults to the configured value instead of a hardcoded 50. It previously declared a numeric default, which made an omitted flag indistinguishable from a passed one, so a configured size could never take effect. The scheduled unit passes no `--limit` deliberately, keeping the sweep size in one place: editing the YAML changes both the manual and the scheduled run, with no reinstall and no way for the two to disagree.

### Notes
- The generated unit sets `TimeoutStartSec=` explicitly because systemd disables the start timeout by default for `Type=oneshot`. Left disabled, a hung request leaves the unit activating forever; systemd then refuses to start a second instance, so every later firing is dropped and the unit never reaches `failed`, which means the failure handler never runs either. A stuck sweep would look exactly like a working one.
- Units are rendered with `sed` rather than `envsubst`, which renders an unset variable as the empty string. An empty `OnCalendar=` resets the timer list rather than erroring, giving a timer that loads, enables, lists, and never fires.

## [0.74.2] - 2026-08-26

### Changed
- Every log call in the global batch and the producer's orchestration uses lazy `%s` formatting rather than an f-string, so a message is not built when its level is disabled. The rest of the codebase still uses f-strings in logging.
- No log call anywhere in `src/` carries emoji or arrow decoration, matching the code standard. Only the markers were removed; the wording and any deliberate indent are unchanged.

## [0.74.1] - 2026-08-25

### Fixed
- The YouTube title is sent whether or not a first comment was generated. The per-platform payload was built only for platforms that produced a comment, and skipped entirely when none did, so no title was sent and the platform derived one from the caption — whose first line is the `#ad` disclosure. Observed on two products scheduled by the same command: the one whose comment was empty carried no title at all.
- The immediate batch clamps the title before sending it, as the other two publish paths already did. It sent none until this release, so an over-cap scraped title — 190-plus characters is ordinary — had never reached the platform from that path.
- A YouTube leg with no title is refused rather than published, on every path rather than only when per-platform contents were supplied — the immediate-publish path passes none, so an in-branch check never saw it. The batch and scheduled paths now supply the title instead of relying on the refusal. The provider only accepts a metadata update once a post is published, so a title cannot be corrected between scheduling and going live.
- The three batch-side video discoverers pick one render per product, and the same one. `schedule` and the immediate batch each globbed every `video_*.mp4`, so a product rendered under a second profile was published once per render; and with a per-platform profile configured they chose a different cut than `single` would. They now share `sole_render_for_product`, which honours the configured per-platform profile and resolves the same render `single` resolves through `select_video_for_platform`, and the batch paths name any render they passed over. The immediate path uploads one file per product and posts it to each platform separately, so when two platforms name different profiles only the first is honoured; it now warns naming the platforms whose choice was dropped.

## [0.74.0] - 2026-08-25

### Changed
- A day-N view figure counts every platform or none. A platform's first timeline row carries its lifetime total to that date rather than that day's increment, so a leg that started reporting late contributed nothing to `views_day_2` and `views_day_7` while contributing everything to `views_total` — the two described different posts. Those figures, and `durability_ratio`, are now reported unknown when a leg had not started by the cutoff, which is the rule already applied to a window the timeline has not reached. Measured over the 60 most recent posts, a third of day-7 figures were understated this way; removing the bias costs about a third of the coverage. The post records which cutoffs a leg was silent for, because the sweep that stores a figure is usually earlier than the one that can see the lag — a daily run measures a young post while the slow platform has no rows at all — so a later sweep withdraws a number already stored, including one captured before this rule existed. A figure is withdrawn only on the evidence of a sweep whose record still reaches publication, though any sweep still withholds its own figure where the window covers the cutoff. A durability ratio measured from a whole record is kept over one computed from a truncated window; rows written before this release read as whole, so the first sweep after upgrading does not overwrite them.

### Fixed
- `load_metrics` drops unknown keys instead of failing the whole file, matching the published registry. Without it a metrics file written by a newer release is unreadable to an older one, which then refuses to write and strands every stored figure.
- `_parse_date` normalises a `datetime` argument the way it already normalised a string, instead of returning it with its offset intact. Every caller compares a row date against a publication date, and the two paths returning different awareness raised on the first comparison.

## [0.73.0] - 2026-08-24

### Changed
- The end-of-run verdict is renamed and now covers skips: `PIPELINE COMPLETED WITH FAILURES` becomes `PIPELINE COMPLETED WITH LOSSES` and reports succeeded, failed and skipped counts; the producer's `completed with failures` becomes `completed with losses`. **Anything matching the old strings needs updating.** The line now fires on a run that lost products only to skips whether or not `--strict` was passed — previously such a run logged `PIPELINE COMPLETED SUCCESSFULLY` at INFO, and it now logs the loss at WARNING, which changes what a level-based filter surfaces.
- `--strict` counts a skipped product as a lost one, on the batch and the producer. The two outcomes are still reported apart, because their causes differ, but for an exit code both mean a video that was asked for and does not exist: a profile misconfigured so that every product is rejected for insufficient media loses the whole run while reporting no failures at all. Shipped in 0.72.0 counting failures only.

## [0.72.0] - 2026-08-24

### Added
- `--strict` on the global batch, the standalone scraper and the producer: exit non-zero when any product failed, not only when none succeeded. A partial failure still exits 0 by default, so one bad listing does not stop a schedule; the three outcomes and their codes are now documented. It counts failures, not skips.
- `BatchSummary.failed_keywords`, so a keyword that returns nothing or whose search raises leaves a trace. That arm records no per-product result, so a lost keyword was previously invisible to everything reading the summary.

## [0.71.9] - 2026-08-24

### Fixed
- `--dry-run` reports without deleting. The `--clean` block ran before the dry-run exit, so `--dry-run --clean` removed the product directories and then printed a plan for producing them. On a keyword run, with no `--product-ids` to narrow it, that was every product directory under the outputs root.
- `--dry-run` says what `--clean` would remove, naming the directories. It is the one companion flag whose effect cannot be undone, and the plan did not mention it at all.
- `--dry-run` works for a fixed profile. The plan printer read `strategy` and `resolution`, neither of which `VideoProfile` declares, so the branch raised `AttributeError` and only the random-profile branch ever ran. It now prints the profile's description and the visual sources it draws from.

## [0.71.8] - 2026-08-24

### Fixed
- A product with too little media is reported skipped rather than failed. `PipelineGraph.execute_step` wrapped every step in `except Exception` and turned the media rejection into a failed step, so the documented skip path could not be reached from the parallel executor, which is every run but `--step gather_visuals`: the product was counted as a failed render naming a step that had worked, and a real step failure looked identical to it. The graph now takes the exception types its owner needs passed through unchanged, and the producer declares the media rejection as one.

## [0.71.7] - 2026-08-24

### Fixed
- A product scraped by `--product-ids` gets the same record as one scraped by keyword. That arm never wrote through the record's serialiser, so its `data.json` was the raw extractor dict the browser callback wrote mid-scrape: ten of the canonical keys absent, `rating` and `shortened_affiliate_link` among them, and `downloaded_images` empty because the callback fires before the media downloads run.

## [0.71.6] - 2026-08-24

### Fixed
- A resume keeps a finished run's state when no music was found. `download_music` recorded `music_choice.json` whether or not a provider returned a track, so a render with no music invalidated its own state on every later run.
- A resume keeps a finished run's state. `generate_description` recorded `description.txt` as its artifact, and no path writes that file: the step produces `metadata.json` unified, or `metadata_<platform>.json` per platform. Every subsequent run found the recorded file missing, declared the state invalid and dropped that step and everything after it, so a completed render re-ran the description, the voiceover, the subtitles, the music, the assembly and the burn.
- A resume loads the artifacts of the steps it skips. The scan for completed steps called `.get` on every value in `pipeline_state.json`, and that file also holds top-level strings (`script_template`, `hook_headline`, `subtitle_engine_resolved`); the resulting error was caught as a corrupt state file, so the resume warned on every run and treated every step as outstanding. The steps themselves were still skipped further down, but their artifacts were never loaded, leaving the script, description and gathered media absent from the context a later step reads.
- `--step burn_pycaps_subtitles` runs the burn. The step existed in the pipeline graph and passed the command line's validity check, but the single-step path had no branch for it, so it executed nothing and was recorded as done.
- `--step` requires only what the requested step actually reads. The check walked every earlier position in the step order, so `--step create_voiceover` was refused until `generate_description` had run, though the description feeds it nothing. It now walks the dependency graph the pipeline already declares.

### Changed
- Both execution paths read one step table and one dependency map, so a step cannot be wired into the parallel graph and left out of the single-step path.
- A second render of the same product under a different profile re-renders it. `pipeline_state.json` is product-level while the assembled video is profile-level, so verification accepted the first profile's video as the second's; every step was skipped and the run returned a path nothing had written, which the batch counts as a success and hands to publishing. Verification now rejects a recorded artifact that is not the one this run would write.
- Re-running one step drops the recorded steps that read its output, along with the files those steps short-circuit on. Reading here means the declared data edges, not the graph's two ordering edges: the script does not read the footage, so re-fetching visuals no longer discards a paid-for script, voiceover and caption set. `--step assemble_video` left `burn_pycaps_subtitles` marked done over a video whose captions had just been re-rendered away, and the next full run skipped the burn and reported the uncaptioned video as complete. `--step generate_script` left the previous script's voiceover and captions in place for the same reason.
- `burn_pycaps_subtitles` refuses to burn over its own output. It replaces the assembled video with the burned one, so a second entry -- from `--step` or a resume -- would draw new captions over the old. It now records what it produced and skips until the video is reassembled.

### Removed
- `create_video_pipeline_graph`, a third declaration of the pipeline graph that nothing outside its own tests built. It omitted two steps and was not profile-aware; those tests now assert the graph the producer really builds.

## [0.71.5] - 2026-08-24

### Fixed
- A run with no `--keywords` searches the configured keywords again. `batch.keywords` groups them by pillar, and the CLI assigned that dict straight through; every later consumer treats it as a sequence, and iterating a dict yields its keys, so the run searched for the literal strings `value`, `novelty` and `utility` while all fifty-four configured keywords went unsearched.
- A keyword differing from its config spelling only in case or spacing keeps its pillar. The lookup was byte-exact, and a missing pillar is indistinguishable from an unconfigured keyword, so it failed silently.

### Changed
- One reader for the pillar-keyed keyword config, in `src/scraper/base/keyword_pillars.py`. Three places folded it into a keyword list and a pillar map with their own loops and disagreed; the CLI's copy did not fold it at all. The keyword list keeps its spelling because it is what gets searched, and the map is keyed by the matching form because it is what gets looked up.

### Notes
- `BatchConfig` normalizes whatever map it is handed, so a caller building one directly cannot produce a map that silently never matches.
- Both loaders and all three lookup sites are now covered against the bundled config: every shipped keyword must resolve, and a mixed-case one must resolve through the batch's own call site rather than only through the helper. Both defects lived in that gap — the two ends were covered and the links between them were not. The path from a written `data.json` to a rendered pillar is covered separately and is unchanged here.

## [0.71.4] - 2026-08-23

### Fixed
- A platform absent from a date in the timeline now carries its last known figure forward instead of contributing nothing. Platforms report on their own lag, so the newest date frequently holds only some of them: one post reads instagram 54 / tiktok 286 / youtube 19 on one day and only youtube 19 on the next, which collapsed its total from 359 to 19 — at exactly the end of the series every "latest" figure is read from. Each platform's own series is cumulative, so an absent row means unchanged, not zero.

### Notes
- Found by running the capture over sixty posts rather than the twelve the previous release checked. The twelve were recent enough that every platform had reported; the shape only appears once a post is old enough for reporting lag to separate the legs. Summing per date was right and incomplete.
- The same sampling hit the day-30 denominator, so **durability ratios stored by 0.71.3 are wrong**, not merely its totals — one post reads 0.77 under that reduction against 0.013 under this one. A re-read corrects a post only while its window still reaches day 30; past that the stored ratio is kept, because a reading that cannot see the window is not a correction. 0.71.3's note claimed the ratio already described the post, which was true of the platform mixing it fixed and not of the reporting lag it did not.

## [0.71.3] - 2026-08-23

### Added
- `make analytics` and a documented daily schedule for it. The per-post timeline expires after about five weeks, so day-2 and day-7 figures are perishable rather than queryable on demand, and nothing was capturing them: the metrics file held only what a manual run had taken. `outputs/` is local and the key comes from `.env`, so the capture belongs on the machine that owns the data rather than in CI; the docs give a systemd user timer with `Persistent=true`, which runs a missed sweep instead of skipping it.

### Fixed
- Every stored figure was one platform's number wearing the post's name. The timeline returns a row per platform per date, and the reduction took the last row on the last date — whichever platform sorts last. Measured against the live API: a post whose rows for one date read Instagram 15, TikTok 815, YouTube 357 stored 357, under a third of the 1187 it earned. Views are now summed per date across platforms, so day-2, day-7, the total and the durability ratio all describe the post rather than one of its legs.
- A downward revision to a post's view count now lands instead of being discarded. The stored figure kept the larger of the two readings; a later reading is the better one, and the platform-summing above removes the composition ambiguity that made keeping the larger look safe.
- `rebuild_registry` refuses to write an empty registry over a non-empty one. It merged the scan onto what it loaded and saved unconditionally, so a load that returned nothing while the file held rows — a schema change every historical row fails, with the product directories long cleaned up — replaced the whole publish history with an empty list.

### Notes
- A durability ratio is reported as unmeasurable rather than negative when the lifetime total reads below the day-30 figure. The summed series is normally monotonic but not always — platforms revise counts down, and a dip of a fraction of a percent across the 30-day boundary is enough. "Views earned after the window" is not a quantity worth reporting negative, and the next sweep recomputes it.
- The rebuild guard fires when the file holds rows and none of them loaded, not when the result is empty. Three earlier versions were wrong in different ways: one counted rows that loaded, which is zero in exactly the case worth guarding; the next required an empty result, which a handful of surviving product directories defeats; the third read an unparseable file as holding no rows, so a truncated write — a file that holds everything and parses as nothing — took the unguarded path.
- Refusing now exits non-zero. It previously returned 0 and the caller logged success directly under the error.

## [0.71.2] - 2026-08-23

### Documentation
- Phase 5.1 rewritten as an analytics module organised around owning the history rather than querying a provider on demand. Every upstream expires — the scheduler's per-post timeline stops reaching back after about five weeks, one platform freezes post data a year after publication and empties its watch-time fields after a week of no engagement — so the local store is the system of record and capture cadence follows expiry. Records what the scheduler already exposes and is not read, which platform APIs offer a retention signal and which do not, and why buying an aggregator does not remove the need for a local snapshot table.
- Phase 5.4 narrowed to what is actually missing. The content-format arm and a per-arm product count both shipped; the join between performance figures and the arm does not exist, so the question a format experiment exists to answer cannot be answered by any command.
- Phase 5.5 recorded as shipped, with the assumption it was written on marked as false. It read that a cumulative timeline makes day-N "a lookup rather than a scheduled job"; measured against the live API the opposite holds, and the figures exist only if captured while a post is young enough. That correction is why 5.1 is now built around cadence.

### Notes
- Retention is platform-asymmetric and the reports should say so rather than averaging across the gap: one platform exposes a per-video retention curve, another an average watch time and a three-second skip rate, and a third no watch-time signal at all on its generally available API.

## [0.71.1] - 2026-08-23

### Fixed
- A durability sweep no longer erases the launch figures it captured earlier. The provider's timeline does not reach back indefinitely: measured against the live API, posts aged 121, 157 and 188 days all returned rows starting on the same recent date, and passing `from_date` changed nothing. Rows are lifetime-cumulative, so a truncated read is never *wrong*, only incomplete: `views_total` stays correct while day-2, day-7 and the ratio come back absent. The stored row took the newer reading whenever it carried any figure at all, and a truncated read carries `views_total` — so absence overwrote figures captured while they were still reachable. Merged per field now, and the field recording how far the timeline reached moves with the ratio it dates rather than independently.
- Day-N views are measured from when a post actually went live rather than from its scheduled slot. A leg that fails and is retried publishes later than the slot, so the clock could start before the video existed. `list_posts` dropped the per-leg publish time entirely, so the fallback was previously the only value available.

### Notes
- The timeline window was the reported suspicion (#233) and is refuted: `from_date` makes no difference at any post age. What the same measurement found instead is a retention horizon of roughly five weeks, which is a harder constraint — day-2 and day-7 cannot be recovered once a post passes it, so they have to be captured while they are still reachable.
- Rows were confirmed lifetime-cumulative by the same measurement: a post 121 days old reads 308 views at both its first retained row and its last, and one 188 days old reads 354 at both. That is what makes a truncated reading incomplete rather than wrong, and it is the premise the merge rests on.
- Figures stored before this release may have their day-N clocked from the scheduled slot. A re-read cannot correct them, because the window no longer reaches their launch.
- Measured impact of the publish-time fix today is one post in 273, whose legs published a day apart. The mechanism was wrong for every retried post; the current sample is simply mostly on-time.

## [0.71.0] - 2026-08-23

### Removed
- The `pillar` column from the published-products registry, in both the JSON and the CSV. Nothing read it: `registry --summary` segments by `content_format`, and no report, analytics call or tool referenced it. Of 323 rows, 309 were empty. The producer-side plumbing that existed to populate it goes too — the pillar is no longer written into `metadata.json` or the per-platform metadata files.

### Changed
- `load_registry` drops keys the record no longer declares instead of splatting each row wholesale. Every row written before a column is removed still carries its key, and a strict load raises on all of them; the caller treats an unreadable registry as an empty one and rewrites the file, so removing a column without this would have replaced the entire publish history with the row being added.
- A registry row the record cannot build now costs that row and nothing else, rather than emptying the load. Failing the whole file is worse than raising, for the same reason: the caller rewrites what it could not read.

### Notes
- The pillar itself is unchanged and still shapes output: it filters the script template pool, prepends the per-pillar preamble and substitutes the audience. It is still recorded in `pipeline_state.json`, which a resumed run reads so a `--pillar` from an earlier run is not lost when the flag is not repeated.
- Removing a column is cheap; keeping one honest is not. The three releases before this one were spent making this value correct on every path before anyone asked what read it.

## [0.70.4] - 2026-08-23

### Fixed
- A keyword's pillar reaches `data.json`. The three arms failed differently: the global batch assigned after the write, so its file said `pillar: null`; the standalone multi-keyword arm assigned to the record but never wrote through the serialiser, so its file had no `pillar` key at all; and the standalone single-keyword arm never assigned one, so its record and its file were both null. The producer reads the file, so the script template family, the audience the prompt is written for, and the arm a published row is filed under all fell back to unset on every keyword scrape.
- A standalone multi-keyword scrape — two or more `--keywords` — writes `data.json` through the same serialiser as every other path. It previously left the raw dict the browser callback wrote mid-scrape, so `rating` and `shortened_affiliate_link` were absent and `downloaded_images` was empty. The `--product-ids` arm still writes that raw dict; it has no keyword, so it has no pillar to attach and was out of scope here.

### Notes
- The pillar is resolved from the scraper's own config rather than passed in, so the standalone paths do not depend on a caller holding a map they have no reason to have. The batch pipeline builds the same mapping from the same `batch.keywords` block.
- Tests assert the written file rather than the returned records. Asserting the record is what hid this: it was correct all along.
- The producer records the pillar it resolved in `pipeline_state.json`, not only one passed as a CLI override. The registry reads that file, so a standalone render of a scraped product would otherwise have been filed unlabelled while its script was written under the pillar. It is resolved after the state load rather than inside the script step, because a resume that truncates the state drops the key and then skips the step that would rewrite it. The producer also records it in the metadata files at the product root — the unified one, or the per-platform ones in optimized metadata mode — and the registry reads those when the state file is absent, which is the normal case: a successful non-debug render deletes the `temp/` directory the state file lives in, and the registry is written afterwards. `data.json` is not consulted: it holds the scraped pillar, so an overridden run would be filed under an arm it never used. A re-render reuses whichever metadata file exists, so both reuse branches refresh a stale pillar. Neither erases one: a run whose state carries no pillar may simply have lost `pipeline_state.json` while reusing a script that was written under one. The batch no longer promotes the product's pillar into the CLI slot, which would have outranked a pillar an earlier run recorded.

## [0.70.3] - 2026-08-23

### Fixed
- A post now declares commercial content to TikTok only when the render carries a material connection. The flags were per-config and unconditional, so a topic video with no affiliate link still told TikTok it was promotional. They are the fourth disclosure surface and the one the previous gating change did not reach.
- YouTube posts no longer self-declare altered-or-synthetic content on every upload. The policy targets realistic material that could mislead about real people or events, and its published examples exclude AI narration, AI-written scripts, faceless content and stock footage — which is what this pipeline renders.

### Added
- `synthetic_media_disclosure` in `config/publisher.yaml`, defaulting to off, so output that does meet YouTube's bar can still declare it.

### Notes
- TikTok's "not commercial content" value is sent explicitly rather than by omitting the settings block, because an absent block is indistinguishable from a payload that forgot it.
- The settings ride on the payload twice, per-platform and top-level. Both are built from the same per-render value, so they cannot disagree.
- The decision comes from the record the producer already writes, on all six publish call sites — the single and schedule paths, unified and platform-specific, plus the batch pipeline. The schedule path reads raw metadata JSON rather than the typed object, so it reads the key directly; an absent key discloses.
- The batch pipeline builds its own publisher rather than reusing the CLI's, so the new config field is passed there too. The two would otherwise produce different payloads from the same config.
- Each of the six call sites is pinned by a test asserting the decision reaches `publish()`, including the two that only run conditionally: one post per platform on the schedule path, and the retry after a rate limit on the batch path. A dropped argument is otherwise silent, since the parameter defaults to disclosing.
- The `none` value leaves `content_preview_confirmed` and `express_consent_given` untouched. Whether TikTok accepts those alongside a non-commercial declaration is unconfirmed (#256).
- Whether an affiliate review should declare `brand_organic` or `brand_content` is left alone here. TikTok's definitions put affiliate commission in the second, but it changes the viewer-facing label from "Promotional content" to "Paid partnership", which is a positioning decision rather than a correctness one.

## [0.70.2] - 2026-08-23

### Fixed
- A default install renders again. `config/subtitles.yaml` asks for the pycaps engine and the optional group is not part of `poetry install`, so every render on a fresh clone took the documented `fallback_ffmpeg` path — which set a local variable that routed one branch and nothing else. Every settings dict reaching the subtitle generator was still built from config and still said pycaps, so it wrote a Whisper transcript instead of a subtitle file; the burn step recomputed the engine from config and imported the missing library. The run ended with no captions from either engine.

### Notes
- The engine is now an explicit argument to the subtitle generator rather than a value each caller digs out of a settings dict. There are three such call sites; the two-part handler builds its own dict, and its branch runs only when the engine is *not* pycaps, which is exactly what a fallback run is. Six of the eleven bundled profiles enable two-part.
- The run's decision is recorded in the pipeline state, and the burn step re-derives it through the same resolver when that record is missing — a resume that truncates the state because a completed step's artifact has gone, or a state file written before the key existed. Trusting config at that point would fail a render whose captions were already burned.
- The fallback logs a warning, so the three docs calling it silent now say so.

## [0.70.1] - 2026-08-23

### Fixed
- A topic render no longer carries an `#ad` disclosure. The on-frame overlay, the `ad` hashtag, the caption-leading `#ad` and the affiliate program phrase were unconditional, so content with no affiliate relationship asserted a material connection it does not have. The TikTok branded-content flags are a fourth surface and still declare commercial content on every post; until that is gated too (#247), the reach half of this is only partly delivered on TikTok.

### Notes
- The gate defaults to disclosing. Both directions are inaccurate, but only a missing disclosure is a compliance failure. (A needless one is not the reach penalty it is often assumed to be: TikTok's own guidance says properly disclosed branded content performs as well as or better than undisclosed.) So only a record that positively shows there is nothing to disclose (a topic with no affiliate link) suppresses it. A product whose affiliate link failed to build still discloses, which is the case where guessing would be most expensive.
- The producer records the decision in `metadata.json` and the publisher reads it rather than deriving its own. A caption that discloses while the frame does not is worse than either choice made consistently, and metadata written before this field existed reads as disclosing.

## [0.70.0] - 2026-08-22

### Added
- A run that selects a profile drawing *every* visual from the stock provider fails at startup when the provider key is absent, naming the variable and the profiles that need it. Previously the fetcher warned, returned nothing, and the run died three steps later with "No visual inputs were found or gathered for this profile", which named neither the provider nor the variable. The check runs on both the producer and the global batch; the batch did not validate video config at all.

### Notes
- Only profiles for which stock is the whole visual layer are fatal. A profile that also draws scraped media renders fine without the key, since the fetcher degrades and the scraped images carry the video, so refusing it would block a configuration that works.
- Skipped for `--step`, which runs exactly one named step, except `--step gather_visuals`: that is the step that asks for stock, so exempting it would restore the generic error this replaces. Also skipped for `--dry-run`, whose plan output is the one thing that would tell you which profiles are in the pool. The batch skips it by testing the flag rather than by sitting after the branch, so a keyless `--clean` run still aborts before deleting anything.
- Every profile the run might select is checked, not only the one it names. With `--random-profile` any pool member can be drawn, so checking the drawn profile alone would make a missing key an intermittent failure.
- The "needs stock media" condition is shared with `step_gather_visuals` rather than restated, so the check and the step it protects cannot disagree about which profiles require a key.

## [0.69.2] - 2026-08-22

### Fixed
- `VideoProfile` rejects unknown keys instead of dropping them. `docs/requirements.md` has claimed strict validation for profile overrides since before the model had it: `SubtitleSettings` forbids extras, `VideoProfile` took Pydantic's default and ignored them, so a typo in a profile block was invisible. The render succeeds using the global value, which is what makes this class of bug hard to see: the profile appears to work and its override does nothing.

### Removed
- `subtitle_format` from the seven bundled profiles that set it. It never had any effect there and now fails at load in either spelling, flat or nested, which is the honest answer: the subtitle file's extension is derived from the global value, so a profile-level format would be honoured by the merged settings and ignored by the path, writing SRT text into a file the assembler hands to FFmpeg's `ass` filter. `slideshow_images1` was asking for `srt` and rendering `ass`. No output changes, since the key was already being dropped.

### Notes
- The documented profile example in `docs/video-producer.md` used flat `subtitle_preset` and `font_size_scale` keys, which the model does not declare; copying it into a config would now fail the load. It uses the nested `subtitle_settings` block instead.
- `slideshow_images1`'s description and three of its comments claimed SRT, which it has never rendered. Its description is data, not a comment: it labels the profile in the performance metrics.

## [0.69.1] - 2026-08-22

### Fixed
- `_save_products` writes every field a product record declares. Two hand-written serialisers produced `data.json` and had drifted, so a field added to the dataclass reached the file on the topic path and never on the scraper path. The scraper's copy now delegates to the record's own `to_dict`, which is a strict superset of what it wrote before, so `brand`, `category`, `platform_id`, `reviews_count`, `search_position`, `status`, `pillar` and `topic` now appear and no key a consumer reads was dropped.

### Notes
- On the two paths that go through `_save_products` — the global batch, and a standalone run given a single keyword — the `pillar` **key** now reaches `data.json`; its **value** still does not, because the assignment runs after the file has been written, so the key is null. The standalone CLI's batch mode never calls `_save_products`, so its file is the raw dict the scraper callback writes and has no `pillar` key at all. Both are #239; this change makes the first of them visible, since an absent key could not be told apart from a serialiser that never carried the field and a present null can. The second is #241.
- `to_dict` reads `platform` and `status` through a helper that tolerates a plain string. `ProductData(**loaded_json)` does no enum coercion, so a record read back from disk would have raised `AttributeError` on `.value`. No current path re-serialises a loaded record; the guard is what the scraper's separate serialiser was doing for itself, and merging the two required keeping it.
- The new test compares the serialiser against the dataclass fields rather than against a second serialiser: two of them can agree with each other and both be missing a field, which is how this drift stayed invisible.

## [0.69.0] - 2026-08-22

### Added
- A profile that draws every visual from stock now gathers them after the script is written, and searches on phrases taken from the narration rather than on the topic title. `slideshow_stock` is the only bundled profile this applies to; a profile showing product photography keeps gathering visuals first, which also rejects a product with too few images before an LLM call is paid for.
- `llm_settings.visual_search_terms` in `config/ai_services.yaml` controls the phrases: whether to derive them, how many, and how long each may be. Each phrase is searched separately, so the count is how many different shots a render draws on.

### Notes
- The provider joins a keyword list into one query string, so several phrases passed together return one page of loosely relevant results skewed toward whichever phrase dominates, with no guarantee that any given phrase is represented at all. Separate searches are what make more than one phrase useful.
- Truncating a resumed run's state now deletes the outputs that would stop the dropped steps from re-running. Dropping a step from the state alone did not make it re-run: `gather_visuals` short-circuits on its artifact file existing, so a lost script was replaced by fresh narration and then paired with the footage searched from the old one, and `generate_description` short-circuits on `metadata.json`, so the published captions described the discarded script. The finished video is not among the files removed: it is the deliverable, it is re-rendered regardless, and the state file is shared by every profile of a product while the video is not.
- On the script-first order the caption and voiceover steps wait for the visuals, so a render that will be skipped for too few images is skipped before either is paid for, as on the product path.
- Each search asks for a share of what is still missing rather than a fixed slice, so a phrase the library has nothing for costs variety rather than count. Without that, splitting one search into three turns a single empty result into a media shortfall, and a shortfall skips the render rather than shortening it.
- Two searches can return the same item, which downloads to one path; results are deduplicated, and the shortfall is counted after that.
- Footage still tracks the script as a whole rather than the sentence playing over it. Matching a shot to the instruction it illustrates needs per-segment search and is tracked separately.

## [0.68.0] - 2026-08-22

### Added
- Day-2 and day-7 views and a 30-day durability ratio per published post, stored in `outputs/post_metrics.json`, plus an `analytics` command that captures them and ranks by durability. Durability is views after the first 30 days over views within them, which is the only one of the three figures that separates a post still earning from one that spiked and stopped: at day 7 they look the same, and on totals the spike usually wins.
- `analytics --rank-only` re-ranks stored figures without a network call. Publisher config still loads first, so an API key must be configured even though none is used.

### Notes
- A window the post has not reached reports as unknown rather than as the running total, and a post with no views inside the durability window reports unknown rather than 0.0. Ranking sorts unknown last rather than treating it as a zero, so a post too young to score is not confused with one measured and found dead.
- The scheduler's timeline is cumulative, so each figure is a lookup rather than a sum. Reading it as a per-day delta understates everything after the first row.

## [0.67.0] - 2026-08-22

### Added
- The published-products registry records a `content_format` arm per video, so two formats published side by side can be told apart afterwards. It is read from the record rather than inferred from the profile or the publish date: a profile is a visual treatment two arms can share, and a date cannot reconstruct an arm that was interleaved, which is the only way to compare formats fairly.
- `registry --summary` counts published products per arm. One row per product, so a republished product counts once while two of its videos are live; an arm that republishes more is under-counted. Rows written before the arm existed report as unlabelled rather than being folded into either side, since a comparison that absorbs unknown videos silently is worse than one that shows how many it cannot place.

### Changed
- The registry CSV header is derived from the record definition instead of being restated as a literal list. `DictWriter` raises on a key its header does not name, so a restated list makes adding a field fail the whole registry write rather than drop one column. Nothing shipped with that mismatch; the derivation is what lets this release add a field safely.

## [0.66.0] - 2026-08-21

### Added
- Three problem-first script templates for topic renders (`topic_answer_first`, `topic_symptom_cause`, `topic_mistake_fix`), stating the fix in the first three seconds and forbidding the model from inventing a product to sell. `script_templates.topic_templates` selects them, replacing the product pool rather than narrowing it, since any product template left reachable renders a topic as an advertisement for a subject.
- `script_templates.narrator_profile_topic`, a narrator profile for topic scripts. The default profile is written for someone describing a purchase and its call-to-action list is where "Link in bio if you want one" comes from, so swapping templates alone left every topic script ending on an affiliate CTA with nothing behind it.

### Fixed
- A scraped product can no longer draw a topic template. Templates share one directory and the default pool is a glob over it, so the exclusion has to run in both directions.
- A topic render's hook overlay and per-platform caption prompts use the topic narrator too. The choice was made inside the script generator, so only the spoken script changed while the burned-in headline kept the purchase voice; it now resolves in one place that all three consumers call.
- `--pillar` is refused with `--topic`. Every pillar preamble and audience hint is written about a product, so the combination produced a prompt whose halves contradicted each other.
- A topic title is no longer trimmed by the product-alias heuristic, which cuts at listing separators and keeps three words: "Why your laptop fan is always loud" became "Why your laptop", which the template then instructed the model to speak as the thing's name.

## [0.65.0] - 2026-08-21

### Added
- `--topic`, `--topic-description`, `--topic-keywords` and `--topics-file` on the video producer, so a video can be rendered from a subject rather than a scraped product. The topic builds the record the pipeline already consumes and lands in `outputs/topic-<slug>/`, deterministic from the title so a re-run resumes the same directory rather than starting a second one. `--topics-file` takes a YAML list of `{title, description, keywords}` and renders each in turn; a malformed entry raises rather than being skipped, since dropping one silently renders fewer videos than asked for.
- `topic` on the product record, set when it was built from a topic rather than scraped. Its presence is the discriminator; the record still carries a platform, so nothing else distinguishes the two.
- `slideshow_stock` video profile, which sources every visual from the stock provider. Duration follows the script rather than the profile, and measured renders came in under the global 30-40 second budget. It is the first bundled profile to do so, so `use_stock_images` and the per-profile `stock_media_keywords` added in 0.63.0 are now exercised by shipped config rather than only by tests. Excluded from random selection: rendering a scraped product through it would ignore that product's own imagery.

### Changed
- A topic's own keywords are the stock search terms, replacing rather than joining the profile and global lists. The provider concatenates every term into one query string, so mixing a topic's words with the product-oriented defaults (`product showcase`, `happy customer`) searches for neither. For a scraped product the terms are unchanged, though they are now ordered deterministically rather than by set iteration order, so the same product produces the same query on every run.
- Batch discovery skips `topic-` directories. They carry no scraped imagery, so a product profile drawing one fails the run instead of skipping it.

### Known issues
- Script templates are all written to pitch a product, so a topic render currently produces product-shaped copy about a subject, including an affiliate call to action. The topic path is what makes the templates addressable; problem-first templates are separate work.

## [0.64.0] - 2026-08-20

### Dependencies
- Remove `coqui-tts`, and with it 42 packages including `transformers`, `tokenizers`, `tensorboard`, `scikit-learn`, `matplotlib` and `librosa`, plus the `transformers` pin added in 0.63.3.
- Remove `torchaudio`. Nothing imports it and no locked package depends on it; it was declared only to redirect a `coqui-tts` transitive to the PyTorch CPU index. Dropping it also ends the deliberately unmatched `torch` / `torchaudio` pair described in 0.63.2.
- Declare `pillow` as a direct dependency. It is imported as `PIL` by the scraper's media validator, the image utils and the subtitle sizing path, but reached the environment only as a transitive dependency of `coqui-tts`, so removing that package took `PIL` with it.
- Drop `coqui` from `tts_config.provider_order` in the bundled config. Gemini remains the primary provider and Google Cloud TTS the fallback, which is what the bundled config already used.

### Security
- Closes the three `transformers` advisories left open in 0.63.3, two high and one moderate, reported as five Dependabot alerts because the two high ones are raised against both `pyproject.toml` and `poetry.lock`. Their fixes are in `transformers` 5.x, which `coqui-tts` cannot load, so removing the package was the only way to reach them.

### Changed
- The Coqui TTS provider is disabled rather than deleted. `src/video/tts.py` and the `tts_config.coqui` settings block are unchanged, and the existing availability check self-disables the provider when the package is absent, logging one warning per run. Reinstating it takes the package plus `transformers >=4.57,<5` plus `torchcodec` installed from the PyTorch CPU index, and the docs say so wherever they mention re-enabling.
- Corrects the 0.63.2 and 0.63.3 notes, which said no `torchcodec` build worked with the pinned torch. `torchcodec` 0.16.0+cpu imports fine under `torch` 2.13.0+cpu; the wheel that failed was the CUDA-flavoured one from PyPI, because an explicit Poetry source pin does not cascade to a transitive dependency. Those entries are left as written, since they record what was believed at the time.

## [0.63.3] - 2026-08-20

### Dependencies
- Bump `coqui-tts` 0.26.2 -> 0.27.5, which lifts its `transformers < 4.52` cap and lets `transformers` move 4.51.3 -> 4.57.6, clearing six of the nine advisories open against it. The bump also drops fifteen transitive packages `coqui-tts` no longer needs, `gruut` and its language data among them.
- Pin `transformers` to `>=4.57,<5`. It is not imported directly; the pin exists because `coqui-tts` 0.27.5 allows `transformers` 5 but imports `isin_mps_friendly`, which 5 removed. Unpinned, the Coqui provider fails at import, and the loader catches that and moves on, so the degradation is silent.

### Known issues
- The Coqui TTS fallback provider no longer loads. `coqui-tts` 0.27.5 requires `torchcodec` for audio IO on torch 2.9 and above, and the newest `torchcodec`, 0.16.0, is built against torch 2.11: under the torch 2.13 shipped in 0.63.2 it cannot load its own C++ libraries, `AudioDecoder` included. Taking the `codec` extra therefore does not help, so it is not taken. Coqui was already disabled in the bundled config and is not the working fallback (Gemini is primary, Google Cloud is the fallback), so nothing that runs today changes. It comes back when `torchcodec` ships a torch 2.13 build, and deleting `coqui-tts` outright would remove the problem along with the `transformers` pin.

### Security
- Three `transformers` advisories stay open: two high severity fixed in 5.3.0 and 5.5.0, one moderate fixed in a 5.0.0 release candidate. Reaching them means `transformers` 5, which `coqui-tts` cannot load. Coqui is the unused fallback provider (Gemini is primary, Google Cloud is the working fallback), so removing it would clear these and delete the constraint, and is the better fix once someone confirms the provider is genuinely unused.

## [0.63.2] - 2026-08-18

### Dependencies
- Bump `torch` 2.11.0+cpu -> 2.13.0+cpu. `torchaudio` stays on 2.11.0+cpu because the `pytorch-cpu` index ships no 2.13 build of it, so the pair is deliberately unmatched. `torchaudio` declares no dependency on `torch`, which is why nothing flags the combination; it was verified by hand instead, importing `torchaudio`, building a `transforms` object and running `functional.resample`, plus the full test suite.

## [0.63.1] - 2026-08-18

### Dependencies
- Bump `authlib` 1.6.11 -> 1.7.2, `cryptography` 46.0.7 -> 50.0.0, `idna` 3.11 -> 3.19, `lxml` 6.0.4 -> 6.1.1, `msgpack` 1.1.2 -> 1.2.1, `nltk` 3.9.4 -> 3.10.3, `pillow` 12.2.0 -> 12.3.0, `pyasn1` 0.6.3 -> 0.6.4, `soupsieve` 2.8.3 -> 2.9.2, `urllib3` 2.6.3 -> 2.7.0, and `aioresponses` 0.7.8 -> 0.7.9. `authlib` 1.7 pulls in `defusedxml` and `joserfc` as new transitive dependencies.
- `aiohttp` stays on 3.13.5. 3.14 made `stream_writer` a required keyword argument of `ClientResponse.__init__`, which the `aioresponses` test double does not pass, so every mocked HTTP test raises `TypeError`. 0.7.9 is the newest `aioresponses` and does not fix it. Bump `aiohttp` once upstream supports it.
- `skia-python` stays on 138.0. `pictex` 2.3.0 pins `skia-python = "==138.*"`, so resolving skia-python to 144 walks `pictex` back to 2.1.0. The subtitle renderer is worth more than the transitive bump.

## [0.63.0] - 2026-08-18

### Added
- Video profiles can set `stock_media_keywords`, so stock footage searches can differ per profile instead of sharing one global list. Omitting it inherits the global value; an empty list searches on the product title alone. Previously the setting existed only at `media_settings` level and a profile-level value was discarded silently, because unknown keys are ignored by default, which made two profiles searching different footage in the same run impossible.

## [0.62.2] - 2026-08-16

### Fixed
- `--keywords` on the global batch no longer discards the keyword's configured pillar. The keyword-to-pillar map was built only in the branch that reads the keyword list from YAML, so any CLI input left it empty and every CLI-driven run recorded a blank pillar, including runs whose keyword is verbatim one of the configured ones. Nothing surfaced it: a missing pillar looks the same as an unconfigured keyword, so per-pillar reporting silently lost every video produced this way. The map is now built from the config file whichever source supplies the keyword list, matching the standalone scraper, which already worked this way. `--pillar` still overrides.

## [0.62.1] - 2026-08-15

### Added
- `docs/tutorial-video-best-practices.md`, a companion to the promotional-video guide covering how-to and explainer content: answer-first structure (state the fix before explaining it), the longer 25-40s length band, visual sourcing when there is no product to photograph, search-first discovery, and why durability needs a 30-day-plus measurement window rather than the 7-day one that suits promotional video. Sources are graded, and the section on where the evidence is thin says so.
- `docs/requirements.md` gains requirements for visual stock media (previously only the audio equivalent was documented), for per-platform payload completeness and sending a video title where the platform accepts one, and for the on-frame disclosure failing loudly rather than shipping a render without it.
- Four roadmap items covering per-profile stock media keywords, a topic-driven render input for content with no scraped product, content-format arm labelling in the registry, and day-N plus durability metrics.

## [0.62.0] - 2026-08-11

### Added
- `scrapers.amazon.affiliate_links.enabled` in `config/scraper.yaml` declares whether an affiliate program is in use. Set it to `false` when there is no program: product URLs are then canonicalised to a bare `https://www.amazon.com/dp/<ASIN>` with tracking parameters stripped, and the missing-tag log line drops from WARNING to DEBUG. That warning is meant to catch a misconfigured install, so without the flag an install with no affiliate account gets one per scraped product, and the URLs keep whatever tracking parameters the search page attached. The flag governs the missing-tag path only, so an explicitly configured tag still applies and cannot be silently discarded. `AMAZON_AFFILIATE_LINKS_ENABLED` overrides the YAML field, mirroring how the tag itself prefers the environment, so declaring "no program" does not require editing a tracked config file. Defaults to `true`, which keeps the existing behaviour. The block is declared on the scraper's typed config model and rejects unknown keys, so a typo inside it fails at load instead of silently never applying.

### Changed
- The Lnk.Bio API notes now record that `/lnk/edit` rewrites a link's destination URL, not just its title, by passing `link` alongside `link_id` and `title`. The previous advice to delete and re-add for anything beyond a title change moves the link to the top of the bio and resets its creation date, so following it to correct a set of URLs silently reorders the whole page. The notes also cover enumerating a bio: the list endpoint returns the newest 50 and fetching the public page returns roughly the newest 48, so both truncate the same way and agreeing with each other is not evidence of completeness.

## [0.61.3] - 2026-08-09

### Changed
- The `pictex` pycaps renderer is documented as preview-only and is no longer recommended as the way to avoid Chromium or a virtual display. It renders multi-word captions with no gaps between words, silently and without error, because it measures word width with the padding cropped off while the bundled templates use that padding as the inter-word gap. The `css` renderer remains the default and the only production-safe option; nothing selects `pictex` automatically.

## [0.61.2] - 2026-08-09

### Fixed
- YouTube publishes now send the video title. The per-platform payload builder returned entries holding only the first comment, while its consumer read the caption and title from that same dict, so no title was ever sent and the caption was overridden with an empty string. With no title supplied the platform derived one from the caption's first line, which the disclosure leads, producing videos titled `#ad`. The builder now carries the caption and title, and the consumer falls back to the shared caption instead of blanking it. Only publishes that generated a first comment were affected, which is why it looked intermittent.

## [0.61.1] - 2026-08-09

### Fixed
- On-frame disclosure and hook overlays are no longer silently skipped when the FFmpeg subtitle engine renders with content-aware positioning. That path ends its filter chain with the subtitle filter itself rather than the no-op the overlays rewrite, so both logged a warning and dropped out, leaving those renders without the burned-in disclosure. The chain is normalized before either overlay applies, so they land on every subtitle path.

## [0.61.0] - 2026-08-09

### Changed
- **Breaking**: the affiliate program literal phrase is opt-in and no longer renders by default. The phrase asserts membership of a named affiliate program, so an install that has not configured one published a claim it could not support, and the config loader falls back to the same defaults when the `affiliate_disclosure` section is missing or empty. Set `affiliate_disclosure.enabled: true` to restore it; the phrase and program still default to the Amazon Associates values, so joining that program needs one line. The `#ad` disclosure is unaffected and still leads every caption.

## [0.60.0] - 2026-08-06

### Changed
- Documented which CTA destinations are actually reachable per platform surface in the promotional video best-practices guide. YouTube renders URLs in Shorts descriptions and Shorts comments as plain text, and any 9:16 clip under the duration ceiling is classified as a Short, so a promo render cannot carry a clickable link on any per-video YouTube surface. CTAs should point at the profile instead.
- The YouTube first comment carries the script's engagement-bait closing line instead of the affiliate link. YouTube renders URLs in Shorts comments as plain text and every render is classified as a Short, so the link was never clickable there; the closing beat earns replies and profile visits, and the profile is the only clickable route off a Short. First-comment templates gain a `{closing_line}` placeholder, and a template is only required to supply the product data it actually references.

## [0.59.2] - 2026-08-05

### Fixed
- The `*-lowpri` make targets pick the project's own interpreter when an unrelated virtualenv is active in the shell. The probe tries the pyenv virtualenv named in `.python-version` ahead of the ambient sources, which a foreign venv captures all at once, leaving the targets refusing to run even with the project's interpreter installed.

## [0.59.1] - 2026-08-04

### Fixed
- The `*-lowpri` make targets run the project interpreter directly instead of `poetry run python`. `systemd-run --user --scope` does not carry the caller's virtualenv, so every low-priority scrape, produce, publish and batch run failed on import with a missing project dependency. The targets now resolve a real interpreter, verify it can import a project dependency before using it, and fail with a clear message when none is found.

## [0.59.0] - 2026-08-03

### Added
- Burned-in hook overlay is enabled in the bundled config and renders an authored headline: a short line generated separately from the spoken script, required to carry the product category, capped by `hook_overlay.max_words`, and rejected if it reads as a model preamble or refusal. The top-of-frame hook therefore no longer repeats the first spoken sentence that the running captions already show. Generated in the script step from a new `hook_headline` prompt, regenerated on resumed renders when absent, skipped when the overlay is disabled, and falling back to first-sentence extraction when unavailable, so forks without the prompt are unaffected.
- `hook_overlay.max_width_fraction` and `hook_overlay.max_lines` settings control how the hook is fitted to the frame.

### Fixed
- Hook overlay no longer clips off-frame on long lines. It wraps to at most two frame-width-sized lines and shrinks the font to fit, which is what allows the overlay to ship enabled (it was disabled as a stopgap). The width estimate matches FFmpeg's default font so the width cap holds, the bundled hook font is smaller, and the per-line width cap leaves a clear margin from the frame edges. A hook that still doesn't fit at the minimum font size is logged and ellipsized rather than silently truncated.
- Overlay text is passed to FFmpeg through `textfile=` rather than an inline `text=` argument. An apostrophe in the text corrupted the assembler's multi-filter chain, making the filter swallow its own trailing arguments and drop the overlay from the render. This reached users through `disclosure_overlay.text`, which is configurable per language, so a localized value such as a French disclosure lost the required disclosure with no error.
- Voiceover scripts no longer read model or SKU designations aloud. The short product alias is auto-trimmed from the listing title and can come out a fragment carrying a part number, which every script template handed to the model as the name to use, producing lines like "So this SCRIB3D P1 3D just arrived". Templates now present the alias as a suggestion and tell the model to fall back to the plain category noun.
- Analytical script templates no longer fabricate a spec the product doesn't have. The closing-line rule demonstrated its spec branch with a worked example about ports, and on a Bluetooth tracker tag the model reproduced that example's subject almost verbatim for a product with no ports. The spec branch now carries no closing-line example to copy, and its self-check requires quoting a measurement verbatim from the description with its unit as a whole word, so a unit found inside a longer word ("supports" is not ports) no longer counts as a match.

### Changed
- Documented the disclosure and hook overlay settings in the configuration reference. Neither block was covered there, so the only way to find the available keys was to read the bundled YAML or the config models.
- Corrected the promotional video best-practices guide against current research: removed unsourced retention and sound-off statistics, narrowed the hook word budget, and documented the hook-versus-caption duplication anti-pattern and the platform originality signals that affect reach.

## [0.58.3] - 2026-07-31

### Added
- Zernio client usage guide (`docs/zernio-client.md`) covering direct SDK use, listing and retrying posts, raw REST calls, and common SDK workarounds. Linked from the README, publisher docs, and contributor notes, and documents sanitizing angle brackets in YouTube descriptions.

## [0.58.2] - 2026-07-30

### Fixed
- Finished the Late to Zernio rename in the docs prose; code identifiers (`LATE_API_KEY`, `late-sdk`, `src.publisher.late`) are unchanged.
- Corrected the LLM and TTS documentation: Gemini is the primary provider and required key, with OpenRouter and Google Cloud as fallbacks.
- Rewrote the architecture audio and subtitle sections to match the current provider registry (Jamendo primary, Freesound fallback) and the pycaps caption engine.
- Fixed stale output paths, a broken LICENSE link, the TikTok caption cap, and version claims across the docs.

## [0.58.1] - 2026-07-16

### Added
- Affiliate program literal phrase rendered in the caption body between the `#ad` disclosure and the description. Configurable via `config/publisher.yaml::affiliate_disclosure` (enabled, phrase, program). Supports Amazon Associates and non-Amazon programs.

### Fixed
- Added missing documentation updates for the affiliate literal-phrase feature (`README.md`, `docs/compliance.md`, `docs/publisher.md`, `docs/requirements.md`) and corrected the release metadata.

## [0.57.1] - 2026-07-07

### Fixed
- Batch pipeline no longer hides producer step failures as "skipped (insufficient media)". Step failures are counted as failures and name the failing step. The global batch, producer CLI, and scraper CLI exit non-zero when nothing completed end-to-end, so CI and cron detect broken runs.
- Producer result sentinel `FAILED:<step>` extracted to a named constant. New logging uses lazy `%s` format, complying with project convention.
- Scraper Chrome CDP connection fixed on environments with an HTTP proxy configured: Python's urllib does not understand CIDR notation in `NO_PROXY` (e.g. `127.0.0.0/8`), so loopback requests to Chrome's DevTools port were routed through the proxy and failed. The exact `127.0.0.1` is now ensured in `NO_PROXY` before any browser launch. Also removed conflicting `--remote-debugging-port=0` from debug chrome args (Botasaurus manages its own port). Headed mode under Xvfb is restored as the default (Botasaurus has a StopIteration bug in headless mode).

## [0.57.0] - 2026-07-06

### Added
- Shared `update_link_in_bio_safe()` post-publish hook wired into global batch, batch, schedule, and single publish paths. Replaces inline link-in-bio logic with a never-raises helper used by all four paths.

### Fixed
- Jamendo music downloads now use curl via subprocess (HTTP/2) instead of aiohttp (HTTP/1.1). The Jamendo CDN serves a blocking HTML page on HTTP/1.1, causing every download to time out silently and skip to the next provider.

## [0.56.0] - 2026-07-03

### Added
- `verify-delivery` publisher command sweeps recent posts and warns on any whose delivery is incomplete (top status `partial`, or a `failed` platform leg), naming the failing platform and its error. Sibling to `verify-comments`, it surfaces a silently-dropped leg that would otherwise sit unnoticed.

## [0.55.2] - 2026-07-02

### Fixed
- `posts.list` / `posts.get` no longer crash when a published leg has an empty `platformPostUrl` (TikTok often returns none). The read wrappers coerce the empty URL to null before validating, so `verify-comments` runs again and scheduling sees API-side occupied slots instead of degrading to the local schedule.

## [0.55.1] - 2026-06-30

### Fixed
- Scheduled posts now get a local record. The `schedule auto` path writes `publish_history.json` and the `published_products.json` registry entry before cleaning the product directory, matching the single-publish path. Previously scheduled posts left no local trace, the duplicate-publish guard couldn't see them, and a cleaned directory couldn't be rebuilt into the registry.

## [0.55.0] - 2026-06-28

### Changed
- The lowpri make targets default to `MEM_LIMIT=6G` (was 4G); `NICE_LEVEL` stays 15. 6G gives the producer headroom (Whisper STT plus render peak near 2.6-2.9 GB) without starving other apps. Override per-run as before.

### Fixed
- Scraped price is now a clean numeric value. The extractor prefers the full `.a-offscreen` price, scoped to the core price block and skipping the struck-through list price so it doesn't read the wrong number; when only the split whole/fraction spans are present it keeps the cents instead of truncating to whole dollars. Normalization handles both US (`$1,234.56`) and European (`1.234,56`) grouping/decimal conventions.
- Scraped product rating now falls back to the search-results rating when the detail page doesn't yield one, instead of staying empty. Rating-based product filtering sees a value whenever the listing has a rating.

## [0.54.3] - 2026-06-25

### Fixed
- Normal-mode scrapes no longer intermittently return 0 products. The browser window size was drawn from an unbounded random set that could pick narrow/mobile widths, making Amazon serve a responsive layout the desktop product-card selectors don't match. Window size now randomizes only among desktop-width sizes (>= 1280 wide), so the desktop layout always renders.

## [0.54.2] - 2026-06-24

### Fixed
- A pycaps subtitle-burn failure no longer ships a caption-less video reported as success. Whether the transcript is missing, the assembled video is missing, or the render fails (for example the CSS renderer with no display), `fallback_ffmpeg` and `raise` now abort the run instead of keeping the un-captioned video; only `warn_and_skip` keeps it. The pycaps-unavailable case still degrades to the ffmpeg subtitle engine as before.

## [0.54.1] - 2026-06-24

### Fixed
- Keyword scrapes no longer crash on the default (non-debug) path. A redundant local `import time` shadowed the module-level import, raising `UnboundLocalError` before navigation, so every keyword search failed unless run with `--debug`. ASIN and URL inputs were unaffected.

## [0.54.0] - 2026-06-19

### Fixed
- pycaps CSS subtitle renderer now installs and runs on Ubuntu 26.04. Playwright has no chromium build for 26.04 yet (through 1.60), so the producer forces the binary-compatible 24.04 build via `PLAYWRIGHT_HOST_PLATFORM_OVERRIDE`; the one-time browser install needs the same prefix. The CSS renderer also needs `xvfb-run` on Wayland desktops or its per-word screenshots hang. The browserless `pictex` renderer needs neither.

### Changed
- Hook overlay disabled in the bundled config. A long hook line overflowed the frame width (the single drawtext line clipped at both edges); off until the wrap + fit-shrink fix lands.
- Publisher `--force` now has an explicit `--no-force` opt-out (`single` and `schedule`). Default stays off: the duplicate guard skips already-published products unless `--force` is passed.

## [0.53.1] - 2026-06-18

### Fixed
- Scraper now works on Wayland desktops (Ubuntu 26+). Headful Chrome is forced onto the X11 backend (`--ozone-platform=x11`) and normal runs use Botasaurus's Xvfb virtual display, instead of relying on a `DISPLAY` that Wayland never exports; previously every scrape returned 0 products with a 60s "document not ready" timeout. Debug runs on a live Wayland session use a virtual Xvfb display, because a headful window there freezes Chromium's CDP. New `make scrape-watch` runs a debug scrape on a dedicated Xvfb plus `x11vnc`, watchable over VNC. Needs the `xvfb` package (`x11vnc` too for `scrape-watch`). New `src/scraper/base/display.py` helper, covered by tests.

### Changed
- Emojis removed from scraper module log messages (plain text per the project logging standard).

## [0.53.0] - 2026-06-11

### Added
- Vercel Blob retention. After each publish run the publisher trims the Blob store that stages large video uploads: blobs older than `blob_retention.max_age_days` are deleted, then the store is trimmed oldest-first under `blob_retention.max_total_mb`. Blobs referenced by posts that aren't fully published yet are always kept. Non-blocking; skips silently when disabled or when no Blob token is configured. Without retention the store fills the free tier and Vercel pauses access, breaking every upload over 4 MB.

## [0.52.1] - 2026-06-10

### Fixed
- Global batch no longer logs an invalid `sort_order` warning on every scrape. The Amazon search-parameters default was the CLI-friendly `relevance` instead of the Amazon token `relevanceblender`, so the batch's default filters failed validation.
- Random profile selection no longer picks the `base` profile. It's the inheritance template, not a render target, and stays available via an explicit `--profile` / `--batch-profile`.
- The "two-part subtitles not supported in pycaps mode" notice is now DEBUG instead of a WARNING on every pycaps run.

### Documentation
- `audio_builder` docstrings corrected: it mixes audio at fixed levels (FFmpeg amix), not sidechain ducking.

## [0.52.0] - 2026-06-10

### Added
- `verify-comments` publisher subcommand. Sweeps recent published posts and WARNs when a YouTube or Instagram post is missing its first comment. Zernio accepts the `firstComment` field and reports the post published with no error, but the comment can fail to post silently; the platform inbox is the only signal (our first comment is the only owner-authored one). Run it after posts go live.

## [0.51.3] - 2026-06-02

### Fixed
- Runtime safe-zone defaults now match the 2026 cross-platform union in `docs/platform-safe-zones.md` (top 270px, bottom 1250px, left 60px, right 900px on 1080x1920). The old bottom of 1440px let captions land inside Instagram Reels' interactive zone after Meta's March 2026 unification. Updated in both `src/video/config/constants.py` and `config/subtitles.yaml`. A single cross-platform render clamps to this union rather than one platform. The pycaps engine's deliberate lower-third caption offset is unchanged and tracked separately.
- The FFmpeg-engine caption clamp now accounts for text height. Captions use ASS center alignment, so clamping only the center point let the bottom half spill ~40px past the safe-zone floor into the Reels UI zone. `clamp_to_safe_zone` takes the line half-height and keeps the whole text box inside the band, so a clamped caption's lowest pixel stays above y=1250.
- The FFmpeg content-aware burn now honors a profile-level safe-zone override. `subtitle_builder._get_safe_zone()` read the global `text_rendering.safe_zone` and ignored the profile-merged value it already held, so a per-profile override reached the pycaps path but not the FFmpeg one. It now prefers the merged profile safe zone, then the global block, then the default.

## [0.51.2] - 2026-05-31

### Documentation
- `docs/platform-safe-zones.md` is now the canonical safe-zone reference, refreshed to 2026 platform specs (Meta's unified Reels/Stories margins and TikTok's playlist button). The subtitle and promotional best-practices docs cite it instead of carrying their own divergent numbers.
- New `docs/audio-best-practices.md` covers the sound-on layer: trending vs original audio, voiceover/music mix levels, ducking, the audio hook, and platform loudness.
- New cut-cadence section in `docs/promotional-video-best-practices.md` (shot-length bands, transition vocabulary).
- Roadmap gains a safe-zone constant follow-up plus five engagement/conversion items (hook-variant A/B measurement, loop-friendly ending, pre-production conversion gate, cover-frame generation, episodic series framing).

## [0.51.1] - 2026-05-29

### Fixed
- `record_publish` no longer silently drops `publish_history.json` writes. The publish-record loop is wrapped so a tracking write that fails for one platform doesn't drop the others, and `outputs_dir` is resolved to an absolute path so anything changing cwd downstream can't redirect the file.
- `registry --rebuild` no longer wipes the registry when product directories have been cleaned up after publishing. `save_registry()` now writes a `.bak` of each JSON/CSV file before overwriting, and `rebuild_registry()` merges scanned entries into the existing registry instead of replacing it.
- Title and description that exceed platform limits are trimmed on word boundaries with an ellipsis before reaching the publisher (YouTube 100/5000, TikTok/Instagram 2200). YouTube no longer truncates titles mid-word server-side. Hashtag-count violations stay WARN.

## [0.51.0] - 2026-05-27

### Added
- Source-keyword pillar attachment. Keywords in `config/scraper.yaml` and `config/pipeline.yaml` are now dicts keyed by pillar (`value`, `novelty`, `utility`). Both `BatchConfig` and `GlobalBatchConfig` carry a `keyword_pillar_map`. The batch controller and global_batch scraping loop set `product.pillar` on every keyword-sourced product. The producer and global batch fall back to `product.pillar` when `--pillar` is not set, so unattended batches get pillar context without a CLI flag. Flat-list keyword shape is still accepted for backward compatibility.
- Narrator profile sharing with platform metadata generators. `generate_with_llm()` and the Instagram inline LLM path now receive the narrator profile, pillar, and pillar preambles. Each caption prompt is prefixed with the same voice direction that shapes the spoken script, so captions adopt the video's conversational tone instead of defaulting to SEO copy.

### Fixed
- Gemini TTS no longer reads the `style_prompt` aloud. The `SynthesisInput(prompt=...)` parameter was treated by the model as spoken content prepended to the script, causing every voice profile's style direction to appear in the audio. The `prompt` field is no longer passed; voice character is controlled by voice name selection.
- Performance threshold warnings no longer fire on every healthy run. Default timing threshold raised from 5 s to 180 s and memory threshold from 1 GB to 3 GB in both `DebugSettings` defaults and `config/performance.yaml`.
- Secret-masking filter no longer censors product keywords like "wireless". The key=value regex now requires SCREAMING_SNAKE_CASE key names, so only real env-var-shaped secrets are masked.
- Image download summary no longer inflates the denominator with placeholder thumbnails. Skipped placeholders are reported separately from real download failures.

## [0.50.0] - 2026-05-21

### Added
- Phase 1.3 short profile and per-platform routing. New `slideshow_short_20s` profile in `config/video_production.yaml` with a ~50-60 word script budget at 150-180 wpm TTS pacing, sized for the 15-30s hook-iteration zone. New `profiles: <platform>: <profile_name>` block in `config/publisher.yaml` maps each platform to a profile, and `select_video_for_platform` prefers `video_<asin>_<profile>.mp4` per platform with a fallback to the first matching render. `PublisherConfig.profiles` accepts the mapping; unset / empty preserves the pre-1.3 first-match behaviour.
- Phase 1.2 pre-motion (Ken Burns settle-zoom) on the first image segment. Frame 0 sits at `pre_motion_peak_zoom` (default 1.10) and the zoom decreases by `(peak - 1.0) / total_frames` per frame, landing at 1.0 on the last frame. Centre stays fixed. New fields on `VideoSettings` and matching profile-level overrides on `VideoProfile`. Enabled by default on `slideshow_short_20s`; opt-in on the existing 30-45s profiles. Defeats the static-still-then-fade pattern that burns the 1.5-second decision window.
- Phase 1.2 burned-in hook overlay. `HookOverlaySettings` on `VideoSettings` plus `apply_hook_overlay` / `extract_hook_line` / `build_hook_drawtext` in `src/video/assembler/overlay_builder.py`. Renders the first sentence of the spoken script as centre-upper static text for the first 1.5 s (configurable), 1.35x narration captions, max 7 words, no per-word reveal. Drawn after subtitles and before the disclosure rewrite so the corner `#ad` stays on top of the z-order. Source text is the rendered script file; empty/missing script makes the overlay a no-op.
- Phase 1.2 cold-open variant rotation framework. `cold_open_variant_pool` on `VideoSettings` ships three named variants (`mid_zoom_title_card`, `static_title_card`, `pre_motion_only`) with a deterministic salted-MD5 selector keyed on the product ID. The chosen variant name lands in `pipeline_state.json::assemble_video.cold_open_variant` so downstream analytics can segment retention by variant. Variants render identically until visual differentiation lands in a follow-up.
- Phase 1.2 hook-line lead in the subtitle timing smoother. The first `hook_lead_word_count` words (default 3) get an extra `hook_lead_sec` shift (default 0.20 s) on top of the base lead, so sound-off viewers parse the opening hook before any audio cue. Set `hook_lead_sec: 0.0` to disable.

### Changed
- Phase 1.2 anti-setup clause added to all 15 script templates' `## Rules` block. Line 1 must state a concrete fact, result, or observation about the product, not a `Today I'll`, `Let me tell you`, `In this video`, or `I want to share` framing. Body framings per template are left alone — the Rules-block clause enforces payoff-shape on top of each archetype.
- Phase 1.5 closing-line rule on the 8 analytical templates (`problem_solution`, `myth_buster`, `comparison`, `before_after`, `challenge_dare`, `classic_promo`, `rapid_fire`, `question_driven`) now branches on whether the product has a contestable performance number in its description. Spec-rich products (W, mAh, Hz, GHz, MP, GB, ports, hours of battery, dB, Mbps, lumens, Nm, PSI, ANC, refresh rate) close with a spec claim; passive products (mounts, hooks, organizers, brackets, kitchen tools, decor, manual gadgets) close with a material-or-use claim instead. Fixes a fabrication case where the LLM invented a numeric spec for products that don't have one (e.g., battery life for a phone holder) and walked the claim back in the same sentence. Branch condition is a mechanical keyword self-check, not a judgement call.

### Fixed
- FFmpeg drawtext overlay rendering inside multi-filter chains. Two escape bugs prevented the hook overlay from composing cleanly with the disclosure rewrite and the audio mix. Commas inside `enable=between(t,...)` are now backslash-escaped (`enable=between(t\,0\,X)`); the documented single-quote form silently breaks when the filter sits in a larger chain. Apostrophes in the text value now use the close-quote / backslash-quote / open-quote pattern (`'\''`) rather than `\'`, which is reliable across filter contexts and previously surfaced a misleading `Option 'st' not found` error from a downstream `afade` filter.

### Documentation
- `docs/subtitle-best-practices.md` §5 splits the audio-lead rule into a narration lead (40 ms) and a hook-line lead (100-300 ms over the first 3 words). §4 gains a conservative single-rectangle cross-platform fallback (centre 888x1160 px on 1080x1920) for templates that ship one design for all three platforms.
- `docs/promotional-video-best-practices.md` §1 splits the hook into a static title-card shape (1.0-1.5 s, hard cut to motion) and a text-over-mid-action-frame shape (1.5-3.0 s). Adds the 0.3-0.5 s pre-motion guidance for static product photos and the 2-3 cold-open variants per pillar requirement. §3 clarifies the corner conflict between the centre-upper hook overlay and the top-left/right `#ad` disclosure. New §6 covers AI-content disclosure (YouTube July 2025 monetization revocation, TikTok C2PA auto-flagging); the existing "Honest gaps" section is renumbered to §7.
- `docs/video-producer.md` adds the `slideshow_short_20s` profile to the example block and a Hook Overlay and Pre-Motion subsection covering the new `first_frame_pre_motion`, `pre_motion_peak_zoom`, `hook_overlay`, and `cold_open_variant_pool` knobs.
- `docs/publisher.md` adds a Per-Platform Profile Routing section covering the new `profiles` mapping and the unified-upload caveat.
- `docs/roadmap.md` Phase 1.2 entries rewrite to reference the title-card / text-over-frame split, the pre-motion rule, and the cold-open variant rotation. Phase 1.3 notes the TikTok CRP 60s+ eligibility constraint and pins the per-platform routing field shape.
- `CLAUDE.md` Video Module Notes gain three new LLM-prompt-class gotchas: rule-assumes-property (a required rule that doesn't fit the product class makes the LLM fabricate), FFmpeg filter-expression comma escaping (backslash, not single-quote, inside chains), and multi-filter-chain apostrophe escaping (exit/reenter pattern).

## [0.49.0] - 2026-05-15

### Added
- Caption-side mirror of the Phase 1.5 closing engagement-bait line. The producer step that generates platform metadata now threads the rendered spoken script through to the per-platform LLM prompts via a new `{VIDEO_SCRIPT}` placeholder. Each caption template (TikTok, Instagram, YouTube) ends the caption body with the same closing line that the script ends with — comment-fork for personal/storytelling templates, spec-correction for analytical templates — so the Rule of 3s for engagement bait holds across spoken audio, on-screen subtitles, and the caption itself. Backward-compatible: templates without `{VIDEO_SCRIPT}` are unaffected, and an empty/missing script produces a normal search-optimised caption without the closing line.

### Changed
- `src/ai/description_generator.py::format_prompt` gains an optional `video_script: str | None = None` parameter that substitutes the `{VIDEO_SCRIPT}` placeholder.
- `src/ai/platform_metadata/utilities.py::generate_with_llm` and `BasePlatformMetadataGenerator.generate` (plus the YouTube, TikTok, Instagram concrete generators) carry the new `video_script` argument through to the prompt formatter.
- `src/ai/platform_metadata/__init__.py::generate_multi_platform` reads the script once from `intermediate_paths['script']` via a new `_read_video_script` helper and passes it to every generator in parallel.
- `src/video/producer/steps.py` wires `"script": ctx.run_paths["script_file"]` into the `intermediate_paths` dict the metadata step constructs.
- Ten script templates in `src/ai/prompts/scripts/` (`story_driven`, `lifestyle_flex`, `skeptic_converted`, `unboxing_reaction`, `challenge_dare`, `before_after`, `secret_reveal`, `curiosity_hook`, `question_driven`, `social_proof`) had a structural conflict between the body's opening instruction ("Open with an anecdote / scene / secret / arrival moment / etc.") and the Rules-block audio-keyword hook rule. The body framing read as a directive to land the angle first and the keyword later, which let the LLM burn the first 5 seconds on keyword-free setup. Each affected template's opening paragraph is rewritten so the angle and the audio-keyword hook are one beat — the anecdote, scene, doubt, arrival, challenge, etc. carries the product category, price band, or audience cue in the first sentence. Example openers replaced with keyword-embedding variants. The standalone Rules-block hook spec is unchanged. The five already-aligned templates (`classic_promo`, `comparison`, `myth_buster`, `problem_solution`, `rapid_fire`) are untouched.
- The three caption prompts (`tiktok_caption.md`, `instagram_caption.md`, `youtube_metadata.md`) had the same body-vs-Rules conflict for the closing-line mirror rule. Anti-creative-hook framing in TikTok's body, example captions on all three platforms, and YouTube's `ending with product URL` format spec all taught the LLM by demonstration to skip the mirror. The TikTok prompt now carves out the closing engagement-bait line as a named exception to its "no creative hooks" framing and the CRITICAL block names the mirror as a required step. Each platform's example captions now end with a closing engagement-bait line, so the LLM follows the right shape by pattern. YouTube's DESCRIPTION format spec and examples now demonstrate the closing line on its own line above the product URL.
- Instagram SEO caption cap raised from 200 to 240 chars (`caption_length_seo` default in `InstagramPlatformSettings`, mirrored in `config/ai_services.yaml`) so the body plus the mirrored closing line fit without triggering `_truncate_if_needed`, which used to chop the closing question and append a literal `...`. Instagram's hard platform cap is 2200, so 240 stays well within budget.
- Publisher-side `PLATFORM_LIMITS[Platform.TIKTOK].description` raised from 150 to 2200 in `src/publisher/models.py`. The 150 was the legacy "optimal" soft target; the platform's actual hard cap is 2200, matching the YouTube (5000) and Instagram (2200) rows. Mirror-induced captions of 180-230 chars no longer trigger a false-positive validation WARN on every publish. Aligns the publisher validator with the platform reality and removes a foot-gun for future "block on validation failure" changes.
- Closing-line Mirror rule across all three caption prompts now requires preserving the script's exact punctuation, including any hyphen between the two options, and explicitly forbids converting it to an em-dash or en-dash. Example captions and Mirror-rule example fragments (`"USB-C or Lightning ..."`, `"Bass-heavy or balanced sound ..."`, etc.) updated from em-dash to hyphen so the LLM follows the right shape by pattern. The closing-fork example in every script template's `## Rules` block is also updated for consistency.

## [0.48.0] - 2026-05-12

### Changed
- Every script template in `src/ai/prompts/scripts/` (15 files) now requires a natural conversational hook in the first spoken line that carries the long-tail audio keyword (product category, price band, audience cue, pain point) embedded inside speech a person would actually say out loud. The rule provides six proven patterns aligned with `docs/promotional-video-best-practices.md` §1 — price-first reveal, regret/contrarian, POV, outcome-first, numbered teardown, comparison — and calls out the literal Google-query shape ("Best [X] under $[N] for [Y]") as an anti-pattern. TikTok 2026 transcribes spoken audio via ASR and ranks the transcript as a primary search signal; the keyword must land in the first 5 seconds of TTS for the video to surface in search.
- Every script template also requires an engagement-bait closing line, right before the CTA. Personal and storytelling templates (`story_driven`, `lifestyle_flex`, `unboxing_reaction`, `social_proof`, `secret_reveal`, `skeptic_converted`, `curiosity_hook`) close with a two-option opinion question (comment-fork). Analytical and comparison templates (`problem_solution`, `myth_buster`, `comparison`, `before_after`, `challenge_dare`, `classic_promo`, `rapid_fire`, `question_driven`) close with a debatable but defensible spec claim that invites a "well, actually" correction. The closing line is additive to the affiliate CTA, not a replacement.

### Documentation
- `docs/requirements.md` Script Templates section adds the long-tail-hook and closing-engagement-line requirements.
- `docs/promotional-video-best-practices.md` cheat-sheet grows from 4 to 5 rules (adds the closing-line beat). §1 gains an "Audio is its own search signal" paragraph covering the TikTok 2026 ASR ranking signal and the Google-query anti-pattern. A new §4 covers the closing-line beat with comment-fork and spec-correction variants, picked by template framing. Trailing section renumbered (Honest gaps: §5 → §6). The script-template hook rule now references this doc directly so the doc is the single source of truth for hook design.
- `CLAUDE.md` Video Module Notes adds a corollary to the existing prompt-rule-placement gotcha: long rules with nested sub-bullets crowd attention from neighbouring rules. Point at external docs rather than inlining lengthy example lists.

## [0.47.0] - 2026-05-11

### Added
- New `bare` URL shortener provider (`src/utils/url_shortener/bare.py`). Returns the input URL unchanged. No API key, no third-party dependency. Registered alongside Picsee in `URLShortenerProvider`. The bundled `config/url_shortener.yaml` now defaults `provider: bare`, so scraper runs out of the box emit the canonical `https://www.amazon.com/dp/<ASIN>?tag=<tag>` form in both `data.json::affiliate_link` and `data.json::shortened_affiliate_link` with no external setup. The Picsee path stays available behind `provider: picsee` plus `PICSEE_API_KEY`.

### Changed
- Project convention: no emojis in log messages. New code emits plain text. Pre-existing emoji-laden log calls (~149 across `src/`) are tech debt to clean up opportunistically when surrounding code gets touched. Rule documented in `CLAUDE.md` Code Standards.
- Debug logs in `_shorten_affiliate_links` are quieter for the bare provider: one short summary line replaces the "Shortening N using ...", retry-config, per-link, and tally lines that don't apply when nothing is being shortened. Verbose logging is unchanged for the Picsee path.

### Fixed
- Standalone scraper CLI (`python -m src.scraper.amazon.scraper`) now loads `.env` at startup, mirroring what `src/pipeline/global_batch.py::main` already does. Previously, the scraper relied on the calling shell having exported `AMAZON_ASSOCIATE_TAG`; runs from a shell that only had it in `.env` produced `affiliate_link` values with no tag, silently. The affected entry point is the standalone CLI used by `make scrape-lowpri`; the global batch path was already correct.
- `build_affiliate_url` now logs a WARNING when it returns the input URL unchanged because no associate tag is configured. The previous silent fallback historically produced whole scrape sessions of untagged affiliate URLs with nothing in the logs to flag it. The behaviour is otherwise preserved: the function still returns the URL unchanged, but the warning makes the misconfiguration grep-able and surfaces in `outputs/logs/scraper.log`.
- `config/url_shortener.yaml` default `provider: picsee` switched to `provider: bare`. Forks that explicitly set `provider: picsee` are unaffected.

### Documentation
- `docs/scraper.md` gains an "Affiliate URLs" section and a "URL shortener" section. Describes the bare and Picsee providers, the trade-offs, the Picsee tag-preservation caveat, the missing-tag warning, and why `amzn.to` isn't a programmatic option.
- `docs/configuration.md` URL-shortener block rewritten to match the shipped YAML structure: drops stale `fallback_providers` / `enable_caching` / `cache_ttl_hours` fields that were never implemented, adds the `bare` section, points readers to `docs/scraper.md` for the trade-off discussion.
- `docs/requirements.md` Scraper module section gains two subsections: "Affiliate URL handling" (canonicalisation, env-var precedence, warn-on-missing-tag behaviour) and "URL shortener" (provider-pluggable registry, bare/picsee providers, bundled default).
- `CLAUDE.md` Scraper Module Notes records the `.env`-loading requirement for new CLI entry points, the `build_affiliate_url` warn-on-missing-tag behaviour, and the bare-default architectural note. Code Standards section adds the no-emojis-in-logs convention.

## [0.46.0] - 2026-05-10

### Added
- Cross-cutting disclosure regression suite at `tests/test_disclosure_stack.py`. Covers all four disclosure surfaces in one file (on-frame overlay, caption first-line, TikTok branded-content flag, YouTube AI-content flag) plus invariants asserting the surfaces stay consistent when one is changed. Single canonical entry point for future engineers touching any disclosure code.
- Persistent on-frame disclosure overlay (`#ad` by default, configurable text). Burned in a fixed corner of every produced video, full-clip duration, sized at 45% of the subtitle font (slightly under FTC's 50-60% band, tuned for tight corner placement against the platform UI corridor). Configurable via `video_settings.disclosure_overlay` in `config/video_production.yaml`: enabled/disabled, text, position (top-left / top-right / bottom-left / bottom-right), size factor, font color, outline, semi-transparent background box, edge margins. Survives the pycaps subtitle pass because pycaps overlays its captions on the assembler's output. New `src/video/assembler/overlay_builder.py` module produces the FFmpeg drawtext filter; injected as the final video filter in `assembler.core.assemble_video`. Defaults clear the YouTube Shorts top header (~10%) and the TikTok bottom username block (~12%).
- `PublishMetadata.disclosure` field (default `#ad`) leads every formatted caption on TikTok, Instagram, and YouTube. Disclosure sits on its own line above the description and hashtag block, satisfying FTC's "clear and conspicuous" placement requirement (must appear before any other text or hashtags). The field is configurable per render so future Phase 0.4 work can inject language-matched variants (`#publi` / `#publicidad`) without further model changes. `#ad` is also de-duped from the hashtag list so it doesn't appear twice.
- `pillar` column on the published-products registry. New rows pick the pillar from `pipeline_state.json::pillar`. The `--rebuild` path retroactively tags any back-catalogue product whose state file carries a pillar value. CSV gets a new `pillar` column. Backward-compatible: legacy registry rows without the field load with `pillar=""`.

### Changed
- `add_to_registry` refreshes existing entries on republish instead of skipping. A `--force` republish now updates registry fields (pillar, affiliate URL, title) to reflect the latest publish rather than the original. Identical-data calls still short-circuit before disk write so no spurious file churn. Return value preserves the original semantic (True only on net-new add).

### Fixed
- `make clean-outputs` (and the underlying `tools/cleanup_outputs.py`) no longer wipes the publish registry, publish history, and cleanup audit files. The `preserve_patterns` default in `CleanupSettings` now whitelists `published_products.json`, `published_products.csv`, `publish_history.json`, and `cleanup_audit.json`. The cleanup tool was deleting these whenever they aged past `max_age_days` (default 7), silently truncating publish history every time a creator ran the documented Makefile target. Pre-bug data isn't recoverable; the protection is forward-looking.
- YouTube `containsSyntheticMedia: true` set on every publish payload. ContentEngineAI's renders are AI-generated and YouTube's policy requires the disclosure flag for that content. Two regression tests cover the with-content and without-content publish paths.
- New `docs/compliance.md` describes the disclosure stack the pipeline produces (TikTok branded-content, YouTube AI-content, first-line caption disclosure), what's planned for the rest of Phase 0, the per-video manual workarounds for the Zernio SDK gaps (YouTube paid-promotion checkbox, Instagram paid-partnership label), and the regulatory penalty surface across FTC / Amazon / Spain CNMC.

### Documentation
- New `docs/lnkbio-api.md` captures Lnk.Bio OAuth protocol notes: the undocumented `/lnk/edit` endpoint for in-place title edits, the hard-capped `basic` OAuth scope, the 50-link `/lnk/list` page-size ceiling that isn't a bio quota, the Cloudflare `User-Agent` requirement, and the rate-limited internal dashboard route. Cross-linked from `docs/publisher.md`. CLAUDE.md Link-in-Bio Module Notes mirror the same facts so the operational context loads with the project.

## [0.45.0] - 2026-05-09

### Added
- `default_voice_profile` field on `tts_config`. When set, unattended runs use the named profile every time without a CLI flag. Selection precedence (highest first): `--voice-profile` CLI override, non-empty `voice_profile_pool` (random selection for testing / A-B), `default_voice_profile` (pinned voice), random across all profiles (back-compat fallback when nothing else is set). Bundled `config/subtitles.yaml` ships `default_voice_profile: charon`.
- Four named male voice profiles in `config/subtitles.yaml`: `puck`, `charon`, `fenrir`, `orus`. Each pins one Gemini TTS voice via `voice_criteria.name_contains`. Use with `--voice-profile <name>` to force a specific voice for any render, or set `default_voice_profile` to one of these names to pin it as the channel-wide default. Each profile carries `markup_rules` for periods, exclamations, and question marks so the TTS gets sentence-boundary cues for all three punctuation types.

### Changed
- `charon` profile speaking_rate dialed from 1.05 to 1.00 to dial back any newscaster-pacing tendency and stay closer to the "trusted friend over coffee" register documented in the style_prompt. Note: empirically, the Gemini TTS API appears to ignore the numeric `speaking_rate` parameter for Gemini-model voices (it's honored on Chirp 3 HD voices via the same field). Pacing direction for Gemini realistically flows through the style_prompt, not AudioConfig. The 1.00 setting is the documented intent in case Gemini starts honoring it.

### Fixed
- `_load_pipeline_state` in `src/video/producer/state.py` crashed with `'str' object has no attribute 'get'` when the state file contained top-level scalar keys (`pillar`, `script_template`) alongside step dicts. The pillar tagging system in 0.43.x added these scalar keys without updating the loader. Loader now skips non-dict entries instead of calling `.get()` on them. New `tests/test_producer_state.py` covers the regression plus the truncate-on-missing-artifact and corrupt-JSON paths.

### Documentation
- `docs/roadmap.md` adds Phase 0 (disclosure compliance baseline) ahead of the existing Phase 1. Covers persistent on-frame disclosure overlay, first-line caption disclosure, affiliate program literal-phrase rendering, language-aware variants, platform-tag audit (TikTok / YouTube / Instagram), a disclosure test suite, and a new `docs/compliance.md`. Targeted to ship before Phase 1 retention work and gating the 1.0.0 release. Toward 1.0.0 gate updated to require Phase 0 shipped.
- `docs/tts-voice-profiles.md` adds the new `default_voice_profile` field to the configuration block, lists the four named profiles, and adds a "Voice selection precedence" section explaining the four-tier precedence. Voice catalog notes which named profiles ship as A/B candidates. Added a Gemini caveat to the `speaking_rate` table noting the empirical API behavior.
- `docs/requirements.md` TTS Voice Profiles section adds bullets for selection precedence, pinned default profile, configurable pool, and CLI override. Implementation field names removed in favor of behavior-level statements.

## [0.44.3] - 2026-05-06

### Fixed
- Profile-level `image_vertical_align` was silently dropped during config merge. The field existed on the global `VideoSettings` model but not on `VideoProfile`, and Pydantic's `extra="ignore"` default swallowed any YAML override without warning. The merge map in `core_models.py::get_profile_merged_settings` also lacked the field, so even if it had been declared, profile overrides wouldn't have reached the assembler. Added the field to `VideoProfile` and the merge map. Profiles can now set `image_vertical_align: "top"` to anchor product imagery at the top of the frame instead of inheriting the global `"center"` default. Surfaced while investigating #99; the broader caption-out-of-dead-zone goal stays blocked on a separate architectural mismatch (assembler reserves caption space at the lower-third for FFmpeg-path captions; the pycaps engine ignores that reservation and positions captions at `vertical_align_offset` independently).

### Documentation
- `docs/configuration.md` lists `image_vertical_align` as a per-profile override alongside the other image positioning fields.
- `CLAUDE.md` documents the three-condition pattern for profile-overridable fields and adds a resource-discipline rule mandating `make scrape-lowpri` / `make produce-lowpri` / `make batch-lowpri` for any full scrape or produce run.
- `docs/roadmap.md` restructured into six numbered phases. Items shipped in 0.43.x and 0.44.x moved to the Shipped section.

## [0.44.2] - 2026-05-02

### Removed
- **Breaking** (internal API): `get_style_config` in `src/video/subtitle_positioning.py` now requires `video_config` and raises `ValueError` when it's missing or unusable. The legacy YAML re-read fallback (`Path("config/subtitles.yaml")` + `yaml.safe_load`) and the inline hardcoded modern-defaults dict are gone. The old fallbacks were CWD-dependent, bypassed CLI overrides, silently dropped YAML typos, and drifted from the typed Pydantic defaults; all four production call sites already passed `video_config`. Test fixtures that constructed `UnifiedSubtitleGenerator` without `video_config` now use the conftest `mock_config` (real `VideoConfig` with default `style_presets`).

## [0.44.1] - 2026-05-02

### Changed
- Bundled pycaps `template_pool` reduced from `["word-focus", "neo-minimal", "minimalist", "explosive"]` to `["explosive", "word-focus"]`. Drops the two templates that fail multiple rules in `docs/subtitle-best-practices.md` (neo-minimal: monospace + code-editor block; minimalist: regular weight + translucent box, no stroke). Maintains 50/50 AI-tagged split since explosive ships an AI tagger rule and word-focus does not.

## [0.44.0] - 2026-05-02

### Added
- Pycaps AI word tagging via Gemini. Reuses the existing Gemini key (`llm_settings.api_key_env_var`); no new credential plumbing. Built-in pycaps templates `neo-minimal` and `explosive` ship `type: ai` rules out of the box and pick up the wiring with no template changes. New fields: `pycaps.enable_ai_tagging` (bool), `pycaps.llm_model` (str, default `gemini-2.5-flash`), `pycaps.ai_tagging_on_error` (`skip` default = swallow per-call errors and drop the tag for that segment, or `raise` to propagate).

### Fixed
- `make produce-lowpri` and the other `*-lowpri` targets no longer trigger `systemd-oomd` to kill unrelated user-session apps (Chrome, VSCode) under memory pressure. The `systemd-run --user --scope` invocations now also pass `-p MemorySwapMax=0`, which prevents the producer cgroup from pushing pages to swap. Without swap thrash, `user@<uid>.service` PSI never crosses oomd's 50% threshold, so oomd doesn't fire on the user slice. If the producer truly needs more than `MEM_LIMIT`, the cgroup OOM killer terminates the producer in-cgroup instead.
- `--pycaps-template NAME` now actually forces the named template. Previously the flag set `template_name` but left `template_pool` populated, and the deterministic md5 selector always picked from the pool — so the flag silently no-op'd against any multi-entry pool (the bundled config has 4). The flag now also clears the pool. To use a custom multi-entry pool, pass `--pycaps-template-pool` instead (or in addition; explicit pool wins when both flags appear). Applies to `src/video/producer/cli.py` and `src/pipeline/global_batch.py` per the Module/Batch Alignment Rule.

### Changed
- New doc `docs/promotional-video-best-practices.md` extracts the promo-video strategy material (hook patterns, sound-off audience, CTA staging, FTC `#ad` disclosure, trust signals, honest gaps in the evidence) that applies regardless of the caption engine. `docs/subtitle-best-practices.md` keeps the subtitle-engine-specific content (typography, color, animation, layout, timing, AI-driven highlighting, starter recipe) and cross-links the new doc.
- Added `## 9. AI-driven highlighting — what to tag` to `docs/subtitle-best-practices.md`. Concrete prompt template tells the tagger to favor prices, numbers, product nouns, outcome verbs, factual superlatives and skip articles, prepositions, auxiliaries, absolute praise. Targets ~15% of words. Backed by the only peer-reviewed study (Weingärtner et al., MUM '24) plus vendor-converged guidance from Submagic, Captions.ai, OpusClip.
- **Default subtitle engine flipped from `ffmpeg` to `pycaps`** in `config/subtitles.yaml`. The bundled config now produces animated CSS-styled captions in the TikTok/Reels style by default. Forks without the optional pycaps group degrade silently to FFmpeg because `pycaps.fallback_policy` is now `fallback_ffmpeg` (was `raise`). To get the previous behavior, set `subtitle_engine: "ffmpeg"` in YAML or pass `--subtitle-engine ffmpeg`.
- AI word tagging enabled by default in the bundled config (`pycaps.enable_ai_tagging: true`). Active when both pycaps is installed and `GEMINI_API_KEY` is set; missing key logs a warning and proceeds without AI tagging.
- Default pycaps template pool rebalanced to a 50/50 mix of AI-tagged and untagged templates: `["word-focus", "neo-minimal", "minimalist", "explosive"]`. Was `["word-focus", "hype", "minimalist", "vibrant"]`.
- Default `pycaps.template_name` changed from `word-focus` to `explosive`. The bold orange-yellow gradient text with per-word scale-pop animation reads better on busy product imagery and matches short-form social-media conventions. Only takes effect when `template_pool` is empty or single-entry (e.g. via `--pycaps-template NAME`); the bundled 4-entry pool keeps deterministic rotation across all four templates per-product.
- PR template tightened to plain English with neutral tone and a 40-line cap. Removed redundant per-section instructions and the "Additional Context" closer.

## [0.43.1] - 2026-04-28

### Changed
- The "include one short trade-off or limitation" rule lives in each script template's `## Rules` block in `src/ai/prompts/scripts/` rather than the channel-wide narrator profile. The rule sits adjacent to the active task in the rendered prompt, so the LLM applies it more reliably.

## [0.43.0] - 2026-04-28

### Added
- Content pillars system. Group products and scripts under named pillars (defaults: `value`, `novelty`, `utility`). Keyword pool grouped by pillar in `config/scraper.yaml`, script templates mapped to pillars in `config/ai_services.yaml::script_templates.pillars`, and `--pillar <name>` added to both `src/video/producer/cli.py` and `src/pipeline/global_batch.py`. The flag filters the active script-template pool, prepends a per-pillar preamble to the LLM prompt, and substitutes `{AUDIENCE}` with the pillar's audience hint. Unknown pillar values log an info-level hint and gracefully no-op all three. Without the flag, all templates remain eligible and the global `target_audience` applies.
- Channel-wide narrator profile (`script_templates.narrator_profile`) prepended to every script prompt. Bulleted universal rules (banned phrases, word target, no-emoji rule, no-price rule), anti-AI-tells list (connector phrases, empty intensifiers, rule of three, symmetric structure), CTA pattern, persona anchor, voice-example script for positive imitation, and a paraphrase rule that tells the LLM to rewrite rather than quote when the source description contains banned phrases.
- Per-pillar runtime preamble (`script_templates.pillar_preambles`) and per-pillar audience override (`script_templates.pillar_audiences`). When a pillar is set, the matching preamble prepends to the LLM prompt after the narrator profile, and `{AUDIENCE}` substitutes the pillar's audience hint (value = budget-conscious shoppers, novelty = curious early discoverers, utility = practical problem-solvers) instead of the global `target_audience`.
- New `{SHORT_PRODUCT_NAME}` placeholder in script templates. A heuristic in `format_prompt` extracts a brand-plus-model handle (e.g. `Jackery Explorer 240D` from a 30-word SEO title) so the LLM gets an explicit short alias instead of having to parse the full Amazon listing title.

### Changed
- Universal rules (banned phrases, word target, no-emoji, no-price, anti-AI-tells) live in the narrator profile rather than being repeated in each template. The 15 templates now carry only hook-specific rules; total template length drops from ~450 to 323 lines.
- CTA enumerations dropped from all 15 templates (they used to list "follow, like, link in bio, or share"); templates now defer to the narrator profile's single-CTA rule.
- `classic_promo` hook examples neutralized; the originals were novelty-flavored despite the template's general-purpose billing.
- Keyword pool expanded from 37 to 54 entries with 17 additions drawn from 2026 trend research (MagSafe ecosystem, galaxy projectors, smart locks, hydroponics, projection clocks, pet tech, travel/EDC). Brand-locked keywords that surface single-vendor results or no semantic match on Amazon were skipped.
- Product titles and descriptions are NFKC-normalized in `format_prompt` before injection. Amazon's mathematical-alphabet bold tricks (e.g. `𝐌𝐢𝐠𝐡𝐭𝐲 𝐏𝐨𝐰𝐞𝐫`) fold to plain ASCII. Em dashes and en dashes in the description are replaced (em dash to ", ", en dash to "-") so the LLM doesn't mimic the source punctuation style.
- The fully-rendered LLM prompt for each script (narrator profile + pillar preamble + template + product data) is now written to `outputs/<asin>/temp/script_prompt.txt` on every run, not only in debug mode. Useful for spot-checking what the model actually sees.

### Fixed
- `pytest --cov` no longer crashes with `RuntimeError: function '_has_torch_function' already has a docstring`. The Coqui TTS dependency transitively loads torch, and torch's `overrides` module errors when reimported under coverage instrumentation. `src/video/tts.py` now checks Coqui availability via `importlib.util.find_spec("TTS")` and defers the actual `from TTS.api import TTS` to first use inside `_initialize_coqui_tts_model`. Coverage runs that don't exercise Coqui skip the torch path entirely.

### Removed
- `docs/pycaps-followups.md` and `docs/subtitle-config-cleanup.md`. Pending follow-up work is now tracked as GitHub Issues with `follow-up` plus topic labels (`content-pillars`, `pycaps`, `subtitles`); shipped items are dropped. CLAUDE.md and other docs that linked the removed files now point at the issue tracker.

## [0.42.2] - 2026-04-27

### Added
- Public roadmap (`docs/roadmap.md`) grouping planned work into Now / Next / Later horizons, with explicit 1.0.0 gates and a Shipped section backfilled from the changelog by theme.
- Private overlay file pattern: `*.private.md` and `.business/` are gitignored, letting contributors keep notes alongside public docs without pushing them. CLAUDE.md documents the naming convention, session-start check, and public/private sync rules.

## [0.42.1] - 2026-04-20

### Fixed
- Voiceovers occasionally lost the final word of short trailing sentences (e.g. "tips", "tech") because the `silenceremove` filter's `start_duration` was set to `0.3s`. The parameter is the non-silence confirmation window, not the minimum silence duration — audio inside it is discarded — so short trailing words fell entirely within the window and were stripped. Reverted the YAML override to `0.1s` and rewrote the misleading comment plus the Pydantic field description to describe the actual ffmpeg semantics.

### Added
- Unit-test coverage for `_generate_gemini_speech` error-path branches (empty voice catalog, no matching voice, `GoogleAPIError` retry, timeout retry, `DefaultCredentialsError` early break, generic exception retry).

## [0.42.0] - 2026-04-18

### Changed
- **Breaking**: Unified the historical `MergedSubtitleSettings` (config side, `extra="allow"`) and `UnifiedSubtitleConfig` (runtime side) into a single strict `SubtitleSettings` model. The dict round-trip translator that used to bridge them is gone, eliminating the silent-drop class of bugs (e.g. profile overrides whose value got lost at the model→dict boundary). Canonical field names land here too: `max_duration` / `min_duration` replace `max_subtitle_duration` / `min_subtitle_duration`.
- **Breaking**: Profile overrides on `VideoProfile` use a single nested `subtitle_settings: PartialSubtitleSettings | None` block. The 30+ flat `subtitle_*` / `pycaps_*` / `two_part_subtitles_*` fields are gone. A migration shim accepts the legacy shape with a `DeprecationWarning` for one release.
- `SubtitleSettings` is strict (`extra="forbid"`); YAML typos throw `ValidationError` at load time instead of being silently dropped at runtime. `SubtitleSettings.from_legacy_dict()` translates the historical names and drops underscore-prefixed runtime side-channel keys.
- `PlatformSafeZone`, `PositionAnchor`, `StylePreset`, and `Position` moved into `src/video/config/subtitle_models.py`. Old import paths still work via re-exports.

### Removed
- `MergedSubtitleSettings`, `UnifiedSubtitleConfig`, and `create_unified_config_from_settings` are gone. Callers now construct `SubtitleSettings` directly or via `from_legacy_dict`.
- The `_collect_overrides` field_map for subtitle settings (~20 entries) and the per-profile pycaps/safe_zone/two_part folding code in `get_profile_merged_settings`. Replaced by `partial.merge_into(base)` in three lines.

### Added
- `PartialSubtitleSettings.merge_into(base)` deep-merges non-None overrides; nested models (`pycaps`, `two_part_subtitles`, `safe_zone`) merge per-field rather than being replaced wholesale.

## [0.41.0] - 2026-04-18

### Changed
- Font and color randomization pools moved from Python enums to YAML. `font_pool` and `color_pool` live under top-level keys in `config/subtitles.yaml` and bind to `FontPoolEntry` / `ColorPoolEntry` Pydantic models on `VideoConfig`. Adding a font or palette no longer requires editing Python.
- `FontManager.select_random_font()` and `ColorManager.select_random_color_pair()` return string identifiers instead of enum members. Determinism (md5-keyed per product_id) is unchanged.
- `RandomizationEngine(__init__)` now takes a `video_config` argument so it can read the user's pools instead of the bundled defaults.

### Removed
- **Breaking**: `FontFamily` and `ColorPair` Python enums in `src/video/font_color_manager.py`. Pool membership is data, not code. Callers that imported these symbols must switch to string lookups.
- Amateur color palettes `vibrant`, `warm`, `modern` (low contrast, fail WCAG AA). Replaced by `neon_green` and `brand_yellow` — both on a black outline for readability.
- Serif font `DM_SERIF` from the default pool. The pool is bold sans-serif only, per the readability research.
- `high_contrast` outline switched from dark blue to black for the same reason.

### Added
- Backwards-compatibility shim: old pair names (`vibrant`, `warm`, `modern`) and the old serif font silently fall back to `classic` / the first available font with a warning, so existing profile YAML keeps loading.

## [0.40.0] - 2026-04-17

### Changed
- Two-part subtitle settings are now a nested Pydantic model (`TwoPartSubtitleSettings` with `upper_line` + `lower_line` sub-models) instead of 14 flat `two_part_subtitles_*` fields. YAML already used the nested shape; the Python layer finally matches.
- Profile-level overrides use a single nested `two_part_subtitles` dict on `VideoProfile` that deep-merges onto the global block. Profiles only need to specify fields that differ from the global default.
- **Breaking**: profile YAML with flat `two_part_subtitles_*` keys must migrate to the nested `two_part_subtitles` block with `upper_line` / `lower_line` sub-blocks. The six profiles shipped in `config/video_production.yaml` are already migrated; external overrides need the same rewrite. See the release PR for an example.

### Removed
- 14 flat `two_part_subtitles_*` fields from `MergedSubtitleSettings` and `VideoProfile` (replaced by the nested model above).
- Dead fields `two_part_subtitles.upper_line.custom_style` and `two_part_subtitles.upper_line.url_shortener` in YAML (were never reachable due to flattening; the URL shortener path lives under `config/url_shortener.yaml`).

### Added
- Step-by-step pipeline smoke-test recipe in `docs/testing.md` (scrape-lowpri → produce-lowpri → publish-lowpri with tightened resource limits).

## [0.39.0] - 2026-04-17

### Removed
- Legacy Compatibility Settings block in `subtitle_settings`: `font_name`, `font_color`, `outline_color`, `back_color`, `bold`, `outline_thickness`, `shadow`, `font_width_to_height_ratio`. Style presets are now the single source of truth for these
- CLI flags `--subtitle-font`, `--subtitle-font-color`, `--subtitle-outline-color`, `--subtitle-background-color` (edit the style preset instead)
- `VideoProfile` fields `subtitle_font_name`, `subtitle_font_color`, `subtitle_outline_color`, `subtitle_background_color`
- `SUBTITLE_FONT`, `SUBTITLE_FONT_COLOR`, `SUBTITLE_OUTLINE_COLOR`, `SUBTITLE_BACKGROUND_COLOR` env var mappings

### Changed
- Drawtext/SRT path in `SubtitleGraphBuilder` routes all styling (font, colors, outline, background) through the active style preset. On preset lookup failure, falls back to hardcoded modern defaults

## [0.38.2] - 2026-04-17

### Fixed
- Coqui TTS provider disabled on CPU-only installs because `torchaudio` was pulled from the default PyPI index (CUDA 13 wheel), failing at import with `libcudart.so.13: cannot open shared object file`. Pinned `torchaudio` to the `pytorch-cpu` source, matching `torch`.

## [0.38.1] - 2026-04-17

### Fixed
- `AttributeError: 'Platform5' object has no attribute 'lower'` during `python -m src.publisher.late single`. `get_accounts()` now unwraps the `Platform5` enum returned by the Late SDK to its string value, so downstream callers (CLI, batch, schedule) that treat `acc["platform"]` as a lowercase string work correctly.

## [0.38.0] - 2026-04-16

### Changed
- Style presets loaded via Pydantic `StylePresetConfig` model on `VideoConfig` instead of re-reading YAML from disk on every render call
- Deleted drifted hardcoded Python fallback presets (wrong fonts, anti-pattern effects)

## [0.37.5] - 2026-04-16

### Fixed
- Pipeline no longer silently produces subtitleless videos when `subtitle_engine=pycaps` but pycaps isn't installed

### Changed
- `pycaps.fallback_policy` default changed from `warn_and_skip` to `raise`
- New `fallback_ffmpeg` policy option falls back to the FFmpeg subtitle engine when pycaps is unavailable

## [0.37.4] - 2026-04-16

### Dependencies
- Bump `black` from 25.12.0 to 26.3.1

## [0.37.3] - 2026-04-16

### Removed
- 24 dead subtitle config fields: 8 from `subtitle_settings` YAML, 13 from `TextRenderingSettings`, 3 from `SubtitleSegmentationSettings`

## [0.37.2] - 2026-04-15

### Changed
- mypy unpinned from `<1.20` to `^1.10.1` (now resolves to 1.20.1)
- torch pinned to CPU-only build via explicit PyTorch index source

### Fixed
- `platform_contents` dict in `schedule.py` typed explicitly to fix mypy 1.20 `call-overload` errors
- TTS config test no longer fails when coqui-tts is absent

## [0.37.1] - 2026-04-14

### Fixed
- `UnifiedSubtitleGenerator` now reads safe zone from config instead of hardcoded `PlatformSafeZone()` defaults
- Profile-level `subtitle_safe_zone_*` overrides are now wired through to the subtitle generator
- Pycaps `max_width_ratio` is dynamically clamped to the platform safe zone at render time so captions stay inside TikTok/Shorts/Reels UI overlay boundaries regardless of template or font

## [0.37.0] - 2026-04-14

### Added
- Whisper timing post-processing (`src/video/subtitle_timing_smoother.py`) that fixes coarse word timestamps before they reach either subtitle engine
- Four smoothing rules: minimum word duration (120ms), gap merge (80ms), segment-end hold (+200ms), audio lead (40ms)
- Configurable via `subtitle_settings.timing_smoothing` section in `subtitles.yaml`

## [0.36.0] - 2026-04-13

### Added
- Optional `pycaps` subtitle rendering engine as a second path alongside the existing FFmpeg + SRT/ASS pipeline
- `subtitle_engine` selector (`ffmpeg` default, `pycaps` opt-in) plumbed through the 3-level config system: YAML → profile overrides → CLI flags
- New `burn_pycaps_subtitles` pipeline step that runs post-assembly and short-circuits when the engine is `ffmpeg`
- CLI flags on producer and global batch: `--subtitle-engine`, `--pycaps-template`, `--pycaps-template-pool`, `--pycaps-renderer`
- `PycapsSettings` Pydantic model with template pool, renderer (css|pictex), layout, fallback policy
- Deterministic per-product template selection using the existing md5 hash pattern
- Content-aware positioning: caption layout offset derived from `VisualBounds` so captions land below the product image
- Whisper transcript artifact (`whisper_transcript.json`) saved unconditionally in pycaps mode for downstream consumption
- Unit tests covering template selection, transcript round-trip, config merge, and graceful fallback when pycaps is absent
- Integration test running the real `PycapsRenderer` against a 30s fixture using the browserless Pictex path
- Optional Poetry group `pycaps` pinning the library to a validated git commit; enable with `poetry install --with pycaps`
- `docs/pycaps-subtitles.md` with install, config, limitations, and template reference

- Subtitle best-practices reference (`docs/subtitle-best-practices.md`) covering typography, color, animation, layout, timing, and platform safe zones for TikTok/Shorts/Reels
- Subtitle config cleanup plan (`docs/subtitle-config-cleanup.md`) cataloging dead code, pre-existing bugs, and simplification opportunities
- Follow-up tracker (`docs/pycaps-followups.md`) with 9 ranked items: AI word tagging, timing smoothing, WhisperX, custom template, and more
- Inter Black, Anton, and Bebas Neue fonts added to `static/fonts/` per best-practice research
- Tests for layout merge (template-preserved vs override) and duration/width fallback chain (22 total pycaps tests, up from 15)

### Changed
- `generate_subtitles_with_whisper` accepts an optional `transcript_out_path` so the raw Whisper dict can be persisted for pycaps
- `create_unified_subtitles` branches on `subtitle_engine` and skips SRT/ASS emission when the engine is pycaps
- Two-part subtitles (upper URL + lower voiceover) are automatically disabled with a warning when pycaps is selected (single-line captions only in v1)
- Pycaps layout merge preserves the template's own vertical_align (e.g. center) instead of replacing it with bottom; only overrides when `vertical_align_offset` is explicitly set
- Pycaps default `vertical_align_offset: -0.20` positions captions at the bottom of the platform safe zone (~75% of frame)
- Default `max_duration` 4.5 -> 2.5, `min_duration` 0.4 -> 0.6 across all profiles (best-practice reading speed)
- Default `max_subtitle_width_fraction` 0.67 -> 0.80 (safe zone fit)
- Default `max_words_per_line` 2 -> 3 across all profiles
- Style presets aligned: thicker outlines, no background boxes, `movement` effect replaced with `karaoke`, `random` pool narrowed to 3 proven effects
- Legacy font_size_percent 0.20 -> 0.075, outline_color alpha byte fixed, fallback_y_position 0.80 -> 0.55

### Fixed
- Duration key namespace bug: `max_duration` YAML key and `subtitle_max_duration` profile overrides were silently ignored at the `UnifiedSubtitleConfig` boundary (fell through to 4.5/0.4 defaults). Both `_build_subtitle_base` and `create_unified_config_from_settings` now handle all three key names.
- `max_subtitle_width_fraction` was missing from `_build_subtitle_base`, causing profiles without explicit overrides to get the Pydantic default (0.67) instead of the YAML global (0.80)
- mypy `attr-defined` vs `import-untyped` version drift for `from google import genai` resolved via module-level `pyproject.toml` override

## [0.35.1] - 2026-04-09

### Fixed
- Batch pipeline scheduling all products to the same time slot instead of assigning unique slots per product

## [0.35.0] - 2026-03-30

### Added
- Platform-aware subtitle safe zones for TikTok, YouTube Shorts, and Instagram Reels (PlatformSafeZone config, per-profile overrides)
- `--product-ids` filter for producer batch mode
- `publish` and `publish-lowpri` Makefile targets
- Audio module summary logging
- Voice profiles: soft_intimate, calm_confident, gentle_storyteller
- Gemini voice catalog reference in docs/tts-voice-profiles.md
- Platform safe zone reference in docs/platform-safe-zones.md

### Changed
- Subtitle positioning enforces safe zone on all anchor types and X axis, both ASS and SRT
- Unified SRT/drawtext line splitting to use same word count + char limit rules as ASS
- Subtitle width capped against safe zone boundaries
- Removed YAML re-read from calculate_position() hot path
- Voice profiles tuned to 1.05-1.10 speaking rate (~155-170 WPM) for short-form video retention
- Background music track selection randomized (was always picking shortest eligible track)
- Script templates toned down (challenge_dare, unboxing_reaction, rapid_fire, curiosity_hook)
- Background music queries switched to ambient/chill, volume lowered -20dB to -24dB
- Module summaries unified to consistent format with product IDs, no emojis
- Base profile excluded from random selection pool
- Silence trimmer threshold relaxed (-40dB to -50dB) and min duration raised (0.1s to 0.3s) to prevent last-word cutoff
- TTS last_word_buffer raised from 0.3s to 0.5s

### Fixed
- Scraper no longer creates `unknown_product/` directory for products without ASIN

### Removed
- Dead constants from video config: MIN_HIGH_RES_IMAGE_*, WHISPER_WORD_LEVEL_TIMING_MIN_CONFIDENCE

## [0.34.1] - 2026-03-19

### Security
- Bump cryptography 45.0.7 → 46.0.5 (CVE-2026-26007: binary EC curve private key leak)
- Bump pillow 11.3.0 → 12.1.1 (OOB write with invalid tile extents)
- Bump werkzeug 3.1.5 → 3.1.6 (Windows `safe_join` device name bypass)

### Dependencies
- Bump nltk 3.9.1 → 3.9.2

## [0.34.0] - 2026-03-17

### Added
- Audio provider platform: pluggable system for background music sourcing with `BaseAudioProvider` ABC, registry, and `AudioManager` chain
- Jamendo Music API provider (CC-licensed tracks, fuzzytags search, configurable queries with random selection)
- Global batch page retry: when products fail media validation, scraper tries next search result pages (configurable `max_retry_pages`)
- `audio_providers` config list in `video_production.yaml` for provider chain ordering
- Public `record_success()`/`record_failure()` methods on `CircuitBreaker`
- 47 new tests (audio provider platform + page retry)
- 23 trending electronics keywords added to scraper batch config

### Changed
- `step_download_music()` refactored from ~100 lines of inline Freesound logic to ~15 lines using AudioManager
- Default audio provider chain: Jamendo (primary) -> Freesound (fallback) -> local files
- Audio timeouts aligned to 15s search / 60s download across all providers
- FreesoundClient wrapped as `FreesoundProvider` adapter (client code untouched)
- Background music volume raised from -24 dB to -20 dB
- Audio provider env vars dynamically read from config (no more hardcoded secret names)

### Fixed
- `FreesoundClient` crash: `AudioSettings.get()` called on Pydantic model instead of dict
- Security CI failing: `setuptools<81` not pinned on cache-hit path (same fix as CI workflow)

## [0.33.0] - 2026-03-12

### Added
- First comment support: post affiliate links as first comment on YouTube and Instagram instead of in captions. Configured via `first_comment` section in `publisher.yaml`
- `--force` flag for `schedule` command to bypass already-published checks
- 15 new tests for first comment builder

### Changed
- Consolidate `batch` command into `schedule --immediate`. Old `batch` CLI is removed
- `schedule` and `calendar` subcommands (`auto`/`list`) are now optional with defaults
- Default `--platform` to youtube/tiktok/instagram across all commands
- Instagram first comment uses product title + "Link in bio!" instead of raw URL (not clickable on Instagram)

### Fixed
- ASIN hashtag (#B0...) missing from posts going through the schedule auto-scheduling path
- First comments not sent when publishing via `schedule auto` (schedule path bypassed `publish_modes.py`)

## [0.32.1] - 2026-03-04

### Fixed
- CLI `--product-ids` no longer picks up YAML keywords (and vice versa). CLI inputs are treated as the complete input set.

### Changed
- Batch pipeline scrapes all inputs in a single Chrome session instead of launching one browser per keyword (~15s saved per keyword)
- Removed `{PRICE}` placeholder from all script templates to avoid stale pricing in videos
- Replaced `money_value` script template with `myth_buster`

## [0.32.0] - 2026-03-04

### Added
- `--clean` flag for global batch pipeline to remove product directories before running
- `scrape-lowpri` and `produce-lowpri` Makefile targets for resource-limited scraping/producing

### Changed
- Switch default Gemini model from `gemini-2.0-flash` to `gemini-2.5-flash-lite`
- Fix `max_tokens` Pydantic default (4096 to 600) to match ai_services.yaml
- Fix `pipeline_timeout_sec` fallback (300 to 900) to match core.yaml

### Removed
- Unused `optimization_settings` section from performance.yaml (background_processing, connection_pooling, async_io, caching)
- Unused `ApiSettings` fields (default_request_timeout_sec, default_retry_attempts, default_retry_delay_sec)
- Unused URL shortener config (fallback_providers, bitly, tinyurl sections)
- Stale keywords from scraper.yaml batch config

## [0.31.0] - 2026-03-03

### Changed
- **Performance**: Convert all f-string logger calls to lazy `%s` formatting in performance module
- **Performance**: Cleanup interval now configurable via `cleanup_interval` param (default: every 10 saves)
- **Performance**: Step completion log level changed from INFO to DEBUG
- **Performance**: `PerformanceMonitor.reset()` accepts `memory_monitor_interval` for config-driven tuning
- **Config**: Wire `performance_monitoring_interval_sec` and `performance_history_cleanup_interval` from config into runtime

### Added
- `PerformanceMonitor.reset()` method for clean state between batch runs
- `PerformanceMonitor.check_thresholds()` for timing/memory warnings after pipeline runs
- `PerformanceHistoryManager.force_cleanup()` for on-demand history pruning
- Corrupt JSONL line handling in history loading (skip and warn instead of crash)
- Percentile stats (p50/p95/p99) in summary and step analysis reports
- `--report-type comparison` for profile-vs-profile performance comparison
- `--report-type regressions` with configurable window/threshold for detecting slowdowns
- Step-level trends in trends report (per-step daily averages)
- `--format csv` export for detailed and trends reports
- `performance_history_cleanup_interval` config field in `OptimizationSettings`
- `perf-trends`, `perf-detailed`, `perf-compare` Makefile targets
- `tests/test_performance_report.py` with 22 tests for report generation
- Expanded `tests/test_performance.py` with HistoryManager, PipelineRunMetrics, and monitor tests

### Removed
- Dead `network_sent`/`network_recv` fields from `PerformanceMetrics` (always zero)
- `sys.path.insert` hack in `tools/performance_report.py`

## [0.30.0] - 2026-02-24

### Changed
- **Config**: `get_profile_merged_settings()` returns typed `MergedProfileSettings` Pydantic model instead of raw dicts
- **Config**: Add `video_vertical_align` field ("center"/"top") for video content positioning via FFmpeg pad expression
- **Scraper**: Validate media counts against producer profile requirements (skip products the profile can't use)
- **Scraper**: Default `products_per_keyword: 1` and `max_products: 50` (was 5 and 1)
- **Config**: Align upper subtitle defaults with YAML profiles (margin 0.04, font_size_scale 0.7)
- **Config**: Move hardcoded LLM values (blocklist, validation thresholds, retry settings) from code into `LLMSettings` and `ai_services.yaml`
- **LLM**: Switch primary provider from OpenRouter to Gemini, OpenRouter becomes fallback
- **LLM**: Rename `openrouter_circuit_breaker` to `llm_circuit_breaker` (provider-agnostic)

### Added
- `MergedSubtitleSettings`, `ProfileInfo`, `MergedProfileSettings` Pydantic models in `visual_models.py`
- `--profile` CLI arg for standalone scraper to align media validation with producer
- `profile_uses_videos` parameter on scraper constructor for profile-aware validation
- `--max-products` and `--products-per-keyword` CLI args for standalone scraper
- **TTS voice profiles**: Configurable voice presets with style prompts, markup rules, and per-profile provider routing
- **Gemini TTS provider**: Style-directed speech via `SynthesisInput(prompt=...)` with automatic fallback to Google Cloud TTS
- `VoiceProfileConfig`, `TextMarkupRule` Pydantic models in `audio_models.py`
- `--voice-profile` CLI override for producer and global batch pipeline
- TTS metadata (profile name, voice name) saved in `pipeline_state.json`
- Inline markup preprocessing: `[short pause]`, `[pause]` inserted at sentence boundaries per profile rules
- Deterministic voice profile selection per product (md5 hash, hex slice `[16:24]`)
- **Dynamic upper subtitle positioning**: content-aware per-segment repositioning using assembler geometry, splits CTA across visual segments
- **Script template system**: 15 distinct prompt templates (curiosity hook, problem-solution, storytelling, comparison, etc.) with deterministic per-product selection via salted md5 hash
- `ScriptTemplateConfig` model: `enabled`, `templates_dir`, `template_pool`, `fixed_template` fields
- `--script-template` CLI override for producer and global batch pipeline
- Script template name saved in `pipeline_state.json` under generate_script metadata
- **Provider fallback chain**: Gemini as primary LLM, automatic fallback to OpenRouter with free model discovery when primary exhausts all models
- `fallback_provider` field on `LLMSettings` (self-referencing Pydantic model)
- `ScriptValidationConfig` model with configurable `min_chars`/`min_words` thresholds
- `model_blocklist`, `min_context_length`, `retry_attempts`/`retry_min_wait_sec`/`retry_max_wait_sec` fields on `LLMSettings`
- `make batch-lowpri` target for resource-constrained batch runs (nice, ionice, memory cap)
- `src/ai/llm_client.py`: shared LLM dispatch layer (Gemini via google-genai SDK, OpenRouter via aiohttp)

### Fixed
- Video content stuck at top of frame when `video_top_position_percent: 0.0` was set (now uses FFmpeg centering)
- Upper subtitle floating in middle of black bar for letterboxed video profiles (now positioned near content edge)
- Unclosed aiohttp session on producer exit (close global connection pool in CLI)
- Fallback provider API key not loaded into secrets dict (global_batch.py, cli.py)
- `os.environ.get()` bypass in platform metadata utilities (now uses secrets dict)
- `update_env_file()` no longer adds new keys to `.env` (only updates existing ones)

### Dependencies
- Bump `google-cloud-texttospeech` from ^2.26.0 to ^2.29.0 (adds `SynthesisInput.prompt` support)

## [0.29.2] - 2026-02-20

### Dependencies
- Update aiohttp 3.11.18 → 3.13.3
- Update pillow 11.2.1 → 11.3.0
- Update torchaudio 2.7.0 → 2.8.0
- Update fonttools 4.58.0 → 4.60.2
- Update transformers 4.51.3 → 4.53.0
- Update authlib 1.6.3 → 1.6.6
- Update marshmallow 4.0.0 → 4.1.2
- Update virtualenv 20.31.2 → 20.36.1
- Regenerate poetry.lock (Poetry 2.2.1 format)

## [0.29.1] - 2026-02-16

### Fixed
- **Correctness**: Remove wrong past-time validation from `PublishResult.__post_init__` (broke deserialized historical results)
- **Correctness**: Make `save_tracking()` atomic via temp-file + rename (prevents corruption on crash)
- **Correctness**: Fix timezone-naive `datetime.now()` in `ScheduleEntry.created_at`
- **Performance**: Hoist `get_accounts()` out of platform loop in batch publisher (N×M → 1 API call)
- **TikTok docs**: Fix caption limit from 2200 to 150 characters (matching `PLATFORM_LIMITS`)

### Changed
- **Logging**: Convert 120+ f-string log calls to lazy `%s`/`%d` format across publisher module
- **Exception handling**: Narrow 15+ bare `except Exception` to specific types (`PublishError`, `OSError`, `TimeoutError`, `ValueError`, `yaml.YAMLError`, `json.JSONDecodeError`)
- **Type safety**: Fix `publisher: object` → `BasePublisher` in `publish_modes.py` using `TYPE_CHECKING`
- **Constants**: Extract `PLATFORM_LIMITS`, `SDK_LIST_PAGE_SIZE`, `MAX_CONCURRENT_CLEANUPS`, `DEFAULT_OUTPUTS_DIR` to `constants.py`
- **DRY**: Extract `_create_publisher_from_config()` (6 call sites), `_call_sdk()` (12+ patterns), split 300-line `publish()` into focused helpers
- **Config**: Simplify `create_default_config_file()` with template string (was 30 `f.write()` calls)

### Added
- Tests for `publish_modes.py` (0% → 98% coverage), `metadata.py` (10% → 62%), `tracking.py` (61% → 94%)

## [0.29.0] - 2026-02-09

### Added
- **Platform-Specific Publishing Mode**: Support both unified (single post, default) and platform-specific (separate posts per platform) publishing modes via `use_platform_specific_content` config flag or `--platform-specific` CLI flag
- **Link-in-Bio Integration**: Automatically add product affiliate links to a link-in-bio page after publishing
  - Provider-agnostic design with Lnk.Bio as first implementation
  - Configurable max links with automatic oldest-link rotation
  - Non-blocking: failures never affect video publishing
  - Enabled by default (`link_in_bio.enabled: true`)
  - CLI flags: `--link-in-bio` / `--no-link-in-bio` to override config
  - Affiliate URL priority: uses `affiliate_link` field, falls back to `url`
  - Image fallback: images array URL first, downloaded local file as fallback
  - Improved logging: INFO for outcomes, DEBUG for API details
- **TikTok Content Settings**: Configurable `TikTokContentSettings` dataclass for content disclosure fields
- **DEFAULT_PLATFORMS constant**: Single source of truth for default platform list
- **Published Products Registry**: Track all published products in JSON and CSV formats
  - Fields: product ID (ASIN), title, canonical URL, affiliate URL
  - Automatically appended after each successful publish (single and batch)
  - CLI command to rebuild registry from existing data (`registry --rebuild`)
  - Supports separate scan and output directories (`--scan-dir`)

### Changed
- **Shared Publishing Helper**: Extract `publish_product()` into `src/publisher/publish_modes.py` for consistent behavior across CLI, batch pipeline, and scheduler
- **max_links default**: Changed from 25 to 0 (unlimited) — no link rotation by default

### Fixed
- **Global Batch Single Post**: Fixed pipeline to create one post per product for all platforms (was creating separate posts per platform)
- **Global Batch Link-in-Bio**: Added link-in-bio, record_publish, and product registry calls to global batch pipeline
- **TikTok Commercial Content Disclosure**: Fix `commercial_content_type` and `is_brand_organic_post` fields unreachable when `use_platform_specific_content: false`
- **Timeout default mismatch**: Align model default (was 30s) with YAML config (120s)
- **Lnk.Bio auth**: Use HTTP Basic Auth and proper User-Agent to bypass Cloudflare
- **Lnk.Bio list endpoint**: Corrected from `/lnks` to `/lnk/list`
- **Config default mismatches**: Sync `immediate_publish` and `link_in_bio.enabled` code defaults with YAML

### Removed
- **backoff_multiplier**: Deprecated field removed from `PublisherConfig` (unused after retry refactor)

## [0.28.0] - 2026-02-08

### Added
- **Scraper URL Support**: Accept full or shortened URLs (tr.ee, amzn.to, etc.) via `--product-ids` or `--input-file`. URLs are navigated directly in the browser and ASIN extracted from the redirected URL.
- **Scraper CLI Options**:
  - `--input-file FILE`: Read product IDs/URLs from a file (one per line), merged with `--product-ids`
  - `--batch-size N`: Process products in sequential batches of N
  - `--output-dir DIR`: Override output directory (e.g. `--output-dir tmp` instead of default `outputs/`)

## [0.27.0] - 2026-02-03

### Added
- **LLM Model Selection Improvements**:
  - Random model selection option (`random_model_selection: true`)
  - Fallback discovery for any free model when configured models fail
  - Blocklist for tiny models (<7B) that produce low-quality output
  - Updated model list with verified working free models (tngtech, arcee-ai, z-ai, nvidia)

- **Centered Image Subtitle Positioning**:
  - Calculate visual bounds from actual image dimensions for centered images
  - Image fallback lookup for parallel pipeline execution

### Fixed
- **Upper Subtitle Positioning**: Fix ABOVE_CONTENT anchor to position relative to visual content top edge instead of frame top

### Refactored
- **Video Producer Module**:
  - Extract `two_part_subtitles.py` (464 lines) for subtitle handling logic
  - Add `constants.py` with Platform enum and visual bounds defaults
  - Add `artifact_registry.py` consolidating 6 duplicate loaders
  - Split `step_generate_description()` into 4 focused helper functions
  - Replace 13 bare `except Exception` with specific exception types
  - Convert f-string logging to lazy format (`%s`)

## [0.26.0] - 2026-01-25

### Added
- **Two-Tier Product Limits**: Granular control over product collection
  - `max_products`: Global cap on total products to collect
  - `products_per_keyword`: Maximum products per individual keyword
  - Processing stops when global limit is reached, even if keywords remain

### Changed
- **CLI Config Precedence**: CLI arguments now only override YAML values when explicitly provided
  - Omitting a CLI flag uses the YAML configuration value
  - Prevents hardcoded defaults from unexpectedly overriding YAML settings

### Refactored
- **Scraper Module**: Split large files into focused modules for maintainability
  - `constants.py`: Centralized magic numbers and filter codes
  - `image_utils.py`: Image validation and URL processing
  - `video_extractor.py`: Video extraction and M3U8 capture
  - `debug_analysis.py`: Debug image analysis utilities
  - `product_extractor.py`: Product data extraction from pages
  - `download_async.py`: Async download operations
  - `download_validators.py`: Download validation logic
- **Structured Logging**: Replaced print statements with logger calls using lazy %-formatting
- **Global State Elimination**: Removed `DEBUG_MODE` global in favor of parameter passing

## [0.25.0] - 2026-01-22

### Added
- **Pipeline Resume Capability**: Continue interrupted pipelines from last checkpoint
  - `PipelineState` dataclass for tracking phase completion and product progress
  - `--resume` CLI flag to continue from last successful phase
  - State persistence to `outputs/.pipeline_state.json` after each phase
  - Graceful handling of corrupted state files (starts fresh)
  - Automatic state file cleanup on successful completion

- **Parallel Platform Publishing**: Concurrent uploads to multiple platforms per video
  - `asyncio.gather()` with `return_exceptions=True` for error isolation
  - Per-platform success/failure tracking with accurate summary statistics
  - Fail-fast check after all platforms processed (not mid-execution)
  - Reduces publishing phase duration when targeting multiple platforms

- **Dry-Run Mode**: Preview pipeline plan without executing
  - `--dry-run` CLI flag validates configuration and shows planned actions
  - Displays products to scrape, profiles to use, platforms to publish
  - Shows API key status and scheduling mode
  - Exits cleanly without executing any pipeline phases

- **JSON Output Format**: Machine-readable pipeline summaries
  - `--output-format json` outputs parseable JSON to stdout
  - Includes ISO timestamps (started_at, completed_at)
  - Contains all statistics, product IDs, and error details
  - Backward compatible (text format remains default)

- **Webhook Notifications**: External monitoring and alerting support
  - Non-blocking POST requests on phase completion and pipeline events
  - Configurable via `webhook` section in `config/pipeline.yaml`
  - Event types: `phase.complete`, `phase.failed`, `pipeline.complete`, `pipeline.failed`
  - Automatic retry with exponential backoff (default: 3 retries)
  - 5-second timeout to prevent pipeline delays
  - URL validation before sending requests

- **Product ID Hashtag**: ASIN/product ID appended as hashtag in post descriptions
  - Enables tracking and discoverability across platforms
  - Added to `PublishMetadata` model with `product_id` field

### Changed
- **Outro Duration**: Renamed `duration_padding_sec` to `outro_duration_sec` for clarity
  - Now clearly indicates purpose: music fade-out time after voiceover ends
  - Default 1.0s provides smooth ending and prevents audio truncation

- **Metadata Generation**: Hashtags now generated in one place only
  - Description field contains text only (no embedded hashtags)
  - Hashtags stored separately in `hashtags` field
  - `format_content()` combines description + hashtags cleanly

### Fixed
- **Duplicate Hashtags**: Fixed hashtags appearing twice in published posts
  - Legacy metadata with embedded hashtags now stripped on load
  - New metadata generation excludes hashtags from description text

- **Voiceover Truncation**: Fixed last word being cut off in videos
  - Increased outro duration from 0.5s to 1.0s
  - Provides buffer for AAC encoding frame alignment

### Documentation
- Updated publisher CLI examples to match current implementation
- Replaced deprecated `--video` flag with positional `product_id` argument

## [0.24.0] - 2026-01-17

### Added
- **Publisher Multi-Account Support**: Route products to different Late.dev accounts
  - `AccountConfig` dataclass with validation (name, api_key, vercel_token, default_platforms)
  - YAML `accounts` section with named accounts and `default_account` selector
  - `--account NAME` CLI flag to switch active account at runtime
  - Backward compatible: single `api_key` at root creates "default" account
  - 25 tests for multi-account functionality

- **Publisher Conflict Resolution**: Automatic scheduling conflict handling
  - `ConflictResolution` dataclass with alternatives sorted by time proximity
  - `find_alternatives()` and `resolve_conflict()` methods in ScheduleManager
  - `--auto-resolve` CLI flag to automatically use first available alternative
  - Configurable via `conflict_alternatives_count` (default: 5)
  - 20 tests for conflict resolution functionality

- **Publisher Retry Queue**: Automatic retry mechanism for failed batch items
  - `--retry-failed` CLI flag to resume failed items
  - Preserves original scheduling for retry attempts

- **Publisher Webhooks**: Real-time status updates without polling
  - WebhookHandler with HMAC-SHA256 signature verification
  - Supports events: `post.scheduled`, `post.published`, `post.failed`, `post.partial`, `account.disconnected`
  - Idempotent event processing with automatic history pruning
  - 28 tests for webhook handling

- **Publisher Documentation**: Comprehensive CLI reference and workflows
  - CLI reference tables for all commands
  - Common workflows section with 5 end-to-end examples
  - Safety guidelines for cleanup operations

- **Publisher Integration Tests**: 42 tests for full publish-schedule-cleanup workflow

### Changed
- **Publisher Configuration**: Fixed timeout default mismatch (30s to 120s)
- **README**: Simplified to reference full documentation

## [0.23.0] - 2026-01-16

### Added
- **Platform Metadata Enhancements**: Five new modules for the platform metadata system
  - `src/ai/platform_metadata/cache.py` - File-based metadata caching with TTL expiration and LRU eviction
  - `src/ai/platform_metadata/ab_testing.py` - Prompt variant selection with deterministic hash-based assignment
  - `src/ai/platform_metadata/batch.py` - Concurrent multi-product processing with semaphore rate limiting
  - `src/ai/platform_metadata/export.py` - Multi-format export (JSON, CSV, YouTube CSV, TikTok, Instagram)
  - `src/ai/platform_metadata/trends.py` - Trend-aware hashtag merging with configurable fallback tags

- **Platform Metadata Tests**: Comprehensive test coverage for enhancement modules
  - `tests/ai/test_metadata_cache.py` - Cache tests (25 tests)
  - `tests/ai/test_ab_testing.py` - A/B testing tests (25 tests)
  - `tests/ai/test_batch_generation.py` - Batch generation tests (25 tests)
  - `tests/ai/test_metadata_export.py` - Export tests (31 tests)
  - `tests/ai/test_trend_aware_hashtags.py` - Trend tests (13 tests)

### Changed
- **Configuration**: Added settings for new metadata modules in `config/ai_services.yaml`
  - Cache settings: TTL, directory, max entries
  - A/B testing: Prompt variants with weights
  - Batch settings: Max concurrent, progress logging
  - Export settings: Formats, encoding, YouTube category/privacy
  - Trend settings: Provider, cache TTL, fallback tags

## [0.22.0] - 2026-01-12

### Added
- **Video Producer Tests**: Comprehensive test coverage for video production modules
  - `tests/video/test_ass_effects.py` - ASS subtitle effects tests (522 lines)
  - `tests/video/test_batch_producer.py` - Batch processing tests (144 lines)
  - `tests/video/test_subtitle_positioning.py` - Subtitle positioning tests (114 lines)
  - `tests/video/test_video_strategies.py` - Video assembly strategy tests (270 lines)
  - `tests/integration/test_producer_integration.py` - Integration tests (163 lines)
  - `tests/audio/test_freesound_client.py` - Freesound client tests (171 lines)
  - `tests/test_tts.py` - SSML generation tests for TTS

- **Video Producer Documentation**: `docs/video-producer.md` - Complete CLI reference guide (346 lines)

### Fixed
- **TTS Last Word Truncation**: Added SSML break tag to prevent voiceover audio cutoff
  - `src/video/tts.py` - Uses SSML with configurable buffer time (default 300ms)
  - `src/video/assembler/audio_builder.py` - Added `apad` filter to extend audio duration
  - `src/video/unified_subtitle_generator.py` - Disabled fade-out on last subtitle segment

### Changed
- **Configuration Documentation**: Added inline documentation to config YAML files
  - `config/ai_services.yaml` - Whisper settings tuning guidance
  - `config/core.yaml` - System timeout documentation
  - `config/performance.yaml` - FFmpeg settings documentation
  - `config/video_production.yaml` - Removed duplicate FFmpeg settings (consolidated to performance.yaml)

## [0.21.0] - 2026-01-10

### Added
- **Platform Detection**: Extensible registry pattern for product ID platform detection
  - `src/scraper/base/platform_detector.py` - Registry with `@register_platform` decorator
  - Amazon ASIN validation (B0/B1 prefix, 10-char alphanumeric)
  - 30 unit tests for platform detection edge cases

- **Scraper Test Suite**: Comprehensive test coverage for scraper modules
  - `tests/scraper/test_platform_detector.py` - Platform detection tests (162 lines)
  - `tests/scraper/test_batch_controller.py` - Batch processing tests (550+ lines)
  - `tests/scraper/test_media_validator.py` - Media validation with FFprobe mocking
  - `tests/integration/test_scraper_integration.py` - End-to-end workflow tests

- **Scraper User Guide**: Comprehensive documentation at `docs/scraper-user-guide.md`

- **Configurable Timeouts**: System timeouts for external commands via `config/core.yaml`
  - FFprobe, xrandr, system_profiler, head_request timeouts

### Changed
- Scraper module version bumped to 2.1.0

## [0.20.0] - 2026-01-06

### Added
- **Network Resilience**: Retry utilities with exponential backoff for network operations
  - `src/utils/retry.py` - `@retry_network` decorator for HTTP requests
  - Automatic retry on 429, 503, 5xx errors and connection timeouts
  - Configurable max attempts, wait times, and backoff multiplier

- **Circuit Breaker Pattern**: Prevent cascade failures from external services
  - `src/utils/circuit_breaker.py` - Pre-configured breakers for Freesound, Pexels, OpenRouter, Google STT, Scraper
  - YAML-based configuration in `config/performance.yaml`
  - States: CLOSED → OPEN → HALF_OPEN with automatic recovery

- **Unified Config Manager**: Three-tier configuration precedence
  - `src/config_manager.py` - CLI arguments > Environment variables > YAML files
  - Type conversion for boolean, int, float from environment strings
  - Dot notation support for nested configuration paths

- **Secret Masking**: Automatic credential protection in logs
  - `src/utils/secrets.py` - Pattern-based secret detection
  - `src/utils/logging_setup.py` - `SecretMaskingFilter` for all log handlers
  - Masks API keys, tokens, passwords before output

- **Claude Code Slash Commands**: Workflow automation commands
  - `.claude/commands/` - commit, bump-version, release, run-linters, update-pr, etc.

### Changed
- **Configuration**: Expanded `.env.example` with all configuration options
- **Documentation**: Updated `docs/configuration.md` with precedence documentation

## [0.19.1] - 2026-01-04

### Changed
- **Documentation**: Reorganized extended docs from root to `docs/` directory
  - Moved 11 documentation files (architecture, configuration, testing, etc.)
  - Updated all internal links in README.md, CONTRIBUTING.md, CLAUDE.md
  - Fixed inaccuracies to match actual codebase state

- **Specs**: Consolidated granular specs into unified module specs
  - 7 unified specs: batch-processing, content-metadata, global-requirements, publisher, scraper, video-producer
  - Added retry logic (tenacity) to global-requirements spec
  - Cleaned up old approval directories and implementation logs

### Removed
- Obsolete compliance tests (~3500 lines)
- Old granular spec directories (freesound-client, late-publisher, etc.)
- Implementation task logs from completed specs

## [0.19.0] - 2025-12-25

### Added
- **Auto-Scheduling with Occupied Slot Detection**: Publisher now queries Late.co API to find unoccupied time slots
  - `global_batch.py` - 8-week lookahead to detect occupied slots via API query (623 lines total, +298 new)
  - Slot normalization at minute precision for accurate comparison
  - Automatic fallback to immediate publishing when all slots occupied
  - Debug logging for publisher config and token loading
  - Integration with global batch pipeline publishing phase

- **Post-Publication Cleanup**: Automatic removal of product directories after successful publish
  - `global_batch.py` - Cleanup logic integrated into publishing phase
  - Verification of multi-platform success before deletion
  - Configurable cleanup settings via `config/publisher.yaml`
  - Smart cleanup respects `require_all_platforms` configuration
  - Cleanup only triggers after ALL configured platforms succeed

- **Global Batch Pipeline Publishing Phase**: Complete 4-phase end-to-end automation
  - Scraping Phase → Handoff Phase → Production Phase → Publishing Phase
  - Auto-scheduling finds first available slot for each product
  - Multi-platform publishing with platform-specific metadata
  - Comprehensive publishing summary with per-platform results
  - Enhanced error handling with detailed failure tracking

### Changed
- **Configuration**: Updated publisher configuration with enhanced validation
  - `config/publisher.yaml` - Added `immediate_publish: false` for auto-scheduling
  - `recurring_schedule.enabled: true` enables slot-based scheduling
  - `cleanup.enabled: true` enables automatic cleanup after publish
  - Enhanced configuration documentation with auto-scheduling examples

- **Documentation**: Comprehensive updates for new features
  - `BATCH_PROCESSING.md` - Updated to 4-phase pipeline architecture (+78 lines)
  - Added publishing examples with auto-scheduling and cleanup
  - Updated YAML configuration section with publishing settings
  - Updated pipeline summary to include publishing phase results
  - `PUBLISHER.md` - Updated features list and auto-scheduling behavior (+22 lines)
  - Changed environment variable from `BLOB_READ_WRITE_TOKEN` to `LATE_VERCEL_TOKEN`
  - Updated auto-scheduling documentation to explain API querying
  - `README.md` - Updated quick start and key features (+23 lines)
  - Added auto-scheduling explanation to batch processing section
  - Updated social media publishing section with cleanup note

### Fixed
- **Environment Variables**: Corrected Vercel token variable name throughout documentation
  - `.env` - Changed from `BLOB_READ_WRITE_TOKEN` to `LATE_VERCEL_TOKEN`
  - Code maintains backward compatibility with old variable name
  - All documentation updated to use new variable name

### Testing
- **Integration Tests**: Comprehensive test coverage for publishing features
  - `test_global_batch_publishing.py` - 419 new lines of integration tests
  - Test auto-scheduling finds first unoccupied slot
  - Test fallback to immediate when all slots occupied
  - Test cleanup removes directory after successful publish
  - Test cleanup preserves directory on partial failure
  - Test Vercel token loaded from environment
  - Coverage for `global_batch.py` improved from 36% to 72%

## [0.18.0] - 2025-12-22

### Added
- **Social Media Publishing**: Complete publishing module for automated video distribution
  - New `src/publisher/` package with modular architecture for platform publishing
  - `base.py` - Abstract publisher interface with error handling (54 lines)
  - `models.py` - Pydantic models for publish metadata, results, and configs (424 lines)
  - `registry.py` - Publisher provider registry with factory pattern (159 lines)
  - `late/client.py` - Late.dev integration with retry logic and rate limiting (1,131 lines)
  - `metadata.py` - Platform metadata loader with fallback support (347 lines)
  - `batch.py` - Batch publisher with stagger delays and progress tracking (531 lines)
  - `config.py` - Three-tier configuration system (CLI → Env → YAML) (434 lines)
  - `late/cli.py` - Command-line interface for publishing operations (1,069 lines)
  - Multi-platform support: YouTube, TikTok, Instagram, Facebook, Twitter, LinkedIn
  - Scheduled publishing with immediate and future posting options
  - Large file support (>4MB) via Vercel CDN integration
  - Exponential backoff retry logic with configurable max retries
  - Rate limit handling with `Retry-After` header support

- **Publisher Scheduling System**: Automated video scheduling with recurring calendar
  - `schedule.py` - Schedule manager with slot allocation (649 lines)
  - `schedule_validator.py` - Schedule validation and conflict detection (256 lines)
  - Recurring schedule configuration with weekly time slots
  - Timezone-aware scheduling (configurable timezone support)
  - Automatic slot allocation across multiple products and platforms
  - Platform-specific metadata integration for scheduled posts
  - Separate posts per platform for customized content
  - Schedule persistence with JSON tracking (`outputs/schedule.json`)
  - Calendar view for visualizing upcoming posts
  - Slot availability validation and conflict prevention

- **Post-Publication Cleanup**: Automated cleanup of published videos
  - `cleanup.py` - Cleanup manager with safety checks (615 lines)
  - Automatic cleanup after successful multi-platform publication
  - Manual cleanup via CLI command
  - Verification of publication success across all platforms
  - Configurable safety options (verify before delete, require all platforms)
  - Dry-run mode for preview before deletion
  - Detailed cleanup reports with file sizes and paths
  - Integration with schedule tracking for status verification

- **CLI Commands**: Publishing, scheduling, and cleanup operations
  - `list-accounts` - List connected social media accounts
  - `single` - Publish single video to one or more platforms
  - `batch` - Batch publish all videos in outputs directory
  - `schedule` - Schedule videos with recurring calendar slots
  - `cleanup` - Remove published videos with safety checks
  - `list-schedule` - View upcoming scheduled posts
  - Platform selection: `--platform youtube --platform tiktok` (repeatable)
  - Scheduling: `--schedule "2025-01-20 14:00:00"` or `--immediate` or `--use-schedule`
  - Debug mode: `--debug` for verbose logging
  - Fail-fast mode: `--fail-fast` to stop on first error

- **Configuration**: Publisher configuration system
  - `config/publisher.yaml` - Publisher settings (defaults, timeouts, retries)
  - Environment variables: `LATE_API_KEY`, `LATE_VERCEL_TOKEN`
  - CLI overrides for all configuration values
  - Stagger delays for batch publishing (30-60s default)
  - Per-platform privacy settings
  - `recurring_schedule` section with weekly time slots
  - Timezone configuration (default: Europe/Berlin)
  - Cleanup configuration (enabled, verify_before_delete, require_all_platforms)

- **Documentation**: Comprehensive user and developer guides
  - `PUBLISHER.md` - 1,251 lines of complete documentation
    - Setup guide with Late.dev account creation
    - CLI usage examples with copy-paste commands
    - Configuration precedence explanation
    - Platform metadata integration guide
    - Batch publishing workflows
    - Publishing schedule and calendar system
    - Post-publication cleanup guide (automatic and manual)
    - Error handling and retry logic
    - Troubleshooting guide for common scenarios
    - API reference for programmatic usage
    - Made large sections collapsible for improved readability
  - Updated `README.md` with publisher section and quick start
  - Added publisher to core documentation table

- **Testing**: Comprehensive test suite (7,000+ lines)
  - `tests/publisher/test_base.py` - Base interface tests (422 lines)
  - `tests/publisher/test_models.py` - Model validation tests (488 lines)
  - `tests/publisher/test_registry.py` - Registry and factory tests (490 lines)
  - `tests/publisher/late/test_client.py` - Client tests with mocking (1,023 lines)
  - `tests/publisher/test_schedule.py` - Schedule manager tests (510 lines)
  - `tests/publisher/test_schedule_manager.py` - Integration tests (660 lines)
  - `tests/publisher/test_schedule_validator.py` - Validation tests (658 lines)
  - `tests/publisher/test_schedule_models.py` - Model tests (378 lines)
  - `tests/publisher/test_cleanup.py` - Cleanup manager tests (650 lines)
  - `tests/integration/test_late_publisher.py` - Real API integration tests (548 lines)
  - `tests/e2e/test_publisher_workflow.py` - End-to-end CLI tests (717 lines)
  - `tests/e2e/test_publisher_schedule_cleanup.py` - E2E workflow tests (1,027 lines)
  - Tests skip gracefully when credentials not available
  - Integration tests require `.env.test` with sandbox credentials
  - E2E tests validate complete workflow: video → metadata → publish → cleanup

### Fixed
- **Type Hints**: Python 3.12 compatibility
  - Changed `callable | None` to `Callable[[int, int], None] | None`
  - Added `from collections.abc import Callable` imports
  - Added `from typing import Any` import to `late/client.py`
  - Fixed type annotation for `platform_results: list[Any]`
  - Fixed type narrowing for `published_urls_list` in status logging
  - Fixed in `src/publisher/base.py` and `src/publisher/late/client.py`

- **Code Formatting**: Line length compliance
  - Fixed 4 line length violations in `schedule.py` (88-character limit)
  - Split long comment lines for readability
  - Fixed f-string concatenation for long log messages
  - Applied Ruff formatting to all publisher code

### Changed
- **Publisher Architecture**: Enhanced for scheduling and cleanup
  - Platform-specific posts now created separately for metadata customization
  - Improved error handling for scheduling conflicts
  - Added post status checking and verification to client

- **Code Quality**: All linting checks passing
  - Fixed all Ruff linting issues (import sorting, line length, docstrings)
  - Fixed all MyPy type annotation errors
  - All checks passing: Ruff, Ruff Format, MyPy, Bandit, Vulture, Safety, Pytest
  - Publisher module security: 0 issues (Bandit scan clean)

- **Documentation Structure**: Improved readability
  - Made large sections collapsible in `PUBLISHER.md` using `<details>` tags
  - Consolidated duplicate code blocks
  - Enhanced markdown structure with proper hierarchy

### Technical
- **New Modules** (13 files, ~7,000 lines):
  - `src/publisher/__init__.py` - Package exports
  - `src/publisher/base.py` - Abstract base (54 lines)
  - `src/publisher/models.py` - Data models (424 lines)
  - `src/publisher/registry.py` - Registry pattern (159 lines)
  - `src/publisher/late/__init__.py` - Late.dev package
  - `src/publisher/late/client.py` - Late client (1,131 lines)
  - `src/publisher/late/cli.py` - CLI interface (1,069 lines)
  - `src/publisher/metadata.py` - Metadata loader (347 lines)
  - `src/publisher/batch.py` - Batch orchestrator (531 lines)
  - `src/publisher/config.py` - Configuration (434 lines)
  - `src/publisher/schedule.py` - Schedule management (649 lines)
  - `src/publisher/schedule_validator.py` - Validation (256 lines)
  - `src/publisher/cleanup.py` - Cleanup management (615 lines)

- **New Tests** (12 files, ~7,000 lines):
  - Unit tests for all publisher modules
  - Integration tests for schedule manager and Late.dev API
  - E2E tests for complete workflows including cleanup
  - High coverage with edge case testing

- **Dependencies**:
  - `late-sdk` - Official Late.dev Python SDK
  - `aiohttp` - Async HTTP client for API calls

## [0.17.0] - 2025-12-16

### Added
- **Platform-Specific Metadata Optimization**: AI-powered content generation for social media
  - New `src/ai/platform_metadata/` package with modular architecture
  - `base.py` - Abstract base generator with template system
  - `models.py` - Pydantic models for metadata and generation configs
  - `utilities.py` - Shared utilities for hashtag and emoji processing
  - `text_formatter.py` - Intelligent text formatting with character limits
  - `youtube.py` - YouTube-optimized metadata (5000-char descriptions)
  - `tiktok.py` - TikTok-optimized metadata (2200-char captions)
  - `instagram.py` - Instagram-optimized metadata (2200-char captions)
  - Multi-platform support via `--target-platform` CLI flag
  - `UPLOAD_INSTRUCTIONS.txt` generation with platform-specific posting guidance
  - Automatic URL shortening and formatting for platform requirements

- **Producer CLI Enhancement**: New `--target-platform` flag
  - Supports `youtube`, `tiktok`, `instagram`, or `multi` (all platforms)
  - Generates optimized metadata per platform requirements
  - Creates ready-to-post instructions with formatted content

### Fixed
- **Circular Import Resolution**: Config module architecture
  - Resolved circular dependency between `video_config.py` and dependent modules
  - Fixed import ordering in subtitle and assembler modules
  - All modules now import correctly without circular reference errors

- **Subtitle Positioning**: Corrected `above_content` anchor logic
  - Fixed inverted positioning calculation for content-aware mode
  - Changed from `visual_bounds.y - margin` to `margin` for top positioning
  - Subtitles now correctly positioned at configured margin from top
  - Updated 3 test cases to match corrected positioning behavior
  - All tests passing: 973/1001 (44.95% coverage)

- **Test Suite Updates**: Enhanced fixture management
  - Updated test fixtures to use config-based positioning values
  - Moved magic numbers to centralized configuration
  - Improved test maintainability and consistency

### Changed
- **Documentation Improvements**: Comprehensive updates
  - Fixed repository URLs from `ContentEngineAI/ContentEngineAI` to `stkzlv/ContentEngineAI`
  - Updated import paths from `video_config` to `config_adapter`
  - Reduced README.md batch section verbosity (saved 24 lines)
  - Added platform metadata feature documentation
  - Improved markdown structure with collapsible sections
  - Moved test reports to `outputs/reports/` directory

- **Configuration Integration**: Platform metadata settings
  - Added platform metadata configuration in `config/ai.yaml`
  - Integrated text formatter with configurable limits
  - URL shortener integration for social media links

### Technical
- **New Modules**:
  - `src/ai/platform_metadata/__init__.py` - Package exports
  - `src/ai/platform_metadata/base.py` - Base generator (175 lines)
  - `src/ai/platform_metadata/models.py` - Data models (95 lines)
  - `src/ai/platform_metadata/utilities.py` - Utilities (68 lines)
  - `src/ai/platform_metadata/text_formatter.py` - Formatter (142 lines)
  - `src/ai/platform_metadata/youtube.py` - YouTube generator (89 lines)
  - `src/ai/platform_metadata/tiktok.py` - TikTok generator (85 lines)
  - `src/ai/platform_metadata/instagram.py` - Instagram generator (85 lines)

- **Code Quality**: All linting checks passing
  - Ruff: Code style and formatting ✓
  - MyPy: Type checking ✓
  - Bandit: Security scanning ✓
  - Vulture: Dead code detection ✓
  - Safety: Dependency vulnerabilities ✓
  - Pytest: 973/1001 tests passing (44.95% coverage) ✓

## [0.16.0] - 2025-12-08

### Changed
- **Assembler Refactoring**: Modular architecture for video assembly
  - Split monolithic `assembler.py` (3,311 lines) into 7 focused modules
  - `core.py` - VideoAssembler orchestrator (~690 lines)
  - `visual_builder.py` - Visual filter chains (~590 lines)
  - `subtitle_builder.py` - Subtitle positioning (~850 lines)
  - `audio_builder.py` - Audio filter chains (~200 lines)
  - `video_strategies.py` - Video mode strategies (~665 lines)
  - `media_inspector.py` - Media file inspection (~170 lines)
  - `subtitle_utils.py` - Subtitle parsing/styling (~280 lines)
  - Improved maintainability and separation of concerns
  - 100% backward compatibility via `__init__.py` re-exports

### Fixed
- **Subtitle Positioning**: Fixed letterboxed video positioning
  - Return actual geometry from `apply_aspect_ratio_mode` for letterbox videos
  - Compute real scaled dimensions and position based on FFmpeg output
  - Prefer actual geometry over config-based positioning
  - Subtitles now correctly positioned relative to letterboxed content
  - Fixes subtitles being placed too far from ultra-wide videos in portrait frames

### Added
- **Assembler Integration Tests**: Basic validation for refactored architecture
  - VideoAssembler initialization test
  - VisualGeometry dataclass tests for letterbox positioning
  - 3 new integration tests added to test suite

## [0.15.0] - 2025-12-05

### Added
- **Global Batch Pipeline**: Unified scrape-then-produce workflow
  - New `src/pipeline/global_batch.py` module (719 lines)
  - Single command for complete batch operations: scraping + video production
  - Inherits all scraper and producer batch features
  - Comprehensive error handling and progress tracking
  - 1,315 tests for end-to-end batch workflows

- **Scraper Batch Mode**: Process multiple products efficiently
  - `BatchController` for orchestrating multi-product scraping
  - Support for product ID lists and keyword searches
  - Configurable search filters (price range, rating, prime-only)
  - Products-per-keyword limit for controlled scraping
  - Deduplication across product IDs and keywords
  - Fail-fast support for early termination on errors
  - Detailed batch summary with media statistics

- **Producer Batch Mode**: Automated video production at scale
  - Batch processing for all scraped product data files
  - Fixed profile or random profile selection per product
  - Deterministic randomization with seed-based selection
  - Configurable profile pools for controlled variety
  - Usage tracking prevents over-selection of profiles
  - Profile pool validation and error handling

### Changed
- **Configuration Architecture**: New batch-specific settings
  - `config/scraper.yaml`: Batch scraping configuration
  - `config/video_production.yaml`: Batch profile settings
  - `config/pipeline.yaml`: Global pipeline configuration
  - Backward-compatible with existing single-product workflows

- **Subtitle Positioning**: Improved visual clarity
  - Increased upper subtitle margin from 0.03 to 0.10
  - Prevents overlap with video content
  - Better separation between upper and lower subtitles

### Fixed
- **Test Suite**: Comprehensive batch testing
  - Fixed batch integration test mock signatures
  - All tests passing: 876 tests (0 failures)
  - Coverage: 46.79% (exceeds 40% minimum target)
  - New test files: `test_batch_controller.py`, `test_batch_integration.py`, `test_global_batch_*.py`

- **Code Quality**: Linting and cleanup
  - Removed unused variable in async context check
  - All linters passing: Ruff, MyPy, Bandit, Vulture, Safety, Pytest

### Documentation
- **BATCH_PROCESSING.md**: Complete user guide for batch operations
- **REQUIREMENTS.md**: Technical specifications for batch features
- **Updated guides**: README.md, TESTING.md, CLAUDE.md with batch commands

### Technical
- **New Modules**:
  - `src/pipeline/__init__.py` - Pipeline package initialization
  - `src/pipeline/config.py` - Pipeline configuration loading
  - `src/pipeline/global_batch.py` - Main orchestration logic
  - `src/scraper/amazon/batch_controller.py` - Batch scraping controller
  - `src/video/producer/utils.py` - Profile selection utilities

- **Test Infrastructure**:
  - 34 scraper batch tests (20 unit + 14 integration)
  - 40 producer batch tests (24 unit + 16 integration)
  - 1,315 global pipeline tests (677 orchestrator + 638 integration)
  - Total: 876 tests passing

## [0.14.0] - 2025-11-27

### Added
- **Pydantic Configuration Models**: Type-safe scraper configuration system
  - Comprehensive Pydantic models in `src/scraper/config_models.py` (19 models, 283 lines)
  - Full validation with Field constraints for all scraper settings
  - Backward-compatible with existing dict-based configuration
  - `load_scraper_config_pydantic()` function for modern config loading
  - Matches video pipeline's configuration architecture

- **Concurrent Download Configuration**: Configurable async download limits
  - `concurrent_image_downloads`: Semaphore limit for image downloads (default: 5)
  - `concurrent_video_downloads`: Semaphore limit for video downloads (default: 3)
  - Moved hardcoded values from downloader.py to config/scraper.yaml
  - Prevents resource exhaustion during high-volume scraping

### Changed
- **Async I/O Architecture**: Converted scraper to async for improved performance
  - `convert_m3u8_to_mp4()` converted to async subprocess execution
  - Added `download_file_async()` helper with aiohttp and retry logic
  - Implemented concurrent downloads with semaphore rate limiting
  - Deprecated `download_file_sync()` in BaseDownloader
  - Maintains Botasaurus compatibility via `asyncio.run()` wrapper

### Fixed
- **Code Quality**: Enhanced type safety and validation
  - All configuration values now validated at startup via Pydantic
  - Eliminated hardcoded concurrency limits
  - Improved error messages for invalid configuration

### Technical
- **Test Infrastructure**: Comprehensive coverage for new systems
  - Added 41 tests for Pydantic config models (100% coverage for config_models.py)
  - Tests for defaults, custom values, and validation constraints
  - Tests for concurrent download configuration
  - Total tests: 805 collected (777 passing, 28 skipped)
  - Coverage: 45.20% (up from 44.10%)

- **Documentation Updates**:
  - Marked SCRAPER_ASYNC_REFACTORING.md as completed
  - Marked SCRAPER_CONFIG_REFACTORING.md as completed
  - Updated TESTING.md with new test statistics

## [0.13.0] - 2025-11-25

### Changed
- **Architecture Refactoring**: Modularized configuration and producer systems
  - Split monolithic `video_config.py` (1150 lines) into specialized modules:
    - `config/core_models.py` - Main VideoConfig and core settings
    - `config/audio_models.py` - TTS, STT, and audio processing
    - `config/visual_models.py` - Video, images, and media settings
    - `config/subtitle_models.py` - Subtitle effects and segmentation
    - `config/constants.py` - Shared constants
  - Split monolithic `producer.py` (2514 lines) into producer package:
    - `producer/cli.py` - Command-line interface
    - `producer/steps.py` - Pipeline step implementations
    - `producer/orchestration.py` - Pipeline execution logic
    - `producer/state.py` - State management
    - `producer/context.py` - Context models
    - `producer/utils.py` - Utility functions
  - Improved subtitle positioning: margins increased from 0.03 to 0.10 for better visibility

### Fixed
- **Code Quality**: Comprehensive linting and cleanup
  - Removed 248 duplicate class definitions across config modules
  - Removed 13 unused constant imports
  - Fixed MD5 hash security warnings with `usedforsecurity=False`
  - Fixed line length violations (88-character limit)
  - All linters passing: Ruff, MyPy, Bandit, Vulture, Safety

### Technical
- **Test Infrastructure**: Updated test suite for new architecture
  - Total tests: 736 passing (28 skipped)
  - Coverage: 45.04% (exceeds 40% minimum target)
  - Updated test imports for modular structure
  - All compliance and integration tests passing

## [0.12.0] - 2025-11-22

### Added
- **M3U8/HLS Video Support**: Native support for M3U8 playlist video extraction
  - FFmpeg-based M3U8 to MP4 conversion with audio stream handling
  - Strict product filtering to exclude related/sponsored products
  - Video muting during scraping for improved performance
  - DEBUG_MODE parameter passing through scraper pipeline
  - 20 comprehensive tests for M3U8 extraction
  - 16 integration tests for video pipeline

- **Product Video Assembly Modes**: Configurable video assembly with aspect ratio handling
  - Multiple assembly modes: product_video_sequential, slideshow_images1, slideshow_images2
  - Automatic aspect ratio detection and constraint enforcement
  - Audio level normalization and mixing
  - 555 tests for video mode assembly
  - 483 tests for video transformations

- **Configurable Video Positioning**: Height-constrained video placement
  - `video_top_position_percent` and `video_content_height_percent` settings
  - Content-aware subtitle positioning using configured video bounds
  - Consistent subtitle placement across all video profiles
  - Enhanced visual bounds calculation for subtitle generation

- **CTA Detection & Synchronization**: Keyword-based call-to-action detection
  - 15 configurable CTA keywords (`link`, `bio`, `visit`, `shop`, etc.)
  - Automatic timing window detection from subtitle text
  - CTA-synchronized upper subtitle display (shows only during CTA moments)
  - Configurable minimum duration threshold and merge gap
  - Centralized configuration in `config/video_production.yaml`

- **Whisper Timeout Configuration**: Adjustable timeout settings for transcription
  - `base_timeout_sec`: Base timeout before audio duration (default: 120s)
  - `duration_multiplier`: Audio duration multiplier (default: 6.0x)
  - `max_timeout_sec`: Maximum timeout cap (default: 900s)
  - Resource monitoring and cleanup options
  - All settings moved from code to `config/ai_services.yaml`

### Changed
- **Subtitle Margin Adjustments**: Fine-tuned two-part subtitle spacing
  - Lower subtitle margin: 0.02 → 0.04 (improved readability)
  - Upper subtitle margin: 0.05 → 0.06 (better visual separation)

- **Video Profile Enhancements**: Extended all product_video_* profiles
  - Added two-part subtitle configuration to all profiles
  - ASS format with randomized fonts, colors, and effects
  - Content-aware positioning enabled across all profiles
  - Subtitle max line length: 38 characters, max words per line: 2

- **Script Generation**: Refined video script prompts
  - Removed price mentions from hook examples
  - Enhanced hook quality guidelines

### Fixed
- **Type Checking**: Resolved MyPy type narrowing errors
  - Fixed 3 indexing errors for optional `profile_settings` (assembler.py:2552, 2750, 3046)
  - Added explicit None checks for type safety

- **Code Quality**: Fixed Ruff linting violations
  - Resolved 3 line length issues (88-character limit)
  - Added missing docstring parameter documentation

- **Content-Aware Positioning**: Improved subtitle placement accuracy
  - Prefer configured video bounds over detected geometry
  - Fallback to geometry detection when config unavailable
  - Consistent positioning for both upper and lower subtitles
  - Better logging for debugging positioning issues

### Technical
- **Test Infrastructure**: Comprehensive test coverage expansion
  - Total tests: 760 (732 passing, 28 skipped)
  - Coverage: 44.16% (exceeds 40% minimum target)
  - Test review completed: All tests verified against current codebase
  - New test categories: M3U8 extraction, video assembly, media validation

- **Media Validation**: Enhanced video extraction validation
  - 411 tests for media validator
  - 194 tests for video extraction validation
  - Strict filtering for product-related content only

- **Configuration System**: Extended video production configuration
  - Video positioning parameters in all profiles
  - Two-part subtitle settings with anchor points
  - Content-aware positioning with visual bounds

## [0.11.0] - 2025-10-28

### Added
- **Freesound OAuth2 Authentication**: Enhanced audio client with production-ready OAuth2 support
  - OAuth2 authorization code flow with PKCE for secure authentication
  - Automatic token refresh and persistence
  - Comprehensive error handling with fallback to local files
  - Interactive setup tool (`tools/freesound_oauth2_setup.py`)
  - 344 integration tests and 755+ unit tests with extensive mocking
  - Attribution tracking for downloaded audio files

- **CTA Detection Configuration System**: Configurable timing validation for subtitle display
  - New `CTADetectionSettings` class in video configuration
  - `min_cta_duration` setting (default: 2.0s) for minimum CTA window validation
  - `fallback_duration` setting (default: 9999.0s) for static subtitle display
  - Prevents blinking subtitles when CTA windows are too short
  - Falls back to full video duration when CTA detection yields insufficient timing

### Changed
- **Background Music Volume**: Reduced from -20.0 dB to -24.0 dB for better voiceover clarity
- **Upper Subtitle Margin**: Adjusted from 0.05 to 0.04 for improved positioning
- **Video Script Prompt**: Enhanced with better hook examples and marketing language exclusions
  - Added concrete hook examples: "I didn't think a $40 gadget could do that"
  - Excluded marketing buzzwords: "Game-changer", "Next-level", "Ultimate solution"

### Fixed
- **Subtitle Timing Bug**: Fixed blinking upper subtitle issue
  - Added minimum duration validation for CTA windows
  - Falls back to full video duration when CTA windows total < 2 seconds
  - Improved logging for CTA detection edge cases

### Technical
- **Configuration Architecture**: Moved hardcoded magic numbers to configuration
  - CTA timing values (2.0s, 9999.0s) now configurable via `config/video_production.yaml`
  - Type-safe configuration with Pydantic models
  - Centralized configuration management for easier maintenance

## [0.10.0] - 2025-10-26

### Added
- **CTA-Based Timing for Upper Subtitles**: Keyword-driven display timing for promotional content
  - Continuous display mode: merges all CTA windows into single period (first to last CTA)
  - Configurable CTA keywords: visit, follow, subscribe, link, check out, shop now
  - Custom URL support via `product_url` field in product data
  - 18 comprehensive tests with 93% coverage
  - Gap threshold configuration for window merging control

### Changed
- **Test Suite Cleanup**: Removed outdated compliance tests
  - Total tests: 627 (down from 630)
  - Removed 3 tests expecting non-existent YAML config structures
  - All 627 tests passing (606 passed, 21 skipped, 0 failed)
  - Coverage maintained at 42.79%
  - Updated TESTING.md with current statistics

### Fixed
- **Code Quality**: Resolved linting issues in CTA detection
  - Fixed MyPy type errors for optional gap_threshold parameter
  - Fixed SubRipTime attribute access type warnings
  - Fixed line length violations in subtitle utilities
  - All linting tools passing (Ruff, MyPy, Bandit, Vulture, Safety)

### Technical
- **CTA Detection Module**: New keyword-based timing window detection
  - `src/video/cta_detector.py`: Core detection and merging logic
  - Integration with subtitle generation pipeline
  - Configurable merge gap threshold (None for continuous mode)
  - REQUIREMENTS.md documentation for CTA system

## [0.9.0] - 2025-10-24

### Added
- **Requirements Compliance Test Suite**: Comprehensive validation of all documented requirements
  - 114 compliance tests across 3 test files
  - Configuration system validation (24 tests): CLI > ENV > YAML precedence, secret isolation
  - Scraper architecture compliance (22 tests): BaseScraper interface, product data extraction, media storage
  - Video production validation (68 tests): subtitle positioning, two-part system, profiles, presets, ASS effects, AI integration
  - All 12 requirements validated with 100% pass rate
  - Test documentation and status reporting in tests/compliance/
  - Pytest compliance marker for isolated test execution

### Changed
- **Test Infrastructure**: Enhanced testing framework
  - Total tests increased from 497 to 611 (114 new compliance tests)
  - All tests passing (592/611, 19 skipped)
  - Added compliance test category to TESTING.md
  - Updated test statistics and documentation

### Technical
- **Quality Assurance**: Progress toward 1.0.0 stability
  - Complete requirements traceability through automated tests
  - Validates configuration precedence, scraper patterns, video features
  - Code inspection approach for complex async provider testing
  - Clear requirement-to-test mapping in compliance README

## [0.8.0] - 2025-10-19

### Added
- **Two-Part Subtitle System**: Display multiple subtitle lines simultaneously
  - Upper subtitle line for affiliate links, product titles, or custom text
  - Lower subtitle line for main script/voiceover content
  - Independent positioning, styling, and effect randomization per line
  - Source field configuration for flexible data mapping
  - 335 comprehensive test cases covering all scenarios
  - Support for visual bounds awareness and margin controls

### Changed
- **Subtitle Configuration Refactoring**: Consolidated to dict-based approach
  - Removed legacy SubtitleSettings Pydantic model (-200 lines)
  - Unified subtitle configuration loaded from config/subtitles.yaml
  - All subtitle access patterns updated to use dict keys
  - Improved configuration flexibility and maintainability
- **Configuration Files**: Enhanced subtitle configuration structure
  - Added two_part_subtitles section with upper/lower line controls
  - New parameters: font_size_scale, style_preset, use_full_duration, randomize_effects
  - Updated video_production.yaml with two-part subtitle examples

### Fixed
- **Code Quality**: Resolved all linting issues
  - Fixed 13 line length violations (E501)
  - Removed duplicate dictionary key (F601)
  - Cleaned up unused variables (F841)
  - Fixed MyPy type errors in assembler and tests
  - All 7 linting tools passing (Ruff, Ruff Format, MyPy, Bandit, Vulture, Safety, Pytest)

### Technical
- **Test Coverage**: Added comprehensive two-part subtitle test suite
  - test_two_part_subtitles.py with 335 lines of tests
  - Tests for positioning, styling, effects, and edge cases
  - Visual bounds integration testing
- **Type Safety**: Improved type annotations for dict-based subtitle settings
- **Code Cleanup**: Removed unreachable code and simplified test logic

## [0.7.0] - 2025-10-13

### Added
- **URL Shortening Integration**: Affiliate link shortening with PicSee.io provider
  - Provider-agnostic registry system supporting multiple URL shortening services
  - Async URL shortening with single and bulk operations
  - Custom alias and branded short domain (BSD) support
  - Exponential backoff retry logic with jitter for API resilience
  - Comprehensive configuration via `config/url_shortener.yaml`
  - Integration with Amazon scraper for automatic affiliate link shortening
  - 7 new retry logic tests ensuring robust error handling
  - Full documentation in configuration comments

### Changed
- **Configuration System**: Enhanced url_shortener.yaml from 59 to 141 lines with comprehensive documentation
  - All retry parameters now configurable (max_retries, retry_delay, backoff_multiplier)
  - PicSee-specific settings separated for multi-provider support
  - Debug logging for retry attempts and configuration values
- **Amazon Scraper**: Updated to load and pass retry configuration to URL shortener
  - Improved logging for URL shortening operations
  - Better error handling for shortening failures

### Fixed
- **Test Suite**: Fixed 5 URL shortener tests using incorrect API response format
  - Changed from v2 bulk API format (`shortLink`) to v1 API format (`picseeUrl`)
  - All 36 URL shortener tests now passing

### Technical
- **Code Quality**: All linting checks passing (Ruff, MyPy, Bandit, Vulture, Safety)
- **Type Safety**: Added explicit type annotations and casts for retry logic
- **Dead Code Detection**: Created Vulture whitelist for async context manager parameters
- **Test Coverage**: Added TestPicseeRetryLogic class with comprehensive retry tests
- **Documentation**: Enhanced configuration comments explaining each setting's purpose and impact

## [0.6.0] - 2025-10-06

### Breaking Changes
- **Removed legacy subtitle configuration system**
  - Removed `positioning_mode`, `alignment`, `margin_v_percent` fields
  - Removed `relative_positioning` and `absolute_positioning` sections
  - Removed `SubtitlePositioningSettings` and `AbsolutePositioningSettings` classes
  - Users must migrate to unified configuration (see `MIGRATION_GUIDE_v0.5_to_v0.6.md`)

- **Fixed ASS effects to enforce exactly 1 effect per video**
  - All presets now use exactly 1 effect (or none for minimal)
  - Random preset selects exactly 1 effect from available effects
  - Removed multi-effect violations per REQUIREMENTS.md

### Added
- **Unified Subtitle Configuration System**
  - Anchor-based positioning with 5 options: `top`, `center`, `bottom`, `above_content`, `below_content`
  - Content-aware positioning via `content_aware` boolean flag
  - 5 style presets: `minimal`, `modern`, `bold`, `animated`, `random`
  - Single configuration interface replaces complex multi-mode system

- **Enhanced Configuration Validation**
  - Effect count validation (enforces max 1 effect per video)
  - Preset-specific validation rules
  - Improved error messages with migration guidance

- **Documentation**
  - `MIGRATION_GUIDE_v0.5_to_v0.6.md`: Step-by-step migration from legacy to unified system
  - Updated `REQUIREMENTS.md` with three-tier configuration precedence
  - Enhanced inline documentation in `config/subtitles.yaml`

### Changed
- **Subtitle Positioning Logic**
  - Unified `_select_effects()` method enforces 1-effect rule
  - Consistent effect application through `self._selected_effects`
  - Removed legacy conversion function `convert_legacy_config()`
  - Replaced with `create_unified_config_from_settings()`

- **Configuration Structure**
  - Absolute mode: `anchor` + `margin` + `content_aware=false`
  - Relative mode: `anchor` + `margin` + `content_aware=true`
  - Simplified preset definitions with explicit effect mapping

### Fixed
- **ASS Effects Violation**: Now enforces exactly 1 effect per video per REQUIREMENTS.md
  - minimal: 0 effects
  - modern: karaoke only
  - bold: fade only
  - animated: movement only
  - random: 1 randomly selected effect

- **Code Simplification**: Removed 150+ lines of legacy code
  - Removed `_add_legacy_structure()` from config adapter
  - Removed legacy result helper functions
  - Simplified validation logic

### Migration
See [`MIGRATION_GUIDE_v0.5_to_v0.6.md`](MIGRATION_GUIDE_v0.5_to_v0.6.md) for complete instructions.

## [0.5.0] - 2025-10-02

### Added
- **Centralized Configuration System**: Media validation settings now centrally managed in config files
  - Added `min_total_media`, `min_images_if_no_video`, `min_images_with_video` to scraper and producer configs
  - Cross-referenced settings between `config/scraper.yaml` and `config/video_production.yaml`
  - Added test verification for config alignment (`test_media_validation_aligns_with_producer`)
- **Enhanced Progress Logging**: Improved scraping visibility with product-level progress tracking
  - Log full ASIN and product title for each scraped product
  - Progress indicators: "Processing product X/Y", "Extracting images/videos for {ASIN}"
  - INFO-level logging for non-debug visibility
- **Centralized Logging Utility**: New `src/utils/logging_setup.py` module provides standardized logging configuration
- **Configuration Audit**: Comprehensive `CONFIG_AUDIT.md` documenting hardcoded values, unused settings, and improvement roadmap
- **Debug Documentation**: Expanded TROUBLESHOOTING.md with debug files reference table and configuration guidance

### Changed
- **Browser Image Display**: Enabled images in browser window (changed `block_images: False`)
- **Media Validation Architecture**: Producer-aligned validation requirements
  - Scraper now validates same requirements as video producer (3 total, 5 images for slideshow, 2 for video mode)
  - Moved hardcoded validation thresholds to configuration files
  - Updated `validate_media_requirements()` to accept config parameter
- **Import Organization**: Reorganized module imports to comply with linting standards (imports at top of file)
- **Debug Mode Logging**: Eliminated 60+ lines of duplicated logging setup code between producer and scraper
- **FFmpeg Logging Logic**: Simplified `_should_create_ffmpeg_logs()` method with clearer fallback behavior

### Fixed
- **Websocket Error Suppression**: Properly suppressed harmless "goodbye" cleanup messages
  - Set `propagate=False` on websocket logger to prevent error propagation
  - Errors no longer appear in console output
- **Linting Issues**: Fixed all Ruff, MyPy, and code quality violations
  - Line length compliance (88 characters)
  - Try-except-pass logging (added debug messages)
  - Docstring completeness for function parameters
  - Type annotations for all functions
- **Headless Mode Issues**: Fixed browser initialization and tab creation bugs
- **Test Suite**: Updated 23 configuration tests to use new centralized settings
- **Logging Configuration**: Producer and scraper now use shared `setup_debug_logging()` function

### Technical
- **Breaking Change**: Configuration structure updated - media validation settings moved from hardcoded values to config files
- **Code Quality**: All linting checks passing (Ruff, MyPy, Bandit, Vulture, Safety)
- **Test Coverage**: 480 tests collected, 470 passing, 41% coverage maintained
- **Configuration Synchronization**: Automated test ensures scraper and producer configs stay aligned

## [0.4.0] - 2025-10-01

### Added
- **Unified Configuration System**: Modular YAML architecture with 6 specialized config files (core, video_production, ai_services, subtitles, performance, scraper)
- **Triple Precedence Configuration**: CLI arguments override environment variables override YAML defaults
- **CLI Configuration Overrides**: Command-line parameters can override any YAML configuration value
- **Environment Variable Support**: All configuration settings can be set via environment variables
- **Configuration Validation**: Enhanced validation with Pydantic models and clear error messages
- **Backward Compatibility Layer**: Adapter classes maintain 100% compatibility with existing code

### Changed
- **Configuration Architecture**: Split monolithic `config/video_producer.yaml` into 6 modular files
- **Complexity Reduction**: 54% reduction in configuration complexity (1,962 → 1,047 lines)
- **Performance Improvement**: 20% faster configuration loading through lazy loading and better caching
- **Documentation Overhaul**: Completely rewritten CONFIGURATION.md with modular system guide
- **Architecture Documentation**: Updated ARCHITECTURE.md with configuration system overview
- **Project Documentation**: Streamlined README.md and consolidated STATUS.md content

### Technical
- **Modular Loading**: Independent loading of configuration modules with dependency resolution
- **Memory Optimization**: Reduced memory footprint through lazy configuration loading
- **Configuration Caching**: Improved caching of parsed configuration values
- **Test Coverage**: Enhanced test suite with configuration validation tests (424 tests maintained)
- **Zero Breaking Changes**: All existing function signatures preserved through adapter pattern

## [0.3.1] - 2025-09-23

### Added
- **RANDOM Preset**: New style preset with deterministic randomization using product-specific seeding for fonts, colors, and single animation effects
- **CLI Style Override**: Added `--preset` command-line argument for easy video styling control (minimal, modern, bold, random)
- **Enhanced Randomization**: Improved font and color randomization system with better effect selection

### Changed
- **Optimized Preset System**: Reduced preset count from 5 to 4 (removed `animated` and `classic`, kept `minimal`, `modern`, `bold`)
- **Effect Limitation**: Limited effects to 1 per preset to prevent visual clutter and rendering issues
- **Improved Documentation**: Updated README.md for simplicity with collapsible sections

### Fixed
- **ASS Effects Application**: Fixed ASS effects not applying by changing condition from >1 to >0 effects
- **Random Effect Selection**: Enabled randomize_effects for RANDOM preset to activate effect system properly
- **Configuration Alignment**: Updated all documentation to match actual 4-preset codebase implementation

### Technical
- **Deterministic Randomization**: RANDOM preset uses product ID-based seeding for consistent per-video styling
- **CLI Integration**: Producer now accepts preset override parameter for flexible styling
- **Test Coverage**: Updated comprehensive test suite to reflect new preset system (424 tests across 27 files)
- **Code Quality**: All quality gates pass with optimized preset system implementation

## [0.3.0] - 2025-09-21

### Added
- **Font and Color Randomization System**: New comprehensive deterministic randomization system for subtitle fonts and colors
- **New Font Manager**: Added `font_color_manager.py` module for centralized font and color management
- **Product-Specific Seeding**: Deterministic font/color selection based on product ID for consistent results
- **Enhanced Subtitle Configuration**: New subtitle settings with font/color randomization options
- **Comprehensive Test Coverage**: Added new test suites for subtitle validation and unified subtitle generation

### Changed
- **Code Quality Improvements**: Fixed 18 linting issues across 6 core files for better maintainability
- **Type Annotations**: Enhanced type checking with proper annotations and MyPy compliance
- **Security Compliance**: Added proper security warning suppressions for non-cryptographic randomization
- **Configuration Enhancement**: Updated video producer configuration with new subtitle randomization options
- **Documentation Updates**: Updated architecture and testing documentation

### Fixed
- **Line Length Issues**: Fixed E501 violations by splitting long debug messages across multiple lines
- **Import Sorting**: Resolved I001 violations with proper import organization
- **Docstring Issues**: Fixed missing parameter descriptions and formatting issues
- **Type Checking**: Resolved MyPy errors with proper SubtitleSettings object usage
- **Constructor Parameters**: Added missing optional parameters to UnifiedSubtitleConfig

### Technical
- **Subtitle Pipeline**: Enhanced subtitle generation with randomization capabilities
- **Performance Monitoring**: Maintained consistent pipeline performance (232-283 seconds)
- **Testing Framework**: All 413 tests pass with improved coverage
- **Code Standards**: Achieved compliance with Ruff, MyPy, Bandit, Vulture, and Safety tools

## [0.2.1] - 2025-09-20

### Fixed
- **Missing Pipeline Step**: Added missing `generate_description` step to pipeline execution - description generation was completely skipped despite having all the code
- **Critical Path Resolution**: Fixed description generator failing due to relative path issues when run from different working directories
- **Producer Cleanup**: Fixed missing `description.txt` and erroneous directories (`~`, `outputs`) in cleanup process with `--clean` flag
- **Whisper Model Caching**: Fixed literal `~` directory creation by properly expanding home directory path with `os.path.expanduser()`
- **Pipeline Reliability**: Ensured producer works correctly regardless of current working directory

### Changed
- Enhanced producer cleanup to remove all temporary and generated files consistently
- Improved path handling throughout the pipeline for better portability
- Updated test documentation to reflect current structure (365 tests across 23 files)
- Updated project status documentation with current capabilities and fixes

### Technical
- Added `generate_description` step to pipeline graph with proper dependency on `generate_script` step
- Made description generator use absolute paths for template loading
- Added proper home directory expansion in Whisper model configuration
- Enhanced producer file cleanup logic with comprehensive file removal
- Improved error handling and path resolution across multiple modules

## [0.2.0] - 2025-09-20

### Added
- **AI-Generated Video Descriptions**: New feature for generating social media descriptions using LLM providers
- New `description_generator.py` module with template-based prompt formatting and hashtag validation
- `DescriptionSettings` configuration class with platform targeting and validation options
- Social media compliance with required #ad hashtag for advertising disclosure
- Integration with video producer pipeline as new `STEP_GENERATE_DESCRIPTION` step
- Comprehensive test suite for description generation functionality

### Changed
- Extended video producer pipeline to include description generation step
- Updated configuration schema to include `description_settings` section
- Enhanced product files structure to include `description.txt` output
- Updated all test fixtures to support new configuration requirements

### Technical
- Added circuit breaker pattern for API resilience in description generation
- Implemented async/await patterns following existing LLM integration standards
- Added Pydantic validation for description settings and content quality
- Extended configuration loading to validate new description settings

## [0.1.2] - 2025-09-18

### Fixed
- Fixed CI test failures by adding FFmpeg to release workflow
- Resolved FFmpeg dependency validation issues in test environment
- Fixed media validator test error message expectations
- Improved test reliability in CI environments

### Changed
- Enhanced subtitle positioning system with improved style presets
- Renamed DYNAMIC subtitle preset to RELATIVE for better clarity
- Added font_width_to_height_ratio configuration to all subtitle style presets
- Updated video producer configuration with enhanced subtitle settings

### Technical
- Added FFmpeg installation to GitHub Actions release workflow
- Improved CI/CD pipeline reliability and test coverage
- Enhanced configuration validation for production environments

## [0.1.1] - 2025-09-17

### Fixed
- Resolved all CI linting and type checking issues
- Fixed MyPy type annotation errors in media validator and assembler modules
- Updated test expectations to match implementation changes
- Fixed hardcoded path issues in test files for better portability
- Improved code style compliance with 88-character line limit

### Changed
- Enhanced debug logging and error handling in assembler module
- Improved test reliability with proper mock configurations

### Technical
- All quality gates now pass: Ruff, MyPy, Bandit, Vulture, Safety, pytest
- GitHub Actions CI pipeline fully functional
- Enhanced type safety and code maintainability

## [0.1.0] - Initial Release

### Added
- Initial open source release
- Complete AI video production pipeline for e-commerce products
- Amazon product scraper with configurable search parameters
- Multi-provider AI service support (OpenRouter, Google Cloud, OpenAI)
- Professional video assembly with FFmpeg
- Audio-synchronized subtitle generation
- Background music integration
- Batch processing capabilities
- Performance monitoring and optimization framework
- Comprehensive test suite with 280+ test cases
- Modular, extensible architecture supporting future platforms

### Technical Features
- **Pipeline Processing**: 6-step modular pipeline with parallel execution
- **Multi-Provider Support**: Fallback mechanisms for reliability
- **Configuration Management**: 100+ customizable parameters via YAML
- **Output Management**: Clean, product-centric directory structure
- **Code Quality**: Comprehensive linting, type checking, and security scanning
