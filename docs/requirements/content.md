# Content requirements

Ids use the prefix `REQ-CNT`. The format and the statuses are described in [the requirements index](README.md).

## AI services

- **REQ-CNT-001** `shipped` The producer generates text with Gemini as the primary provider and falls back to OpenRouter when every Gemini model fails.
- **REQ-CNT-002** `shipped` When the producer falls back to OpenRouter, it discovers the free models and excludes blocklisted models, models below a minimum context length, models that do not output text and models that reason in their output by default.
- **REQ-CNT-003** `shipped` The config sets the LLM retry policy, the validation thresholds and the model blocklist.
- **REQ-CNT-004** `shipped` The producer gives each configured model a bounded number of attempts before it moves to the next model.
- **REQ-CNT-005** `shipped` If LLM calls fail repeatedly, a circuit breaker stops further calls for a configured cool-down.
- **REQ-CNT-006** `shipped` If a generated video description is longer than `description_validation.max_chars` (default 900), the producer rejects it as model reasoning and tries the next model.
- **REQ-CNT-128** `shipped` `llm_settings.thinking_budget` sets the Gemini reasoning budget for every text call except the script fact check, and the bundled value 0 turns reasoning off.
  - Why: the fact check is the one reasoning-shaped call, so aligning it with the global budget weakens it.
- **REQ-CNT-129** `shipped` Where `random_model_selection` is on, the producer tries the discovered free OpenRouter models in random order; off (the bundled value), it tries the configured models first, in order, then the other discovered ones.
- **REQ-CNT-162** `shipped` Script generation uses its own configured model, thinking budget and output limit, apart from the model the other text calls use, and the run state records which model wrote the script.

## Script templates

- **REQ-CNT-007** `shipped` The producer ships several script templates with distinct styles (curiosity hook, problem-solution, storytelling, comparison and others).
- **REQ-CNT-008** `shipped` Templates instruct calm, conversational delivery, with no high-energy, hype or clickbait phrasing.
- **REQ-CNT-142** `shipped` The product and topic narrator profiles instruct the LLM to target 30-40 seconds of speech at a normal pace, about 75-100 words.
- **REQ-CNT-163** `shipped` The narrator rules (`script_templates.narrator_rules` and its topic and commentary keys) take their spoken-length target (a seconds range and a words range) from `script_templates.target_length` per content type, overridable per video profile; the defaults render the profile text byte-identical to the shipped prompts.
- **REQ-CNT-171** `shipped` The rules every script of a kind follows (the spoken-length target, the phrases that read as machine-written, the no-invention rule) live in `script_templates.narrator_rules`, `narrator_rules_topic` and `narrator_rules_commentary`, appended after the kind's narrator profile, so an overlay that sets only a narrator profile keeps them; with the bundled config the assembled prompt is byte-identical to the shipped one. The product profile's no-ownership and no-invention instructions (REQ-CNT-156, REQ-CNT-157) stay in the profile, so an overlay product narrator carries them itself.
- **REQ-CNT-172** `shipped` Config loading logs a warning naming the kind when a kind's narrator profile and rules together carry no `{TARGET_SECONDS}` or `{TARGET_WORDS}` placeholder, or quote a whole example sentence or question a script could reuse (REQ-CNT-159), overlays included.
  - Why: the copied-example retry checks only quoted examples of three content words or more and skips questions, so a short quoted example in an overlay's narrator reaches the script unchecked.
- **REQ-CNT-009** `shipped` The producer selects a template per product deterministically, so a product gets the same template on every run.
- **REQ-CNT-010** `shipped` Where `script_templates.template_pool` lists templates, the producer selects only from them; an empty pool means every template.
- **REQ-CNT-011** `shipped` When `--script-template <name>` is passed, the producer uses that template for the run.
- **REQ-CNT-012** `shipped` The producer records the chosen template in `pipeline_state.json`.
- **REQ-CNT-013** `shipped` A topic render draws its template only from `script_templates.topic_templates`, and a product render never draws a topic template.
- **REQ-CNT-161** `shipped` Where `script_templates.topic_routing.enabled` is on, a topic whose title is a task (it starts "How to") draws its template only from `topic_routing.task_templates` (`topic_answer_first`), so the symptom-first and mistake-first templates are left to topics that are not tasks.
- **REQ-CNT-014** `shipped` A topic render uses the topic narrator profile (`script_templates.narrator_profile_topic`) and the topic call-to-action list.
- **REQ-CNT-166** `shipped` A topic marked commentary renders with `script_templates.commentary_templates`, `narrator_profile_commentary`, `cta_options_commentary` and `target_length.commentary` in place of the topic ones (an empty narrator or CTA list keeps the topic one), without the sourced step list and so without step cards or step screens, and with no disclosure overlay; a product never draws a commentary template, and a commentary topic with no commentary templates is refused.
  - Gap: the length target is asked for in the prompt and not checked; a measured render came in under the commentary range.
- **REQ-CNT-167** `shipped` A topic is marked commentary with `kind: commentary` in a topics file or the `topics:` block, or with `--topic-kind commentary` beside `--topic` on the producer or the global batch; `--topic-kind` without `--topic` is refused, and the record carries `topic_kind: commentary` in its `data.json`.
- **REQ-CNT-174** `shipped` Where `script_templates.commentary_devices.enabled` is on, the commentary script prompt asks for one concrete comparison that makes the main fact land and one contrast between the common assumption and the fact; off, the prompt is byte-identical.
- **REQ-CNT-175** `shipped` A topic marked `kind: correction` names the published record it corrects (`corrects:` in a topics file, `--corrects` beside `--topic`), renders with `script_templates.correction_templates`, the commentary narrator, length and identity, and CTAs that ask no question (`cta_options_correction`), and is refused before rendering when the record it names has no row in the publish history (neither queued nor published), in the producer and the global batch alike.
- **REQ-CNT-176** `shipped` The producer's reply mode (`--reply-to-comment` with the comment text, `--reply-record` naming the published record it was left on, and an optional author handle) renders a reply in the commentary identity with `script_templates.reply_templates` and `cta_options_reply`, opening on a drawn card that shows the comment (the handle only when `reply_card.show_author` is on) in place of the hook overlay, and moves it into the outputs root's `drafts/` folder once the video is finished, by a whole render or a `--step` run of the last step, where no publish, cleanup or validation scan reaches it; a record with no queued or published post is refused before anything renders.
- **REQ-CNT-015** `shipped` The producer does not shorten a topic title with the product-alias heuristic.

## Product script rules

- **REQ-CNT-016** `shipped` Every product template instructs the LLM to open with a conversational hook that carries the long-tail search keyword (product category, audience cue or pain point) within the first five seconds of speech.
- **REQ-CNT-017** `shipped` The product hook rule lists five hook patterns (regret or contrarian, POV, outcome-first, numbered teardown, comparison) and names the literal search-query shape as an anti-pattern.
- **REQ-CNT-018** `shipped` Every product template instructs the LLM to state a concrete fact, result or observation about the product in the first line, and names setup framings ("Today I'll show you", "In this video") as anti-patterns.
- **REQ-CNT-019** `shipped` Every product template instructs the LLM to end the script with one short closing question or claim right before the call to action.
- **REQ-CNT-020** `shipped` Personal and storytelling templates close on a two-option opinion question; analytical and comparison templates close on a debatable but defensible spec claim.
- **REQ-CNT-021** `shipped` Where the product description states a measurement that can be quoted verbatim with its unit as a whole word, analytical templates close on a claim about that measurement.
  - Why: the spec branch gives no worked closing line, because a worked example gets copied onto products it does not fit.
- **REQ-CNT-022** `shipped` Where the description states no such measurement, analytical templates close on a material, shape or use claim that carries no numbers.
- **REQ-CNT-023** `shipped` Every product template instructs the LLM to include one trade-off or limitation of the product, one sentence at most.
- **REQ-CNT-024** `shipped` Scripts name the product the way a person says it aloud and never speak model or SKU designations.
- **REQ-CNT-025** `shipped` The template offers the short product alias as a suggestion, and the script uses the plain category noun when the alias does not read as a spoken name.
- **REQ-CNT-157** `shipped` A product script never claims that the narrator owned, bought, received, used or tested the product, nor that other people talk about it; the first person speaks only for research and opinion.
- **REQ-CNT-158** `shipped` A product script speaks no price, and no template example or hook pattern models one.
- **REQ-CNT-159** `shipped` No script template or narrator profile quotes a whole example sentence a script could reuse; an example shows its shape with placeholders.
- **REQ-CNT-160** `shipped` A product script says in one sentence who the product suits or who should skip it, beside its one trade-off.

## Topic script rules

- **REQ-CNT-026** `shipped` Every topic template instructs the LLM to state the fix within the first three seconds.
- **REQ-CNT-027** `shipped` Every topic template instructs the LLM to speak the search phrase within the first five seconds.
- **REQ-CNT-028** `shipped` Every topic template asks for one instruction per sentence.
- **REQ-CNT-029** `shipped` Every topic template forbids inventing a product to recommend.
- **REQ-CNT-030** `shipped` A topic script gives a menu path or a URL only when it can state it exactly (the labels in order, or the address in full) for a platform it names; otherwise it gives an observable on the device or says that it differs by device.
- **REQ-CNT-031** `shipped` A topic script closes on the result rather than on a debatable spec claim.
- **REQ-CNT-032** `shipped` A topic script carries one honest limit, placed among the steps rather than after them.
  - Why: a limit read last becomes the final spoken line before the call to action and leaves the viewer unsure the fix worked.
- **REQ-CNT-146** `shipped` Where step lists are on, a topic script names the app or settings screen where the steps start, before the first step.
- **REQ-CNT-147** `shipped` Where a source names one, a topic script names the most common mistake at the step where it happens.

## Call to action and closing line

- **REQ-CNT-033** `shipped` Every script, product or topic, ends on exactly one configured call to action, verbatim, as its final sentence (`script_templates.cta_options` for products, `cta_options_topic` for topics).
- **REQ-CNT-034** `shipped` The producer chooses one call to action per record, reproducibly, and renders only that line into the template rules.
- **REQ-CNT-035** `shipped` If a script's last sentence is not a configured call to action, validation rejects the script and the producer retries.
- **REQ-CNT-036** `shipped` If every attempt misses the call to action, the producer ships the first otherwise complete script with the chosen line appended, or substituted for a last sentence that reads as a paraphrased call to action, and logs a warning.
- **REQ-CNT-037** `shipped` When `--cta <line>` (or `script_templates.fixed_cta`) names a configured option, every record closes on that line; a line that is not configured is ignored.
- **REQ-CNT-038** `shipped` The producer records the chosen call to action and any spoken sign-off in `pipeline_state.json`.
- **REQ-CNT-039** `shipped` The per-platform caption generator places the script's closing line in the caption body, before the hashtag block.
- **REQ-CNT-040** `shipped` When no script is available, the caption falls back to the platform's standard search-optimised content with no closing line.
- **REQ-CNT-041** `shipped` No configured call to action or closing-line example asks viewers to share, tag, vote, reply with a specific word or emoji, or follow for a promised payoff; closing questions ask for a choice or an experience.
- **REQ-CNT-148** `shipped` Every configured call to action uses an imperative verb and names an outcome or a destination.

## Script naturalism and signature

- **REQ-CNT-042** `shipped` When `script_templates.naturalism.intensity` is 0, the script prompt is unchanged.
- **REQ-CNT-043** `shipped` Where `script_templates.naturalism.intensity` is 1 or 2, scripts use contractions, spoken fillers and one emotional beat, and at 2 also one self-correction of wording.
- **REQ-CNT-044** `shipped` Where naturalism is on, filler never lands in the first sentence, inside a number, name or claim, or in or after the call to action, and uses words the captions carry rather than sounds speech recognition drops.
- **REQ-CNT-045** `shipped` Where the author signature is enabled, a script carries an opener of at most five words that starts the first sentence and runs into it with no comma, one transition where the script turns, and a sign-off right before the call to action; a tutorial written from a step list signs off after the recap of the path.
- **REQ-CNT-046** `shipped` Each signature element is drawn per render, reproducibly, from the render's own pools (`signature.topic` for a topic, `signature.product` for a product) below that arm's `use_rate`, so the signature recurs without appearing in every render. A sign-off pinned by a narrator identity is spoken on every render instead (REQ-CNT-169).
- **REQ-CNT-047** `shipped` Where a sign-off is spoken, the first comment and the platform captions quote the closing line, not the sign-off.
- **REQ-CNT-153** `shipped` Where a signature pool lists `opener_templates`, an opener is drawn only for a script written from one of those templates; the bundled topic pool lists the templates that open on the task (`topic_from_steps`, `topic_answer_first`), so a symptom-first or mistake-first script keeps its opening.
- **REQ-CNT-152** `shipped` While `script_templates.signature.enabled` is false, no signature line is drawn and the script prompt is unchanged, whatever the pools hold.
- **REQ-CNT-186** `shipped` Where a narrator identity sets `opening: claim_first`, the kind's narrator text, which the script prompt and the other prompts that carry the narrator read, asks for the take's claim, with one concrete number or name where the detail has one, as the first sentence, with no greeting or setup before it.
- **REQ-CNT-187** `shipped` Where a narrator identity lists `self_intro_patterns`, the script step treats a first sentence matching one as a failed soft check, checked after every other check and kept after the script lint in REQ-CNT-164's keep order; when only drafts missing their closing line remain, one whose opening matches no pattern is preferred; the shipped list is empty, and an entry that isn't a valid regex fails config loading.
- **REQ-CNT-188** `shipped` Where a narrator identity lists `running_bits`, the script prompt offers one bit's hint, the one used longest ago, only while `running_bit_cap` allows (`per_batch` uses since the producer or batch process started, `min_gap` products of the kind, by each product's latest render, since the last use), and the render-choices row stores the id of a bit whose `cues` the drafted script contains, checked before the fact check can revise it.
  - Why: a running bit builds recognition until it wears out; the cap keeps it occasional.

## Script options

- **REQ-CNT-212** `planned #957` Where `script_options.enabled` is on (default off), the script step returns, with a commentary script, three openings, two or three closing questions, a title of at most 50 characters and the beat whose frame is the cover.
- **REQ-CNT-213** `planned #957` Each opening states the point in its first sentence and opens on neither a date nor a backstory clause, and a closing question is an open question about the subject, never an instruction to comment; each option passes the script lint and the structure estimate, and one that fails is asked for again, then dropped.
- **REQ-CNT-214** `planned #957` The options are written to a file beside the script; when a run stopped after the script step is resumed, it voices the options marked in that file, and a run that goes straight through uses the first option that passed and the record names the others.

## Script checks

- **REQ-CNT-048** `shipped` If a generated script does not end with terminal punctuation, the producer treats it as truncated and retries.
- **REQ-CNT-049** `shipped` When a script is generated, the producer checks its falsifiable claims: a topic script with one grounded web search, a product script against the scraped title and description, prices excluded.
- **REQ-CNT-050** `shipped` When the check flags claims, the producer revises at most `script_fact_check.max_flags_to_revise` sentences (default 3) and refuses a revision whose length differs from the original by more than `script_fact_check.max_length_drift` (default 25%).
- **REQ-CNT-051** `shipped` If the fact check or the revision fails for any reason, the producer ships the original script.
- **REQ-CNT-151** `shipped` When every flagged claim's fix asks for its removal, the producer deletes those sentences without a rewrite, provided they are exactly the claims and no following sentence leans on them; otherwise the reviser repairs them, and a rewrite that repeats a removed claim's subject words is refused.
- **REQ-CNT-154** `shipped` The fact check refuses a revision that adds a sentence carrying fix wording a flagged claim's fix used ("instead of", "is located under", "is located in", "can be found under", "is found under") or that says a sentence twice where the original said it once; a fix that answers a claimed limit (a claim saying "limit" or "limited", or a number after "up to", "at most", "more than", "over", "fewer than", "less than" or "maximum of") with a universal ("regardless of", "no matter how", "no matter what", "any number of", "unlimited", "no limit") is carried out as a removal of the claim, and a revision that brings such a universal back, other than one another flag's fix uses, is refused.
- **REQ-CNT-155** `shipped` Where `llm_settings.script_validation.reject_copied_examples` is on, a generated script is retried when a sentence that is not a question, and not a configured call to action or one of its sentences, shares at least three, and at least three fifths, of the content words of a quoted example in its own prompt and some of those words appear nowhere in the product's title, description or keyword; when every attempt does so, the script ships without that sentence, and without a question just before it, if the rest passes validation.
- **REQ-CNT-177** `shipped` Where `llm_settings.script_validation.check_commentary_facts` is on, a commentary topic's script is retried when a sentence before its sign-off and call to action speaks a figure, in digits, in words or with an abbreviated scale ("$62B"), that the topic's title, detail or keywords don't carry, or when neither of its last two such sentences is a question; when every attempt speaks such a figure, the script ships without that sentence if the rest passes validation, and when every attempt lacks the question, one that passed every other check ships without it. A lone spoken count up to ten ("two things") is not a figure.
  - Why: the web fact check judges a figure plausible, so a rounded count in place of the detail's exact one passed it.
- **REQ-CNT-156** `shipped` The narrator profile asks for one concrete detail taken from the product description and forbids inventing a personal moment, a day, a trip or a test with the product, and no script template models such a moment as an example.
- **REQ-CNT-052** `shipped` Before TTS, the producer removes speaker labels, parenthetical stage directions, markdown (code-span backticks and link targets included), emojis and hashtags from the script, and unwraps square brackets, keeping the words inside; a generated script carrying bracketed text that neither the listing nor a step's UI path contains is retried, and ships only when every attempt carries some.
- **REQ-CNT-053** `shipped` Where script lint is enabled, the producer rejects a script that uses common machine-writing phrases, exceeds a sentence-length cap or exceeds a word count derived from the target duration, and retries; the script prompt states the sentence cap and, outside a tutorial, the word count.
- **REQ-CNT-164** `shipped` When any primary-model draft fails only a soft check (a borrowed prompt example, a placeholder, a missing closing question, the script lint or a self-introduction) and none passes, the script step tries no fallback model and keeps one such draft, in the order borrowed example, placeholder, missing question, lint, self-introduction; with no such draft, a failure still falls back.
- **REQ-CNT-054** `shipped` Where the hook rules are enabled, the hook headline and every platform caption lead with the search phrase: a topic's title, or a product's search keyword, which a product id or URL the product was scraped from is not.
- **REQ-CNT-055** `shipped` A report shows, per render, whether the search phrase appears in the first spoken sentence, the hook headline and the start of each platform caption; on a series episode, the opening line and the sentence after it count as the first spoken sentence, and each caption is measured after its series prefix.
- **REQ-CNT-189** `partial` Where `script_structure.<kind>.enabled` is on, the script prompt (only it) asks for the setup framed as the common belief when `setup: misconception` and for no recap when `no_recap` is true; after the script and its fact check, a labelling call to the script model names the turn and first-payoff sentences (a failed call records none and the step carries on), the producer estimates each one's start from the words before it at `wpm`, and logs a miss against `turn_by_sec` or `payoff_by_sec`.
  - Gap: a miss is logged only; retrying the draft on a miss (`on_miss: retry`) is not built.
- **REQ-CNT-190** `shipped` When a render with script-shape targets finishes, the producer measures the named turn and first-payoff starts and the length of the sign-off before the closing call to action from the voiceover's word timings and records them, with the estimate, the targets and each miss, in the render-choices row; when the script changed after it was labelled, the record is marked stale and nothing is measured.
- **REQ-CNT-191** `shipped` Where `script_structure.<kind>.variants` names alternatives, the producer draws one per product, the same on every run, applies its targets, and records its name as the `structure_variant` render-choices dimension that the variety report shows.
  - Why: no study tests a second-by-second shape for short video, so the targets are judged on the channel's own retention, variant against variant.
- **REQ-CNT-199** `shipped` Where `script_structure.<kind>.enabled` is on and `turn_by_sentence` is set (unset by default), the producer compares the position of the labelled turn sentence, counted from the opening line as 1, with that target, logs a turn that falls later as a miss, and records the position, the target and the miss in the render-choices row beside the seconds targets; a variant may set its own position, and the position is recorded with no target set.
  - Why: a seconds target moves with the speaking rate; the sentence position is what a script controls.
- **REQ-CNT-203** `shipped` A supplied script (REQ-VID-172) goes through the script lint and the fact check in report mode: the findings are logged and written beside the render and the text is never revised; where `script_fact_check.supplied_script_action` is `stop` (default `report`), an unsupported claim (REQ-CNT-205), or one the grounded check rules wrong, stops the run before the voice call, and an overstated claim is voiced with its proposed wording logged.
- **REQ-CNT-204** `shipped` Where a topic carries `sources` (REQ-VID-198), every number and date in the script is looked up in the sources' `values`, with spelled-out numbers read as numerals; one with no match is reported before voicing, and where `topic_sources.unsourced_numbers` is `stop` (default `report`) it stops the run.
- **REQ-CNT-205** `shipped` Where a topic carries `sources`, the fact check takes them as its evidence and marks each claim `supported`, `overstated` or `unsupported` with the source it used, proposing for an overstated claim the most cautious wording the source supports; a mark outside the three counts as `unsupported`.

## Voice profiles

- **REQ-CNT-056** `shipped` The producer synthesises speech with Gemini TTS or Google Cloud TTS.
- **REQ-CNT-057** `shipped` The config defines named voice profiles, each with style direction, voice preferences and text markup rules.
- **REQ-CNT-058** `shipped` A voice profile can direct tone, energy and pacing.
- **REQ-CNT-059** `shipped` The default voice profile delivers calm, confident speech rather than high energy.
- **REQ-CNT-060** `shipped` A voice profile can set speaking rate and pitch.
- **REQ-CNT-061** `shipped` Where a profile has markup rules, the producer inserts pause tags at sentence boundaries (periods, exclamation marks and question marks).
- **REQ-CNT-143** `shipped` Where `silence_removal_enabled` is on (the bundled default), the producer trims only the leading and trailing silence below `silence_threshold_db` (bundled -50 dB) from the voiceover before transcription, and `silence_min_duration_sec` defaults to 0, so no speech is cut at either end. A trim that fails keeps the untrimmed voiceover.
  - Why: the trim discards the audio inside that window, so a longer value cuts off a short final word.
- **REQ-CNT-062** `shipped` Where the selected voice profile has a `pause_plan`, the producer places no pause after the opening hook, longer pauses at paragraph breaks and before the closing line, and a reproducible per-product variation elsewhere.
- **REQ-CNT-063** `shipped` The config rejects a pause plan that uses a tag not measured as silent, so no tag text reaches the captions.
- **REQ-CNT-130** `shipped` A probe tool measures which inline TTS tags a voice honours silently: one TTS call and one WAV file per tag, and a printed table of the gap each tag adds and any tag text the transcript carries.
- **REQ-CNT-064** `shipped` The producer selects a voice profile per product deterministically, so a product gets the same voice on every run.
- **REQ-CNT-065** `shipped` The producer resolves the voice profile in this order: `--voice-profile`, a draw from `voice_profile_pool`, the pinned `default_voice_profile`, a draw from all profiles.
- **REQ-CNT-066** `shipped` Where `default_voice_profile` is set and `voice_profile_pool` is empty, every render uses the pinned profile.
- **REQ-CNT-168** `shipped` `narrator_identity` holds one identity per content kind (`product`, `topic` and `commentary`, a topic marked commentary), and each field it sets pins that choice for every render of the kind: `voice_profile` (the pinned default with an empty pool; `--voice-profile` still wins), `sting`, `music_files` (the beds, with no provider asked) or else `music_queries` (the providers' search queries), and `caption_template` (the pycaps template, with no pool); an unset field leaves the usual draw, and the bundled config sets none.
- **REQ-CNT-169** `shipped` A narrator identity's `signoff` is spoken on every render of its kind, whatever `signature.enabled` and `use_rate` say: the script prompt asks for it word for word, and the script step inserts it right before the closing call to action when the model leaves it out.
- **REQ-CNT-170** `shipped` Each render-choices row records the record's content kind and the dimensions its narrator identity pins, and the variety report marks a pinned dimension as pinned and leaves the rows that pin it out of that dimension's dominance alert.
- **REQ-CNT-173** `shipped` Where a narrator identity sets `virtual: true`, the kind's script prompt says the narrator never claims a physical act, and the script step, whatever the lint setting, rejects a first-person claim of one (buying, holding, trying, testing, unboxing, wearing, travelling): unboxing and wearing whatever the object, the other acts when their object is a pronoun or a count word ("I bought it", "I tried two"), travel with the product ("took it to"), and, with "I" as the subject, buying, holding, trying, testing or using a named object ("I bought this blender", "I tested the battery") unless the object is something read or used on a screen (a manual, a listing, an app): the script is retried, then shipped without the claiming sentence when every attempt makes one, never as a soft near miss (REQ-CNT-164); opinion and research in the first person ("I think", "I read", "I checked") pass, the fact check refuses a revision that adds such a claim, and a kind without the flag is unchanged.
- **REQ-CNT-067** `shipped` Where `voice_profile_pool` lists profiles, selection is restricted to them.
- **REQ-CNT-068** `shipped` When `--voice-profile <name>` names a configured profile, the render uses it; an unknown name logs a warning and selection continues down the order.
- **REQ-CNT-069** `shipped` The producer records the voice profile name and the selected voice per render.
- **REQ-CNT-070** `shipped` The producer tries the voice profile's own provider first, then each provider in `provider_order`, unless REQ-CNT-198 refuses the fallback.
- **REQ-CNT-198** `shipped` Where the voice profile is pinned (by `--voice-profile` or `default_voice_profile`, which a narrator identity sets) and `tts_config.pinned_voice_fallback` is off (the default), a render whose profile fails on its own provider, or whose provider key is missing, fails with an error naming the profile and the cause, and no other provider or voice is tried. A profile drawn from `voice_profile_pool` or from all profiles still falls back.
  - Why: a daily rate limit on the profile's model sent a pinned narrator's script to a fallback provider, which voiced it with a voice of the other gender, and nothing but the log said so.
- **REQ-CNT-071** `shipped` When a Gemini voice fails, the producer strips the inline markup tags before it sends the text to a fallback provider, so no tag is spoken.
- **REQ-CNT-179** `held` Where `tts_config.performed_delivery.enabled` is on, the script step writes a delivery plan beside the script: ordered segments of whole sentences, each with its verbatim text, a style written from those lines, at most one vocal event anchored to a word, and the gap after it.
  - On when: `tts_config.performed_delivery.enabled` is set after a listening A/B of one script, voiced with the plan and with the profile's single style, prefers the plan and its transcript diff shows no spoken direction.
  - Why: a style or a tag that doesn't fit its line sounds worse than none, so delivery is planned from the words.
- **REQ-CNT-180** `held` The producer rejects a delivery plan, before TTS, whose joined segment text differs from the script, whose segment splits a sentence, whose event falls outside its segment or uses a tag outside the measured allowlist, which carries more events than `performed_delivery.max_events` (bundled 4) or more than one per segment, or whose `style` quotes a phrase of the script; a rejected generated plan is retried once, then the render voices the script with the profile's single style, and a rejected hand-written or edited plan stops the render before TTS, naming the failed check.
  - On when: `tts_config.performed_delivery.enabled` is set, with REQ-CNT-179.
  - Why: an edited script with a stale plan would otherwise voice the old text.
- **REQ-CNT-181** `shipped` Where a voice profile sets `provider: gemini_api`, the producer voices a delivery plan through the Gemini API speech model, one request per segment carrying its style as a `speech_metadata` annotation and its event as an inline tag, and joins the segments with their planned gaps before the voice chain.
- **REQ-CNT-202** `held` Where `tts_config.gemini_api.backend` is `vertex`, a `gemini_api` profile voices each segment through Vertex AI `generateContent` at `vertex_location`, authorised by the service account whose key file `vertex_credentials_env_var` names, with the segment's style as `speech_metadata.style` and its tags in the text; no API key is collected. A missing or unusable key file fails the voice like a missing API key.
  - On when: one real render through Vertex AI matches a render through the API key in voice, tags and styles (design 0045), #935.
  - Why: the Cloud TTS API refuses the 3.8 speech models that replace its retiring Gemini models, and the API-key path shares a daily request quota.
- **REQ-CNT-182** `shipped` The tag probe measures the Gemini API speech model's angle-bracket tags and records, per tag, the gap it adds and any word the transcript carries; tags that change the delivery (a sound or a gap) and leave no tag text form the performed-tag allowlist.
- **REQ-CNT-183** `held` When a word in the transcript falls within a vocal event's window and matches a transcription the probe recorded for that tag, the producer drops it from the caption words; a word the script says is never left out: the captions keep at least as many copies of each word as the script. The window is the span of the event's segment and its gap in the voiced take, shifted by the trimmed leading silence; a matching word goes only when aligning the transcript to the script's words leaves it unmatched and the transcript holds more copies of it than the script. With two events near a repeated phrase, the alignment can keep the event's copy and drop the spoken one, so a kept word can sit at the event's time.
  - On when: `tts_config.performed_delivery.enabled` is set, with REQ-CNT-179.
  - Why: Whisper can hear a sigh as "ugh".
- **REQ-CNT-184** `shipped` The delivery plan's tags and styles reach only the requests sent to the Gemini API speech model; a fallback provider receives the script without them, and the script file, the captions and the metadata never carry them.
- **REQ-CNT-185** `held` Where `tts_config.send_style_prompt` is on and the profile's model accepts a prompt, the Cloud TTS request carries the profile's `style_prompt` in its `prompt` field and leaves the text unchanged, provided the prompt ends in a colon; a prompt that doesn't is not sent, and a warning says so.
  - On when: `tts_config.send_style_prompt` is set after a take with the prompt sent shows no spoken prompt in its transcript.
  - Why: on `gemini-2.5-flash-tts` a descriptive prompt ("Warm but grounded. Like a friend.") was read aloud in each of four probe takes, and an instruction ending in a colon ("Say the following calmly:") in none of three.
  - Why: the request sends the text alone, so a profile's style direction never reaches the voice.
- **REQ-CNT-196** `held` Where `performed_delivery.placement_rules` is on (bundled on), the plan prompt carries placement rules for vocal events, and the producer rejects a plan that places an event before or inside the first sentence, a laugh or sigh in a sentence that states a number, more than one laugh or more than two laughs and sighs, a breath inside a sentence or two breaths in a row, or an event after the last sentence (a generated plan has events at those two edges dropped first, REQ-CNT-201). Tags in `performed_delivery.forbidden_tags` (bundled `<cough>`, `<throat-clearing>`, `<gasp>`, `<sigh>`) are left out of the prompt and fail the plan; an unknown tag there is a config error.
  - On when: `tts_config.performed_delivery.enabled` is set, with REQ-CNT-179.
  - Why: in a listening test, generated plans put a cough mid-sentence and an event after the last line, and a hand plan put a laugh next to a number. Speech research places breaths at sentence boundaries, laughter at phrase ends after the speaker's own remark, and no pause before a punchline.
- **REQ-CNT-197** `held` Where `performed_delivery.word_check` is on (bundled on), the producer transcribes a performed take with Whisper, without the script as a prompt, and voices once more each segment whose words the voice replaced or dropped; a segment still changed after that is kept and logged with its changed words. The whole take is aligned with the whole script, so a word spoken across a segment edge counts for the segment whose text holds it. Added sounds, numerals for number words (a changed word before the first number or after the last in a span still counts; words between two numbers and a word dropped next to a number do not, #947), the same letters split differently, accents and apostrophes don't count as changes; a failed transcription skips the check, and a failed second voicing keeps the first take.
  - On when: `tts_config.performed_delivery.enabled` is set, with REQ-CNT-179.
  - Why: a segment that opens on a sigh changed a word in two of four voicings, and nothing caught it before the captions.
- **REQ-CNT-200** `held` The plan prompt shows only allowed tags: its JSON example uses an allowed tag (`<short pause>` when allowed, `null` when none is), and a placement rule for a single tag is left out while that tag is in `performed_delivery.forbidden_tags`. Where `performed_delivery.style_suffix` is set (bundled: a request for no coughs, sighs or other vocal noises), the Gemini API voice adds it after every segment's style, and after the profile style when no plan is used.
  - On when: `tts_config.performed_delivery.enabled` is set, with REQ-CNT-179.
  - Why: the prompt's example named `<sigh>`, so forbidding it invited a plan that failed validation; and the voice adds coughs and sighs no tag placed, which only the style can ask it not to.
- **REQ-CNT-201** `held` Where a `gemini_api` voice profile sets `base_style` (unset by default), the plan prompt names it as the narrator's register that every segment style stays within, and the voice puts it before every segment's style; without a plan the script is voiced in `base_style` in place of `style_prompt`. The prompt's JSON example places its event at the segment's end, and its rule on numbers names only the sounds that are allowed. With `placement_rules` on, a generated plan has its events after the last sentence and before or inside the first dropped before it is checked; a hand-written plan is checked as written.
  - On when: `tts_config.performed_delivery.enabled` is set, with REQ-CNT-179.
  - Why: each generated style is written for its own lines, so without a shared register the narrator drifts between segments; and generated plans broke the two edge rules more than any other, so a whole plan was retried or lost for a pause the voice can do without.
- **REQ-CNT-072** `shipped` Google Cloud voice choice falls back through ranked voice families (by default Chirp3, then Chirp, then Neural2, then any en-US voice).
- **REQ-CNT-131** `shipped` Where the Coqui TTS package is installed and `coqui` is listed in `tts_config.provider_order`, the producer can synthesise speech locally with Coqui TTS; the bundled order leaves it out.
- **REQ-CNT-073** `shipped` Where `audio_settings.voice_chain.enabled` is true, the producer treats the voiceover with filtering, gentle compression, de-essing and limiting before the mix, without changing its loudness target or its transcript.
- **REQ-CNT-074** `shipped` The producer records per render whether the voice chain was on, beside the voice name.
- **REQ-CNT-075** `shipped` Where TTS normalisation is enabled, numbers, units and model names the voice misreads are rewritten to speakable words in the text sent to TTS only.
  - Check: the bundled `units` and `lexicon` tables are empty, because `tools/tts_normalisation_probe.py` found nothing the pinned voice misreads, so the switch is on and rewrites nothing until an entry is added.
- **REQ-CNT-076** `shipped` Where TTS normalisation is enabled, the script file and state keep the written form, and the captions show what the voice said.

## Background music

- **REQ-CNT-077** `shipped` The music chain tries each provider configured in `audio_providers` in order and falls back to local stock files.
- **REQ-CNT-078** `shipped` The default chain is Jamendo, then Freesound, then local stock files.
- **REQ-CNT-079** `shipped` The producer requests tracks whose duration matches the voiceover length.
- **REQ-CNT-080** `shipped` Each music provider has its own circuit breaker.
- **REQ-CNT-081** `shipped` The producer records the chosen track's attribution: source, author, license URL and track id.
- **REQ-CNT-165** `shipped` The music chain accepts a provider's track only under a licence `audio_settings.allowed_music_licenses` lists; by default CC0, CC BY, CC BY-SA and the Free Art License, which allow commercial use and derivatives. A track whose licence can't be read is refused, a provider left with none moves the chain on (REQ-CNT-077), and local stock files are not filtered ([design 0028](../design/0028-music-licence-filter.md)).
- **REQ-CNT-082** `shipped` A candidate track is downloaded once within a bounded timeout, and a failed download moves to the next candidate rather than retrying the same URL.
- **REQ-CNT-083** `shipped` The music step has a total time budget below the pipeline's per-step warning threshold; when the budget is spent, the chain falls back to local stock files.
- **REQ-CNT-084** `shipped` Where a provider ranks by popularity or rating alone, the producer accepts a candidate only when the query's terms match the track's tags or title.
- **REQ-CNT-085** `shipped` A query term matches any word it begins ("chill" matches "chillout"), and a provider that drew its own query is judged against that query.
- **REQ-CNT-086** `shipped` If no candidate from a provider matches the mood, the chain moves to the next provider rather than accept a mismatch.
- **REQ-CNT-087** `shipped` The audio summary names the terms the chosen track matched.
- **REQ-CNT-207** `shipped` `audio_settings.music_library` names a folder whose manifest lists each track's file, mood, licence, attribution and optional gain; if a track's licence is not in `audio_settings.allowed_music_licenses` or its file is missing, the config is refused.
- **REQ-CNT-208** `shipped` Where a content kind's narrator identity names the library, the producer takes, within the chosen mood, the track whose last use in the render-choices log is oldest, and a track never used comes first.
- **REQ-CNT-209** `shipped` A library track's level is set from its measured loudness, so every bed sits the same distance under the voice; a gain in the manifest overrides the measurement.
- **REQ-CNT-210** `shipped` A library track's attribution and licence go to the run's music record and the audio summary as a provider track's do, and `--music-track` takes one library track for a run.
- **REQ-CNT-211** `shipped` Where `music_library.mood_from_script` is on (default off), a model picks the mood from the script out of the moods the manifest lists; an answer outside the list falls back to the kind's default mood.

## Jamendo

- **REQ-CNT-088** `shipped` The Jamendo provider authenticates with a client id only, without OAuth2.
- **REQ-CNT-089** `shipped` The Jamendo provider searches in `fuzzytags` mode by default (any tag matches), and `search_mode` can switch it to `tags` (all tags match) or `search` (free text).
- **REQ-CNT-090** `shipped` Jamendo searches request instrumental tracks within the duration window, ordered by the month's popularity.
- **REQ-CNT-091** `shipped` If Jamendo returns no tracks, the provider retries a bounded number of times with a fresh query each time, and reports no tracks only after a run of empty answers.
- **REQ-CNT-092** `shipped` Where `search_queries` lists queries, the Jamendo provider draws one at random for each search attempt.
- **REQ-CNT-093** `shipped` The Jamendo provider prefers the track's download URL and falls back to the stream URL when download is not allowed.

## Freesound

- **REQ-CNT-094** `shipped` The Freesound provider uses OAuth2 for full-quality downloads and falls back to API-key previews.
- **REQ-CNT-095** `shipped` The Freesound provider refreshes the access token `freesound_token_refresh_buffer_sec` (default 60 seconds) before it expires.
- **REQ-CNT-096** `shipped` When the Freesound provider refreshes its token, it writes the rotated refresh token to `.env` in place of the old one.
  - Why: the service invalidates the old refresh token on use.
- **REQ-CNT-097** `shipped` If a token refresh fails, the provider attempts it once per run, logs one warning with the fitting remedy (the OAuth2 setup tool for a rejected token, none for an unreachable endpoint) and uses previews for the rest of the run.
- **REQ-CNT-098** `shipped` A setup tool guides the manual Freesound authorize step and writes the refresh token to `.env`.
- **REQ-CNT-099** `shipped` The Freesound provider searches with a duration filter and falls back to a general search.

## Final mix

- **REQ-CNT-100** `shipped` The producer masters the final mix to a loudness target (default -14 LUFS) under a true-peak ceiling that keeps the delivered file below -1 dBTP (the bundled ceiling is -1.5 dBTP, since the AAC encode adds about 0.2 dB).
- **REQ-CNT-101** `shipped` Where `music_ducking_enabled` is true, the music level drops while narration plays and recovers in the gaps; it is off by default.
- **REQ-CNT-178** `held` Where `audio_settings.music_lift` is on, the music sits at `gap_volume_db` (bundled -10 dB) between voice lines and a voice-keyed duck set by its `duck_threshold` and `duck_ratio` lowers it while narration plays (about 10.7 dB at the bundled 0.05 and 6), in place of `music_volume_db` and the `music_ducking_*` depth; the duck keeps `music_ducking_attack_ms` and `music_ducking_release_ms`.
  - On when: `audio_settings.music_lift.enabled` is set after a listening A/B of one render prefers the lift to the fixed level; the first A/B kept the fixed level.
- **REQ-CNT-132** `shipped` The mix plays the voiceover at `voiceover_volume_db` and the music at `music_volume_db` (bundled +3 dB and -24 dB).
- **REQ-CNT-133** `shipped` The music fades in over `music_fade_in_duration` (bundled 2 s) and out over the last `music_fade_out_duration` (bundled 3 s) of the video, or within `peak_margin_sec` where the ending is `peak` or `loop`.
- **REQ-CNT-134** `shipped` Where the ending is `outro` (the default), the video runs `outro_duration_sec` (bundled 1 s) past the end of the voiceover, so the music fade ends after the last spoken word.
- **REQ-CNT-192** `shipped` Where a narrator identity sets a `motif`, the producer mixes the clip, cut to `max_sec` with a short fade, under the first spoken word and under the first word of the turn sentence the script-shape labels name (REQ-CNT-189), as `at` lists, at `volume_db`, before mastering, and records the times as `motif_at` in the render-choices row; a missing or stale turn label skips that placement and logs it; without word timings, which only the pycaps caption engine writes, and with a missing file, nothing is mixed.

## Captions and metadata

- **REQ-CNT-135** `shipped` The producer generates each render's social title, description and hashtags in one of two modes set by `description_settings.metadata_mode` or `--metadata-mode`: `unified` (the bundled value), one set for every platform, or `optimized`, one set per platform.
- **REQ-CNT-136** `shipped` In unified mode, the producer writes `metadata.json` with the listing title (for a product with `short_product_titles` on, the short title of REQ-PUB-008), an AI description with any hashtags removed, and hashtags derived from the title.
- **REQ-CNT-137** `shipped` In optimized mode, the producer writes `metadata_<platform>.json` for each platform enabled in `description_settings.platform_metadata` (`<platform>.enabled`), with an AI title, caption and hashtags within that platform's length and hashtag limits.
- **REQ-CNT-138** `shipped` If optimized mode produces metadata for no platform, or `platform_metadata.enabled` is false, the producer falls back to unified mode.
- **REQ-CNT-139** `shipped` In optimized mode, the producer also writes `UPLOAD_INSTRUCTIONS.txt` with each platform's metadata for manual upload; a failure to write it doesn't fail the step.
- **REQ-CNT-140** `shipped` When metadata from a previous run exists for the product, the producer reuses it instead of generating it again.
- **REQ-CNT-141** `shipped` Where `description_settings.enabled` is false, the producer skips metadata generation.
- **REQ-CNT-144** `shipped` In optimized metadata mode, a topic render's prompts ask for a YouTube title that front-loads the symptom, in the words a viewer would search, within its first 5-7 words, and for TikTok and Instagram captions that contain the search phrase.
- **REQ-CNT-145** `shipped` A topic render's description prompts ask for a description that leads with the symptom, and in optimized metadata mode the YouTube prompt asks for the symptom in the first sentence.
- **REQ-CNT-149** `shipped` Where `description_settings.short_product_titles` is on, a product video's title is built from its hook headline, so the two make the same promise.
- **REQ-CNT-150** `shipped` A product video's YouTube description carries no destination URL. With `youtube_profile_pointer` on, its call to action points at the profile link; with it off (bundled off), the description ends on no bio-link line (one that was nothing but the pointer becomes the YouTube title, when there is one) and no metadata or caption prompt, nor the default script prompt, asks for or shows a bio link.
- **REQ-CNT-206** `shipped` Where a topic carries `sources`, the description ends with a sources line built from each source's name and host, within each platform's length limit.

## Content pillars

- **REQ-CNT-102** `shipped` Pillars are named themes that group keywords and script templates; a keyword or a template can sit under more than one pillar.
- **REQ-CNT-103** `shipped` Pillars are the keys of `batch.keywords` in `config/scraper.yaml` and of the `script_templates` pillar maps (`pillars`, `pillar_preambles`, `pillar_audiences` and their `_topic` variants) in `config/ai_services.yaml`; the bundled config ships `value`, `novelty` and `utility`.
- **REQ-CNT-104** `shipped` Users can rename, add or remove pillars in config without code changes.
- **REQ-CNT-105** `shipped` Where `batch.keywords` is a map keyed by pillar, each scraped product carries its source keyword's pillar to the producer.
- **REQ-CNT-106** `shipped` `batch.keywords` also accepts a flat list, which attaches no pillar.
- **REQ-CNT-107** `shipped` If a keyword is listed under more than one pillar, config loading fails with an error naming the keyword and both pillars ([decision 0012](../decisions/0012-a-keyword-belongs-to-one-pillar.md)).
- **REQ-CNT-108** `shipped` A keyword passed on the command line carries its configured pillar, and a keyword not in the config carries none.
- **REQ-CNT-109** `shipped` A template can be listed under several pillars in `script_templates.pillars`.
- **REQ-CNT-110** `shipped` A render's pillar is `--pillar` when passed, else the pillar an earlier run recorded, else the product's keyword pillar.
- **REQ-CNT-111** `shipped` Where a product render has a pillar, the producer selects deterministically from that pillar's templates instead of the full pool.
- **REQ-CNT-112** `shipped` `--pillar <name>` narrows the product template pool, sets the prompt preamble and sets the audience hint for the run.
  - Why: a pillar shapes the script only; it does not filter which products a run includes, and nothing balances products across pillars.
- **REQ-CNT-113** `shipped` The producer and the batch both accept `--pillar`.
- **REQ-CNT-114** `shipped` The script prompt stacks, in order: the narrator profile (`script_templates.narrator_profile`), the pillar preamble when a pillar is set (`pillar_preambles`, or `pillar_preambles_topic` on a topic render), then the template with the product data.
- **REQ-CNT-115** `shipped` The platform caption generators (YouTube, TikTok, Instagram) receive the same narrator profile and pillar preamble as the script.
- **REQ-CNT-116** `shipped` When a pillar is set, the `{AUDIENCE}` placeholder takes `script_templates.pillar_audiences[pillar]` (or `pillar_audiences_topic[pillar]` on a topic render) instead of `target_audience`.
- **REQ-CNT-117** `shipped` If the pillar's audience entry is missing or empty, `{AUDIENCE}` falls back to `target_audience`.
- **REQ-CNT-118** `shipped` If `--pillar` names a pillar configured in none of the pillar maps, the run logs an info-level hint listing the configured pillars and continues with no template filter, preamble or audience override.
- **REQ-CNT-119** `shipped` Whenever the producer generates a script, it writes the full prompt to `outputs/<id>/temp/script_prompt.txt`.
- **REQ-CNT-120** `shipped` The producer records the render's pillar in `pipeline_state.json`, and a resumed run keeps it.
- **REQ-CNT-121** `shipped` Subtitle styling and the TTS voice are the same for every pillar.
- **REQ-CNT-122** `shipped` The bundled pillar preambles frame a `value` video around the deal, a `novelty` video around discovery and a `utility` video around the problem and its solution.
- **REQ-CNT-123** `shipped` The bundled audience hints target budget-conscious shoppers for `value`, curious early discoverers for `novelty` and practical problem-solvers for `utility`.

## Recurring series

- **REQ-CNT-193** `shipped` The config holds named series (empty in the shipped config), and a topic that marks `series`, `claim` and `verdict` is rejected when the series isn't configured or the verdict isn't one of its `verdicts`.
- **REQ-CNT-194** `shipped` A series render's script opens with the series' `opening_line` filled in word for word (inserted when the draft doesn't, and put back when the fact check drops or rewrites it), and its title and platform captions start with the series' `title_prefix`, then the episode number under `numbering: episode` (which requires a `queue_file`), then the search phrase of REQ-CNT-054; with `numbering: none` (the default) nothing is numbered.
  - Why: standalone episodes have to read cold; YouTube calls the any-order show type the most common.
- **REQ-CNT-195** `shipped` Where a series sets `queue_file`, under `numbering: episode` the producer fills a claim's empty `episode` when it loads the series topic, before the script and description steps, with one more than the highest in the file, writing it under a file lock; a successful series render sets the row to `rendered` with its `output_id`, unless the row is already `scheduled` or `live`; every other status is left to whoever edits the file, and a queue the producer can't read or write logs a warning without failing the render.

## Prompt hygiene

- **REQ-CNT-124** `shipped` The producer Unicode-normalises product titles and descriptions before they enter a prompt, folding mathematical-alphabet bold characters to plain ASCII.
- **REQ-CNT-125** `shipped` The producer replaces em dashes in the description with commas and en dashes with hyphens before prompting.
- **REQ-CNT-126** `shipped` Templates receive both the full product title (`{FULL_PRODUCT_NAME}`) and a short alias of a few words taken from the listing title (`{SHORT_PRODUCT_NAME}`).
- **REQ-CNT-127** `shipped` The narrator profile instructs the LLM to paraphrase a feature in its own words when the description carries a banned phrase or marketing fluff, rather than quote it.
