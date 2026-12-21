# 0046. Authored topics: supplied scripts, beat plans and sources

- **Status:** Accepted
- **Issue:** #960
- **Requirements:** REQ-VID-172 to REQ-VID-183, REQ-VID-198, REQ-CNT-203 to REQ-CNT-206, REQ-CNT-212 to REQ-CNT-214, REQ-PUB-210

## Context

A topic entry gives a title, a description and search terms. The producer writes the script, asks a model for search phrases, and orders the stock visuals by the profile's strategy, splitting the time between them. Three things have no way in:

- **A reviewed script.** The only route is to run the script step, replace `temp/script.txt` by hand and resume. The resumed run skips the script step, so the replaced text is never fact checked, and nothing records that it was supplied.
- **A picture tied to a sentence.** No visual is pinned to the words it shows, so a number can be on screen seconds before the voice says it, and one chosen clip, a local file or a drawn frame can't be put under one line.
- **Sources.** A topic's checked facts sit in its description as free text. Nothing ties a number in the script to the source that gives it.

A video that needs any of these is assembled by hand outside the producer. This design covers #948 (supplied scripts), #949 (beat plans), #950 (model-written plans and clip picks), #953 (sources) and #957 (script options); #960 tracks the set with designs 0047 to 0050.

## Goals

- A topic can carry its script, its beat plan and its sources, and the producer renders from them.
- Every step a rule can decide is code: parsing, validation, timing, fallbacks, storage.
- Every step that needs judgement goes to a model under one contract (below), behind its own switch.
- A topic that carries none of the new keys renders exactly as before.

## Non-goals

- A timeline editor, or beats timed in seconds by hand. A beat is tied to words, and the word timings place it.
- Transitions, zooms or effects per beat.
- Product videos. The keys are read on topic entries only.
- Chart drawing (design 0047) and the checks on the finished file (design 0049).

## Design

### The model-decision contract

Every model call this design adds follows the same five rules, so a model's answer can't put anything on screen that code has not checked:

1. The answer is JSON, parsed into a Pydantic model. Free text is refused.
2. Code checks the answer against something it can read: the script, the data file, the candidate list or a fixed list of labels.
3. A refused answer is asked for again, with the refusal reason in the prompt, a set number of times.
4. After the last attempt a stated fallback applies. A fallback never fails the render unless the requirement says so.
5. The decision, its inputs, the attempts and the fallback taken are stored with the render (`temp/model_decisions.json`), and each decision has its own model key under `llm_settings` and its own switch.

| Decision | Switch | Checked against | Fallback |
|---|---|---|---|
| Fact check of a supplied script (report only) | `script_fact_check.enabled` | the claim list and the topic's sources | the claim counts as `unsupported` |
| Beat plan from the script | `visual_plan.enabled` | the script's words (REQ-VID-176) | the profile's strategy order |
| Clip pick from frames | `visual_plan.pick_by_frames` | the candidate ids | next query, then a text card |
| Chart spec from a data file (design 0047) | `charts.propose_spec` | the file's columns and rows | `bars` over the first numeric column |
| Script options | `script_options.enabled` | script lint, structure estimate | the option is dropped |

### Supplied scripts (#948)

`TopicSpec` gains `script` (inline text) and `script_file` (a path, relative to the topics file). The producer CLI gains `--script-file`, valid only beside `--topic`. Setting both keys, a missing file or an empty text is refused when the topic is parsed, before any model or voice call.

The script step writes the supplied text to `temp/script.txt` and calls no script model. The lint runs and reports; no finding triggers a rewrite. The fact check runs in report mode: it writes its claim list to `temp/script_fact_check.json` and revises nothing. `script_fact_check.supplied_script_action` is `report` (default) or `stop`; `stop` ends the run before the voice call when a claim is unsupported. The pipeline state records `script_source: supplied`, and the delivery plan, captions, hook headline and description read the same file they read today.

### Beat plans (#949)

A topic's `beats` list is the plan:

```yaml
beats:
  - at: "Three years ago"
    stock: "empty office at night"
  - at: "fell by half"
    chart: {data: counts.csv, x: year, y: questions, form: bars}
  - at: "So what happened"
    card: "What changed?"
  - at: "the same week"
    file: media/release-note.png
```

`at` is a run of words copied from the script. Matching uses the alignment the performed-voice word check uses (REQ-CNT-197): case, punctuation, accents and apostrophes are folded, and a numeral in the transcript matches the number words it stands for, so a beat that starts on "Three years ago" is found where the transcript writes "3 years ago".

**Validation, before any media is fetched.** Every `at` occurs in the script; the beats are in script order; the first beat starts at the first word; each beat has exactly one source; a `file` exists. A plan that fails is refused with the beat's index and the reason. The checks are one pure function, used for supplied and model-written plans alike.

**Timing, after transcription.** Each beat starts at the first word of its `at` in the Whisper word timings and holds until the next beat starts; the last beat holds to the end. A beat whose words are not found in the timings shares the time between its neighbours, and the record names it. A beat shorter than the minimum segment length is merged into the one before it. The result replaces the strategy's timeline: the assembler receives one visual per beat with a start and a length, through the same input list it takes today.

**Storage.** `temp/beat_plan.json` holds the plan as given and as resolved: start, length, source and the media file per beat.

### Model-written plans and clip picks (#950)

With `visual_plan.enabled` on and no `beats` on the topic, a model returns a plan after the script step: one beat per sentence or clause, each with `at`, a source type (`stock` or `card`) and a search phrase that names the meaning of the line, not its nouns. Code runs the validation above, plus one rule for model plans: a beat that shows a number or a name starts no earlier than the word that says it. A refused plan is asked for again up to `visual_plan.attempts` (default 2) times; after that the render uses the strategy order and records why.

With `visual_plan.pick_by_frames` on, each stock beat's candidates (up to `visual_plan.candidates`, default 4) are sampled at three frames each: start, middle and end. A vision model scores each candidate against the beat's line and returns one candidate id or none. An id outside the list counts as none. A beat with no accepted candidate takes its next query, then a text card of its line. A clip the reuse guard has seen in a recent render is dropped before the model sees it.

### Sources (#953)

`TopicSpec` gains `sources`: a list of `name`, `url` and optional `values`, the exact figures, dates and quotes taken from the source.

- **Code.** Every number and date in the script is looked up in the union of `values`, with spelled-out numbers read as numerals. One with no match is reported before voicing; `topic_sources.unsourced_numbers` is `report` (default) or `stop`. The description ends with a sources line built from each source's name and host, trimmed to each platform's length limit.
- **Model.** The fact check receives the sources as its evidence and marks each claim `supported`, `overstated` or `unsupported`, with the source it used. For an overstated claim it proposes the most cautious wording the source supports. A mark outside the three counts as `unsupported`. On a supplied script the proposal is reported, never applied.

### Script options (#957)

With `script_options.enabled` on, the script step returns, for a commentary topic, the script with three openings, two or three closing questions, a title of at most 50 characters and the beat whose frame is the cover. Each opening states the point in its first sentence and opens on neither a date nor a backstory clause; a closing question is an open question about the subject, never an instruction to comment.

Code runs each option through the script lint and the structure estimate; one that fails is asked for again, then dropped. The options are written to `temp/script_options.json`. A run stopped after the script step (`--step generate_script`, the script-review procedure) leaves the options for the reviewer to mark, and the resumed run voices the options marked. A run that goes straight through uses the first option that passed, and the record names the others. The chosen title and cover beat are written to the metadata, where the publisher reads the post's title and cover frame.

### Tests

- Parsing: both script keys set, a missing file, an unknown beat source, two sources on one beat.
- Validation: each refusal names its beat; a model plan and a supplied plan go through the same function.
- Timing: a five-beat plan against fixed word timings starts each beat within one word of its `at`; a missing phrase shares its neighbours' time; a short beat merges.
- Contract: a refused model answer is retried the configured number of times, then the fallback applies and the decision file records it.
- A topic with none of the keys produces the same assembler input as before.

## Alternatives considered

- **Beats timed in seconds.** Simple to assemble, but the times change with every voice take. Words don't.
- **Let the model return the timeline.** The model would place visuals without the word timings and could name words the script lacks. The plan is tied to words, and code times it.
- **Replace `temp/script.txt` by hand.** It works today and is the route this replaces: the replaced text is never fact checked, and nothing records that the script was supplied.
- **Free-text sources in the description.** They reach the fact check as context but can't be compared with the script's numbers by code.

## Rollout

`script`, `script_file`, `beats` and `sources` are inputs: a topic without them is untouched, so they need no switch. `visual_plan.enabled`, `visual_plan.pick_by_frames` and `script_options.enabled` ship off. Turn each on after a sample of renders with it on is read against renders with it off, and the sample is recorded here.

Order: #948, then #949, then #953, then #950 and #957, which need #949.

Remove the switch when: the switches stay as lasting options. A model-written plan costs model calls per render, and an installation can prefer the strategy order.

## Open questions

- Whether a `stock` beat can name a provider and an id as well as a phrase, and how a removed clip is handled.
- How a resumed run applies the marked script options: which step rebuilds the script from the marks, what it voices when nothing is marked, and whether a hand edit of `script.txt` or a mark wins.
- The default for `visual_plan.candidates`: four candidates at three frames is twelve images per beat.

<!-- When the feature is built, append an "As built" section: what differs from the design, and the measurements taken. -->

## As built

### Beat plans (#949)

- `beats` needs a supplied script: a model-written script has no words to copy before it exists, and #950 covers plans written after it. The checks run when the topic is read and again before the visuals step fetches anything (`src/video/beat_plan.py`, `check_beats`).
- No numeral is spelled out. The script and the transcript are aligned once over the whole take, and a replaced span maps its first script word to the start of the transcript words that replaced it, so "Three years ago" heard as "3 years ago" still starts on its word.
- `chart` draws a CSV file (design 0047). `stock` takes a search phrase only; a provider id stays an open question.
- A stock beat takes one clip for its phrase, else one photo, else a card of its `at` words, and the record marks that beat `fallback: card`. A clip one beat took counts as used for the reuse guard, so a later beat with another phrase prefers a different clip; a repeated phrase repeats its shot.
- Each fade into a beat begins on the beat's first word: every segment but the last runs one transition longer than its beat, and the total length is unchanged. A clip shorter than its beat loops, and every planned clip runs at the render's frame rate so it can fade into a still. Beat snapping and the listing-clip lead don't apply to a planned timeline.
- The minimum beat is the larger of `min_visual_segment_duration_sec` and the transition, so two fades never overlap. A beat heard no later than the beat before counts as unheard, and with no word timings (a caption engine that writes none) every beat after the first shares the render evenly.
- Measured on a five-beat verification render (three stock clips, a card and a 2 s local clip in a 3.3 s beat): every beat started on the first word of its `at` in the transcript, no beat was unheard or merged, and the local clip looped.
- `temp/beat_plan.json` holds `plan` (the beats as given) and one row per beat: its number, `at`, source, script word index, `media`, `fallback`, and after assembly `start`, `length`, `matched` and `merged_into`. The render's assembly choices carry `beat_plan`: the beat count, whether word timings were found, and the unheard and merged beat numbers. The gathered-visuals record holds only the stock items, and the assembly reads the plan's own record.

### Model-written plans (#950)

- Built: the plan, its checks, the fallback and the record (REQ-VID-180, 181, the plan half of 183). The clip pick from frames (REQ-VID-182) is still to build.
- The plan is asked for in the visuals step, which on a profile that draws visuals from the script runs after the script step. A profile that gathers before the script has no script to plan from yet, and the record says so before the render takes its strategy order.
- The decision record is `temp/model_decisions.json`, one key per decision (`visual_plan`): the script's digest, the model, each attempt's answer and refusal, the plan and the fallback. The accepted plan is the render's plan only for the script it was written from: the visuals step asks again for a rewritten script, and assembly refuses to run over a plan's visuals when the script changed after them (a resume skips the visuals step), naming `gather_visuals`. Assembly and the render checks read the plan as they read a topic's `beats`.
- A model plan may use `stock` and `card` only; `file` and `chart` are the author's.
- **Only cards are held to the shown-term rule**, since a stock phrase is a search and is never drawn. Numbers are matched by value ("12%" is said by "twelve percent"). A name is judged from the script, not the card's capitals, because cards are often in title case: a card word the script writes capitalised and never in lower case, other than a function word and "I". A name the script never says can't be told from an ordinary title-case word, so only numbers are refused for never being said.
- **A shown number or name may be in the beat's own `at`.** The first build required the beat to start strictly after the word, and the live model's first answer, a card of "1,200 kilos" on the beat "to 1,200 kilos", was refused for coming in one word early. The rule now holds the term to the beat's `at` or earlier words; a term the script never says is still refused, which caught the next answer's "Tomatoes down 50%" for "fell by half".
- Measured on a stock render of a five-sentence commentary topic: with the rule as first built, both attempts were refused and the render fell back to the strategy order and finished; with the rule as built and the prompt naming it, the first answer passed with 11 beats (8 stock, 3 cards), and the render finished. Its eight stock clips, mostly 4K, ran four normalization transcodes at once and passed the 6 GB render cap until transcodes were limited to two (`async_transcode_max_concurrent`); the render then peaked at 4.48 GB.

### Sources (#953)

- The setting is `topic_sources.unsourced_numbers`, not `topics.`: `topics` in the pipeline config is the topic list itself.
- Numbers match by value. A numeral may carry thousands separators, a decimal part, a scale word ("1.5 million"), a scale letter (`k`, `M`, `B`: "$1.2B"; a lowercase `m` or `b` is a unit), a percent sign or an ordinal suffix. A run of number words is read as one value ("two hundred and fifty thousand") and ends at punctuation, at an "and" that doesn't follow "hundred" or a scale word ("five and ten" is two numbers), and at a word that can't extend it ("nineteen eighty-four" is two). A lone "one" is not a figure, and a number inside a word (an id such as `B0TEST1`) is none. Not read: fractions in words ("two and a half million" reads as two), plurals ("hundreds of thousands"), and a scale word after "a" or with nothing before it ("a million", #972).
- The check runs at the end of the script step on every path, a loaded `script.txt` included, so a run it stopped stops again until the script or the sources change.
- The fact check grades a topic with sources against them in one ungrounded call answered as JSON (`src/ai/prompts/script_sources_check.md`); the evidence is each source's name, URL and values, so a claim the values don't give is `unsupported` even when the page behind the URL says it. `script_fact_check.use_sources` (on) switches it; off, the topic gets the grounded check. Code holds each mark to the labels, the listed names and the script: a supported or overstated mark naming no listed source counts as `unsupported`, and a claim that quotes no sentence of the script is dropped. A refused answer is not asked for again (contract rule 3): an answer that isn't the JSON shape grades nothing and the script is voiced. A bare JSON list is read as the claims.
- The call sets `script_fact_check.sources_thinking_level` (`low`): at the model's default level a four-claim script took 169 s and 25k thinking tokens, past the 45 s timeout; at `low`, 3-15 s. Marks on a borderline claim vary between runs at `low`: "Three weeks ago the garden was dry" against a value of "3 weeks without rain" was marked supported, overstated and unsupported across five runs, while clear cases (a matching figure, a cause where the source gives a coincidence, a claim no source covers) kept their marks.
- On a written script, too, the sources arm revises nothing: its flags are logged and recorded with each overstated claim's wording. Two builds applied them and were cut: removing unsupported claims on a verification render took out the script's own reasoning, which no source covers, and rewriting only overstated claims, told apart from removals by the fix text, still deleted a sentence whose fix read "Remove this claim." Applying the wording is #974. On a supplied script, `stop` ends the run on an unsupported claim only; an overstated one is voiced and its wording logged. Every graded claim, supported ones included, is in `script_fact_check.json` with its mark and source, and the render record keeps that file.
- `sources` is stored in the render's `data.json`, which the render record keeps. The description step writes `sources_line` into each metadata file (`Sources: Name (host), ...`, a name that is its host named once) and removes it when the topic has none or `description_settings.sources_line` is off; the publisher sends it on its own line after the description and before a music credit, outside the length clamp.
