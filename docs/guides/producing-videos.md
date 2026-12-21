# Producing videos

How to turn a scraped product, or a topic, into a finished video with a voiceover, captions and background music. Every flag is listed in [the video producer reference](../reference/video-producer.md); how the steps fit together is in [The video pipeline](../explanation/video-pipeline.md).

Before you start, finish [Installation](installation.md) and scrape at least one product (see [Batch processing](batch-processing.md#scraper-batch-mode)). A render holds 2-2.5 GB of memory for several minutes; on a machine you are also working on, run it through `make produce-lowpri ARGS="..."` (see [Low-priority batch mode](batch-processing.md#low-priority-batch-mode)).

## Render one product

1. Pick a profile from [the bundled profiles](../reference/video-producer.md#bundled-profiles).
2. Run the producer on the product's `data.json`:

   ```bash
   poetry run python -m src.video.producer outputs/B0ASIN123/data.json slideshow_images1 --debug
   ```

3. Find the video under `outputs/B0ASIN123/`. The log is `outputs/logs/producer-<date>.log`.

To render ASS captions with the FFmpeg engine instead of the bundled pycaps engine:

```bash
poetry run python -m src.video.producer outputs/B0ASIN123/data.json slideshow_images1 \
  --subtitle-engine ffmpeg --subtitle-format ass --preset animated --debug
```

To render plain SRT captions, pass `--subtitle-format srt` with `--subtitle-engine ffmpeg`.

## Render a topic

A topic render works from a subject rather than a listing, with a profile that sources every visual from stock. Output lands in `outputs/topic-<slug>-<digest>/`.

1. Render one topic:

   ```bash
   poetry run python -m src.video.producer slideshow_stock \
     --topic "Why your wifi keeps dropping" \
     --topic-description "Router placement, channel congestion, 2.4 vs 5GHz." \
     --topic-keywords "wifi router, home network"
   ```

2. To render several, write them to a YAML file:

   ```yaml
   # topics.yaml
   - title: "Why your wifi keeps dropping"
     description: "Router placement, channel congestion, 2.4 vs 5GHz."
     keywords: ["wifi router", "home network"]
   - title: "Laptop fan always loud"
     description: "Dust, thermal paste, background CPU load."
   ```

3. Render the file:

   ```bash
   poetry run python -m src.video.producer slideshow_stock --topics-file topics.yaml
   ```

4. Optional: render a topic as a commentary take, an opinion with a closing question and no steps, with `--topic-kind commentary` beside `--topic`, or `kind: commentary` on an entry in the file. It draws `script_templates.commentary_templates` and the commentary narrator, CTAs and length, and builds no step list, step cards or step screens.

5. Optional: correct a published video with `--topic-kind correction --corrects <record id>` beside `--topic`, or `kind: correction` and `corrects:` on an entry. The description carries the right fact and its source. The video says what the earlier one got wrong, gives the right fact and what changes, in the commentary voice and with no closing question, and its first comment links the original post. A record with no queued or published post is refused before anything renders.

6. Optional: voice a script you wrote or reviewed, word for word, with `--script-file script.txt` beside `--topic`, or `script:` (inline) or `script_file:` (a path relative to the topics file) on an entry. No script model is called and no sign-off or opening is added. The lint and the fact check still run and report what they find in the log and `temp/script_fact_check.json`; set `llm_settings.script_fact_check.supplied_script_action: stop` to end the run on an unsupported claim instead. A topic with `sources` has each claim graded against them as supported, overstated or unsupported; an overstated claim is voiced, and the log gives the wording its source supports. A run whose `temp/script.txt` already exists voices that file and logs a warning when it differs from the supplied text.

   With a supplied script, an entry can also say what is on screen for each part of it with `beats`. Each beat starts at `at`, words copied from the script, and shows one `stock` search, `file` (a video or image, relative to the topics file), `card` (a line of text) or `chart` (drawn from a CSV file):

   ```yaml
   beats:
     - at: "Three weeks ago"
       stock: "dry garden at noon"
     - at: "So what happened"
       card: "What changed?"
     - at: "the same week"
       file: media/rain-chart.png
     - at: "fell to 300"
       chart:
         data: harvest.csv     # relative to the topics file
         x: year
         y: kilos
         form: bars            # bars, line or count
         title: "Harvest per year"
         highlight: ["2021"]
         cover: true           # this chart's last frame is the cover
   ```

   A chart draws every row of its file, up to `charts.max_points`, with each value written on its bar or point; a `count` counts one row up from zero, its `highlight` or the last row. Values come in left to right, and one the script names under the beat is on screen before the word that says it ends; the rest are in by two thirds of the beat. Numbers are matched by value, so "90" names a row of 90, while "90 thousand" is 90000 and names none. A missing file or column, a `y` value that isn't a number, an unknown `highlight` row or too many rows refuses the plan before anything is fetched, and a number under the beat the file lacks is reported, or stops the run, by `topic_sources.unsourced_numbers`.

   Without `beats`, a topic can have its plan written by a model: turn on `llm_settings.visual_plan.enabled`. The plan is checked like one you wrote, and one that fails twice leaves the render on its usual stock search; `temp/model_decisions.json` records each attempt.

   The first beat starts at the script's first word, and the beats follow the script's order; a plan that breaks either rule, names words the script lacks or a missing file is refused before anything is fetched. Each beat starts on its words in the voiceover and holds until the next; `temp/beat_plan.json` records each beat's media, start and length. A resume keeps the visuals it gathered, so render an edited plan with `--clean`.

   Any topic can list its `sources`, with the exact figures, dates and quotes taken from each:

   ```yaml
   sources:
     - name: "Garden Survey"
       url: "https://example.org/survey"
       values: ["3 weeks", "40%"]
   ```

   Every number in the script, spelled-out ones included (fractions in words aside), is looked up in the `values` before voicing; one no source gives is logged, or ends the run with `topic_sources.unsourced_numbers: stop`. The description ends with a line naming each source and its host.

7. Optional: answer a viewer's comment with a reply video. List a published record's comments with the publisher's `comments` command, then pass the comment's text with `--reply-to-comment` and the record with `--reply-record`. The reply answers in its first sentence with a reason from the earlier video, in the commentary voice, and opens on a card showing the comment. It lands in `outputs/drafts/<id>/`; watch it, then move the folder into `outputs/` to publish it with the usual commands.

A topic render draws from its own template pool, written to answer a question rather than pitch a product, and uses a narrator profile whose calls to action offer nothing to buy. Length follows the script, so a short description yields a short video. For a long list, `make topics-batch` runs each step in its own process; see [Rendering a batch of topics](batch-processing.md#rendering-a-batch-of-topics).

## Render every scraped product

Pass `--batch` with either a fixed profile or a per-product random one:

```bash
# Fixed profile for all products
poetry run python -m src.video.producer --batch --batch-profile slideshow_images1 --debug

# Random profile per product (deterministic by product id)
poetry run python -m src.video.producer --batch --random-profile --debug

# Random from a specific pool
poetry run python -m src.video.producer --batch --random-profile \
  --profile-pool slideshow_images1 product_video_sequential product_video_mixed --debug

# JSON summary for automation
poetry run python -m src.video.producer --batch --batch-profile slideshow_images1 --output-format json
```

Profile pools, the summary and the global pipeline are in [Producer batch mode](batch-processing.md#producer-batch-mode).

## Choose how the video looks

The profile sets the media, layout, assembly mode and caption style. To change the look, pick another profile:

```bash
# Play every product video in sequence instead of a slideshow
poetry run python -m src.video.producer data.json product_video_sequential
```

To change one thing for a single run, pass the flag; a CLI flag wins over the profile, and the profile wins over the global YAML:

```bash
poetry run python -m src.video.producer data.json slideshow_images1 \
  --voice-profile calm_confident --pillar utility --subtitle-anchor bottom
```

To change a profile for good, edit its block under `video_profiles` in `config/video_production.yaml`. Put caption keys in the nested `subtitle_settings` block; the [profile keys](../reference/video-producer.md#profile-keys) table lists the rest.

## Use your own music

A folder of cleared tracks can replace the music providers for a content kind:

1. Put the tracks in a folder, and beside them a `library.yaml`:

   ```yaml
   default_mood: calm
   tracks:
     - file: slow-piano.mp3
       mood: calm
       license: by
       attribution: "Slow Piano by A. Maker"
       license_url: https://creativecommons.org/licenses/by/4.0/
   ```

2. Set `audio_settings.music_library.path` to the folder, and `music_library: true` (with an optional `music_mood`) on the kind's `narrator_identity`.
3. Render as usual. Each render of the kind takes the track in its mood used longest ago, at the library's shared loudness.

The config refuses a missing file or a licence outside `allowed_music_licenses` when it loads. To pick one track for a run, pass `--music-track slow-piano`. The keys are in [the configuration reference](../reference/configuration.md#4-audio-settings).

## Run one step

Use `--step` to iterate on one part of a render, such as the voice or the music, without re-running what comes before it:

```bash
# Redo the captions
poetry run python -m src.video.producer data.json profile --step generate_subtitles --debug

# Debug a failing assembly
poetry run python -m src.video.producer data.json profile --step assemble_video --debug
```

Before you run a step, note the following; [What a partial run keeps](../explanation/video-pipeline.md#what-a-partial-run-keeps) explains why.

- Re-running a step drops the later steps that read its output, so `--step generate_script` discards the voiceover you already have.
- To iterate on pycaps caption styling, re-run `--step assemble_video` first; `burn_pycaps_subtitles` does not burn over its own output.
- On `slideshow_stock`, `generate_script` runs before `gather_visuals`, so `--step gather_visuals` needs a completed `generate_script`.

## Review a script before it is voiced

To read and edit the script before any voice is paid for, stop the render after the script and resume it:

1. Run the script step only. `--debug` keeps `temp/`, where the script lives:

   ```bash
   poetry run python -m src.video.producer slideshow_stock --topic "..." \
     --topic-description "..." --topic-keywords "..." --debug --step generate_script
   ```

2. Edit `outputs/<id>/temp/script.txt`.
3. Run the same command without `--step` (heavy: through `make produce-lowpri`). The run skips the script step and reads the edited file, so the voiceover, the captions and the description follow the edit. A hook headline derived from the old text is derived again from the new one (`REQ-VID-165`).

Edit only before the voiceover exists: a script edited after a full `--debug` run changes nothing that was already voiced. The same works for a product render with its `data.json` and profile.

An edited `script.txt` is not fact checked, since the resumed run skips the script step. For a topic, pass the edited text with `--script-file` on a fresh run instead: the fact check then reports on it (`REQ-CNT-203`).

## Start a render over

Delete the cached artifacts and render from scratch:

```bash
poetry run python -m src.video.producer data.json profile --clean --debug
```

If a render fails, see [Video producer issues](troubleshooting.md#video-producer-issues).
