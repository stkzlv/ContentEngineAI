# Pycaps Subtitle Engine

ContentEngineAI ships two subtitle rendering engines. The `ffmpeg` engine
generates SRT or ASS files and burns them via `libass`/`drawtext`. The
`pycaps` engine runs the [pycaps](https://github.com/francozanardi/pycaps)
library as a post-assembly step to produce animated, CSS-styled captions in
the TikTok/Reels style — word-by-word highlights, pop/slide/zoom animations,
emoji overlays, gradient fills.

The bundled `config/subtitles.yaml` selects `pycaps` by default. Forks
without the optional pycaps group fall back to FFmpeg, with a warning naming
the install command, because the bundled `pycaps.fallback_policy` is
`fallback_ffmpeg`. Set
`subtitle_engine: "ffmpeg"` in YAML or pass `--subtitle-engine ffmpeg` to
opt out per-run.

## When to use pycaps

Pick the pycaps engine when you want captions that look like what Submagic,
Opus Clip, or Captions.ai produce. Stick with ffmpeg when you need:

- The two-part layout (static product URL on top + voiceover captions on
  bottom) — pycaps is single-line only in v1.
- Minimal install footprint — pycaps adds ~1 GB of dependencies (Whisper
  already installed, plus Playwright + Chromium for the CSS renderer).
- Deterministic ASS output you can post-process with other tools.

## Install

The pycaps group is optional. The main `poetry install` does not pull it in.

```bash
# One-time setup
poetry install --with pycaps

# Only needed for the CSS renderer (default). Downloads ~110 MB.
poetry run playwright install chromium
```

On Ubuntu 26.04 the chromium install fails with `does not support
chromium on ubuntu26.04-x64` (Playwright has no 26.04 build yet, through
1.60). Prefix the install to force the binary-compatible 24.04 build:

```bash
PLAYWRIGHT_HOST_PLATFORM_OVERRIDE=ubuntu24.04-x64 poetry run playwright install chromium
```

At render time the producer sets that override itself, so runs don't need
the prefix. See `docs/guides/troubleshooting.md` for the full writeup, including the
`xvfb-run` wrapper that fixes the CSS renderer's screenshot timeout if it
appears; as of 2026-09-02 the renderer runs with no display at all.

The pycaps library is pinned to a validated git commit in `pyproject.toml`.
Upstream is alpha (0.2.1), so we lock to a specific SHA and bump it deliberately.

## Quick start

The fastest way to try pycaps is to override the engine on any existing
profile via CLI:

```bash
# Single product
poetry run python -m src.video.producer outputs/B0ABCD1234/data.json \
    slideshow_images1 --subtitle-engine pycaps --debug

# Batch with a specific template pool
make produce-lowpri ARGS="--batch --batch-profile slideshow_images1 \
    --subtitle-engine pycaps --pycaps-template-pool word-focus hype vibrant \
    --debug" MEM_LIMIT=10G

# Global batch pipeline (scrape + produce + publish)
make batch-lowpri ARGS="--product-ids B0ABCD1234 --profile slideshow_images1 \
    --subtitle-engine pycaps --pycaps-renderer css --debug"
```

No YAML or profile edits needed — the CLI overrides flow through the same
3-level merge as every other subtitle setting.

## Configuration reference

### Engine selector

| Level | Key | Example |
|---|---|---|
| YAML (`config/subtitles.yaml`) | `subtitle_settings.subtitle_engine` | `subtitle_engine: pycaps` |
| Profile override (`config/video_production.yaml`) | `video_profiles.<name>.subtitle_settings.subtitle_engine` | `subtitle_engine: pycaps` |
| Producer CLI | `--subtitle-engine` | `--subtitle-engine pycaps` |
| Global batch CLI | `--subtitle-engine` | `--subtitle-engine pycaps` |

`--subtitle-format` is available at the same two CLI levels and the same two config levels; the pycaps engine ignores it.

CLI beats profile. Profile beats YAML. Bundled YAML default is `pycaps`;
the `SubtitleSettings` Pydantic field default (used when constructing
without YAML) stays `ffmpeg`.

### Pycaps sub-settings

All fields live under `subtitle_settings.pycaps` (YAML + merged runtime).
Per-profile overrides go under `subtitle_settings.pycaps` and use the field
names in the table below (`template_name`, `renderer`, ...). The flat
`pycaps_*` prefix is refused at config load.

The "Default" column lists the `PycapsSettings` Pydantic field defaults
(used for programmatic construction without YAML). The bundled
`config/subtitles.yaml` overrides several of them — see the inline
comments in that file for the active values shipped to users.

| Field | Type | Default | Description |
|---|---|---|---|
| `template_name` | str | `explosive` | Fixed template name. Used when `template_pool` is empty, which is what `--pycaps-template NAME` produces (the flag clears the pool). A one-entry pool returns that entry instead. |
| `template_pool` | list[str] | `[word-focus, hype, minimalist, vibrant]` | Pool for deterministic per-product selection (md5 hash of product_id). Bundled YAML ships a 2-entry recipe-fit override. |
| `renderer` | `css` \| `pictex` | `css` | `css` = Playwright + Chromium, the only production-safe option. `pictex` = browserless Skia path; matches `css` on `word-focus` since pycaps 0.3.0, but renders glows and soft shadows differently. |
| `force_sentence_case` | bool | `false` | Append `.word { text-transform: none; }` after the template's CSS so captions keep the transcript's casing. `word-focus` and `line-focus` ship `text-transform: uppercase`, which [captions, "Casing"](captions.md#casing) rejects. Bundled YAML ships `true`. |
| `max_width_ratio` | float | 0.80 | Max caption width as a fraction of frame width. |
| `max_number_of_lines` | int | 2 | Max lines per caption segment. |
| `vertical_align` | `top` \| `center` \| `bottom` | `bottom` | Base anchor. With `bottom`, pycaps puts the block's bottom edge at 95% of the frame plus the offset. |
| `vertical_align_offset` | float \| null | -0.20 | Offset from the anchor, -1.0 to 1.0. `null` lets the template's own layout place the block. |
| `caption_block_height` | float | 0.12 | Height of the rendered block as a fraction of the frame, all lines included. An estimate -- the template's CSS decides the real height -- that the assembler uses to keep a product image above the block. Re-measure from a frame after changing template or font size. |
| `fallback_policy` | `raise` \| `fallback_ffmpeg` \| `warn_and_skip` | `raise` | `raise` = abort if pycaps unavailable or the burn fails. `fallback_ffmpeg` = switch to FFmpeg when pycaps is *unavailable*, and burn captions with FFmpeg when a pycaps render fails; a missing transcript or assembled video still aborts. `warn_and_skip` = no subtitles (not recommended). |
| `enable_ai_tagging` | bool | `false` | Opt into AI word tagging via Gemini. See [AI word tagging](#ai-word-tagging). |
| `llm_model` | str | `gemini-2.5-flash` | Gemini model used when `enable_ai_tagging` is true. |
| `ai_tag_prompt_override` | str \| null | null | Replaces the instruction every AI rule in the template carries. `null` keeps the template's own. Bundled YAML ships a recipe. |
| `ai_tagging_on_error` | `skip` \| `raise` | `skip` | Per-call AI failure handling. `skip` swallows the error and drops the tag for that segment; `raise` propagates to `fallback_policy`. |
| `phrase_breaks` | bool | `false` | Replaces the template's `limit_by_chars` splitter with one that ends a segment at a phrase boundary within the same limits: it prefers a break after punctuation or before a word that opens a phrase, and avoids one after an article, preposition or auxiliary or inside a name, unless no break within the limits allows it. Bundled YAML ships `true`. |
| `phrase_line_breaks` | bool | `false` | Replaces pycaps' line splitter with one that moves a line break to an earlier phrase boundary, by the same rules, when the words it pushes down still fit in the same number of lines; a template whose layout overflows the last line's width keeps the library's splitter. Bundled YAML ships `true`. |
| `separate_segments` | bool | `false` | Keeps two caption segments out of the same frame where their times overlap: both are cut at the next segment's start, but not before the outgoing segment has been on screen 0.2 s and its last word 0.1 s. Bundled YAML ships `true`. |
| `max_entrance_sec` | float \| null | null | Shortens any template entrance animation longer than this; 0 drops every entrance. Bundled YAML ships `0.25`. |
| `max_exit_sec` | float \| null | null | Shortens a fade-out to this and drops any other exit animation, so the caption leaves with a hard cut. Bundled YAML ships `0.08`. |
| `mute_template_sound_effects` | bool | `false` | Drop the sound effects a template registers. `explosive` plays a `ding` on every word tagged `highlighted`, and `ai_tag_prompt_override` widens that tag to ~15% of words. Bundled YAML ships `true`. |

### CLI override dotted keys

If you pass `--subtitle-engine pycaps` or `--pycaps-template hype` at the
command line, the producer/global-batch builds the following dotted override
keys internally:

```
subtitle_settings.subtitle_engine
subtitle_settings.pycaps.template_name
subtitle_settings.pycaps.template_pool
subtitle_settings.pycaps.renderer
```

These are the same keys `VideoConfig.get_profile_merged_settings()` consumes,
so they also work if you construct overrides programmatically.

## Built-in templates

Pycaps ships with these preset templates. The default pool is a curated
subset chosen for e-commerce product videos.

| Template | Look |
|---|---|
| `word-focus` | Word-by-word reveal, white text, soft shadow. |
| `hype` | High-energy pop animations, bold colors. |
| `minimalist` | Clean sans-serif, no animation fluff. |
| `vibrant` | Gradient fills, color cycling. |
| `explosive` | Heavy pop + scale, loud look. |
| `line-focus` | Line-level reveal instead of word-level. |
| `classic` | Static caption, no animation. |
| `default` | pycaps default — similar to `word-focus`. |
| `fast` | Quick fade, small text. |
| `neo-minimal` | Modern minimalist variant. |
| `retro-gaming` | Pixel font, arcade vibes. |

Preview any template against a clip via the pycaps CLI if you have the group
installed:

```bash
poetry run pycaps render --input my.mp4 --template hype --transcript my.json
```

Drop a custom template at `<name>/pycaps.template.json` under the working directory and
reference them by path.

A casing change does not need a fork: `force_sentence_case` appends
`.word { text-transform: none; }` after the template's own CSS, so a template
that uppercases renders the transcript's casing while staying as shipped.

## Caption placement and the product image

Caption placement is driven by `pycaps.vertical_align_offset`, whose default
is `-0.20`. `merge_layout_with_template` takes the explicit-offset branch
whenever that field is not `None`, so on the shipped config it is always the
explicit branch that runs: the block's bottom edge sits at 75% of the frame
and, with `caption_block_height` at 0.12, its top at 63%. A two-line block
measured 0.105 of the frame on the bundled templates.

The captions do not move to make room for the image; the image moves. The
assembler fits and centres a product image inside the band between the
platform header zone (a top-aligned image starts at its
`image_top_position_percent` instead) and the top of the caption block, less a 2% gap
(`src/video/assembler/visual_band.py`). It reads the same pycaps fields for
that, so changing the offset or the block height moves the image with the
captions. With no explicit offset the template places the block itself, and
the assembler assumes the band [captions](captions.md#layout-and-positioning)
prescribes, centred around 52% of the frame. The same helper serves the
FFmpeg engine, whose caption is clamped to the safe-zone floor.

There is a second branch in `merge_layout_with_template` that would derive the
offset from the same `VisualBounds` the FFmpeg path uses:

```
offset = (visual_bottom + margin) - 0.95, clamped to [-0.9, 0]
```

It is reached only when `vertical_align_offset` is `None` *and*
`vertical_align` was explicitly set to `bottom`, and even then it defers to
the template rather than overriding it. `layout_from_visual_bounds`
implements the formula and is used by the tests. It is not what a shipped
render does, and it would anchor the block's *bottom* edge just below the
image, which puts the block's body on the image: to move the captions, set
`vertical_align_offset`.

## Renderer tradeoffs

### `css` (default)

Playwright + Chromium. Full CSS fidelity — gradients, drop shadows, blur,
per-word keyframe animations, `@font-face` loading.

- Install: pip package + `playwright install chromium` (~110 MB)
- Peak RSS: ~400-500 MB per render (process ceiling, varies with template)
- Speed: ~0.7x realtime on a 30s portrait clip (benchmark winner)
- Template coverage: all 10+ built-in templates work.
- Runs with no display (measured 2026-09-02: 33s at 466 MB peak with no
  display reachable, 37s at the same peak under Xvfb). When first recorded
  the per-word screenshots hung without an X display (`Page.screenshot`
  timeout); `xvfb-run -a` is the fix if that comes back.
  `pictex` never needed a display; see `pictex` below for how its output
  differs.

### `pictex` (browserless; `css` stays the production renderer)

Browserless Skia path via the `pictex` package.

- Install: `html2pic` + `skia-python` wheels (already in the pycaps group).
- Needs no X display; since 2026-09-02 `css` runs without one too.
- Since pycaps 0.3.0 it renders `word-focus` with the same word gaps, font
  and colour as `css`. Glow and soft shadows differ: `explosive`'s glow
  comes out as a box round each word. The bundled config renders with
  `css`, and a pictex render is checked frame by frame before use.

**Why words used to run together.** pycaps stored a template's CSS on the
renderer that was set when `add_css()` ran, and `with_custom_subtitle_renderer()`
replaced that renderer, so the pictex renderer got no template style at all,
including the padding both templates use as word spacing. pycaps 0.3.0 keeps
the CSS across the swap.

## Limitations (v1)

- **Single-line captions only.** Two-part (upper URL + lower voiceover) is
  FFmpeg-only. When a profile has `subtitle_settings.two_part_subtitles.enabled:
  true` and you flip the engine to pycaps, the producer logs a warning and
  disables the two-part system for that run. The upper URL is not rendered by the two-part system. `video_settings.upper_line` renders a static line as an assembler overlay instead, which works under both engines — see Configuration, Overlay Settings. It is not a like-for-like replacement: every bundled two-part profile sets `use_full_duration: false`, so its line shows only during the CTA moments, while the overlay is held for the whole clip; and the overlay has no `prefix_replace`, so a profile that rewrote `https://` to `Product: ` shows the raw URL. The text can change too: two-part reads `SUBTITLE_BUSINESS_URL` ahead of any product field, so an installation that sets it is showing its bio page there — and the shipped `source: affiliate_link` substitutes the product's link. Use `source: link_in_bio` to keep the same address. It is also drawn one size smaller (`size_factor` 0.55 against two-part's `font_size_scale` 0.7) at a fixed height, rather than tracking the image per segment, and a configured `two_part_subtitles.upper_line.custom_url` is dropped along with the rest.
- **Font randomization doesn't apply.** The `subtitle_settings.randomize_fonts`
  setting only affects the FFmpeg path. Pycaps templates ship their own `@font-face`
  declarations via their `resources/` directory.
- **Upstream is alpha.** Pycaps 0.2.1 is the first public release. Breaking
  changes are possible. We pin to an exact git commit in `pyproject.toml`
  and upgrade deliberately.
## AI word tagging

Pycaps templates can carry `tagger_rules` of `type: ai`. When applied, the
named CSS class lands on the LLM-selected words so the template's CSS picks
them out (e.g. background highlight, scale-pop animation). ContentEngineAI
wires the existing Gemini key into pycaps' `LlmProvider` so these rules
work without an OpenAI key.

### Enable

```yaml
# config/subtitles.yaml
subtitle_settings:
  subtitle_engine: pycaps
  pycaps:
    enable_ai_tagging: true
    template_name: neo-minimal      # built-in, ships an `ai` rule out of the box
    llm_model: gemini-2.5-flash     # default
    ai_tagging_on_error: skip       # default — degrade silently per call
    ai_tag_prompt_override: >-      # what to highlight; see below
      the most concrete, information-dense words: prices, numbers, product
      nouns, outcome verbs and factual superlatives. Never articles (a, the),
      prepositions (from, to, with), auxiliaries (can, also, just) or
      absolute praise words (amazing, incredible)
```

The `enable_ai_tagging` Pydantic default is `false`, but the bundled `config/subtitles.yaml` ships `true`, so on the shipped config they are not separate flips. Installing pycaps and
turning AI tagging on are deliberately separate flips so a default install
behaves predictably.

### What gets tagged

The built-in templates ship a broad instruction: `explosive` asks for "the
most important phrase or word in all the script", `neo-minimal` for "most
relevant and impactful phrases". Gemini answers those with filler --
`also`, `can`, `all`, `from` -- which
[captions](captions.md#ai-driven-highlighting), "AI-driven
highlighting", says not to emphasise.

`ai_tag_prompt_override` replaces that instruction for every AI rule the
template defines, so no template fork is needed. The bundled config ships a
recipe naming what to tag and, more usefully, what never to. A template with
no AI rule, such as `word-focus`, is unaffected.

**The recipe used to be an audio decision on `explosive`.** That template
gates a `ding` sound effect on the `highlighted` tag, and the effect fires
once per word inside a tagged span, so the word count was the ding count.
Measured on one 30s script across five runs, the stock instruction tagged one
to five spans and the recipe ten to seventeen — and since `explosive` asks for
"the most important phrase or word", a span is usually more than one word, so
those span figures are a floor on the dings rather than the count.

The bundled config now sets `mute_template_sound_effects: true`, so no ding
plays and the two decisions are separate. **Do not lower the recipe's coverage
to quiet a render** — that trades away the visual highlighting
`docs/explanation/captions.md` prescribes in order to fix audio that is
already off. Set `mute_template_sound_effects: false` to hear a template's
effects.

### Built-in templates with AI rules

Two presets ship with `tagger_rules: [{type: ai, ...}]` already wired:

| Template | What gets tagged | Visual effect |
|---|---|---|
| `neo-minimal` | "Most relevant and impactful phrases (around 4-5 words)" | Background highlight on the picked phrase |
| `explosive` | "The most important phrase or word in all the script" | Scale-pop animation on the picked words |

Switching `template_name` to either of those plus `enable_ai_tagging: true`
is the demo path. Other built-in templates (`word-focus`, `hype`, etc.) have
no AI rules — they ignore the adapter even when it's wired.

### Cost and latency

Gemini Flash is cheap (about $0.30 per 1M input tokens at the time of
writing) and fast. The tagger sends the whole transcript in one call per
render, not one per segment, so the cost is a single short prompt whatever
the video's length. The render summary log line includes an `ai_calls=N`
counter:

```
Replaced sample.mp4 with pycaps-burned video
  (template=neo-minimal, renderer=css, wall=22.4s, peak=412 MB, ai_calls=7)
```

### Failure modes

- **Key missing.** If `enable_ai_tagging` is true but the Gemini key
  (`GEMINI_API_KEY` in `.env` by default — controlled by
  `llm_settings.api_key_env_var`) is missing, the step logs a warning and
  proceeds without AI tagging. Pycaps' AI rules silently no-op for that
  run.
- **Per-call API error.** When `ai_tagging_on_error: skip` (default), a
  Gemini error logs a warning and returns an empty response so pycaps
  drops the tag for that segment. The render still completes. Set to
  `raise` to surface the error and let `fallback_policy` decide.
- **Template has no AI rule.** Most built-in templates (`word-focus`,
  `hype`, `vibrant`, etc.) carry no `type: ai` rules and ignore the
  adapter regardless of `enable_ai_tagging`. The flag is harmless but
  inert in those cases.

### CLI override

The dotted keys also work from `cli_overrides`:

```
subtitle_settings.pycaps.enable_ai_tagging
subtitle_settings.pycaps.llm_model
subtitle_settings.pycaps.ai_tagging_on_error
```

No dedicated CLI flags in v1. Toggle in YAML or pass an override dict
programmatically.

## Failure handling

Three policies, configured via `subtitle_settings.pycaps.fallback_policy`:

- `raise` (default): abort the pipeline if pycaps is unavailable or the burn
  fails. Prevents silently producing videos without subtitles.
- `fallback_ffmpeg`: fall back to FFmpeg captions rather than aborting, in
  two distinct situations.

  If pycaps isn't installed, the run switches to the FFmpeg subtitle engine
  outright. That check runs early in `step_generate_subtitles`, before
  committing to the pycaps-only code path, so the assembler burns the
  captions itself. This is what forks without `--with pycaps` hit.

  If pycaps is installed but its *render* fails — the CSS renderer with no
  display being the common case — the captions are burned onto the assembled
  video with a separate FFmpeg pass, built from the Whisper transcript the
  burn step already required. Nothing is re-transcribed.

  The same applies when pycaps itself has gone missing since the run that
  recorded the engine, which a resume reaches because it trusts that
  recorded decision by design. Both cases leave a transcript and an
  assembled video on disk, which is what makes them recoverable.

  The other two burn failures still abort, because neither can degrade: a
  missing transcript leaves nothing to build captions from, and a missing
  assembled video leaves nothing to burn them onto. A fallback that itself
  fails also aborts rather than ship a caption-less video.
- `warn_and_skip`: log a warning and keep the video without subtitles. Not
  recommended for production since it silently produces subtitleless output.

Common failure modes:

- **`PycapsUnavailableError`** — the optional group is not installed.
  Install with `poetry install --with pycaps`.
- **Missing Chromium** — you're using `renderer: css` but never ran
  `playwright install chromium`. Install Chromium. Switching to
  `pictex` avoids the browser, but it renders glows and soft shadows
  differently; check a frame before publishing.
- **Template not found** — a value in `template_pool` doesn't match any
  built-in or project-local template name.

## Smoke test

The included integration test exercises the full render path against a
30-second fixture and verifies the output is a valid h264+aac mp4. Run it
after installing the group:

```bash
poetry install --with pycaps
poetry run pytest tests/video/test_pycaps_integration.py -v
```

It's marked `integration` and skips on an install without the pycaps group.
CI installs the group, so it runs on every push there, through the `pictex`
renderer; no test renders through the CSS renderer in CI.

## Benchmarks (reference)

Measured during the initial reality check on a blue-background 30-second
1080x1920 portrait clip with a 40-word fixture transcript:

| Template | Wall time (30s video) | Realtime ratio | Peak RSS |
|---|---|---|---|
| word-focus | 20.96s | 0.70x | 411 MB |
| hype | 23.55s | 0.79x | 426 MB |
| minimalist | 20.04s | 0.67x | 427 MB |

All three rendered through the CSS/Chromium path. Your mileage depends on
transcript density and CPU. A 60-second clip should render in roughly 40-50
seconds on this hardware.

## Related documentation

- [Video producer reference](../reference/video-producer.md#pycaps-options)
- [Configuration system overview](../reference/configuration.md)
- [Architecture: building blocks](../architecture.md#5-building-block-view)
- [Development workflow](../development.md)
- Pycaps follow-up work tracked as GitHub Issues with the `pycaps` label: AI word tagging, two-part hybrid, CSS-renderer CI test, and more
