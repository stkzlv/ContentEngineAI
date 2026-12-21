# Configuration Guide

ContentEngineAI uses a **unified modular configuration system** that splits settings across specialized files with CLI overrides and environment variable support. This guide explains all configuration options and how to customize the system for your needs.

> **📖 For batch processing workflows**: See [Batch Processing](../guides/batch-processing.md) for complete batch mode usage examples and automation workflows.

## Configuration Overview

ContentEngineAI resolves a setting from these tiers, highest first, as the code applies them:

1. **CLI arguments** (highest priority), applied only when passed
2. **Machine environment**: secrets and machine settings only
3. **Profile settings**, for renders (see [the video-producer reference](video-producer.md#precedence))
4. **YAML configuration** (default values)

[Decision 0003](../decisions/0003-config-precedence.md) sets the order and limits the environment to secrets and machine settings; [decision 0008](../decisions/0008-operator-account-values-in-the-environment.md) adds the operator's account values (affiliate tag and program switch, link-in-bio address, topics file). No setting the environment reads is one a profile can set, so the order holds without a second merge.

### Private overlays

`config/<name>.private.yaml`, beside `config/<name>.yaml`, holds an installation's own settings for that file ([design 0026](../design/0026-private-config-overlays.md)). Every reader of the file reads the overlay merged over it: a mapping merges key by key, and a list, a value or `null` replaces the shipped value. The overlay is part of the YAML tier, so CLI flags, the environment and profiles still win over it. Its keys are validated like the shipped file's, and an overlay that doesn't parse or isn't a mapping stops the load with an error naming it. Each overlay applied is logged once at INFO.

Git ignores `*.private.yaml`. `config/publisher.private.yaml.example` (schedule, link-in-bio) and `config/ai_services.private.yaml.example` (CTA lines, author signature) show the shape; copy one to its `*.private.yaml` name and keep only what differs from the shipped file. `CONFIG_OVERLAYS=off`, set in the shell, reads the shipped files alone; the test suite sets it before any test module loads.

### Global Settings Precedence in Detail

Each tier overrides the one below it:

| Tier | Example |
|---|---|
| CLI | `--debug --subtitle-anchor top --outputs-dir /srv/renders` |
| Machine environment | `OUTPUTS_DIR=/srv/renders FFMPEG_THREADS=4` |
| Profile | `video_profiles.<name>.subtitle_settings` in `config/video_production.yaml` |
| YAML | `config/core.yaml`, `config/subtitles.yaml`, and the rest |

**Example: Subtitle Anchor Configuration**

```yaml
# config/subtitles.yaml (YAML default)
subtitle_settings:
  anchor: "below_content"
```

```bash
# CLI override (highest priority)
poetry run python -m src.video.producer \
  outputs/B0ASIN123/data.json slideshow_images1 \
  --subtitle-anchor top
```

**Result**: Subtitle anchor will be `top` (CLI wins over all).

**Example: Subtitle engine selector (`ffmpeg` vs `pycaps`)**

The same 3-level precedence applies to the subtitle engine. Bundled
`config/subtitles.yaml` selects `pycaps`; the `SubtitleSettings` Pydantic
field default (used when constructing without YAML) is `ffmpeg`.

```yaml
# config/subtitles.yaml (bundled)
subtitle_settings:
  subtitle_engine: "pycaps"
  pycaps:
    template_pool: ["explosive", "word-focus"]
    renderer: "css"
    force_sentence_case: true           # override a template's text-transform: uppercase
    outline_px: 6                       # black outline in frame px; 0 = template as shipped
    fallback_policy: "fallback_ffmpeg"  # forks without --with pycaps land here
```

```yaml
# config/video_production.yaml — per-profile override
video_profiles:
  slideshow_images1:
    subtitle_settings:
      subtitle_engine: "ffmpeg"                # beats YAML default
      pycaps:
        template_pool: ["explosive"]           # profile-level override
```

```bash
# CLI override (highest)
poetry run python -m src.video.producer outputs/B0ASIN123/data.json \
    slideshow_images1 --subtitle-engine ffmpeg
```

Nested CLI overrides use dotted keys internally
(`subtitle_settings.pycaps.template_name`). See
[docs/explanation/pycaps-subtitles.md](../explanation/pycaps-subtitles.md) for the full pycaps config
reference and install instructions.

**Complete CLI Override Example:**

```bash
# Override multiple configuration values at runtime
poetry run python -m src.video.producer \
  outputs/B0ASIN123/data.json slideshow_images1 \
  --debug \
  --subtitle-anchor below_content \
  --subtitle-margin 0.08 \
  --content-aware \
  --preset modern \
  --font-size-scale 1.1 \
  --max-line-length 35
```

This command:
- Enables debug logging
- Sets subtitle positioning (overrides any env var or YAML value)
- Uses content-aware positioning
- Applies modern style preset with custom font scaling
- Generates metadata for all platforms

### Modular Architecture

The configuration system uses **9 specialized files** instead of a monolithic configuration:

- **`config/core.yaml`** - Global settings and output paths
- **`config/video_production.yaml`** - Video pipeline and effects
- **`config/ai_services.yaml`** - TTS, LLM, and AI providers
- **`config/subtitles.yaml`** - Subtitle positioning and styling
- **`config/performance.yaml`** - Resource limits and optimization
- **`config/scraper.yaml`** - Web scraping and browser settings, and `batch.keywords`, a short starter keyword pool that an installation replaces in `config/scraper.private.yaml`
- **`config/pipeline.yaml`** - Batch processing and global pipeline settings, including `global_batch.shuffle_keywords` (default `false`; the bundled config ships it on), which searches a run's keywords in random order (keys in the [global batch reference](global-batch.md))
- **`config/publisher.yaml`** - Social media publishing via Zernio (published via the legacy Late SDK), plus the `analytics` sweep size and the `--by-arm` readout's platforms (`readout_platforms`) and breakout multiple (`breakout_multiple`) and the posts each posting-time arm needs before its medians print (`min_posts_per_arm`), and the YouTube early-retention read's age and second (`retention_curve_min_age_days`, `early_retention_sec`), and `youtube_profile_pointer` (default `false`), which says the profiles carry a link: on, a product video's YouTube description ends on "Link in bio." and the metadata prompts ask for it, and `covers.enabled` (default `false`; the bundled config ships it on), which sends each render's cover with its post, and `instagram_ai_label` (default `true`), which sends Instagram's AI-generated-media label on every Instagram post, and `instagram_paid_partnership` (default `false`), which sends Instagram's paid-partnership label from each render's material connection, and `instagram_trial_reel` (`enabled`, default `false`, and `graduation_strategy`, `MANUAL` or `SS_PERFORMANCE`), which sends each post's Instagram leg as a trial reel, shown to people who don't follow the account first ([keys](publisher.md#instagram_trial_reel)), and `engagement` (`max_age_days`, `min_reply_gap_sec`, `max_replies_per_hour`, `min_dm_gap_sec`, `max_dms_per_hour`), the limits on answering comments and direct messages through the provider inbox ([keys](publisher.md#engagement)), and `link_in_bio.latest` (`enabled`, default `false`, `link_id`, `kinds`, `title_template`), one link-in-bio entry kept on the newest live video of the listed kinds ([keys](publisher.md#link_in_bio)), and `cleanup.keep_record` (default `false`, with `record_files` and `record_kinds`), which keeps a small record of a render when cleanup deletes its directory ([keys](publisher.md#cleanup-1))
- **`config/url_shortener.yaml`** - URL shortening providers and integration

Machine-specific settings for the scheduled analytics sweep are separate, in a
gitignored `deploy/schedule.env` alongside its committed sample. They shape
systemd unit files rather than application behaviour, so they are read before
any of the loading below applies. See
[the publishing guide](../guides/publishing.md#capture-post-analytics-on-a-schedule).

### How Configuration Loading Works

1. **Modular Loading**: Each config file is loaded independently
2. **Environment Resolution**: Variables resolved using `api_key_env_var` mappings
3. **CLI Override**: Command-line parameters override YAML values
4. **Validation**: Pydantic models ensure type safety and completeness

**Example:**
```yaml
# In config/ai_services.yaml
llm_settings:
  provider: "gemini"                     # Primary LLM provider (required)
  api_key_env_var: "GEMINI_API_KEY"      # References env var

# In .env file
GEMINI_API_KEY=your-actual-key-here

# CLI override
```

## Configuration Files

ContentEngineAI's modular system organizes settings by purpose:

### 1. **Core Configuration** (`config/core.yaml`)
Global settings and output structure:

```yaml
# Base output directory and structure
global_output_directory: "outputs"
pipeline_timeout_sec: 2700

# System-wide timeouts for command execution and media analysis
system_timeouts:
  ffprobe_timeout: 10
  system_profiler_timeout: 10
  head_request_timeout: 10

output_structure:
  product_directory_pattern: "{product_id}"
  product_files:
    scraped_data: "data.json"
    script: "script.txt"
    voiceover: "voiceover.wav"
    subtitles: "subtitles.srt"
    final_video: "video_{product_id}_{profile}.mp4"
  global_dirs:
    cache: "cache"
    logs: "logs"
    reports: "reports"
```

### 2. **Video Production Configuration** (`config/video_production.yaml`)
Video pipeline settings and effects:

```yaml
video_settings:
  resolution: [1080, 1920]  # 9:16 vertical format
  frame_rate: 30
  output_codec: "libx264"

  # Media validation requirements; the scraper reads these too
  min_total_media: 3              # Minimum total media files
  min_images_if_no_video: 5       # Minimum images for slideshow mode
  min_images_with_video: 2        # Minimum images when videos available

audio_settings:
  voiceover_volume_db: 3.0
  music_volume_db: -24.0
  music_fade_in_duration: 2.0

video_profiles:
  slideshow_images1:
    description: "Image slideshow optimized for product focus"
    use_scraped_images: true
    use_stock_images: false

batch:
  profile_pool: []  # what --random-profile draws from; empty means every eligible profile
```

### 3. **AI Services Configuration** (`config/ai_services.yaml`)
LLM and description generation settings (TTS is in `config/subtitles.yaml`):

```yaml
llm_settings:
  provider: "gemini"                     # Primary provider (required)
  api_key_env_var: "GEMINI_API_KEY"
  models: ["gemini-2.5-flash-lite"]
  temperature: 0.7
  # OpenRouter is an optional fallback (OPENROUTER_API_KEY); see the fallback_provider section below

description_settings:
  enabled: true
  metadata_mode: "unified"  # unified or optimized
  short_product_titles: false  # unified: short written product title (off)
```

The other `config/ai_services.yaml` keys the sections below don't cover, and whether anything reads them:

| Key | Default | Effect |
|---|---|---|
| `audio_processing.coqui_gpu_enabled` | `false` | Runs Coqui TTS on the GPU. |
| `audio_processing.google_tts_audio_encoding` | `LINEAR16` | Output encoding requested from Google TTS. |
| `audio_processing.silence_removal_enabled` | `true` | Trims leading silence from the voiceover so Whisper's timestamps line up with the speech. |
| `audio_processing.silence_threshold_db` | `-50` | Level below which audio counts as silence for that trim. |
| `audio_processing.silence_min_duration_sec` | `0` | The trim's confirmation window; audio inside it is discarded at both ends of the voiceover, so any value above 0 cuts that much speech. |
| `description_settings.music_credit` | `true` | A track whose licence requires attribution gets a credit line after the description: `Music: "<title>" by <author>, CC BY (<link>)`, or `Music: <attribution>, ...` for a library track (its file name when the attribution is unusable), from the run's `music_choice.json`, written to the metadata files as `music_credit` by the music and description steps and read by the publisher. A CC0 or public-domain track and a local stock file get none; off, or with no track, the key is removed (REQ-CMP-027). |
| `description_settings.sources_line` | `true` | A topic with `sources` ends its description with `Sources: <name> (<host>), ...`, a name that already holds its host named once, on its own line after the description and before a music credit. Off removes the line; the number check still runs. |
| `description_settings.metadata_mode` | `unified` | `unified` writes one `metadata.json`; `optimized` writes `metadata_<platform>.json` per platform. |
| `description_settings.short_product_titles` | `false` (the bundled config sets `true`) | In unified mode, a product video's title is its keyword and hook headline ("Bluetooth tracker: Never lose your keys again"; a product scraped from its id has no keyword here and gets the headline alone), or the headline alone when it names the keyword, or the listing title's first clause when there is no headline, within `platform_metadata.youtube.title_length_max`; off, it is the store listing title. A topic keeps its own title (design 0009). |
| `description_settings.target_platforms` | all three | Recorded with the description step's timing. `optimized` mode generates the platforms whose `platform_metadata.<platform>.enabled` is true. |
| `whisper_settings.model_download_root` | empty | Where Whisper models are downloaded; empty uses Whisper's own cache. |
| `whisper_settings.patience` | `null` | Beam-search patience passed to Whisper when set. |
| `whisper_settings.task` | `transcribe` | Whisper task: `transcribe` keeps the spoken language, `translate` writes English. |

### 4. **Subtitle Configuration** (`config/subtitles.yaml`)
Subtitle positioning, styling, TTS settings, and two-part subtitle system:

```yaml
subtitle_settings:
  enabled: true
  anchor: "below_content"
  style_preset: "modern"  # Available: minimal, modern, bold, animated, random
  content_aware: true
  font_directory: "static/fonts"

# Define custom style presets
style_presets:
  minimal:
    font_name: "Montserrat"
    effects: []  # No effects for clean look
    bold: false
  modern:
    font_name: "Montserrat"
    effects: ["karaoke"]
    bold: true
  bold:
    font_name: "Gabarito"
    effects: ["fade"]
    bold: true
  animated:
    font_name: "Gabarito"
    effects: ["karaoke"]
    bold: true
  random:
    # Randomly selects from available fonts, colors, and single effect
    effects: ["fade", "scale_pulse", "rotation_bounce", "glow", "typewriter", "karaoke"]
```

### 5. **Performance Configuration** (`config/performance.yaml`)
Resource limits and optimization:

```yaml
api_settings:
  llm_model_fetch_timeout_sec: 30
  llm_retry_attempts: 3
  llm_retry_min_wait_sec: 1
  llm_retry_max_wait_sec: 30
  llm_retry_multiplier: 2
  stock_media_concurrent_downloads: 5
  stock_media_search_multiplier: 2
  stock_media_max_per_page: 80
  download_timeout_sec: 30
  download_retry_attempts: 3
  download_retry_min_wait_sec: 1
  download_retry_max_wait_sec: 10
```

`api_settings` is flat and refuses a key it does not know, so a nested
`llm:` block or a misspelled name fails the load with an error naming it.
`optimization_settings` is set in no config file at all and loads as `None`.

The other `config/performance.yaml` blocks, and whether anything reads them:

| Key | Default | Effect |
|---|---|---|
| `ffmpeg_settings.validation_timeout_sec` | `10` | Timeout for the `ffmpeg -version` check at startup. |
| `circuit_breaker.google_stt` | `failure_threshold: 3`, `timeout_sec: 120` | After that many consecutive Google Speech-to-Text failures, calls stop for `timeout_sec`. |
| `debug_settings.operation_timing_threshold_sec` | `180.0` | After each render, a step slower than this logs a warning. |
| `debug_settings.memory_usage_warning_mb` | `5000` | After each render, a step using more memory than this logs a warning. |

### 6. **Scraper Configuration** (`config/scraper.yaml`)
Web scraping and browser settings, validated at load through the Pydantic
models in `src/scraper/config_models.py`. Every section refuses keys it does
not declare, so a misspelled key fails when the file is read rather than
being read back as some default downstream, and the defaults for every field
live in the model, not in the code that reads them. A section left out of
the file takes the model's defaults. The three top-level blocks are
`global_settings`, `batch` and `scrapers`:

```yaml
global_settings:
  debug_mode: false
  output_config:
    base_directory: "outputs"
    file_patterns:
      product_file: "{keyword}_products.json"

  download_config:
    download_timeout: 30              # HTTP download timeout (seconds)
    video_download_timeout: 300       # Video download timeout (seconds)
    concurrent_image_downloads: 5     # Max parallel image downloads
    concurrent_video_downloads: 3     # Max parallel video downloads

  validation_config:
    # Deprecated and ignored: the scraper reads these from video_production.yaml
    min_total_media: 3
    min_images_if_no_video: 5
    min_images_with_video: 2

scrapers:
  amazon:
    enabled: true
    base_url: "https://www.amazon.com"
    max_products: 10
```

**Rate limiting, block pages, waits, identity, image data and page depth**: `global_settings.batch_processing.max_pages` (the highest result page either entry point scans), `global_settings.image_config.use_image_data` (the gallery and listing videos from the page's image data, on by default), `scrapers.amazon.consistent_identity` (a returning browser across runs, off by default) and the pacing, throttle backoff and block-page keys under `global_settings.rate_limiting`, and the selector waits under `global_settings.browser_config` (`element_selection_timeout`, `search_result_wait_reduced`), are in the [scraper reference](scraper.md).

**Typed access**: the validated `ScraperConfig` behind the dict is `get_settings()` in `src/scraper/amazon/config.py`; `ScraperConfigAdapter.get_settings()` returns the same object for a given root.

### 7. **URL Shortener Configuration** (`config/url_shortener.yaml`)
URL shortening for affiliate links. Two providers ship; trade-offs and the Picsee tag-preservation caveat live in [scraping explained](../explanation/scraping.md#url-shortening).

```yaml
url_shortener:
  enabled: true                    # Enable/disable URL shortening
  provider: bare                   # Default: bare (no-op). Opt-in: picsee.

  api:
    timeout_sec: 30
    max_retries: 3
    retry_delay_sec: 2
    retry_backoff_multiplier: 2

  # Bare (no-op) provider. Returns input unchanged. No API key needed.
  bare: {}

  # Picsee provider. Opt-in via `provider: picsee` plus PICSEE_API_KEY in .env.
  picsee:
    api_key_env_var: PICSEE_API_KEY
    api_base_url: https://api.pics.ee
    custom_domain: stte.psee.io
    max_bulk_size: 100
    bulk_timeout_multiplier: 2.0

  integration:
    shorten_on_scrape: true        # Run shortener during scrape
    fallback_to_original: true     # On shortener failure, keep canonical URL
```

Every block is strict: an unknown key fails at load rather than falling through
to a default, and a `provider` with no block of its own is refused rather than
resolving to an empty one. Adding a provider means adding a field to
`URLShortenerSettings` as well as a section here, which is deliberate -- a
misspelled section would otherwise configure nothing while the run reported
shortening as enabled.

### 8. **Research Configuration** (`config/research.yaml`)
Read only by the content research (`python -m src.research`); nothing in it changes a render. The anchors, countries, how many strongest keywords add candidates come from, topic autocomplete stems, the Wikipedia article for each keyword, the Stack Exchange sources, the script-sample settings and the verification model are listed in [the research reference](research.md#configresearchyaml).

## Core Configuration Sections

<details>
<summary><strong>1. Global Settings</strong></summary>

### 1. Global Settings

```yaml
# Pipeline execution timeout (seconds)
pipeline_timeout_sec: 2700
outro_duration_sec: 1.0
```

**Options:**
- `pipeline_timeout_sec`: Maximum time for entire pipeline (default: 2700s). Steps that derive their own limits, Whisper among them, are bounded by whatever remains of it.
- `charts`: chart beats ([design 0047](../design/0047-chart-beats.md)). `max_points` (default `12`): the most rows a chart's file may hold; `reveal_sec` (default `0.5`): how long one value takes to come in.
- `render_checks`: the `check_render` step after the burn ([design 0049](../design/0049-render-checks.md)). `enabled` (default `true`); `correct` (default `true`: a loudness miss gets a second `loudnorm` pass over the audio with the video copied, and a file whose index is last is remuxed; `false` reports both only); `loudness_tolerance_lu` (default `1.0`, against `audio_settings.loudness_target_lufs`; skipped when `loudness_normalization_enabled` is off); `min_black_sec` (default `0.5`); `max_freeze_sec` (default `2.0`, counted outside still images, step screens and black stretches); `length_tolerance_sec` (default `3.0`, added each side of the spoken target, `target_length` or a profile's override); `timeout_sec` (default `300`, per FFmpeg call); `fail_on` (default `[]`: any of `loudness`, `black`, `freeze`, `faststart`, `length`; a listed check that does not pass fails the run). The report is `temp/render_report.json`.
- `topic_sources.unsourced_numbers`: what a topic with `sources` does with a script number no source's `values` give (REQ-CNT-204): `report` (default) logs it, `stop` ends the run before voicing. Numbers match by value, spelled-out ones included; fractions in words ("a half") are not read.
- `memory_guard`: before each render, wait until the machine has the render's budget free, and give up after `wait_sec` rather than start into an out-of-memory kill of another app. `enabled` (default `true`); `min_available_gb` (default `4.5`, `MemAvailable`; a stock render's process tree peaks at 4.1-4.3 GB, an image render near 4 GB); `min_swap_free_gb` (default `1.0`; where there is swap, available memory and free swap together must reach `min_available_gb + min_swap_free_gb`, since swapped pages stay swapped after RAM frees and full swap beside plenty available is no risk); `wait_sec` (default `900`); `poll_sec` (default `30`). Waiting does not count against `pipeline_timeout_sec`. A refusal fails that render; the producer batch and the global batch stop, and the producer exits 75, on which `make topics-batch` stops too. Inside a capped scope the producer logs `Memory peak after <id>`, the scope's high-water mark so far (in a batch, the largest of every render up to then). `ALLOW_LOW_MEMORY=1` skips the wait.
- `outro_duration_sec` (default `1.0`): Seconds the video runs past the end of the voiceover, so the music fades out and AAC frame alignment doesn't cut the last word. Applies to the `outro` ending only; `peak` and `loop` use `video_settings.peak_margin_sec` ([Ending](video-producer.md#ending)).

</details>

<details>
<summary><strong>2. Output Directory Structure</strong></summary>

### 2. Output Directory Structure

ContentEngineAI uses a **simplified, product-centric** directory structure that's fully configurable:

```yaml
# Base output directory - all files go under this directory
global_output_directory: "outputs"

# Product-centric structure configuration
output_structure:
  # Product directory pattern
  product_directory_pattern: "{product_id}"
  
  # Files created within each product directory
  product_files:
    scraped_data: "data.json"           # Scraped product data
    script: "script.txt"                # Generated script
    voiceover: "voiceover.wav"          # Generated audio
    subtitles: "subtitles.srt"          # Generated subtitles
    final_video: "video_{product_id}_{profile}.mp4"  # Final video output
    metadata: "metadata.json"           # Pipeline metadata
    ffmpeg_log: "ffmpeg_command.log"    # FFmpeg execution log
  
  # Subdirectories within each product directory
  product_subdirs:
    images: "images"                    # Product images
    videos: "videos"                    # Product videos  
    music: "music"                      # Background music
    temp: "temp"                        # Temporary files
  
  # Global directories (shared across all products)
  global_dirs:
    cache: "cache"                      # API cache, models
    logs: "logs"                        # Application logs
    reports: "reports"                  # Performance reports
    temp: "temp"                        # Global temp files

```

### Directory Structure Example

```
outputs/
├── B0CTTZJRL6/                    # Product directory
│   ├── data.json                  # Scraped data
│   ├── script.json                # Script and sign-off, kept when temp/ is removed
│   ├── voiceover.wav              # Generated audio
│   ├── subtitles.srt              # Generated subtitles
│   ├── video_B0CTTZJRL6_slideshow_images1.mp4 # Final video
│   ├── video_B0CTTZJRL6_slideshow_images1.cover.jpg  # Its cover: a frame with the hook on screen (REQ-VID-014)
│   ├── video_B0CTTZJRL6_slideshow_images1.cover.json # The cover's video and frame time (at_ms)
│   ├── metadata.json              # Pipeline metadata
│   ├── ffmpeg_command.log         # FFmpeg execution log
│   ├── images/                    # Product images
│   │   ├── B0CTTZJRL6_image_1.jpg
│   │   └── ...
│   ├── videos/                    # Product videos
│   │   ├── B0CTTZJRL6_video_1.mp4
│   │   └── ...
│   ├── music/                     # Background music
│   └── temp/                      # Temporary files
├── cache/                         # Global cache
│   └── botasaurus/               # Browser cache
├── logs/                          # Global logs
│   ├── producer-YYYY-MM-DD.log
│   ├── scraper-YYYY-MM-DD.log
│   └── debug/
└── reports/                       # Global reports
```

**Key Features:**
- ✅ **No File Conflicts**: Each product in separate directory
- ✅ **Centralized Management**: `src/utils/outputs_paths.py` handles all paths
- ✅ **Auto-Cleanup**: Temp files removed on success, preserved on failure
- ✅ **Configurable**: All paths and patterns controlled via YAML
- ✅ **Cross-Module Consistency**: Same structure used by scraper and producer

**Pattern Variables:**
- `{product_id}`: Product identifier (ASIN for Amazon)
- `{profile}`: Video profile name (e.g., "slideshow_images1")
- `{platform}`: Source platform (e.g., "amazon")
- `{timestamp}`: Current timestamp
- `{ext}`: File extension

#### Further `video_production.yaml` keys

Keys the sections below don't cover. Defaults are the bundled values.

| Key | Type | Default | Effect |
|---|---|---|---|
| `aspect_ratio.smart_scale_tolerance` | float | 0.1 | In `smart-scale` aspect mode, the aspect difference within which a visual is cropped to fit rather than blur-filled. |
| `audio_settings.audio_providers` | list | Jamendo, then Freesound | Music providers tried in order, each with `name`, `enabled` and optional `settings`; Jamendo's `settings` carry `client_id_env_var`, `api_timeout_sec`, `download_timeout_sec`, `search_mode` and `search_queries`. An empty list falls back to Freesound alone. |
| `audio_settings.freesound_client_id_env_var` | string | `FREESOUND_CLIENT_ID` | Environment variable holding the Freesound OAuth2 client id. |
| `audio_settings.freesound_client_secret_env_var` | string | `FREESOUND_CLIENT_SECRET` | Environment variable holding the Freesound OAuth2 client secret. |
| `audio_settings.freesound_refresh_token_env_var` | string | `FREESOUND_REFRESH_TOKEN` | Environment variable holding the Freesound OAuth2 refresh token. |
| `audio_settings.freesound_max_search_duration_sec` | int | 9999 | Longest track a Freesound search returns, in seconds. |
| `audio_settings.output_audio_codec` | string | `aac` | Audio codec of the final video. |
| `audio_settings.output_audio_bitrate` | string | `192k` | Audio bitrate of the final video. |
| `cta_detection.default_cta_duration` | float | 5.0 | Seconds at the end of the voiceover treated as the call to action when no usable CTA window is detected. |
| `format_normalization.target_codec` | string | `h264` | A video clip in another codec is transcoded before assembly. |
| `format_normalization.target_fps` | float | 30.0 | A clip whose frame rate differs by more than `fps_tolerance` is transcoded to this rate. |
| `format_normalization.fps_tolerance` | float | 0.1 | Frame-rate difference a clip may have without a transcode. |
| `format_normalization.target_pixel_format` | string | `yuv420p` | A clip in another pixel format is transcoded. |
| `format_normalization.default_fps_string` | string | `30/1` | Frame rate assumed when the probe reports none. |
| `media_settings.product_title_keyword_min_length` | int | 3 | Shortest word of the product title added to the stock search keywords. |
| `media_settings.stock_video_min_duration_sec` | int | 5 | Shortest stock video kept from a Pexels search, in seconds. |
| `media_settings.stock_video_max_duration_sec` | int | 20 | Longest stock video kept from a Pexels search, in seconds. |
| `video_settings.base_font_height_percent` | float | 0.05 | Caption line height as a fraction of frame height, before `font_size_scale`; also sizes the space the visual band leaves for captions. |
| `video_settings.fallback_image_top_percent` | float | 0.15 | Image top position used when a profile tuned for video positioning renders images only. |
| `video_settings.fallback_image_width_percent` | float | 1 | Image width used in that same case. |
| `video_settings.image_loop` | int | 1 | FFmpeg `-loop` value for each still image input. |
| `video_settings.max_image_input_edge` | int | 2560 | Longest edge, in pixels, an image or video input may enter assembly with; larger inputs are scaled down first, which bounds memory. 0 turns the bound off. |
| `video_settings.beat_snap` | mapping | off; on in the bundled config | Move each visual cut to the nearest music beat within `window_ms` (150), keeping every segment at `min_visual_segment_duration_sec` and lengthening only stills. Needs librosa, from the optional `beats` group (`poetry install --with beats`); without it this warns and does nothing. See [Beat snapping](video-producer.md#beat-snapping). |
| `video_settings.image_curation` | mapping | off; on in the bundled config | Judge each scraped image for seller-added text and drop text-heavy ones while enough clean images remain: `enabled`, `max_text_share` (0.15), `min_clean_images` (3), `model` (`gemini-2.5-flash`). See [Image curation](video-producer.md#image-curation). |
| `video_settings.lead_with_listing_video` | bool | off; on in the bundled config | Open a product render on the listing's own video, the first scraped clip. See [Listing video first](video-producer.md#listing-video-first). |
| `video_settings.graphics` | mapping | off (bundled on) | Step cards on a topic render with a step list (REQ-VID-124): `enabled`, `min_sec` (1.5, a shorter card is skipped), `max_sec` (6.0, longest a card stays), `max_path_words` (4, a longer menu path keeps its end after "..."), `y_percent` (0.28, the hook's place), `counter_size_factor` (0.55) and `path_size_factor` (0.7) of the caption base font, `max_width_fraction` (0.78), `font_color`, `box_color`, and `layouts` (REQ-VID-153: `centred` stacks the counter over the path in the middle, `left` starts both lines at the left edge of `max_width_fraction`, pulled left when a line would cross the right edge but never further than centred, `inline` draws "counter: path" as one line, stacking a card whose line can't fit; each video draws one from a hash of its product id, and a one-entry list turns the rotation off; the model default is `[centred]`, the bundled list `[centred, inline]`), and `checklist` (off; REQ-VID-164: at the step the step list names a common mistake at, "Don't" and "Do" lines after the step's card, or in place of it when the step is too short for both, and none when a line is wider than the frame, with `checklist_dont_label`, `checklist_do_label`, `checklist_dont_color` and `checklist_do_color`; turning it on also makes the step-list call ask for the two short lines). A step whose narration can't be found in the transcript gets no card. Cards need the word timings the pycaps caption engine writes, so an FFmpeg-engine render draws none, and a render that draws step screens (`step_visuals`) draws no cards. |
| `video_settings.step_visuals` | mapping | off (bundled on) | A screen per step on a topic render with a step list (REQ-VID-123): `enabled`, `opening_max_sec` (3.0, longest the opening stock plays before the start screen), `short_labels` (off, bundled on: the step list gives a step with no menu path a label of at most four words, shown on its screen and in the recap instead of the action sentence), `recap_sec` (2.5, shortest time the closing recap of every step's path and the result holds, unless that would leave the last step under a second; it starts where the spoken recap starts when that is earlier). Each step shows a mockup with its exact menu labels from the start of the sentence that first names it to the next step's; a screen the step list doesn't name gets a blank title rather than a guessed one; a render where any step's narration can't be found keeps its stock visuals. A render that draws screens draws no step cards. Needs the pycaps engine's word timings, like the cards. |
| `video_settings.pad_color` | string | `black` | Colour of the padding around a visual that doesn't fill the frame. |
| `video_settings.subtitle_box_border_width` | int | 5 | Border width, in pixels, of the box behind FFmpeg-drawn captions. |
| `video_settings.music_claim_ceiling_sec` | float | 60 | When a render with background music runs longer than this, the producer logs a warning naming the length, the ceiling and the music source, and records `over_music_claim_ceiling` in the run state. YouTube blocks a Short over one minute that carries a Content ID claim. 0 turns the check off; it never fails the render. |
| `video_settings.verification_probe_timeout_sec` | int | 30 | Timeout of the `ffprobe` calls that inspect inputs and verify the output. |
| `video_settings.inter_product_delay_min_sec`, `video_settings.inter_product_delay_max_sec` | float | 1.5, 4.0 | Range of the random pause between products in the producer's `--batch` mode. |

</details>

<details>
<summary><strong>3. Video Settings</strong></summary>

### 3. Video Settings

```yaml
video_settings:
  # Output specifications
  resolution: [1080, 1920]           # Width x Height (9:16 aspect ratio)
  frame_rate: 30                     # Frames per second
  output_codec: "libx264"            # Video codec
  output_pixel_format: "yuv420p"     # Pixel format for compatibility
  
  # Duration controls
  min_visual_segment_duration_sec: 0.1 # Minimum segment duration
  
  # Visual positioning
  image_width_percent: 0.9           # Image width as a fraction of the frame (0.0-1.0)
  image_top_position_percent: 0.15   # Top edge as a fraction of frame height
  
  # Transitions
  transition_duration_sec: 0.5       # Crossfade transition duration
  
  # Quality settings
  video_duration_tolerance_sec: 1.0  # Acceptable duration variance
```

`video_settings` refuses a key it does not know, with an error naming it, and so do `disclosure_overlay` and the nested `subtitle_settings` blocks `pycaps`, `safe_zone` and `two_part_subtitles`.

</details>

<details>
<summary><strong>3.1. Overlay Settings (Disclosure, Hook and Upper Line)</strong></summary>

### 3.1. Overlay Settings

Three text overlays are burned into the frame by the assembler, all nested under `video_settings`. They are drawn in a fixed order: subtitles first, then the hook, then the upper line, then the disclosure, so the disclosure always stays on top of the z-order.

**Disclosure overlay** — the persistent FTC affiliate marker. Required for affiliate content; disable only for non-affiliate renders.

```yaml
video_settings:
  disclosure_overlay:
    variants:                    # Overlay text and caption token per voice language
      en: "#ad"
      es: "#publi"
    text: "#ad"                  # For a language with no variant
    language: null               # Unset: the TTS voice's language_code (en-US -> en); a different one warns
    position: "top-right"        # top-left, top-right, bottom-left, bottom-right
    size_factor: 0.45            # Font size as a fraction of the subtitle font (0.2-1.0)
    font_color: "white"
    outline_color: "black"
    outline_thickness: 3         # 0 disables the outline
    background_enabled: true     # Semi-transparent box behind the text
    background_color: "black@0.5"  # FFmpeg color@alpha
    margin_x_percent: 0.04       # Distance from the horizontal edge (0.0-0.5)
    margin_y_percent: 0.12       # Distance from the vertical edge (0.0-0.5)
```

Every render with a material connection carries the overlay; a render without one carries none. There is no switch to turn it off, and a render whose filter chain can't take the overlay fails rather than ship without it. `text` is also the caption's leading disclosure: the producer records it in the metadata files and the publisher reads it from there. A product scheduled from `data.json` alone, with no metadata file, leads with `#ad` rather than the configured token when it discloses.

`size_factor` sits slightly under the FTC's 50-60% guidance band because the corner placement is tighter than a full-width caption; the rendered font is floored at 8px so a small subtitle base can't produce an illegible disclosure. `margin_y_percent` clears the YouTube Shorts top header and the TikTok username strip.

**Upper line** — a static line held above the visual for the whole video: the affiliate link, the public link-in-bio page, or a fixed line of text.

```yaml
video_settings:
  upper_line:
    enabled: false               # Off by default
    source: "affiliate_link"     # affiliate_link | link_in_bio | custom
    custom_text: ""              # Used when source is custom
    link_in_bio_url_env_var: "LINK_IN_BIO_URL"
    size_factor: 0.55            # Fraction of the subtitle font size
    vertical_position: 0.16      # Top edge; clears the 14% header band
    font_color: "white"
    outline_color: "black"
    outline_thickness: 3
    background_enabled: true
    background_color: "black@0.5"
    max_chars: 60                # Trimmed on a word boundary
```

The two-part subtitle system renders a line of its own, but only under the FFmpeg engine: pycaps has a single caption track and no static element, so a profile that switched engines lost the line with one debug line. This one is a `drawtext` overlay like the disclosure, so it survives both engines, the pycaps burn that composes over the assembler's output, and the FFmpeg caption fallback. When it draws a line, two-part's upper line is turned off so the text is not drawn twice under FFmpeg; the lower, voiceover-synced half is unaffected. The two are not equivalent, so the swap is visible: every bundled two-part profile shows its line only during the CTA moments (`use_full_duration: false`) while this one is held for the whole clip, and there is no `prefix_replace`, so a profile that displayed `Product: …` shows the raw text. The text can change too: two-part reads `SUBTITLE_BUSINESS_URL` ahead of any product field, so an installation that sets it is showing its bio page there — and the shipped `source: affiliate_link` substitutes the product's link. Use `source: link_in_bio` to keep the same address. It is also drawn one size smaller (`size_factor` 0.55 against two-part's `font_size_scale` 0.7) at a fixed height, rather than tracking the image per segment, and a configured `two_part_subtitles.upper_line.custom_url` is dropped along with the rest. When the source resolves to nothing, or to a link too long to show without cutting it mid-address, two-part keeps its line and nothing changes.

`source: link_in_bio` reads the address from the environment and never from this file, since the public config ships no account-specific value and the link-in-bio module itself carries OAuth credentials rather than a public URL. Set `LINK_IN_BIO_URL` in `.env`. `SUBTITLE_BUSINESS_URL`, which the two-part upper line has read since it shipped, is used as a fallback, so an installation already showing its bio page needs no second variable.

A source that resolves to nothing renders no line and logs which: a topic render has no affiliate link, and an installation that has not set the bio URL has no bio page. The alternative is an empty background box over the visual.

`max_chars` bounds characters, not width, so the line is refused separately when its *estimated* width exceeds 95% of the frame. The estimate is not the rendered width: it overshoots lowercase URLs and undershoots capitals even after the uppercase weighting, so the real ceiling runs roughly 85% to 100% of the frame depending on case — drawtext does not wrap and this filter centres the text, so an over-wide line is clipped at both ends rather than running off one. At the default `size_factor` that is roughly 30 characters. A shortened affiliate link fits; a full `/dp/` URL with a tag does not, and is skipped with its measured width in the log. Shorten the link, lower `size_factor`, or use `source: custom`.

The image below is fitted into the rows the line leaves, so it moves down by the line's height plus a gap; the caption block is unchanged. A profile overrides any subset of these fields with its own `upper_line:` block, deep-merged onto the global one.

**Reply card** — the comment a reply video answers (REQ-CNT-176), drawn over the opening in place of the hook overlay.

```yaml
video_settings:
  reply_card:
    enabled: true          # Draw the card on a reply video
    duration_sec: 3.0      # How long it is held (0.5-6.0)
    show_author: false     # Draw the commenter's handle above the text
```

The comment wraps at a fixed font size (`size_factor`, default 0.9 of the subtitle font) within `max_width_fraction` (0.86) of the frame and is cut to `max_lines` (2) with an ellipsis rather than shrunk, each line on a box in `background_color` (`black@0.6`) at `margin_y_percent` (0.3) from the top. With `show_author` off, a viewer's handle is never drawn. Only a reply record draws a card.

**Hook overlay** — a short headline held on the opening seconds to win the scroll-past decision.

```yaml
video_settings:
  hook_overlay:
    enabled: true                # Bundled config enables it; the model default is false
    duration_sec: 1.5            # How long the hook is held (0.5-3.0)
    size_factor: 1.1             # Font size as a multiple of the subtitle font (1.0-2.5)
    font_color: "white"
    outline_color: "black"
    outline_thickness: 6
    background_enabled: false    # Outline alone usually reads better here
    background_color: "black@0.5"
    margin_y_percent: 0.28       # Distance from the top of the frame (0.0-0.5)
    max_words: 7                 # Word budget, also passed to the headline prompt (3-12)
    max_width_fraction: 0.78     # Max width of one line as a fraction of the frame (0.5-1.0)
    max_lines: 2                 # Wrap limit before the font shrinks to fit (1-2)
```

The overlay text is an authored headline generated separately from the spoken script, so the hook does not repeat the first caption line; when no headline is available it falls back to the script's first sentence. `max_words` does double duty: it is the cap applied to the generated headline and the budget the headline prompt asks for, so raising it changes what the model writes rather than only truncating afterwards.

Fitting is automatic. Text wraps to at most `max_lines` lines, each kept within `max_width_fraction` of the frame width, and the font shrinks when wrapping alone cannot fit. Text that still does not fit at the minimum size is ellipsized and logged. Because the hook is centred, `max_width_fraction: 0.78` leaves roughly an 11% margin on each side, clearing the platform side insets.

**Bundled config differs from the model defaults** for the hook, the same pattern used by the subtitle engine. The Pydantic defaults (`enabled: false`, `size_factor: 1.35`, `max_width_fraction: 0.9`) apply when constructing settings programmatically without YAML; `config/video_production.yaml` ships the tuned values above.

**Cold-open looks** — what each cold-open variant changes in the render (REQ-VID-169). Off by default.

```yaml
video_settings:
  cold_open_looks:
    enabled: false               # Off: every variant renders alike
    looks:                       # One entry per name in cold_open_variant_pool
      mid_zoom_title_card: {pre_motion: true, title_card: true}
      static_title_card: {pre_motion: false, title_card: true}
      pre_motion_only: {pre_motion: true, title_card: false}
```

`pre_motion: true` gives the first image its settle-zoom over every profile; `false` holds it still, with no still-motion move (it sets `first_image_static`). `title_card: false` hides the hook overlay; `true` leaves it as configured. With the switch on, a pool name with no look fails the config load.

</details>

<details>
<summary><strong>3.2. Narrator Identity</strong></summary>

### 3.2. Narrator Identity

`narrator_identity` in `config/video_production.yaml` pins what every render of a content kind keeps the same ([design 0031](../design/0031-narrator-identity.md)). It has three kinds: `product`, `topic`, and `commentary`, a topic marked `kind: commentary` or `kind: correction`, and a reply video. Every field is optional, and the bundled config leaves every kind empty. An installation sets its own in `config/video_production.private.yaml`.

| Field | Type | Effect |
|---|---|---|
| `voice_profile` | str | The `tts_config` voice profile for every render of the kind: sets the pinned default and empties the pool. `--voice-profile` still wins (REQ-CNT-168). |
| `signoff` | str | Spoken on every render, whatever `signature.enabled` and `use_rate` say, and inserted right before the CTA when the model leaves it out (REQ-CNT-169). |
| `sting` | object | Replaces `audio_settings.signature_sting` for the kind; same fields. |
| `music_files` | list[path] | Local beds drawn from instead of the provider chain. |
| `music_queries` | list[str] | The music providers' search queries, used when `music_files` is empty. |
| `music_library` | bool | Draw from `audio_settings.music_library`, least recently used first within the mood; excludes `music_files` and `music_queries`. Without a library the config is refused. Default `false` (REQ-CNT-208). |
| `music_mood` | str | The kind's mood in the library; must be one the manifest lists. Unset uses its `default_mood`. |
| `caption_template` | str | The pycaps template for every render of the kind, instead of drawing from `template_pool`. A video profile that sets its own pycaps template still wins. |
| `virtual` | bool | The narrator is synthetic: the kind's narrator text gains a rule against claiming a physical act, and the script step retries a script with a first-person claim of one about the product (bought, held, tried, tested, unboxed, wore, has been using, took it somewhere), whatever the lint setting, then ships it without the claiming sentence; the fact check's revision may not add one either. First-person research and statistics pass. Default `false`; not a pinned dimension (REQ-CNT-173, [design 0033](../design/0033-virtual-narrator.md)). |
| `opening` | string | `claim_first` adds a rule to the kind's narrator text: open with the take's claim as the first sentence, with one concrete number or name from the detail where it has one, and no greeting or setup before it. Default unset (REQ-CNT-186, [design 0041](../design/0041-signature-style-and-series.md)). |
| `self_intro_patterns` | list | Case-insensitive regular expressions; a script whose first sentence matches one is retried as a soft check, and when every attempt matches, one such draft ships after a lint near miss would have, without a fallback model. Anchor with `^\W*` so a leading quote doesn't hide a greeting; a signature opener (REQ-CNT-153) is part of the first sentence. An entry that isn't a valid regex fails config loading. Default empty (REQ-CNT-187). |
| `title_card` | bool | `false` renders the kind without the hook title card (`video_settings.hook_overlay`); unset leaves that setting as it is. Default unset (REQ-VID-166). |
| `motif` | block | `{path, at, volume_db, max_sec}`: a clip mixed under the first spoken word and the turn sentence's first word (`at`, default both), cut to `max_sec` (default 1.5) with a short fade, at `volume_db` (default -14). The turn comes from `script_structure` labels; without them, or when they were made for a script edited since, the turn copy is skipped. Without word timings, which only the pycaps caption engine writes, or with a missing file, nothing is mixed. Default unset (REQ-CNT-192). |
| `running_bits` | list | Recurring bits, each `{id, hint, cues}` (`cues` needs at least one entry). While the cap allows, the script prompt offers the hint of the bit used longest ago; a script containing one of its cues (any case) counts as a use, recorded as `running_bit` in the render-choices row. Default empty; not a pinned dimension (REQ-CNT-188). |
| `running_bit_cap` | block | `per_batch` (default 1): uses allowed since the producer or batch process started; `min_gap` (default 2): products of the kind, by each product's latest render, needed after the last use before another offer. |

`script_structure` in `config/video_production.yaml` sets timing targets for a kind's scripts ([design 0041](../design/0041-signature-style-and-series.md)), with the same three kinds. Every kind ships disabled.

| Key | Type | Effect |
|---|---|---|
| `enabled` | bool | Ask the script prompt for the shape rules, label the turn and first-payoff sentences with a small call to the script model, estimate their starts and log a miss. Default `false` (REQ-CNT-189). |
| `turn_by_sec`, `payoff_by_sec`, `signoff_max_sec` | float | Targets in seconds; unset means no target. |
| `turn_by_sentence` | int | The latest sentence position for the turn, the opening line being 1; a labelled turn that falls later is logged and recorded as a miss. A whole number of 1 or more; unset (the default) means no target (REQ-CNT-199, [design 0042](../design/0042-distribution-experiments.md)). |
| `wpm` | float | Words a minute for the estimate before voicing. Default 150, a generic rate; set the voice's measured rate. |
| `setup` | string | `any` (default) or `misconception`, which asks for the background framed as what most people believe. |
| `no_recap` | bool | Ask for no summary before the closing question. Default `false`. |
| `variants` | mapping | Named target overrides (the seconds targets and `turn_by_sentence`); one is drawn per product and recorded as `structure_variant` in the render-choices row, where the variety report counts it (REQ-CNT-191). |

`series` in `config/video_production.yaml` names recurring series ([design 0041](../design/0041-signature-style-and-series.md)); the bundled config has none. A topic joins one with `series`, `claim` and `verdict`; a topic naming a series the config doesn't define, or a verdict outside its `verdicts`, stops the render when its config is made (REQ-CNT-193).

| Key | Type | Effect |
|---|---|---|
| `title_prefix` | string | Starts the title and the platform captions. |
| `opening_line` | string | The script's first sentence, with `{claim}` filled in. |
| `verdicts` | list | The labels a topic's `verdict` must be one of. Quote labels such as `"YES"`, `"NO"`, `"TRUE"` and `"FALSE"`: YAML reads them unquoted as booleans, and config loading refuses them. |
| `verdict_beat` | block | The stamp card on the verdict sentence (REQ-VID-167): `enabled` (default false), `colours` (`text` and `background` FFmpeg colours; a missing key takes the hook overlay's), `duration_sec` (1.5), `size_factor` (2.5, a multiple of the narration caption font) and `y_percent` (0.35, the card's top edge as a fraction of the frame height). |
| `numbering` | string | `none` (default) or `episode`, which requires `queue_file`. |
| `serial` | bool | Episodes are meant to be watched in order. Default `false`. |
| `queue_file` | path | The claim queue CSV. |
| `credit_commenter` | bool | Name the topic's `credit` on screen while the claim is spoken (REQ-VID-168). Default `false`. |
| `credit_line` | block | The credit's look: `format` (`Suggested by {credit}`; must contain `{credit}`), `colours` (`text`, `background`; a missing key takes the hook overlay's), `size_factor` (0.9 of the narration caption font) and `y_percent` (0.62, above the captions). |
| `groups` | block | Where a live episode is grouped (REQ-PUB-169): `youtube_playlist_id` (the YouTube leg joins it on upload, through the provider's per-post playlist field), `tiktok_playlist` and `instagram_link`, which the provider has no call for, so the delivery sweep logs each as a manual step once per leg, with the leg's URL once it reports one (a TikTok leg that never does is logged when the whole post is published); see the publisher reference. |

`title_prefix`, `opening_line`, `numbering` and `queue_file` are in effect (REQ-CNT-194, REQ-CNT-195): the script opens on the opening line, inserted when the model's draft doesn't; the title and the captions start with the prefix and, under `numbering: episode`, the episode number; the claim queue CSV (`id, claim, verdict, sources, status, episode, output_id, post_id`, matched by `claim`; a spreadsheet's UTF-8 BOM is fine) gets the episode number at the script step and `rendered` with the output id when the render succeeds, under a file lock. A row already `scheduled` or `live` keeps its status; a missing queue, a row with more cells than the header, or a read or write error logs a warning and changes nothing, never failing the render. With `verdict_beat.enabled` and a topic `verdict`, the script step names the sentence that states the verdict (one extra script-model call), and the render shows the label from that sentence's first spoken word (never before the hook overlay ends), or from the label's first spoken mention after the opening line when no sentence was named or the script changed since. With neither, or without word timings (which only the pycaps caption engine writes), the card is skipped and the skip is logged. With `credit_commenter` and a topic `credit`, the render shows the credit as a boxed lower-third line from the claim's first spoken word to its last, found at the opening line's `{claim}` slot; without the slot or word timings, the line is skipped and the skip is logged. `serial` validates and does nothing yet.

The variety report marks a pinned dimension (the voice, the caption template, a single music file) as pinned and leaves those renders out of its dominance alert (REQ-CNT-170).

</details>

<details>
<summary><strong>4. Audio Settings</strong></summary>

### 4. Audio Settings

```yaml
audio_settings:
  # Per-track gain offsets applied at the mix (in decibels)
  voiceover_volume_db: 3.0           # Voiceover gain
  music_volume_db: -24.0             # Background music gain

  # Mixing
  audio_mix_duration: "first"        # Track whose length sets the mix length

  # Fades
  music_fade_in_duration: 2.0
  music_fade_out_duration: 3.0

  # Voice-keyed ducking, off by default. Depth is a function of how far the
  # narration sits above the threshold; the bundled config carries a table
  # of measured attenuations.
  music_ducking_enabled: false
  music_ducking_threshold: 0.1
  music_ducking_ratio: 4.0
  music_ducking_attack_ms: 20.0
  music_ducking_release_ms: 300.0

  # Music lift, off by default (REQ-CNT-178, design 0038): music at
  # gap_volume_db between voice lines and a voice-keyed duck at the lift's
  # threshold and ratio under them, in place of music_volume_db and the
  # music_ducking_* depth.
  music_lift:
    enabled: false
    gap_volume_db: -10.0
    duck_threshold: 0.05
    duck_ratio: 6.0

  # Music library, unset by default (design 0048): see "Music library" below.
  music_library: null

  # Final loudness normalization (EBU R128), on by default
  loudness_normalization_enabled: true
  loudness_target_lufs: -14.0
  loudness_true_peak_db: -1.5   # the AAC encode adds about 0.2 dB
  loudness_range_lu: 7.0

  # Output rate, applied whether or not the loudness pass runs
  output_audio_sample_rate: 48000

  # Recurring audio mark, mixed through the same amix and loudnorm as the
  # music. "start" places it offset_sec into the narration; "end" finishes
  # it offset_sec before the narration ends, under the closing line. A
  # missing file warns and mixes nothing. null = none.
  signature_sting: null
  # signature_sting: {path: "assets/audio/sting.wav", position: "start",
  #                   offset_sec: 0.0, volume_db: -6.0}

  # Sparse sound effects, on in the bundled config: the first frame under the hook
  # headline (hook), the sentence after the hook (reveal) and the last
  # sentence (cta), at most max_per_10_sec keeping cta, then reveal, then
  # hook, never in a word's first 100 ms. reveal and cta need the Whisper
  # transcript (pycaps engine); without it only the hook plays. Pools are
  # local files, drawn per product; a missing file is skipped with a warning.
  # The bundled pools are CC0 effects under static/sfx (static/sfx/SOURCES.md).
  sound_effects:
    enabled: true
    level_db: -15            # relative to the voice
    max_per_10_sec: 2
    hook: ["static/sfx/hook/hook-614084.mp3", ...]   # five per pool bundled
    reveal: ["static/sfx/reveal/reveal-776016.mp3", ...]
    cta: ["static/sfx/cta/cta-644946.mp3", ...]

  # Polish on the voiceover before the mix; the code default is off and the
  # bundled config turns it on. The stages run
  # in this order; deess_intensity 0, air_shelf_db 0 or limiter false drop
  # theirs. The limiter's ceiling is -1 dBFS, with alimiter's auto-level
  # (a fixed +1 dB) off. Captions
  # are transcribed from the TTS file, so they don't hear it.
  voice_chain:
    enabled: true
    highpass_hz: 80
    harsh_cut_hz: 3000          # a peaking cut, one octave wide (t=o:w=1)
    harsh_cut_db: -2
    compressor_threshold_db: -18
    compressor_ratio: 3
    compressor_attack_ms: 5
    compressor_release_ms: 80
    deess_intensity: 0.4
    air_shelf_hz: 9000
    air_shelf_db: 1.5
    limiter: true
```

**Music library.** `music_library` names a folder of cleared tracks that a content kind draws from when its narrator identity sets `music_library: true` (REQ-CNT-207 to REQ-CNT-211). The folder's `library.yaml` holds `default_mood` and `tracks`, each `{file, mood, license, attribution, license_url, gain_db}`; `file` is relative to the folder, `mood` is one word, `license` is read like a provider track's (`by`, `cc0`, a Creative Commons URL), and `license_url` and `gain_db` are optional. A missing file, a path outside the folder, a licence outside `allowed_music_licenses`, a default mood with no track, or an identity whose `music_mood` the manifest lacks refuses the config.

| Key | Type | Effect |
|---|---|---|
| `path` | path | The library folder; relative to the project root. |
| `track_lufs` | float | The loudness each track is brought to before `music_volume_db` (or the lift's gap level) applies. Measured once per file with FFmpeg's `loudnorm` and cached in `.loudness.json` beside the manifest; a track's `gain_db` replaces the measurement. Default -20. |
| `mood_from_script` | bool | A model picks the mood from the script, out of the manifest's moods; an answer outside them, or a failed call, keeps the kind's mood. Default `false`. |
| `mood_model` | str | The model for that pick; empty uses the first of `llm_settings.models`. |

Within the mood, the track whose last use in `render_choices.jsonl` (its `music_track` field) is oldest plays, a never-used track first, ties by file name; kinds that share the library share the rotation. `--music-track` names one track for a run. The run's `music_choice.json` records the track, its attribution and licence, the mood, where the mood came from (`kind`, `default`, `script` or `override`) and the gain.

Five keys this block used to list do not exist on `AudioSettings` and never
did: `voiceover_volume_boost_db`, `music_volume_boost_db`, `music_min_volume_db`,
`music_fade_in_sec` and `music_fade_out_sec`. The fade keys are spelled
`music_fade_*_duration`, and `audio_mix_duration` ships as `"first"`, not
`"longest"`.

</details>

<details>
<summary><strong>5. Subtitle Settings (Unified System)</strong></summary>

### 5. Subtitle Settings (Unified System)

ContentEngineAI uses a unified subtitle positioning system that simplifies configuration while providing powerful content-aware positioning capabilities.

```yaml
subtitle_settings:
  enabled: true

  # Unified Positioning
  anchor: "below_content"            # Positioning anchor: top, center, bottom, above_content, below_content
  margin: 0.04                       # Margin as fraction of frame height (0.0-0.5)
  content_aware: true                # Automatically adjust position based on visual content
  horizontal_alignment: "center"     # Text alignment: left, center, right

  # Style Presets (5 production-ready presets)
  style_preset: "modern"             # Style preset: minimal, modern, bold, animated, random
  font_size_scale: 1.0              # Font size multiplier (0.5-2.0)

  # Text Formatting
  max_line_length: 30                # Maximum characters per line
  max_duration: 2.5                  # Maximum duration for subtitle segments (seconds)
  min_duration: 0.6                  # Minimum duration for subtitle segments (seconds)
  phrase_breaks: true                # FFmpeg engine: end a caption at a phrase boundary

  # Randomization Options (for 'random' preset)
  randomize_fonts: false             # Use random font selection from curated collection
  randomize_colors: false            # Use random coordinated color combinations
  randomize_effects: false           # Use random animation effects

  # Manual Overrides (Optional)
  selected_font: null                # Override font selection (font family name)
  selected_color_pair: null          # Override color pair selection

  # Advanced Positioning (Optional Override)
  custom_position:                   # Custom position override (advanced users)
    x: 0.5                          # Horizontal position (0.0-1.0 fraction)
    y: 0.8                          # Vertical position (0.0-1.0 fraction)
```

#### Positioning Anchors

- **`top`**: Position at the top of the frame with margin
- **`center`**: Position at the vertical center of the frame
- **`bottom`**: Position at the bottom of the frame with margin
- **`above_content`**: Position above visual content (content-aware)
- **`below_content`**: Position below visual content (content-aware) - **Recommended**

#### Style Presets

- **`minimal`**: Clean, simple styling with no effects (Montserrat; Arial is only a system fallback)
- **`modern`**: Contemporary look with karaoke effect (Montserrat font, bold) - **Default**
- **`bold`**: High contrast styling with fade effect (Gabarito font, bold)
- **`animated`**: Karaoke highlighting, the strongest of the presets (Gabarito font, bold)
- **`random`**: Deterministic randomization with product-specific fonts, colors, and single effect from available pool

#### Two-Part Subtitle System

Enable dual independent subtitle lines for displaying static product information alongside timed voiceover subtitles:

```yaml
subtitle_settings:
  two_part_subtitles:
    enabled: false  # Enable dual subtitle lines

    # Upper line (static product info)
    upper_line:
      enabled: true
      source_field: "product_url"      # Field from data.json
      anchor: "above_content"          # Position anchor
      margin: 0.03                     # Spacing from content
      font_size_scale: 0.8            # Relative to main subtitles
      style_preset: "minimal"          # Style preset

    # Lower line (voiceover subtitles)
    lower_line:
      enabled: true
      anchor: "below_content"
      margin: 0.05
```

**Use Cases:**
- Display shortened affiliate links while showing voiceover subtitles
- Show product titles or custom text independently from speech
- Create two-line subtitle layouts with different styling

**Features:**
- Independent positioning, styling, and effect randomization per line
- Content-aware positioning for both lines
- Source field configuration for flexible data mapping
- Profile-specific configuration support
- **CTA-synchronized timing**: Upper line appears only during CTA moments

#### Further `subtitles.yaml` keys

Keys the examples above don't show. Defaults are the bundled values. The `subtitle_effects` keys apply only on the FFmpeg engine with an ASS preset that selects the effect; pycaps never reads them.

| Key | Type | Default | Effect |
|---|---|---|---|
| `subtitle_effects` | block | present | Timing and colours of the ASS animations (karaoke, pulse, bounce, glow, typewriter). |
| `subtitle_effects.karaoke_use_fill` | bool | true | `\kf` (progressive fill) when true, `\k` (instant switch) when false. |
| `subtitle_effects.karaoke_timing_min_ms`, `karaoke_timing_max_ms` | int | 20, 200 | Clamp on each word's karaoke time. Despite the names the unit is centiseconds, so the bundled values hold a word between 0.2 s and 2 s. |
| `subtitle_effects.karaoke_primary_color` | ASS colour | `&H0000FFFF` | Colour a word fills to as the sweep passes. |
| `subtitle_effects.karaoke_secondary_color` | ASS colour | `&H00000000` | Colour of a word before the sweep reaches it. |
| `subtitle_effects.karaoke_outline_color` | ASS colour | `&H00FFFFFF` | Replaces the preset's outline colour while karaoke runs. |
| `subtitle_effects.pulse_duration_factor` | int | 500 | Grow and shrink time of the pulse, each segment seconds times this in ms, capped at 1000 ms. |
| `subtitle_effects.pulse_scale_max`, `pulse_scale_normal` | int | 110, 100 | Scale percentage the pulse grows to and returns to. |
| `subtitle_effects.bounce_duration_factor` | int | 300 | Length of each of the three bounce steps, segment seconds times this in ms. |
| `subtitle_effects.bounce_rotation_max`, `bounce_rotation_min`, `bounce_rotation_rest` | int | 5, -5, 0 | Rotation in degrees of the three bounce steps. |
| `subtitle_effects.glow_duration_factor` | int | 400 | Time the outline takes to turn yellow and back, segment seconds times this in ms each way. The glow colour is fixed in code. |
| `subtitle_effects.typewriter_char_reveal_max_sec` | float | 0.1 | Longest time per character. The line starts visible, fades out over character count times that time (at most the segment's length), then fades back in; it isn't a per-character reveal. |
| `subtitle_effects.typewriter_min_timing_ms` | int | 50 | The typewriter fade is added only when the time per character exceeds this. |
| `subtitle_effects.typewriter_max_reveal_ms` | int or null | 250 | Makes the typewriter effect a fade-in from invisible of at most this many ms, the per-character time times the length when that is shorter; 0 shows the line at once. Null keeps the uncapped effect described above, which fades out and back in over the whole segment. |
| `subtitle_effects.fade_duration_ms` | int | 250 | Fade-in length of the `fade` effect. |
| `subtitle_effects.fade_out_duration_ms` | int or null | 80 | Fade-out length of the `fade` effect; 0 is a hard cut, null uses `fade_duration_ms`. The last segment never fades out. |
| `text_rendering` | block | present | Line-width estimates for the ASS generator and the global caption safe zone. |
| `text_rendering.narrow_char_width_factor`, `wide_char_width_factor`, `space_char_width_factor` | float | 0.4, 1.2, 0.3 | Width of narrow characters (`iIjl|':;,.`), wide ones (`mwMWAGOQ`) and spaces relative to the average, when the FFmpeg engine wraps a script that has no word timestamps. |
| `text_rendering.safe_zone.min_x`, `max_x` | float (0-1) | 0.056, 0.833 | Left and right edges of the caption safe zone as a fraction of frame width. They clamp FFmpeg caption position and width and cap the pycaps caption width. A profile's `subtitle_settings.safe_zone` wins. |
| `text_rendering.safe_zone.min_y` | float (0-1) | 0.141 | Top edge of the safe zone as a fraction of frame height; it also sets the top of the image band and of the two-part layout. |
| `subtitle_segmentation` | block | present | Timing for the FFmpeg engine's script path, used when there are no word timestamps. |
| `subtitle_segmentation.fallback_segment_duration_sec` | float | 2.5 | A words-per-second estimate the script path replaces at once with the real rate from the voiceover length, so it changes nothing unless set to 0, which fails. |
| `subtitle_settings.subtitle_similarity_threshold` | float (0-1) | 0.70 | After a render, the script is compared with the caption text; below this ratio the result carries a warning. It never fails the run. |
| `subtitle_settings.font_size_percent` | float (0-1) | 0.075 | Font size as a fraction of frame height on the SRT burn path only; ASS takes its size from the preset, so with the bundled `subtitle_format: ass` it has no effect. |
| `subtitle_settings.pycaps.enable_ai_tagging` | bool | true | Lets a pycaps template's AI tagger rules call Gemini to pick the words to highlight. Without the Gemini key the rules do nothing and a warning is logged. |
| `subtitle_settings.pycaps.llm_model` | string | `gemini-2.5-flash` | Gemini model the AI tagger calls; read only when `enable_ai_tagging` is on. |
| `subtitle_settings.pycaps.ai_tag_prompt_override` | string | a recipe for concrete, information-dense words | Replaces the instruction of every AI tagger rule in the template. A template with no AI rule ignores it. |
| `subtitle_settings.pycaps.ai_tagging_on_error` | `skip` or `raise` | `skip` | On a Gemini error, `skip` leaves the segment untagged and carries on; `raise` hands the error to `fallback_policy`. |
| `subtitle_settings.pycaps.max_number_of_lines` | int | 2 | Most lines per caption segment, overriding the template. |
| `subtitle_settings.pycaps.max_width_ratio` | float (0-1) | 0.80 | Widest caption line as a fraction of frame width, overriding the template after the safe-zone clamp. |
| `subtitle_settings.pycaps.vertical_align_offset` | float (-1 to 1) or null | -0.20 | Places the caption block at `subtitle_settings.pycaps.vertical_align` (bundled `bottom`) with this offset, replacing the template's own alignment; null keeps the template's position. The image band is placed against it too. |
| `subtitle_settings.pycaps.caption_block_height` | float (0-0.5) | 0.12 | Estimated caption block height as a fraction of the frame; the assembler keeps the product image above it. pycaps doesn't read it. |
| `subtitle_settings.pycaps.mute_template_sound_effects` | bool | true | Drops the template's sound effects, such as the ding on each highlighted word. |
| `subtitle_settings.pycaps.phrase_breaks` | bool | true | Ends each caption segment at a phrase boundary within the template's `limit_by_chars` limits, instead of wherever the limit falls. |
| `subtitle_settings.pycaps.phrase_line_breaks` | bool | true | Breaks the lines inside a caption segment at a phrase boundary when the segment keeps its number of lines, instead of wrapping by width alone. |
| `subtitle_settings.pycaps.separate_segments` | bool | true | Keeps two caption segments out of the same frame. Where they overlap in time, both are cut at the next segment's start, but not before the outgoing segment has been on screen 0.2 s and its last word 0.1 s, and no later than the outgoing segment's end. Words of the incoming segment that started before that point start at it. Where that would leave the incoming segment under 0.1 s, the cut moves earlier, to no less than 0.1 s into the outgoing segment's last word; a pair that cannot give both segments 0.1 s is left alone. |
| `subtitle_settings.phrase_breaks` | bool | true (model default false) | FFmpeg engine: when a caption reaches its word, character, width or duration limit, it ends at the best phrase boundary that keeps at least two words, and the words after it open the next caption. False ends it where the limit falls. |
| `subtitle_settings.pycaps.max_entrance_sec` | float or null | 0.25 | Longest a template's entrance animation runs; a longer one is shortened, and 0 drops every entrance. Null keeps the template's timing. |
| `subtitle_settings.pycaps.max_exit_sec` | float or null | 0.08 | Longest a template's exit runs: a fade-out is shortened to it and any other exit animation is dropped, so the caption leaves with a hard cut. 0 drops every exit; null keeps the template's exits. |
| `subtitle_settings.repair_transcript` | bool | true | Repairs the Whisper transcript's text before either engine sees it: joins a lone percent sign to its number, drops a spoken currency unit after an amount with its sign, replaces a question mark with the script's punctuation where the script ends that word in other punctuation, and captions the script's words where the transcript changed a number, such as two spoken numbers merged into one numeral. |
| `subtitle_settings.timing_smoothing` | block | on | Adjusts Whisper word timings before either engine sees them; timings from the Google STT fallback are left alone. |
| `subtitle_settings.timing_smoothing.lead_sec` | float | 0.04 | Shows each word this many seconds before it is spoken. |
| `subtitle_settings.timing_smoothing.hook_lead_sec`, `hook_lead_word_count` | float, int | 0.20, 3 | Extra lead for the first words of the script; 0 turns it off. |
| `subtitle_settings.timing_smoothing.min_word_sec` | float | 0.12 | Shortest time a word stays up. |
| `subtitle_settings.timing_smoothing.gap_merge_sec` | float | 0.08 | A gap shorter than this between two words is closed, which stops flicker. |
| `subtitle_settings.timing_smoothing.hold_last_sec` | float | 0.20 | Keeps the last word of each segment up this much longer. |

</details>

<details>
<summary><strong>6. CTA Detection Configuration</strong></summary>

### 6. CTA Detection Configuration

CTA (Call-to-Action) detection enables synchronized display of promotional content (like affiliate links) during relevant voiceover moments.

```yaml
cta_detection:
  # Minimum total duration for CTA windows
  # If detected CTA < this value, falls back to full video duration
  min_cta_duration: 0.5              # seconds

  # Fallback duration when voiceover unavailable
  fallback_duration: 9999.0          # seconds (effectively full duration)

  # CTA keyword detection
  keywords:
    - "link"
    - "bio"
    - "check out"
    - "visit"
    - "follow"
    - "share"
    - "like"
    - "subscribe"
    - "click"
    - "tap"
    - "swipe"
    - "purchase"
    - "buy"
    - "shop"
    - "get"

  # Matching behavior
  case_sensitive: false              # Case-insensitive keyword matching
  merge_gap_threshold: 0.5           # Merge CTA segments within 0.5s
```

**Use Cases:**
- Display affiliate links only when user hears "check out the link in bio"
- Show promotional URLs during relevant voiceover moments
- Synchronize calls-to-action with speech patterns

**How It Works:**
1. Analyzes lower subtitle text for CTA keywords
2. Detects timing windows where keywords appear
3. Merges nearby segments (within `merge_gap_threshold`)
4. Displays upper subtitle only during detected windows
5. Falls back to full duration if total CTA time < `min_cta_duration`

</details>

<details>
<summary><strong>7. TTS (Text-to-Speech) Configuration</strong></summary>

### 7. TTS (Text-to-Speech) Configuration

**Location**: `config/subtitles.yaml` (under `tts_config` section)

**Note**: The bundled config's current default TTS path is Gemini voice profiles, selected by voice name (Charon, Puck, etc.), configured under `tts_config.voice_profiles`. See [docs/explanation/tts-voice-profiles.md](../explanation/tts-voice-profiles.md). The `google_cloud` (Chirp 3 HD) and `coqui` schema below is the underlying provider config those profiles build on and the fallback path.

```yaml
tts_config:
  # Provider priority order (first = primary)
  provider_order: ["google_cloud"]   # "coqui" needs extra installs; see below

  # Google Cloud TTS settings
  google_cloud:
    model_name: "en-US-Chirp3-HD"
    language_code: "en-US"

    # Voice selection criteria (priority order)
    voice_selection_criteria:
      - { language_code: "en-US", name_contains: "Chirp3", ssml_gender: "FEMALE" }
      - { language_code: "en-US", name_contains: "Chirp3", ssml_gender: "MALE" }
      - { language_code: "en-US", name_contains: "Neural2", ssml_gender: "FEMALE" }

    # Speech parameters
    speaking_rate: 1.0               # Speech rate (0.25-4.0)
    pitch: 0.0                       # Pitch adjustment (-20.0 to 20.0)
    volume_gain_db: 0.0              # Volume adjustment
    api_timeout_sec: 60

  # Coqui TTS settings (local). Kept so the config side of re-enabling stays a
  # one-line change, but coqui-tts is not installed by default and "coqui" is
  # not in provider_order. Re-enabling also needs transformers <5 and torchcodec
  # from the PyTorch CPU index. See docs/guides/troubleshooting.md.
  coqui:
    model_name: "tts_models/en/ljspeech/vits"
    speaker_name: null               # For multi-speaker models
```

#### Voice profiles and further TTS keys

A voice profile is a named preset under `tts_config.voice_profiles`. One is chosen per render in this order: `--voice-profile`, a pick from `voice_profile_pool` seeded by the product id, `default_voice_profile`, then a seeded pick from all profiles. A `gemini` profile is tried through Gemini TTS first and falls back through `provider_order` with its markup stripped; a `google_cloud` profile overrides the Google Cloud voice, rate and pitch. A pinned profile (from `--voice-profile` or `default_voice_profile`) doesn't fall back unless `pinned_voice_fallback` is on: its failure fails the render.

| Key | Type | Default | Effect |
|---|---|---|---|
| `tts_config.voice_profiles_enabled` | bool | true | When false, no profile is used: the plain `google_cloud` voice criteria, rate and pitch apply, with no markup. |
| `tts_config.default_voice_profile` | string | `charon_varied` | Profile used when no flag or pool picks one. An unknown name logs a warning and falls back to a pick from all profiles. |
| `tts_config.voice_profile_pool` | list | empty | Profiles to pick from per product. Unknown names are dropped, and if none remain no profile is used; `default_voice_profile` is not consulted. |
| `tts_config.pinned_voice_fallback` | bool | false | When false, a pinned profile that fails on its own provider, or lacks its provider key, fails the render with an error naming the profile and the cause; no other provider or voice is tried. When true, it falls back through `provider_order`. A pooled or random pick always falls back. |
| `tts_config.send_style_prompt` | bool | false | Send a Gemini profile's `style_prompt` in the Cloud TTS request's `prompt` field on models that take one (`gemini-2.5-flash-tts`, `gemini-2.5-pro-tts`), only when it ends in a colon; the text stays the script alone. No bundled profile's prompt ends in one. |
| `tts_config.performed_delivery.enabled` | bool | false | Write a delivery plan beside each script with one extra script-model call, check it before TTS, and voice it on a `gemini_api` profile (design 0040). |
| `tts_config.performed_delivery.max_events` | int | 4 | Most vocal events a plan may carry; one per segment at most. |
| `tts_config.performed_delivery.retry_on_invalid` | int | 1 | New attempts for a generated plan that fails its check before the render falls back to the profile's single style. |
| `tts_config.performed_delivery.placement_rules` | bool | true | Put the placement rules for vocal events in the plan prompt and reject a plan that breaks the checkable ones (REQ-CNT-196). |
| `tts_config.performed_delivery.forbidden_tags` | list | `<cough>`, `<throat-clearing>`, `<gasp>`, `<sigh>` | Tags left out of the plan prompt, with their placement rules and the prompt's example event, and refused in a plan. Each must be a performed-delivery tag. |
| `tts_config.performed_delivery.word_check` | bool | true | Transcribe each performed take and voice a segment whose words changed once more (REQ-CNT-197). Costs one Whisper run, two when a segment is re-voiced. |
| `tts_config.performed_delivery.style_suffix` | string | "No coughs, sighs, throat-clearing or other sounds the text doesn't contain." | Text added after every segment's style, and after the profile style when no plan is used, on the Gemini API voice. Use it to ask the voice not to add sounds no tag placed, such as coughs or sighs (REQ-CNT-200). Empty sends each style as written. |
| `tts_config.gemini_api.backend` | string | `gemini_api` | Where a `gemini_api` profile is voiced: `gemini_api` (the Interactions `endpoint` with an API key) or `vertex` (Vertex AI `generateContent` with a service account, design 0045). |
| `tts_config.gemini_api.vertex_credentials_env_var` / `vertex_location` | string | `GOOGLE_APPLICATION_CREDENTIALS` / `global` | For the `vertex` backend: the variable holding the service account key file's path (its project is billed) and the Vertex AI location, lowercase as Vertex AI names it (`global`, `us-central1`). |
| `tts_config.gemini_api.api_key_env_var` | string | `GEMINI_API_KEY` | Key for the Gemini API speech model a `gemini_api` profile uses; collected only when a profile sets that provider and the backend is `gemini_api`. Without it the profile is skipped and the provider order applies, or a pinned profile fails the render (`pinned_voice_fallback`). |
| `tts_config.gemini_api.endpoint` | string | the Gemini API Interactions URL | Endpoint the `gemini_api` profile posts to, one request per delivery segment. |
| `tts_config.gemini_api.api_timeout_sec` / `api_max_retries` / `api_retry_delay_sec` | number | 120 / 1 / 2 | Per-request timeout, retries after the first attempt, and seconds between them; a client error other than 429 is not retried. A segment that still fails fails the whole voice, which then falls back unless `pinned_voice_fallback` refuses it. |
| `tts_config.tts_normalisation.enabled` | bool | false (bundled true) | Rewrite the `units` and `lexicon` entries in the text sent to the voice only; the script file, state and captions keep the written form. |
| `tts_config.tts_normalisation.units` | mapping | empty | Unit spelling to spoken form (`mAh: milliamp hours`), applied only straight after a digit, with an optional space or hyphen between, never inside a word. |
| `tts_config.tts_normalisation.lexicon` | mapping | empty | Whole term to spoken form, for model names and codes. |
| `tts_config.google_cloud.api_max_retries` | int | 2 | Retries after the first synthesis attempt, for Google Cloud and Gemini TTS; a credentials error stops at once. |
| `tts_config.google_cloud.api_retry_delay_sec` | int | 5 | Seconds between those retries. |
| `tts_config.google_cloud.last_word_buffer_sec` | float | 0.5 | Silence appended to Google Cloud speech so the last word isn't cut; Gemini ignores it. |
| `voice_profiles.<name>.provider` | string | `google_cloud` | `google_cloud`, `gemini` (Cloud TTS Gemini voices) or `gemini_api` (the Gemini API speech model, such as `gemini-3.8-flash-tts`, voiced per delivery segment with its style; without a delivery plan the script is one segment in the profile's `base_style`, or its `style_prompt` when that is empty; it ignores `markup_rules` and `pause_plan`). |
| `voice_profiles.<name>.gemini_model_name` | string | `gemini-2.5-flash-tts` | Gemini TTS model. |
| `voice_profiles.<name>.voice_name` | string | none | The voice a `gemini_api` profile asks for by name (`Orus`); unset, the model's default voice. |
| `voice_profiles.<name>.base_style` | string | `""` | The narrator's register for a `gemini_api` profile, in descriptive form ("Calm and confident"). The delivery-plan prompt asks every segment style to stay within it, and the voice puts it before every segment's style; without a plan the script is voiced in it in place of `style_prompt` (REQ-CNT-201). Empty: off. |
| `voice_profiles.<name>.voice_criteria` | list | per profile | Voice filter (`language_code`, `name_contains`, `ssml_gender`); a gemini profile picks its Gemini voice with it. |
| `voice_profiles.<name>.style_prompt` | string | per profile | Sent in the request's `prompt` field when `tts_config.send_style_prompt` is on, the model takes one and the prompt is an instruction ending in a colon ("Say the following calmly:"); otherwise logged only. |
| `voice_profiles.<name>.markup_rules` | list | none; most bundled profiles add `[short pause]` after sentence punctuation | Regex rules that insert tags such as `[short pause]` into the script before synthesis. |
| `voice_profiles.<name>.pause_plan` | block | `charon_varied` only | Replaces `markup_rules` with pauses chosen by position: `sentence`, `paragraph` (a line break), `after_hook` (the first sentence boundary), `before_last` (before the closing sentence), and `jitter`, the share of ordinary sentence pauses that change, half to no pause and half to the paragraph tag, seeded by the product id. |

| Profile | Provider | Voice and style |
|---|---|---|
| `charon` | gemini | Charon; calm and confident, a friend recommending something over coffee. The bundled default. |
| `charon_varied` | gemini | Charon with the same style and a `pause_plan`; the bundled default. |
| `calm_confident` | gemini | Warm but grounded, no voice pinned. |
| `calm_authority` | gemini | Calm and authoritative, like a trusted tech reviewer; no voice pinned. |
| `fenrir` | gemini | Fenrir; energy and conviction, a reviewer who uses the product. |
| `orus` | gemini | Orus; quiet authority. |
| `puck` | gemini | Puck; warm, friendly and conversational. |
| `gentle_storyteller` | gemini | Gentle, natural pacing; no voice pinned. |
| `soft_intimate` | gemini | Soft, like a late-night reviewer; no voice pinned. |
| `warm_conversational` | gemini | Warm, friendly and conversational; no voice pinned. |
| `chirp3_natural` | google_cloud | Chirp 3 voices, female then male; no style prompt. |

</details>

<details>
<summary><strong>7. LLM Settings</strong></summary>

### 7. LLM Settings

```yaml
llm_settings:
  # Primary provider: Gemini
  provider: "gemini"
  api_key_env_var: "GEMINI_API_KEY"
  models:
    - "gemini-2.5-flash-lite"

  # Gemini doesn't use free model discovery
  auto_select_free_model: false
  random_model_selection: false
  fallback_discover_any_free: false

  # Generation parameters
  temperature: 0.7
  max_tokens: 600
  timeout_seconds: 60
  # Gemini only. 0 disables the model's internal reasoning pass; remove the
  # key to leave the model's own default. Nothing this pipeline asks for is a
  # reasoning problem, and the flash tier bills hundreds of thinking tokens
  # for a handful of visible ones. 0 works on the 2.5 flash tier; 3.x flash
  # models ignore 0. A positive budget kept `gemini-3.8-flash` inside its
  # output limit.
  thinking_budget: 0
  # Optional. The script call's own model, thinking budget and output limit,
  # in place of `models`, `thinking_budget` and `max_tokens`, which the other
  # text calls keep. Unset, the script call shares them. A thinking model
  # counts its thinking against `max_tokens`, so give it a positive
  # `thinking_budget` and room above it: uncapped, `gemini-3.8-flash` spent
  # the whole limit thinking. Set, the shared
  # `models` are not tried for scripts: a failing script model goes straight
  # to `fallback_provider`, which keeps its own models (a `script_model` set
  # inside it is ignored).
  # script_model:
  #   model: "gemini-3.8-flash"
  #   thinking_budget: 1024    # null leaves the model's default
  #   max_tokens: 2048

  # Retry configuration
  retry_attempts: 5
  retry_min_wait_sec: 2
  retry_max_wait_sec: 30

  # OpenRouter model discovery filters (used by fallback)
  model_blocklist:
    - "liquid/lfm-2.5-1.2b-instruct:free"
    - "liquid/lfm-2.5-1.2b-instruct"
  min_context_length: 8000

  # Script validation thresholds
  script_validation:
    min_chars: 200
    min_words: 50
    # Machine-writing tells, a sentence cap and a word cap of
    # max_words_per_sec x target_duration_sec (design 0007), both stated in
    # the script prompt when on (a tutorial gets the sentence cap only). A
    # failing script is retried and kept as a last resort, without trying a
    # fallback model.
    # banned_phrases (regular expressions) defaults to the bundled list.
    lint:
      enabled: true
      max_sentence_words: 16
      max_words_per_sec: 2.8
      target_duration_sec: 40
    # Retry a script that borrows a quoted prompt example the listing doesn't
    # back, dropping the line if every attempt does.
    reject_copied_examples: true
    # For a commentary topic, retry a script that speaks a figure its detail
    # doesn't carry or has no closing question, dropping the figure's line if
    # every attempt speaks one.
    check_commentary_facts: true
    # physical_claims: case-insensitive patterns for a virtual narrator's
    # first-person claim of a physical act; the code ships a default set.

  # Description validation thresholds. max_chars is what separates a
  # description from a reasoning model's monologue about writing one.
  description_validation:
    min_chars: 50
    min_words: 10
    max_chars: 900

  # Prompt configuration
  prompt_template_path: "src/ai/prompts/video_script.md"
  target_audience: "Tech-savvy young adults"

  # Fallback provider: activated when primary exhausts all models
  fallback_provider:
    provider: "openrouter"
    api_key_env_var: "OPENROUTER_API_KEY"
    base_url: "https://openrouter.ai/api/v1"
    prompt_template_path: "src/ai/prompts/video_script.md"
    auto_select_free_model: true
    fallback_discover_any_free: true
    max_tokens: 600
    temperature: 0.7
    timeout_seconds: 60
    # A listed free model OpenRouter no longer offers is skipped once the
    # live list has been fetched, rather than tried and refused with a 404.
    models:
      - "google/gemma-4-31b-it:free"
      - "nvidia/nemotron-3-super-120b-a12b:free"
      - "qwen/qwen3.8-27b:free"
```

**Platform-Specific Metadata Generation:**

ContentEngineAI now supports generating platform-optimized metadata (titles, descriptions, captions, hashtags) tailored for YouTube Shorts, TikTok, and Instagram Reels. This is configured via the `platform_metadata` section in `config/ai_services.yaml`.

See **Section 7.1: Platform Metadata Settings** below for detailed configuration.

</details>

<details>
<summary><strong>7.1. Platform Metadata Settings (YouTube/TikTok/Instagram)</strong></summary>

### 7.1. Platform Metadata Settings

Platform metadata generation creates platform-specific titles, descriptions/captions, hashtags, and keywords optimized for each social media platform's algorithm and best practices (as of 2025).

**Supported Platforms:**
- **YouTube Shorts**: SEO-optimized titles (50-60 chars), descriptions with first 150 chars critical, 3-5 hashtags including #Shorts
- **TikTok**: Search-friendly captions (100-300 chars optimal), 2-3 niche hashtags plus #ad, avoids generic viral tags
- **Instagram Reels**: Dual caption styles (ultra-short 3-5 words OR SEO 100-200 chars), 3-4 hashtags in caption

**Configuration:**

`platform_metadata` is a field of `description_settings`, so in
`config/ai_services.yaml` the block below sits one level in, under
`description_settings:`.

```yaml
platform_metadata:
  enabled: true

  # YouTube Shorts Configuration
  youtube:
    title_length_max: 60
    description_length_max: 5000
    hashtag_count_min: 3
    hashtag_count_max: 5
    include_shorts_tag: true              # Prepends #Shorts to the hashtags

  # TikTok Configuration
  tiktok:
    caption_length_optimal: 300
    caption_length_max: 2200              # Hard limit
    hashtag_count_min: 2                  # TikTok advises two or three, plus #ad
    hashtag_count_max: 4
    # The tags to avoid, as a list. A bool here fails validation.
    avoid_generic_tags: ["foryoupage", "fyp", "viral", "foryou"]

  # Instagram Reels Configuration
  instagram:
    caption_style: "seo"                  # Options: "short" or "seo"
    caption_length_seo: 200               # Character budget for the SEO style
    hashtag_count_min: 3                  # Instagram allows 5, #ad and the id included
    hashtag_count_max: 4
    emoji_enabled: true                   # Allow emojis in captions
```

**Which platforms:**

With `metadata_mode: optimized`, the producer generates metadata in parallel for each platform whose block has `enabled: true` (all three in the bundled config) and saves `metadata_<platform>.json` for each. `platform_metadata.enabled: false` turns optimized mode off, so the render writes unified `metadata.json` instead. A platform with no metadata file of its own borrows another platform's, in YouTube, TikTok, Instagram order: `schedule` auto-scheduling always does, falling back to the scraped listing in `data.json` only when no metadata file exists; `single` and the batches do in platform-specific mode (`use_platform_specific_content: true`), while in unified mode, the bundled default, they use the first of the post's own platforms that has a file and fail when none has.

**Best Practices by Platform:**

**YouTube Shorts:**
- **Title**: 50-60 characters, front-load keywords, use numbers and power words
- **Description**: First 150 characters are CRITICAL for SEO - optimize heavily
- **Hashtags**: Always include #Shorts first, then #ad, then 1-3 niche tags
- **Keywords**: 5-10 search terms users actually type

**TikTok:**
- **Caption**: 100-300 characters (optimal), use exact search phrases users type
- **Hashtags**: 2-3 NICHE-SPECIFIC tags only, plus #ad on a product - avoid #fyp, #foryoupage, #viral (provide NO discovery value as of 2024-2025)
- **SEO Focus**: TikTok is now a search engine - use searchable language, not creative hooks

**Instagram Reels:**
- **Caption Style**: Choose between ultra-short (3-5 words, punchy hooks) OR SEO-descriptive (100-200 chars, searchable)
- **Hashtags**: 3-4 hashtags IN THE CAPTION (not comments), #ad included; Instagram allows 5 per post, and the publisher adds the product id
- **Mix**: one or two niche tags and one specific tag, plus #ad

**Understanding Keywords vs Hashtags:**

Platform metadata includes both **hashtags** and **keywords** - they serve different purposes:

| Type | Purpose | Visibility | Where to Use |
|------|---------|------------|--------------|
| **Hashtags** | Content discovery & categorization | Visible in video (clickable) | Add to description or dedicated hashtag field |
| **Keywords** | SEO & search ranking (backend tags) | Hidden from viewers | YouTube Studio "Tags" field (backend only) |

**How to Use Keywords:**

**YouTube Shorts:**
- Keywords are **critical for SEO** - they help YouTube understand and rank your video in search results
- During upload in YouTube Studio, find the "Tags" or "Keywords" section (below description field)
- Copy keywords from `metadata_youtube.json` → Paste as comma-separated tags in YouTube Studio
- Example keywords: `4K mini projector, portable projector, home theater projector, wifi projector, bluetooth projector`
- Use 5-10 keywords that match actual search terms users type
- **Location**: Backend only - viewers never see these tags

**TikTok:**
- Keywords have **limited SEO value** on TikTok (platform primarily uses hashtags and caption text)
- Generated keywords are for reference/analytics only
- TikTok's algorithm analyzes caption text directly for search ranking
- **Don't manually enter** - no keyword field exists in TikTok upload interface

**Instagram:**
- Instagram has **no keyword field**
- Generated keywords are for reference/analytics tracking only
- Instagram's algorithm relies on hashtags and caption text for discovery
- **Don't manually enter** - no backend tags system exists

**Current Limitation:** Keywords are generated and saved in `metadata_{platform}.json` files but are **not included in `UPLOAD_INSTRUCTIONS.txt`**. You must manually open the JSON files to copy keywords for YouTube uploads.

**Output Files:**

When platform metadata generation is enabled, the following files are created in the product directory root (`outputs/{product_id}/`):

```
outputs/B0ASIN123/
├── metadata.json               # Unified metadata
├── metadata_youtube.json       # YouTube Shorts metadata
├── metadata_tiktok.json        # TikTok metadata
├── metadata_instagram.json     # Instagram Reels metadata
└── temp/UPLOAD_INSTRUCTIONS.txt # Human-readable upload guide (all platforms)
```

**Human-Readable Upload Instructions (`UPLOAD_INSTRUCTIONS.txt`):**

The pipeline automatically generates a ready-to-copy text file with formatted posting instructions for all platforms:

```
================================================================================
                    READY-TO-POST SOCIAL MEDIA CONTENT
                        Product: B0ASIN123
                    Video: video_B0ASIN123_slideshow_images1.mp4
                    URL: https://amazon.com/dp/B0ASIN123
================================================================================

📱 ALL PLATFORMS: Upload the same video file to each platform

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
📺 YOUTUBE SHORTS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

TITLE (Copy below):
──────────────────────────────────────────────────────────────────────────────
Best Wireless Earbuds Under $50 - Amazing Sound Quality
──────────────────────────────────────────────────────────────────────────────

DESCRIPTION (Copy below):
──────────────────────────────────────────────────────────────────────────────
Looking for affordable wireless earbuds with premium sound?...
──────────────────────────────────────────────────────────────────────────────

HASHTAGS (Copy below):
──────────────────────────────────────────────────────────────────────────────
#Shorts #WirelessEarbuds #TechReview #ad
──────────────────────────────────────────────────────────────────────────────
```

This file contains copy-paste-ready content for all three platforms (YouTube, TikTok, Instagram) with clear section separators and formatting guidance.

**Metadata JSON Structure:**

Each platform metadata file follows this structure:

```json
{
  "platform": "youtube",
  "title": "Best Wireless Earbuds Under $50 - Amazing Sound Quality",
  "description": "Looking for affordable wireless earbuds with premium sound?...",
  "hashtags": ["#Shorts", "#WirelessEarbuds", "#TechReview", "#ad"],
  "keywords": ["wireless earbuds under 50", "budget wireless earbuds", ...],
  "character_counts": {
    "title": 58,
    "description": 487
  },
  "generated_at": "2025-01-15T12:00:00Z",
  "product_id": "B0ASIN123",
  "validation_status": "valid",
  "validation_messages": []
}
```

**Validation:**

Platform metadata is automatically validated against platform-specific requirements:
- **YouTube**: Title length (50-60 chars), #Shorts tag presence, hashtag count (3-5)
- **TikTok**: Caption length (optimal 100-300, max 2200), no generic hashtags, hashtag count (2-4)
- **Instagram**: Caption style compliance, hashtag count (3-4), hashtags in caption

Validation failures are logged but don't block generation - invalid metadata is saved with `validation_status: "invalid"` and detailed `validation_messages`.

#### Platform Metadata Enhancement Modules (v0.23.0+)

`PlatformMetadataSettings` carries four sub-sections: `cache`, `batch`, `export` and `trends`.

**1. Metadata Caching** (`cache`):
```yaml
platform_metadata:
  cache:
    enabled: true
    ttl_hours: 24              # Cache expiration (1-720 hours)
    cache_dir: ".cache/platform_metadata"
    max_entries: 1000          # LRU eviction when exceeded
```

**2. Batch Generation** (`batch`):
```yaml
platform_metadata:   # under description_settings
  batch:
    enabled: true
    max_concurrent: 3          # Parallel product processing (1-20)
    log_progress: true         # [N/total] format logging
```

**3. Multi-Format Export** (`export`):
```yaml
platform_metadata:   # under description_settings
  export:
    enabled: true
    default_format: "json"     # json, csv, youtube_csv, tiktok, instagram
    youtube_category: "22"     # People & Blogs
    youtube_privacy: "private"
    csv_encoding: "utf-8-sig"  # Excel compatibility
```

**4. Trend-Aware Hashtags** (`trends`):
```yaml
platform_metadata:   # under description_settings
  trends:
    enabled: false
    provider: "static"         # static, mock (future: external APIs)
    cache_ttl_hours: 4
    max_trending_tags: 2
    fallback_tags:
      youtube: ["#Shorts", "#Trending", "#Tech"]
      tiktok: ["#ForYou", "#Viral", "#TechTok"]
      instagram: ["#Reels", "#InstaGood", "#Innovation"]
```

**Programmatic Usage**:
```python
from src.ai.platform_metadata import (
    MetadataCache, BatchMetadataGenerator, MetadataExporter,
    TrendAwareHashtagGenerator, PromptVariantSelector
)

# Caching
cache = MetadataCache(cache_settings)
cached = cache.get(product_id, "youtube", product)

# Batch generation
batch_gen = BatchMetadataGenerator(max_concurrent=5)
results = await batch_gen.generate_batch(products, settings, ...)

# Export
exporter = MetadataExporter()
exporter.export_all_formats(metadata_list, output_dir)

# Trends
trend_gen = TrendAwareHashtagGenerator(trend_settings)
tags = await trend_gen.merge_trending_tags("tiktok", existing_tags)
```

</details>

<details>
<summary><strong>7.2. Script Templates and Content Pillars</strong></summary>

### 7.2. Script Templates and Content Pillars

The `script_templates` sub-section of `llm_settings` (in `config/ai_services.yaml`) controls multi-template script generation, channel-wide voice direction, and the content pillars system.

```yaml
llm_settings:
  # ... (other LLM settings; see section 7)
  script_templates:
    enabled: true
    templates_dir: "src/ai/prompts/scripts"
    template_pool: []                 # Empty = use all .md templates in templates_dir
    fixed_template: null              # null = deterministic random per product; or a name to force

    # Pillar -> list of template names. A template can appear under multiple pillars.
    pillars:
      value:
        - classic_promo
        - rapid_fire
        - social_proof
        - myth_buster
        - comparison
        - skeptic_converted
      novelty:
        - classic_promo
        - curiosity_hook
        - secret_reveal
        - story_driven
        - unboxing_reaction
        - skeptic_converted
      utility:
        - classic_promo
        - before_after
        - comparison
        - lifestyle_flex
        - myth_buster
        - problem_solution
        - question_driven
        - challenge_dare

    # Pillar -> preamble string prepended to the LLM prompt at runtime.
    pillar_preambles:
      value: |-
        Pillar context: this video runs under the value pillar. Lean into the deal-pitch angle...
      novelty: |-
        Pillar context: this video runs under the novelty pillar. Lean into the discovery angle...
      utility: |-
        Pillar context: this video runs under the utility pillar. Lean into the problem-solving angle...

    # Pillar -> audience hint substituted into {AUDIENCE} when pillar is set.
    pillar_audiences:
      value: "Budget-conscious shoppers looking for products that punch above their price."
      novelty: "Curious people who enjoy discovering lesser-known products before everyone else."
      utility: "Practical buyers solving a real, recurring problem with the right tool."

    # Channel-wide voice direction prepended above any pillar preamble.
    # Carries banned phrases, word target, anti-AI-tells, persona anchor, and a voice example.
    narrator_profile: |-
      Narrator profile: every video on this channel is voiced by the same person...
      # (full profile — see config/ai_services.yaml in the repo for the shipped default)
```

**Field reference:**

| Field | Type | Purpose |
|---|---|---|
| `enabled` | bool | Master switch. When false, falls back to the single `prompt_template_path`. |
| `templates_dir` | path | Where the `.md` template files live. |
| `template_pool` | list[str] | Names (without `.md`) eligible for selection. Empty = all templates in `templates_dir`. |
| `fixed_template` | str \| null | Force one template for every product. Null = deterministic per-product MD5 selection. |
| `fixed_cta` | str \| null | Force one closing line, the `--cta` flag's home. Null = deterministic per-record selection. A value outside the pool in use warns and falls through to selection, since rendering a rule the validator then refuses costs the render a retry loop. The product and topic pools share no lines, so on a mixed run one line can only force one family and the other selects normally. There is one field, not one per family. |
| `pillars` | dict[str, list[str]] | Pillar name -> templates that fit it. A template can be in multiple pillars. Empty dict disables pillar filtering. |
| `pillar_preambles` | dict[str, str] | Pillar name -> preamble string prepended to the LLM prompt when that pillar is set. Empty dict disables preamble injection. |
| `pillar_audiences` | dict[str, str] | Pillar name -> audience hint substituted into the `{AUDIENCE}` placeholder. Falls back to `target_audience` when missing. |
| `narrator_profile` | str | Channel-wide voice direction prepended to every script prompt. The bundled one asks for one concrete detail taken from the product description and forbids inventing a personal moment with the product (REQ-CNT-156). Empty string disables narrator profile injection. |
| `narrator_rules` | str | The rules every product script follows (the call-to-action rule, the phrases that read as machine-written, the voice example and the universal rules with the `{TARGET_SECONDS}` and `{TARGET_WORDS}` placeholders), appended after `narrator_profile` with a blank line between, so an overlay that sets only a profile keeps them. The bundled profile and rules together are the old single profile, byte for byte ([design 0032](../design/0032-narrator-rules.md)). |
| `narrator_rules_topic` | str | Topic counterpart, appended after `narrator_profile_topic`. Empty falls back to `narrator_rules`. |
| `narrator_rules_commentary` | str | Commentary counterpart, appended after the commentary narrator. Empty keeps `narrator_rules_topic`. Config loading warns, per kind, when the assembled narrator text carries no length placeholder or quotes a whole sentence or question a script could reuse (REQ-CNT-172). |
| `topic_templates` | list[str] | Names eligible when the record came from a topic rather than a scraped product. Replaces the pool rather than narrowing it, and is excluded from the product pool. Empty list disables the split, which renders topics through product templates. |
| `narrator_profile_topic` | str | Voice direction for topic scripts. Empty string falls back to `narrator_profile`, which is written for someone describing a purchase. |
| `commentary_devices` | mapping | Off in the bundled config. With `enabled`, a commentary record's prompt asks for one comparison built only from numbers the detail states and one contrast between the common assumption and the fact; other prompts never carry them, and off the prompt is byte-identical (REQ-CNT-174, [design 0034](../design/0034-commentary-devices.md)). |
| `topic_routing` | mapping | On in the bundled config. With `enabled`, a topic whose title starts "How to" draws its template only from `task_templates` (`[topic_answer_first]`), since the symptom-first and mistake-first templates invent a problem for a plain task; other topics keep the whole `topic_templates` pool (REQ-CNT-161). |
| `target_length` | mapping | The spoken-length target per content type, `product`, `topic` and `commentary` (35-45 s, 90-115 words), each with `seconds` and `words` as `[low, high]` (both `[30, 40]` and `[75, 100]`). Filled into the narrator rules' `{TARGET_SECONDS}` and `{TARGET_WORDS}` placeholders as "30-40" and "75-100". A video profile's `target_length` overrides it (REQ-CNT-163). The bundled `slideshow_short_20s` profile sets 15-30 s and 50-60 words (REQ-VID-095). The script lint's word cap does not follow this setting: a target past 40 s also needs `script_validation.lint.target_duration_sec` raised. |
| `cta_options` | list[str] | The closing lines a product script may end on, verbatim. One is chosen per product by salted hash and rendered alone into that template's `{CTA_RULE}`, immediately after its closing-beat rule; the generator refuses a script whose last sentence is not one of the configured lines. Override the choice with `--cta`. |
| `cta_options_topic` | list[str] | Topic counterpart, none of which implies something to buy. Empty list falls back to `cta_options`. |
| `commentary_templates` | list[str] | Templates a topic marked commentary draws instead of `topic_templates` (`[commentary_take]`), and excluded from the product pool. Empty refuses a commentary render (REQ-CNT-166). |
| `correction_templates` | list[str] | Templates a topic marked correction draws (`[correction]`), in the commentary narrator and length with `cta_options_correction`, and excluded from the product pool. The figure check of `check_commentary_facts` applies; the closing-question check doesn't. Empty refuses a correction render (REQ-CNT-175). |
| `narrator_profile_commentary` | str | Voice direction for commentary scripts: an opinion, not a fix. Empty keeps `narrator_profile_topic`. |
| `cta_options_commentary` | list[str] | Commentary CTAs, said after the closing question. Each starts with an opener the publisher strips, so the YouTube first comment is the question. Empty keeps `cta_options_topic`. |
| `cta_options_correction` | list[str] | Correction CTAs (REQ-CNT-175), said after the line on what changes, so none asks a question. Empty keeps `cta_options_commentary`. |
| `reply_templates` | list[str] | Templates a reply video draws (`[reply]`), in the commentary narrator and length with `cta_options_reply`, and excluded from the product pool. The figure check of `check_commentary_facts` applies; the closing-question check doesn't. Empty refuses a reply render (REQ-CNT-176). |
| `cta_options_reply` | list[str] | Reply CTAs (REQ-CNT-176), said after the answer, so none asks a question. Empty keeps `cta_options_commentary`. |
| `naturalism.intensity` | int, 0-2 | Conversational delivery written into the script. 0 leaves the prompt unchanged; the bundled config sets 1. 1 asks for contractions, one or two spoken fillers and one emotional beat; 2 asks for two or three fillers and one self-correction that rephrases wording, never a fact. The rule is rendered into `{CTA_RULE}` after the CTA rule and keeps filler out of the first sentence, any number, name or claim, and the call to action. The captions are transcribed from the audio, so they carry the filler with no caption-side change. |
| `hook_rules.enabled` | bool | Default false; the bundled config sets true. On, the script prompt's `{CTA_RULE}` adds a concrete-hook rule and a rule linking sentences by cause or complication, and the hook headline, the description and every platform caption prompt end with a rule to lead with the search phrase (the product keyword, or a topic's title; a product scraped from its id has none, and the rule is left out). Off, every prompt is unchanged (design 0007). |
| `signature` | object | A recurring author signature ([design 0022](../design/0022-signature-lines.md)). `enabled` (default `false`; the bundled config ships it off with empty pools, and an installation sets its own lines in `config/ai_services.private.yaml`, as `config/ai_services.private.yaml.example` shows) switches it on; while false, no line is drawn and the prompt is unchanged. `product` and `topic` each hold `use_rate` (0-1, default 0.5), the pools `openers`, `transitions` and `signoffs`, and `opener_templates`, the script templates that may draw an opener (empty means every one; the bundled topic pool lists the task-first templates); a topic render draws from `topic`, a product render from `product`, each element independently by salted hash. The opener starts the first sentence and runs into it with no comma (at most five words); the transition is used once where the script turns from problem to fix; the sign-off is a whole sentence spoken right before the CTA, after the recap in a step-list tutorial, and the script step moves it there when the model says it earlier. A narrator identity's `signoff` is written to its arm's `pinned_signoff` and wins over the pool (REQ-CNT-169). The drawn sign-off is recorded in the pipeline state, and both the first-comment extractor and the platform caption prompts remove it before reading the closing line. |
| `pillar_preambles_topic` | dict[str, str] | Topic counterpart to `pillar_preambles`, using the same pillar keys. Read instead of the product map on a topic render. **Empty dict falls back to the product map**, which describes a product fixing an annoyance and lands above the topic prompt's rule against naming one. |
| `pillar_audiences_topic` | dict[str, str] | Topic counterpart to `pillar_audiences`, same keys. Empty dict falls back to the product map, which describes buyers and shoppers. |

**Runtime prompt structure:**

```
[narrator_profile]      <- always, when non-empty; narrator_profile_topic
                           instead for a topic render, when set
[narrator_rules]        <- appended to the profile; narrator_rules_topic
                           with the topic profile, when set
[pillar_preambles[X]]   <- when --pillar X is set and the entry exists;
                           pillar_preambles_topic[X] instead for a topic
                           render, when that map is non-empty
[template content]      <- selected template, with {FULL_PRODUCT_NAME},
                           {SHORT_PRODUCT_NAME}, {PRODUCT_DESCRIPTION},
                           {AUDIENCE} substituted. Topic templates use
                           {TOPIC_TITLE} and {TOPIC_DETAIL}; {CTA_RULE} is
                           the rendered closing-CTA rule, followed by the
                           naturalism rule when its intensity is above 0.
                           {PRODUCT_RATING} and {REVIEW_COUNT} carry the
                           listing's rating and ratings count ("not given" when missing).
                           All nine are always passed, and a template uses
                           what it names.
```

**Selection rules:**

1. If `fixed_template` is set and matches the render's kind (a `topic_templates` entry on a topic, any other template on a product), that template wins; a mismatched one is ignored with a warning.
2. Otherwise, the active pool is `template_pool` (or all templates when empty).
   For a scraped product, anything in `topic_templates` is then removed: the two
   families share one directory and the default pool is a glob over it.
   For a topic render, the pool is replaced by `topic_templates` outright, since
   a product template left reachable renders the topic as an advertisement.
   A product whose listing lacks a rating or a ratings count loses
   `social_proof`, which is written from those figures; a fixed
   `social_proof` is ignored for it with a warning, and a pool holding only
   rating templates falls back to `prompt_template_path`.
3. On a topic render with `topic_routing.enabled`, a title starting "How to" narrows the pool to `topic_routing.task_templates`; when none of them is in the pool, a warning is logged and the whole pool stays. A fixed template (rule 1) still wins over routing.
4. When `--pillar <name>` is set and `pillars[name]` exists, the active pool is intersected with `pillars[name]`. If the intersection is empty, the unfiltered pool is used and a warning is logged. On a topic render the intersection is always empty by design, because `pillars` lists product templates and the pool is the topic family, so that case logs at debug and the pillar acts through its preamble and audience only.
5. Selection within the pool is deterministic per product (salted MD5 hash of `<product_id>:script_template`).

**Pillar resolution order:** `--pillar <name>` on `src/video/producer/cli.py` or `src/pipeline/cli.py`, then the pillar a previous run of the same product recorded, then the product record's own value, which the scraper attaches from the source keyword's configured group. Unknown pillar names log an info-level hint and gracefully no-op (no template filter, no preamble, no audience override); the run still completes.

See [the content requirements](../requirements/content.md#content-pillars) for the behavior contract.

</details>

<details>
<summary><strong>8. Stock Media Settings</strong></summary>

### 8. Stock Media Settings

```yaml
stock_media_settings:
  pexels_api_key_env_var: "PEXELS_API_KEY"   # required
  source: "pexels"
  stock_reuse_guard:
    enabled: true
    window: 30       # recent renders whose stock stays out
```

With `stock_reuse_guard.enabled`, candidates used in the last `window`
renders lose to fresh ones. With the relevance judge on, the judge still
scores the whole page: above `min_score`, fresh clips come before reused ones
(least recently used first), so a fresh clip below the floor never displaces
a relevant reused one. Without the judge, recently used candidates are dropped
before the random sample while enough others remain. Either way a fill from
reused clips is logged. Every render
records its stock ids (`<source>:<provider id>`) in
`state/render_choices.jsonl` whether or not the guard is on, so the window is
full when it is switched on, and the record outlives product-directory
cleanup.

Search terms live on
`media_settings.stock_media_keywords` and the per-profile
`stock_media_keywords` override; download concurrency is
`api_settings.stock_media_concurrent_downloads`.

#### Search phrases from the script

A profile that draws no visual from the scraped product (`slideshow_stock`)
writes the script first and then asks what to put on screen for it. Configure
this under `llm_settings` in `config/ai_services.yaml`:

```yaml
llm_settings:
  visual_search_terms:
    enabled: true
    max_phrases: 3            # one library search per phrase
    max_words_per_phrase: 5
```

Each phrase is searched on its own and the results pooled, so `max_phrases` is
how many different shots a render draws on. Passing the phrases together would
not work: the provider concatenates a keyword list into a single query, and the
library answers a long query with one page of loosely relevant results skewed
toward whichever phrase dominates. Some phrases go unrepresented entirely, so
the render is short of the shots the script asked for.

A topic with no `beats` can have its whole plan written instead, beat by beat,
under `llm_settings.visual_plan` (design 0046):

```yaml
llm_settings:
  visual_plan:
    enabled: false   # a model writes a topic's beat plan when it has none
    model: ""        # empty: the first of llm_settings.models
    attempts: 2      # tries, each after the first told why the last was refused
```

The plan is one beat per sentence or clause, each a stock search phrase or a
drawn card, checked like a supplied plan; a beat showing a number or a name
must start on the words that say it. After the last refused attempt the render
uses the search phrases below. Every attempt, the plan and any fallback are in
`temp/model_decisions.json`.

Set `enabled: false` to search the topic title and the profile's own keywords
instead. Deriving the phrases never blocks a render either way: no API key, a
provider failure, or an unusable answer leaves the existing search terms in
place. A profile that shows product photography ignores this section.

#### Judging the candidates

Every candidate the library returns for a phrase is scored 0-3 against the
script by the multimodal model, from its thumbnail, and the best-scoring are
downloaded. The caption is not consulted: every text signal was measured and
refuted, since a decorative paper fan is captioned as honestly as a cooling
one. Configure this next to the phrases:

```yaml
llm_settings:
  stock_relevance:
    enabled: true
    model: "gemini-2.5-flash-lite"
    min_score: 2              # used below this only when short of candidates
    max_candidates: 80        # the whole page the library returns
    concurrency: 6
    timeout_seconds: 20
```

The whole pool is scored rather than a shortlist, because provider rank was
measured to be noise: for a concrete subject the fitting photos sit at a
median rank near 45 of 80, and for an abstract one there are three or four in
the pool, which a random sample of eight would miss. A three-phrase render
judges about 240 thumbnails in under a minute for well under a cent.

Nothing here can lose a render. A failed judgement is an unknown score, a pool
with no known scores keeps the random sample, and when fewer than the
requested count score at or above `min_score` the rest are filled from below
it with a warning, since a stock shortfall skips the render and a loosely
related shot is the smaller loss. Each downloaded item carries its score in
`gathered_visuals.json` as `relevance_score`, beside the query it came from,
so a mismatched shot can be traced to the judge or to the phrase. The judge
runs only where a script exists when the visuals are gathered, which is the
script-first order the stock profiles use.

#### Fact-checking a script

A topic script tells the viewer how to do something, and a wrong menu path or
a wrong number is followable right up to the point where it fails; a product
script can invent a spec the product does not have. The two get different
instruments, chosen by the record's kind. A topic script gets one grounded
query asking a search-backed model which of its falsifiable claims are wrong.
A product script is ruled against its own scraped listing, ungrounded: a
search resolves a product claim to a different item, a review or a successor
model, while the listing is the page the viewer will buy from. A topic with
`sources` is graded against them instead, ungrounded and answered as JSON:
each claim is marked `supported`, `overstated` or `unsupported` with the
source it used, and an overstated claim gets the most cautious wording the
source supports. A mark outside the three, or a supported or overstated mark
that names no listed source, counts as `unsupported`; a claim that quotes no
sentence of the script is dropped. The search and listing arms' flagged
sentences are then rewritten by a second, ungrounded call. The sources arm
rewrites nothing, on a written script too: its flags, with each overstated
claim's cautious wording, are logged and recorded for review.

```yaml
llm_settings:
  script_fact_check:
    enabled: true
    model: "gemini-3.7-flash"
    products: true            # switch the listing arm on for product scripts
    max_flags_to_revise: 3
    max_length_drift: 0.25
    timeout_seconds: 45
    supplied_script_action: report  # or stop
    use_sources: true         # grade a topic with sources against them
    sources_thinking_level: low  # Gemini 3 thinking level; null for 2.5
```

A topic's supplied script (`script`, `script_file` or `--script-file`) is
checked and never revised: the flagged claims are written to the fact-check
record with the reason `report only: supplied script`, and the text is voiced
as given. With `supplied_script_action: stop` an unsupported claim, or one the
search rules wrong, ends the run before the voice call; an overstated claim is
voiced, with the source's cautious wording in the log. A check that cannot run (switched off, no key, the
search unavailable) flags nothing, so the script is voiced.

The listing evidence is the record's title and description; price is excluded
because it moves after scraping, and general category knowledge the listing
cannot settle is not ruled on. Measured over fifteen real product scripts:
two flags, both right on review, no false positives. The topic arm was
measured over seventeen real pipeline scripts on each model tier; on the
configured tier, eight flags with seven right, including two fabrications
the older tier missed. The revision is confined for exactly that reason. A rewrite is accepted only if the sentences it changed are the
ones a flagged claim names and the sentence following each claim, since a
correction often has to carry into the step that referenced the wrong thing;
every other sentence must come back unchanged and in the same order, and at
most one new sentence per flag may appear. A claim that quotes more than
three sentences is refused outright, and so is a revision that leaves no body
sentence of the original standing: a script flagged that heavily is being
rejected wholesale rather than repaired, and patching it sentence by sentence
would leave nothing protected. It must also keep the closing call to action verbatim,
pass the usual script validation, and stay within `max_length_drift` of the
original length. Anything else ships the original with the reason logged.

When every fix asks to remove its claim (it points at the claim: "Remove
the reference to...", "Delete the battery claim", "Remove this"), the flagged
sentences are deleted without asking a model, under the same guards except
the length drift; a rewrite there once replaced an invented claim with
another. Only sentences that are exactly the claim go, and a following
sentence that leans on a deleted one ("That's why...") sends the repair to
the reviser instead. A rewrite is also refused when a sentence it adds
repeats the removed claim's own subject words, other than words another
flag's correction brings in, when a sentence it adds carries the fix's own
wording ("instead of", "is located under"), or when it says a sentence twice
where the original said it once. A fix that answers a claimed limit ("a limit on bulk actions", "more than
50,000") with a universal ("regardless of how many", "no limit") is treated
as a removal of the claim, and a rewrite that brings such a universal back,
other than one another flag's fix uses, is refused.

There is no round count to set. The script is checked once and repaired once,
so the repaired sentence is never itself checked -- a real gap, and the reason
the containment rules above are as tight as they are.

Nothing here can lose a render. A missing key, an unreachable search backend,
an unparseable answer, a reviser that returns nothing and a rewrite that fails
any guard all ship the script that was generated.

`products` only switches the listing arm on; there is no knob that grounds a
product check, because the two arms are different instruments rather than
settings of one. (The former `topics_only` key is gone and is ignored if an
override file still carries it.)

The model is a flash tier rather than the lite tier the neighbouring blocks
use, and `thinking_budget` is deliberately not applied to it. `timeout_seconds`
is generous against a measured ten-second median because a grounded call has a
search round trip inside it.

#### Topic scripts from a sourced step list

```yaml
  topic_scripts:
    step_list:
      enabled: true
      model: "gemini-3.7-flash"
      max_steps: 6
      timeout_seconds: 120  # a grounded call measured 45-55 s
      attempts: 2           # a timed-out, dropped or 5xx call is tried again
```

With `step_list.enabled`, a topic's script starts with one grounded call for
its steps: each step's action, exact UI path, expected result and the URL of
the page that states it. A step whose source is not a web URL is refused, and
the topic with it, since a tutorial with a step missing cannot be followed; a
topic whose steps fork by device or exceed `max_steps` is set aside for a
series. The same call checks the topic is specific, searchable, demonstrable
and non-default and asks for no health, financial or legal advice, and a
topic that fails is dropped. All of these count as a skipped product. A
call that times out, drops its connection or gets a server error is tried
again, up to `attempts` calls in all; a 4xx (a bad request, no API credit) is
not, since it fails the same way again.
`python -m tools.check_topic_pool` runs the check over the pool by hand. The
script is then written from the steps with a length set by their count (40-80
words for one or two steps, 110-200 for three to six), naming the device and
version, the screen where the steps start and the source's common mistake at
its step, and closing on the result and a one-sentence path recap. A topic titled "Why ..." is written as a concept explainer instead: its usual cause, then the steps as checks, in 100-160 words whatever the count. The list is kept in
`temp/step_list.json`.

Every topic run that generates a script writes
`temp/script_fact_check.json`, including on a clean verdict, so a run where the check found nothing stays
distinguishable from one where it never ran. A run that resumes over an
existing script neither checks nor records, which is also why it costs
nothing. The file carries the flagged claims, the proposed fixes, the reason
a revision was accepted or refused, and the model's raw answer; from the
sources arm, also every graded claim with its mark and source.

A successful run without `--debug` copies it into the render record
(`<product>/record/`) before deleting `temp/`, so the grades stay with the
render.

</details>

<details>
<summary><strong>9. Freesound Audio Settings</strong></summary>

### 9. Freesound Audio Settings

ContentEngineAI uses Freesound.org to automatically download Creative Commons licensed background music that matches your video duration. The system supports both preview downloads (with API key only) and full-quality downloads (with OAuth2 authentication).

#### Quick Start (API Key Only)

For basic usage with preview-quality music:

```yaml
audio_settings:
  # Freesound API key (required)
  freesound_api_key_env_var: "FREESOUND_API_KEY"

  # Search configuration
  freesound_search_query: "upbeat instrumental corporate"
  freesound_filters: "duration:[60 TO 180]"
  freesound_sort: "score"
  freesound_max_results: 15

  # Timeouts
  freesound_api_timeout_sec: 15
  freesound_download_timeout_sec: 60

  # Time budget for the whole provider chain (searches and downloads across
  # every provider); when spent, a local file from background_music_paths
  # is used. Keep it under the 180 s per-step warning.
  music_search_budget_sec: 120

  # Licence codes a provider's track may carry; null takes every licence
  allowed_music_licenses: [cc0, by, by-sa, fal]
```

**Licences.** `allowed_music_licenses` (default `[cc0, by, by-sa, fal]`) filters every music provider's results before a track is chosen. Each track's licence (a Creative Commons URL from Jamendo and Freesound) is read as a code: `cc0`, `by`, `by-sa`, `by-nc`, `by-nd`, `by-nc-sa`, `by-nc-nd`, or `fal` for the Free Art License. The default keeps the licences that allow commercial use and derivatives, so NonCommercial and NoDerivatives tracks are dropped, as is a licence that can't be read. A provider whose results all fall outside the list reports no tracks and the chain moves to the next one. Jamendo also filters at its API (`ccnc`, `ccnd`) when the list has no NonCommercial or NoDerivatives code. The list also accepts `mark` (Public Domain Mark), `sampling` and `nc-sampling`. A code the parser doesn't know (`CC-BY`, say) is refused at config load, since it would match nothing and send every render to the local files. Null turns the filter off. Local files in `background_music_paths` are not filtered.

**Setup:**
1. Get free API key: https://freesound.org/apiv2/apply/
2. Add to `.env`: `FREESOUND_API_KEY=your_api_key_here`
3. System automatically downloads preview-quality MP3s matching video duration

#### OAuth2 Setup (Full-Quality Downloads)

For original quality audio downloads, configure OAuth2 authentication:

**Step 1: Register Your Application**

1. Visit Freesound API registration: https://freesound.org/apiv2/apply/
2. Fill in application details:
   - **Name**: "ContentEngineAI" (or your project name)
   - **Description**: "Automated video production pipeline"
   - **Redirect URI**: pick Freesound's own redirect target, offered on the form; the setup tool cannot receive a redirect, and with that target Freesound shows the authorization code on its own "app authorized" page
   - **Accepted Terms**: Check the box to accept Freesound API terms
3. Click "Apply" and wait for approval (usually instant)
4. Note down your **Client ID** and **Client Secret**

**Step 2: Get Refresh Token**

Use the Freesound OAuth2 helper script to obtain a refresh token:

```bash
# Install required dependencies (already in pyproject.toml)
poetry install

# Run OAuth2 authorization flow
poetry run python tools/freesound_oauth2_setup.py \
  --client-id YOUR_CLIENT_ID \
  --client-secret YOUR_CLIENT_SECRET
```

**Script will:**
1. Print authorization URL for Freesound
2. You open URL in a browser that is logged in to Freesound and approve access
3. Copy the `code` from the URL of the page the redirect lands on (Freesound's "app authorized" page with the redirect target above; it expires in ten minutes)
4. Paste code into script when prompted
5. Script exchanges code for access + refresh tokens and writes the refresh token to `.env`
6. From then on the pipeline refreshes the token itself; refresh tokens rotate on use, and Freesound's server configuration sets no refresh-token expiry, so the tool is needed again only if the stored token is lost or overwritten

**Step 3: Configure Environment Variables**

Add OAuth2 credentials to `.env`:

```bash
# Required for all Freesound operations
FREESOUND_API_KEY=your_api_key_here

# Optional - for full-quality downloads
FREESOUND_CLIENT_ID=your_client_id_here
FREESOUND_CLIENT_SECRET=your_client_secret_here
FREESOUND_REFRESH_TOKEN=your_refresh_token_here
```

**Step 4: Verify Configuration**

Test OAuth2 authentication:

```bash
# Test token refresh and download
poetry run python -c "
from src.audio.freesound_client import FreesoundClient
import asyncio
import os

async def test():
    client = FreesoundClient(
        FREESOUND_API_KEY=os.getenv('FREESOUND_API_KEY'),
        FREESOUND_CLIENT_ID=os.getenv('FREESOUND_CLIENT_ID'),
        FREESOUND_CLIENT_SECRET=os.getenv('FREESOUND_CLIENT_SECRET'),
        FREESOUND_REFRESH_TOKEN=os.getenv('FREESOUND_REFRESH_TOKEN')
    )
    success = await client.refresh_oauth_token()
    print('✓ OAuth2 configured correctly' if success else '✗ OAuth2 failed')

asyncio.run(test())
"
```

#### Token Refresh and Persistence

**Automatic Token Management:**
- Access tokens last 24 hours; the token response states the lifetime and the client uses that value
- The access token is not kept between runs, so each render refreshes on its first full download (and would refresh again `freesound_token_refresh_buffer_sec`, 60 seconds by default, before expiry); a refresh that fails is reported once at WARNING with the remedy that fits, and the rest of that render uses API-key previews
- Every refresh returns a new refresh token, which replaces the old one in `.env` (`dotenv.set_key()`); the old one stops working, so the stored token rotates on every render that makes a full download
- Freesound sets no expiry on refresh tokens, so an unused one stays valid
- No manual intervention required after initial setup

`freesound_token_refresh_buffer_sec` in `config/video_production.yaml` sets
how early the token is refreshed. `freesound_token_expiry_sec` (24 hours by
default) is used only when a token response does not state its own lifetime.

**Manual Token Refresh:**

A refresh token stops working when it is rotated by a refresh whose result
never reached `.env` (another copy of the project, or a process that
overwrote the file), or when it is revoked. Freesound then answers the
refresh with HTTP 400, the run logs one warning naming the setup tool, and
music comes from previews until a new token is minted:

```bash
poetry run python tools/freesound_oauth2_setup.py \
  --client-id YOUR_CLIENT_ID \
  --client-secret YOUR_CLIENT_SECRET
```

**Troubleshooting Token Refresh:**

The refresh request has a built-in 5-second timeout and one quick retry,
and neither is configurable. When it fails:

1. **Read the one warning**: `refresh rejected` means the token is invalid or was rotated, so run the setup script again; `token endpoint unreachable` means a network problem, so check that `https://freesound.org` is reachable
2. **Verify credentials**: Confirm `FREESOUND_CLIENT_ID`, `FREESOUND_CLIENT_SECRET`, and `FREESOUND_REFRESH_TOKEN` are correct in `.env`
3. **Fallback behavior**: the rest of that render uses HQ preview downloads; nothing is retried per candidate, and the whole music step stays inside `music_search_budget_sec`

**Token Storage Location:**
- Primary: `.env` file in project root (automatically updated by system)
- Format: `FREESOUND_REFRESH_TOKEN=your_token_here`
- Auto-update: New refresh tokens are saved automatically using `dotenv.set_key()`

#### Search Configuration

**Basic Search:**

```yaml
audio_settings:
  # Search query (use descriptive keywords)
  freesound_search_query: "upbeat instrumental corporate"

  # Filter by duration range (seconds)
  freesound_filters: "duration:[60 TO 180]"

  # Sort order (score, relevance, keeps results on the query's mood)
  freesound_sort: "score"

  # Max results to fetch (10-20 recommended)
  freesound_max_results: 15
```

**Advanced Filtering:**

```yaml
# Multiple filters example
freesound_filters: "duration:[60 TO 180] license:\"Creative Commons 0\""

# Short clips for quick videos
freesound_filters: "duration:[10 TO 30]"

# Public domain only
freesound_filters: "license:\"Creative Commons 0\""

# Multiple tags
freesound_filters: "tag:music tag:background tag:corporate"
```

**Filter Syntax:**
- Duration: `duration:[MIN TO MAX]` (seconds)
- License: `license:"Creative Commons 0"` (exact match)
- Tags: `tag:keyword` (multiple allowed)
- Bitrate: `bitrate:[MIN TO MAX]` (kbps)
- Sample rate: `samplerate:[MIN TO MAX]` (Hz)

**Sort Options:**
- `score` - Relevance to the query (default; the mood filter then ranks
  candidates by the query words their title and tags carry)
- `rating_desc` - Best rated tracks first (ranks the highest-rated sounds the
  text search loosely matched, which is how a calm query once got a drill
  instrumental)
- `duration_asc` - Shortest tracks first
- `duration_desc` - Longest tracks first
- `created_desc` - Newest tracks first
- `downloads_desc` - Most downloaded first

#### Circuit Breaker Configuration

ContentEngineAI uses a circuit breaker pattern to prevent wasting time on unavailable APIs during batch processing.

**How It Works:**

1. **Closed State (Normal)**: All API calls proceed normally
2. **Open State (Failed)**: After repeated failures, circuit opens and API calls fast-fail
3. **Half-Open State (Testing)**: After timeout, system tests if API recovered

**Configuration:**

Circuit breaker settings are in `config/performance.yaml::circuit_breaker`:

```python
freesound_circuit_breaker = CircuitBreaker(
    failure_threshold=3,        # Open after 3 consecutive failures
    timeout=60,                 # Stay open for 60 seconds
    expected_exceptions=(ConnectionError, TimeoutError, OSError),
)
```

There is no `recovery_timeout` argument; passing one raises `TypeError`. The
parameter is `expected_exceptions`, and it takes a tuple.

**Tuning Guidelines:**

- **failure_threshold**: Lower = faster fallback, Higher = more API tolerance
  - Recommended: 3-5 for production, 10+ for testing
- **timeout**: How long to skip API after opening
  - Recommended: 60-300 seconds for batch processing

**Monitoring Circuit State:**

```python
from src.utils.circuit_breaker import freesound_circuit_breaker

# Check current state
print(f"Circuit state: {freesound_circuit_breaker.state}")
print(f"Failure count: {freesound_circuit_breaker.failure_count}")

# Manually reset circuit
freesound_circuit_breaker.reset()
```

#### Fallback Behavior

ContentEngineAI implements a **three-tier fallback system** for music selection:

**Tier 1: OAuth2 Full Downloads** (Best Quality)
- Original format and quality from Freesound
- Requires OAuth2 credentials
- Fallback on failure: Tier 2

**Tier 2: API Key Preview Downloads** (Good Quality)
- MP3 preview quality from Freesound
- Requires only API key
- Fallback on failure: Tier 3

**Tier 3: Local Files** (Guaranteed Availability)
- Uses files from `background_music_paths` config
- Random selection from available files

**Fallback Triggers:**
- OAuth2 credentials missing or invalid → Tier 2
- API timeouts or rate limits → Tier 2/3
- Circuit breaker open → Tier 3 (fast-fail)
- Network errors → Tier 2/3
- No suitable tracks found → Tier 3

**Local Fallback Configuration:**

```yaml
audio_settings:
  background_music_paths:
    - "static/background-music-calm-soft-334182.mp3"
    - "static/background-music-happy-333014.mp3"
    - "static/background-music-upbeat-energetic-333016.mp3"
```

**Add Your Own Music:**
1. Place MP3/WAV files in `static/` directory
2. Add file paths to `background_music_paths` list
3. System randomly selects from available files

</details>

<details>
<summary><strong>10. Speech-to-Text Settings</strong></summary>

### 10. Speech-to-Text Settings

```yaml
# Whisper STT settings (primary)
whisper_settings:
  enabled: true
  model_size: "small"                # tiny, base, small, medium, large
  language: "en"                     # Language code
  model_device: "cpu"                # Device for model inference (auto, cpu, cuda)
  model_in_memory: false             # Keep model in memory between uses
  fp16: false                        # Use 16-bit floating point
  beam_size: 5                       # Beam search size
  temperature: 0.0                   # Sampling temperature
  compression_ratio_threshold: 2.4   # Detect repetitive text
  logprob_threshold: -1.0            # Filter low-confidence words
  no_speech_threshold: 0.2           # Detect silence vs speech
  condition_on_previous_text: true   # Use context for accuracy

  # Timeout settings (configurable for system performance)
  base_timeout_sec: 120              # Base timeout before audio duration added
  duration_multiplier: 15.0          # Multiplier for audio duration (timeout = base + duration * multiplier)
  max_timeout_sec: 1800              # Ceiling, further bounded at runtime by
                                     # whatever remains of pipeline_timeout_sec
  timeout_retry_attempts: 1          # Retries after a timeout, each on a wider limit
  timeout_retry_multiplier: 2.0      # How much wider each retry's limit is
  progress_monitor_interval_sec: 30  # Progress monitoring interval
  enable_resource_monitoring: true   # Monitor CPU/memory during transcription
  enable_resource_cleanup: true      # Cleanup resources after processing

# Google Cloud STT settings (fallback)
google_cloud_stt_settings:
  enabled: true
  api_key_env_var: "GOOGLE_APPLICATION_CREDENTIALS"
  language_code: "en-US"
  enable_word_time_offsets: true     # Required for subtitle synchronization
  use_enhanced: true                 # Use enhanced models
  sample_rate_hertz: 16000
  encoding: "LINEAR16"
```

</details>

<details>
<summary><strong>11. FFmpeg Settings</strong></summary>

### 11. FFmpeg Settings

```yaml
ffmpeg_settings:
  executable_path: "ffmpeg"           # Path to the FFmpeg executable
  temp_ffmpeg_dir: "temp"             # Working directory for intermediates
  intermediate_segment_preset: "fast" # x264 preset for intermediate segments
  final_assembly_timeout_sec: 1800    # Timeout for the final assembly pass
  rw_timeout_microseconds: 30000000   # I/O timeout for file operations
  verification_timeout_sec: 60        # Timeout for the post-render ffprobe
```

Those six are the whole model. The zoom/pan effect is driven by
`first_frame_pre_motion` and `still_motion`, not by an FFmpeg setting.

</details>

<details>
<summary><strong>12. Video Profiles with Per-Profile Settings</strong></summary>

### 12. Video Profiles with Per-Profile Settings

Video profiles define different strategies for media selection and support per-profile overrides for all visual settings. Each profile can customize image positioning, subtitle styling, and other visual parameters independently.

#### Video Assembly Modes

ContentEngineAI supports multiple video assembly strategies that determine how product videos and images are combined:

**Product Video Profiles** (prioritize product videos):

1. **`product_video_sequential`** - Concatenates all videos sequentially with crossfades
   - **Single video handling**: Loops video multiple times (3x, 4x, etc.) if too short, trims with fade-out if too long
   - **Best for**: Showcasing multiple product angles/demos

2. **`product_video_single`** - Uses longest video with seamless looping
   - **Single video handling**: Loops seamlessly with crossfade transitions at loop points
   - **Best for**: Single-angle product demos with smooth repetition

3. **`product_video_mixed`** - Interleaves videos and images throughout
   - **Single video handling**: Places video at full duration, distributes images around it (images → video → images)
   - **Best for**: Dynamic visual variety with mixed content

4. **`product_video_primary`** - All videos first, then images
   - **Single video handling**: Uses video once (no looping), fills remainder with images, trims if too long
   - **Best for**: Ensuring all video content is shown while meeting duration requirements

**Slideshow Profiles** (image-focused, videos ignored):

1. **`slideshow_images1-4`** - Image-only slideshows with different styling
   - Set no `video_assembly_mode` at all; those three modes belong to the
     `product_video_*` profiles
   - **Video handling**: Ignores product videos entirely, uses only images

```yaml
video_profiles:
  slideshow_images1:
    description: "Image slideshow optimized for product focus"
    use_scraped_images: true
    use_scraped_videos: false
    use_stock_images: false
    use_stock_videos: false
    use_dynamic_image_count: true

    # Profile-Specific Image Settings
    image_width_percent: 0.85         # 85% frame width for product focus

    # Profile-Specific Subtitle Settings (nested override block)
    subtitle_settings:
      randomize_effects: true         # Enable effect randomization

  slideshow_images2:
    description: "Alternative slideshow with different styling"
    use_scraped_images: true
    use_scraped_videos: false
    use_stock_images: false
    use_stock_videos: false
    use_dynamic_image_count: true

    # Image positioning
    image_width_percent: 0.80         # 80% frame width
    image_top_position_percent: 0.15  # Position 15% from top

    # Subtitle overrides — single nested block, only fields that differ from
    # the global subtitle_settings need to be set. Nested sub-blocks (pycaps,
    # two_part_subtitles, safe_zone) deep-merge per-field.
    subtitle_settings:
      anchor: "below_content"
      margin: 0.08
      content_aware: true
      horizontal_alignment: "center"
      style_preset: "minimal"
      font_size_scale: 0.9
      randomize_fonts: true
      randomize_colors: true
      randomize_effects: false
      max_line_length: 28
      max_words_per_line: 3
      max_subtitle_width_fraction: 0.85
      max_duration: 2.5
      min_duration: 0.6
```

**Available Per-Profile Overrides:**

```yaml
# Image Settings (all optional, top-level on the profile)
image_width_percent: 0.85            # Override global image width
image_top_position_percent: 0.15     # Override global image position
image_vertical_align: "top"          # Override global vertical alignment ("top" or "center")

# Video Settings (same shape, for profiles that draw scraped or stock video)
video_top_position_percent: 0.10     # Content's top edge as a fraction of frame height
video_content_height_percent: 0.75   # Band height reserved for the content
video_vertical_align: "top"          # "top" places the content's top edge at the percent; "center" ignores it

# Upper Line — single nested block, deep-merged onto video_settings.upper_line.
# Only the fields set here change; the rest inherit. Bounds are enforced on
# the merged result, so an out-of-range value fails the render rather than
# loading clean.
upper_line:
  enabled: true                      # Turn the static line on for this profile
  source: "custom"                   # affiliate_link | link_in_bio | custom
  custom_text: "guide in bio"

# Subtitle Settings — single nested block. Any field on the global
# subtitle_settings can be overridden here; unset fields inherit from global.
subtitle_settings:
  anchor: "below_content"            # top, center, bottom, above_content, below_content
  margin: 0.08                       # Margin as fraction of frame height (0.0-0.5)
  content_aware: true
  horizontal_alignment: "center"     # left, center, right
  style_preset: "modern"             # minimal, modern, bold, animated, random
  font_size_scale: 1.1               # 0.5-2.0
  max_line_length: 35
  max_words_per_line: 3
  max_subtitle_width_fraction: 0.85
  max_duration: 2.5                  # Canonical name (was max_subtitle_duration)
  min_duration: 0.6                  # Canonical name (was min_subtitle_duration)
  randomize_fonts: false
  randomize_colors: false
  randomize_effects: false
  pycaps:                            # Nested pycaps overrides (deep-merged)
    template_name: "hype"
    renderer: "css"
  two_part_subtitles:                # Nested two-part overrides (deep-merged)
    enabled: true
    upper_line:
      style_preset: "minimal"
  safe_zone:                         # Nested safe-zone overrides (deep-merged)
    max_y: 0.60                      # Tighter bottom than the 0.651 default
```

**Key Features:**
- **Individual Customization**: Each profile can override any global setting
- **Selective Overrides**: Only specify settings you want to change
- **Fallback System**: Unspecified settings use global defaults
- **Type Safety**: All overrides validated by Pydantic models
- **CLI Override Support**: All profile settings can be overridden via command-line arguments

</details>

## Timeout Configuration

Timeouts are configured in different files based on component:

### 1. System Timeouts (`config/core.yaml`)
Global timeouts for external command execution and basic connectivity checks.

| Setting | Type | Default | Description |
|---------|------|---------|-------------|
| `system_timeouts.ffprobe_timeout` | int | 10 | Timeout for media analysis (seconds) |
| `system_timeouts.system_profiler_timeout` | int | 10 | Timeout for monitor detection on macOS (seconds) |
| `system_timeouts.head_request_timeout` | int | 10 | Default timeout for HTTP HEAD requests (seconds) |

**Global Pipeline** (`config/core.yaml`):
```yaml
pipeline_timeout_sec: 2700  # Total pipeline execution timeout
```

**FFmpeg Operations** (`config/performance.yaml`):
```yaml
ffmpeg_settings:
  final_assembly_timeout_sec: 1800  # Video assembly timeout
  rw_timeout_microseconds: 30000000  # I/O timeout (30 seconds)
```

**API Timeouts** (`config/performance.yaml`): `api_settings.llm_model_fetch_timeout_sec`, the `llm_retry_*` keys and the `download_*` keys; see [Performance Configuration](#5-performance-configuration-configperformanceyaml).

**Whisper STT** (`config/ai_services.yaml`):
```yaml
whisper_settings:
  base_timeout_sec: 120
  duration_multiplier: 15.0
  max_timeout_sec: 1800
  timeout_retry_attempts: 1
```

The limit is derived from audio duration, which says nothing about how fast the
machine transcribes. A contended machine can cross it, and the step sits after
the script and the voiceover, so a timeout discards a render that has already
been paid for. One retry on a widened limit costs far less than that loss; set
`timeout_retry_attempts: 0` to restore the single attempt.

## Environment Variables

ContentEngineAI uses environment variables for sensitive credentials and runtime configuration overrides. Copy `.env.example` to `.env` and configure your values.

### Required API Keys

These secrets are validated at startup. The system will exit with an error if any are missing.

| Variable | Type | Description | Setup URL |
|----------|------|-------------|-----------|
| `GEMINI_API_KEY` | string | Google Gemini API key for LLM script/description generation | https://aistudio.google.com/apikey |
| `PEXELS_API_KEY` | string | Pexels API key for stock images/videos | https://www.pexels.com/api/ |
| `FREESOUND_API_KEY` | string | Freesound API key for background music | https://freesound.org/apiv2/apply/ |

### Optional API Keys

These enhance functionality but are not required for basic operation.

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `OPENROUTER_API_KEY` | string | None | OpenRouter API key for LLM fallback when Gemini fails |
| `GOOGLE_APPLICATION_CREDENTIALS` | path | None | Path to Google Cloud service account JSON for TTS |
| `LATE_API_KEY` | string | None | Zernio API key for social media publishing, still named for the legacy Late SDK (alt: `PUBLISHER_API_KEY`) |
| `PICSEE_API_KEY` | string | None | Picsee API key for URL shortening |
| `AMAZON_ASSOCIATE_TAG` | string | None | Amazon Associates affiliate tag for monetization |
| `AMAZON_AFFILIATE_LINKS_ENABLED` | bool | `true` | Set false when no affiliate program is in use. Overrides `scrapers.amazon.affiliate_links.enabled` |
| `LNKBIO_CLIENT_ID` | string | None | Lnk.Bio OAuth2 client ID for link-in-bio |
| `LNKBIO_CLIENT_SECRET` | string | None | Lnk.Bio OAuth2 client secret |

### Freesound OAuth2 (Full-Quality Downloads)

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `FREESOUND_CLIENT_ID` | string | None | OAuth2 client ID for full-quality audio |
| `FREESOUND_CLIENT_SECRET` | string | None | OAuth2 client secret |
| `FREESOUND_REFRESH_TOKEN` | string | None | OAuth2 refresh token (auto-updated by system) |

### Machine settings

The machine settings the config reads from the environment. Behaviour settings live in the YAML files or a profile.

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `CONTENT_ENGINE_OUTPUT` | string | outputs | Base output directory for the scraper, the producer, the publisher and the global batch |
| `OUTPUTS_DIR` | string | outputs | As above; wins over `CONTENT_ENGINE_OUTPUT` |
| `FFMPEG_THREADS` | int | 0 | FFmpeg threads (0 = auto-detect) |
| `ALLOW_LOW_MEMORY` | `1` or unset | unset | Start a render without waiting for `memory_guard`'s free memory |
| `CONFIG_OVERLAYS` | `off` or unset | unset | `off` reads the shipped config files without their [private overlays](#private-overlays). Set it in the shell rather than `.env`: some config is read at import, before `.env` loads |

Debug mode is `global_settings.debug_mode` in `config/scraper.yaml` or `--debug`; the pipeline timeout is `pipeline_timeout_sec`.

### Publishing Configuration

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `LATE_VERCEL_TOKEN` | string | None | Vercel Blob token for large uploads (alt: `BLOB_READ_WRITE_TOKEN`) |

The provider, platforms, retries, timeout and immediate publishing are set in `config/publisher.yaml`.

### Advanced Configuration

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `COQUI_TTS_GPU` | bool | false | Enable GPU acceleration for Coqui TTS (only applies if you installed coqui-tts yourself) |

### Environment Variable Validation

Nothing runs this check at startup; each command reads the keys it needs. `validate_required_secrets()` reports which are set when you call it:

```python
from src.config_manager import get_unified_config_manager

manager = get_unified_config_manager()
result = manager.validate_required_secrets(exit_on_missing=True)

# Result contains:
# - result.valid: True if all required secrets present
# - result.missing_required: List of missing required secrets
# - result.missing_optional: List of missing optional secrets
# - result.present: List of configured secrets
```

**Example `.env` file:**

```bash
# Required
GEMINI_API_KEY=your-gemini-key
PEXELS_API_KEY=your-pexels-key
FREESOUND_API_KEY=your-freesound-key

# Optional - LLM fallback
OPENROUTER_API_KEY=sk-or-v1-your-key-here

# Optional - TTS
GOOGLE_APPLICATION_CREDENTIALS=/path/to/service-account.json

# Optional - Publishing
LATE_API_KEY=your-late-api-key
PICSEE_API_KEY=your-picsee-key
AMAZON_ASSOCIATE_TAG=your-tag-20

# Optional - Link-in-Bio
LNKBIO_CLIENT_ID=your-client-id
LNKBIO_CLIENT_SECRET=your-client-secret

# Machine settings
OUTPUTS_DIR=/srv/renders
FFMPEG_THREADS=4
```

## Performance Tuning

Performance settings are configured in `config/performance.yaml`:

### Optimization Settings

The settings are flat fields on the optimization model (see
`OptimizationSettings` in the video config package for the full list and
defaults). A representative excerpt:

```yaml
optimization_settings:
  connection_pool_total_limit: 100
  connection_pool_host_limit: 20
  download_manager_max_concurrent: 5
  download_chunk_size_bytes: 8192
  async_ffmpeg_max_concurrent: 4             # concurrent FFmpeg encodes: final assembly, caption burn, stock-clip transcodes
  async_transcode_max_concurrent: 2          # of those, stock-clip transcodes (a 4K 60 fps one holds 1.5 GB)
```

## CLI Override Arguments

Profile settings can be overridden at runtime using command-line arguments with highest precedence:

```bash
# Image positioning overrides
--image-width-percent 0.75           # Override image width (0.0-1.0)
--image-top-position-percent 0.20    # Override top position (0.0-1.0)

# Subtitle positioning overrides
--subtitle-anchor below_content      # Override anchor point
--subtitle-margin 0.10               # Override margin (0.0-0.5)
--content-aware                      # Enable content-aware mode
--no-content-aware                   # Disable content-aware mode

# Style and formatting overrides
--preset minimal                     # Override style preset
--font-size-scale 0.8                # Override font size scale
--max-line-length 30                 # Override max line length

# Example: Override slideshow_images2 settings
poetry run python -m src.video.producer \
  outputs/B0CTTZJRL6/data.json \
  slideshow_images2 \
  --image-top-position-percent 0.30 \
  --preset bold \
  --debug
```

**CLI Precedence**: CLI args > Profile settings > Global YAML configuration

## Customization Examples

### Creating Custom Profiles

```yaml
video_profiles:
  my_custom_profile:
    description: "Custom profile for my use case"
    use_scraped_images: true
    use_scraped_videos: false
    use_stock_images: true
    use_stock_videos: true
    stock_image_count: 5
    stock_video_count: 2
```

### Custom TTS Voice Selection

**Current System (September 2025)**: Uses prioritized voice selection criteria for Chirp 3 HD voices:

```yaml
# In config/subtitles.yaml
tts_config:
  google_cloud:
    # Priority-based voice selection (Chirp 3 HD → Chirp → Neural2 → Standard)
    voice_selection_criteria:
      # Primary: Chirp 3 HD voices (highest quality)
      - { language_code: "en-US", name_contains: "Chirp3", ssml_gender: "FEMALE" }
      - { language_code: "en-US", name_contains: "Chirp3", ssml_gender: "MALE" }
      # Secondary: Any Chirp voices if Chirp 3 not available
      - { language_code: "en-US", name_contains: "Chirp", ssml_gender: "FEMALE" }
      - { language_code: "en-US", name_contains: "Chirp", ssml_gender: "MALE" }
      # Tertiary: High-quality Neural2 voices
      - { language_code: "en-US", name_contains: "Neural2", ssml_gender: "FEMALE" }
      - { language_code: "en-US", name_contains: "Neural2", ssml_gender: "MALE" }
      # Final fallback: Any US English voice
      - { language_code: "en-US", ssml_gender: "FEMALE" }
      - { language_code: "en-US", ssml_gender: "MALE" }
```

### Custom Subtitle Styling

Styling (font, colors, outline, shadow, effects) is owned by style presets.
Add or override an entry under the top-level `style_presets` block:

```yaml
style_presets:
  brand:
    description: "Brand-colored preset"
    font_name: "Montserrat"
    font_color: "&H000035FF"         # ASS &HAABBGGRR (orange)
    outline_color: "&H00FFFFFF"      # White outline
    background_color: null           # No background box
    bold: true
    outline_thickness: 3
    shadow: true
    effects: ["karaoke"]
    font_width_to_height_ratio: 0.5
```

Then select the preset in `subtitle_settings` (and tune layout knobs at
the same level — colors stay in the preset):

```yaml
subtitle_settings:
  style_preset: "brand"
  horizontal_alignment: "center"
  margin: 0.1                        # Fraction of frame height
  max_line_length: 30
```

## Configuration Validation

The system uses Pydantic models for validation:

```python
# Check configuration validity
poetry run python -c "
from src.video.config_adapter import load_video_config_modular
config = load_video_config_modular()
print('✓ Configuration is valid')
"
```

Common validation errors:
- **Invalid timeout values**: Must be positive numbers
- **Missing required fields**: Check for typos in field names
- **Invalid enum values**: Check allowed values for gender, alignment, etc.
- **Path validation**: Ensure paths exist and are accessible

## Video Extraction Behavior

ContentEngineAI intentionally extracts **only 1 product video per product** by default to avoid competitor content.

**Why**: Amazon mixes official product videos with competitor videos, user reviews, and sponsored content throughout product pages. Reliably distinguishing between these types is difficult, so the scraper extracts only the first video from the main gallery (typically the official product video).

**Additional videos** visible on Amazon pages are located in:
- "Videos for this product" widget (requires tab interaction)
- A+ Content sections
- Customer review sections

These load dynamically and aren't extracted to avoid bot detection and false positives.

**Configuration** (`config/scraper.yaml`):
```yaml
scrapers:
  amazon:
    max_videos_per_product: 10       # Maximum to extract
    enable_m3u8_monitoring: false    # Network monitoring
```

**To extract multiple videos**: Enable `enable_m3u8_monitoring`, modify the extraction logic in `media_extractor.py` to click additional thumbnails/tabs, and implement validation to filter competitor content.

## Scraper Configuration

ContentEngineAI includes an Amazon product scraper with advanced filtering capabilities. The scraper configuration is managed in `config/scraper.yaml`.

### Basic Scraper Settings

```yaml
global_settings:
  cleanup_on_start: true        # Clean output directory on start
  retries: 3                   # Number of retry attempts
  delay_range: [1, 3]          # Random delay between operations (seconds)
  download_concurrency: 10     # Max simultaneous downloads
  high_res_min_sl_size: 1500   # Minimum size for high-res images (pixels)
  
  timeouts:
    navigation: 30000          # Page navigation timeout (ms)
    selector: 15000           # Element selector timeout (ms)
    page_load: 60000          # Full page load timeout (ms)
    download: 60              # Media download timeout (seconds)

scrapers:
  amazon:
    enabled: true
    base_url: "https://www.amazon.com"
    keywords: ["wireless earbuds"]
    max_products: 3
    associate_tag: ""  # Set via AMAZON_ASSOCIATE_TAG env var
    affiliate_links:
      enabled: true    # false = no program in use; strip tracking params, don't warn
                       # Overridable via AMAZON_AFFILIATE_LINKS_ENABLED
```

### Advanced Search Parameters

The scraper supports multiple search filtering options via CLI parameters:

#### Price Filtering
```bash
# Filter products by price range
--min-price 15.0 --max-price 100.0
```

#### Quality Filtering  
```bash
# Filter by minimum rating (1-5 stars)
--min-rating 4
```

#### Shipping Filters
```bash
# Prime eligible items only
--prime-only

# Free shipping items only
--free-shipping
```

#### Brand Filtering
```bash
# Filter by specific brands
--brands Apple Samsung Sony
```

#### Sort Options
```bash
# Sort results by price, reviews, date, etc.
--sort price-low             # Price: low to high
--sort price-high            # Price: high to low
--sort rating                # Best reviews first
--sort newest                # Newest first
--sort featured              # Featured items
--sort relevance             # Default relevance (default)
```

### Complete Example

```bash
# Advanced search with multiple filters
poetry run python -m src.scraper.amazon.scraper \
  --keywords "wireless headphones" \
  --min-price 25.0 --max-price 150.0 \
  --min-rating 4 --prime-only \
  --brands Sony Bose Apple \
  --sort rating --debug --clean
```

### Scraper Selectors

The scraper uses CSS selectors to extract product information. These are configured in `config/scraper.yaml`:

```yaml
css_selectors:
  # Product title selectors (in priority order - first match wins)
  product_title_selectors:
    - "#productTitle"
    - "h1.a-size-large"
    - ".product-title"
    - "h1[data-automation-id='product-title']"

  # Search result card selector
  search_result_card: "div[data-component-type='s-search-result']"

# ASIN validation patterns
asin_patterns:
  modern_asin_pattern: "^B0[A-Z0-9]{8}$"   # B0 + 8 chars
  legacy_asin_pattern: "^[A-Z0-9]{10}$"    # 10 chars
  url_asin_pattern: "/dp/([A-Z0-9]{10})"   # URL extraction
```

## Configuration Best Practices

1. **Environment Variables**: Always use environment variables for sensitive data
2. **Timeouts**: Set realistic timeouts based on your system performance
3. **Provider Order**: List providers in order of preference
4. **Testing**: Test configuration changes in debug mode first
5. **Documentation**: Comment complex or custom configurations
6. **Backup**: Keep backup copies of working configurations

## Recent Configuration Updates (v0.1.0+)

### Per-Profile Settings Feature (Major Update)

**Profile-Specific Overrides**: All image positioning, sizing, subtitle positioning, fonts, and colors can now be configured per video profile. This enables:
- **Custom styling per use case**: Product-focused vs stock media profiles with different visual approaches
- **Content-aware positioning**: Subtitles automatically avoid overlapping with visual content
- **Selective customization**: Override only the settings you need, inheriting global defaults for others
- **Type-safe configuration**: All overrides validated through Pydantic models

**Implementation**: Uses configuration merging pattern where profile settings override global defaults selectively. See Video Profiles section above for complete examples.

### Additional Configuration Settings

Only the two blocks below are real. The subsections that used to sit here documented keys that exist in neither `src/` nor `config/` (`duration_padding_sec`, `subtitle_min_font_size`, `subtitle_max_font_size`, `memory_threshold_gb`, `default_monitor_width`, `scraper_settings`, and others); they have been removed rather than corrected.

#### CTA Detection Settings
```yaml
# In config/video_production.yaml
cta_detection:
  # Minimum total duration (seconds) for detected CTA windows
  # If total CTA duration < this value, fall back to full video duration
  min_cta_duration: 0.5

  # Fallback duration (seconds) when voiceover duration unavailable
  # Used as placeholder for static subtitles
  fallback_duration: 9999.0
```

**Purpose**: Validates CTA timing windows for upper subtitle display to prevent blinking subtitles.

**Key Settings**:
- `min_cta_duration`: Minimum acceptable total duration for CTA windows (default: 0.5s)
- `fallback_duration`: Large duration used when voiceover unavailable (default: 9999.0s)

**Behavior**: When detected CTA windows are shorter than `min_cta_duration`, the system falls back to displaying the upper subtitle for the full video duration instead of just during brief CTA moments.

#### LLM Settings
```yaml
llm_settings:
  # Script validation thresholds (nested under script_validation)
  script_validation:
    min_chars: 200    # Minimum character count for valid scripts
    min_words: 50     # Minimum word count for valid scripts
    lint:             # Script lint (design 0007)
      enabled: true
    reject_copied_examples: true  # Retry a borrowed prompt example
    check_commentary_facts: true  # Commentary: detail's figures, closing question

  # Description validation thresholds (nested under description_validation)
  description_validation:
    min_chars: 50     # Minimum character count for valid descriptions
    min_words: 10     # Minimum word count for valid descriptions
    max_chars: 900    # Above this the text reads as reasoning, not a description
```

A description is also rejected for carrying markdown or for stopping
mid-sentence. The floors alone cannot tell a description from a reasoning
model's monologue about writing one, because that text is longer and wordier
than a real description and clears every floor by a wide margin.

### Configuration Usage in Code

For developers working with configurations:

```python
# Typed access through the merged settings, which is what the runtime uses.
merged = config.get_profile_merged_settings(profile_name, cli_overrides)
width = merged.video_settings.image_width_percent
anchor = merged.subtitle_settings.anchor
```

Reach for `getattr(config, name, default)` only where the field is genuinely
optional. Against a Pydantic model a `hasattr` guard on a field that does not
exist always takes the fallback branch, which reads as a configurable knob and
is a constant.

### Migration Notes

- **No Action Required**: Existing configurations continue to work unchanged
- **Backward Compatible**: All new settings have sensible defaults
- **Optional Customization**: Review new settings for optimization opportunities

## Troubleshooting Configuration

### Missing Required API Keys

**Symptom**: Application exits immediately with message about missing secrets.

```
ERROR: Missing required environment variable: GEMINI_API_KEY
       Set this in your .env file or environment.
       Get your API key at: https://aistudio.google.com/apikey
```

**Solution**:
1. Copy `.env.example` to `.env`: `cp .env.example .env`
2. Edit `.env` and add your API keys
3. Required keys: `GEMINI_API_KEY`, `PEXELS_API_KEY`, `FREESOUND_API_KEY` (`OPENROUTER_API_KEY` is an optional fallback)

**Verify secrets are loaded**:
```bash
# Check which secrets are configured
poetry run python -c "
from src.config_manager import UnifiedConfigManager
mgr = UnifiedConfigManager()
result = mgr.validate_required_secrets(exit_on_missing=False)
print('Valid:', result.valid)
print('Missing required:', [s.name for s in result.missing_required])
print('Missing optional:', [s.name for s in result.missing_optional])
"
```

### Configuration Precedence Issues

**Symptom**: Setting a value but it's being overridden by another source.

**Solution**: Remember the precedence order (CLI > machine environment > profile > YAML):
```bash
# See what's actually being used
poetry run python -m src.video.producer \
  outputs/B0TEST123/data.json slideshow_images1 \
  --debug 2>&1 | grep -i "config\|setting\|using"
```

**Common precedence mistakes**:
- Editing `subtitle_settings.anchor` in `config/subtitles.yaml` while the render's profile sets the anchor (the profile wins)
- Setting a behaviour value such as a subtitle or publisher setting in `.env` (the environment reads only secrets, machine settings and the operator's account values, so it has no effect)
- Setting `OUTPUTS_DIR` in `.env` and passing `--outputs-dir` (the CLI wins)

### YAML Syntax Errors

**Symptom**: `yaml.scanner.ScannerError` or configuration values are wrong.

**Solution**:
```bash
# Validate YAML syntax
poetry run python -c "
import yaml
from pathlib import Path
for f in Path('config').glob('*.yaml'):
    try:
        yaml.safe_load(f.read_text())
        print(f'✓ {f.name}')
    except yaml.YAMLError as e:
        print(f'✗ {f.name}: {e}')
"
```

**Common YAML mistakes**:
- Inconsistent indentation (use 2 spaces, not tabs)
- Missing quotes around strings with special characters
- Incorrect boolean format (`true`/`false`, not `True`/`False`)
- A quoted boolean (`"false"`): the publisher refuses it and names the key, since a quoted string would otherwise read as on

### Environment Variable Type Conversion

**Symptom**: Value is wrong type (string instead of bool, etc).

**Environment variables are always strings**. The system converts them:
- Booleans: `true`, `false`, `1`, `0`, `yes`, `no` (case-insensitive)
- Numbers: Parsed automatically (`"42"` → `42`, `"3.14"` → `3.14`)

**Verify type conversion**:
```bash
# Check how a value is being interpreted
FFMPEG_THREADS=4 poetry run python -c "
from src.config_manager import UnifiedConfigManager
v = UnifiedConfigManager().get_video_config(None)['ffmpeg_settings']['encoding']['threads']
print('threads:', v, type(v))
"
```

### Subtitle Configuration Issues

**Symptom**: Subtitles don't appear correctly or positioning is wrong.

**Verify subtitle settings**:
```bash
poetry run python -c "
from src.video.config_adapter import load_video_config_modular
config = load_video_config_modular()
s = config.subtitle_settings          # a dict at this layer, not a model
print('Anchor:', s['anchor'])
print('Margin:', s['margin'])
print('Content-aware:', s['content_aware'])
print('Max width:', s['max_subtitle_width_fraction'])
"
```

**Common subtitle issues**:
- **Subtitles cut off**: Increase `subtitle_settings.max_subtitle_width_fraction` (default 0.8)
- **Text too small/large**: Adjust `subtitle_settings.font_size_scale` (0.5-2.0)
- **Wrong position**: Check `subtitle_settings.anchor` (top/center/bottom/above_content/below_content), in the YAML and in the profile
- **Overlapping content**: Set `subtitle_settings.content_aware: true`

### Publishing Configuration Issues

**Symptom**: Publishing fails or uploads timeout.

**Check publishing configuration**:
```bash
poetry run python -c "
import os
keys = ['LATE_API_KEY', 'PUBLISHER_API_KEY', 'LATE_VERCEL_TOKEN']
for k in keys:
    v = os.environ.get(k)
    print(f'{k}: {\"set\" if v else \"not set\"}')"
```

**Common publishing issues**:
- **Timeout on large files**: Increase `timeout` in `config/publisher.yaml` (default 120 seconds)
- **Upload fails**: Set `LATE_VERCEL_TOKEN` for Vercel Blob uploads
- **Wrong platform**: Check `default_platforms` in `config/publisher.yaml`

### Google TTS Not Working

**Symptom**: Falls back to local TTS or TTS fails entirely.

**Check Google credentials**:
```bash
# Verify credentials file exists and is valid JSON
poetry run python -c "
import os
import json
creds_path = os.environ.get('GOOGLE_APPLICATION_CREDENTIALS')
if not creds_path:
    print('GOOGLE_APPLICATION_CREDENTIALS not set (using local TTS)')
elif not os.path.exists(creds_path):
    print(f'File not found: {creds_path}')
else:
    with open(creds_path) as f:
        data = json.load(f)
        print(f'Project: {data.get(\"project_id\", \"unknown\")}')
        print(f'Type: {data.get(\"type\", \"unknown\")}')
"
```

### Debug Mode

**Enable comprehensive debugging**:
```bash
# Producer: the CLI flag only
poetry run python -m src.video.producer outputs/B0TEST/data.json profile --debug

# Scraper: --debug, or global_settings.debug_mode: true in config/scraper.yaml
# Global batch: --debug, or global_batch.debug: true in config/pipeline.yaml
```

### Configuration File Locations

**Can't find configuration files?**
```bash
# List all configuration files
find config -name "*.yaml" -o -name "*.yml" | sort

# Show configuration loading order
poetry run python -c "
from pathlib import Path
print('YAML configs:')
for f in sorted(Path('config').glob('*.yaml')):
    print(f'  {f}')
"
```

**Default configuration file locations**:
- `config/core.yaml` - Core pipeline settings
- `config/subtitles.yaml` - Subtitle styling and positioning
- `config/video_production.yaml` - Video production settings and profile definitions
- `config/scraper.yaml` - Scraper settings

### Reset to Defaults

**Start fresh with default configuration**:
```bash
# Backup current .env
cp .env .env.backup

# Create fresh .env from example
cp .env.example .env

# Edit with your API keys
nano .env  # or your preferred editor
```

For more troubleshooting help, see [Troubleshooting](../guides/troubleshooting.md).
