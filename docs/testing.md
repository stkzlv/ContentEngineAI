# Testing Guide

ContentEngineAI's tests live under `tests/`, one directory per source package. Run `poetry run pytest --collect-only -q | tail -1` for the current count.

## Quick Start

```bash
# The full suite, under the memory cap (see AGENTS.md "Running things")
make test-lowpri ARGS="-n 4"

# With a coverage report
make test-cov

# One file
poetry run pytest tests/video/test_video_config.py -v

# A quick loop: skip the longest encodes and renders
poetry run pytest -n 4 -m "not slow"

# Live-API tests (skipped everywhere else; a conftest hook composes with any
# -m, so no expression re-selects them by accident)
poetry run pytest -m external
```

## Markers

Two markers select tests; a third records what a test checks:

| Marker | Meaning |
|---|---|
| `slow` | Runs one of the longest real encodes or renders (pycaps, the loop renders). `-m "not slow"` skips them; shorter FFmpeg tests still run. |
| `external` | Calls a live API with real credentials. Skipped unless the `-m` expression names `external`. |
| `req("REQ-...")` | The requirement ids from `docs/requirements/` the test checks. Not a selector. |

`--strict-markers` is on, so any other marker fails collection. Async tests need no marker: `asyncio_mode = "auto"` runs every `async def` test.

### Video verification tests

`tests/video/test_slideshow_images1_verification.py` checks a rendered `slideshow_images1` video: audio levels, subtitle positions and image sizing, through screenshots and FFprobe. It needs a video the pipeline has already produced, so its tests skip in CI and on a fresh checkout.

```bash
poetry run pytest tests/video/test_slideshow_images1_verification.py -v
```

Its artifacts go to `outputs/<ASIN>/temp/verification/`.

## Test Structure

`tests/` mirrors `src/`: `tests/video/` tests `src/video/`, `tests/publisher/` tests `src/publisher/`, and so on (`ai`, `audio`, `pipeline`, `research`, `scraper`, `utils`); `tests/prompts/` tests the prompt files under `src/ai/prompts/`. The rest:

| Directory | Holds |
|---|---|
| `tests/conftest.py` | Shared fixtures and the guards every test runs under |
| `tests/docs/` | Checks that the docs match the code (config keys, cited files, links) |
| `tests/e2e/` | Publisher workflows driven end to end; the one against the live sandbox carries `external` |
| `tests/integration/` | Tests that combine several packages; the live-API ones carry `external` |
| `tests/tools/` | Tests for the scripts under `tools/` |
| `tests/fixtures/` | Small media and transcripts the tests read |

## Writing Tests

### Test Template

```python
from unittest.mock import patch

import pytest


@pytest.mark.req("REQ-VID-011")
class TestYourComponent:
    """What the component must do, in a sentence."""

    @pytest.fixture
    def settings(self):
        return YourSettings(value=3)

    def test_the_behaviour_in_plain_words(self, settings):
        assert your_function(settings) == expected_value

    async def test_an_async_path(self, settings):
        assert await your_async_function(settings) == expected_value

    @patch("module.external_service")
    def test_with_mocked_service(self, mock_service):
        mock_service.return_value = "mocked_data"
        assert your_function() == "expected_result"
```

### Best Practices

1. **Name the behaviour** the test checks, in words a reader can match to a requirement.
2. **Call the code under test.** A test that rebuilds the logic inline, or asserts only `True`, `hasattr` or an `isinstance` on a value it built, passes whatever the code does.
3. **See a new test fail** with the code it guards removed before trusting it.
4. **Mock external services** (APIs, the browser), not the module under test. Build mocks with `spec=` so a call the real class lacks fails.
5. **Don't wait in real time.** A retry or backoff path takes the `instant_sleep` fixture, a timeout check moves the clock with `monkeypatch`, and a fixture video is kept to a few seconds.
6. **Fail rather than skip** when a file the repository ships (a config, a prompt, a tool) is missing. Skip only for an optional dependency or a generated artifact.

<details>
<summary><strong>Coverage Requirements</strong></summary>

- **Overall minimum**: enforced by `fail_under = 50` in `[tool.coverage.report]`, applied whenever coverage runs (`make test-cov`, CI); the default `pytest` run carries no coverage instrumentation

**Generate coverage report:**
```bash
make test-cov
# Writes the HTML report to outputs/coverage/index.html
```

</details>

## Test Configuration

### Pytest Configuration (`pyproject.toml`)

`[tool.pytest.ini_options]` sets `--strict-markers`, `--strict-config`, a 300 s per-test timeout, the three markers above, and `asyncio_mode = "auto"`. Coverage is not in `addopts`; `make test-cov` and CI pass `--cov` themselves.

### Shared Fixtures (`tests/conftest.py`)

Fixtures any test can request:
- `mock_config`: a `VideoConfig` built from test values
- `temp_dir`: a temporary directory
- `sample_product_data`, `sample_script`, `sample_srt_content`: sample inputs
- `mock_aiohttp_session`, `mock_aioresponses`: HTTP fakes
- `instant_sleep`: makes `asyncio.sleep` and `time.sleep` return at once

Guards every test runs under, without asking:
- The developer's `config/*.private.yaml` overlays are off (`CONFIG_OVERLAYS=off`), so tests see the shipped defaults.
- The exported machine settings (`OUTPUTS_DIR`, `CONTENT_ENGINE_OUTPUT`, `FFMPEG_THREADS`) are unset, so they can't change a loaded config.
- The render loop doesn't wait for free memory, the real `.env` is never read or written, and logging goes to a temporary directory.

A test may not write to or delete from the repository's `outputs/` tree. The run
compares every file and directory there, and whether the tree exists, before and
after, and fails listing what was added, changed or removed; a pipeline run in
the same checkout during the suite trips it too. Nothing is deleted. In a serial
run a test that adds a top-level entry also fails by name; under `-n`, run
`-p no:xdist` to find the test. A test that needs an outputs tree builds one
under `tmp_path`, or points `get_project_root` there.

## Advanced Testing

<details>
<summary><strong>Parallel Test Execution</strong></summary>

```bash
# Run tests in parallel (faster)
poetry run pytest -n auto

# Run with specific number of workers
poetry run pytest -n 4

# A quick local loop: skip the longest encodes and renders.
# CI runs everything, with -n auto.
make test-lowpri ARGS="-n 4 -m 'not slow'"
```

While iterating, run the tests for the module you are changing, plus the last
failures, and skip the slow ones:

```bash
make test-lowpri ARGS="-n 4 tests/<module> -m 'not slow'"
make test-lowpri ARGS="-n 4 --lf"        # rerun what failed last time
```

Run the full suite once before each push (`make test-lowpri ARGS="-n 4"`).
Many tests read the whole tree (the docs, logging and import checks, the
config drift tests), so a change can break a test in a module it never
touched, and selecting tests by path or by Python coverage misses those. CI
runs the full suite on every pull request push; after the merge it skips the
suite when the merged tree is the one the pull request already passed.

A test of a retry or backoff path takes the `instant_sleep` fixture from
`tests/conftest.py`, so it does not sit through the real waits.

</details>

<details>
<summary><strong>Test Filtering</strong></summary>

```bash
# Run tests by name pattern
poetry run pytest -k "config"          # All tests with 'config' in name
poetry run pytest -m "not slow"        # Skip the longest encodes and renders

# Run failed tests from last run
poetry run pytest --lf

# Run tests that failed, then all others
poetry run pytest --ff
```

</details>

<details>
<summary><strong>Debugging Tests</strong></summary>

```bash
# Show print statements
poetry run pytest -s

# Stop at first failure
poetry run pytest -x

# Drop into debugger on failure
poetry run pytest --pdb

# Verbose output with full tracebacks
poetry run pytest -vv --tb=long
```

</details>

## Verifying a change end-to-end

The automated suite catches regressions in code paths it covers; it does not prove your change produces a correct real artifact. After any change that alters runtime behavior, run the real path it touches and inspect the real output (a file, a video, a log line, a published post), not just a green test run. Two principles drive everything below:

- **Run the narrowest path that exercises the change, then widen.** A scraper change needs a scrape, not a full batch. Only run the whole pipeline when the change spans phases or you're verifying a release.
- **Verify both implementations when the logic is duplicated.** The standalone module CLIs (scraper, producer, publisher) and `global_batch` re-implement the same logic (scheduling, validation, retry, cleanup) rather than calling each other. A change to shared behavior has to be checked on both paths, because they drift silently.

Match the change to the check:

| Change touches | Run | Inspect |
|---|---|---|
| Scraper (`src/scraper/`) | `make scrape-lowpri` on a keyword, plus an ASIN and a URL | `data.json` fields, image count vs the media-validation floor, `outputs/logs/scraper-<date>.log` warnings |
| Producer / assembler (`src/video/`) | `xvfb-run -a make produce-lowpri` on an existing ASIN | `ffprobe` the video (codec/resolution/duration), eyeball a frame, `producer-<date>.log` step summaries and threshold warnings |
| Subtitles / pycaps (`src/video/pycaps_engine/`, `subtitle_*`) | produce with the affected `--subtitle-engine` / `--pycaps-renderer` | captions on a sampled frame; no `overlay skipped` or pycaps burn-fail warnings |
| Audio (`src/audio/`, `audio_builder`) | produce | `ffprobe`/loudness on the output audio; no provider-chain errors |
| AI / prompts (`src/ai/`) | produce, or `--step generate_script` | the rendered prompt at `outputs/<ASIN>/temp/script_prompt.txt` and the script output |
| Publisher (`src/publisher/`) | the publish-option runbook below | Zernio post status, `publish_history.json` / `published_products.json`, disclosures, first comments |
| Config models / YAML (`config/`, `src/*/config/`) | load the config, then run the one path that consumes the field | the override actually reaches the runtime (profile-level gating and the secrets dict are the usual silent-drop traps) |
| Pipeline / batch orchestration (`src/pipeline/`) | full `make batch-lowpri` | phase-summary log lines and exit behavior on both the standalone and batch paths |
| Pure refactor (no behavior change) | `make test` + `make lint`, plus one targeted smoke on the touched path | output unchanged vs before |

Resource and environment rules apply to every row: heavy scrape/produce/batch runs go through the `*-lowpri` make targets (cgroup memory cap), and `xvfb-run -a` stays on the producer examples as the fallback for the pycaps CSS renderer's screenshot timeout if it appears (it no longer reproduces as of 2026-09-02). One heavy job at a time.

Trust the artifact over the exit code. The global batch exits non-zero when no product completes end-to-end. The one exception is a run whose products were all already published *and* which lost nothing else: it completes none and still exits 0, logging `PIPELINE COMPLETED SUCCESSFULLY` with an `Already Published (not re-rendered):` line naming them. Anything genuinely lost alongside them -- a keyword that returned nothing, a product rejected for insufficient media -- puts the run back at exit 1. A partial failure exits 0 unless `--strict` is passed. Confirm success by grepping the phase-summary log lines (`Scraping phase complete:`, `Production phase complete:`, `Publishing phase complete:`), not `$?`.

The two runbooks below are worked instances of this: the smoke test exercises the full scrape -> produce -> publish chain, and the publish-option runbook exercises every publishing path.

## Step-by-step pipeline smoke test

Before a release, or after a refactor that touched the scraper, producer, or publisher surfaces, it's worth running the full pipeline end-to-end against a single product and stopping between phases to eyeball the outputs. This is slower than `make batch-lowpri` in one shot, but catches regressions the automated suite doesn't: Whisper transcript drift, subtitle positioning on a new product, publish-side SDK changes.

The three `*-lowpri` make targets map one-to-one to the batch phases. Pick a keyword at random from `batch.keywords` in `config/scraper.yaml`, which is the pool a batch run draws from (`global_batch.keywords` is empty and falls back to it). Different product categories stress different code paths (image count, video availability, description length). Then:

```bash
# 1. Scrape
make scrape-lowpri ARGS="--keywords 'mini projector' --debug" \
  MEM_LIMIT=4G NICE_LEVEL=19

# 2. Produce (replace ASIN with what scrape found)
make produce-lowpri ARGS="--batch --random-profile --product-ids B0ASIN123 --clean --debug" \
  NICE_LEVEL=19

# 3. Publish
make publish-lowpri ARGS="single B0ASIN123 --debug" \
  MEM_LIMIT=4G NICE_LEVEL=19
```

The scrape and publish steps run under `MEM_LIMIT=4G`, tighter than the default `6G`, because neither carries the STT model. The produce step keeps the default: a stock render's process tree peaks at 4.1 to 4.3 GB while Whisper and the subtitle renderer's Chromium are both alive (the performance history measures the tree since 0.121.11), and at 4G the kernel has OOM-killed ffmpeg mid-assembly. The default is the floor for a render; `NICE_LEVEL` is the knob to turn when the desktop needs the CPU.

### What to check between phases

After **scrape**: open `outputs/<ASIN>/data.json` and confirm the product has a title, a price, and an affiliate link (the full `?tag=` Amazon URL; the bundled `config/url_shortener.yaml` ships `provider: bare`, so there's no shortened link unless Picsee is enabled). Count the images under `outputs/<ASIN>/images/`. Three is the combined media floor, but a product with no video needs five images, which is the case for the slideshow profiles used below. If the scrape returns a product short on images, stop there. Running produce on insufficient media wastes about five minutes.

After **produce**: `ffprobe` the output video.

```bash
ffprobe -v error \
  -show_entries format=duration,size,bit_rate \
  -show_entries stream=width,height,codec_name \
  -of default=nw=1 outputs/<ASIN>/video_<ASIN>_<profile>.mp4
```

Codec should be `h264 + aac`, resolution `1080×1920`, duration within a second of the voiceover length. The producer log calls out any warnings worth a closer look: `Duration mismatch`, `Subtitle content similarity to script is low`, threshold breaches for a particular step.

After **publish**: the Late SDK returns a post ID and a per-platform status map. The post-level status should read `scheduled`; each platform leg reads `pending` until it fires. A leg is never `scheduled`. The publisher cleanup step removes the product directory once Zernio confirms the scheduled state, so `outputs/<ASIN>/` disappears when this phase finishes cleanly.

### Why not just `make batch-lowpri`

The one-shot target runs the same phases back-to-back without pausing. When everything works it's fine. When something goes wrong in produce, you've already lost the scrape state (the directory will still exist, but you've burned the scraper's Amazon session and might get throttled re-running). Going step by step means a failed phase leaves the earlier artifacts intact for inspection.

## End-to-end publish-option verification

The smoke test above publishes once. This runbook exercises *every* publishing option and verifies the result on Zernio, which is the right check before a publisher refactor or release. It creates real posts: immediate ones go live, scheduled ones publish at the next free slot. Schedule to a future slot and delete with `python -m src.publisher.late delete <POST_ID>` if you don't want the content to ship.

### The shape

Render one product per option combination with publishing skipped, then publish that product with one option set, then verify. The two publish code paths re-implement the same logic, so cover both (Module/Batch Alignment Rule):

- `single <ASIN>` -- unified (one post, all platforms) by default, or `--platform-specific` (one post per platform); `--immediate` (live now) or default (next free slot); `--link-in-bio` / `--no-link-in-bio`; `--force` (republish).
- `schedule auto` -- config-driven mode (`use_platform_specific_content`), `--dry-run`, `--auto-resolve`. Runs the `record_publish` + `add_to_registry` writes before cleanup.

Render step (per product), publishing skipped:

```bash
xvfb-run -a make batch-lowpri \
  ARGS="--keywords '<keyword>' --max-products 1 --products-per-keyword 1 --random-profile --skip-publish --debug"
```

A three-product matrix covers the surface: (1) `single --immediate` unified live; (2) `single --platform-specific` scheduled; (3) `schedule auto --auto-resolve`. Across the three you also touch dry-run, the dedup guard (`single <ASIN>` again with no `--force` skips already-published platforms), and conflict resolution.

### Verification surfaces

Local state lives under `outputs/state/` and survives product-dir cleanup: `outputs/state/publish_history.json` (one row per `<ASIN>:<platform>`), `outputs/state/published_products.json`, `outputs/state/schedule.json`. Diff their counts before and after.

The two files are not interchangeable. `publish_history.json` is `{"posts": {"<ASIN>:<platform>": {...}}}` and is the only one the duplicate guard reads, so a lookup must use the compound key — probing it with a bare ASIN always returns nothing and reads as "never published". `published_products.json` is a flat list of product rows with no publish fields, written during production, so it gains a row even on a `--skip-publish` run and a row there proves nothing about whether anything went live.

Reconcile against Zernio rather than by diffing the two local files, which cannot detect drift in either direction. A local row can point at a post that no longer exists (direct `GET /api/v1/posts/<id>` returns 404 `post_not_found`), which silently blocks that product from ever being republished; and a post can be live on all platforms with no local row at all, which lets `single` create a duplicate. Sweep with `GET /api/v1/posts?page=N&limit=50` and match the ASIN inside `content`. Note that `single --force` overwrites the tracking row with the new `post_id` while the older post stays live, so local history shows only the most recent of the two.

Live state comes from Zernio. The authoritative read is the post status, not the local files (`publish_history.json` records queue time, not live time). `client.posts.get(<id>)` returns the payload under `.post`; dump with `model_dump(by_alias=True, mode="json")["post"]` and read top `status` plus `platforms[*].status` / `scheduledFor`. Check the disclosure flags while you're there. Each YouTube leg carries `containsSyntheticMedia` matching `config/publisher.yaml::synthetic_media_disclosure`, which is off by default, so `false` on a stock config. Each TikTok leg carries `platformSpecificData.tiktokSettings.commercial_content_type`, which depends on the render: `brand_organic` + `is_brand_organic_post: true` for an affiliate product, `none` + `is_brand_organic_post: false` for a topic render with no affiliate link. An affiliate post needs the first pair or TikTok rejects it at publish time. Each TikTok leg also carries `platformSpecificData.videoMadeWithAi`, flat rather than inside `tiktokSettings`, `true` on a stock config; `platformSpecificData` is passed through as a raw dict, so a key the API stops recognising is dropped in silence and this read-back is the only thing that catches it. First-comment delivery is only visible in the platform inbox, not in `posts.get` -- use `verify-comments`, or `LatePublisher.get_post_comments(<platformPostId>, <accountId>)` and look for the comment with `from.isOwner == true`.

### Behaviors and gotchas

- `link-in-bio` runs on the `single` path and reads `outputs/<ASIN>/data.json`. The bundled config ships it off; with it on in an installation's overlay, pass `--no-link-in-bio` to keep it off. It runs in both branches: after a successful publish, and on the already-published early return, which deliberately refreshes the bio link before returning. So a `single` run that publishes nothing because every platform is already done still adds or refreshes the bio entry while it is on; the config being off or `--no-link-in-bio` suppresses it. After the product dir is cleaned the `data.json` is gone; to set the link later, reconstruct a `data.json` from `published_products.json` in a temp dir and call `LinkInBioManager.update(<ASIN>, <tmp_outputs>)`. The bio thumbnail comes from `images[0]` (remote URL) or `downloaded_images[0]` (local file) in `data.json`, neither of which the registry stores, so a title-plus-`affiliate_link` reconstruction produces a text-only link with no thumbnail. Re-scrape the ASIN (regenerates `images/` + `data.json`) if the thumbnail matters.
- `schedule auto` needs `--auto-resolve` to take an alternative slot when the preferred slot is occupied (2h `min_post_spacing` by default). Without it, a conflict counts the product as failed and suggests slots. The publisher schedule path exits non-zero on failure; the global batch exits non-zero when nothing completes end-to-end, except when everything was already published *and* nothing else was lost, which exits 0; and a partial failure exits 0 unless `--strict` is passed. Verify the batch by grepping the phase-summary log lines, not `$?`.
- Cleanup is conservative: it skips while a leg is still `publishing` (immediate runs, the dir stays) and runs once a post is `scheduled` (the dir is removed after the tracking/registry writes).
- A published TikTok leg often returns `platformPostUrl: ""`, which the SDK's strict URL model rejects. `list_posts` / `get_status` tolerate this (they coerce the empty URL to null before validating), so `verify-comments`, slot detection, and blob retention keep working through them. A **direct** `client.posts.list` / `posts.get` call still raises on such a post, so for a one-off script read status via the raw REST API (`GET /api/v1/posts/<id>` or `?page=N&limit=50` with `Authorization: Bearer $LATE_API_KEY`) and check comments via the inbox rather than the SDK.

## Continuous Integration

Tests run automatically on:
- **Pull requests** to main branch
- **Commits** to main branch

CI runs the full suite with coverage (`pytest -n auto --cov=src`), plus linting, type checking and a security scan.

## Troubleshooting

### Common Issues

**Import errors:**
```bash
# Ensure package is installed in editable mode
poetry install
```

**Fixture not found:**
```bash
# Check conftest.py is in correct location
# Verify fixture name matches exactly
```

**Tests pass locally but fail in CI:**
```bash
# Check for environment-specific dependencies
# Verify all test dependencies are in pyproject.toml
```

**Slow test execution:**
```bash
# Skip the longest encodes and renders, in parallel
poetry run pytest -n auto -m "not slow"
```

### Test Status

**Current Statistics:**
- **Total Tests**: run `poetry run pytest --collect-only -q | tail -1` for the current count
- **Coverage**: enforced by `fail_under = 50` in `[tool.coverage.report]`; CI passes `--cov` explicitly, the default local run does not

## Quick Reference

| Command | Description |
|---------|-------------|
| `make test` | Run all tests |
| `make test-cov` | Run tests with coverage |
| `make test-parallel` | Run tests in parallel |
| `poetry run pytest -v` | Verbose test output |
| `poetry run pytest -x` | Stop on first failure |
| `poetry run pytest -k "pattern"` | Run tests matching pattern |
| `poetry run pytest --lf` | Run last failed tests |
| `poetry run pytest -n auto` | Parallel execution |

## Resources

- **Pytest Documentation**: https://docs.pytest.org
- **Coverage Documentation**: https://coverage.readthedocs.io
- **Mocking Guide**: https://docs.python.org/3/library/unittest.mock.html
- **Contributing Guide**: [CONTRIBUTING.md](../CONTRIBUTING.md)

---

**Tip**: use `-m "not slow"` on the module you are changing while iterating, then run the full suite before pushing.
