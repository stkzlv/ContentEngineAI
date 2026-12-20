# 0048. A music library with moods and rotation

- **Status:** Accepted
- **Issue:** #952
- **Requirements:** REQ-CNT-207 to REQ-CNT-211

## Context

The music chain asks each provider for a track by query and falls back to local stock files, where it picks one at random. A narrator identity can pin music files or queries for a content kind. An installation with its own cleared tracks therefore has two choices: one pinned file per kind, which repeats, or a random pick, which can repeat twice in a row and ignores the script's mood. Each track also plays at one configured level, whatever its own loudness.

## Goals

- A folder of cleared tracks with a manifest, usable as a kind's music source.
- Within a mood, the track used longest ago is taken first.
- Every bed sits the same distance under the voice.
- The mood can follow the script.

## Non-goals

- Replacing the provider chain. The library is one more source, chosen per kind.
- Editing tracks: no trimming to beats, no stems.
- Downloading or licensing tracks.

## Design

### The manifest

`audio_settings.music_library` names a folder. Its `library.yaml` lists the tracks:

```yaml
default_mood: calm
tracks:
  - file: slow-piano.mp3
    mood: calm
    license: CC-BY-4.0
    attribution: "Track title by Author"
    license_url: https://example.org/license
    gain_db: -2.0          # optional; overrides the measured level
```

### Code

- **Loading.** A Pydantic model validates the manifest when the config loads. A track whose `license` is not in `audio_settings.allowed_music_licenses`, or whose file is missing, is refused with its name. The library's own list of licences is the same one provider tracks are held to.
- **Selection.** A narrator identity sets `music_library: true` in place of `music_files` or `music_queries`. Within the chosen mood the producer takes the track whose last use is oldest; a track never used comes first, and ties go by file name. Last use is read from `render_choices.jsonl`, which already records each render's track, so no new state file is needed and a cleaned directory still counts.
- **Level.** Each track's integrated loudness is measured once with the `loudnorm` filter and cached beside the manifest, keyed by the file's hash. The bed's gain is the difference between the measured loudness and a target under the voice (`music_library.bed_lufs`). `gain_db` in the manifest replaces the measurement.
- **Attribution.** The track's attribution and licence URL go to the audio summary and the description through the path a provider track uses.
- **Override.** `--music-track NAME` takes one library track for a run and is recorded as a use.

### Model

With `music_library.mood_from_script` on, a model reads the script and returns one mood from the moods the manifest lists. An answer outside the list falls back to the kind's `default_mood`, and the decision file (design 0046) records it. With the switch off the kind's default mood applies.

### Tests

- Three renders of one kind in one mood take three different tracks; the fourth takes the first again.
- A track with a licence outside the allowed list, and one whose file is missing, each refuse the config.
- A quiet track and a loud one end at the same measured level in the mix; `gain_db` overrides it.
- A mood outside the manifest falls back to the default.

## Alternatives considered

- **A state file of last uses.** A second record of what `render_choices.jsonl` already holds, and one more file to keep in step.
- **Random with a no-repeat window.** It avoids back-to-back repeats but leaves some tracks unused for weeks.
- **Mood by keyword match.** A list of words per mood misses a script that never names its tone.

## Rollout

The library is used only where an identity names it. `music_library.mood_from_script` ships off; turn it on after its picks for a sample of scripts are read against the default mood.

Remove the switch when: the switch stays. An installation with one mood has no use for the call.

## Open questions

- Whether rotation is per kind or across kinds that share a library.

<!-- When the feature is built, append an "As built" section: what differs from the design, and the measurements taken. -->
