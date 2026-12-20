# 0049. Checks on the finished render

- **Status:** Accepted
- **Issue:** #954
- **Requirements:** REQ-VID-190 to REQ-VID-197

## Context

After assembly the producer probes the file: it exists, it has a duration, and the subtitle step ran. A render that is quiet, holds a frozen frame, plays black for two seconds, draws two caption groups at once, or drops a word in the final mix passes, and the defect is found by watching the video.

Each of these can be measured from the file with FFmpeg filters and the transcription the producer already runs.

## Goals

- One step that measures the finished file and writes what it measured.
- Defects a filter can find are reported with their times.
- Two defects are corrected without a re-render: loudness and the streaming layout.
- A model looks at frames only for what a filter can't see, and its findings never fail a run.

## Non-goals

- Judging whether the video is good.
- Re-rendering. A check reports, or corrects with the video stream copied.
- Checks on the published post; the publisher verifies those.

## Design

### The step

`check_render` is a pipeline step after the captions are burned, in `VALID_STEPS` and runnable alone with `--step check_render`. It writes `render_checks.json` beside the final file: one entry per check with the measured value, the limit, `pass`, `fail` or `corrected`, and the times of each finding. `render_checks.enabled` turns the step on.

### Code

| Check | How it is measured | Finding |
|---|---|---|
| `loudness` | `ebur128`, integrated loudness and true peak | Outside the mix target by more than `loudness_tolerance_lu` (default 1.0) |
| `black` | `blackdetect` | Any black stretch of 0.5 s or more, with its start and length |
| `freeze` | `freezedetect` | A frozen stretch longer than `max_freeze_sec`, outside planned holds |
| `faststart` | the position of the `moov` atom | The index is after the media data |
| `caption_overlap` | the caption segments as burned (open question) | Two caption groups on screen at once |
| `words` | the final mix transcribed, against the script | A changed or missing word, with its time |
| `length` | the container duration | Outside the content kind's target length |

- **Planned holds.** A still image, a text card and a chart's held frame freeze on purpose. The step reads their times from the stored timeline (`temp/beat_plan.json` where a plan exists, the assembly's input list otherwise) and ignores freezes inside them.
- **Corrections.** With `render_checks.correct` on, a loudness finding is corrected by a gain change with the video stream copied, and the file is measured again; the report holds both values. A file without the index first is remuxed. Neither re-encodes video.
- **Caption overlap.** The check reports caption groups on screen at once. It fixes nothing, since this step re-renders nothing; which file it reads is an open question.
- **Words.** The final mix is transcribed with the model the caption step uses and compared with the script by the comparison the performed-voice word check uses, so numerals written for spelled-out numbers and segment edges are not findings.
- **Failing.** `render_checks.fail_on` lists the checks whose `fail` ends the run with an error (default: none). Every other finding is logged and reported, and the run continues.

### Model

With `render_checks.frame_review` on, the step builds a contact sheet of evenly spaced frames and a vision model returns findings from a fixed list: text cut off at the frame edge, a caption over a title, a clip that contradicts its line, an empty frame. Each finding names a frame. A finding outside the list is dropped. Findings are written to the report under `frame_review` and never fail a run, whatever `fail_on` says. The call follows the contract in design 0046.

### Tests

- A fixture 3 LU under target is corrected, and the report shows both measurements.
- A fixture with a two-second black stretch is reported with its time.
- A freeze inside a planned hold is not a finding; the same freeze outside one is.
- A file with the index last is remuxed and its video stream is byte-identical.
- `fail_on: [black]` fails the run on the black fixture; an empty list does not.
- A model finding outside the fixed list is dropped.

## Alternatives considered

- **Run the checks inside the assembly step.** A check that fails would lose the assembled file, and the checks could not be rerun alone.
- **Normalise loudness for every render.** The mix already targets a level. Correcting only a miss leaves the mix as built and records that it missed.
- **A vision model as the only check.** It can't measure loudness, and it costs a call for what `blackdetect` answers exactly.

## Rollout

The step ships on with `correct` on: it adds a report and changes a file only when the file misses its own target. `frame_review` ships off. Turn `frame_review` on after its findings on a sample of renders are read against the videos. Add a check to `fail_on` once it has produced no false finding over a sample.

Remove the switch when: `render_checks.enabled` and `correct` stay as options, since a run on a slow machine may skip the second transcription.

## Open questions

- Which file the caption-overlap check reads. The pycaps engine separates overlapping segments in memory (REQ-VID-171) and writes no timings; the Whisper file on disk is the input before separation. The burn step likely has to write the segments as burned, for every engine.
- Whether `words` reuses the caption step's transcription when the final mix differs from the voiceover only by the bed.

<!-- When the feature is built, append an "As built" section: what differs from the design, and the measurements taken. -->
