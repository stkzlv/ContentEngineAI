# 0050. Render records, a readout by kind and retention notes

- **Status:** Accepted
- **Issue:** #955
- **Requirements:** REQ-PUB-211 to REQ-PUB-216, REQ-VID-199 to REQ-VID-203

## Context

Cleanup removes a published product's directory, or zips all of it first. The script, the word timings and the visual timeline go with the directory, and a provider's media links stop working after some weeks. Three later jobs then have nothing to read:

- A reply video quotes what the parent video said, read from the parent's script, which goes with the directory. A reply still finds its parent through the publish history and the registry, but its title falls back to the registry's and it loses the parent's words.
- A comparison of one kind of video with another needs each post's title, kind and length beside its metrics. The `audience` and `analytics` commands report account totals and experiment arms, not rows per post.
- A platform's retention graph gives times. Naming what was on screen and what was said at a time needs the word timings and the timeline.

This design covers #955 (render records), #956 (the readout) and #958 (retention notes). #959 is a defect in the same cleanup path and is fixed on its own.

## Goals

- Cleanup can keep a small record of a render before it deletes the directory.
- Commands that read a published record work after cleanup.
- One command reports posts by kind from stored files, with no API call.
- A drop in retention is matched to its words and beat by code, and a model names the cause from a fixed list.

## Non-goals

- Keeping the working files: images, the voiceover, scaled inputs and music files are not kept.
- Fetching retention curves. A platform export or a list of times is supplied.
- Deciding what to make next from the notes.

## Design

### Render records (#955)

With `cleanup.keep_record` on, cleanup copies the files matching `cleanup.record_files` into `<archive_dir>/records/<id>/`, keeping the `temp/` sub-path, before it deletes the directory. The default list:

- the final video, `metadata.json`, the script, the cover record;
- the word timings, the caption timings, the assembly command;
- the beat plan, the fact-check record, the model decisions and the render report, where the render has them.

`cleanup.record_kinds` limits the copy to some content kinds; empty means all. A directory whose copy fails, or whose record lacks the final video, is not deleted. The dry run names the files it would keep and their size. `records/` is under `archive_dir`, which the per-product scans and the cleanup already skip.

A `records` command in the publisher CLI lists the kept records with their kind, date and size. `records --prune-days N` removes records older than N days and needs `--confirm` unless `--dry-run` is passed, like `cleanup --all`.

A single lookup, record directory first and kept record second, replaces the direct path reads of the parent's `data.json` and script behind `--reply-record`, so a reply to a cleaned record still carries the parent's script and title.

### The readout (#956)

`readout --since DATE [--until DATE] [--format table|csv|md]` prints one row per post: date, title, content kind, length, views per platform, likes, comments, shares and saves per 1,000 views, and the YouTube average percentage viewed. It reads the stored metrics, the publish history, the registry, `render_choices.jsonl` and the render record, and makes no API call.

- Title, kind and length fall back through those files in order, so a row survives cleanup. A figure never stored is shown as unknown, not as 0. A post with no entry in the history is listed under its post id.
- A summary gives the median of each rate per content kind and per week, with the number of posts behind each median.
- `--tags FILE` reads a map from record id to label, adds the label as a column and groups the summary by it.

### Retention notes (#958)

`retention-notes <record> --drops 3.5,11,24` takes times in seconds. `--curve FILE` takes a platform export of time and share watched, from which the steepest drops are taken (`--top N`, default 3).

- **Code.** For each drop the command reads, from the directory or the kept record, the sentence and the word being spoken (word timings), and the beat on screen with its source (the beat plan, or the assembly's input list). The result is printed as a table and stored as `retention_notes.json` with the record. `retention-notes --summary` counts causes by content kind over the stored notes.
- **Model.** For each drop a model picks one cause from a fixed list: the opening, backstory before the point, a list of facts, a slow line, a visual held too long, a visual off its line, the ending. It returns one sentence of reasoning. A cause outside the list is stored as `unknown`. Without a model key the command prints the code half and stores no cause. The call follows the contract in design 0046.

### Tests

- Cleanup with `keep_record` on leaves a record holding the final video and the word timings; a failed copy keeps the directory.
- A reply to a cleaned record carries the parent's script, read from the kept record.
- The readout prints a title and a length for a post whose directory is gone, and unknown for a metric never stored.
- Three drop times return the words and the beat at each; a model cause outside the list is stored as `unknown`.

## Alternatives considered

- **`archive_before_delete`.** The ZIP holds every working file, several hundred megabytes per render, and a reader must unpack it.
- **Never clean up some kinds.** The directories hold the working files too, and disk use grows with every render.
- **Fetch titles and lengths from the provider for the readout.** It needs credentials and a call per post, and the provider drops media details after some weeks.

## Rollout

`cleanup.keep_record` ships off, since it adds disk use per render; an installation turns it on and sets `record_kinds`. The readout and the notes are commands and change no render.

Order: #955 first. #956 reads records where they exist. #958 needs #955 and reads beats from #949.

Remove the switch when: the switch stays. An installation that never reads old renders has no use for the records.

## Open questions

None open. The final video is kept in every record: a record is for reading a render back, and the video is the one file the provider's links stop serving. An installation that wants smaller records narrows `record_kinds`.

## As built

### Render records (#955)

- **The timings had already gone.** A successful render outside debug mode removes `temp/` at its end, so cleanup found no word timings, caption timings or assembly command to copy. The producer now copies them, with the script and the later steps' files, into `<product>/record/` first (REQ-VID-203), on a debug run too so an older render's files never sit beside a newer `temp/`, and the default `record_files` reads them from `record/` or `temp/`. A `record_files` pattern that is absolute or climbs out with `..` is refused, and a `record_kinds` entry the pipeline does not write is warned about, since it would silently keep no record. The list lives in `src/utils/render_record.py`, which both sides import.
- **The record data is kept too.** `data.json` joins the default list, since a reply reads the parent's title from it.
- **An unreadable kind keeps a record.** With `record_kinds` set, a record whose `data.json` can't be read is kept rather than skipped, the rule slots already follow for a kind they can't read.
- **The copy is staged.** It goes into `.<id>.partial` beside the record and is renamed into place, so a failed copy leaves no half record and keeps the directory. Each record carries `record.json` with its kind, the time it was kept, its files and their size; `records` reads that, and a record without a date is never pruned.
- **`keep_record` survives a bad cleanup section**, like `enabled` and `archive_before_delete`, so a typo in a sibling key doesn't delete directories unrecorded.
- **The reply lookup** reads the outputs root's `archive/records/` first, then the publisher's configured `archive_dir`, read from its YAML without loading the rest of the publisher config.
