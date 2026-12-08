# 0043. Slots per content kind

- **Status:** Implemented
- **Issue:** #897
- **Requirements:** REQ-PUB-175, REQ-PUB-176, REQ-PUB-177, REQ-PUB-178

## Context

Every recurring slot takes every post. The slot finder returns the next free time, whatever the post is, so an installation that posts two kinds of content cannot give each kind a time of its own: a commentary video rendered first takes the slot meant for a product video. The only way to keep the kinds apart is an explicit `--schedule` time on every additional post.

A second post a day also changes what the analytics sweep has to cover. The sweep measures the `analytics.limit` most recent posts (`REQ-PUB-081`), and a post beyond the limit is never measured.

## Goals

- A slot can name the content kinds it accepts.
- `single`, `schedule` and the global batch all place a post only in a slot that accepts its kind.
- A schedule that outruns the analytics sweep is reported when the config loads.

## Non-goals

- Occupancy per kind. A time holds one post, whatever its kind.
- A kind field on the command line. The kind comes from the rendered record.
- Changing a schedule that names no kinds.

## Design

**The kind of a post.** `src/publisher/content_kind.py` reads the product's `data.json`: the record's `topic_kind` when it has one (`commentary`, `correction`, `reply`), `tutorial` for a topic record without one, and `product` for every other record. A record that cannot be read has no kind and takes any slot, with a warning.

**The slot.** `RecurringSlot` gains `kinds`, a list of kind names, empty by default. A slot with no kinds accepts every kind. A value that is not a list of non-empty names is refused, and the loader skips that slot with a warning, as it does for a bad day or time (`REQ-PUB-013`). A name outside the five kinds the pipeline writes is kept, because a record can carry another kind, and the loader warns, because a misspelt kind matches no post.

```yaml
recurring_schedule:
  slots:
    - day_of_week: wednesday
      time: "10:00:00"
      kinds: [product, tutorial]
    - day_of_week: wednesday
      time: "18:00:00"
      kinds: [commentary, correction, reply]
```

**The finder.** `ScheduleManager.get_next_slot` takes the kind and skips a slot that does not accept it. `next_free_slot`, `find_alternatives` and `resolve_conflict` pass it through, so an alternative offered for a conflict is also a slot for that kind. The kind is read only while some slot names kinds (`ScheduleManager.kind_of`), so a schedule without kinds reads no extra file and behaves as before.

**No slot for a kind.** When no slot accepts the kind, the finder raises `NoSlotForKindError`. `single` exits with an error that names `--schedule`; `schedule` counts the product as failed and goes on; the batch counts it as failed, before it uploads the video. The batch does not fall back to publishing on the spot, which is what it does when every slot is taken: a missing slot is a configuration gap, and an unplanned immediate post is the outcome the feature exists to prevent.

**The `schedule` cursor.** `schedule` places several videos in one run and moves a cursor past each slot it fills. One cursor for every kind would move a product video past the morning slot of a day whose evening slot a commentary video had just taken. The run keeps one cursor per kind. A dry run also holds the times it has shown, in memory, so two kinds that share an unrestricted slot are not shown at the same time.

**`calendar`.** When any slot names kinds, `calendar` lists each slot with its kinds, or `any`.

**The sweep.** When the config loads with the recurring schedule on, the loader multiplies the number of slots by the five weeks the provider's per-post timeline reaches back (`ANALYTICS_HORIZON_WEEKS`) and warns when the product is larger than `analytics.limit`, naming the value to raise it to.

Tests: `tests/publisher/test_slots_per_content_kind.py`.

## Alternatives considered

- **A kind on the command line (`--kind`).** Rejected: the record already says what it is, and a flag can disagree with it.
- **Separate slot lists per kind.** Rejected: one list keeps occupancy, the calendar and the validation rules in one place, and an unrestricted slot stays expressible.
- **Publishing on the spot when no slot accepts the kind.** Rejected, as above.
- **Raising `analytics.limit` automatically.** Rejected: the limit is also what bounds the sweep's provider calls, so the operator sets it.

## Rollout

Nothing changes until a slot lists `kinds`. The key is a lasting option, not a switch to remove.

## Open questions

None.

## As built

As designed. The per-kind cursor was added when the test for two kinds on one day placed the second video a week late.
