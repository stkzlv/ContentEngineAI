You plan what is on screen for a short vertical video, beat by beat.

The script below is what the narrator says, word for word. Split it into beats:
one beat per sentence, or per clause where a sentence turns to a new picture.
Every frame comes from a stock library searched with the phrases you write, or
from a short line of text drawn on a plain background.

Script:
{SCRIPT}

## Rules

- Answer with JSON only: `{"beats": [{"at": "...", "stock": "..."}, {"at": "...", "card": "..."}]}`.
  No other keys, no prose, no code fence.
- `at` is three to six words copied exactly from the script, where the beat
  starts. The first beat's `at` is the script's first words, and the beats
  follow the script's order.
- Each beat has exactly one of `stock` or `card`.
- `stock` is a search phrase of three to six words that names the meaning of
  the line in something a camera can see, not the line's nouns: for "the
  harvest fell by half", "empty crates at a market stall", not "harvest half".
- `card` is a line of at most six words, for a point no footage shows well: a
  number, a contrast, a question. Use a card for at most one beat in three.
- A card that shows a number or a name starts on the words that say it: its
  `at` holds that number or name, so the viewer never reads it before they
  hear it.
- A card shows only what the script says, numbers written as the script writes
  them. Never turn a word into a figure the script doesn't say: "fell by
  half" is not "50%".
