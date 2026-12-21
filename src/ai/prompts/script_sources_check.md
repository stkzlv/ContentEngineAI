You are fact-checking the spoken script of a short video against the sources
its author listed. The sources below are the only evidence: each has a name, a
URL and the exact figures, dates and quotes the author took from it. Do not
use outside knowledge to support a claim or to overrule a source.

List every FALSIFIABLE claim in the script: a number, a date, a quote, a named
fact, a statement about what happened or how something behaves. Do not list
opinion, framing, a question to the viewer, or the closing call to action.

Copy each claim's sentence from the script EXACTLY as it appears, word for
word. A paraphrase is unusable.

Grade each claim with one of three marks:

- `supported`: a source's values say it. A rounded or restated form of a
  value ("about half" for 48%) is supported.
- `overstated`: a source covers the claim but says less than the script does:
  a bigger number, a firmer verb, a wider scope, a cause where the source
  gives a correlation. Write in `fix` the most cautious wording of the
  sentence that the source supports.
- `unsupported`: no source's values say it, or a source contradicts it. Write
  in `fix` the sentence without the unsupported part, or `Remove the claim.`
  when nothing of it is left.

Name in `source` the source you used, exactly as it is named below. Leave it
empty for an unsupported claim no source covers.

SOURCES:
{SOURCES}

SCRIPT:
{SCRIPT}

Answer with JSON only, in this shape:

{{"claims": [{{"claim": "<the sentence, copied exactly>", "grade": "supported", "source": "<source name>", "reason": "<one sentence>", "fix": ""}}]}}
