#!/usr/bin/env python3
"""Generate Markdown podcast show notes locally. Install: pip install faster-whisper."""

import argparse
import math
import re
import shutil
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    text: str


STOP = set("""
a about all also am an and any are as at be because been but by can could did
do does for from had has have he her here him his how i if in into is it its
just like me more my not of on one or our out really she so some than that the
their them then there these they thing this those to up us very was we well
were what when which who will with would yeah you your
""".split())

WORDS = re.compile(r"[^\W_]+(?:['’][^\W_]+)*", re.UNICODE)
TRANSITION = re.compile(
    r"^(?:so[, ]+)?(?:moving on|speaking of|on (?:a|another) "
    r"(?:different )?(?:note|topic)|let['’]s (?:talk|turn|move)|"
    r"next (?:up|question|topic)|turning to|what about)\b", re.I
)
SPLIT = re.compile(r"""(?<=[.!?])\s+(?=\S)|(?<=[。！？])(?=\S)""")
END = re.compile(r"""[.!?。！？]["'”’)]*$""")
INSIGHT = re.compile(
    r"\b(?:instead|because|never|always|remember|lesson|learned|"
    r"the key|the point|in fact|matters|the difference)\b", re.I
)


def terms(text):
    return Counter(w for w in WORDS.findall(text.casefold())
                   if len(w) > 1 and w not in STOP and not w.isdigit())


def clip(text, limit):
    if len(text) <= limit:
        return text
    prefix = text[:limit - 1]
    split = prefix.rfind(" ")
    if split > limit // 2:
        prefix = prefix[:split]
    return prefix.rstrip(",;: -") + "…"


def markdown(text):
    # A '!' only introduces Markdown syntax when immediately before '['.
    text = re.sub(r"!(?=\[)", r"\\!", text)
    text = re.sub(r"([\\`*_{}\[\]<>#|~])", r"\\\1", text)
    # Escape lone ampersands without double-escaping existing entities.
    text = re.sub(r"&(?!#\d+;|#[xX][0-9a-fA-F]+;|[A-Za-z][A-Za-z0-9]*;)", "&amp;", text)
    return text


def stamp(seconds):
    hours, rest = divmod(int(seconds), 3600)
    minutes, seconds = divmod(rest, 60)
    return (f"{hours}:{minutes:02}:{seconds:02}" if hours
            else f"{minutes:02}:{seconds:02}")


def transcribe(audio, model):
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError(
            "cannot import faster-whisper; install it with "
            f"'python -m pip install faster-whisper' ({exc})"
        ) from exc

    engine = WhisperModel(model, device="cpu", compute_type="int8")
    raw, _ = engine.transcribe(str(audio), vad_filter=True)
    result = []
    for item in raw:
        text = " ".join(item.text.split())
        if not text:
            continue
        start, end = float(item.start), float(item.end)
        if not (math.isfinite(start) and math.isfinite(end) and 0 <= start <= end):
            raise ValueError("transcriber returned invalid timestamps")
        result.append(Segment(start, end, text))
    if not result:
        raise ValueError(
            "transcriber produced no usable segments "
            "(no speech detected or empty model output)"
        )
    return sorted(result, key=lambda s: s.start)


def similarity(left, right):
    norm = math.sqrt(sum(n*n for n in left.values()) *
                     sum(n*n for n in right.values()))
    return sum(n * right[w] for w, n in left.items()) / norm if norm else 0.0


def chapter_starts(segments, maximum):
    duration = segments[-1].end - segments[0].start
    spacing = max(15.0, min(90.0, duration / min(maximum * 2, 1000)))
    vocab = [terms(s.text) for s in segments]
    candidates = []
    for i in range(1, len(segments)):
        gap = segments[i].start - segments[i - 1].end
        if gap < 0.35:
            continue
        before = sum(vocab[max(0, i - 4):i], Counter())
        after = sum(vocab[i:i + 4], Counter())
        shift = 1 - similarity(before, after) if before and after else 0
        cue = bool(TRANSITION.match(segments[i].text))
        if gap >= 2 or cue or (shift > 0.75 and gap >= 0.8):
            candidates.append((min(gap, 12) + 2 * shift + 3 * cue, i))

    chosen = [0]
    for _, i in sorted(candidates, reverse=True):
        if len(chosen) >= maximum:
            break
        t = segments[i].start
        if segments[-1].end - t >= spacing and all(
            abs(t - segments[j].start) >= spacing for j in chosen
        ):
            chosen.append(i)
    return sorted(chosen)


def lines(segments):
    """Merge short fragments across ASR segment boundaries without inventing text."""
    pending = ""
    start = end = 0.0
    for s in segments:
        if pending and (s.start - end >= 1.5 or len(pending) >= 300):
            yield start, pending
            pending = ""
        for piece in SPLIT.split(s.text):
            if not pending:
                start = s.start
            pending = (pending + " " + piece).strip()
            if END.search(pending):
                yield start, pending
                pending = ""
        end = s.end
    if pending:
        yield start, pending


def quote_choices(segments):
    ranked = []
    for index, (t, text) in enumerate(lines(segments)):
        count = len(WORDS.findall(text))
        if not count:
            continue
        score = (2.5 * bool(INSIGHT.search(text)) + bool(END.search(text))
                 + min(1, len(terms(text)) / 8)
                 - abs(count - 18) / 13 - 2 * (count < 5))
        ranked.append((-score, index, t, text))
    choices, seen = [], set()
    for _, _, t, text in sorted(ranked):
        key = tuple(WORDS.findall(text.casefold()))
        if key not in seen:
            choices.append((t, text))
            seen.add(key)
        if len(choices) == 5:
            break
    return sorted(choices, key=lambda item: item[0])


def render(segments, maximum):
    starts = chapter_starts(segments, maximum)
    opening = []
    for s in segments[:starts[1] if len(starts) > 1 else len(segments)]:
        if s.start - segments[0].start >= 60:
            break
        opening.append(s)
    sentences = [text for _, text in lines(opening)]
    summary = clip(" ".join(sentences[:3]), 550) if sentences else ""
    lead_candidates = [t for t in sentences[:5] if t.strip()]
    lead = (max(lead_candidates, key=lambda text: min(12, len(terms(text))))
            if lead_candidates else summary)
    title = clip(lead, 80).rstrip(".")
    if not title:
        title = clip(summary or segments[0].text, 80).rstrip(".")
    if not title:
        title = "Podcast episode"
    doc = [f"# {markdown(title)}", "", "## Summary", "", markdown(summary),
           "", "## Chapters", ""]
    for i, stop in zip(starts, starts[1:] + [len(segments)]):
        preview = segments[i:min(stop, i + 4)]
        texts = [s.text for s in preview]
        lead = (max(texts, key=lambda x: min(10, len(terms(x))))
                if texts else "(no text)")
        doc.append(f"- **{stamp(segments[i].start)}** — {markdown(clip(lead, 78))}")
    doc.extend(["", "## Quotes", ""])
    for t, text in quote_choices(segments):
        doc.extend([f"> {markdown(text)}", ">", f"> — {stamp(t)}", ""])
    doc.extend(["## Full transcript", ""])
    for s in segments:
        doc.extend([f"**{stamp(s.start)}** {markdown(s.text)}", ""])
    return "\n".join(doc)


def write_notes(path, text):
    temp = None
    try:
        # Prefer the output directory for an atomic rename; fall back to the
        # system temporary directory if that fails.
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", newline="\n",
                dir=str(path.parent), prefix=".show-notes-", delete=False
            ) as f:
                temp = Path(f.name)
                f.write(text)
            temp.replace(path)
            return
        except OSError:
            if temp is not None:
                try:
                    temp.unlink()
                except FileNotFoundError:
                    pass
                temp = None
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n",
            prefix=".show-notes-", delete=False
        ) as f:
            temp = Path(f.name)
            f.write(text)
        shutil.move(str(temp), str(path))
        temp = None
    finally:
        if temp is not None:
            try:
                temp.unlink()
            except OSError:
                pass


def main():
    parser = argparse.ArgumentParser(
        description="Transcribe audio on the local CPU and generate Markdown show notes. "
                    "Requires faster-whisper (pip install faster-whisper), imported only when transcribing.",
        add_help=False,
    )
    parser.add_argument("-h", "--help", action="help", default=argparse.SUPPRESS,
                        help="show this help message and exit")
    parser.add_argument("audio", type=Path, help="input audio file")
    parser.add_argument("--model", default="small",
                        help="faster-whisper model name (downloaded if missing) "
                             "or local model directory; default: small")
    parser.add_argument("--out", type=Path,
                        help="output Markdown path; default: AUDIO_STEM.show-notes.md")
    parser.add_argument("--max-chapters", type=int, default=8,
                        help="maximum number of chapters, including the opening (default: 8)")
    args = parser.parse_args()
    if args.max_chapters < 1:
        parser.error("--max-chapters must be positive")
    try:
        if not args.audio.is_file():
            parser.error(f"not an audio file: {args.audio}")
        out = args.out or args.audio.with_suffix(".show-notes.md")
        if out.exists() and (not out.is_file() or out.samefile(args.audio)):
            parser.error("--out must be a regular file distinct from the input")
        if not out.parent.is_dir():
            parser.error(f"output directory does not exist: {out.parent}")
        segments = transcribe(args.audio, args.model)
        write_notes(out, render(segments, args.max_chapters))
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"{parser.prog}: error: {exc}", file=sys.stderr)
        return 1
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
