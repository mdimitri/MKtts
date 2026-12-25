from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from .mk_numbers import normalize_mk_numbers

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_BRACKET_NOISE_RE = re.compile(r"\[[^\]]*\]|\([^\)]*музика[^\)]*\)", re.IGNORECASE)
_SPEAKER_CHANGE_RE = re.compile(r"^\s*(?:>>+|&gt;&gt;+|-)\s*")
_WHITESPACE_RE = re.compile(r"\s+")
_SRT_TIME_RE = re.compile(
    r"(\d{2}):(\d{2}):(\d{2})[,.](\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2})[,.](\d{3})"
)


@dataclass
class CaptionSegment:
    start_sec: float
    end_sec: float
    text: str
    speaker_change: bool = False


def clean_caption_text(text: str) -> tuple[str, bool]:
    """Strip HTML tags, YouTube >> speaker-change markers, and noise tags."""
    text = _HTML_TAG_RE.sub("", text)
    text = text.replace("&gt;", ">").replace("&lt;", "<").replace("&amp;", "&")
    speaker_change = bool(_SPEAKER_CHANGE_RE.match(text))
    text = _SPEAKER_CHANGE_RE.sub("", text)
    text = _BRACKET_NOISE_RE.sub(" ", text)
    text = normalize_mk_numbers(text)
    text = text.replace("\u200b", "").replace("\ufeff", "")
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text, speaker_change


def _hms_to_sec(h: str, m: str, s: str, ms: str) -> float:
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


def parse_srt_or_vtt(path: Path) -> list[CaptionSegment]:
    """
    Parse .srt or .vtt captions and fix YouTube's 2-line rolling window timestamps.

    In YouTube TTML->SRT auto-captions, cue[i].end_sec is when line i scrolls off the
    2-line box (usually cue[i+2].start_sec), NOT when line i stops being spoken.
    The true spoken end of cue[i] when overlapping is cue[i+1].start_sec.
    """
    raw = path.read_text(encoding="utf-8", errors="replace")
    blocks = re.split(r"\r?\n\s*\r?\n", raw.strip())
    cues: list[CaptionSegment] = []

    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if not lines:
            continue
        time_idx = -1
        match = None
        for i, ln in enumerate(lines):
            m = _SRT_TIME_RE.search(ln)
            if m:
                time_idx = i
                match = m
                break
        if match is None:
            continue

        start = _hms_to_sec(*match.groups()[:4])
        end = _hms_to_sec(*match.groups()[4:])
        text, spk_change = clean_caption_text(" ".join(lines[time_idx + 1 :]))
        if not text or end <= start:
            continue

        # Deduplicate exact repeats from rolling captions
        if cues and cues[-1].text == text:
            cues[-1].end_sec = max(cues[-1].end_sec, end)
            continue

        # CRITICAL FIX for YouTube 2-line rolling captions:
        # When cue[i+1] starts before cue[i].end_sec, cue[i] actually finished speaking
        # right when cue[i+1] started (cue[i].end_sec is just display persistence).
        if cues and start < cues[-1].end_sec:
            cues[-1].end_sec = round(max(cues[-1].start_sec + 0.08, start), 3)

        cues.append(
            CaptionSegment(
                start_sec=round(start, 3),
                end_sec=round(end, 3),
                text=text,
                speaker_change=spk_change,
            )
        )

    # Cap any final cue before a long pause whose display duration lingered > 6s
    for i, c in enumerate(cues):
        max_reasonable = max(2.2, len(c.text) / 6.5)
        if (c.end_sec - c.start_sec) > max_reasonable:
            c.end_sec = round(c.start_sec + max_reasonable, 3)

    return cues


def parse_json3(path: Path) -> list[CaptionSegment]:
    """
    Parse YouTube json3 at the WORD level using exact (tStartMs + tOffsetMs) timestamps,
    then re-group into exact sentence-level cues so cuts never happen mid-phrase.
    """
    data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    events = data.get("events", [])

    # 1. Extract every spoken word with exact start time
    words: list[dict[str, float | str | bool]] = []
    for ev in events:
        segs = ev.get("segs")
        if not segs:
            continue
        ev_start_ms = int(ev.get("tStartMs", 0))
        for seg in segs:
            raw_tok = seg.get("utf8", "")
            if not raw_tok or raw_tok == "\n":
                continue
            tok, spk_change = clean_caption_text(raw_tok)
            if not tok:
                continue
            offset_ms = int(seg.get("tOffsetMs", 0))
            t_sec = round((ev_start_ms + offset_ms) / 1000.0, 3)
            # Split multi-word tokens cleanly if any exist inside one seg
            sub_words = tok.split()
            for idx, sw in enumerate(sub_words):
                words.append(
                    {
                        "start": t_sec,
                        "text": sw,
                        "speaker_change": spk_change and idx == 0,
                    }
                )

    if not words:
        return []

    # 2. Compute each word's spoken end time from the next word's start time
    for i, w in enumerate(words):
        est_dur = max(0.18, min(0.85, len(str(w["text"])) * 0.075))
        if i + 1 < len(words):
            next_start = float(words[i + 1]["start"])
            gap = next_start - float(w["start"])
            if 0.0 < gap <= est_dur + 0.35:
                w["end"] = next_start
            elif gap > est_dur + 0.35:
                w["end"] = round(float(w["start"]) + est_dur, 3)
            else:
                w["end"] = round(float(w["start"]) + 0.12, 3)
        else:
            w["end"] = round(float(w["start"]) + est_dur, 3)

    # 3. Group words into clean sentence/clause cues (splitting on . ? !, >>, >0.55s pause,
    #    or at the widest inter-word gap when an unpunctuated stretch approaches 8.5s)
    cues: list[CaptionSegment] = []
    buf: list[dict[str, float | str | bool]] = [words[0]]

    def flush_slice(slice_words: list[dict[str, float | str | bool]]) -> None:
        if not slice_words:
            return
        txt = _WHITESPACE_RE.sub(" ", " ".join(str(x["text"]) for x in slice_words)).strip()
        s0 = float(slice_words[0]["start"])
        e0 = float(slice_words[-1]["end"])
        if txt and e0 > s0:
            cues.append(
                CaptionSegment(
                    start_sec=round(s0, 3),
                    end_sec=round(e0, 3),
                    text=txt,
                    speaker_change=bool(slice_words[0]["speaker_change"]),
                )
            )

    for w in words[1:]:
        w_start = float(w["start"])
        w_spk = bool(w["speaker_change"])
        prev_end = float(buf[-1]["end"])
        gap = w_start - prev_end
        prev_ended_sentence = str(buf[-1]["text"]).endswith((".", "?", "!"))
        cur_dur = prev_end - float(buf[0]["start"])

        if w_spk or prev_ended_sentence or gap > 0.55:
            flush_slice(buf)
            buf = [w]
        elif cur_dur >= 8.5 and len(buf) >= 4:
            # Find the widest inter-word pause in the second half of buf instead of cutting mid-phrase
            best_split = len(buf)
            best_gap = -1.0
            half = max(2, len(buf) // 2)
            for j in range(half, len(buf)):
                g = float(buf[j]["start"]) - float(buf[j - 1]["end"])
                if g > best_gap:
                    best_gap = g
                    best_split = j
            flush_slice(buf[:best_split])
            buf = buf[best_split:] + [w]
        else:
            buf.append(w)

    flush_slice(buf)
    return cues


def parse_captions(path: Path) -> list[CaptionSegment]:
    ext = path.suffix.lower()
    if ext == ".json3":
        return parse_json3(path)
    return parse_srt_or_vtt(path)


def merge_into_utterances(
    cues: list[CaptionSegment],
    min_sec: float = 2.0,
    max_sec: float = 10.0,
    max_gap_sec: float = 0.75,
) -> list[CaptionSegment]:
    """Merge short caption cues into TTS utterances (2-10s), always splitting on speaker turns (>>)."""
    if not cues:
        return []

    merged: list[CaptionSegment] = []
    cur_start = cues[0].start_sec
    cur_end = cues[0].end_sec
    cur_texts = [cues[0].text]
    cur_spk_change = cues[0].speaker_change

    def flush() -> None:
        joined = _WHITESPACE_RE.sub(" ", " ".join(cur_texts)).strip()
        if joined and cur_end > cur_start:
            merged.append(
                CaptionSegment(
                    start_sec=round(cur_start, 3),
                    end_sec=round(cur_end, 3),
                    text=joined,
                    speaker_change=cur_spk_change,
                )
            )

    for cue in cues[1:]:
        gap = cue.start_sec - cur_end
        projected_dur = cue.end_sec - cur_start
        cur_dur = cur_end - cur_start
        ends_sentence = cur_texts[-1].rstrip().endswith((".", "?", "!"))

        should_split = (
            cue.speaker_change
            or projected_dur > max_sec
            or gap > max_gap_sec
            or (ends_sentence and cur_dur >= min_sec)
        )
        if should_split:
            flush()
            cur_start = cue.start_sec
            cur_end = cue.end_sec
            cur_texts = [cue.text]
            cur_spk_change = cue.speaker_change
        else:
            cur_end = max(cur_end, cue.end_sec)
            cur_texts.append(cue.text)

    flush()
    return merged
