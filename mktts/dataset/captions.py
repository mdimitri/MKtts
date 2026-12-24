from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_BRACKET_NOISE_RE = re.compile(r"\[[^\]]*\]|\([^\)]*музика[^\)]*\)", re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"\s+")
_SRT_TIME_RE = re.compile(
    r"(\d{2}):(\d{2}):(\d{2})[,.](\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2})[,.](\d{3})"
)


@dataclass
class CaptionSegment:
    start_sec: float
    end_sec: float
    text: str


def clean_caption_text(text: str) -> str:
    text = _HTML_TAG_RE.sub("", text)
    text = _BRACKET_NOISE_RE.sub(" ", text)
    text = text.replace("\u200b", "").replace("\ufeff", "")
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text


def _hms_to_sec(h: str, m: str, s: str, ms: str) -> float:
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


def parse_srt_or_vtt(path: Path) -> list[CaptionSegment]:
    """Parse .srt or .vtt, stripping HTML tags and resolving overlapping rolling cues."""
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
        text = clean_caption_text(" ".join(lines[time_idx + 1 :]))
        if not text or end <= start:
            continue

        # Deduplicate exact repeats from rolling captions
        if cues and cues[-1].text == text:
            cues[-1].end_sec = max(cues[-1].end_sec, end)
            continue

        # Fix overlapping rolling cue boundaries (e.g. YouTube TTML->SRT)
        if cues and start < cues[-1].end_sec:
            midpoint = round((start + cues[-1].end_sec) / 2.0, 3)
            cues[-1].end_sec = max(cues[-1].start_sec + 0.1, midpoint)
            start = midpoint

        cues.append(CaptionSegment(start_sec=start, end_sec=end, text=text))

    return cues


def parse_json3(path: Path) -> list[CaptionSegment]:
    """Parse YouTube json3 word-level captions into clean timed cues."""
    data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    events = data.get("events", [])
    cues: list[CaptionSegment] = []

    for ev in events:
        segs = ev.get("segs")
        if not segs:
            continue
        t_start_ms = ev.get("tStartMs", 0)
        d_dur_ms = ev.get("dDurationMs", 0)
        text = clean_caption_text("".join(s.get("utf8", "") for s in segs))
        if not text:
            continue
        start = t_start_ms / 1000.0
        end = (t_start_ms + max(d_dur_ms, 200)) / 1000.0
        if cues and start < cues[-1].end_sec:
            cues[-1].end_sec = max(cues[-1].start_sec + 0.08, start)
        cues.append(CaptionSegment(start_sec=start, end_sec=end, text=text))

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
    max_gap_sec: float = 0.85,
) -> list[CaptionSegment]:
    """Merge short caption cues into natural TTS-sized utterances (2-10s)."""
    if not cues:
        return []

    merged: list[CaptionSegment] = []
    cur_start = cues[0].start_sec
    cur_end = cues[0].end_sec
    cur_texts = [cues[0].text]

    def flush() -> None:
        text = clean_caption_text(" ".join(cur_texts))
        if text and cur_end > cur_start:
            merged.append(CaptionSegment(round(cur_start, 3), round(cur_end, 3), text))

    for cue in cues[1:]:
        gap = cue.start_sec - cur_end
        projected_dur = cue.end_sec - cur_start
        cur_dur = cur_end - cur_start
        ends_sentence = cur_texts[-1].rstrip().endswith((".", "?", "!"))

        should_split = (
            projected_dur > max_sec
            or gap > max_gap_sec
            or (ends_sentence and cur_dur >= min_sec)
        )
        if should_split:
            flush()
            cur_start = cue.start_sec
            cur_end = cue.end_sec
            cur_texts = [cue.text]
        else:
            cur_end = max(cur_end, cue.end_sec)
            cur_texts.append(cue.text)

    flush()
    return merged
