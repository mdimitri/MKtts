from __future__ import annotations

import csv
import hashlib
import random
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Callable

import numpy as np
import soundfile as sf
from scipy import signal

from ..config import get_paths, load_config
from ..db import Database
from .captions import merge_into_utterances, parse_captions

AUDIO_EXTS = {".m4a", ".mp3", ".wav", ".flac", ".ogg", ".opus", ".mp4", ".webm", ".mkv"}
CAPTION_EXTS = (".mk.json3", ".mk-orig.json3", ".json3", ".mk.srt", ".srt", ".mk.vtt", ".vtt")


def get_ffmpeg_exe() -> str:
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:
        raise RuntimeError(
            "ffmpeg not found on PATH and imageio-ffmpeg is not installed."
        ) from exc


def _episode_id(audio_path: Path) -> str:
    return hashlib.sha1(audio_path.name.encode("utf-8")).hexdigest()[:12]


def _find_matching_caption(audio_path: Path) -> tuple[Path | None, str | None]:
    stem = audio_path.stem
    parent = audio_path.parent
    for ext in CAPTION_EXTS:
        candidate = parent / f"{stem}{ext}"
        if candidate.exists():
            fmt = "json3" if "json3" in ext else ("vtt" if "vtt" in ext else "srt")
            return candidate, fmt
    # Fallback: fuzzy match by video ID in brackets [xxxxxxxxxxx], preferring json3 over srt
    if "[" in stem and "]" in stem:
        vid_tag = stem[stem.rfind("[") : stem.rfind("]") + 1]
        matches = [
            p
            for p in parent.iterdir()
            if p.is_file() and vid_tag in p.name and p.suffix.lower() in {".json3", ".srt", ".vtt"}
        ]
        matches.sort(key=lambda p: (0 if p.suffix.lower() == ".json3" else 1, p.name))
        if matches:
            p = matches[0]
            return p, p.suffix.lower().lstrip(".")
    return None, None


def scan_input_directory(db: Database, include_legacy_dataset: bool = True) -> list[dict[str, Any]]:
    """Discover podcast audio + caption pairs in input/ (and optionally legacy dataset/)."""
    paths = get_paths()
    search_dirs = [paths["input"]]
    if include_legacy_dataset and paths["legacy_dataset"].exists():
        search_dirs.append(paths["legacy_dataset"])

    existing_by_id = {e["id"]: e for e in db.list_episodes()}
    discovered: list[dict[str, Any]] = []

    for directory in search_dirs:
        if not directory.exists():
            continue
        for p in sorted(directory.iterdir()):
            if not p.is_file() or p.suffix.lower() not in AUDIO_EXTS:
                continue
            ep_id = _episode_id(p)
            cap_path, cap_fmt = _find_matching_caption(p)
            prev = existing_by_id.get(ep_id, {})
            ep = {
                "id": ep_id,
                "filename": p.name,
                "audio_path": str(p),
                "caption_path": str(cap_path) if cap_path else None,
                "caption_format": cap_fmt,
                "duration_sec": prev.get("duration_sec", 0.0),
                "status": prev.get("status", "discovered"),
                "clip_count": prev.get("clip_count", 0),
            }
            db.upsert_episode(ep)
            discovered.append(ep)

    return db.list_episodes()


def convert_to_wav(src_audio: Path, dst_wav: Path, sample_rate: int = 22050) -> float:
    """Convert any podcast audio to mono 16-bit PCM WAV and return duration in seconds."""
    ffmpeg = get_ffmpeg_exe()
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(src_audio),
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-sample_fmt",
        "s16",
        "-vn",
        str(dst_wav),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    info = sf.info(str(dst_wav))
    return float(info.duration)


def _snap_to_silence_valley(
    audio: np.ndarray,
    sr: int,
    sample_idx: int,
    back_sec: float = 0.04,
    forward_sec: float = 0.12,
    frame_sec: float = 0.04,
) -> int:
    """Snap a cut boundary to the quietest RMS energy valley in [-back_sec, +forward_sec]."""
    frame = max(1, int(sr * frame_sec))
    lo = max(0, sample_idx - int(sr * back_sec))
    hi = min(audio.size - frame, sample_idx + int(sr * forward_sec))
    if hi <= lo:
        return max(0, min(audio.size, sample_idx))
    hop = max(1, int(sr * 0.01))
    best_pos = sample_idx
    best_e = float("inf")
    for pos in range(lo, hi, hop):
        e = float(np.mean(audio[pos : pos + frame] ** 2))
        if e < best_e:
            best_e = e
            best_pos = pos + frame // 2
    return best_pos


def _trim_silence(
    audio: np.ndarray,
    sr: int,
    threshold_db: float = -40.0,
    pad_sec: float = 0.12,
) -> np.ndarray:
    if audio.size == 0:
        return audio
    frame_len = int(sr * 0.02)
    hop = max(1, frame_len // 2)
    if audio.size < frame_len:
        return audio
    n_frames = 1 + (audio.size - frame_len) // hop
    rms = np.array(
        [
            np.sqrt(np.mean(audio[i * hop : i * hop + frame_len] ** 2) + 1e-12)
            for i in range(n_frames)
        ]
    )
    db = 20.0 * np.log10(rms + 1e-12)
    active = np.where(db > threshold_db)[0]
    if active.size == 0:
        return audio
    pad_samples = int(pad_sec * sr)
    start = max(0, int(active[0] * hop) - pad_samples)
    end = min(audio.size, int(active[-1] * hop + frame_len) + pad_samples)
    return audio[start:end]


def _audio_quality_metrics(audio: np.ndarray, sr: int) -> tuple[float, float]:
    """Return (rms_db, rough_snr_db)."""
    if audio.size == 0:
        return -90.0, 0.0
    rms = float(np.sqrt(np.mean(audio**2) + 1e-12))
    rms_db = round(20.0 * np.log10(rms + 1e-12), 2)

    frame_len = max(1, int(sr * 0.025))
    n = audio.size // frame_len
    if n < 4:
        return rms_db, 15.0
    frames = audio[: n * frame_len].reshape(n, frame_len)
    frame_energy = np.mean(frames**2, axis=1) + 1e-12
    noise_floor = float(np.percentile(frame_energy, 10))
    speech_level = float(np.percentile(frame_energy, 90))
    snr_db = round(10.0 * np.log10(max(speech_level, 1e-12) / max(noise_floor, 1e-12)), 2)
    return rms_db, snr_db


def process_episode(
    db: Database,
    episode_id: str,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Convert episode audio, parse captions, slice into 2-10s WAV clips, filter outliers, and index."""
    cfg = load_config()
    paths = get_paths(cfg)
    audio_cfg = cfg.get("audio", {})
    clean_cfg = cfg.get("cleaning", {})

    sr = int(audio_cfg.get("sample_rate", 24000))
    min_sec = float(audio_cfg.get("min_clip_sec", 1.4))
    max_sec = float(audio_cfg.get("max_clip_sec", 10.0))
    pad_sec = float(audio_cfg.get("pad_silence_sec", 0.12))
    min_cps = float(clean_cfg.get("min_chars_per_sec", 5.0))
    max_cps = float(clean_cfg.get("max_chars_per_sec", 26.0))
    val_ratio = float(clean_cfg.get("val_split_ratio", 0.05))

    episodes = {e["id"]: e for e in db.list_episodes()}
    ep = episodes.get(episode_id)
    if not ep:
        raise ValueError(f"Episode {episode_id} not found")
    if not ep.get("caption_path") or not Path(ep["caption_path"]).exists():
        raise ValueError(f"No caption file found for episode {ep['filename']}")

    def emit(stage: str, pct: float, detail: str) -> None:
        if progress_cb:
            progress_cb({"episode_id": episode_id, "stage": stage, "pct": pct, "detail": detail})

    emit("convert", 10, f"Converting {ep['filename']} to {sr} Hz mono WAV...")
    full_wav_dir = paths["processed"] / "full_wavs"
    full_wav_path = full_wav_dir / f"{episode_id}.wav"
    duration_sec = convert_to_wav(Path(ep["audio_path"]), full_wav_path, sample_rate=sr)
    ep["duration_sec"] = round(duration_sec, 2)
    db.upsert_episode({**ep, "status": "processing"})

    emit("captions", 30, "Parsing & merging Macedonian captions...")
    cues = parse_captions(Path(ep["caption_path"]))
    utterances = merge_into_utterances(cues, min_sec=min_sec, max_sec=max_sec)

    emit("slicing", 45, f"Slicing {len(utterances)} candidate clips...")
    full_audio, file_sr = sf.read(str(full_wav_path), dtype="float32")
    clips_dir = paths["processed"] / "clips" / episode_id
    if clips_dir.exists():
        shutil.rmtree(clips_dir, ignore_errors=True)
    clips_dir.mkdir(parents=True, exist_ok=True)
    mel_cache_dir = paths["processed"] / "mels_vocos24k"
    if mel_cache_dir.exists():
        for old_mel in mel_cache_dir.glob(f"{episode_id}_*.pt"):
            old_mel.unlink(missing_ok=True)
    emb_cache_dir = paths["processed"] / "spk_embs_ecapa"
    if emb_cache_dir.exists():
        for old_emb in emb_cache_dir.glob(f"{episode_id}_*.npy"):
            old_emb.unlink(missing_ok=True)

    # Peak normalize full audio gently to -1 dBFS target
    peak = float(np.max(np.abs(full_audio)) + 1e-9)
    if peak > 0:
        full_audio = full_audio * (0.89 / peak)

    rng = random.Random(42)
    clip_records: list[dict[str, Any]] = []
    total_utts = max(1, len(utterances))

    prev_raw_end = -1
    prev_snapped_end = 0
    for idx, utt in enumerate(utterances):
        raw_start = max(0, int(utt.start_sec * file_sr))
        raw_end = min(full_audio.size, int(utt.end_sec * file_sr))
        if utt.speaker_change:
            # Tight anti-overlap start at a speaker turn: do not reach backward into previous speaker
            start_sample = _snap_to_silence_valley(full_audio, file_sr, raw_start, back_sec=0.02, forward_sec=0.10)
        elif prev_raw_end >= 0 and abs(raw_start - prev_raw_end) <= int(0.12 * file_sr):
            # Contiguous same-speaker utterance: chain directly to previous snapped pause
            start_sample = prev_snapped_end
        else:
            # Start after silence/beginning: bias backward so first syllable is never clipped
            start_sample = _snap_to_silence_valley(full_audio, file_sr, raw_start, back_sec=0.10, forward_sec=0.04)

        if utt.ends_at_turn:
            # Tight anti-overlap end before next speaker jumps in: never bleed forward into next speaker
            end_sample = _snap_to_silence_valley(full_audio, file_sr, raw_end, back_sec=0.08, forward_sec=0.04)
        else:
            end_sample = _snap_to_silence_valley(full_audio, file_sr, raw_end, back_sec=0.04, forward_sec=0.12)

        prev_raw_end = raw_end
        prev_snapped_end = end_sample
        if end_sample <= start_sample:
            continue

        segment = _trim_silence(full_audio[start_sample:end_sample], file_sr, pad_sec=pad_sec)
        dur = round(segment.size / file_sr, 3)
        if dur <= 0.25:
            continue

        rms_db, snr_db = _audio_quality_metrics(segment, file_sr)
        cps = round(len(utt.text) / max(dur, 0.1), 2)

        reasons: list[str] = []
        # Reject isolated backchannel turns (<1.4s) while keeping clean >=1.4s sentences
        effective_min = max(1.4, min(min_sec, 1.5))
        if dur < effective_min:
            reasons.append(f"short ({dur:.1f}s)")
        if dur > max_sec + 1.5:
            reasons.append(f"long ({dur:.1f}s)")
        if cps < min_cps:
            reasons.append(f"low_cps ({cps})")
        if cps > max_cps:
            reasons.append(f"high_cps ({cps})")
        if rms_db < -42.0:
            reasons.append(f"quiet ({rms_db}dB)")
        # Reject clips containing English/Latin words (e.g. OpenAI, LLM) that map to <unk> in Cyrillic tokenizer
        if len(re.findall(r"[A-Za-z]", utt.text)) >= 2:
            reasons.append("non_cyrillic")

        status = "rejected" if reasons else "approved"
        split = "val" if (status == "approved" and rng.random() < val_ratio) else "train"
        clip_id = f"{episode_id}_{idx:05d}"
        wav_path = clips_dir / f"{clip_id}.wav"
        sf.write(str(wav_path), segment, file_sr, subtype="PCM_16")

        clip_records.append(
            {
                "id": clip_id,
                "wav_path": str(wav_path),
                "start_sec": utt.start_sec,
                "end_sec": utt.end_sec,
                "duration_sec": dur,
                "text": utt.text,
                "original_text": utt.text,
                "chars_per_sec": cps,
                "rms_db": rms_db,
                "snr_est_db": snr_db,
                "speaker": "spk_0",
                "split": split,
                "status": status,
                "reject_reason": ", ".join(reasons),
            }
        )

        if idx % 25 == 0:
            emit("slicing", 45 + (45 * idx / total_utts), f"Sliced {idx}/{total_utts} clips...")

    emit("indexing", 95, "Saving clip metadata to SQLite & cleaning temp WAV...")
    db.replace_episode_clips(episode_id, clip_records)
    # Remove large temporary full-episode WAV so 10-20 long podcasts don't waste GBs of disk
    full_wav_path.unlink(missing_ok=True)
    approved = sum(1 for c in clip_records if c["status"] == "approved")
    emit("done", 100, f"Done: {approved}/{len(clip_records)} clips approved.")
    return {
        "episode_id": episode_id,
        "duration_sec": duration_sec,
        "total_clips": len(clip_records),
        "approved_clips": approved,
        "rejected_clips": len(clip_records) - approved,
    }


def export_ljspeech(db: Database) -> dict[str, Any]:
    """Export all approved clips to standard LJSpeech format (train + val + combined)."""
    paths = get_paths()
    out_dir = paths["processed"] / "ljspeech"
    wavs_dir = out_dir / "wavs"
    wavs_dir.mkdir(parents=True, exist_ok=True)

    approved = db.list_clips(status="approved", limit=100_000, offset=0)["items"]
    train_rows: list[tuple[str, str]] = []
    val_rows: list[tuple[str, str]] = []

    for clip in approved:
        src = Path(clip["wav_path"])
        if not src.exists():
            continue
        dst = wavs_dir / f"{clip['id']}.wav"
        if not dst.exists():
            shutil.copy2(src, dst)
        row = (clip["id"], clip["text"])
        if clip["split"] == "val":
            val_rows.append(row)
        else:
            train_rows.append(row)

    def _write_csv(path: Path, rows: list[tuple[str, str]]) -> None:
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f, delimiter="|")
            for cid, txt in rows:
                writer.writerow([cid, txt])

    _write_csv(out_dir / "metadata_train.csv", train_rows)
    _write_csv(out_dir / "metadata_val.csv", val_rows)
    _write_csv(out_dir / "metadata.csv", train_rows + val_rows)

    return {
        "export_dir": str(out_dir),
        "train_clips": len(train_rows),
        "val_clips": len(val_rows),
        "total_clips": len(train_rows) + len(val_rows),
    }


def compute_audio_visuals(wav_path: Path, max_wave_points: int = 360) -> dict[str, Any]:
    """Compute downsampled waveform peaks + log-mel spectrogram matrix for Chrome canvas rendering."""
    audio, sr = sf.read(str(wav_path), dtype="float32")
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    duration = round(audio.size / sr, 3)

    # Waveform min/max envelope
    step = max(1, audio.size // max_wave_points)
    trimmed = audio[: (audio.size // step) * step]
    if trimmed.size > 0:
        blocks = trimmed.reshape(-1, step)
        mins = np.round(blocks.min(axis=1), 4).tolist()
        maxs = np.round(blocks.max(axis=1), 4).tolist()
    else:
        mins, maxs = [], []

    # Compact spectrogram (64 frequency bins x <=160 time frames)
    nperseg = min(512, max(64, audio.size))
    noverlap = nperseg // 2
    _, _, sxx = signal.spectrogram(audio, fs=sr, nperseg=nperseg, noverlap=noverlap)
    log_sxx = np.log10(sxx + 1e-8)
    # Downsample freq to 48 bins and time to max 140 frames
    f_idx = np.linspace(0, log_sxx.shape[0] - 1, min(48, log_sxx.shape[0])).astype(int)
    t_idx = np.linspace(0, log_sxx.shape[1] - 1, min(140, log_sxx.shape[1])).astype(int)
    spec = log_sxx[np.ix_(f_idx, t_idx)]
    s_min, s_max = float(spec.min()), float(spec.max())
    norm = (spec - s_min) / (s_max - s_min + 1e-9)
    spec_u8 = np.clip(np.round(norm * 255), 0, 255).astype(int).tolist()

    return {
        "sample_rate": sr,
        "duration_sec": duration,
        "waveform_min": mins,
        "waveform_max": maxs,
        "spectrogram": spec_u8,
    }
