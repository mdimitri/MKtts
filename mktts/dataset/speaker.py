from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy import signal

from ..db import Database


def _extract_speaker_embedding(wav_path: Path) -> np.ndarray | None:
    """
    Lightweight, offline acoustic voiceprint (log-mel mean/std + pitch/spectral stats).
    Requires zero external tokens or heavy downloads; cleanly separates distinct voices
    (e.g. male/female or host/guest) in podcast interviews.
    """
    if not wav_path.exists():
        return None
    audio, sr = sf.read(str(wav_path), dtype="float32")
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    if audio.size < int(sr * 0.4):
        return None

    # Pre-emphasis
    audio = np.append(audio[0], audio[1:] - 0.97 * audio[:-1])
    nperseg = min(1024, audio.size)
    freqs, _, sxx = signal.spectrogram(audio, fs=sr, nperseg=nperseg, noverlap=nperseg // 2)
    mag = np.sqrt(sxx + 1e-10)
    log_mag = np.log(mag + 1e-6)

    # 24 log-spaced frequency bands (mel-like)
    edges = np.geomspace(80.0, min(7600.0, sr / 2.0 - 50.0), 25)
    bands = []
    for i in range(24):
        mask = (freqs >= edges[i]) & (freqs < edges[i + 1])
        if np.any(mask):
            bands.append(log_mag[mask].mean(axis=0))
        else:
            bands.append(np.zeros(log_mag.shape[1], dtype=np.float32))
    band_mat = np.stack(bands, axis=0)  # [24, T]

    # Voice statistics: mean + std across time, spectral centroid, low/high energy ratio
    feat_mean = band_mat.mean(axis=1)
    feat_std = band_mat.std(axis=1)
    centroid = float(np.sum(freqs[:, None] * mag) / (np.sum(mag) + 1e-9)) / 4000.0
    low_band = float(mag[freqs < 400.0].mean())
    mid_band = float(mag[(freqs >= 400.0) & (freqs < 2500.0)].mean())
    ratio = low_band / (mid_band + 1e-6)

    vec = np.concatenate([feat_mean, feat_std, np.array([centroid, ratio], dtype=np.float32)])
    norm = float(np.linalg.norm(vec) + 1e-9)
    return (vec / norm).astype(np.float32)


def _kmeans_cosine(X: np.ndarray, k: int, iters: int = 25, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    k = max(1, min(k, n))
    # k-means++ initialization
    centroids = [X[rng.integers(0, n)]]
    for _ in range(1, k):
        sims = np.max(X @ np.stack(centroids, axis=0).T, axis=1)
        dists = np.clip(1.0 - sims, 1e-6, None)
        probs = dists / dists.sum()
        centroids.append(X[rng.choice(n, p=probs)])
    C = np.stack(centroids, axis=0)

    labels = np.zeros(n, dtype=np.int32)
    for _ in range(iters):
        sims = X @ C.T
        new_labels = np.argmax(sims, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for j in range(k):
            pts = X[labels == j]
            if len(pts) > 0:
                c = pts.mean(axis=0)
                C[j] = c / (np.linalg.norm(c) + 1e-9)
    return labels


def cluster_speakers(db: Database, n_speakers: int = 2, episode_id: str | None = None) -> dict[str, Any]:
    """Cluster clips by voice acoustics into spk_0 (dominant), spk_1, ..., and update SQLite."""
    clips = db.list_clips(episode_id=episode_id, limit=100_000, offset=0)["items"]
    if len(clips) < n_speakers:
        return {"clustered": 0, "speakers": []}

    valid_ids: list[str] = []
    valid_durs: list[float] = []
    embs: list[np.ndarray] = []
    for c in clips:
        emb = _extract_speaker_embedding(Path(c["wav_path"]))
        if emb is not None:
            valid_ids.append(c["id"])
            valid_durs.append(float(c["duration_sec"]))
            embs.append(emb)

    if len(embs) < n_speakers:
        return {"clustered": 0, "speakers": []}

    X = np.stack(embs, axis=0)
    raw_labels = _kmeans_cosine(X, k=n_speakers)

    # Sort cluster IDs so spk_0 is always the speaker with the most total audio duration
    dur_by_cluster: dict[int, float] = {}
    for lbl, dur in zip(raw_labels, valid_durs):
        dur_by_cluster[int(lbl)] = dur_by_cluster.get(int(lbl), 0.0) + dur
    ordered = sorted(dur_by_cluster.keys(), key=lambda c: dur_by_cluster[c], reverse=True)
    remap = {old: f"spk_{new_idx}" for new_idx, old in enumerate(ordered)}

    with db.connect() as conn:
        conn.executemany(
            "UPDATE clips SET speaker = ? WHERE id = ?",
            [(remap[int(lbl)], cid) for cid, lbl in zip(valid_ids, raw_labels)],
        )

    summary = [
        {
            "speaker": remap[old],
            "duration_sec": round(dur_by_cluster[old], 1),
            "clips": int(np.sum(raw_labels == old)),
        }
        for old in ordered
    ]
    return {"clustered": len(valid_ids), "speakers": summary}


def bulk_filter_speaker(db: Database, keep_speaker: str) -> dict[str, Any]:
    """Approve clips from keep_speaker (unless auto-flagged) and reject all other speakers."""
    with db.connect() as conn:
        cur_rej = conn.execute(
            "UPDATE clips SET status = 'rejected', reject_reason = 'other_speaker' WHERE speaker != ? AND status = 'approved'",
            (keep_speaker,),
        )
        cur_keep = conn.execute(
            "UPDATE clips SET status = 'approved', reject_reason = '' WHERE speaker = ? AND reject_reason = 'other_speaker'",
            (keep_speaker,),
        )
    return {
        "kept_speaker": keep_speaker,
        "rejected_other_clips": cur_rej.rowcount,
        "restored_target_clips": cur_keep.rowcount,
    }


def match_target_voice(
    db: Database,
    reference_clip_id: str,
    threshold: float = 0.92,
) -> dict[str, Any]:
    """
    Scale-safe multi-podcast voice isolation:
    Compare every clip across ALL podcasts against a single reference clip's voiceprint.
    Clips with cosine similarity >= threshold are labeled 'target_voice' (approved if clean);
    all guests/other speakers are labeled 'other_voice' and rejected.
    """
    ref_clip = db.get_clip(reference_clip_id)
    if not ref_clip:
        raise ValueError(f"Reference clip {reference_clip_id} not found")
    ref_emb = _extract_speaker_embedding(Path(ref_clip["wav_path"]))
    if ref_emb is None:
        raise ValueError("Could not extract voiceprint from reference clip")

    clips = db.list_clips(limit=100_000, offset=0)["items"]
    matched = 0
    rejected = 0
    updates: list[tuple[str, str, str, str]] = []

    for c in clips:
        emb = _extract_speaker_embedding(Path(c["wav_path"]))
        if emb is None:
            continue
        sim = float(np.dot(ref_emb, emb))
        if sim >= threshold:
            matched += 1
            # Restore if previously rejected only as other_speaker
            new_status = "approved" if c["reject_reason"] in ("", "other_speaker") else c["status"]
            new_reason = "" if c["reject_reason"] == "other_speaker" else c["reject_reason"]
            updates.append(("target_voice", new_status, new_reason, c["id"]))
        else:
            rejected += 1
            new_status = "rejected"
            new_reason = c["reject_reason"] or "other_speaker"
            updates.append(("other_voice", new_status, new_reason, c["id"]))

    with db.connect() as conn:
        conn.executemany(
            "UPDATE clips SET speaker = ?, status = ?, reject_reason = ? WHERE id = ?",
            updates,
        )

    return {
        "reference_clip_id": reference_clip_id,
        "threshold": threshold,
        "matched_clips": matched,
        "rejected_other_clips": rejected,
    }
