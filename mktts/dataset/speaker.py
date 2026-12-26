from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy import signal

from ..config import get_paths
from ..db import Database

_ECAPA_MODEL: dict[str, Any] = {}


def _load_ecapa_encoder() -> tuple[Any | None, str]:
    """
    Lazy-load pretrained SpeechBrain ECAPA-TDNN (VoxCeleb 192-dim neural speaker encoder)
    on CUDA if available. Zero HuggingFace token required; copies files safely on Windows.
    """
    if "model" in _ECAPA_MODEL:
        return _ECAPA_MODEL["model"], _ECAPA_MODEL["device"]
    try:
        import torch
        from speechbrain.inference.speaker import EncoderClassifier
        from speechbrain.utils.fetching import LocalStrategy

        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        save_dir = get_paths()["root"] / "models" / "ecapa_voxceleb"
        save_dir.mkdir(parents=True, exist_ok=True)
        model = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir=str(save_dir),
            run_opts={"device": device},
            local_strategy=LocalStrategy.COPY,
        )
        _ECAPA_MODEL["model"] = model
        _ECAPA_MODEL["device"] = device
        return model, device
    except Exception:
        _ECAPA_MODEL["model"] = None
        _ECAPA_MODEL["device"] = "cpu"
        return None, "cpu"


def _estimate_pitch_hz(audio: np.ndarray, sr: int) -> float | None:
    """Fast autocorrelation F0 estimate (70–320 Hz) for male/female label tagging."""
    if audio.size < int(sr * 0.25):
        return None
    seg_len = min(audio.size, int(sr * 1.2))
    start = max(0, (audio.size - seg_len) // 2)
    seg = audio[start : start + seg_len]

    frame = int(sr * 0.04)
    hop = int(sr * 0.02)
    min_lag = max(1, int(sr / 320.0))
    max_lag = max(min_lag + 1, int(sr / 70.0))
    if frame <= max_lag:
        return None

    f0s: list[float] = []
    for pos in range(0, seg.size - frame, hop):
        x = seg[pos : pos + frame]
        if float(np.mean(x * x)) < 1e-4:
            continue
        x = x - np.mean(x)
        ac = np.correlate(x, x, mode="full")[frame - 1 :]
        if ac[0] <= 1e-9:
            continue
        ac_norm = ac / ac[0]
        region = ac_norm[min_lag:max_lag]
        if region.size == 0:
            continue
        peak_idx = int(np.argmax(region))
        if region[peak_idx] > 0.38:
            f0s.append(sr / float(min_lag + peak_idx))

    if len(f0s) < 3:
        return None
    return float(np.median(f0s))


def _classical_fallback_embedding(audio: np.ndarray, sr: int, f0_hz: float | None) -> np.ndarray:
    f0_norm = (f0_hz / 250.0) if f0_hz else 0.65
    pe = np.append(audio[0], audio[1:] - 0.97 * audio[:-1])
    nperseg = min(1024, pe.size)
    freqs, _, sxx = signal.spectrogram(pe, fs=sr, nperseg=nperseg, noverlap=nperseg // 2)
    mag = np.sqrt(sxx + 1e-10)
    log_mag = np.log(mag + 1e-6)
    edges = np.geomspace(80.0, min(7600.0, sr / 2.0 - 50.0), 25)
    bands = [
        log_mag[(freqs >= edges[i]) & (freqs < edges[i + 1])].mean(axis=0)
        if np.any((freqs >= edges[i]) & (freqs < edges[i + 1]))
        else np.zeros(log_mag.shape[1], dtype=np.float32)
        for i in range(24)
    ]
    band_mat = np.stack(bands, axis=0)
    vec = np.concatenate(
        [band_mat.mean(axis=1), band_mat.std(axis=1), np.array([f0_norm * 2.5], dtype=np.float32)]
    )
    return (vec / (np.linalg.norm(vec) + 1e-9)).astype(np.float32)


def _extract_speaker_embedding(
    wav_path: Path, clip_id: str | None = None
) -> tuple[np.ndarray | None, bool]:
    """
    Extract L2-normalized 192-dim ECAPA-TDNN neural speaker embedding (cached on disk).
    Returns (embedding, used_neural).
    """
    if not wav_path.exists():
        return None, False
    ecapa, device = _load_ecapa_encoder()
    if ecapa is not None:
        cache_dir = get_paths()["processed"] / "spk_embs_ecapa"
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = cache_dir / f"{clip_id or wav_path.stem}.npy"
        if cache_file.exists():
            try:
                emb = np.load(str(cache_file)).astype(np.float32)
                if emb.ndim == 1 and emb.size == 192:
                    return emb, True
            except Exception:
                pass
        audio, sr = sf.read(str(wav_path), dtype="float32")
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        if audio.size < int(sr * 0.4):
            return None, False
        import torch
        import torchaudio

        wav_t = torch.from_numpy(audio).unsqueeze(0)
        if sr != 16000:
            wav_t = torchaudio.functional.resample(wav_t, orig_freq=sr, new_freq=16000)
        wav_t = wav_t.to(device)
        with torch.no_grad():
            emb_t = ecapa.encode_batch(wav_t).squeeze().float().cpu().numpy()
        emb = (emb_t / (np.linalg.norm(emb_t) + 1e-9)).astype(np.float32)
        np.save(str(cache_file), emb)
        return emb, True

    audio, sr = sf.read(str(wav_path), dtype="float32")
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    if audio.size < int(sr * 0.4):
        return None, False
    f0_hz = _estimate_pitch_hz(audio, sr)
    return _classical_fallback_embedding(audio, sr, f0_hz), False


def _kmeans_cosine(X: np.ndarray, k: int, iters: int = 30, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    k = max(1, min(k, n))
    if k == 1:
        return np.zeros(n, dtype=np.int32)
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


def _cosine_silhouette(X: np.ndarray, labels: np.ndarray) -> float:
    n = X.shape[0]
    uniq = np.unique(labels)
    if uniq.size < 2 or n < 4:
        return -1.0
    if n > 350:
        idx = np.linspace(0, n - 1, 350).astype(int)
        X = X[idx]
        labels = labels[idx]
        n = X.shape[0]
    dist = np.clip(1.0 - (X @ X.T), 0.0, 2.0)
    scores: list[float] = []
    for i in range(n):
        same = labels == labels[i]
        same[i] = False
        a = float(dist[i, same].mean()) if np.any(same) else 0.0
        b = min(float(dist[i, labels == u].mean()) for u in uniq if u != labels[i])
        scores.append((b - a) / max(a, b, 1e-9))
    return float(np.mean(scores))


def _compute_split_half_similarity(wav_path: Path, ecapa: Any, device: str) -> float:
    """
    Detect hidden intra-clip speaker switches / heavy interruptions by comparing ECAPA-TDNN
    embeddings of the first half vs second half of clips >= 4.0s.
    Same speaker: ~0.45-0.85; two different speakers inside one clip: < 0.22.
    """
    audio, sr = sf.read(str(wav_path), dtype="float32")
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    if audio.size < int(sr * 3.8):
        return 1.0
    import torch
    import torchaudio

    wav_t = torch.from_numpy(audio).unsqueeze(0)
    if sr != 16000:
        wav_t = torchaudio.functional.resample(wav_t, orig_freq=sr, new_freq=16000)
    mid = wav_t.shape[1] // 2
    if mid < 16000:  # < 1.0s per half
        return 1.0
    h1 = wav_t[:, :mid].to(device)
    h2 = wav_t[:, mid : 2 * mid].to(device)
    batch = torch.cat([h1, h2], dim=0)  # [2, mid]
    with torch.no_grad():
        embs = ecapa.encode_batch(batch).squeeze(1).float().cpu().numpy()  # [2, 192]
    e1 = embs[0] / (np.linalg.norm(embs[0]) + 1e-9)
    e2 = embs[1] / (np.linalg.norm(embs[1]) + 1e-9)
    return float(np.dot(e1, e2))


def auto_discover_speakers(
    db: Database,
    max_speakers_per_episode: int = 3,
    cross_episode_merge_threshold: float | None = None,
    progress_cb: Any = None,
    filter_crosstalk: bool = True,
) -> dict[str, Any]:
    """
    Production-grade, zero-manual-input 2-stage speaker discovery using SpeechBrain ECAPA-TDNN
    192-dim neural speaker embeddings (CUDA):
      1. Per-episode automatic speaker count selection (K in 1..max_speakers_per_episode)
         via cosine silhouette score (separates even same-gender host & guests cleanly).
      2. Cross-podcast agglomerative linking with must-not-link same-episode constraint:
         automatically links a recurring host across 5-20+ podcasts even across mic/EQ changes,
         while keeping distinct guests unique.
      3. Labels voices with pitch-estimated gender tag: spk_01_F, spk_02_M, ...
    """
    import time as _time

    episodes = db.list_episodes()
    local_clusters: list[dict[str, Any]] = []
    used_neural = False

    # Pre-count total clips for exact done/remaining progress & ETA
    ep_clips_map: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []
    total_clips_all = 0
    for ep in episodes:
        cl = db.list_clips(episode_id=ep["id"], limit=100_000, offset=0)["items"]
        if cl:
            ep_clips_map.append((ep, cl))
            total_clips_all += len(cl)

    done_clips = 0
    t_start = _time.time()

    def _emit_prog(stage: str, pct: float, detail: str, done: int, total: int, eta: float | None = None) -> None:
        if progress_cb:
            progress_cb(
                {
                    "task": "Speaker Discovery (ECAPA-TDNN)",
                    "stage": stage,
                    "pct": round(min(100.0, max(0.0, pct)), 1),
                    "done": done,
                    "total": total,
                    "remaining": max(0, total - done),
                    "elapsed_sec": round(_time.time() - t_start, 1),
                    "eta_sec": round(eta, 1) if eta is not None else None,
                    "detail": detail,
                }
            )

    _emit_prog("loading", 1.0, f"Loading ECAPA-TDNN for {total_clips_all} clips across {len(ep_clips_map)} episode(s)...", 0, total_clips_all)

    # Load cached split-half similarity map so re-runs stay instant
    cache_dir = get_paths()["processed"] / "spk_embs_ecapa"
    cache_dir.mkdir(parents=True, exist_ok=True)
    halves_cache_path = cache_dir / "_halves_sim.json"
    halves_cache: dict[str, float] = {}
    if halves_cache_path.exists():
        try:
            halves_cache = json.loads(halves_cache_path.read_text(encoding="utf-8"))
        except Exception:
            halves_cache = {}
    halves_dirty = False
    clip_emb_map: dict[str, np.ndarray] = {}
    clip_status_map: dict[str, tuple[str, str]] = {}
    ecapa_model, ecapa_dev = _load_ecapa_encoder()

    for ep_idx, (ep, clips) in enumerate(ep_clips_map, start=1):
        ep_id = ep["id"]

        valid_ids: list[str] = []
        valid_wavs: list[str] = []
        valid_durs: list[float] = []
        embs: list[np.ndarray] = []

        for c in clips:
            emb, is_neural = _extract_speaker_embedding(Path(c["wav_path"]), clip_id=c["id"])
            done_clips += 1
            clip_status_map[c["id"]] = (c.get("status", "approved"), c.get("reject_reason", ""))
            if emb is not None:
                used_neural = used_neural or is_neural
                valid_ids.append(c["id"])
                valid_wavs.append(c["wav_path"])
                valid_durs.append(float(c["duration_sec"]))
                embs.append(emb)
                clip_emb_map[c["id"]] = emb
                # Compute split-half consistency for clips >= 4.0s to catch hidden crosstalk
                if filter_crosstalk and ecapa_model is not None and float(c["duration_sec"]) >= 4.0:
                    if c["id"] not in halves_cache:
                        try:
                            halves_cache[c["id"]] = round(
                                _compute_split_half_similarity(Path(c["wav_path"]), ecapa_model, ecapa_dev), 3
                            )
                            halves_dirty = True
                        except Exception:
                            halves_cache[c["id"]] = 1.0
            if done_clips % 25 == 0 or done_clips == total_clips_all:
                elapsed = max(0.05, _time.time() - t_start)
                rate = done_clips / elapsed
                rem = max(0, total_clips_all - done_clips)
                eta = rem / max(rate, 1e-3)
                pct = 2.0 + 88.0 * (done_clips / max(1, total_clips_all))
                _emit_prog(
                    "embedding",
                    pct,
                    f"Episode {ep_idx}/{len(ep_clips_map)} · Analyzed {done_clips}/{total_clips_all} clips ({rem} left)",
                    done_clips,
                    total_clips_all,
                    eta,
                )

        if halves_dirty:
            try:
                halves_cache_path.write_text(json.dumps(halves_cache), encoding="utf-8")
                halves_dirty = False
            except Exception:
                pass

        if not embs:
            continue

        X = np.stack(embs, axis=0)
        best_k = 1
        best_labels = np.zeros(len(embs), dtype=np.int32)
        best_sil = 0.20 if used_neural else 0.14

        if len(embs) >= 12:
            for k in range(2, min(max_speakers_per_episode, len(embs) // 6) + 1):
                lbls = _kmeans_cosine(X, k=k)
                counts = [int(np.sum(lbls == j)) for j in range(k)]
                if min(counts) < max(4, int(0.05 * len(embs))):
                    continue
                sil = _cosine_silhouette(X, lbls)
                if sil > best_sil:
                    best_sil = sil
                    best_k = k
                    best_labels = lbls

        for j in range(best_k):
            idxs = np.where(best_labels == j)[0]
            if idxs.size == 0:
                continue
            centroid = X[idxs].mean(axis=0)
            centroid = centroid / (np.linalg.norm(centroid) + 1e-9)
            sample_idxs = idxs[np.linspace(0, idxs.size - 1, min(16, idxs.size)).astype(int)]
            f0_vals: list[float] = []
            for si in sample_idxs:
                a, s_rate = sf.read(valid_wavs[si], dtype="float32")
                if a.ndim > 1:
                    a = np.mean(a, axis=1)
                f0 = _estimate_pitch_hz(a, s_rate)
                if f0 is not None:
                    f0_vals.append(f0)
            med_f0 = float(np.median(f0_vals)) if f0_vals else None
            local_clusters.append(
                {
                    "episode_id": ep_id,
                    "local_id": j,
                    "centroid": centroid,
                    "clip_ids": [valid_ids[i] for i in idxs],
                    "duration_sec": sum(valid_durs[i] for i in idxs),
                    "median_f0": med_f0,
                }
            )

    if not local_clusters:
        return {
            "engine": "ecapa-tdnn" if used_neural else "acoustic-fallback",
            "episodes_scanned": len(episodes),
            "global_speakers": [],
            "total_clips_labeled": 0,
        }

    # VoxCeleb ECAPA-TDNN same-speaker cosine sim is typically 0.55–0.85; different speakers < 0.30
    merge_thr = (
        cross_episode_merge_threshold
        if cross_episode_merge_threshold is not None
        else (0.50 if used_neural else 0.965)
    )

    groups: list[dict[str, Any]] = [
        {"members": [lc], "episodes": {lc["episode_id"]}, "centroid": lc["centroid"].copy()}
        for lc in local_clusters
    ]

    while len(groups) > 1:
        best_pair: tuple[int, int] | None = None
        best_sim = merge_thr
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                if groups[i]["episodes"] & groups[j]["episodes"]:
                    continue
                sim = float(np.dot(groups[i]["centroid"], groups[j]["centroid"]))
                if sim >= best_sim:
                    best_sim = sim
                    best_pair = (i, j)
        if best_pair is None:
            break
        i, j = best_pair
        merged_members = groups[i]["members"] + groups[j]["members"]
        total_w = sum(m["duration_sec"] for m in merged_members) + 1e-9
        new_c = sum(m["centroid"] * m["duration_sec"] for m in merged_members) / total_w
        new_c = new_c / (np.linalg.norm(new_c) + 1e-9)
        groups[i] = {
            "members": merged_members,
            "episodes": groups[i]["episodes"] | groups[j]["episodes"],
            "centroid": new_c,
        }
        groups.pop(j)

    groups.sort(key=lambda g: sum(m["duration_sec"] for m in g["members"]), reverse=True)
    updates: list[tuple[str, str, str, str]] = []
    summary: list[dict[str, Any]] = []
    crosstalk_rejected = 0

    for rank, g in enumerate(groups, start=1):
        f0s = [m["median_f0"] for m in g["members"] if m["median_f0"] is not None]
        med_f0 = round(float(np.median(f0s)), 1) if f0s else None
        gender_tag = "F" if (med_f0 is not None and med_f0 >= 165.0) else ("M" if med_f0 is not None else "U")
        label = f"spk_{rank:02d}_{gender_tag}"
        clip_ids = [cid for m in g["members"] for cid in m["clip_ids"]]
        dur_sec = round(sum(m["duration_sec"] for m in g["members"]), 1)
        g_centroid = g["centroid"]

        clean_count = 0
        for cid in clip_ids:
            cur_status, cur_reason = clip_status_map.get(cid, ("approved", ""))
            new_status, new_reason = cur_status, cur_reason

            if filter_crosstalk and used_neural:
                half_sim = halves_cache.get(cid, 1.0)
                emb = clip_emb_map.get(cid)
                cent_sim = float(np.dot(emb, g_centroid)) if emb is not None else 1.0

                if half_sim < 0.22:
                    if cur_status == "approved":
                        new_status = "rejected"
                        new_reason = f"crosstalk_split ({half_sim:.2f})"
                        crosstalk_rejected += 1
                elif cent_sim < 0.30:
                    if cur_status == "approved":
                        new_status = "rejected"
                        new_reason = f"crosstalk_mixed ({cent_sim:.2f})"
                        crosstalk_rejected += 1
                elif cur_reason.startswith("crosstalk_"):
                    new_status = "approved"
                    new_reason = ""

            if new_status == "approved":
                clean_count += 1
            updates.append((label, new_status, new_reason, cid))

        summary.append(
            {
                "speaker": label,
                "gender_est": gender_tag,
                "median_f0_hz": med_f0,
                "episodes_count": len(g["episodes"]),
                "clips": clean_count,
                "duration_sec": dur_sec,
            }
        )

    with db.connect() as conn:
        conn.executemany("UPDATE clips SET speaker = ?, status = ?, reject_reason = ? WHERE id = ?", updates)

    _emit_prog(
        "done",
        100.0,
        f"Done! {len(summary)} speaker(s) linked · {crosstalk_rejected} crosstalk/mixed clip(s) filtered out.",
        total_clips_all,
        total_clips_all,
        0.0,
    )

    return {
        "engine": "ecapa-tdnn" if used_neural else "acoustic-fallback",
        "episodes_scanned": len(episodes),
        "global_speakers": summary,
        "total_clips_labeled": len(updates),
        "crosstalk_rejected": crosstalk_rejected,
    }


def cluster_speakers(db: Database, n_speakers: int = 2, episode_id: str | None = None) -> dict[str, Any]:
    clips = db.list_clips(episode_id=episode_id, limit=100_000, offset=0)["items"]
    if len(clips) < n_speakers:
        return {"clustered": 0, "speakers": []}

    valid_ids: list[str] = []
    valid_durs: list[float] = []
    embs: list[np.ndarray] = []
    for c in clips:
        emb, _ = _extract_speaker_embedding(Path(c["wav_path"]), clip_id=c["id"])
        if emb is not None:
            valid_ids.append(c["id"])
            valid_durs.append(float(c["duration_sec"]))
            embs.append(emb)

    if len(embs) < n_speakers:
        return {"clustered": 0, "speakers": []}

    X = np.stack(embs, axis=0)
    raw_labels = _kmeans_cosine(X, k=n_speakers)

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
    threshold: float | None = None,
) -> dict[str, Any]:
    ref_clip = db.get_clip(reference_clip_id)
    if not ref_clip:
        raise ValueError(f"Reference clip {reference_clip_id} not found")
    ref_emb, is_neural = _extract_speaker_embedding(Path(ref_clip["wav_path"]), clip_id=ref_clip["id"])
    if ref_emb is None:
        raise ValueError("Could not extract voiceprint from reference clip")
    thr = threshold if threshold is not None else (0.45 if is_neural else 0.92)

    clips = db.list_clips(limit=100_000, offset=0)["items"]
    matched = 0
    rejected = 0
    updates: list[tuple[str, str, str, str]] = []

    for c in clips:
        emb, _ = _extract_speaker_embedding(Path(c["wav_path"]), clip_id=c["id"])
        if emb is None:
            continue
        sim = float(np.dot(ref_emb, emb))
        if sim >= thr:
            matched += 1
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
        "engine": "ecapa-tdnn" if is_neural else "acoustic-fallback",
        "reference_clip_id": reference_clip_id,
        "threshold": thr,
        "matched_clips": matched,
        "rejected_other_clips": rejected,
    }
