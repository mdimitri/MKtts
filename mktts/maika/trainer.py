from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
import json
import math
import os
import random
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from ..config import get_paths
from ..db import Database
from ..parametric.mk_linguistics import LING_DIM, extract_mk_linguistic_features
from ..training.native_engine import MacedonianTokenizer, extract_vocos_mel, load_vocos
from .model import (
    MKMaikaV2,
    MelPatchDiscriminator,
    export_maika_onnx,
    extract_prosody_f0_energy,
    synthesize_maika_cpu,
)


def _extract_prosody_worker(args: tuple[str, str, str, int]) -> tuple[str, bool]:
    clip_id, wav_path_s, cache_path_s, mel_frames = args
    cache_p = Path(cache_path_s)
    if cache_p.exists():
        return clip_id, True
    try:
        log_f0, vuv, eng = extract_prosody_f0_energy(Path(wav_path_s), target_mel_frames=mel_frames)
        np.savez_compressed(
            str(cache_p),
            f0=log_f0.astype(np.float16),
            vuv=vuv.astype(np.uint8),
            eng=eng.astype(np.float16),
        )
        return clip_id, True
    except Exception:
        return clip_id, False


class MaikaV2Manager:
    """
    Trains & runs MAIKA v2-style single-pass CPU Neural TTS (FastSpeech2 + Pitch/Intonation/Energy + Vocos 24 kHz).
    - Multi-speaker + norm-matched Generic Male / Generic Female / Random NPC voices.
    - Saves _best, _epNNN, and _final fp16 checkpoints (~17 MB each).
    - Synthesizes 100% on CPU (0 MB GPU VRAM) + 1-click ONNX export.
    """

    def __init__(self, db: Database, broadcast_cb: Callable[[dict[str, Any]], None] | None = None) -> None:
        self.db = db
        self.broadcast_cb = broadcast_cb
        self._lock = threading.RLock()
        self._active_name: str | None = None
        self._stop_event = threading.Event()
        self._logs: list[str] = []
        self._history: list[dict[str, Any]] = []
        self._status: dict[str, Any] = {"active": False, "run_name": None, "epoch": 0, "max_epochs": 0}

    def _emit(self, payload: dict[str, Any]) -> None:
        if self.broadcast_cb:
            try:
                self.broadcast_cb(payload)
            except Exception:
                pass

    def _log(self, msg: str) -> None:
        entry = f"[{time.strftime('%H:%M:%S')}] {msg}"
        self._logs.append(entry)
        if len(self._logs) > 250:
            del self._logs[:-250]
        self._emit({"type": "maika_log", "line": entry})

    def models_dir(self) -> Path:
        d = get_paths()["runs"] / "maika_v2_models"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _speaker_counts(self) -> dict[str, int]:
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT COALESCE(speaker, 'spk_0') AS spk, COUNT(*) AS c "
                "FROM clips WHERE status='approved' GROUP BY spk ORDER BY c DESC"
            ).fetchall()
        return {str(r["spk"]): int(r["c"]) for r in rows}

    def get_summary(self) -> dict[str, Any]:
        with self.db.connect() as conn:
            all_row = conn.execute(
                "SELECT COUNT(*) AS c, COALESCE(SUM(duration_sec), 0) AS s FROM clips WHERE status='approved'"
            ).fetchone()
            m_row = conn.execute(
                "SELECT COUNT(*) AS c, COALESCE(SUM(duration_sec), 0) AS s FROM clips WHERE status='approved' AND speaker LIKE '%_M'"
            ).fetchone()
            f_row = conn.execute(
                "SELECT COUNT(*) AS c, COALESCE(SUM(duration_sec), 0) AS s FROM clips WHERE status='approved' AND speaker LIKE '%_F'"
            ).fetchone()

        spk_counts = self._speaker_counts()
        models: list[dict[str, Any]] = []
        for p in sorted(self.models_dir().glob("*.maika.pt"), key=lambda x: x.stat().st_mtime, reverse=True):
            meta_p = p.with_suffix(".json")
            meta: dict[str, Any] = {}
            if meta_p.exists():
                try:
                    meta = json.loads(meta_p.read_text(encoding="utf-8"))
                except Exception:
                    pass
            onnx_p = p.with_suffix(".onnx")
            models.append(
                {
                    "id": p.stem.replace(".maika", ""),
                    "filename": p.name,
                    "path": str(p),
                    "size_mb": round(p.stat().st_size / (1024**2), 2),
                    "updated_at": p.stat().st_mtime,
                    "onnx_filename": onnx_p.name if onnx_p.exists() else None,
                    **meta,
                }
            )

        hw = {"cpu_cores": int(os.cpu_count() or 4), "vram_gb": 0.0, "gpu_name": "CPU", "recommended_batch_size": 24}
        if torch.cuda.is_available():
            try:
                props = torch.cuda.get_device_properties(0)
                vram_gb = round(props.total_memory / (1024**3), 1)
                hw["vram_gb"] = vram_gb
                hw["gpu_name"] = props.name
                hw["recommended_batch_size"] = 32 if vram_gb >= 12.0 else 24
            except Exception:
                pass

        return {
            "hardware": hw,
            "dataset": {
                "clips": int(all_row["c"]),
                "duration_sec": round(float(all_row["s"]), 1),
                "male_clips": int(m_row["c"]),
                "male_sec": round(float(m_row["s"]), 1),
                "female_clips": int(f_row["c"]),
                "female_sec": round(float(f_row["s"]), 1),
                "num_speakers": len(spk_counts),
                "speakers": [{"speaker": k, "count": v} for k, v in spk_counts.items()],
            },
            "models": models,
            "status": self._status,
            "history": self._history[-160:],
            "logs": self._logs[-100:],
        }

    def get_model_speakers(self, model_id: str) -> dict[str, Any]:
        ckpt_path = self.models_dir() / f"{model_id}.maika.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"MAIKA v2 checkpoint '{model_id}' not found")
        meta_p = ckpt_path.with_suffix(".json")
        spk_names: list[str] = []
        if meta_p.exists():
            try:
                meta = json.loads(meta_p.read_text(encoding="utf-8"))
                spk_names = list(meta.get("speakers") or [])
            except Exception:
                pass
        if not spk_names:
            payload = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
            spk_names = list((payload.get("speaker_to_id") or {"spk_0": 0}).keys())

        counts = self._speaker_counts()
        items = [{"speaker": s, "count": counts.get(s, 0), "_i": i} for i, s in enumerate(spk_names)]
        items.sort(key=lambda x: (-x["count"], x["_i"]))

        cleaned: list[dict[str, Any]] = []
        m_cnt = sum(1 for s in spk_names if s.endswith("_M"))
        f_cnt = sum(1 for s in spk_names if s.endswith("_F"))
        if m_cnt >= 2:
            cleaned.append({"speaker": "__GENERIC_M__", "label": f"★ Generic Male (avg of {m_cnt} voices)"})
            cleaned.append({"speaker": "__RANDOM_M__", "label": f"🎲 Random Male NPC (blend of {m_cnt})"})
        if f_cnt >= 2:
            cleaned.append({"speaker": "__GENERIC_F__", "label": f"★ Generic Female (avg of {f_cnt} voices)"})
            cleaned.append({"speaker": "__RANDOM_F__", "label": f"🎲 Random Female NPC (blend of {f_cnt})"})
        for x in items:
            cleaned.append({"speaker": x["speaker"], "count": x["count"]})
        return {"speakers": cleaned}

    def start_training(
        self,
        run_name: str | None = None,
        max_epochs: int = 200,
        batch_size: int = 32,
        learning_rate: float = 0.0005,
        max_clips: int = 12000,
        save_every_epochs: int = 20,
        speaker_filter: str = "all",
    ) -> dict[str, Any]:
        clean_name = (run_name or f"maika_v2_{time.strftime('%Y%m%d_%H%M%S')}").strip()
        clean_name = "".join(c if (c.isalnum() or c in "-_") else "_" for c in clean_name) or "maika_v2"
        with self._lock:
            if self._active_name is not None:
                raise RuntimeError(f"MAIKA v2 training '{self._active_name}' is already running.")
            self._active_name = clean_name
            self._stop_event.clear()
            self._history = []
            self._logs = []
            self._status = {"active": True, "run_name": clean_name, "epoch": 0, "max_epochs": max_epochs}

        t = threading.Thread(
            target=self._worker,
            args=(clean_name, max_epochs, batch_size, learning_rate, max_clips, save_every_epochs, speaker_filter),
            daemon=True,
            name=f"mktts-maika-{clean_name}",
        )
        t.start()
        return {"started": True, "run_name": clean_name}

    def stop_training(self) -> dict[str, Any]:
        self._stop_event.set()
        self._log("Stop requested — finishing current batch and saving checkpoint...")
        return {"stopping": True}

    def _worker(
        self,
        run_name: str,
        max_epochs: int,
        batch_size: int,
        learning_rate: float,
        max_clips: int,
        save_every_epochs: int,
        speaker_filter: str,
    ) -> None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = True
            try:
                torch.set_float32_matmul_precision("high")
            except Exception:
                pass
        paths = get_paths()
        try:
            with self.db.connect() as conn:
                if speaker_filter == "male":
                    rows = conn.execute(
                        "SELECT * FROM clips WHERE status='approved' AND speaker LIKE '%_M' ORDER BY duration_sec DESC LIMIT ?",
                        (int(max_clips),),
                    ).fetchall()
                elif speaker_filter == "female":
                    rows = conn.execute(
                        "SELECT * FROM clips WHERE status='approved' AND speaker LIKE '%_F' ORDER BY duration_sec DESC LIMIT ?",
                        (int(max_clips),),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        "SELECT * FROM clips WHERE status='approved' ORDER BY duration_sec DESC LIMIT ?",
                        (int(max_clips),),
                    ).fetchall()

            clips = [dict(r) for r in rows if Path(r["wav_path"]).exists()]
            if len(clips) < 10:
                raise RuntimeError(
                    f"Only {len(clips)} approved clips found (filter={speaker_filter}). "
                    "Process podcasts in Podcasts & Stats first."
                )

            # Build speaker map sorted by clip count
            spk_counts: dict[str, int] = {}
            for c in clips:
                s = str(c.get("speaker") or "spk_0")
                spk_counts[s] = spk_counts.get(s, 0) + 1
            sorted_spks = sorted(spk_counts.keys(), key=lambda s: -spk_counts[s])
            speaker_to_id = {s: i for i, s in enumerate(sorted_spks)}

            self._log(
                f"Starting MAIKA v2 (FastSpeech2 + Pitch/Intonation + Vocos 24kHz) | "
                f"{len(clips)} clips | {len(speaker_to_id)} speaker(s) | filter={speaker_filter} | device={device.upper()}"
            )

            # 1. Load/cache Vocos 24 kHz mels (reuses MKFlowTTS cache in processed/mels_vocos24k!)
            mel_cache_dir = paths["processed"] / "mels_vocos24k"
            mel_cache_dir.mkdir(parents=True, exist_ok=True)
            prosody_cache_dir = paths["processed"] / "maika_prosody"
            prosody_cache_dir.mkdir(parents=True, exist_ok=True)

            n_workers = min(30, max(2, (os.cpu_count() or 4) - 2))
            vocos = None
            missing_mels = [c for c in clips if not (mel_cache_dir / f"{c['id']}.pt").exists()]
            self._log(
                f"Vocos 24 kHz mels: {len(clips) - len(missing_mels)} cached, {len(missing_mels)} to extract "
                f"(CPU workers={n_workers})..."
            )
            if missing_mels:
                import soundfile as sf
                import torchaudio

                vocos = load_vocos(device)
                t_m = time.time()

                def _load_wav_24k(clip_obj: dict[str, Any]) -> tuple[str, torch.Tensor | None]:
                    try:
                        audio, sr = sf.read(str(clip_obj["wav_path"]), dtype="float32")
                        if audio.ndim > 1:
                            audio = np.mean(audio, axis=1)
                        w = torch.from_numpy(audio).unsqueeze(0)
                        if sr != 24000:
                            w = torchaudio.functional.resample(w, orig_freq=sr, new_freq=24000)
                        return clip_obj["id"], w
                    except Exception:
                        return clip_obj["id"], None

                done_m = 0
                tot_m = len(missing_mels)
                with ThreadPoolExecutor(max_workers=min(16, n_workers)) as io_pool:
                    for cid, wav_24k in io_pool.map(_load_wav_24k, missing_mels):
                        if self._stop_event.is_set():
                            break
                        if wav_24k is not None:
                            with torch.inference_mode():
                                mel = vocos.feature_extractor(wav_24k.to(device, non_blocking=True)).squeeze(0).cpu()
                            torch.save(mel, mel_cache_dir / f"{cid}.pt")
                        done_m += 1
                        if done_m % 25 == 0 or done_m == tot_m:
                            el = max(0.05, time.time() - t_m)
                            rem = tot_m - done_m
                            eta = rem / max(done_m / el, 1e-3)
                            self._emit(
                                {
                                    "type": "job_progress",
                                    "task": f"MAIKA v2 Mel Cache ({run_name})",
                                    "stage": "maika_mel",
                                    "pct": round(100.0 * done_m / tot_m, 1),
                                    "epoch_pct": round(100.0 * done_m / tot_m, 1),
                                    "done": done_m,
                                    "total": tot_m,
                                    "remaining": rem,
                                    "elapsed_sec": round(el, 1),
                                    "eta_sec": round(eta, 1),
                                    "detail": f"Vocos mels: {done_m}/{tot_m} extracted ({rem} left)",
                                }
                            )

            # 2. Parallel load mels into RAM (fp16) + strict TTS data hygiene guard
            tokenizer = MacedonianTokenizer()
            filtered_counts = {"unk": 0, "ratio": 0, "mas": 0, "nan": 0, "low_voiced": 0}

            def _load_mel_and_text(c: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None, tuple[str, str, str, int] | None]:
                mel_p = mel_cache_dir / f"{c['id']}.pt"
                if not mel_p.exists():
                    return None, None, None
                try:
                    mel = torch.load(mel_p, map_location="cpu", weights_only=True)
                except Exception:
                    return None, None, None
                if not torch.isfinite(mel).all():
                    return None, "nan", None
                toks, ling = extract_mk_linguistic_features(c["text"], tokenizer)
                if tokenizer.UNK_ID in toks:
                    return None, "unk", None
                if len(toks) < 3 or mel.shape[1] < len(toks):
                    return None, "mas", None
                ratio = float(mel.shape[1]) / float(len(toks))
                if ratio < 2.2 or ratio > 20.0:
                    return None, "ratio", None
                p_path = prosody_cache_dir / f"{c['id']}.npz"
                p_job = None if p_path.exists() else (c["id"], str(c["wav_path"]), str(p_path), int(mel.shape[1]))
                rec = {
                    "id": c["id"],
                    "split": c.get("split") or "train",
                    "toks": toks,
                    "ling": torch.from_numpy(ling).half(),
                    "mel": mel.half().contiguous(),
                    "spk_id": speaker_to_id.get(str(c.get("speaker") or "spk_0"), 0),
                    "p_path": p_path,
                }
                return rec, None, p_job

            raw_records: list[dict[str, Any]] = []
            prosody_jobs: list[tuple[str, str, str, int]] = []
            with ThreadPoolExecutor(max_workers=n_workers) as load_pool:
                for rec, reason, p_job in load_pool.map(_load_mel_and_text, clips):
                    if self._stop_event.is_set():
                        break
                    if reason:
                        filtered_counts[reason] = filtered_counts.get(reason, 0) + 1
                    elif rec is not None:
                        raw_records.append(rec)
                        if p_job is not None:
                            prosody_jobs.append(p_job)

            # 3. Parallel CPU extraction of log-F0 + VUV + Energy across up to 30 CPU cores
            self._log(
                f"Prosody (F0 + Energy): {len(raw_records) - len(prosody_jobs)} cached, "
                f"extracting {len(prosody_jobs)} across {n_workers} CPU cores..."
            )
            if prosody_jobs and not self._stop_event.is_set():
                t_p = time.time()
                done_p = 0
                tot_p = len(prosody_jobs)
                with ThreadPoolExecutor(max_workers=n_workers) as pool:
                    futs = [pool.submit(_extract_prosody_worker, a) for a in prosody_jobs]
                    for fut in as_completed(futs):
                        if self._stop_event.is_set():
                            pool.shutdown(wait=False, cancel_futures=True)
                            break
                        fut.result()
                        done_p += 1
                        if done_p % 30 == 0 or done_p == tot_p:
                            el = max(0.05, time.time() - t_p)
                            rem = tot_p - done_p
                            eta = rem / max(done_p / el, 1e-3)
                            self._emit(
                                {
                                    "type": "job_progress",
                                    "task": f"MAIKA v2 Prosody ({n_workers} cores · {run_name})",
                                    "stage": "maika_prosody",
                                    "pct": round(100.0 * done_p / tot_p, 1),
                                    "epoch_pct": round(100.0 * done_p / tot_p, 1),
                                    "done": done_p,
                                    "total": tot_p,
                                    "remaining": rem,
                                    "elapsed_sec": round(el, 1),
                                    "eta_sec": round(eta, 1),
                                    "detail": f"F0 + Energy ({n_workers} cores): {done_p}/{tot_p} ({rem} left)",
                                }
                            )

            # Parallel attach prosody arrays in RAM + strict voiced/finite hygiene guard
            def _attach_prosody(rec: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
                p_path: Path = rec["p_path"]
                if not p_path.exists():
                    return None, None
                try:
                    z = np.load(str(p_path))
                    f0 = z["f0"].astype(np.float16)
                    vuv = z["vuv"].astype(np.uint8)
                    eng = z["eng"].astype(np.float16)
                except Exception:
                    return None, None
                if not (np.isfinite(f0).all() and np.isfinite(eng).all()):
                    return None, "nan"
                if float(vuv.mean()) < 0.18:
                    return None, "low_voiced"
                T_m = rec["mel"].shape[1]
                if len(f0) != T_m:
                    x_o = np.linspace(0.0, 1.0, len(f0))
                    x_n = np.linspace(0.0, 1.0, T_m)
                    f0 = np.interp(x_n, x_o, f0.astype(np.float32)).astype(np.float16)
                    vuv = (np.interp(x_n, x_o, vuv.astype(np.float32)) > 0.5).astype(np.uint8)
                    eng = np.interp(x_n, x_o, eng.astype(np.float32)).astype(np.float16)
                rec["f0"] = f0
                rec["vuv"] = vuv
                rec["eng"] = eng
                del rec["p_path"]
                return rec, None

            train_items: list[dict[str, Any]] = []
            val_items: list[dict[str, Any]] = []
            with ThreadPoolExecutor(max_workers=n_workers) as attach_pool:
                for rec, reason in attach_pool.map(_attach_prosody, raw_records):
                    if self._stop_event.is_set():
                        break
                    if reason:
                        filtered_counts[reason] = filtered_counts.get(reason, 0) + 1
                    elif rec is not None:
                        if rec["split"] == "val":
                            val_items.append(rec)
                        else:
                            train_items.append(rec)

            if any(filtered_counts.values()):
                self._log(
                    f"Hygiene filter skipped {sum(filtered_counts.values())} outlier clip(s): "
                    f"unk/latin={filtered_counts['unk']}, bad_ratio={filtered_counts['ratio']}, "
                    f"low_voiced={filtered_counts['low_voiced']}, mas={filtered_counts['mas']}, nan={filtered_counts['nan']}"
                )

            if len(train_items) < 8:
                raise RuntimeError(f"Not enough valid clips ({len(train_items)}) after feature preparation.")
            if len(val_items) < 4:
                random.Random(42).shuffle(train_items)
                n_val = max(4, int(len(train_items) * 0.05))
                val_items = train_items[:n_val]
                train_items = train_items[n_val:]

            # 4. Compute exact per-bin Vocos mel stats + F0 & Energy stats
            sample_n = train_items[: min(1500, len(train_items))]
            mel_sum = torch.zeros(100, dtype=torch.float64)
            mel_sq = torch.zeros(100, dtype=torch.float64)
            mel_frames = 0
            f0_vals: list[np.ndarray] = []
            eng_vals: list[np.ndarray] = []
            for r in sample_n:
                mf = r["mel"].double()
                mel_sum += mf.sum(dim=1)
                mel_sq += (mf * mf).sum(dim=1)
                mel_frames += mf.shape[1]
                v_mask = r["vuv"] > 0
                if v_mask.any():
                    f0_vals.append(r["f0"][v_mask].astype(np.float32))
                eng_vals.append(r["eng"].astype(np.float32))

            m_mean = (mel_sum / max(1, mel_frames)).float()
            m_std = torch.sqrt((mel_sq / max(1, mel_frames) - m_mean.double() ** 2).clamp(min=0.05)).float()
            all_f0 = np.concatenate(f0_vals) if f0_vals else np.array([5.05], dtype=np.float32)
            all_eng = np.concatenate(eng_vals) if eng_vals else np.array([-3.0], dtype=np.float32)
            f0_mean = float(np.mean(all_f0))
            f0_std = max(0.05, float(np.std(all_f0)))
            eng_mean = float(np.mean(all_eng))
            eng_std = max(0.05, float(np.std(all_eng)))

            model = MKMaikaV2(
                vocab_size=tokenizer.vocab_size,
                n_mels=100,
                d_model=256,
                num_speakers=len(speaker_to_id),
                n_enc_layers=4,
                n_dec_layers=6,
                nhead=4,
            ).to(device)
            model.set_norm_stats(m_mean, m_std, f0_mean, f0_std, eng_mean, eng_std)

            disc = MelPatchDiscriminator().to(device)
            ema_model = copy.deepcopy(model).eval()
            for p in ema_model.parameters():
                p.requires_grad_(False)

            n_params = sum(p.numel() for p in model.parameters()) / 1e6
            gan_start_ep = min(5, max(1, max_epochs // 10))
            self._log(
                f"MKMaikaV2 + PatchGAN ready: {n_params:.2f}M params (~{n_params*2:.1f} MB fp16) | "
                f"train={len(train_items)} | val={len(val_items)} | "
                f"F0 mean={math.exp(f0_mean):.1f} Hz | BS={batch_size} | LR={learning_rate} | GAN starts ep {gan_start_ep + 1}"
            )

            try:
                optimizer = torch.optim.AdamW(
                    model.parameters(), lr=learning_rate, betas=(0.9, 0.98), weight_decay=1e-2, fused=(device == "cuda")
                )
                opt_d = torch.optim.AdamW(
                    disc.parameters(), lr=2e-4, betas=(0.8, 0.99), weight_decay=1e-4, fused=(device == "cuda")
                )
            except Exception:
                optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, betas=(0.9, 0.98), weight_decay=1e-2)
                opt_d = torch.optim.AdamW(disc.parameters(), lr=2e-4, betas=(0.8, 0.99), weight_decay=1e-4)
            total_steps = max(1, max_epochs * math.ceil(len(train_items) / batch_size))
            warmup_steps = min(max(10, 2 * math.ceil(len(train_items) / batch_size)), total_steps // 5)

            def lr_lambda(st: int) -> float:
                if st < warmup_steps:
                    return float(st + 1) / float(max(1, warmup_steps))
                prog = float(st - warmup_steps) / float(max(1, total_steps - warmup_steps))
                return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
            use_amp = device == "cuda"
            amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

            def collate(batch: list[dict[str, Any]]) -> tuple[torch.Tensor, ...]:
                B = len(batch)
                max_t = max(len(b["toks"]) for b in batch)
                max_m = max(b["mel"].shape[1] for b in batch)
                toks = torch.zeros((B, max_t), dtype=torch.long)
                ling = torch.zeros((B, max_t, LING_DIM), dtype=torch.float32)
                t_lens = torch.zeros(B, dtype=torch.long)
                mels = torch.zeros((B, 100, max_m), dtype=torch.float32)
                m_lens = torch.zeros(B, dtype=torch.long)
                f0s = torch.zeros((B, max_m), dtype=torch.float32)
                vuvs = torch.zeros((B, max_m), dtype=torch.float32)
                engs = torch.zeros((B, max_m), dtype=torch.float32)
                spks = torch.zeros(B, dtype=torch.long)
                for i, b in enumerate(batch):
                    lt = len(b["toks"])
                    lm = b["mel"].shape[1]
                    toks[i, :lt] = torch.tensor(b["toks"], dtype=torch.long)
                    ling[i, :lt] = b["ling"].float()
                    t_lens[i] = lt
                    mels[i, :, :lm] = b["mel"].float()
                    m_lens[i] = lm
                    f0s[i, :lm] = torch.from_numpy(b["f0"].astype(np.float32))
                    vuvs[i, :lm] = torch.from_numpy(b["vuv"].astype(np.float32))
                    engs[i, :lm] = torch.from_numpy(b["eng"].astype(np.float32))
                    spks[i] = b["spk_id"]
                tensors = (toks, ling, t_lens, mels, m_lens, f0s, vuvs, engs, spks)
                if device == "cuda":
                    return tuple(t.pin_memory().to(device, non_blocking=True) for t in tensors)
                return tuple(t.to(device) for t in tensors)

            def save_snapshot(tag: str, ep_num: int, tr_l: float, va_l: float, dur_l: float, pit_l: float) -> Path:
                out_p = self.models_dir() / f"{run_name}_{tag}.maika.pt"
                fp16_state = {
                    k: (v.detach().cpu().half() if torch.is_floating_point(v) else v.detach().cpu())
                    for k, v in ema_model.state_dict().items()
                }
                torch.save(
                    {
                        "vocab_size": tokenizer.vocab_size,
                        "n_mels": 100,
                        "d_model": 256,
                        "num_speakers": len(speaker_to_id),
                        "n_enc_layers": 4,
                        "n_dec_layers": 6,
                        "nhead": 4,
                        "speaker_to_id": speaker_to_id,
                        "model_state": fp16_state,
                        "epoch": ep_num,
                    },
                    out_p,
                )
                meta_p = out_p.with_suffix(".json")
                meta_p.write_text(
                    json.dumps(
                        {
                            "run_name": run_name,
                            "checkpoint_tag": tag,
                            "epochs": ep_num,
                            "clips_used": len(train_items) + len(val_items),
                            "speakers": sorted_spks,
                            "train_loss": round(tr_l, 4),
                            "val_loss": round(va_l, 4),
                            "dur_loss": round(dur_l, 4),
                            "pitch_loss": round(pit_l, 4),
                        },
                        ensure_ascii=False,
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                return out_p

            # 5. Length-bucketed training loop
            best_val = float("inf")
            global_step = 0
            t_train = time.time()
            n_train = len(train_items)
            n_batches = max(1, math.ceil(n_train / batch_size))
            last_tr, last_va, last_dur, last_pit = 0.0, 0.0, 0.0, 0.0

            for ep in range(1, max_epochs + 1):
                if self._stop_event.is_set():
                    break
                model.train()
                # Length-bucketed ordering with jitter
                order = sorted(
                    range(n_train),
                    key=lambda idx: train_items[idx]["mel"].shape[1] + random.randint(-40, 40),
                )
                batches_idx = [order[i : i + batch_size] for i in range(0, n_train, batch_size)]
                random.shuffle(batches_idx)

                tr_tot, tr_dur, tr_pit, tr_gan, tr_cnt = 0.0, 0.0, 0.0, 0.0, 0
                samples_done = 0
                gan_w = 0.0 if ep <= gan_start_ep else min(1.0, float(ep - gan_start_ep) / 5.0)

                for b_i, idxs in enumerate(batches_idx, start=1):
                    if self._stop_event.is_set():
                        break
                    batch = [train_items[k] for k in idxs]
                    toks, ling, t_lens, mels, m_lens, f0s, vuvs, engs, spks = collate(batch)
                    with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
                        losses = model.compute_loss(toks, ling, t_lens, mels, m_lens, f0s, vuvs, engs, spks)
                        loss_recon = losses["loss_total"]
                        mel_real_n = losses["mel_real_n"]
                        mel_fake_n = losses["mel_fake_n"]

                    if not torch.isfinite(loss_recon):
                        continue

                    # 1. Update PatchGAN Mel Discriminator (after warmup)
                    if gan_w > 0.0:
                        opt_d.zero_grad(set_to_none=True)
                        with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
                            d_real, _ = disc(mel_real_n.detach())
                            d_fake, _ = disc(mel_fake_n.detach())
                            loss_d = 0.5 * ((d_real - 1.0) ** 2).mean() + 0.5 * (d_fake ** 2).mean()
                        if torch.isfinite(loss_d):
                            loss_d.backward()
                            torch.nn.utils.clip_grad_norm_(disc.parameters(), 1.0)
                            opt_d.step()

                    # 2. Update Generator (Reconstruction + Delta-Mel + Adversarial + Feature Matching)
                    optimizer.zero_grad(set_to_none=True)
                    loss_g_adv = 0.0
                    if gan_w > 0.0:
                        with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
                            d_fake_g, fmaps_fake = disc(mel_fake_n)
                            with torch.no_grad():
                                _, fmaps_real = disc(mel_real_n)
                            adv_l = ((d_fake_g - 1.0) ** 2).mean()
                            fm_l = sum(
                                torch.nn.functional.l1_loss(ff, fr.detach())
                                for ff, fr in zip(fmaps_fake, fmaps_real)
                            ) / float(len(fmaps_fake))
                            loss = loss_recon + gan_w * (0.15 * adv_l + 2.0 * fm_l)
                            loss_g_adv = float((0.15 * adv_l + 2.0 * fm_l).item())
                    else:
                        loss = loss_recon

                    if not torch.isfinite(loss):
                        continue
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    scheduler.step()
                    global_step += 1

                    # EMA update
                    ema_decay = min(0.999, (1.0 + global_step) / (10.0 + global_step))
                    with torch.no_grad():
                        for ep_p, mp in zip(ema_model.parameters(), model.parameters()):
                            ep_p.data.mul_(ema_decay).add_(mp.data, alpha=1.0 - ema_decay)

                    tr_tot += float(loss_recon.item())
                    tr_dur += float(losses["loss_dur"].item())
                    tr_pit += float(losses["loss_pitch"].item())
                    tr_gan += loss_g_adv
                    tr_cnt += 1
                    samples_done += len(batch)

                    if b_i % 4 == 0 or b_i == n_batches:
                        el = max(0.05, time.time() - t_train)
                        ep_pct = round(100.0 * samples_done / max(1, n_train), 1)
                        tot_frac = ((ep - 1) + samples_done / max(1, n_train)) / max(1, max_epochs)
                        tot_pct = round(100.0 * tot_frac, 1)
                        eta = el * (1.0 - tot_frac) / max(tot_frac, 1e-4)
                        gan_tag = f" · GAN {tr_gan/max(1,tr_cnt):.3f}" if gan_w > 0 else " · Warmup"
                        self._emit(
                            {
                                "type": "job_progress",
                                "task": f"MAIKA v2 + PatchGAN ({run_name})",
                                "stage": "training",
                                "pct": tot_pct,
                                "epoch_pct": ep_pct,
                                "done": ep - 1,
                                "total": max_epochs,
                                "remaining": max_epochs - ep + 1,
                                "batch_size": batch_size,
                                "grad_accum": 1,
                                "samples_done": samples_done,
                                "samples_total": n_train,
                                "elapsed_sec": round(el, 1),
                                "eta_sec": round(eta, 1),
                                "detail": (
                                    f"Epoch {ep}/{max_epochs} · {samples_done}/{n_train} clips · "
                                    f"Recon {tr_tot/max(1,tr_cnt):.3f} · Pitch {tr_pit/max(1,tr_cnt):.3f}{gan_tag}"
                                ),
                            }
                        )

                # Validation (orange progress bar!)
                self._emit(
                    {
                        "type": "job_progress",
                        "task": f"VALIDATING MAIKA v2 (ep {ep}/{max_epochs})",
                        "stage": "validating",
                        "pct": round(100.0 * ep / max_epochs, 1),
                        "epoch_pct": 100.0,
                        "done": ep,
                        "total": max_epochs,
                        "remaining": max_epochs - ep,
                        "elapsed_sec": round(time.time() - t_train, 1),
                        "eta_sec": 0,
                        "detail": f"Evaluating {len(val_items)} held-out clips (EMA weights)...",
                    }
                )
                ema_model.eval()
                va_tot, va_cnt = 0.0, 0
                with torch.no_grad():
                    for i in range(0, len(val_items), batch_size):
                        vb = val_items[i : i + batch_size]
                        toks, ling, t_lens, mels, m_lens, f0s, vuvs, engs, spks = collate(vb)
                        with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
                            vl = ema_model.compute_loss(toks, ling, t_lens, mels, m_lens, f0s, vuvs, engs, spks)
                        if torch.isfinite(vl["loss_total"]):
                            va_tot += float(vl["loss_total"].item())
                            va_cnt += 1

                tr_avg = tr_tot / max(1, tr_cnt)
                va_avg = va_tot / max(1, va_cnt)
                dur_avg = tr_dur / max(1, tr_cnt)
                pit_avg = tr_pit / max(1, tr_cnt)
                last_tr, last_va, last_dur, last_pit = tr_avg, va_avg, dur_avg, pit_avg

                self._history.append(
                    {
                        "epoch": ep,
                        "train_loss": round(tr_avg, 4),
                        "val_loss": round(va_avg, 4),
                        "dur_loss": round(dur_avg, 4),
                        "pitch_loss": round(pit_avg, 4),
                    }
                )
                self._status = {"active": True, "run_name": run_name, "epoch": ep, "max_epochs": max_epochs}

                saved_tags: list[str] = []
                if va_avg < best_val:
                    best_val = va_avg
                    save_snapshot("best", ep, tr_avg, va_avg, dur_avg, pit_avg)
                    saved_tags.append("best")
                if save_every_epochs > 0 and ep % save_every_epochs == 0:
                    save_snapshot(f"ep{ep:03d}", ep, tr_avg, va_avg, dur_avg, pit_avg)
                    saved_tags.append(f"ep{ep:03d}")

                tag_note = f" | SAVED [{', '.join(saved_tags)}]" if saved_tags else ""
                gan_note = f" | gan={tr_gan/max(1,tr_cnt):.4f}" if gan_w > 0 else " | warmup"
                self._log(
                    f"Epoch {ep:03d}/{max_epochs} | train={tr_avg:.4f} | val={va_avg:.4f} | "
                    f"dur={dur_avg:.4f} | pitch={pit_avg:.4f}{gan_note}{tag_note}"
                )
                self._emit({"type": "maika_update", "run_name": run_name, "epoch": ep})

            # Always save final checkpoint so user can compare best vs final/overfitted
            if self._history:
                fin_ep = self._history[-1]["epoch"]
                fin_p = save_snapshot("final", fin_ep, last_tr, last_va, last_dur, last_pit)
                sz = round(fin_p.stat().st_size / (1024**2), 2)
                self._log(f"MAIKA v2 training finished! Best val={best_val:.4f} | Saved {fin_p.name} ({sz} MB fp16).")

            self._emit(
                {
                    "type": "job_progress",
                    "task": f"MAIKA v2 Complete ({run_name})",
                    "stage": "done",
                    "pct": 100.0,
                    "epoch_pct": 100.0,
                    "done": max_epochs,
                    "total": max_epochs,
                    "remaining": 0,
                    "elapsed_sec": round(time.time() - t_train, 1),
                    "eta_sec": 0,
                    "detail": f"Done! Best val={best_val:.4f} — ready for 100% CPU synthesis & ONNX export.",
                }
            )
            self._emit({"type": "maika_update", "run_name": run_name, "done": True})
        except Exception as exc:
            self._log(f"ERROR: {exc}")
            self._emit(
                {
                    "type": "job_progress",
                    "task": f"MAIKA v2 Failed ({run_name})",
                    "stage": "error",
                    "pct": 0.0,
                    "epoch_pct": 0.0,
                    "detail": str(exc),
                }
            )
        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            with self._lock:
                self._active_name = None
                self._status["active"] = False
            self._emit({"type": "maika_update", "done": True})

    def synthesize(
        self,
        model_id: str,
        text: str,
        speaker: str | None = None,
        speed: float = 1.0,
        pitch_semitones: float = 0.0,
        intonation_scale: float = 1.0,
        energy_scale: float = 1.0,
    ) -> dict[str, Any]:
        ckpt_path = self.models_dir() / f"{model_id}.maika.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"MAIKA v2 model '{model_id}' not found.")
        prev_id = f"maika_{uuid.uuid4().hex[:10]}"
        out_wav = self.models_dir() / "previews" / f"{prev_id}.wav"
        dur, rtf, size_mb = synthesize_maika_cpu(
            ckpt_path=ckpt_path,
            text=text,
            out_wav=out_wav,
            speaker=speaker,
            speed=speed,
            pitch_semitones=pitch_semitones,
            intonation_scale=intonation_scale,
            energy_scale=energy_scale,
        )
        return {
            "id": prev_id,
            "wav_url": f"/api/maika/audio/{prev_id}",
            "duration_sec": dur,
            "rtf": rtf,
            "model_size_mb": size_mb,
            "device": "CPU (0 MB GPU VRAM)",
        }

    def export_onnx(self, model_id: str) -> dict[str, Any]:
        ckpt_path = self.models_dir() / f"{model_id}.maika.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"MAIKA v2 model '{model_id}' not found.")
        out_onnx = ckpt_path.with_suffix(".onnx")
        res = export_maika_onnx(ckpt_path, out_onnx)
        self._emit({"type": "maika_update", "onnx_exported": model_id})
        return {**res, "download_url": f"/api/maika/onnx/{out_onnx.name}"}
