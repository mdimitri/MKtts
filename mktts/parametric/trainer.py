from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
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
from ..training.native_engine import MacedonianTokenizer
from .mk_linguistics import extract_mk_linguistic_features
from .world_engine import (
    PARAM_DIM,
    MKParametricSPSS,
    extract_world_features,
    synthesize_world_spss,
)


def _extract_and_cache_world_worker(args: tuple[str, str, str, float]) -> tuple[str, bool]:
    """Top-level worker for multi-core ProcessPoolExecutor WORLD extraction."""
    clip_id, wav_path_s, cache_path_s, f0_target = args
    cache_p = Path(cache_path_s)
    if cache_p.exists():
        return clip_id, True
    try:
        feats = extract_world_features(Path(wav_path_s), target_f0_hz=f0_target)
        if feats is not None and feats.shape[0] == PARAM_DIM:
            np.save(str(cache_p), feats.astype(np.float16))
            return clip_id, True
    except Exception:
        pass
    return clip_id, False


class ParametricManager:
    """Trains compact (~2.5 MB) RHVoice/WORLD-style Generic Male & Generic Female Macedonian voices."""

    def __init__(self, db: Database, broadcast_cb: Callable[[dict[str, Any]], None] | None = None) -> None:
        self.db = db
        self.broadcast_cb = broadcast_cb
        self._lock = threading.RLock()
        self._active_gender: str | None = None
        self._stop_event = threading.Event()
        self._logs: list[str] = []
        self._history: list[dict[str, Any]] = []
        self._status: dict[str, Any] = {"active": False, "gender": None, "epoch": 0, "max_epochs": 0}

    def _emit(self, payload: dict[str, Any]) -> None:
        if self.broadcast_cb:
            try:
                self.broadcast_cb(payload)
            except Exception:
                pass

    def _log(self, msg: str) -> None:
        entry = f"[{time.strftime('%H:%M:%S')}] {msg}"
        self._logs.append(entry)
        if len(self._logs) > 200:
            del self._logs[:-200]
        self._emit({"type": "spss_log", "line": entry})

    def voices_dir(self) -> Path:
        d = get_paths()["runs"] / "parametric_voices"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def get_summary(self) -> dict[str, Any]:
        """Return pooled All-Male (_M) and All-Female (_F) dataset stats + saved compact voice files."""
        with self.db.connect() as conn:
            m_row = conn.execute(
                "SELECT COUNT(*) AS c, COALESCE(SUM(duration_sec), 0) AS s FROM clips WHERE status='approved' AND speaker LIKE '%_M'"
            ).fetchone()
            f_row = conn.execute(
                "SELECT COUNT(*) AS c, COALESCE(SUM(duration_sec), 0) AS s FROM clips WHERE status='approved' AND speaker LIKE '%_F'"
            ).fetchone()
            all_row = conn.execute(
                "SELECT COUNT(*) AS c, COALESCE(SUM(duration_sec), 0) AS s FROM clips WHERE status='approved'"
            ).fetchone()

        voices: list[dict[str, Any]] = []
        for p in sorted(self.voices_dir().glob("*.spss.pt")):
            meta_p = p.with_suffix(".json")
            meta = {}
            if meta_p.exists():
                try:
                    meta = json.loads(meta_p.read_text(encoding="utf-8"))
                except Exception:
                    pass
            voices.append(
                {
                    "id": p.stem.replace(".spss", ""),
                    "filename": p.name,
                    "path": str(p),
                    "size_mb": round(p.stat().st_size / (1024**2), 2),
                    "updated_at": p.stat().st_mtime,
                    **meta,
                }
            )

        return {
            "pool_male": {"clips": int(m_row["c"]), "duration_sec": round(float(m_row["s"]), 1)},
            "pool_female": {"clips": int(f_row["c"]), "duration_sec": round(float(f_row["s"]), 1)},
            "pool_all": {"clips": int(all_row["c"]), "duration_sec": round(float(all_row["s"]), 1)},
            "voices": voices,
            "status": self._status,
            "history": self._history[-120:],
            "logs": self._logs[-80:],
        }

    def start_training(
        self,
        gender: str = "male",
        max_epochs: int = 40,
        batch_size: int = 24,
        learning_rate: float = 0.001,
        target_f0_hz: float | None = None,
        max_clips: int = 4000,
    ) -> dict[str, Any]:
        gender = gender.lower().strip()
        if gender not in ("male", "female"):
            raise ValueError("gender must be 'male' or 'female'")
        with self._lock:
            if self._active_gender is not None:
                raise RuntimeError(f"Parametric training for '{self._active_gender}' is already running.")
            self._active_gender = gender
            self._stop_event.clear()
            self._history = []
            self._logs = []
            self._status = {"active": True, "gender": gender, "epoch": 0, "max_epochs": max_epochs}

        t = threading.Thread(
            target=self._worker,
            args=(gender, max_epochs, batch_size, learning_rate, target_f0_hz, max_clips),
            daemon=True,
            name=f"mktts-spss-{gender}",
        )
        t.start()
        return {"started": True, "gender": gender}

    def stop_training(self) -> dict[str, Any]:
        self._stop_event.set()
        self._log("Stop requested — finishing current batch and saving compact voice...")
        return {"stopping": True}

    def _worker(
        self,
        gender: str,
        max_epochs: int,
        batch_size: int,
        learning_rate: float,
        target_f0_hz: float | None,
        max_clips: int,
    ) -> None:
        suffix = "_M" if gender == "male" else "_F"
        f0_target = float(target_f0_hz) if target_f0_hz else (130.0 if gender == "male" else 210.0)
        voice_name = f"generic_{gender}_mk"
        voice_path = self.voices_dir() / f"{voice_name}.spss.pt"
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = True

        try:
            with self.db.connect() as conn:
                rows = conn.execute(
                    "SELECT * FROM clips WHERE status='approved' AND speaker LIKE ? ORDER BY duration_sec DESC LIMIT ?",
                    (f"%{suffix}", int(max_clips)),
                ).fetchall()
            clips = [dict(r) for r in rows]
            if len(clips) < 10:
                raise RuntimeError(
                    f"Only {len(clips)} approved {gender} ({suffix}) clips found. "
                    "Process podcasts & run Auto-Discover Speakers in Clip Curator first."
                )

            self._log(
                f"Starting RHVoice/WORLD SPSS training for '{voice_name}' | "
                f"{len(clips)} pooled {gender} clips | target F0={f0_target:.0f} Hz | device={device.upper()}"
            )

            # 1. Extract & cache WORLD parametric features in parallel across CPU cores!
            cache_dir = get_paths()["processed"] / f"world_feats_{gender}"
            cache_dir.mkdir(parents=True, exist_ok=True)
            tokenizer = MacedonianTokenizer()
            items: list[tuple[list[int], np.ndarray, torch.Tensor]] = []

            t_ext = time.time()
            total_c = len(clips)
            n_workers = min(30, max(2, (os.cpu_count() or 4) - 2))
            work_args = [
                (c["id"], str(c["wav_path"]), str(cache_dir / f"{c['id']}.npy"), f0_target)
                for c in clips
            ]
            to_compute = [a for a in work_args if not Path(a[2]).exists()]
            already_cached = total_c - len(to_compute)
            self._log(
                f"WORLD features: {already_cached} already cached, extracting {len(to_compute)} across {n_workers} CPU cores..."
            )

            done_ext = already_cached
            if to_compute:
                with ThreadPoolExecutor(max_workers=n_workers) as pool:
                    futures = [pool.submit(_extract_and_cache_world_worker, a) for a in to_compute]
                    for fut in as_completed(futures):
                        if self._stop_event.is_set():
                            pool.shutdown(wait=False, cancel_futures=True)
                            break
                        fut.result()
                        done_ext += 1
                        if done_ext % 25 == 0 or done_ext == total_c:
                            el = max(0.05, time.time() - t_ext)
                            done_new = max(1, done_ext - already_cached)
                            rem = max(0, total_c - done_ext)
                            eta = rem / max(done_new / el, 1e-3)
                            self._emit(
                                {
                                    "type": "job_progress",
                                    "task": f"WORLD Extraction ({n_workers} CPU cores · {voice_name})",
                                    "stage": "world_extract",
                                    "pct": round(100.0 * done_ext / total_c, 1),
                                    "epoch_pct": round(100.0 * done_ext / total_c, 1),
                                    "done": done_ext,
                                    "total": total_c,
                                    "remaining": rem,
                                    "elapsed_sec": round(el, 1),
                                    "eta_sec": round(eta, 1),
                                    "detail": f"WORLD MGC+F0+BAP ({n_workers} cores): {done_ext}/{total_c} clips ({rem} left)",
                                }
                            )

            for c in clips:
                if self._stop_event.is_set():
                    break
                f_path = cache_dir / f"{c['id']}.npy"
                if not f_path.exists():
                    continue
                try:
                    feats = np.load(str(f_path))
                except Exception:
                    continue
                if feats.shape[0] == PARAM_DIM and np.isfinite(feats).all():
                    toks, ling = extract_mk_linguistic_features(c["text"], tokenizer)
                    if tokenizer.UNK_ID not in toks and len(toks) >= 3 and feats.shape[1] >= len(toks):
                        items.append((toks, ling, torch.from_numpy(feats.astype(np.float16)).contiguous()))

            if len(items) < 8:
                raise RuntimeError("Too few valid WORLD feature clips extracted.")

            # Split 5% held-out validation
            rng = random.Random(42)
            rng.shuffle(items)
            n_val = max(4, min(60, len(items) // 20))
            val_items = items[:n_val]
            train_items = items[n_val:]

            # Compute exact per-channel mean/std on continuous WORLD features (0..51)
            f_sum = torch.zeros(PARAM_DIM, dtype=torch.float64)
            f_sq = torch.zeros(PARAM_DIM, dtype=torch.float64)
            n_fr = 0
            for _, _, ft in train_items[: min(1000, len(train_items))]:
                fd = ft.double()
                f_sum += fd.sum(dim=1)
                f_sq += (fd * fd).sum(dim=1)
                n_fr += fd.shape[1]
            mean = (f_sum / max(1, n_fr)).float()
            std = torch.sqrt((f_sq / max(1, n_fr) - mean.double() ** 2).clamp(min=0.01)).float()
            mean[-1] = 0.0
            std[-1] = 1.0

            model = MKParametricSPSS(vocab_size=tokenizer.vocab_size, d_model=160).to(device)
            model.set_stats(mean, std)
            n_params = sum(p.numel() for p in model.parameters()) / 1e6
            self._log(
                f"MKParametricSPSS ready: {n_params:.2f}M params (~{n_params*2:.1f} MB fp16) | "
                f"{len(train_items)} train / {len(val_items)} val clips"
            )

            optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)

            def collate(batch: list[tuple[list[int], np.ndarray, torch.Tensor]]):
                max_t = max(len(b[0]) for b in batch)
                max_f = max(b[2].shape[1] for b in batch)
                toks = torch.zeros((len(batch), max_t), dtype=torch.long)
                ling = torch.zeros((len(batch), max_t, 6), dtype=torch.float32)
                t_lens = torch.zeros(len(batch), dtype=torch.long)
                feats = torch.zeros((len(batch), PARAM_DIM, max_f), dtype=torch.float32)
                f_lens = torch.zeros(len(batch), dtype=torch.long)
                for i, (tk, lg, ft) in enumerate(batch):
                    toks[i, : len(tk)] = torch.tensor(tk, dtype=torch.long)
                    ling[i, : len(tk)] = torch.from_numpy(lg)
                    t_lens[i] = len(tk)
                    feats[i, :, : ft.shape[1]] = ft.float()
                    f_lens[i] = ft.shape[1]
                if device == "cuda":
                    return (
                        toks.pin_memory().to(device, non_blocking=True),
                        ling.pin_memory().to(device, non_blocking=True),
                        t_lens.pin_memory().to(device, non_blocking=True),
                        feats.pin_memory().to(device, non_blocking=True),
                        f_lens.pin_memory().to(device, non_blocking=True),
                    )
                return toks.to(device), ling.to(device), t_lens.to(device), feats.to(device), f_lens.to(device)

            def save_compact(ep_num: int, val_loss: float, tag_suffix: str = "") -> float:
                target_name = f"{voice_name}_{tag_suffix}" if tag_suffix else voice_name
                target_path = self.voices_dir() / f"{target_name}.spss.pt"
                compact_state = {k: v.detach().cpu().half() for k, v in model.state_dict().items()}
                torch.save(
                    {
                        "model_state": compact_state,
                        "vocab_size": tokenizer.vocab_size,
                        "d_model": model.d_model,
                        "gender": gender,
                        "target_f0_hz": f0_target,
                        "epoch": ep_num,
                        "val_loss": val_loss,
                    },
                    target_path,
                )
                size_mb = round(target_path.stat().st_size / (1024**2), 2)
                meta = {
                    "gender": gender,
                    "target_f0_hz": f0_target,
                    "epochs": ep_num,
                    "clips_used": len(train_items),
                    "val_loss": round(val_loss, 4),
                    "size_mb": size_mb,
                }
                target_path.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
                return size_mb

            t0 = time.time()
            best_val = float("inf")
            last_val = 0.0
            last_epoch = 0

            for epoch in range(1, max_epochs + 1):
                if self._stop_event.is_set():
                    break
                last_epoch = epoch
                model.train()
                bucketed = sorted(train_items, key=lambda x: x[2].shape[1] + rng.randint(-30, 30))
                batches = [bucketed[i : i + batch_size] for i in range(0, len(bucketed), batch_size)]
                rng.shuffle(batches)

                lr_now = learning_rate * 0.5 * (1.0 + math.cos(math.pi * (epoch - 1) / max(1, max_epochs)))
                for pg in optimizer.param_groups:
                    pg["lr"] = max(1e-5, lr_now)

                ep_loss = 0.0
                for b_i, batch in enumerate(batches, start=1):
                    if self._stop_event.is_set():
                        break
                    toks, ling, t_lens, feats, f_lens = collate(batch)
                    optimizer.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", enabled=(device == "cuda"), dtype=torch.bfloat16):
                        losses = model.forward_loss(toks, ling, t_lens, feats, f_lens)
                    losses["loss_total"].backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    ep_loss += float(losses["loss_total"].item())

                    if b_i % 5 == 0 or b_i == len(batches):
                        el = round(time.time() - t0, 1)
                        prog = ((epoch - 1) + b_i / max(1, len(batches))) / max(1, max_epochs)
                        eta = round(max(0.0, (1.0 - prog) * el / max(prog, 1e-4)), 1)
                        self._emit(
                            {
                                "type": "job_progress",
                                "task": f"SPSS WORLD Training ({voice_name})",
                                "stage": "training",
                                "pct": round(100.0 * prog, 1),
                                "epoch_pct": round(100.0 * b_i / max(1, len(batches)), 1),
                                "epoch": epoch,
                                "max_epochs": max_epochs,
                                "samples_done": min(len(train_items), b_i * batch_size),
                                "samples_total": len(train_items),
                                "batch_size": batch_size,
                                "grad_accum": 1,
                                "remaining": max(0, max_epochs - epoch),
                                "elapsed_sec": el,
                                "eta_sec": eta,
                                "detail": f"SPSS Ep {epoch}/{max_epochs} · Batch {b_i}/{len(batches)} · Loss {losses['loss_total'].item():.4f}",
                            }
                        )

                train_avg = round(ep_loss / max(1, len(batches)), 4)

                # Validation every epoch (super fast!)
                model.eval()
                v_tot = 0.0
                v_batches = [val_items[i : i + batch_size] for i in range(0, len(val_items), batch_size)]
                with torch.no_grad():
                    for vb in v_batches:
                        toks, ling, t_lens, feats, f_lens = collate(vb)
                        vl = model.forward_loss(toks, ling, t_lens, feats, f_lens)
                        v_tot += float(vl["loss_total"].item())
                val_avg = round(v_tot / max(1, len(v_batches)), 4)
                last_val = val_avg

                self._history.append({"epoch": epoch, "train_loss": train_avg, "val_loss": val_avg})
                self._status = {"active": True, "gender": gender, "epoch": epoch, "max_epochs": max_epochs, "val_loss": val_avg}

                tag = ""
                if val_avg < best_val:
                    best_val = val_avg
                    sz = save_compact(epoch, val_avg, tag_suffix="best")
                    tag = f" [NEW BEST · saved {sz} MB]"
                if epoch % 10 == 0 or epoch == max_epochs:
                    save_compact(epoch, val_avg, tag_suffix=f"ep{epoch:03d}")
                if epoch % 5 == 0 or epoch == 1 or tag:
                    self._log(f"Ep {epoch}/{max_epochs}: train={train_avg:.4f} | val={val_avg:.4f}{tag}")
                self._emit({"type": "spss_update", "epoch": epoch, "train_loss": train_avg, "val_loss": val_avg})

            sz_final = save_compact(last_epoch, last_val, tag_suffix="final")
            self._log(f"Finished '{voice_name}'! Saved _best, _epNNN snapshots, and _final ({sz_final} MB each).")
            self._emit(
                {
                    "type": "job_progress",
                    "task": f"SPSS WORLD Training ({voice_name})",
                    "stage": "done",
                    "pct": 100.0,
                    "epoch_pct": 100.0,
                    "elapsed_sec": round(time.time() - t0, 1),
                    "eta_sec": 0.0,
                    "detail": f"Saved {voice_name}.spss.pt ({sz_final} MB) · Best Val {best_val:.4f}",
                }
            )
        except Exception as exc:
            self._log(f"ERROR: {exc}")
            self._emit({"type": "job_progress", "task": f"SPSS ({voice_name})", "stage": "error", "pct": 0.0, "detail": str(exc)})
        finally:
            with self._lock:
                self._active_gender = None
                self._status = {"active": False, "gender": None, "epoch": 0, "max_epochs": 0}

    def synthesize(
        self,
        voice_id: str,
        text: str,
        pitch_shift: float = 1.0,
        speed: float = 1.0,
        breathiness: float = 1.0,
    ) -> dict[str, Any]:
        voice_path = self.voices_dir() / f"{voice_id}.spss.pt"
        if not voice_path.exists():
            raise FileNotFoundError(f"Parametric voice '{voice_id}' not trained yet.")
        out_dir = self.voices_dir() / "previews"
        out_dir.mkdir(parents=True, exist_ok=True)
        prev_id = f"spss_{time.strftime('%H%M%S')}_{uuid.uuid4().hex[:5]}"
        out_wav = out_dir / f"{prev_id}.wav"
        res = synthesize_world_spss(
            voice_path=voice_path,
            text=text,
            out_wav=out_wav,
            pitch_shift=pitch_shift,
            speed=speed,
            breathiness=breathiness,
        )
        return {
            "id": prev_id,
            "voice_id": voice_id,
            "wav_url": f"/api/parametric/audio/{prev_id}",
            **res,
        }
