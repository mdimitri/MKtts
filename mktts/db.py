from __future__ import annotations

import json
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from .config import get_paths

_DB_LOCK = threading.RLock()


def _utc_ts() -> float:
    return time.time()


class Database:
    """Thread-safe SQLite store for datasets, runs, metrics, telemetry, and previews."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path or get_paths()["db"]
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        with _DB_LOCK:
            conn = sqlite3.connect(str(self.db_path), timeout=30.0)
            conn.row_factory = sqlite3.Row
            try:
                conn.execute("PRAGMA journal_mode=WAL;")
            except sqlite3.OperationalError:
                # Fallback for NFS / network scratch filesystems that do not support WAL shared-memory locks
                conn.execute("PRAGMA journal_mode=DELETE;")
            conn.execute("PRAGMA foreign_keys=ON;")
            try:
                yield conn
                conn.commit()
            finally:
                conn.close()

    def _init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS episodes (
                    id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    audio_path TEXT NOT NULL,
                    caption_path TEXT,
                    caption_format TEXT,
                    duration_sec REAL DEFAULT 0,
                    status TEXT DEFAULT 'discovered',
                    clip_count INTEGER DEFAULT 0,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS clips (
                    id TEXT PRIMARY KEY,
                    episode_id TEXT NOT NULL,
                    wav_path TEXT NOT NULL,
                    start_sec REAL NOT NULL,
                    end_sec REAL NOT NULL,
                    duration_sec REAL NOT NULL,
                    text TEXT NOT NULL,
                    original_text TEXT NOT NULL,
                    chars_per_sec REAL NOT NULL,
                    rms_db REAL DEFAULT -20.0,
                    snr_est_db REAL DEFAULT 0.0,
                    speaker TEXT DEFAULT 'spk_0',
                    split TEXT DEFAULT 'train',
                    status TEXT DEFAULT 'approved',
                    reject_reason TEXT DEFAULT '',
                    created_at REAL NOT NULL,
                    FOREIGN KEY (episode_id) REFERENCES episodes(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS runs (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    architecture TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    status TEXT NOT NULL,
                    git_commit TEXT DEFAULT '',
                    git_dirty INTEGER DEFAULT 0,
                    config_json TEXT NOT NULL,
                    notes TEXT DEFAULT '',
                    tags TEXT DEFAULT '',
                    run_dir TEXT NOT NULL,
                    current_epoch INTEGER DEFAULT 0,
                    max_epochs INTEGER DEFAULT 100,
                    current_step INTEGER DEFAULT 0,
                    best_val_loss REAL,
                    elapsed_sec REAL DEFAULT 0.0,
                    eta_sec REAL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS run_metrics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    ts REAL NOT NULL,
                    epoch INTEGER NOT NULL,
                    step INTEGER NOT NULL,
                    split TEXT NOT NULL,
                    loss_total REAL,
                    loss_mel REAL,
                    loss_dur REAL,
                    loss_kl REAL,
                    loss_gen REAL,
                    loss_disc REAL,
                    mcd_db REAL,
                    rtf REAL,
                    lr REAL,
                    extra_json TEXT DEFAULT '{}',
                    FOREIGN KEY (run_id) REFERENCES runs(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS run_telemetry (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    ts REAL NOT NULL,
                    gpu_util REAL,
                    gpu_mem_used_mb REAL,
                    gpu_mem_total_mb REAL,
                    gpu_temp_c REAL,
                    gpu_power_w REAL,
                    cpu_util REAL,
                    ram_used_gb REAL,
                    ram_total_gb REAL,
                    FOREIGN KEY (run_id) REFERENCES runs(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS checkpoints (
                    id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    epoch INTEGER NOT NULL,
                    step INTEGER NOT NULL,
                    path TEXT NOT NULL,
                    val_loss REAL,
                    mcd_db REAL,
                    is_best INTEGER DEFAULT 0,
                    created_at REAL NOT NULL,
                    FOREIGN KEY (run_id) REFERENCES runs(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS previews (
                    id TEXT PRIMARY KEY,
                    run_id TEXT,
                    checkpoint_id TEXT,
                    kind TEXT NOT NULL,
                    text TEXT NOT NULL,
                    wav_path TEXT NOT NULL,
                    duration_sec REAL DEFAULT 0,
                    rtf REAL DEFAULT 0,
                    mcd_db REAL,
                    ref_clip_id TEXT,
                    created_at REAL NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_clips_ep ON clips(episode_id);
                CREATE INDEX IF NOT EXISTS idx_clips_status ON clips(status, split);
                CREATE INDEX IF NOT EXISTS idx_metrics_run ON run_metrics(run_id, step);
                CREATE INDEX IF NOT EXISTS idx_telemetry_run ON run_telemetry(run_id, ts);
                """
            )

    # ---- Episodes & Clips ----
    def upsert_episode(self, ep: dict[str, Any]) -> None:
        now = _utc_ts()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO episodes (id, filename, audio_path, caption_path, caption_format,
                    duration_sec, status, clip_count, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    audio_path=excluded.audio_path,
                    caption_path=excluded.caption_path,
                    caption_format=excluded.caption_format,
                    duration_sec=COALESCE(NULLIF(excluded.duration_sec, 0), episodes.duration_sec),
                    status=excluded.status,
                    clip_count=excluded.clip_count,
                    updated_at=excluded.updated_at
                """,
                (
                    ep["id"],
                    ep["filename"],
                    ep["audio_path"],
                    ep.get("caption_path"),
                    ep.get("caption_format"),
                    ep.get("duration_sec", 0.0),
                    ep.get("status", "discovered"),
                    ep.get("clip_count", 0),
                    now,
                    now,
                ),
            )

    def list_episodes(self) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute("SELECT * FROM episodes ORDER BY filename ASC").fetchall()
            return [dict(r) for r in rows]

    def replace_episode_clips(self, episode_id: str, clips: list[dict[str, Any]]) -> None:
        now = _utc_ts()
        with self.connect() as conn:
            conn.execute("DELETE FROM clips WHERE episode_id = ?", (episode_id,))
            conn.executemany(
                """
                INSERT INTO clips (id, episode_id, wav_path, start_sec, end_sec, duration_sec,
                    text, original_text, chars_per_sec, rms_db, snr_est_db, speaker, split,
                    status, reject_reason, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        c["id"],
                        episode_id,
                        c["wav_path"],
                        c["start_sec"],
                        c["end_sec"],
                        c["duration_sec"],
                        c["text"],
                        c.get("original_text", c["text"]),
                        c["chars_per_sec"],
                        c.get("rms_db", -20.0),
                        c.get("snr_est_db", 0.0),
                        c.get("speaker", "spk_0"),
                        c.get("split", "train"),
                        c.get("status", "approved"),
                        c.get("reject_reason", ""),
                        now,
                    )
                    for c in clips
                ],
            )
            conn.execute(
                "UPDATE episodes SET clip_count = ?, status = 'processed', updated_at = ? WHERE id = ?",
                (len(clips), now, episode_id),
            )

    def list_clips(
        self,
        status: str | None = None,
        split: str | None = None,
        speaker: str | None = None,
        episode_id: str | None = None,
        search: str | None = None,
        limit: int = 200,
        offset: int = 0,
    ) -> dict[str, Any]:
        where: list[str] = []
        params: list[Any] = []
        if status and status != "all":
            where.append("status = ?")
            params.append(status)
        if split and split != "all":
            where.append("split = ?")
            params.append(split)
        if speaker and speaker != "all":
            where.append("speaker = ?")
            params.append(speaker)
        if episode_id and episode_id != "all":
            where.append("episode_id = ?")
            params.append(episode_id)
        if search:
            where.append("text LIKE ?")
            params.append(f"%{search}%")

        clause = ("WHERE " + " AND ".join(where)) if where else ""
        with self.connect() as conn:
            total = conn.execute(f"SELECT COUNT(*) FROM clips {clause}", params).fetchone()[0]
            rows = conn.execute(
                f"SELECT * FROM clips {clause} ORDER BY episode_id, start_sec LIMIT ? OFFSET ?",
                [*params, limit, offset],
            ).fetchall()
            return {"total": total, "items": [dict(r) for r in rows]}

    def get_clip(self, clip_id: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM clips WHERE id = ?", (clip_id,)).fetchone()
            return dict(row) if row else None

    def update_clip(self, clip_id: str, fields: dict[str, Any]) -> dict[str, Any] | None:
        allowed = {"text", "status", "split", "speaker", "reject_reason"}
        updates = {k: v for k, v in fields.items() if k in allowed}
        if not updates:
            return self.get_clip(clip_id)
        if "text" in updates:
            existing = self.get_clip(clip_id)
            if existing and existing["duration_sec"] > 0:
                updates["chars_per_sec"] = round(len(updates["text"]) / existing["duration_sec"], 2)
        sets = ", ".join(f"{k} = ?" for k in updates)
        with self.connect() as conn:
            conn.execute(f"UPDATE clips SET {sets} WHERE id = ?", [*updates.values(), clip_id])
        return self.get_clip(clip_id)

    def dataset_stats(self) -> dict[str, Any]:
        with self.connect() as conn:
            summary = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_clips,
                    SUM(CASE WHEN status='approved' THEN 1 ELSE 0 END) AS approved_clips,
                    SUM(CASE WHEN status='rejected' THEN 1 ELSE 0 END) AS rejected_clips,
                    SUM(CASE WHEN status='approved' AND split='train' THEN 1 ELSE 0 END) AS train_clips,
                    SUM(CASE WHEN status='approved' AND split='val' THEN 1 ELSE 0 END) AS val_clips,
                    COALESCE(SUM(duration_sec), 0) AS total_sec,
                    COALESCE(SUM(CASE WHEN status='approved' THEN duration_sec ELSE 0 END), 0) AS approved_sec,
                    COALESCE(SUM(CASE WHEN status='approved' AND split='train' THEN duration_sec ELSE 0 END), 0) AS train_sec,
                    COALESCE(SUM(CASE WHEN status='approved' AND split='val' THEN duration_sec ELSE 0 END), 0) AS val_sec,
                    COALESCE(AVG(CASE WHEN status='approved' THEN chars_per_sec END), 0) AS avg_cps,
                    COALESCE(AVG(CASE WHEN status='approved' THEN duration_sec END), 0) AS avg_dur
                FROM clips
                """
            ).fetchone()
            speakers = [
                dict(r)
                for r in conn.execute(
                    "SELECT speaker, COUNT(*) AS count, SUM(duration_sec) AS sec FROM clips GROUP BY speaker ORDER BY sec DESC"
                ).fetchall()
            ]
            durations = [
                r[0]
                for r in conn.execute("SELECT duration_sec FROM clips WHERE status='approved'").fetchall()
            ]
            cps_vals = [
                r[0]
                for r in conn.execute("SELECT chars_per_sec FROM clips WHERE status='approved'").fetchall()
            ]
            return {
                **dict(summary),
                "speakers": speakers,
                "durations": durations,
                "chars_per_sec": cps_vals,
            }

    # ---- Runs, Metrics, Telemetry, Checkpoints, Previews ----
    def create_run(self, run: dict[str, Any]) -> dict[str, Any]:
        now = _utc_ts()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO runs (id, name, architecture, mode, status, git_commit, git_dirty,
                    config_json, notes, tags, run_dir, current_epoch, max_epochs, current_step,
                    best_val_loss, elapsed_sec, eta_sec, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run["id"],
                    run["name"],
                    run["architecture"],
                    run["mode"],
                    run.get("status", "created"),
                    run.get("git_commit", ""),
                    1 if run.get("git_dirty") else 0,
                    json.dumps(run.get("config", {}), ensure_ascii=False),
                    run.get("notes", ""),
                    run.get("tags", ""),
                    run["run_dir"],
                    0,
                    run.get("max_epochs", 100),
                    0,
                    None,
                    0.0,
                    None,
                    now,
                    now,
                ),
            )
        return self.get_run(run["id"])  # type: ignore[return-value]

    def update_run(self, run_id: str, fields: dict[str, Any]) -> dict[str, Any] | None:
        allowed = {
            "name",
            "status",
            "notes",
            "tags",
            "current_epoch",
            "max_epochs",
            "current_step",
            "best_val_loss",
            "elapsed_sec",
            "eta_sec",
        }
        updates = {k: v for k, v in fields.items() if k in allowed}
        updates["updated_at"] = _utc_ts()
        sets = ", ".join(f"{k} = ?" for k in updates)
        with self.connect() as conn:
            conn.execute(f"UPDATE runs SET {sets} WHERE id = ?", [*updates.values(), run_id])
        return self.get_run(run_id)

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
            if not row:
                return None
            d = dict(row)
            d["config"] = json.loads(d.pop("config_json") or "{}")
            return d

    def list_runs(self) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute("SELECT * FROM runs ORDER BY created_at DESC").fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["config"] = json.loads(d.pop("config_json") or "{}")
                out.append(d)
            return out

    def delete_run(self, run_id: str) -> dict[str, Any] | None:
        run = self.get_run(run_id)
        if not run:
            return None
        with self.connect() as conn:
            conn.execute("DELETE FROM previews WHERE run_id = ?", (run_id,))
            conn.execute("DELETE FROM runs WHERE id = ?", (run_id,))
        return run

    def add_metric(self, run_id: str, m: dict[str, Any]) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO run_metrics (run_id, ts, epoch, step, split, loss_total, loss_mel,
                    loss_dur, loss_kl, loss_gen, loss_disc, mcd_db, rtf, lr, extra_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    m.get("ts", _utc_ts()),
                    m.get("epoch", 0),
                    m.get("step", 0),
                    m.get("split", "train"),
                    m.get("loss_total"),
                    m.get("loss_mel"),
                    m.get("loss_dur"),
                    m.get("loss_kl"),
                    m.get("loss_gen"),
                    m.get("loss_disc"),
                    m.get("mcd_db"),
                    m.get("rtf"),
                    m.get("lr"),
                    json.dumps(m.get("extra", {}), ensure_ascii=False),
                ),
            )

    def get_run_metrics(self, run_id: str) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM run_metrics WHERE run_id = ? ORDER BY id ASC", (run_id,)
            ).fetchall()
            return [dict(r) for r in rows]

    def add_telemetry(self, run_id: str, t: dict[str, Any]) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO run_telemetry (run_id, ts, gpu_util, gpu_mem_used_mb, gpu_mem_total_mb,
                    gpu_temp_c, gpu_power_w, cpu_util, ram_used_gb, ram_total_gb)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    t.get("ts", _utc_ts()),
                    t.get("gpu_util"),
                    t.get("gpu_mem_used_mb"),
                    t.get("gpu_mem_total_mb"),
                    t.get("gpu_temp_c"),
                    t.get("gpu_power_w"),
                    t.get("cpu_util"),
                    t.get("ram_used_gb"),
                    t.get("ram_total_gb"),
                ),
            )

    def get_run_telemetry(self, run_id: str, limit: int = 1000) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM run_telemetry WHERE run_id = ? ORDER BY id DESC LIMIT ?",
                (run_id, limit),
            ).fetchall()
            return [dict(r) for r in reversed(rows)]

    def add_checkpoint(self, ckpt: dict[str, Any]) -> None:
        with self.connect() as conn:
            if ckpt.get("is_best"):
                conn.execute("UPDATE checkpoints SET is_best = 0 WHERE run_id = ?", (ckpt["run_id"],))
            conn.execute(
                """
                INSERT OR REPLACE INTO checkpoints (id, run_id, epoch, step, path, val_loss,
                    mcd_db, is_best, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ckpt["id"],
                    ckpt["run_id"],
                    ckpt["epoch"],
                    ckpt["step"],
                    ckpt["path"],
                    ckpt.get("val_loss"),
                    ckpt.get("mcd_db"),
                    1 if ckpt.get("is_best") else 0,
                    _utc_ts(),
                ),
            )

    def list_checkpoints(self, run_id: str | None = None) -> list[dict[str, Any]]:
        with self.connect() as conn:
            if run_id:
                rows = conn.execute(
                    "SELECT * FROM checkpoints WHERE run_id = ? ORDER BY step DESC", (run_id,)
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM checkpoints ORDER BY created_at DESC").fetchall()
            return [dict(r) for r in rows]

    def add_preview(self, preview: dict[str, Any]) -> dict[str, Any]:
        now = _utc_ts()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO previews (id, run_id, checkpoint_id, kind, text, wav_path,
                    duration_sec, rtf, mcd_db, ref_clip_id, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    preview["id"],
                    preview.get("run_id"),
                    preview.get("checkpoint_id"),
                    preview.get("kind", "custom"),
                    preview["text"],
                    preview["wav_path"],
                    preview.get("duration_sec", 0.0),
                    preview.get("rtf", 0.0),
                    preview.get("mcd_db"),
                    preview.get("ref_clip_id"),
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM previews WHERE id = ?", (preview["id"],)).fetchone()
            return dict(row)

    def list_previews(self, run_id: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        with self.connect() as conn:
            if run_id:
                rows = conn.execute(
                    "SELECT * FROM previews WHERE run_id = ? ORDER BY created_at DESC LIMIT ?",
                    (run_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM previews ORDER BY created_at DESC LIMIT ?", (limit,)
                ).fetchall()
            return [dict(r) for r in rows]
