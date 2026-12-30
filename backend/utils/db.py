"""SQLite persistence for inspection history (images and videos)."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Dict, List, Optional

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
DB_PATH = ROOT_DIR / "backend" / "data" / "inspections.db"


def get_conn() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with get_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS inspections (
                inspection_id TEXT PRIMARY KEY,
                timestamp TEXT NOT NULL,
                input_type TEXT NOT NULL,
                filename TEXT NOT NULL,
                predicted_class TEXT NOT NULL,
                confidence REAL NOT NULL,
                is_uncertain INTEGER NOT NULL,
                status TEXT NOT NULL,
                priority TEXT NOT NULL,
                processing_time_ms REAL NOT NULL,
                report_url TEXT,
                payload_json TEXT NOT NULL
            )
            """
        )
        conn.commit()


def save_inspection(record: dict, report_url: Optional[str] = None) -> None:
    init_db()
    if record["input_type"] == "video":
        pred_cls = record["dominant_class"]
        conf = float(record["mean_confidence"])
        is_unc = 1 if record["uncertain_frames_count"] > record["sampled_frames_count"] * 0.4 else 0
        status = "Frame-Based Summary"
        priority = record["overall_priority"]
        proc_ms = float(record["processing_time_sec"]) * 1000.0
    else:
        pred_cls = record["predicted_class"]
        conf = float(record["confidence"])
        is_unc = 1 if record["is_uncertain"] else 0
        status = record["status"]
        priority = record["priority"]
        proc_ms = float(record["processing_time_ms"])

    with get_conn() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO inspections (
                inspection_id, timestamp, input_type, filename,
                predicted_class, confidence, is_uncertain, status,
                priority, processing_time_ms, report_url, payload_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record["inspection_id"],
                record["timestamp"],
                record["input_type"],
                record["filename"],
                pred_cls,
                conf,
                is_unc,
                status,
                priority,
                proc_ms,
                report_url,
                json.dumps(record),
            ),
        )
        conn.commit()


def update_report_url(inspection_id: str, report_url: str) -> None:
    init_db()
    with get_conn() as conn:
        conn.execute(
            "UPDATE inspections SET report_url = ? WHERE inspection_id = ?",
            (report_url, inspection_id),
        )
        conn.commit()


def list_inspections(limit: int = 100) -> List[dict]:
    init_db()
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT inspection_id, timestamp, input_type, filename,
                   predicted_class, confidence, is_uncertain, status,
                   priority, processing_time_ms, report_url
            FROM inspections
            ORDER BY timestamp DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [
        {
            "inspection_id": r["inspection_id"],
            "timestamp": r["timestamp"],
            "input_type": r["input_type"],
            "filename": r["filename"],
            "predicted_class": r["predicted_class"],
            "confidence": round(float(r["confidence"]), 4),
            "is_uncertain": bool(r["is_uncertain"]),
            "status": r["status"],
            "priority": r["priority"],
            "processing_time_ms": round(float(r["processing_time_ms"]), 2),
            "report_url": r["report_url"],
        }
        for r in rows
    ]


def get_inspection(inspection_id: str) -> Optional[dict]:
    init_db()
    with get_conn() as conn:
        row = conn.execute(
            "SELECT payload_json, report_url FROM inspections WHERE inspection_id = ?",
            (inspection_id,),
        ).fetchone()
    if not row:
        return None
    data = json.loads(row["payload_json"])
    data["report_url"] = row["report_url"]
    return data


def delete_inspection(inspection_id: str) -> bool:
    init_db()
    with get_conn() as conn:
        cur = conn.execute("DELETE FROM inspections WHERE inspection_id = ?", (inspection_id,))
        conn.commit()
        return cur.rowcount > 0


def get_dashboard_stats(class_names: List[str]) -> Dict:
    init_db()
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT input_type, predicted_class, priority, is_uncertain, confidence FROM inspections"
        ).fetchall()

    total = len(rows)
    images = sum(1 for r in rows if r["input_type"] == "image")
    videos = sum(1 for r in rows if r["input_type"] == "video")
    uncertain = sum(1 for r in rows if r["is_uncertain"])

    class_dist = {c: 0 for c in class_names}
    priority_dist = {"Low": 0, "Medium": 0, "High": 0}
    for r in rows:
        cls = r["predicted_class"]
        if cls in class_dist:
            class_dist[cls] += 1
        p = r["priority"]
        if p in priority_dist:
            priority_dist[p] += 1

    return {
        "total_inspections": total,
        "total_images_processed": images,
        "total_videos_processed": videos,
        "uncertain_predictions": uncertain,
        "class_distribution": class_dist,
        "priority_distribution": priority_dist,
    }
