"""SQLite persistence for KVKK-aware access logs and immutable chain-of-custody records."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import random
import sqlite3
from typing import Any


class ForensicDatabase:
    """Thread-safe SQLite repository for viewing sessions and forensic custody records."""

    def __init__(self, db_path: str | Path = "data/forensic_watermark.db", retention_days: int = 90) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.retention_days = retention_days
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS access_logs (
                    session_id INTEGER PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    document_id TEXT NOT NULL,
                    document_title TEXT NOT NULL,
                    page_count INTEGER NOT NULL,
                    engine_used TEXT NOT NULL,
                    created_at_utc TEXT NOT NULL,
                    retention_until_utc TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chain_of_custody (
                    case_id TEXT PRIMARY KEY,
                    evidence_filename TEXT NOT NULL,
                    evidence_sha256 TEXT NOT NULL,
                    evidence_size_bytes INTEGER NOT NULL,
                    analyst_id TEXT NOT NULL,
                    analyzed_at_utc TEXT NOT NULL,
                    corners_json TEXT NOT NULL,
                    analysis_params_json TEXT NOT NULL,
                    recovered_session_id INTEGER,
                    crc_valid INTEGER NOT NULL,
                    bch_errors_corrected INTEGER NOT NULL,
                    tiles_total INTEGER NOT NULL,
                    tiles_valid_consensus INTEGER NOT NULL,
                    confidence_score REAL NOT NULL,
                    theoretical_pfa REAL NOT NULL,
                    verdict TEXT NOT NULL,
                    matched_log_snapshot_json TEXT,
                    processing_time_ms REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS exam_distributions (
                    session_id INTEGER PRIMARY KEY,
                    batch_id TEXT NOT NULL,
                    exam_title TEXT NOT NULL,
                    course_code TEXT NOT NULL,
                    student_no TEXT NOT NULL,
                    student_name TEXT NOT NULL,
                    exam_room TEXT NOT NULL,
                    booklet_group TEXT NOT NULL,
                    output_filename TEXT NOT NULL,
                    created_at_utc TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS corporate_distributions (
                    session_id INTEGER PRIMARY KEY,
                    distribution_id TEXT NOT NULL,
                    download_token TEXT UNIQUE NOT NULL,
                    document_id TEXT NOT NULL,
                    document_title TEXT NOT NULL,
                    employee_name TEXT NOT NULL,
                    employee_email TEXT NOT NULL,
                    department TEXT NOT NULL,
                    pc_hostname TEXT NOT NULL,
                    pc_ip TEXT NOT NULL,
                    classification TEXT NOT NULL,
                    status TEXT NOT NULL,
                    download_count INTEGER NOT NULL DEFAULT 0,
                    last_downloaded_utc TEXT,
                    last_client_ip TEXT,
                    last_user_agent TEXT,
                    created_at_utc TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def allocate_unique_session_id(self) -> int:
        """Allocate a unique non-zero 24-bit session ID."""
        with self._connect() as conn:
            for _ in range(64):
                candidate = random.randint(1, (1 << 24) - 1)
                row = conn.execute(
                    "SELECT 1 FROM access_logs WHERE session_id = ?", (candidate,)
                ).fetchone()
                if row is None:
                    return candidate
        raise RuntimeError("Failed to allocate unique 24-bit session ID")

    def insert_access_log(
        self,
        session_id: int,
        user_id: str,
        document_id: str,
        document_title: str,
        page_count: int,
        engine_used: str,
    ) -> dict[str, Any]:
        now = datetime.now(timezone.utc)
        ret = now + timedelta(days=self.retention_days)
        record = {
            "session_id": int(session_id),
            "user_id": user_id.strip(),
            "document_id": document_id,
            "document_title": document_title,
            "page_count": int(page_count),
            "engine_used": engine_used,
            "created_at_utc": now.isoformat(),
            "retention_until_utc": ret.isoformat(),
        }
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO access_logs (
                    session_id, user_id, document_id, document_title,
                    page_count, engine_used, created_at_utc, retention_until_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record["session_id"],
                    record["user_id"],
                    record["document_id"],
                    record["document_title"],
                    record["page_count"],
                    record["engine_used"],
                    record["created_at_utc"],
                    record["retention_until_utc"],
                ),
            )
            conn.commit()
        return record

    def get_access_log(self, session_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM access_logs WHERE session_id = ?", (int(session_id),)
            ).fetchone()
            return dict(row) if row is not None else None

    def list_access_logs(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM access_logs ORDER BY created_at_utc DESC LIMIT ?", (int(limit),)
            ).fetchall()
            return [dict(r) for r in rows]

    def insert_custody_record(self, rec: dict[str, Any]) -> dict[str, Any]:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO chain_of_custody (
                    case_id, evidence_filename, evidence_sha256, evidence_size_bytes,
                    analyst_id, analyzed_at_utc, corners_json, analysis_params_json,
                    recovered_session_id, crc_valid, bch_errors_corrected,
                    tiles_total, tiles_valid_consensus, confidence_score,
                    theoretical_pfa, verdict, matched_log_snapshot_json, processing_time_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rec["case_id"],
                    rec["evidence_filename"],
                    rec["evidence_sha256"],
                    int(rec["evidence_size_bytes"]),
                    rec["analyst_id"],
                    rec["analyzed_at_utc"],
                    json.dumps(rec["corners"]),
                    json.dumps(rec["analysis_params"]),
                    rec["recovered_session_id"],
                    1 if rec["crc_valid"] else 0,
                    int(rec["bch_errors_corrected"]),
                    int(rec["tiles_total"]),
                    int(rec["tiles_valid_consensus"]),
                    float(rec["confidence_score"]),
                    float(rec["theoretical_pfa"]),
                    rec["verdict"],
                    json.dumps(rec["matched_log_snapshot"]) if rec["matched_log_snapshot"] else None,
                    float(rec["processing_time_ms"]),
                ),
            )
            conn.commit()
        return rec

    def _hydrate_custody_row(self, row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["crc_valid"] = bool(d["crc_valid"])
        d["corners"] = json.loads(d.pop("corners_json"))
        d["analysis_params"] = json.loads(d.pop("analysis_params_json"))
        snap = d.pop("matched_log_snapshot_json")
        d["matched_log_snapshot"] = json.loads(snap) if snap else None
        return d

    def list_custody_records(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM chain_of_custody ORDER BY analyzed_at_utc DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
            return [self._hydrate_custody_row(r) for r in rows]

    def get_custody_record(self, case_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM chain_of_custody WHERE case_id = ?", (case_id,)
            ).fetchone()
            return self._hydrate_custody_row(row) if row is not None else None

    def insert_exam_distribution(self, rec: dict[str, Any]) -> dict[str, Any]:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO exam_distributions (
                    session_id, batch_id, exam_title, course_code,
                    student_no, student_name, exam_room, booklet_group,
                    output_filename, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    int(rec["session_id"]),
                    rec["batch_id"],
                    rec["exam_title"],
                    rec["course_code"],
                    rec["student_no"],
                    rec["student_name"],
                    rec["exam_room"],
                    rec["booklet_group"],
                    rec["output_filename"],
                    rec["created_at_utc"],
                ),
            )
            conn.commit()
        return rec

    def get_exam_distribution(self, session_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM exam_distributions WHERE session_id = ?", (int(session_id),)
            ).fetchone()
            return dict(row) if row is not None else None

    def list_exam_distributions(self, limit: int = 200, batch_id: str | None = None) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if batch_id:
                rows = conn.execute(
                    "SELECT * FROM exam_distributions WHERE batch_id = ? ORDER BY created_at_utc DESC, student_no ASC LIMIT ?",
                    (batch_id, int(limit)),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM exam_distributions ORDER BY created_at_utc DESC, student_no ASC LIMIT ?",
                    (int(limit),),
                ).fetchall()
            return [dict(r) for r in rows]

    def insert_corporate_distribution(self, rec: dict[str, Any]) -> dict[str, Any]:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO corporate_distributions (
                    session_id, distribution_id, download_token, document_id,
                    document_title, employee_name, employee_email, department,
                    pc_hostname, pc_ip, classification, status, download_count,
                    last_downloaded_utc, last_client_ip, last_user_agent, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    int(rec["session_id"]),
                    rec["distribution_id"],
                    rec["download_token"],
                    rec["document_id"],
                    rec["document_title"],
                    rec["employee_name"],
                    rec["employee_email"],
                    rec["department"],
                    rec["pc_hostname"],
                    rec["pc_ip"],
                    rec["classification"],
                    rec.get("status", "PENDING"),
                    int(rec.get("download_count", 0)),
                    rec.get("last_downloaded_utc"),
                    rec.get("last_client_ip"),
                    rec.get("last_user_agent"),
                    rec["created_at_utc"],
                ),
            )
            conn.commit()
        return rec

    def get_corporate_distribution(self, session_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM corporate_distributions WHERE session_id = ?", (int(session_id),)
            ).fetchone()
            return dict(row) if row is not None else None

    def get_corporate_by_token(self, token: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM corporate_distributions WHERE download_token = ?", (token,)
            ).fetchone()
            return dict(row) if row is not None else None

    def record_corporate_download(self, token: str, client_ip: str, user_agent: str) -> dict[str, Any] | None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE corporate_distributions
                SET status = 'DOWNLOADED',
                    download_count = download_count + 1,
                    last_downloaded_utc = ?,
                    last_client_ip = ?,
                    last_user_agent = ?
                WHERE download_token = ?
                """,
                (now, client_ip, user_agent[:240], token),
            )
            conn.commit()
            row = conn.execute(
                "SELECT * FROM corporate_distributions WHERE download_token = ?", (token,)
            ).fetchone()
            return dict(row) if row is not None else None

    def list_corporate_distributions(self, limit: int = 200) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM corporate_distributions ORDER BY created_at_utc DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_enriched_attribution(self, session_id: int) -> dict[str, Any] | None:
        access_log = self.get_access_log(session_id)
        exam_rec = self.get_exam_distribution(session_id)
        corp_rec = self.get_corporate_distribution(session_id)
        if access_log is None and exam_rec is None and corp_rec is None:
            return None
        if exam_rec is not None:
            attr_type = "EXAM"
        elif corp_rec is not None:
            attr_type = "CORPORATE"
        else:
            attr_type = "STANDARD"
        return {
            "type": attr_type,
            "access_log": access_log,
            "exam_record": exam_rec,
            "corporate_record": corp_rec,
        }
