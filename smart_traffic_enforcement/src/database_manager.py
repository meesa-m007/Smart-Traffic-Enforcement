# src/database_manager.py
# ============================================================
#  SQLite Database Manager
#  Thread-safe singleton for all violation persistence
# ============================================================
import sqlite3
import threading
import uuid
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Optional

import pandas as pd
from loguru import logger

from config.settings import DB_PATH, VIOLATIONS_IMG


class DatabaseManager:
    """Thread-safe SQLite manager using connection-per-thread pattern."""

    _lock = threading.Lock()

    def __init__(self, db_path: Path = DB_PATH):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        VIOLATIONS_IMG.mkdir(parents=True, exist_ok=True)
        self._init_schema()
        logger.info(f"DatabaseManager initialised → {self.db_path}")

    # ── Internal helpers ─────────────────────────────────────

    def _connect(self) -> sqlite3.Connection:
        """Create a new connection (one per thread)."""
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")   # concurrent read + write
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    def _init_schema(self):
        """Create tables on first run."""
        ddl = """
        CREATE TABLE IF NOT EXISTS violations (
            violation_id   TEXT PRIMARY KEY,
            vehicle_type   TEXT,
            plate_text     TEXT,
            speed_kmh      REAL,
            seatbelt_status TEXT CHECK(seatbelt_status IN ('Worn','Not Worn','Unknown')),
            image_path     TEXT,
            timestamp      TEXT,
            track_id       INTEGER,
            confidence     REAL
        );

        CREATE INDEX IF NOT EXISTS idx_timestamp ON violations(timestamp);
        CREATE INDEX IF NOT EXISTS idx_plate     ON violations(plate_text);
        """
        with self._lock:
            conn = self._connect()
            try:
                conn.executescript(ddl)
                conn.commit()
            finally:
                conn.close()

    # ── Public API ───────────────────────────────────────────

    def insert_violation(
        self,
        vehicle_type: str,
        plate_text: str,
        speed_kmh: float,
        seatbelt_status: str,
        image_path: str,
        track_id: int = -1,
        confidence: float = 0.0,
    ) -> str:
        """Insert one violation record. Returns the generated violation_id."""
        vid = f"VIO-{datetime.now().strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:6].upper()}"
        ts  = datetime.now().isoformat(sep=" ", timespec="seconds")

        sql = """
        INSERT INTO violations
            (violation_id, vehicle_type, plate_text, speed_kmh,
             seatbelt_status, image_path, timestamp, track_id, confidence)
        VALUES (?,?,?,?,?,?,?,?,?)
        """
        params = (vid, vehicle_type, plate_text, speed_kmh,
                  seatbelt_status, image_path, ts, track_id, confidence)

        with self._lock:
            conn = self._connect()
            try:
                conn.execute(sql, params)
                conn.commit()
                logger.success(f"Violation saved → {vid} | Plate: {plate_text}")
            except sqlite3.IntegrityError as e:
                logger.error(f"DB insert failed: {e}")
            finally:
                conn.close()

        return vid

    def fetch_all(self) -> pd.DataFrame:
        """Return all violations as a Pandas DataFrame."""
        conn = self._connect()
        try:
            df = pd.read_sql_query(
                "SELECT * FROM violations ORDER BY timestamp DESC", conn
            )
        finally:
            conn.close()
        return df

    def fetch_recent(self, limit: int = 50) -> pd.DataFrame:
        conn = self._connect()
        try:
            df = pd.read_sql_query(
                f"SELECT * FROM violations ORDER BY timestamp DESC LIMIT {limit}", conn
            )
        finally:
            conn.close()
        return df

    def get_stats(self) -> Dict:
        """Quick dashboard stats."""
        conn = self._connect()
        try:
            cur = conn.execute("""
                SELECT
                    COUNT(*)                                   AS total,
                    ROUND(AVG(speed_kmh), 1)                  AS avg_speed,
                    ROUND(MAX(speed_kmh), 1)                  AS max_speed,
                    SUM(CASE WHEN seatbelt_status='Not Worn'
                             THEN 1 ELSE 0 END)               AS no_seatbelt,
                    SUM(CASE WHEN speed_kmh > 60
                             THEN 1 ELSE 0 END)               AS overspeeding
                FROM violations
            """)
            row = cur.fetchone()
            return dict(row) if row else {}
        finally:
            conn.close()

    def export_csv(self, path: Path) -> Path:
        df = self.fetch_all()
        df.to_csv(path, index=False)
        logger.info(f"CSV exported → {path}")
        return path

    def delete_violation(self, violation_id: str) -> bool:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    "DELETE FROM violations WHERE violation_id=?", (violation_id,)
                )
                conn.commit()
                return True
            except Exception as e:
                logger.error(f"Delete failed: {e}")
                return False
            finally:
                conn.close()
