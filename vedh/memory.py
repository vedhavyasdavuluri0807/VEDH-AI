"""SQLite-based persistent episodic memory for VEDH-AI.

IMPORTANT DISTINCTION:
Storing observations, decisions, outcomes, and rewards in SQLite provides
persistent episodic history and retrieval. It does NOT modify neural network
weights or perform model training.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class MemoryEntry:
    """Single episodic transition stored in SQLite."""

    id: int
    episode_id: str
    step: int
    timestamp: str
    goal: str
    observation: str
    action: str
    confidence: float
    outcome: str
    reward: float
    done: bool


class EpisodicMemory:
    """Local SQLite persistent memory store with configurable capacity."""

    modifies_weights: bool = False

    def __init__(self, db_path: str | Path = "logs/vedh_memory.sqlite", max_records: int = 10000) -> None:
        if max_records <= 0:
            raise ValueError(f"max_records must be positive, got {max_records}")
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.max_records = max_records
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS episodes (
                    episode_id TEXT PRIMARY KEY,
                    scenario_id TEXT,
                    goal TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    ended_at TEXT,
                    success INTEGER DEFAULT 0,
                    total_reward REAL DEFAULT 0.0,
                    steps_taken INTEGER DEFAULT 0,
                    metadata_json TEXT
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS transitions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    episode_id TEXT NOT NULL,
                    step INTEGER NOT NULL,
                    timestamp TEXT NOT NULL,
                    goal TEXT NOT NULL,
                    observation TEXT NOT NULL,
                    action TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    outcome TEXT NOT NULL,
                    reward REAL NOT NULL,
                    done INTEGER NOT NULL,
                    FOREIGN KEY (episode_id) REFERENCES episodes(episode_id)
                )
                """
            )
            conn.commit()

    @staticmethod
    def _utc_now() -> str:
        return datetime.now(timezone.utc).isoformat()

    def start_episode(
        self,
        episode_id: str,
        goal: str,
        scenario_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO episodes
                (episode_id, scenario_id, goal, started_at, ended_at, success, total_reward, steps_taken, metadata_json)
                VALUES (?, ?, ?, ?, NULL, 0, 0.0, 0, ?)
                """,
                (
                    episode_id,
                    scenario_id,
                    goal,
                    self._utc_now(),
                    json.dumps(metadata or {}),
                ),
            )
            conn.commit()

    def record_step(
        self,
        episode_id: str,
        step: int,
        goal: str,
        observation: str,
        action: str,
        confidence: float,
        outcome: str,
        reward: float,
        done: bool,
    ) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO transitions
                (episode_id, step, timestamp, goal, observation, action, confidence, outcome, reward, done)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    episode_id,
                    int(step),
                    self._utc_now(),
                    goal,
                    observation,
                    action,
                    float(confidence),
                    outcome,
                    float(reward),
                    1 if done else 0,
                ),
            )
            row_id = int(cur.lastrowid)
            conn.commit()
        self.prune_if_needed()
        return row_id

    def finish_episode(
        self,
        episode_id: str,
        success: bool,
        total_reward: float,
        steps_taken: int,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE episodes
                SET ended_at = ?, success = ?, total_reward = ?, steps_taken = ?
                WHERE episode_id = ?
                """,
                (
                    self._utc_now(),
                    1 if success else 0,
                    float(total_reward),
                    int(steps_taken),
                    episode_id,
                ),
            )
            conn.commit()

    def prune_if_needed(self) -> int:
        """Delete oldest transition rows if total exceeds `max_records`."""
        with self._connect() as conn:
            total = conn.execute("SELECT COUNT(*) FROM transitions").fetchone()[0]
            excess = int(total) - self.max_records
            if excess <= 0:
                return 0
            conn.execute(
                """
                DELETE FROM transitions
                WHERE id IN (
                    SELECT id FROM transitions ORDER BY id ASC LIMIT ?
                )
                """,
                (excess,),
            )
            conn.commit()
            return excess

    def count_records(self) -> Dict[str, int]:
        with self._connect() as conn:
            ep_count = int(conn.execute("SELECT COUNT(*) FROM episodes").fetchone()[0])
            tr_count = int(conn.execute("SELECT COUNT(*) FROM transitions").fetchone()[0])
        return {"episodes": ep_count, "transitions": tr_count}

    def get_episode_history(self, episode_id: str) -> List[MemoryEntry]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM transitions
                WHERE episode_id = ?
                ORDER BY step ASC, id ASC
                """,
                (episode_id,),
            ).fetchall()
        return [
            MemoryEntry(
                id=int(r["id"]),
                episode_id=str(r["episode_id"]),
                step=int(r["step"]),
                timestamp=str(r["timestamp"]),
                goal=str(r["goal"]),
                observation=str(r["observation"]),
                action=str(r["action"]),
                confidence=float(r["confidence"]),
                outcome=str(r["outcome"]),
                reward=float(r["reward"]),
                done=bool(r["done"]),
            )
            for r in rows
        ]

    def query_recent(
        self,
        limit: int = 20,
        goal_substring: Optional[str] = None,
    ) -> List[MemoryEntry]:
        with self._connect() as conn:
            if goal_substring:
                rows = conn.execute(
                    """
                    SELECT * FROM transitions
                    WHERE goal LIKE ?
                    ORDER BY id DESC LIMIT ?
                    """,
                    (f"%{goal_substring}%", int(limit)),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM transitions
                    ORDER BY id DESC LIMIT ?
                    """,
                    (int(limit),),
                ).fetchall()
        return [
            MemoryEntry(
                id=int(r["id"]),
                episode_id=str(r["episode_id"]),
                step=int(r["step"]),
                timestamp=str(r["timestamp"]),
                goal=str(r["goal"]),
                observation=str(r["observation"]),
                action=str(r["action"]),
                confidence=float(r["confidence"]),
                outcome=str(r["outcome"]),
                reward=float(r["reward"]),
                done=bool(r["done"]),
            )
            for r in rows
        ]

    def get_episodes(self, limit: int = 20) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM episodes ORDER BY started_at DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        return [dict(r) for r in rows]

    def clear(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM transitions")
            conn.execute("DELETE FROM episodes")
            conn.commit()

