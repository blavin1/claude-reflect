#!/usr/bin/env python3
"""Tests for agent-stalker database extraction (stalker_source.py)."""
import json
import sqlite3
import sys
import tempfile
import time
import unittest
from pathlib import Path

# Add scripts directory to path
sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

import stalker_source
from stalker_source import (
    check_availability,
    extract_all,
    fetch_corrections,
    fetch_tool_errors,
    fetch_pivots,
    fetch_triage,
    open_readonly,
)

NOW_MS = int(time.time() * 1000)
OLD_MS = NOW_MS - 90 * 86400 * 1000  # 90 days ago

PROJECT = "/Users/test/myapp"
OTHER_PROJECT = "/Users/test/otherapp"


def build_fixture_db(path: Path, with_semantic: bool = False) -> None:
    """Create a database matching agent-stalker's schema (v1-v7 subset)."""
    conn = sqlite3.connect(str(path))
    conn.executescript("""
        CREATE TABLE sessions (
            id TEXT PRIMARY KEY, cwd TEXT, permission_mode TEXT, model TEXT,
            agent_type TEXT, team_name TEXT, teammate_name TEXT,
            started_at INTEGER, ended_at INTEGER, end_reason TEXT,
            archived_at INTEGER, transcript_path TEXT
        );
        CREATE TABLE events (
            id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT,
            hook_event_name TEXT, agent_id TEXT, agent_type TEXT,
            team_name TEXT, teammate_name TEXT, timestamp INTEGER,
            tool_name TEXT, tool_use_id TEXT, data TEXT
        );
    """)
    conn.execute(
        "INSERT INTO sessions (id, cwd, started_at) VALUES (?, ?, ?)",
        ("sess-1", PROJECT, NOW_MS),
    )
    conn.execute(
        "INSERT INTO sessions (id, cwd, started_at) VALUES (?, ?, ?)",
        ("sess-2", OTHER_PROJECT, NOW_MS),
    )

    def add_event(session_id, hook, ts, tool_name=None, data=None):
        conn.execute(
            "INSERT INTO events (session_id, hook_event_name, timestamp, tool_name, data) "
            "VALUES (?, ?, ?, ?, ?)",
            (session_id, hook, ts, tool_name, json.dumps(data) if data else None),
        )

    # Correction in this project (matches "no, use X" pattern)
    add_event("sess-1", "UserPromptSubmit", NOW_MS,
              data={"prompt": "no, use the staging endpoint not production"})
    # Non-correction prompt (should be filtered)
    add_event("sess-1", "UserPromptSubmit", NOW_MS,
              data={"prompt": "what time is it?"})
    # Correction in ANOTHER project (filtered out by --project)
    add_event("sess-2", "UserPromptSubmit", NOW_MS,
              data={"prompt": "no, use tabs not spaces"})
    # Correction outside the --days window (filtered out)
    add_event("sess-1", "UserPromptSubmit", OLD_MS,
              data={"prompt": "remember: always run the linter"})

    # Repeated tool failure (3x same shape, digits vary) + a one-off
    for port in (5432, 5433, 5434):
        add_event("sess-1", "PostToolUseFailure", NOW_MS, tool_name="Bash",
                  data={"error": f"Connection refused to localhost:{port}"})
    add_event("sess-1", "PostToolUseFailure", NOW_MS, tool_name="Read",
              data={"error": "File does not exist"})

    if with_semantic:
        conn.executescript("""
            CREATE TABLE semantic_sentiment (
                id INTEGER PRIMARY KEY AUTOINCREMENT, source_kind TEXT,
                event_id INTEGER, session_id TEXT, score REAL, label TEXT,
                timestamp INTEGER
            );
            CREATE TABLE semantic_error_clusters (
                cluster_id INTEGER PRIMARY KEY, label TEXT, exemplar TEXT,
                size INTEGER, session_spread INTEGER
            );
            CREATE TABLE semantic_error_assignments (
                id INTEGER PRIMARY KEY AUTOINCREMENT, event_id INTEGER,
                session_id TEXT, cluster_id INTEGER
            );
            CREATE TABLE semantic_pivot_signals (
                id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT,
                window_start INTEGER, window_end INTEGER, confidence REAL,
                evidence TEXT
            );
            CREATE TABLE semantic_session_triage (
                session_id TEXT PRIMARY KEY,
                status TEXT NOT NULL DEFAULT 'flagged', pain_score INTEGER,
                summary TEXT, root_cause TEXT, flagged_at INTEGER,
                analyzed_at INTEGER
            );
        """)
        # Frustrated sentiment on the first correction (event id 1)
        conn.execute(
            "INSERT INTO semantic_sentiment (source_kind, event_id, session_id, score, label, timestamp) "
            "VALUES ('user_prompt', 1, 'sess-1', -0.8, 'negative', ?)", (NOW_MS,)
        )
        # One error cluster covering the 3 connection failures
        conn.execute(
            "INSERT INTO semantic_error_clusters (cluster_id, label, exemplar, size, session_spread) "
            "VALUES (1, 'postgres connection refused', 'Connection refused to localhost:5432', 3, 1)"
        )
        for event_id in (5, 6, 7):
            conn.execute(
                "INSERT INTO semantic_error_assignments (event_id, session_id, cluster_id) "
                "VALUES (?, 'sess-1', 1)", (event_id,)
            )
        conn.execute(
            "INSERT INTO semantic_pivot_signals (session_id, window_start, window_end, confidence, evidence) "
            "VALUES ('sess-1', ?, ?, 0.85, 'That approach failed, let me try connecting via the socket instead')",
            (NOW_MS - 1000, NOW_MS),
        )
        conn.execute(
            "INSERT INTO semantic_session_triage (session_id, status, pain_score, summary, root_cause, flagged_at) "
            "VALUES ('sess-1', 'analyzed', 72, 'DB connection thrash', 'Postgres not running locally', ?)",
            (NOW_MS,),
        )

    conn.commit()
    conn.close()


class StalkerSourceTestCase(unittest.TestCase):
    """Base: build fixture DBs in a temp dir."""

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_core = Path(self.tmpdir.name) / "core.db"
        self.db_full = Path(self.tmpdir.name) / "full.db"
        build_fixture_db(self.db_core, with_semantic=False)
        build_fixture_db(self.db_full, with_semantic=True)

    def tearDown(self):
        self.tmpdir.cleanup()


class TestAvailability(StalkerSourceTestCase):
    def test_missing_db(self):
        status = check_availability(Path(self.tmpdir.name) / "nope.db")
        self.assertFalse(status["available"])

    def test_core_db(self):
        status = check_availability(self.db_core)
        self.assertTrue(status["available"])
        self.assertFalse(status["semantic_sentiment"])
        self.assertEqual(status["session_count"], 2)

    def test_full_db(self):
        status = check_availability(self.db_full)
        self.assertTrue(status["available"])
        self.assertTrue(status["semantic_sentiment"])
        self.assertTrue(status["semantic_error_clusters"])
        self.assertTrue(status["semantic_pivot_signals"])

    def test_non_sqlite_file(self):
        bogus = Path(self.tmpdir.name) / "bogus.db"
        bogus.write_text("not a database")
        status = check_availability(bogus)
        self.assertFalse(status["available"])


class TestCorrections(StalkerSourceTestCase):
    def test_project_and_days_filtering(self):
        conn = open_readonly(self.db_core)
        try:
            items = fetch_corrections(conn, PROJECT, days=30)
        finally:
            conn.close()
        # Only the recent, in-project correction survives; the question,
        # other-project, and 90-day-old prompts are excluded.
        self.assertEqual(len(items), 1)
        item = items[0]
        self.assertIn("staging endpoint", item["message"])
        self.assertEqual(item["source"], "agent-stalker")
        self.assertEqual(item["session_id"], "sess-1")
        self.assertGreater(item["confidence"], 0)
        self.assertNotIn("sentiment_score", item)

    def test_old_items_included_without_days_filter(self):
        conn = open_readonly(self.db_core)
        try:
            items = fetch_corrections(conn, PROJECT, days=None)
        finally:
            conn.close()
        messages = [i["message"] for i in items]
        self.assertTrue(any("linter" in m for m in messages))

    def test_sentiment_boost(self):
        conn = open_readonly(self.db_full)
        try:
            boosted = fetch_corrections(conn, PROJECT, days=30)
        finally:
            conn.close()
        conn = open_readonly(self.db_core)
        try:
            plain = fetch_corrections(conn, PROJECT, days=30)
        finally:
            conn.close()
        self.assertEqual(boosted[0]["sentiment_score"], -0.8)
        self.assertGreater(boosted[0]["confidence"], plain[0]["confidence"])
        self.assertLessEqual(boosted[0]["confidence"], stalker_source.CONFIDENCE_CAP)


class TestToolErrors(StalkerSourceTestCase):
    def test_fallback_grouping_normalizes_digits(self):
        conn = open_readonly(self.db_core)
        try:
            errors = fetch_tool_errors(conn, PROJECT, days=30, min_count=2)
        finally:
            conn.close()
        # 3 connection-refused errors (different ports) group together;
        # the one-off Read error is below min_count.
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0]["count"], 3)
        self.assertEqual(errors[0]["source"], "agent-stalker-events")
        self.assertEqual(errors[0]["confidence"], 0.85)
        self.assertTrue(errors[0]["sample_errors"])

    def test_empty_cluster_tables_fall_back_to_raw_events(self):
        # agent-stalker's migration 7 creates the semantic_* tables empty at
        # DB init; they only fill when the analysis sidecar runs. Empty
        # tables must not shadow the raw-event fallback.
        db_empty_semantic = Path(self.tmpdir.name) / "empty-semantic.db"
        build_fixture_db(db_empty_semantic, with_semantic=False)
        conn = sqlite3.connect(str(db_empty_semantic))
        conn.executescript("""
            CREATE TABLE semantic_error_clusters (
                cluster_id INTEGER PRIMARY KEY, label TEXT, exemplar TEXT,
                size INTEGER, session_spread INTEGER
            );
            CREATE TABLE semantic_error_assignments (
                id INTEGER PRIMARY KEY AUTOINCREMENT, event_id INTEGER,
                session_id TEXT, cluster_id INTEGER
            );
        """)
        conn.commit()
        conn.close()

        conn = open_readonly(db_empty_semantic)
        try:
            errors = fetch_tool_errors(conn, PROJECT, days=30, min_count=2)
        finally:
            conn.close()
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0]["source"], "agent-stalker-events")
        self.assertEqual(errors[0]["count"], 3)

    def test_semantic_clusters_preferred(self):
        conn = open_readonly(self.db_full)
        try:
            errors = fetch_tool_errors(conn, PROJECT, days=30, min_count=2)
        finally:
            conn.close()
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0]["source"], "agent-stalker-clusters")
        self.assertEqual(errors[0]["error_type"], "postgres connection refused")
        self.assertEqual(errors[0]["count"], 3)


class TestPivotsAndTriage(StalkerSourceTestCase):
    def test_pivots_absent_without_sidecar(self):
        conn = open_readonly(self.db_core)
        try:
            self.assertEqual(fetch_pivots(conn, PROJECT, days=30), [])
            self.assertEqual(fetch_triage(conn, PROJECT), [])
        finally:
            conn.close()

    def test_pivots_and_triage_present(self):
        conn = open_readonly(self.db_full)
        try:
            pivots = fetch_pivots(conn, PROJECT, days=30)
            triage = fetch_triage(conn, PROJECT)
        finally:
            conn.close()
        self.assertEqual(len(pivots), 1)
        self.assertIn("socket instead", pivots[0]["evidence"])
        self.assertEqual(len(triage), 1)
        self.assertEqual(triage[0]["pain_score"], 72)

    def test_other_project_excluded(self):
        conn = open_readonly(self.db_full)
        try:
            pivots = fetch_pivots(conn, OTHER_PROJECT, days=30)
        finally:
            conn.close()
        self.assertEqual(pivots, [])


class TestExtractAll(StalkerSourceTestCase):
    def test_missing_db_returns_empty_document(self):
        result = extract_all(Path(self.tmpdir.name) / "nope.db", PROJECT, 30, 2)
        self.assertFalse(result["status"]["available"])
        self.assertEqual(result["corrections"], [])
        self.assertEqual(result["tool_errors"], [])

    def test_full_document(self):
        result = extract_all(self.db_full, PROJECT, 30, 2)
        self.assertTrue(result["status"]["available"])
        self.assertEqual(len(result["corrections"]), 1)
        self.assertEqual(len(result["tool_errors"]), 1)
        self.assertEqual(len(result["pivots"]), 1)
        self.assertEqual(len(result["triage"]), 1)
        # Whole document must be JSON-serializable (consumed by /reflect)
        json.dumps(result)


if __name__ == "__main__":
    unittest.main()
