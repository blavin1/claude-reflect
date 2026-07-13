#!/usr/bin/env python3
"""Extract learnings from an agent-stalker SQLite database.

agent-stalker (https://github.com/ehartye/agent-stalker) is a passive
observability plugin that records Claude Code hook events into SQLite at
~/.claude/agent-stalker.db. When present, it is a better source for
/reflect --scan-history than raw session JSONL files:

- It survives Claude Code's transcript cleanup (default 30 days), so
  history scans are not limited by transcript retention.
- UserPromptSubmit events are real user prompts only — no isMeta
  command-expansion false positives to filter.
- PostToolUseFailure events give tool errors directly, without re-parsing
  megabytes of JSONL per run.
- If the optional analysis sidecar has run, semantic_sentiment provides a
  per-message frustration score (used to boost correction confidence),
  semantic_error_clusters groups related errors better than string
  normalization, and semantic_pivot_signals surfaces "that didn't work,
  trying another approach" moments as guardrail candidates.

What it can NOT provide: tool rejections (user denials with feedback).
agent-stalker has no hook for those, so /reflect must still scan session
transcripts for "user said:" rejections.

Cross-platform compatible (Windows, macOS, Linux). Stdlib only.

Usage:
    python stalker_source.py --check
    python stalker_source.py --project <project-dir> [--days N] [--json]

Options:
    --check             Print availability status as JSON and exit
    --project DIR       Project directory (matches sessions.cwd)
    --days N            Only include events from the last N days (default: 30)
    --min-count N       Minimum occurrences for tool error patterns (default: 2)
    --db PATH           Override database path (default: ~/.claude/agent-stalker.db,
                        or $AGENT_STALKER_DB if set)
    --json              Output as JSON instead of human-readable format
"""
import sys
import os
import re
import json
import sqlite3
import argparse
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from lib.reflect_utils import (
    detect_patterns,
    get_claude_dir,
    TOOL_ERROR_EXCLUDE_PATTERNS,
    PROJECT_SPECIFIC_ERROR_PATTERNS,
)

# Sentiment: the analysis sidecar stores VADER-style scores in [-1, 1];
# negative = frustration. A frustrated correction is a stronger learning
# signal, so boost confidence proportionally (capped).
SENTIMENT_BOOST_MAX = 0.10
CONFIDENCE_CAP = 0.95


def get_stalker_db_path() -> Path:
    """Return the agent-stalker database path (env override supported)."""
    env_path = os.environ.get("AGENT_STALKER_DB")
    if env_path:
        return Path(env_path).expanduser()
    return get_claude_dir() / "agent-stalker.db"


def open_readonly(db_path: Path) -> sqlite3.Connection:
    """Open the database read-only so we never disturb the tracker's WAL."""
    uri = f"file:{db_path.as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=5.0)
    conn.row_factory = sqlite3.Row
    return conn


def table_exists(conn: sqlite3.Connection, name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)
    ).fetchone()
    return row is not None


def check_availability(db_path: Path) -> Dict[str, Any]:
    """Report whether the DB exists and which optional features are usable."""
    status: Dict[str, Any] = {
        "available": False,
        "db_path": str(db_path),
        "semantic_sentiment": False,
        "semantic_error_clusters": False,
        "semantic_pivot_signals": False,
        "session_count": 0,
    }
    if not db_path.exists():
        return status
    try:
        conn = open_readonly(db_path)
    except sqlite3.Error:
        return status
    try:
        # Connect is lazy — a corrupt/non-SQLite file only fails on first query
        if not (table_exists(conn, "sessions") and table_exists(conn, "events")):
            return status
        status["available"] = True
        status["semantic_sentiment"] = table_exists(conn, "semantic_sentiment")
        status["semantic_error_clusters"] = table_exists(conn, "semantic_error_clusters")
        status["semantic_pivot_signals"] = table_exists(conn, "semantic_pivot_signals")
        status["session_count"] = conn.execute(
            "SELECT COUNT(*) FROM sessions"
        ).fetchone()[0]
    except sqlite3.Error:
        status["available"] = False
    finally:
        conn.close()
    return status


def _project_session_ids(
    conn: sqlite3.Connection, project_dir: Optional[str]
) -> Optional[List[str]]:
    """Session ids whose cwd is the project dir or a subdirectory of it.

    Returns None when no project filter was requested (= all sessions).
    """
    if not project_dir:
        return None
    project = str(Path(project_dir).expanduser().resolve())
    rows = conn.execute("SELECT id, cwd FROM sessions WHERE cwd IS NOT NULL").fetchall()
    ids = []
    for row in rows:
        cwd = row["cwd"]
        if cwd == project or cwd.startswith(project + os.sep) or cwd.startswith(project + "/"):
            ids.append(row["id"])
    return ids


def _cutoff_ms(days: Optional[int]) -> int:
    """Epoch-milliseconds cutoff (agent-stalker stores Date.now() values)."""
    if not days:
        return 0
    return int((time.time() - days * 86400) * 1000)


def _epoch_ms_to_iso(ms: Optional[int]) -> str:
    if not ms:
        return ""
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).isoformat()


def _in_clause(ids: List[str]):
    """Build a parameterized IN (...) clause for a list of session ids."""
    placeholders = ",".join("?" for _ in ids)
    return f"({placeholders})", list(ids)


def _sentiment_by_event(conn: sqlite3.Connection, event_ids: List[int]) -> Dict[int, float]:
    """Map event_id -> sentiment score, when the sidecar has run."""
    if not event_ids or not table_exists(conn, "semantic_sentiment"):
        return {}
    clause, params = _in_clause([str(i) for i in event_ids])
    rows = conn.execute(
        f"SELECT event_id, score FROM semantic_sentiment WHERE event_id IN {clause}",
        params,
    ).fetchall()
    return {row["event_id"]: row["score"] for row in rows if row["score"] is not None}


def fetch_corrections(
    conn: sqlite3.Connection,
    project_dir: Optional[str],
    days: Optional[int],
) -> List[Dict[str, Any]]:
    """User prompts that match correction patterns, as queue-shaped items."""
    session_ids = _project_session_ids(conn, project_dir)
    if session_ids is not None and not session_ids:
        return []

    sql = (
        "SELECT id, session_id, timestamp, data FROM events "
        "WHERE hook_event_name = 'UserPromptSubmit' AND timestamp >= ?"
    )
    params: List[Any] = [_cutoff_ms(days)]
    if session_ids is not None:
        clause, id_params = _in_clause(session_ids)
        sql += f" AND session_id IN {clause}"
        params.extend(id_params)
    sql += " ORDER BY timestamp ASC"

    candidates = []
    for row in conn.execute(sql, params):
        try:
            data = json.loads(row["data"]) if row["data"] else {}
        except (json.JSONDecodeError, TypeError):
            continue
        prompt = data.get("prompt")
        if not prompt or not isinstance(prompt, str):
            continue
        item_type, patterns, confidence, sentiment, decay_days = detect_patterns(prompt)
        if item_type is None:
            continue
        candidates.append({
            "type": item_type,
            "message": prompt,
            "timestamp": _epoch_ms_to_iso(row["timestamp"]),
            "project": project_dir or "",
            "patterns": patterns,
            "confidence": confidence,
            "sentiment": sentiment,
            "decay_days": decay_days,
            "source": "agent-stalker",
            "session_id": row["session_id"],
            "event_id": row["id"],
        })

    # Frustration boost from the analysis sidecar, when available
    scores = _sentiment_by_event(conn, [c["event_id"] for c in candidates])
    for item in candidates:
        score = scores.get(item["event_id"])
        if score is None:
            continue
        item["sentiment_score"] = score
        if score < 0:
            boost = min(-score, 1.0) * SENTIMENT_BOOST_MAX
            item["confidence"] = round(
                min(item["confidence"] + boost, CONFIDENCE_CAP), 2
            )

    return candidates


def _is_excluded_error(error: str) -> bool:
    """Claude Code guardrails and generic Claude behavior — never learnings."""
    return any(
        re.search(pattern, error, re.IGNORECASE)
        for pattern in TOOL_ERROR_EXCLUDE_PATTERNS
    )


def _match_project_pattern(error: str):
    """Return (error_type, suggested_guideline) if project-specific, else None."""
    for error_type, pattern, guideline in PROJECT_SPECIFIC_ERROR_PATTERNS:
        if re.search(pattern, error, re.IGNORECASE):
            return error_type, guideline
    return None


def _clustered_tool_errors(
    conn: sqlite3.Connection,
    session_ids: Optional[List[str]],
    min_count: int,
) -> Optional[List[Dict[str, Any]]]:
    """Tool errors via the sidecar's HDBSCAN clusters, if they exist."""
    if not (
        table_exists(conn, "semantic_error_clusters")
        and table_exists(conn, "semantic_error_assignments")
    ):
        return None

    sql = (
        "SELECT c.cluster_id, c.label, c.exemplar, COUNT(a.id) AS n "
        "FROM semantic_error_clusters c "
        "JOIN semantic_error_assignments a ON a.cluster_id = c.cluster_id"
    )
    params: List[Any] = []
    if session_ids is not None:
        clause, id_params = _in_clause(session_ids)
        sql += f" WHERE a.session_id IN {clause}"
        params.extend(id_params)
    sql += " GROUP BY c.cluster_id HAVING n >= ? ORDER BY n DESC"
    params.append(min_count)

    results = []
    for row in conn.execute(sql, params):
        exemplar = row["exemplar"] or ""
        if _is_excluded_error(exemplar):
            continue
        matched = _match_project_pattern(exemplar)
        count = row["n"]
        confidence = 0.90 if count >= 5 else 0.85 if count >= 3 else 0.70
        results.append({
            "error_type": row["label"] or f"cluster-{row['cluster_id']}",
            "count": count,
            "suggested_guideline": matched[1] if matched else None,
            "confidence": confidence,
            "decay_days": 180,
            "sample_errors": [exemplar[:200]],
            "source": "agent-stalker-clusters",
        })
    return results


def fetch_tool_errors(
    conn: sqlite3.Connection,
    project_dir: Optional[str],
    days: Optional[int],
    min_count: int,
) -> List[Dict[str, Any]]:
    """Repeated project-specific tool failures, matching aggregate_tool_errors().

    Prefers the sidecar's semantic clusters (grouped by meaning); falls back to
    grouping raw PostToolUseFailure events by the matching project-specific
    error pattern. Both paths apply the same exclude/keep filters as the
    transcript-based extractor, so guardrail and generic-Claude errors never
    surface as learnings.
    """
    session_ids = _project_session_ids(conn, project_dir)
    if session_ids is not None and not session_ids:
        return []

    # The semantic tables are created empty at DB init (schema v7) and only
    # fill once the analysis sidecar runs — so an empty result means "sidecar
    # hasn't run", not "no errors". Fall back to raw events in that case.
    clustered = _clustered_tool_errors(conn, session_ids, min_count)
    if clustered:
        return clustered

    sql = (
        "SELECT tool_name, data FROM events "
        "WHERE hook_event_name = 'PostToolUseFailure' AND timestamp >= ?"
    )
    params: List[Any] = [_cutoff_ms(days)]
    if session_ids is not None:
        clause, id_params = _in_clause(session_ids)
        sql += f" AND session_id IN {clause}"
        params.extend(id_params)

    # Mirror extract_tool_errors(project_specific_only=True): drop guardrail/
    # generic-Claude errors, keep only errors matching a project-specific
    # pattern, and group by that pattern's error_type (which also normalizes
    # away ports/paths/wording differences within a category).
    groups: Dict[str, Dict[str, Any]] = {}
    for row in conn.execute(sql, params):
        try:
            data = json.loads(row["data"]) if row["data"] else {}
        except (json.JSONDecodeError, TypeError):
            continue
        error = data.get("error") or data.get("tool_response") or ""
        if not isinstance(error, str) or not error.strip():
            continue
        error = error.strip()
        if _is_excluded_error(error):
            continue
        matched = _match_project_pattern(error)
        if matched is None:
            continue
        error_type, guideline = matched
        group = groups.setdefault(
            error_type, {"guideline": guideline, "samples": []}
        )
        group["samples"].append(error)

    results = []
    for error_type, group in groups.items():
        count = len(group["samples"])
        if count < min_count:
            continue
        confidence = 0.90 if count >= 5 else 0.85 if count >= 3 else 0.70
        results.append({
            "error_type": error_type,
            "count": count,
            "suggested_guideline": group["guideline"],
            "confidence": confidence,
            "decay_days": 180,
            "sample_errors": [s[:200] for s in group["samples"][:3]],
            "source": "agent-stalker-events",
        })
    results.sort(key=lambda x: x["count"], reverse=True)
    return results


def fetch_pivots(
    conn: sqlite3.Connection,
    project_dir: Optional[str],
    days: Optional[int],
) -> List[Dict[str, Any]]:
    """Pivot signals ("that didn't work, trying another approach").

    These come from assistant messages, so they surface failed approaches
    the user never explicitly corrected — guardrail candidates.
    """
    if not table_exists(conn, "semantic_pivot_signals"):
        return []
    session_ids = _project_session_ids(conn, project_dir)
    if session_ids is not None and not session_ids:
        return []

    sql = (
        "SELECT session_id, window_start, window_end, confidence, evidence "
        "FROM semantic_pivot_signals WHERE window_end >= ?"
    )
    params: List[Any] = [_cutoff_ms(days)]
    if session_ids is not None:
        clause, id_params = _in_clause(session_ids)
        sql += f" AND session_id IN {clause}"
        params.extend(id_params)
    sql += " ORDER BY confidence DESC"

    return [
        {
            "session_id": row["session_id"],
            "timestamp": _epoch_ms_to_iso(row["window_end"]),
            "confidence": row["confidence"],
            "evidence": (row["evidence"] or "")[:300],
            "source": "agent-stalker-pivots",
        }
        for row in conn.execute(sql, params)
    ]


def fetch_triage(
    conn: sqlite3.Connection, project_dir: Optional[str]
) -> List[Dict[str, Any]]:
    """Analyzed triage summaries — tells /reflect which sessions hurt most."""
    if not table_exists(conn, "semantic_session_triage"):
        return []
    session_ids = _project_session_ids(conn, project_dir)
    if session_ids is not None and not session_ids:
        return []

    sql = (
        "SELECT session_id, status, pain_score, summary, root_cause "
        "FROM semantic_session_triage WHERE summary IS NOT NULL"
    )
    params: List[Any] = []
    if session_ids is not None:
        clause, id_params = _in_clause(session_ids)
        sql += f" AND session_id IN {clause}"
        params.extend(id_params)
    sql += " ORDER BY pain_score DESC"

    return [dict(row) for row in conn.execute(sql, params)]


def extract_all(
    db_path: Path,
    project_dir: Optional[str],
    days: Optional[int],
    min_count: int,
) -> Dict[str, Any]:
    """Run every extraction and return a single result document."""
    status = check_availability(db_path)
    result: Dict[str, Any] = {
        "status": status,
        "corrections": [],
        "tool_errors": [],
        "pivots": [],
        "triage": [],
    }
    if not status["available"]:
        return result

    conn = open_readonly(db_path)
    try:
        result["corrections"] = fetch_corrections(conn, project_dir, days)
        result["tool_errors"] = fetch_tool_errors(conn, project_dir, days, min_count)
        result["pivots"] = fetch_pivots(conn, project_dir, days)
        result["triage"] = fetch_triage(conn, project_dir)
    finally:
        conn.close()
    return result


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Extract learnings from an agent-stalker database"
    )
    parser.add_argument("--check", action="store_true",
                        help="Print availability status as JSON and exit")
    parser.add_argument("--project", type=str,
                        help="Project directory (matches sessions.cwd)")
    parser.add_argument("--days", type=int, default=30,
                        help="Only include events from the last N days (default: 30)")
    parser.add_argument("--min-count", type=int, default=2,
                        help="Minimum occurrences for tool error patterns (default: 2)")
    parser.add_argument("--db", type=str,
                        help="Override database path")
    parser.add_argument("--json", action="store_true",
                        help="Output as JSON")

    args = parser.parse_args()
    db_path = Path(args.db).expanduser() if args.db else get_stalker_db_path()

    if args.check:
        print(json.dumps(check_availability(db_path), indent=2))
        return 0

    result = extract_all(db_path, args.project, args.days, args.min_count)

    if args.json:
        print(json.dumps(result, indent=2))
        return 0

    status = result["status"]
    if not status["available"]:
        print(f"agent-stalker database not found or unreadable: {status['db_path']}")
        return 1

    print(f"=== agent-stalker learnings ({status['db_path']}) ===\n")
    print(f"Corrections: {len(result['corrections'])}")
    for c in result["corrections"]:
        score = f" sentiment:{c['sentiment_score']:+.2f}" if "sentiment_score" in c else ""
        print(f"  [{c['type']} conf:{c['confidence']:.2f}{score}] {c['message'][:80]}")
    print(f"\nTool error patterns: {len(result['tool_errors'])}")
    for e in result["tool_errors"]:
        print(f"  [{e['count']}x conf:{e['confidence']:.2f}] {e['error_type'][:80]}")
    print(f"\nPivot signals: {len(result['pivots'])}")
    for p in result["pivots"]:
        print(f"  [conf:{p['confidence']:.2f}] {p['evidence'][:80]}")
    print(f"\nTriaged sessions: {len(result['triage'])}")
    for t in result["triage"]:
        print(f"  [pain:{t['pain_score']}] {(t['summary'] or '')[:80]}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
