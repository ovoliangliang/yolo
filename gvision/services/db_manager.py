"""SQLite case records for GVision (detection/output audit and human review).

This is a lightweight local data store, not a production QC system. It keeps a
record for each result explicitly saved from the desktop app (image path, scene,
model output JSON and review status). Users can mark records as false positives,
missed detections or bad cases, and export them for later re-labeling.

CLI:
    python -m gvision.services.db_manager list --limit 20
    python -m gvision.services.db_manager stats
    python -m gvision.services.db_manager set --id 3 --review false_positive --note "反光被误报"
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]

REVIEW_STATUSES = (
    "pending",          # 未复核
    "true_positive",    # 确认检出正确
    "false_positive",   # 误报
    "missed",           # 漏检（在原图/人工复核中发现）
    "bad_case",         # 错例/待处理
    "ignored",          # 忽略（例如重复/无法判读）
)
REVIEW_LABELS_ZH = {
    "pending": "未复核",
    "true_positive": "确认正确",
    "false_positive": "误报",
    "missed": "漏检",
    "bad_case": "错例",
    "ignored": "忽略",
}


def default_db_path() -> Path:
    return Path(os.environ.get("GVISION_DB", str(ROOT / "reports" / "gvision_records.db")))


def _connect(db_path: str | Path | None = None) -> sqlite3.Connection:
    path = Path(db_path) if db_path is not None else default_db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=15)
    conn.row_factory = sqlite3.Row
    return conn


@contextmanager
def _session(db_path: str | Path | None = None):
    """Commit on success, always close the connection (important on Windows)."""
    conn = _connect(db_path)
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db(db_path: str | Path | None = None) -> Path:
    path = Path(db_path) if db_path is not None else default_db_path()
    with _session(path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS cases (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                image_path TEXT,
                image_name TEXT,
                requested_mode TEXT,
                resolved_mode TEXT,
                status TEXT,
                headline TEXT,
                average_confidence REAL,
                detection_count INTEGER,
                result_json TEXT NOT NULL,
                annotated_path TEXT,
                saved_json_path TEXT,
                review_status TEXT NOT NULL DEFAULT 'pending',
                review_note TEXT NOT NULL DEFAULT '',
                reviewed_at TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_cases_created ON cases(created_at);
            CREATE INDEX IF NOT EXISTS idx_cases_review ON cases(review_status);
            CREATE INDEX IF NOT EXISTS idx_cases_scene ON cases(resolved_mode);
            """
        )
    return path


def save_case(
    *,
    image_path: str | Path | None,
    image_name: str,
    requested_mode: str,
    resolved_mode: str,
    status: str | None,
    headline: str | None,
    average_confidence: float | None,
    detection_count: int,
    result: dict[str, Any],
    annotated_path: str | Path | None = None,
    saved_json_path: str | Path | None = None,
    db_path: str | Path | None = None,
    created_at: str | None = None,
) -> int:
    """Insert a case and return its SQLite id. `result` should be JSON serializable."""
    path = init_db(db_path)
    now = created_at or datetime.now().isoformat(timespec="seconds")
    try:
        result_json = json.dumps(result, ensure_ascii=False, default=str)
    except Exception as exc:
        raise ValueError(f"result is not JSON serializable: {exc}") from exc
    with _session(path) as conn:
        cur = conn.execute(
            """
            INSERT INTO cases (created_at, image_path, image_name, requested_mode, resolved_mode,
                               status, headline, average_confidence, detection_count, result_json,
                               annotated_path, saved_json_path)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                now,
                str(image_path) if image_path is not None else None,
                image_name,
                requested_mode,
                resolved_mode,
                status,
                headline,
                float(average_confidence) if average_confidence is not None else None,
                int(detection_count),
                result_json,
                str(annotated_path) if annotated_path is not None else None,
                str(saved_json_path) if saved_json_path is not None else None,
            ),
        )
        return int(cur.lastrowid)


def list_cases(
    *,
    limit: int = 50,
    review_status: str | None = None,
    scene: str | None = None,
    since: str | None = None,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    path = init_db(db_path)
    clauses: list[str] = []
    params: list[Any] = []
    if review_status:
        if review_status not in REVIEW_STATUSES:
            raise ValueError(f"unknown review_status: {review_status}")
        clauses.append("review_status = ?")
        params.append(review_status)
    if scene:
        clauses.append("resolved_mode = ?")
        params.append(scene)
    if since:
        clauses.append("created_at >= ?")
        params.append(since)
    where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
    sql = f"SELECT * FROM cases{where} ORDER BY id DESC LIMIT ?"
    params.append(int(limit))
    with _session(path) as conn:
        rows = conn.execute(sql, params).fetchall()
    return [dict(row) for row in rows]


def get_case(case_id: int, db_path: str | Path | None = None) -> dict[str, Any] | None:
    path = init_db(db_path)
    with _session(path) as conn:
        row = conn.execute("SELECT * FROM cases WHERE id = ?", (int(case_id),)).fetchone()
    return dict(row) if row is not None else None


def update_review(
    case_id: int,
    review_status: str,
    note: str = "",
    db_path: str | Path | None = None,
) -> bool:
    if review_status not in REVIEW_STATUSES:
        raise ValueError(f"review_status must be one of {REVIEW_STATUSES}")
    path = init_db(db_path)
    with _session(path) as conn:
        cur = conn.execute(
            "UPDATE cases SET review_status = ?, review_note = ?, reviewed_at = ? WHERE id = ?",
            (review_status, str(note or ""), datetime.now().isoformat(timespec="seconds"), int(case_id)),
        )
        return cur.rowcount > 0


def stats(db_path: str | Path | None = None) -> dict[str, Any]:
    path = init_db(db_path)
    with _session(path) as conn:
        total = conn.execute("SELECT COUNT(*) FROM cases").fetchone()[0]
        by_review = {r["review_status"]: r["n"] for r in conn.execute("SELECT review_status, COUNT(*) AS n FROM cases GROUP BY review_status")}
        by_scene = {r["resolved_mode"]: r["n"] for r in conn.execute("SELECT resolved_mode, COUNT(*) AS n FROM cases GROUP BY resolved_mode")}
    return {"db": str(path), "total": int(total), "by_review": by_review, "by_scene": by_scene}


def _print_table(rows: list[dict[str, Any]]) -> None:
    if not rows:
        print("(no records)")
        return
    print(f"{'id':>4}  {'created':19}  {'scene':<12}  {'review':<16}  {'conf':>5}  headline")
    for r in rows:
        conf = "" if r.get("average_confidence") is None else f"{float(r['average_confidence']):.3f}"
        print(
            f"{r['id']:>4}  {str(r.get('created_at',''))[:19]:19}  {str(r.get('resolved_mode') or ''):<12}  "
            f"{str(r.get('review_status') or ''):<16}  {conf:>5}  {str(r.get('headline') or '')[:44]}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="GVision SQLite records and review manager")
    sub = parser.add_subparsers(dest="command", required=True)
    p_list = sub.add_parser("list", help="list recent records")
    p_list.add_argument("--limit", type=int, default=20)
    p_list.add_argument("--review", choices=REVIEW_STATUSES, default=None)
    p_list.add_argument("--scene", default=None)
    p_stats = sub.add_parser("stats", help="show record counts")
    p_show = sub.add_parser("show", help="show one record's JSON")
    p_show.add_argument("--id", type=int, required=True)
    p_set = sub.add_parser("set", help="update review status")
    p_set.add_argument("--id", type=int, required=True)
    p_set.add_argument("--review", required=True, choices=REVIEW_STATUSES)
    p_set.add_argument("--note", default="")
    args = parser.parse_args(argv)

    if args.command == "list":
        rows = list_cases(limit=args.limit, review_status=args.review, scene=args.scene)
        _print_table(rows)
        print(f"\ndb: {default_db_path()}")
    elif args.command == "stats":
        print(json.dumps(stats(), ensure_ascii=False, indent=2))
    elif args.command == "show":
        row = get_case(args.id)
        print(json.dumps(row, ensure_ascii=False, indent=2) if row else "record not found")
        return 0 if row else 1
    elif args.command == "set":
        if not update_review(args.id, args.review, args.note):
            print(f"record {args.id} not found")
            return 1
        print(f"record {args.id} -> {args.review}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
