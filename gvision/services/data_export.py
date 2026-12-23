"""Export human-reviewed bad cases for re-labeling / next-round data curation.

It copies source images + annotated preview + JSON for records in the SQLite case
log whose review_status is in the selected set. It deliberately does NOT write
training labels automatically: a human must annotate/confirm them first.

CLI:
    python -m gvision.services.data_export --out exports/badcase_20261223 --review false_positive missed
    python -m gvision.services.data_export --out exports/all_pending --review pending
"""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

from .db_manager import REVIEW_STATUSES, _session, default_db_path, init_db


def export_bad_cases(
    out_dir: str | Path,
    *,
    statuses: tuple[str, ...] = ("false_positive", "missed", "bad_case"),
    db_path: str | Path | None = None,
    copy_annotated: bool = True,
) -> dict[str, Any]:
    for status in statuses:
        if status not in REVIEW_STATUSES:
            raise ValueError(f"unknown review status: {status}")
    db = init_db(db_path)
    out = Path(out_dir).resolve()
    images_dir = out / "images"
    annotated_dir = out / "annotated"
    records_dir = out / "records"
    for d in (images_dir, annotated_dir, records_dir):
        d.mkdir(parents=True, exist_ok=True)
    placeholders = ",".join("?" for _ in statuses)
    with _session(db) as conn:
        rows = [dict(r) for r in conn.execute(f"SELECT * FROM cases WHERE review_status IN ({placeholders}) ORDER BY id", tuple(statuses)).fetchall()]

    items: list[dict[str, Any]] = []
    for row in rows:
        cid = int(row["id"])
        item: dict[str, Any] = {
            "case_id": cid,
            "created_at": row.get("created_at"),
            "image_name": row.get("image_name"),
            "image_path": row.get("image_path"),
            "scene": row.get("resolved_mode"),
            "status": row.get("status"),
            "headline": row.get("headline"),
            "average_confidence": row.get("average_confidence"),
            "detection_count": row.get("detection_count"),
            "review_status": row.get("review_status"),
            "review_note": row.get("review_note"),
        }
        src_image = Path(row["image_path"]) if row.get("image_path") else None
        if src_image is not None and src_image.is_file():
            dst_name = f"case_{cid:04d}_{src_image.name}"
            shutil.copy2(src_image, images_dir / dst_name)
            item["exported_image"] = f"images/{dst_name}"
        if copy_annotated and row.get("annotated_path") and Path(row["annotated_path"]).is_file():
            ap = Path(row["annotated_path"])
            dst_name = f"case_{cid:04d}_{ap.name}"
            shutil.copy2(ap, annotated_dir / dst_name)
            item["exported_annotated"] = f"annotated/{dst_name}"
        result_path = records_dir / f"case_{cid:04d}.json"
        result_path.write_text(row.get("result_json") or "{}", encoding="utf-8")
        item["record_json"] = f"records/{result_path.name}"
        items.append(item)

    manifest = {
        "exported_at": datetime.now().isoformat(timespec="seconds"),
        "db": str(db),
        "statuses": list(statuses),
        "count": len(items),
        "note": "Human-reviewed bad cases for relabeling. No GT labels are invented here; review source images and annotate before training.",
        "items": items,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# GVision Bad Case 导出",
        "",
        f"- 导出时间：{manifest['exported_at']}",
        f"- 记录库：`{db}`",
        f"- 复核状态：{', '.join(statuses)}",
        f"- 数量：{len(items)}",
        "",
        "本目录只是复核错例的导出；**没有自动生成训练标签**。请用标注工具为 images/ 中的图片重新标注/修正后，",
        "按 data/datasets/industrial/... 的类别顺序放入训练集，再用最多 10 epochs 微调并重新评估。",
    ]
    for item in items:
        lines.append(f"- case {item['case_id']}: {item.get('review_status')} / {item.get('scene')} / {item.get('headline')} / note: {item.get('review_note') or ''}")
    (out / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export reviewed bad cases from GVision SQLite records")
    parser.add_argument("--out", required=True)
    parser.add_argument("--review", nargs="+", default=["false_positive", "missed", "bad_case"], choices=list(REVIEW_STATUSES))
    parser.add_argument("--db", default=None)
    parser.add_argument("--no-annotated", action="store_true")
    args = parser.parse_args(argv)
    manifest = export_bad_cases(args.out, statuses=tuple(args.review), db_path=args.db, copy_annotated=not args.no_annotated)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
