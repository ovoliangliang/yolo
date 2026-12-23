"""Unit tests for the gvision.services workflow layer (no model downloads)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from gvision.services.data_export import export_bad_cases
from gvision.services.db_manager import (
    default_db_path,
    get_case,
    init_db,
    list_cases,
    save_case,
    stats,
    update_review,
)
from gvision.services.eda_analysis import analyze_yolo_dataset


class CaseLedgerTests(unittest.TestCase):
    def test_save_list_review_stats_export(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            db = root / "cases.db"
            image = root / "sample.png"
            annotated = root / "sample_annotated.jpg"
            Image.fromarray(np.full((16, 16, 3), 128, dtype=np.uint8)).save(image)
            Image.fromarray(np.full((16, 16, 3), 200, dtype=np.uint8)).save(annotated)
            result = {"mode": "neu_det", "status": "DEFECT", "count": 1, "detections": [{"class_name": "crazing", "confidence": 0.4}]}
            rid1 = save_case(image_path=image, image_name="sample.png", requested_mode="auto", resolved_mode="neu_det", status="DEFECT", headline="检出 1 个缺陷", average_confidence=0.4, detection_count=1, result=result, annotated_path=annotated, db_path=db)
            rid2 = save_case(image_path=image, image_name="sample.png", requested_mode="neu_det", resolved_mode="neu_det", status="CLEAR", headline="未检出缺陷", average_confidence=None, detection_count=0, result=result, db_path=db)
            self.assertEqual(init_db(db), db)
            self.assertEqual(len(list_cases(db_path=db)), 2)
            self.assertEqual(len(list_cases(db_path=db, review_status="pending")), 2)
            self.assertTrue(update_review(rid1, "false_positive", "反光误报", db_path=db))
            self.assertEqual(list_cases(db_path=db, review_status="false_positive")[0]["id"], rid1)
            self.assertEqual(get_case(rid2, db_path=db)["review_status"], "pending")
            st = stats(db_path=db)
            self.assertEqual(st["total"], 2)
            self.assertEqual(st["by_review"]["false_positive"], 1)
            with self.assertRaises(ValueError):
                update_review(rid1, "not_a_status", db_path=db)

            out = root / "export"
            manifest = export_bad_cases(out, db_path=db)
            self.assertEqual(manifest["count"], 1)
            self.assertEqual(manifest["items"][0]["case_id"], rid1)
            self.assertTrue((out / "images" / f"case_{rid1:04d}_sample.png").is_file())
            self.assertTrue((out / "annotated" / f"case_{rid1:04d}_sample_annotated.jpg").is_file())
            self.assertTrue((out / "manifest.json").is_file())
            self.assertEqual(default_db_path().name, "gvision_records.db")


class EdaTests(unittest.TestCase):
    def test_detect_eda_counts(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for split in ("train", "val"):
                (root / "images" / split).mkdir(parents=True)
                (root / "labels" / split).mkdir(parents=True)
            # 2 train images (1 with four boxes, 1 background), 1 val image
            Image.fromarray(np.zeros((100, 200, 3), dtype=np.uint8)).save(root / "images" / "train" / "a.jpg")
            Image.fromarray(np.zeros((100, 200, 3), dtype=np.uint8)).save(root / "images" / "train" / "b.jpg")
            Image.fromarray(np.zeros((100, 200, 3), dtype=np.uint8)).save(root / "images" / "val" / "c.jpg")
            (root / "labels" / "train" / "a.txt").write_text("\n".join(["0 0.5 0.5 0.2 0.1", "1 0.3 0.3 0.05 0.2", "0 0.4 0.4 0.1 0.1", "1 0.7 0.7 0.2 0.2"]) + "\n", encoding="utf-8")
            (root / "labels" / "train" / "b.txt").write_text("", encoding="utf-8")
            (root / "labels" / "val" / "c.txt").write_text("0 0.5 0.5 0.1 0.1\n", encoding="utf-8")
            yaml_path = root / "data.yaml"
            import yaml

            yaml_path.write_text(yaml.safe_dump({"path": str(root), "train": "images/train", "val": "images/val", "names": {0: "crazing", 1: "inclusion"}}, sort_keys=False), encoding="utf-8")
            eda = analyze_yolo_dataset(yaml_path)
            self.assertEqual(eda["images_total"], 3)
            self.assertEqual(eda["boxes_total"], 5)
            self.assertEqual(eda["splits"]["train"]["boxes_per_image"]["background_images"], 1)
            self.assertEqual(eda["class_counts_all"]["crazing"]["boxes"], 3)
            self.assertEqual(eda["class_counts_all"]["inclusion"]["boxes"], 2)
            self.assertAlmostEqual(eda["imbalance"]["max_over_min"], 1.5, places=4)
            self.assertFalse(eda["imbalance"]["flag_over_5"])


if __name__ == "__main__":
    unittest.main()
