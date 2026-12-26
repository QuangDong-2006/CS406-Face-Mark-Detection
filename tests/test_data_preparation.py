"""Checks of preparation decisions using temporary synthetic data only.

These tests do not execute the notebook or touch the project's source dataset.
Run with: python -m unittest discover -s tests -p test_data_preparation.py -v
"""

from hashlib import sha256
from pathlib import Path
import json
import random
import shutil
import tempfile
import unittest
import xml.etree.ElementTree as ET

from PIL import Image
import pandas as pd
import yaml

from src.data.preparation import (
    audit_dataset,
    export_dataset,
    prepare_dataset,
    save_audit,
)


class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="face_mask_preparation_test_")
        self.base = Path(self.temp.name)
        self.root = self.base / "source"
        self.root.mkdir()

    def tearDown(self):
        self.temp.cleanup()

    def add_image(self, split, name, seed, *, labels=None, boxes=None, exif_orientation=None,
                  size=(64, 48), suffix=".png"):
        labels = labels if labels is not None else ["with_mask", "without_mask"]
        image_dir = self.root / split / "images"
        annotation_dir = self.root / split / "annotations"
        image_dir.mkdir(parents=True, exist_ok=True)
        annotation_dir.mkdir(parents=True, exist_ok=True)
        path = image_dir / f"{name}{suffix}"
        rng = random.Random(seed)
        image = Image.frombytes("RGB", size, rng.randbytes(size[0] * size[1] * 3))
        if exif_orientation is not None:
            exif = Image.Exif()
            exif[274] = exif_orientation
            image.save(path, exif=exif)
        else:
            image.save(path)
        annotation = ET.Element("annotation")
        ET.SubElement(annotation, "filename").text = path.name
        xml_size = ET.SubElement(annotation, "size")
        for key, value in (("width", size[0]), ("height", size[1]), ("depth", 3)):
            ET.SubElement(xml_size, key).text = str(value)
        if boxes is None:
            boxes = [(0, 0, 24, 24), (30, 10, 64, 48)]
        for label, values in zip(labels, boxes):
            obj = ET.SubElement(annotation, "object")
            ET.SubElement(obj, "name").text = label
            box = ET.SubElement(obj, "bndbox")
            for key, value in zip(("xmin", "ymin", "xmax", "ymax"), values):
                ET.SubElement(box, key).text = str(value)
        annotation_path = annotation_dir / f"{name}.xml"
        ET.ElementTree(annotation).write(annotation_path, encoding="utf-8")
        return path, annotation_path

    def standard_data(self):
        self.add_image("train", "training", 11)
        self.add_image("val", "validation", 22)
        self.add_image("test", "testing", 33)

    def audit(self, **kwargs):
        return audit_dataset(self.root, near_threshold=0, **kwargs)

    def plan(self, audit, **kwargs):
        config = dict(
            class_to_id={"with_mask": 0, "without_mask": 1},
            coordinate_convention="zero_based_half_open",
            extra_label_policy="exclude_images",
            invalid_image_policy="exclude_images",
            split_mode="existing",
            approve_existing_split=True,
            acknowledge_related_image_limit=True,
        )
        config.update(kwargs)
        return prepare_dataset(audit, **config)

    def require_ready(self, plan):
        self.assertTrue(plan["ready"], plan.get("reasons"))

    @staticmethod
    def snapshot(root):
        return {p.relative_to(root).as_posix(): sha256(p.read_bytes()).hexdigest()
                for p in root.rglob("*") if p.is_file()}

    def test_missing_approvals_do_not_create_a_ready_plan(self):
        self.standard_data()
        audit = self.audit()
        plan = prepare_dataset(audit)
        self.assertFalse(plan["ready"])
        self.assertTrue(plan["reasons"])
        self.assertFalse((self.base / "run").exists())
        self.assertFalse(self.plan(audit, class_to_id=None)["ready"])
        self.assertFalse(self.plan(audit, approve_existing_split=False)["ready"])
        self.assertFalse(self.plan(audit, coordinate_convention=None)["ready"])

    def test_unknown_objects_require_a_decision_and_whole_image_exclusion(self):
        self.standard_data()
        unknown, _ = self.add_image("train", "unknown", 44,
                                    labels=["with_mask", "mask_weared_incorrect"])
        audit = self.audit()
        pending = self.plan(audit, extra_label_policy=None)
        self.assertFalse(pending["ready"])
        plan = self.plan(audit)
        self.require_ready(plan)
        self.assertNotIn(unknown.relative_to(self.root).as_posix(), set(plan["manifest"]["image_path"]))
        self.assertEqual(len(plan["manifest"]), 3)
        self.assertTrue(len(plan["cleaning_log"]) > 0)

    def test_export_is_normalized_complete_and_preserves_source(self):
        self.standard_data()
        before = self.snapshot(self.root)
        audit = self.audit()
        plan = self.plan(audit)
        self.require_ready(plan)
        run = self.base / "run"
        save_audit(audit, run)
        result = export_dataset(audit, plan, run)
        dataset = Path(result["dataset_root"])
        config = yaml.safe_load(Path(result["yaml"]).read_text(encoding="utf-8"))
        self.assertEqual(config["names"], {0: "with_mask", 1: "without_mask"})
        for split in ("train", "val", "test"):
            images = list((dataset / "images" / split).glob("*"))
            labels = list((dataset / "labels" / split).glob("*.txt"))
            self.assertEqual(len(images), 1)
            self.assertEqual(len(labels), 1)
            self.assertEqual(images[0].stem, labels[0].stem)
            lines = [line.split() for line in labels[0].read_text().splitlines()]
            self.assertEqual(len(lines), 2)
            self.assertEqual([int(line[0]) for line in lines], [0, 1])
            for line in lines:
                self.assertEqual(len(line), 5)
                self.assertTrue(all(0 <= float(value) <= 1 for value in line[1:]))
            self.assertAlmostEqual(float(lines[0][1]), 12 / 64, places=6)
            self.assertAlmostEqual(float(lines[0][2]), 12 / 48, places=6)
            self.assertAlmostEqual(float(lines[0][3]), 24 / 64, places=6)
            self.assertAlmostEqual(float(lines[0][4]), 24 / 48, places=6)
        self.assertEqual(before, self.snapshot(self.root))
        with self.assertRaises((FileExistsError, ValueError, RuntimeError)):
            export_dataset(audit, plan, run)

    def test_one_based_inclusive_full_image_box_becomes_unit_box(self):
        for index, split in enumerate(("train", "val", "test")):
            self.add_image(split, split, 70 + index,
                           boxes=[(1, 1, 64, 48), (10, 10, 20, 20)])
        audit = self.audit()
        plan = self.plan(audit, coordinate_convention="voc_1based_inclusive")
        self.require_ready(plan)
        result = export_dataset(audit, plan, self.base / "one_based")
        text = next((Path(result["dataset_root"]) / "labels" / "train").glob("*.txt")).read_text()
        self.assertEqual([float(v) for v in text.splitlines()[0].split()[1:]], [0.5, 0.5, 1.0, 1.0])

    def test_missing_annotation_and_exif_images_are_not_silent_negatives(self):
        self.standard_data()
        missing, xml = self.add_image("train", "missing_xml", 55)
        xml.unlink()
        oriented, _ = self.add_image("train", "oriented", 56, exif_orientation=6)
        audit = self.audit()
        blocked = self.plan(audit, invalid_image_policy=None)
        self.assertFalse(blocked["ready"])
        plan = self.plan(audit)
        self.require_ready(plan)
        retained = set(plan["manifest"]["image_path"])
        self.assertNotIn(missing.relative_to(self.root).as_posix(), retained)
        self.assertNotIn(oriented.relative_to(self.root).as_posix(), retained)

    def test_identical_images_across_splits_block_export(self):
        self.standard_data()
        original = self.root / "train" / "images" / "training.png"
        duplicate, _ = self.add_image("val", "duplicate", 999)
        shutil.copyfile(original, duplicate)
        audit = self.audit()
        plan = self.plan(audit)
        self.assertFalse(plan["ready"], "Cross-split duplicate leakage must block preparation")
        self.assertTrue(plan["reasons"])

    def test_same_basename_in_different_splits_does_not_cross_match_annotations(self):
        for index, split in enumerate(("train", "val", "test")):
            self.add_image(split, "same_name", 300 + index)
        audit = self.audit()
        plan = self.plan(audit)
        self.require_ready(plan)
        self.assertEqual(len(plan["manifest"]), 3)
        self.assertEqual(len(plan["objects"]), 6)

    def test_invalid_box_excludes_the_entire_image_only_when_approved(self):
        self.standard_data()
        invalid, _ = self.add_image("train", "invalid_box", 400,
                                    boxes=[(0, 0, 24, 24), (30, 10, 1000, 48)])
        audit = self.audit()
        self.assertFalse(self.plan(audit, invalid_image_policy=None)["ready"])
        plan = self.plan(audit)
        self.require_ready(plan)
        self.assertNotIn(invalid.relative_to(self.root).as_posix(),
                         set(plan["manifest"]["image_path"]))

    def test_manual_source_group_crossing_splits_blocks_preparation(self):
        self.standard_data()
        audit = self.audit()
        related = pd.DataFrame([
            {"image_path": "train/images/training.png", "group_id": "same_person"},
            {"image_path": "test/images/testing.png", "group_id": "same_person"},
        ])
        plan = self.plan(audit, group_manifest=related)
        self.assertFalse(plan["ready"])
        self.assertTrue(any("cross splits" in reason for reason in plan["reasons"]))

    def test_incomplete_near_duplicate_search_cannot_be_acknowledged_away(self):
        self.standard_data()
        audit = self.audit(max_near_comparisons=1)
        self.assertFalse(audit["summary"]["near_search_complete"])
        self.assertFalse(self.plan(audit)["ready"])

    def test_empty_xml_requires_explicit_negative_image_approval(self):
        self.standard_data()
        negative, _ = self.add_image("train", "negative", 500, labels=[], boxes=[])
        audit = self.audit()
        plan = self.plan(audit)
        self.require_ready(plan)
        self.assertNotIn(negative.relative_to(self.root).as_posix(),
                         set(plan["manifest"]["image_path"]))
        approved = self.plan(audit, allow_negative_images=True)
        self.require_ready(approved)
        self.assertIn(negative.relative_to(self.root).as_posix(),
                      set(approved["manifest"]["image_path"]))

    def test_create_requires_explicit_approval_and_groups_are_reproducible(self):
        for index in range(12):
            self.add_image("unsplit", f"image_{index:02}", 100 + index)
        original = self.root / "unsplit" / "images" / "image_00.png"
        duplicate, _ = self.add_image("unsplit", "duplicate", 999)
        shutil.copyfile(original, duplicate)
        audit = self.audit()
        options = dict(split_mode="create", split_ratios={"train": 0.6, "val": 0.2, "test": 0.2})
        self.assertFalse(self.plan(audit, **options)["ready"])
        options["approve_create_split"] = True
        first = self.plan(audit, **options)
        second = self.plan(audit, **options)
        self.require_ready(first)
        self.require_ready(second)
        pd.testing.assert_frame_equal(first["manifest"], second["manifest"])
        assignment = first["manifest"].set_index("image_path")["split"]
        self.assertEqual(assignment[original.relative_to(self.root).as_posix()],
                         assignment[duplicate.relative_to(self.root).as_posix()])

    def test_cleaned_source_and_export_can_be_siblings(self):
        self.standard_data()
        run = self.base / "nested_run"
        run.mkdir()
        cleaned = run / "cleaned_voc"
        shutil.copytree(self.root, cleaned)
        before = self.snapshot(cleaned)
        audit = audit_dataset(cleaned, near_threshold=0)
        plan = self.plan(audit)
        self.require_ready(plan)
        result = export_dataset(audit, plan, run)
        self.assertTrue(Path(result["yaml"]).is_file())
        self.assertEqual(before, self.snapshot(cleaned))

    def test_output_must_not_be_inside_original_dataset(self):
        self.standard_data()
        audit = self.audit()
        plan = self.plan(audit)
        self.require_ready(plan)
        before = self.snapshot(self.root)
        with self.assertRaises((ValueError, RuntimeError)):
            export_dataset(audit, plan, self.root / "derived")
        self.assertEqual(before, self.snapshot(self.root))

    def test_annotation_drift_after_audit_blocks_export(self):
        self.standard_data()
        audit = self.audit()
        plan = self.plan(audit)
        self.require_ready(plan)
        annotation = self.root / "train" / "annotations" / "training.xml"
        annotation.write_bytes(annotation.read_bytes() + b"\n<!-- edited after audit -->\n")
        with self.assertRaisesRegex(ValueError, "annotation changed"):
            export_dataset(audit, plan, self.base / "drift")
        self.assertFalse(list((self.base / "drift").rglob("*.txt")))
        self.assertFalse((self.base / "drift" / "dataset" / "preparation_summary.json").exists())

    def test_yolo_incompatible_suffix_and_too_small_images_are_excluded(self):
        self.standard_data()
        jfif, _ = self.add_image("train", "jfif_image", 601, suffix=".jfif")
        small, _ = self.add_image("train", "tiny_image", 602, size=(9, 48),
                                 boxes=[(0, 0, 4, 10), (4, 10, 9, 48)])
        audit = self.audit()
        self.assertIn("unsupported_yolo_image_extension", set(audit["issues"]["issue"]))
        self.assertIn("image_too_small", set(audit["issues"]["issue"]))
        self.assertFalse(self.plan(audit, invalid_image_policy=None)["ready"])
        plan = self.plan(audit)
        self.require_ready(plan)
        retained = set(plan["manifest"]["image_path"])
        self.assertNotIn(jfif.relative_to(self.root).as_posix(), retained)
        self.assertNotIn(small.relative_to(self.root).as_posix(), retained)

    def test_three_singleton_groups_create_three_nonempty_splits(self):
        for index in range(3):
            self.add_image("unsplit", f"single_{index}", 700 + index)
        plan = self.plan(self.audit(), split_mode="create", approve_create_split=True,
                         split_ratios={"train": 0.8, "val": 0.1, "test": 0.1})
        self.require_ready(plan)
        self.assertEqual(plan["manifest"]["split"].value_counts().to_dict(),
                         {"train": 1, "val": 1, "test": 1})

    def test_no_supported_xml_keeps_preparation_blocked(self):
        self.standard_data()
        for annotation in self.root.rglob("*.xml"):
            annotation.unlink()
        (self.root / "annotations.json").write_text('{"images": [], "annotations": []}', encoding="utf-8")
        audit = self.audit()
        self.assertEqual(audit["summary"]["xml_files"], 0)
        self.assertFalse(self.plan(audit, acknowledge_unmatched_annotations=True)["ready"])
        self.assertFalse(prepare_dataset(audit)["ready"])

    def test_manifest_coverage_and_persisted_group_provenance(self):
        self.standard_data()
        audit = self.audit()
        split_manifest = pd.DataFrame([
            {"image_path": "train/images/training.png", "split": "train"},
            {"image_path": "val/images/validation.png", "split": "val"},
            {"image_path": "test/images/testing.png", "split": "test"},
        ])
        group_manifest = split_manifest[["image_path"]].copy()
        group_manifest["group_id"] = ["source_1", "source_2", "source_3"]
        with self.assertRaisesRegex(ValueError, "cover all audited images"):
            self.plan(audit, split_mode="manifest", split_manifest=split_manifest.iloc[:2])
        plan = self.plan(audit, split_mode="manifest", split_manifest=split_manifest,
                         group_manifest=group_manifest)
        self.require_ready(plan)
        exported = export_dataset(audit, plan, self.base / "provenance")
        processed = Path(exported["processed_root"])
        for name, original in (("input_split_manifest", split_manifest),
                               ("input_group_manifest", group_manifest)):
            recorded = pd.read_csv(processed / f"{name}.csv")
            pd.testing.assert_frame_equal(recorded, original)
        config = json.loads((processed / "preparation_config.json").read_text(encoding="utf-8"))
        provenance = config["input_manifest_provenance"]
        self.assertEqual(provenance["input_split_manifest"]["rows"], 3)
        self.assertEqual(provenance["input_group_manifest"]["canonical_csv_sha256"],
                         sha256(group_manifest.to_csv(index=False).encode("utf-8")).hexdigest())
        source_manifest = pd.read_csv(processed / "source_manifest.csv")
        self.assertTrue(source_manifest["annotation_sha256"].str.fullmatch("[0-9a-f]{64}").all())

    def test_unsafe_symlink_cannot_be_acknowledged_away(self):
        self.standard_data()
        external = self.base / "external_file.png"
        shutil.copyfile(self.root / "train" / "images" / "training.png", external)
        link = self.root / "train" / "images" / "external_link.png"
        try:
            link.symlink_to(external)
        except (OSError, NotImplementedError) as error:
            self.skipTest(f"File symlinks unavailable on this system: {error}")
        audit = self.audit()
        self.assertIn("unsafe_symlink", set(audit["issues"]["issue"]))
        plan = self.plan(audit, acknowledge_unmatched_annotations=True)
        self.assertFalse(plan["ready"])
        self.assertTrue(any("symlink" in reason for reason in plan["reasons"]))


if __name__ == "__main__":
    unittest.main()
