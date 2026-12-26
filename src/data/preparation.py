"""Read-only VOC audit and explicitly configured, reproducible YOLO preparation.

No function installs packages, downloads data, loads a model or starts training.
The same source is embedded in notebook 01 so its Kaggle upload is self-contained.
"""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
import hashlib
import json
import math
import random
import shutil
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
from PIL import Image


TARGET_CLASSES = {"with_mask", "without_mask"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".jfif"}
SPLIT_ALIASES = {"train": "train", "training": "train", "val": "val", "valid": "val",
                 "validation": "val", "test": "test", "testing": "test"}
IMAGE_COLUMNS = ["image_path", "width", "height", "readable", "exif_orientation", "sha256",
                 "pixel_sha256", "dhash", "split_hint", "annotation_count"]
ANNOTATION_COLUMNS = ["annotation_path", "image_path", "xml_parse_ok", "schema_ok", "object_count", "sha256"]
OBJECT_COLUMNS = ["annotation_path", "image_path", "object_index", "label", "xmin", "ymin",
                  "xmax", "ymax", "bbox_basic_valid"]
ISSUE_COLUMNS = ["severity", "issue", "image_path", "annotation_path", "detail"]
EDGE_COLUMNS = ["image_a", "image_b", "kind", "distance"]


def _inside(path, parent):
    return path == parent or parent in path.parents


def _relative_file(root, configured):
    path = Path(configured)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("Dataset subdirectories must be relative paths without '..'.")
    result = (root / path).resolve()
    if not _inside(result, root) or not result.is_dir():
        raise ValueError(f"Not a dataset subdirectory: {configured}")
    return result


def split_hint(relative_path):
    """Directory names are hints, never an approved split policy."""
    observed = {SPLIT_ALIASES[p.lower()] for p in PurePosixPath(relative_path).parts[:-1]
                if p.lower() in SPLIT_ALIASES}
    return next(iter(observed)) if len(observed) == 1 else ("ambiguous" if observed else "unknown")


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class _UnionFind:
    def __init__(self, names):
        self.parent = {name: name for name in names}

    def find(self, name):
        while name != self.parent[name]:
            self.parent[name] = self.parent[self.parent[name]]
            name = self.parent[name]
        return name

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def _near_edges(rows, threshold, max_comparisons):
    """BK-tree search over 64-bit dHash; stop explicitly if work limit is reached."""
    tree = None
    edges = []
    comparisons = 0
    for name, text_hash in rows:
        value = int(text_hash, 16)
        if tree is None:
            tree = [value, [name], {}]
            continue
        pending = [tree]
        while pending:
            node = pending.pop()
            comparisons += 1
            if comparisons > max_comparisons:
                return edges, False, comparisons
            distance = (value ^ node[0]).bit_count()
            if distance <= threshold:
                edges.extend((prior, name, "near_dhash", distance) for prior in node[1])
                if len(edges) > max_comparisons:
                    return edges[:max_comparisons], False, comparisons
            pending.extend(child for edge, child in node[2].items()
                           if distance - threshold <= edge <= distance + threshold)
        node = tree
        while True:
            distance = (value ^ node[0]).bit_count()
            if distance == 0:
                node[1].append(name)
                break
            if distance not in node[2]:
                node[2][distance] = [value, [name], {}]
                break
            node = node[2][distance]
    return edges, True, comparisons


def audit_dataset(root, *, image_dir=None, annotation_dir=None, near_threshold=4,
                  max_near_comparisons=2_000_000):
    """Read images/XML, report findings and group candidate duplicates, without writes.

    Only VOC-like XML is parsed. Presence of TXT/JSON is reported as unverified;
    absence of VOC annotations blocks downstream preparation, never implies negatives.
    Numeric class IDs, coordinate origin, official split and provenance are not inferred.
    """
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    if not isinstance(near_threshold, int) or not 0 <= near_threshold <= 16:
        raise ValueError("near_threshold must be an integer in [0, 16].")
    if not isinstance(max_near_comparisons, int) or max_near_comparisons < 1:
        raise ValueError("max_near_comparisons must be positive.")
    image_root = _relative_file(root, image_dir) if image_dir is not None else root
    annotation_root = _relative_file(root, annotation_dir) if annotation_dir is not None else root
    issues, images, annotations, objects = [], [], [], []

    def issue(kind, detail, image=None, annotation=None, severity="error"):
        issues.append((severity, kind, image, annotation, str(detail)))

    files = []
    for path in sorted(root.rglob("*")):
        if path.is_file():
            rel = path.relative_to(root).as_posix()
            if path.is_symlink() or not _inside(path.resolve(), root):
                issue("unsafe_symlink", rel)
            else:
                files.append(path)
    inventory = pd.DataFrame([(p.relative_to(root).as_posix(), p.suffix.lower(), p.stat().st_size)
                              for p in files], columns=["relative_path", "extension", "bytes"])
    image_paths = [p for p in files if p.suffix.lower() in IMAGE_EXTENSIONS and _inside(p, image_root)]
    xml_paths = [p for p in files if p.suffix.lower() == ".xml" and _inside(p, annotation_root)]
    for path in image_paths:
        rel = path.relative_to(root).as_posix()
        if path.suffix.lower() == ".jfif":
            issue("unsupported_yolo_image_extension", ".jfif is audited but not exported; Ultralytics does not list it as a supported image suffix.", rel)
        row = dict.fromkeys(IMAGE_COLUMNS)
        row.update(image_path=rel, readable=False, split_hint=split_hint(rel), annotation_count=0)
        try:
            row["sha256"] = file_sha256(path)
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                image.load()
                row.update(width=image.width, height=image.height,
                           exif_orientation=int(image.getexif().get(274, 1)))
                if min(image.width, image.height) <= 9:
                    issue("image_too_small", "Ultralytics requires each image dimension to exceed 9 pixels.", rel)
                if getattr(image, "n_frames", 1) != 1:
                    issue("multi_frame_image", "Multi-frame images require an explicit conversion policy.", rel)
                rgb = image.convert("RGB")
                digest = hashlib.sha256(f"{image.width}x{image.height}:RGB:".encode())
                digest.update(rgb.tobytes())
                row["pixel_sha256"] = digest.hexdigest()
                small = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
                bits = small[:, 1:] > small[:, :-1]
                number = sum(int(bit) << i for i, bit in enumerate(bits.ravel()))
                row["dhash"] = f"{number:016x}"
                row["readable"] = True
                if row["exif_orientation"] != 1:
                    issue("exif_orientation", "Orientation is not 1; no automatic box/image transform.", rel)
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
            issue("unreadable_image", error, rel)
        images.append(row)
    images_df = pd.DataFrame(images, columns=IMAGE_COLUMNS)
    by_name, by_stem = defaultdict(list), defaultdict(list)
    for rel in images_df["image_path"]:
        by_name[PurePosixPath(rel).name].append(rel)
        by_stem[PurePosixPath(rel).stem].append(rel)
    image_lookup = {row["image_path"]: row for row in images}

    for path in xml_paths:
        rel = path.relative_to(root).as_posix()
        annotation = dict(annotation_path=rel, image_path=None, xml_parse_ok=False,
                          schema_ok=False, object_count=0, sha256=None)
        try:
            raw = path.read_bytes()
            annotation["sha256"] = hashlib.sha256(raw).hexdigest()
            if b"<!DOCTYPE" in raw.upper() or b"<!ENTITY" in raw.upper():
                raise ValueError("DTD/entity declarations are unsupported.")
            tree = ET.fromstring(raw)
            annotation["xml_parse_ok"] = True
            if tree.tag != "annotation":
                raise ValueError(f"Expected VOC <annotation>, got <{tree.tag}>.")
            annotation["schema_ok"] = True
            filename = (tree.findtext("filename") or "").strip().replace("\\", "/")
            if filename:
                parts = PurePosixPath(filename)
                if parts.is_absolute() or ".." in parts.parts or ":" in filename:
                    raise ValueError("Unsafe filename in annotation; expected relative filename.")
                candidates = by_name.get(parts.name, []).copy()
                exact = [p for p in candidates if p == filename]
                if exact:
                    candidates = exact
            else:
                candidates = by_stem.get(path.stem, []).copy()
            hint = split_hint(rel)
            if hint in {"train", "val", "test"}:
                candidates = [p for p in candidates if split_hint(p) == hint]
            if len(candidates) != 1:
                issue("annotation_unmatched_or_ambiguous", f"Candidates: {candidates}", annotation=rel)
                image_name = None
            else:
                image_name = candidates[0]
                annotation["image_path"] = image_name
                image_info = image_lookup[image_name]
                if image_info["readable"]:
                    try:
                        xml_width = int(tree.findtext("size/width", ""))
                        xml_height = int(tree.findtext("size/height", ""))
                        if (xml_width, xml_height) != (image_info["width"], image_info["height"]):
                            issue("xml_size_mismatch", f"XML: {xml_width}x{xml_height}", image_name, rel)
                    except ValueError:
                        issue("xml_size_invalid", "Missing/non-integer width or height.", image_name, rel)
            seen_boxes = set()
            for index, obj in enumerate(tree.findall("object")):
                label = (obj.findtext("name") or "").strip()
                values = []
                try:
                    values = [float(obj.findtext(f"bndbox/{key}", ""))
                              for key in ("xmin", "ymin", "xmax", "ymax")]
                    finite = all(math.isfinite(v) for v in values)
                except ValueError:
                    values, finite = [None] * 4, False
                valid = finite and values[0] <= values[2] and values[1] <= values[3]
                if image_name and image_lookup[image_name]["readable"] and finite:
                    info = image_lookup[image_name]
                    valid = valid and 0 <= values[0] <= values[2] <= info["width"] and 0 <= values[1] <= values[3] <= info["height"]
                if not valid:
                    issue("invalid_bbox", f"object {index}: {values}", image_name, rel)
                if not label:
                    issue("empty_label", f"object {index}", image_name, rel)
                elif label not in TARGET_CLASSES:
                    issue("out_of_scope_label", label, image_name, rel, "warning")
                signature = (label, *values)
                if signature in seen_boxes:
                    issue("duplicate_object", f"object {index}: {signature}", image_name, rel)
                seen_boxes.add(signature)
                objects.append((rel, image_name, index, label, *values, bool(valid)))
            annotation["object_count"] = len(tree.findall("object"))
        except (ET.ParseError, OSError, ValueError) as error:
            issue("xml_invalid", error, annotation=rel)
        annotations.append(annotation)
    annotations_df = pd.DataFrame(annotations, columns=ANNOTATION_COLUMNS)
    objects_df = pd.DataFrame(objects, columns=OBJECT_COLUMNS)
    counts = Counter(annotations_df["image_path"].dropna())
    images_df["annotation_count"] = images_df["image_path"].map(counts).fillna(0).astype(int)
    for row in images_df.itertuples():
        if row.annotation_count != 1:
            issue("image_annotation_count", f"Expected one XML; matched {row.annotation_count}.", row.image_path)
        if row.split_hint == "ambiguous":
            issue("ambiguous_split_hint", "Path includes conflicting split names.", row.image_path, severity="warning")
    edges = []
    for column, kind in (("sha256", "exact_bytes"), ("pixel_sha256", "exact_pixels")):
        for _, group in images_df.dropna(subset=[column]).groupby(column):
            names = sorted(group["image_path"])
            edges.extend((names[0], name, kind, 0) for name in names[1:])
    near, near_complete, comparisons = _near_edges(
        images_df.dropna(subset=["dhash"])[["image_path", "dhash"]].itertuples(index=False, name=None),
        near_threshold, max_near_comparisons)
    edges.extend(near)
    edges_df = pd.DataFrame(edges, columns=EDGE_COLUMNS)
    unsupported = inventory.loc[inventory["extension"].isin([".txt", ".json"]), "relative_path"].tolist()
    summary = {
        "audit_utc": datetime.now(timezone.utc).isoformat(), "dataset_root": str(root),
        "image_files": len(images_df), "readable_images": int(images_df["readable"].sum()),
        "xml_files": len(annotations_df), "xml_parsed": int(annotations_df["xml_parse_ok"].sum()),
        "annotated_objects": len(objects_df), "observed_labels": sorted(set(objects_df["label"])),
        "out_of_scope_labels": sorted(set(objects_df["label"]) - TARGET_CLASSES),
        "unsupported_or_metadata_txt_json": unsupported, "near_search_complete": near_complete,
        "near_comparisons": comparisons, "near_threshold": near_threshold,
        "source_and_license": "TBD", "coordinate_convention": "TBD", "class_id_mapping": "TBD",
        "official_split_policy": "TBD", "limitations": [
            "dHash is a candidate screen, not proof of semantic identity or source independence.",
            "Byte/pixel hashes cannot identify all related subjects or acquisition sessions.",
            "No cleaning, split creation, class-ID assignment, model inference or training in audit.",
        ],
    }
    tables = {"inventory": inventory, "images": images_df, "annotations": annotations_df,
              "objects": objects_df, "issues": pd.DataFrame(issues, columns=ISSUE_COLUMNS),
              "duplicate_candidates": edges_df}
    return {"root": root, "summary": summary, "tables": tables, **tables, "edges": edges_df}


def _safe_output(run_dir, source):
    run_dir, source = Path(run_dir).resolve(), Path(source).resolve()
    if _inside(run_dir, source) or _inside(source, run_dir):
        raise ValueError("Output must be separate from source data, not its ancestor or child.")
    # Kaggle Input is read-only and must never be an output destination.
    if "input" in [p.lower() for p in run_dir.parts] and "kaggle" in [p.lower() for p in run_dir.parts]:
        raise ValueError("Cannot write inside Kaggle Input.")
    return run_dir


def _write_json(path, payload):
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)


def _write_csv(path, frame):
    with Path(path).open("x", encoding="utf-8-sig", newline="") as handle:
        frame.to_csv(handle, index=False)


def save_audit(audit, run_dir):
    """Create run_dir/audit exclusively; run_dir may already exist."""
    output = _safe_output(run_dir, audit["root"]) / "audit"
    output.mkdir(parents=True, exist_ok=False)
    for name, table in audit["tables"].items():
        _write_csv(output / f"{name}.csv", table)
    _write_json(output / "summary.json", audit["summary"])
    return output


def _load_manifest(value, columns):
    frame = value.copy() if isinstance(value, pd.DataFrame) else pd.read_csv(value, dtype=str, keep_default_na=False)
    if not set(columns).issubset(frame.columns):
        raise ValueError(f"Manifest requires columns: {columns}")
    if frame["image_path"].duplicated().any():
        raise ValueError("Manifest must contain each image exactly once.")
    frame["image_path"] = frame["image_path"].astype(str)
    for text in frame["image_path"]:
        path = PurePosixPath(text)
        if path.is_absolute() or ".." in path.parts or "\\" in text or ":" in text:
            raise ValueError(f"Unsafe manifest path: {text}")
    return frame


def prepare_dataset(audit, *, class_to_id=None, coordinate_convention=None,
                    extra_label_policy=None, invalid_image_policy=None, allow_negative_images=False,
                    split_mode=None, approve_existing_split=False, split_manifest=None,
                    group_manifest=None, approve_create_split=False, split_ratios=None,
                    seed=42, acknowledge_related_image_limit=False,
                    acknowledge_unmatched_annotations=False):
    """Build a reviewed plan in memory. Missing decisions return ready=False.

    Policies 'exclude_images' quarantine the entire image. No box clipping, label
    remapping, automatic deduplication or deletion of original files is performed.
    New splits require explicit approval and user-supplied train/val/test ratios.
    """
    reasons = []
    images, objects = audit["images"].copy(), audit["objects"].copy()
    annotations, issues = audit["annotations"], audit["issues"]
    for policy in (extra_label_policy, invalid_image_policy):
        if policy not in (None, "block", "exclude_images"):
            raise ValueError("Policies must be None, 'block' or 'exclude_images'.")
    if coordinate_convention not in (None, "voc_1based_inclusive", "zero_based_half_open"):
        raise ValueError("Unsupported coordinate_convention.")
    if split_mode not in (None, "existing", "manifest", "create"):
        raise ValueError("split_mode must be None, existing, manifest or create.")
    if class_to_id is None:
        reasons.append("Set class_to_id explicitly after reviewing observed labels.")
    elif set(class_to_id) != TARGET_CLASSES or set(class_to_id.values()) != {0, 1} or any(type(v) is not int for v in class_to_id.values()):
        raise ValueError("class_to_id must explicitly map with_mask and without_mask to distinct integer IDs 0 and 1.")
    if coordinate_convention is None:
        reasons.append("Confirm coordinate_convention before conversion.")
    if not len(images) or not len(annotations):
        reasons.append("Images and supported VOC XML annotations are required; TXT/JSON is not parsed.")
    if not audit["summary"]["near_search_complete"]:
        reasons.append("Near-duplicate search reached its work limit; raise limit and rerun audit.")
    if not acknowledge_related_image_limit:
        reasons.append("Review duplicate candidates/source groups and set acknowledge_related_image_limit=True; hashes alone cannot certify independence.")
    unmatched = annotations.loc[annotations["image_path"].isna()]
    global_errors = issues.loc[issues["image_path"].isna() & issues["severity"].eq("error")]
    if issues["issue"].eq("unsafe_symlink").any():
        reasons.append("Unsafe/out-of-root symlink files found; use a source without these filesystem entries. Orphan acknowledgement cannot bypass this check.")
    if (len(unmatched) or len(global_errors)) and not acknowledge_unmatched_annotations:
        reasons.append("Review unmatched/invalid XML and global file issues; acknowledge_unmatched_annotations is required to disregard orphan annotations.")
    observed = set(objects["label"]) - {""}
    if not TARGET_CLASSES.issubset(observed):
        reasons.append(f"Target labels not observed: {sorted(TARGET_CLASSES - observed)}")

    all_names = set(images["image_path"])
    uf = _UnionFind(all_names)
    for edge in audit["edges"].itertuples():
        uf.union(edge.image_a, edge.image_b)
    source_manifest = None
    if split_manifest is not None:
        source_manifest = _load_manifest(split_manifest, ["image_path", "split"])
        if set(source_manifest["image_path"]) != all_names:
            raise ValueError("Split manifest must cover all audited images exactly, including exclusions.")
        if not source_manifest["split"].isin(["train", "val", "test"]).all():
            raise ValueError("Split names must be exactly train, val, test.")
    group_frames = []
    if group_manifest is not None:
        group_frames.append(_load_manifest(group_manifest, ["image_path", "group_id"]))
    if source_manifest is not None and "group_id" in source_manifest:
        group_frames.append(source_manifest[["image_path", "group_id"]])
    for groups in group_frames:
        if set(groups["image_path"]) - all_names:
            raise ValueError("Group manifest refers to images outside the audit.")
        if groups["group_id"].isna().any() or groups["group_id"].astype(str).str.strip().eq("").any():
            raise ValueError("Group IDs must be nonempty; omit ungrouped image rows instead.")
        for _, group in groups.groupby("group_id"):
            names = sorted(group["image_path"])
            for other in names[1:]:
                uf.union(names[0], other)
    images["group_id"] = images["image_path"].map(lambda name: hashlib.sha256(uf.find(name).encode()).hexdigest()[:20])
    invalid_names = set(issues.loc[issues["severity"].eq("error") & issues["image_path"].notna(), "image_path"])
    invalid_names |= set(images.loc[~images["readable"] | images["annotation_count"].ne(1), "image_path"])
    extra_names = set(objects.loc[~objects["label"].isin(TARGET_CLASSES) & objects["label"].ne(""), "image_path"].dropna())
    negative_names = set(annotations.loc[annotations["object_count"].eq(0) & annotations["schema_ok"], "image_path"].dropna())
    if negative_names and not allow_negative_images:
        invalid_names |= negative_names
    normalized = []
    if coordinate_convention is not None:
        lookup = images.set_index("image_path")
        for obj in objects.itertuples():
            if obj.image_path not in all_names or not obj.bbox_basic_valid:
                continue
            info = lookup.loc[obj.image_path]
            if not info["readable"]:
                continue
            xmin, ymin, xmax, ymax = obj.xmin, obj.ymin, obj.xmax, obj.ymax
            if coordinate_convention == "voc_1based_inclusive":
                xmin -= 1
                ymin -= 1
            width, height = info["width"], info["height"]
            if not (0 <= xmin < xmax <= width and 0 <= ymin < ymax <= height):
                invalid_names.add(obj.image_path)
                continue
            normalized.append((obj.image_path, obj.object_index, obj.label, xmin, ymin, xmax, ymax,
                               (xmin + xmax) / (2 * width), (ymin + ymax) / (2 * height),
                               (xmax - xmin) / width, (ymax - ymin) / height))
    if invalid_names and invalid_image_policy != "exclude_images":
        reasons.append(f"{len(invalid_names)} invalid/unverified image(s); review or approve invalid_image_policy='exclude_images'.")
    if extra_names and extra_label_policy != "exclude_images":
        reasons.append(f"Out-of-scope labels present; decide extra_label_policy before excluding {len(extra_names)} whole image(s).")
    excluded = (invalid_names if invalid_image_policy == "exclude_images" else set()) | (extra_names if extra_label_policy == "exclude_images" else set())
    log = []
    for name in sorted(all_names):
        why = []
        if name in invalid_names:
            why.append("invalid_or_unverified_image_or_annotation")
        if name in extra_names:
            why.append("out_of_scope_label")
        log.append((name, "excluded" if name in excluded else "retained", ";".join(why)))
    cleaning_log = pd.DataFrame(log, columns=["image_path", "action", "reason"])
    images["split"] = None
    if split_mode == "existing":
        if not approve_existing_split:
            reasons.append("Approve official existing splits explicitly; folder names are only hints.")
        elif not images["split_hint"].isin(["train", "val", "test"]).all():
            reasons.append("Existing split hints are missing or ambiguous; supply a verified manifest.")
        else:
            images["split"] = images["split_hint"]
    elif split_mode == "manifest":
        if source_manifest is None:
            reasons.append("Supply split_manifest for split_mode='manifest'.")
        else:
            images["split"] = images["image_path"].map(source_manifest.set_index("image_path")["split"])
    elif split_mode == "create":
        if not approve_create_split:
            reasons.append("Creating/replacing splits requires approve_create_split=True after reviewing official split policy.")
        if split_ratios is None:
            reasons.append("Supply explicit train/val/test split_ratios; no default split is created.")
        elif set(split_ratios) != {"train", "val", "test"} or any(not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0 for v in split_ratios.values()) or not math.isclose(sum(split_ratios.values()), 1.0, abs_tol=1e-9):
            raise ValueError("split_ratios must have positive train, val, test values summing to 1.")
        if approve_create_split and split_ratios is not None:
            eligible = images.loc[~images["image_path"].isin(excluded)]
            grouped = [(key, len(group)) for key, group in eligible.groupby("group_id")]
            random.Random(seed).shuffle(grouped)
            grouped.sort(key=lambda item: item[1], reverse=True)
            targets = {key: len(eligible) * split_ratios[key] for key in ("train", "val", "test")}
            counts = Counter()
            assignments = {}
            for index, (key, size) in enumerate(grouped):
                empty_splits = [s for s in targets if counts[s] == 0]
                remaining_groups = len(grouped) - index
                choices = empty_splits if remaining_groups <= len(empty_splits) else list(targets)
                split = max(choices, key=lambda s: targets[s] - counts[s])
                assignments[key] = split
                counts[split] += size
            images["split"] = images["group_id"].map(assignments)
    else:
        reasons.append("Select an approved split_mode: existing, manifest or create.")
    # Check groups on all assigned source images before exclusions hide a crossing.
    crossing = images.dropna(subset=["split"]).groupby("group_id")["split"].nunique()
    if crossing.gt(1).any():
        reasons.append("Related/exact/near-duplicate groups cross splits. Review manifest/source groups; no automatic reassignment.")
    manifest = images.loc[~images["image_path"].isin(excluded)].copy()
    unique_annotations = annotations.loc[annotations["image_path"].notna() & ~annotations["image_path"].duplicated(keep=False)].set_index("image_path")
    manifest["annotation_path"] = manifest["image_path"].map(unique_annotations["annotation_path"])
    manifest["annotation_sha256"] = manifest["image_path"].map(unique_annotations["sha256"])
    normalized_df = pd.DataFrame(normalized, columns=["image_path", "object_index", "label", "xmin", "ymin", "xmax", "ymax", "x_center", "y_center", "box_width", "box_height"])
    normalized_df = normalized_df.loc[normalized_df["image_path"].isin(manifest["image_path"])].copy()
    normalized_df["box_area_ratio"] = normalized_df["box_width"] * normalized_df["box_height"]
    if class_to_id is not None:
        normalized_df["class_id"] = normalized_df["label"].map(class_to_id)
    if not len(manifest):
        reasons.append("No retained images.")
    for split in ("train", "val", "test"):
        if not manifest["split"].eq(split).any():
            reasons.append(f"No retained images assigned to {split}.")
    train_names = set(manifest.loc[manifest["split"].eq("train"), "image_path"])
    if train_names and not TARGET_CLASSES.issubset(set(normalized_df.loc[normalized_df["image_path"].isin(train_names), "label"])):
        reasons.append("Retained train split does not contain both target classes; review approved data/split policy.")
    input_manifests = {}
    if source_manifest is not None:
        input_manifests["input_split_manifest"] = source_manifest
    if group_manifest is not None:
        input_manifests["input_group_manifest"] = group_frames[0]
    manifest_provenance = {name: {"rows": len(frame), "canonical_csv_sha256": hashlib.sha256(frame.to_csv(index=False).encode("utf-8")).hexdigest()}
                           for name, frame in input_manifests.items()}
    config = {"class_to_id": class_to_id, "coordinate_convention": coordinate_convention,
              "extra_label_policy": extra_label_policy, "invalid_image_policy": invalid_image_policy,
              "allow_negative_images": allow_negative_images, "split_mode": split_mode,
              "approve_existing_split": approve_existing_split, "approve_create_split": approve_create_split,
              "split_ratios": split_ratios, "seed": seed,
              "acknowledge_related_image_limit": acknowledge_related_image_limit,
              "acknowledge_unmatched_annotations": acknowledge_unmatched_annotations,
              "near_threshold": audit["summary"]["near_threshold"],
              "input_manifest_provenance": manifest_provenance}
    return {"ready": not reasons, "reasons": reasons, "manifest": manifest,
            "objects": normalized_df, "cleaning_log": cleaning_log,
            "groups": images[["image_path", "group_id", "split"]].copy(), "config": config,
            "input_manifests": input_manifests}


def export_dataset(audit, plan, run_dir):
    """Copy retained images and write normalized labels; exclusive output, no overwrite."""
    if not plan["ready"]:
        raise ValueError("Preparation is blocked: " + " | ".join(plan["reasons"]))
    run_dir = Path(run_dir).resolve()
    # A run can hold sibling cleaned_voc and dataset directories. Validate the
    # actual write destinations rather than rejecting their shared container.
    _safe_output(run_dir / "dataset", audit["root"])
    _safe_output(run_dir / "processed", audit["root"])
    output, processed = run_dir / "dataset", run_dir / "processed"
    if output.exists() or processed.exists():
        raise FileExistsError("Dataset/processed already exists; use a fresh run directory.")
    output.mkdir(parents=True, exist_ok=False)
    processed.mkdir(parents=True, exist_ok=False)
    manifest, objects = plan["manifest"].copy(), plan["objects"].copy()
    for row in manifest.itertuples():
        annotation_path = (audit["root"] / row.annotation_path).resolve()
        if not _inside(annotation_path, audit["root"]) or file_sha256(annotation_path) != row.annotation_sha256:
            raise ValueError(f"Source annotation changed or escaped dataset root: {row.annotation_path}")
    for split in ("train", "val", "test"):
        (output / "images" / split).mkdir(parents=True, exist_ok=False)
        (output / "labels" / split).mkdir(parents=True, exist_ok=False)
    export_rows = []
    for row in manifest.itertuples():
        source = (audit["root"] / row.image_path).resolve()
        if not _inside(source, audit["root"]) or file_sha256(source) != row.sha256:
            raise ValueError(f"Source changed or escaped dataset root: {row.image_path}")
        identifier = hashlib.sha256(row.image_path.encode("utf-8")).hexdigest()
        destination_image = output / "images" / row.split / (identifier + source.suffix.lower())
        destination_label = output / "labels" / row.split / (identifier + ".txt")
        with source.open("rb") as src, destination_image.open("xb") as dest:
            shutil.copyfileobj(src, dest)
        rows = objects.loc[objects["image_path"].eq(row.image_path)]
        with destination_label.open("x", encoding="utf-8") as handle:
            for box in rows.itertuples():
                if pd.isna(box.class_id):
                    raise ValueError("Unmapped class in export plan.")
                values = (box.x_center, box.y_center, box.box_width, box.box_height)
                if not all(math.isfinite(v) and 0 <= v <= 1 for v in values) or min(values[2:]) <= 0:
                    raise ValueError("Invalid normalized box in export plan.")
                handle.write(f"{int(box.class_id)} " + " ".join(f"{v:.10f}" for v in values) + "\n")
        export_rows.append((row.image_path, row.split, row.group_id, row.sha256, row.pixel_sha256,
                            destination_image.relative_to(output).as_posix(),
                            destination_label.relative_to(output).as_posix(), len(rows)))
    export_manifest = pd.DataFrame(export_rows, columns=["source_image_path", "split", "group_id", "source_sha256", "source_pixel_sha256", "image_path", "label_path", "object_count"])
    # No 'path: .' key: Ultralytics resolves train/val/test relative to YAML's parent.
    mapping = plan["config"]["class_to_id"]
    names = {class_id: name for name, class_id in mapping.items()}
    yaml_text = "# Paths relative to this YAML; keep it with the dataset when relocating.\n"
    yaml_text += "train: images/train\nval: images/val\ntest: images/test\nnames:\n"
    yaml_text += "".join(f"  {i}: {names[i]}\n" for i in sorted(names))
    with (output / "data.yaml").open("x", encoding="utf-8") as handle:
        handle.write(yaml_text)
    # Validate the materialized data, not only the in-memory plan.
    for row in export_manifest.itertuples():
        image_path, label_path = output / row.image_path, output / row.label_path
        if file_sha256(image_path) != row.source_sha256:
            raise ValueError("Copied image failed source hash verification.")
        lines = label_path.read_text(encoding="utf-8").splitlines()
        if len(lines) != row.object_count:
            raise ValueError("Written label count differs from export manifest.")
        for line in lines:
            fields = line.split()
            if len(fields) != 5 or fields[0] not in {"0", "1"}:
                raise ValueError("Invalid YOLO label record.")
            x, y, w, h = map(float, fields[1:])
            if not all(math.isfinite(v) and 0 <= v <= 1 for v in (x, y, w, h)) or min(w, h) <= 0:
                raise ValueError("Invalid YOLO coordinate range.")
            if min(x - w / 2, y - h / 2) < -1e-8 or max(x + w / 2, y + h / 2) > 1 + 1e-8:
                raise ValueError("Exported bounding box extends outside the image.")
    for key in ("group_id", "source_sha256", "source_pixel_sha256"):
        if export_manifest.groupby(key)["split"].nunique().gt(1).any():
            raise ValueError(f"Leakage check failed: {key} crosses splits.")
    _write_csv(processed / "source_manifest.csv", manifest)
    _write_csv(processed / "cleaning_log.csv", plan["cleaning_log"])
    _write_csv(processed / "related_groups.csv", plan["groups"])
    _write_csv(processed / "normalized_objects.csv", objects)
    for name, frame in plan["input_manifests"].items():
        _write_csv(processed / f"{name}.csv", frame)
    _write_csv(output / "manifest.csv", export_manifest)
    _write_json(processed / "preparation_config.json", plan["config"])
    summary = {"export_utc": datetime.now(timezone.utc).isoformat(),
               "image_count": len(export_manifest), "object_count": int(export_manifest["object_count"].sum()),
               "images_per_split": {str(k): int(v) for k, v in export_manifest["split"].value_counts().items()},
               "class_to_id": mapping, "source_dataset_root": str(audit["root"]),
               "validation": "passed file hashes, label ranges/counts, group and exact-duplicate split checks",
               "source_group_independence": "Not proven; review source/subject/session groups and duplicate candidates.",
               "source_and_license": "TBD", "seed": plan["config"]["seed"]}
    _write_json(output / "preparation_summary.json", summary)
    return {"dataset_root": output, "yaml": output / "data.yaml", "summary": summary,
            "manifest": export_manifest, "processed_root": processed}
