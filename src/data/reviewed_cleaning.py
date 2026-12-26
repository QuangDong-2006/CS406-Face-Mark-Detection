"""Apply only the image exclusions and individual box edits approved by the user."""
from pathlib import Path
import hashlib
import json
import shutil
import xml.etree.ElementTree as ET


def apply_reviewed_cleaning(audit, output, decisions):
    root, output = Path(audit["root"]).resolve(), Path(output).resolve()
    if root == output or root in output.parents or output in root.parents:
        raise ValueError("Output must be separate from source.")
    images = audit["images"].set_index("image_path")
    annotations = audit["annotations"].set_index("image_path")
    objects = audit["objects"]
    excluded = set(decisions["excluded_images"])
    observed = set(objects.loc[objects.label.eq("mask_weared_incorrect"), "image_path"])
    if excluded != observed:
        raise ValueError("Third-label image set differs from the approved review.")
    edits = {}
    for edit in decisions["corrections"]:
        name = edit["image_path"]
        if name in excluded or name in edits:
            raise ValueError("Excluded image or repeated correction.")
        before = edit["before"]
        if before[2] != 401 or edit["after_xmax"] != 400 or images.loc[name, "width"] != 400:
            raise ValueError("Correction outside approved scope.")
        edits[name] = edit
    retained = sorted(set(images.index) - excluded)
    def digest(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()
    def safe(name):
        p = (root / name).resolve()
        if root not in p.parents:
            raise ValueError("Source path escaped root.")
        return p
    prepared = {}
    for name in retained:
        row = annotations.loc[name]
        xml = safe(row.annotation_path)
        if digest(xml) != row.sha256 or digest(safe(name)) != images.loc[name, "sha256"]:
            raise ValueError("Source changed since audit.")
        tree = ET.parse(xml)
        if name in edits:
            edit = edits[name]
            if row.annotation_path != edit["annotation_path"] or row.sha256 != edit["annotation_sha256"]:
                raise ValueError("Annotation differs from the approved review.")
            obj = tree.getroot().findall("object")[edit["object_index"]]
            bbox = obj.find("bndbox")
            actual = [float(bbox.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")]
            if actual != edit["before"] or obj.findtext("name") != edit["label"]:
                raise ValueError("Object differs from the approved review.")
            bbox.find("xmax").text = "400"
        for obj in tree.getroot().findall("object"):
            box = obj.find("bndbox")
            x1,y1,x2,y2 = [float(box.findtext(k)) for k in ("xmin","ymin","xmax","ymax")]
            if not (0 <= x1 < x2 <= images.loc[name,"width"] and 0 <= y1 < y2 <= images.loc[name,"height"]):
                raise ValueError("Remaining invalid box after reviewed corrections.")
        prepared[name] = (xml, row.annotation_path, tree)
    output.mkdir(parents=True, exist_ok=False)
    logs = []
    for name in retained:
        xml, rel, tree = prepared[name]
        for source, dest in ((safe(name),output/name),(xml,output/rel)):
            dest.parent.mkdir(parents=True,exist_ok=True)
            if dest.exists():
                raise FileExistsError(dest)
            if source == xml and name in edits:
                tree.write(dest,encoding="utf-8",xml_declaration=True)
            else:
                shutil.copyfile(source,dest)
            if source != xml or name not in edits:
                if digest(source) != digest(dest):
                    raise ValueError("Copy verification failed.")
        if name in edits:
            edit = edits[name]
            logs.append({**edit, "after": [edit["before"][0],edit["before"][1],400,edit["before"][3]],
                         "derived_annotation_sha256": digest(output/rel)})
        if digest(xml) != annotations.loc[name,"sha256"] or digest(safe(name)) != images.loc[name,"sha256"]:
            raise ValueError("Original source hash changed.")
    report = dict(excluded_images=sorted(excluded), excluded_count=len(excluded),
                  retained_count=len(retained), corrected_box_count=len(logs),
                  corrections=logs, source_unchanged=True, split_created=False)
    with (output/"cleaning_log.json").open("x",encoding="utf-8") as handle:
        json.dump(report,handle,ensure_ascii=False,indent=2)
    return report
