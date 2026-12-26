"""Publish a selected data directory as a private Kaggle dataset or version."""
import argparse
import hashlib
import re
import shutil
import sys
import tempfile
from pathlib import Path

from run_kaggle import RUNS, client, now, redact, save


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["create", "version"])
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--id", required=True)
    parser.add_argument("--title")
    parser.add_argument("--license", help="Kaggle license identifier")
    parser.add_argument("--notes")
    parser.add_argument("--dry-run", action="store_true")
    a = parser.parse_args()
    root = a.folder.resolve(strict=True)
    if not re.fullmatch(r"[\w-]+/[a-z0-9-]{6,50}", a.id):
        parser.error("Cần owner/dataset-slug")
    if a.action=="create" and not (a.title and a.license):
        parser.error("Cần --title và --license đã xác minh")
    if a.action=="version" and not a.notes:
        parser.error("Cần --notes")
    api = client()
    if a.id.split("/")[0] != api.config_values["username"]:
        raise ValueError("Sai owner")
    if a.action=="version":
        found = next((d for d in api.dataset_list(mine=True, search=a.id.split('/')[1])
                      if d.ref==a.id), None)
        if not found or found.is_private is not True:
            raise ValueError("Chỉ cập nhật dataset riêng tư đã xác minh.")
    files = {}
    allowed = {".jpg",".jpeg",".png",".bmp",".webp",".tif",".tiff",".xml",".txt",".csv",".yaml",".json"}
    for path in sorted(root.rglob("*")):
        if path.is_symlink() or root not in path.resolve().parents:
            raise ValueError("Liên kết ra ngoài hoặc symlink")
        if path.is_dir() or path.name==".gitkeep":
            continue
        if (path.name.lower() in {"dataset-metadata.json","api_kaggle.txt","kaggle.json","access_token"}
                or path.suffix.lower() not in allowed or any(p.startswith(".") for p in path.relative_to(root).parts)):
            raise ValueError(f"File ngoài phạm vi: {path.name}")
        with path.open("rb") as f:
            digest = hashlib.sha256()
            tail = b""
            for chunk in iter(lambda: f.read(1024*1024), b""):
                if b"KGAT_" in tail+chunk:
                    raise ValueError("Có token trong dữ liệu")
                tail = chunk[-4:]
                digest.update(chunk)
        files[path.relative_to(root).as_posix()] = digest.hexdigest()
    if not files:
        raise ValueError("Thư mục trống")
    print(a.id, a.action, len(files), "files")
    if a.dry_run:
        return
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        for rel in files:
            dest = stage/rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root/rel,dest)
        meta = {"id":a.id}
        if a.action=="create":
            meta.update(title=a.title,licenses=[{"name":a.license}])
        save(stage/"dataset-metadata.json",meta)
        options = dict(convert_to_csv=False,dir_mode="zip",quiet=True)
        result = (api.dataset_create_new(tmp,public=False,**options) if a.action=="create"
                  else api.dataset_create_version(tmp,a.notes,delete_old_versions=False,**options))
        if not result or result.status.lower()!="ok":
            raise ValueError(redact(getattr(result,"error","Upload failed")))
        history = RUNS/"datasets"/a.id.split("/")[1]
        history.mkdir(parents=True,exist_ok=True)
        save(history/(now()+".json"),dict(metadata=meta,notes=a.notes,files=files,url=result.url))
        print("Kaggle accepted:", result.url)


if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        sys.exit(redact(exc)[:500])

