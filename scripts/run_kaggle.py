"""Run private Kaggle notebooks via the official kaggle CLI Python client."""
import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
import csv
import zipfile

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs/kaggle"
FINISHED = {"COMPLETE", "ERROR", "CANCELLED", "CANCELED", "FAILED"}


def now():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)


def redact(value):
    text = str(value)
    token = os.getenv("KAGGLE_API_TOKEN")
    if token:
        text = text.replace(token, "[secret]")
    return re.sub(r"KGAT_[\w.-]+|https?://\S+\?\S+", "[redacted]", text)


def client():
    token = Path(os.getenv("KAGGLE_TOKEN_FILE", Path.home()/".kaggle/api_kaggle.txt"))
    if token.is_file() and not os.getenv("KAGGLE_API_TOKEN"):
        os.environ["KAGGLE_API_TOKEN"] = token.read_text(encoding="utf-8-sig").strip()
    from kaggle import api
    api.kernels_list(mine=True, page_size=1)
    return api


def check(path):
    import nbformat
    nb = nbformat.reads(path.read_text(encoding="utf-8-sig"), as_version=4)
    nbformat.validate(nb)
    if nb.metadata.get("kernelspec", {}).get("name") != "python3":
        raise ValueError("Kaggle cần metadata.kernelspec.name = python3")
    imports = set()
    count = 0
    for i, cell in enumerate(nb.cells):
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
            tree = ast.parse(cell.source, filename=f"{path.name} cell {i}")
            count += bool(tree.body)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    imports.update(a.name.split(".")[0] for a in node.names)
                if isinstance(node, ast.ImportFrom) and node.module:
                    imports.add(node.module.split(".")[0])
    if not count:
        raise ValueError("Notebook chưa có code.")
    nb.metadata.pop("widgets", None)
    source = nbformat.writes(nb)
    if "KGAT_" in source or re.search(r"KAGGLE_(?:KEY|API_TOKEN)\W{0,4}=", source):
        raise ValueError("Có dấu hiệu credential trong notebook.")
    deps = sorted(imports - sys.stdlib_module_names)
    print("Imports:", deps)
    if "src" in deps:
        raise ValueError("Hãy nhúng helper local trước khi push.")
    return source, deps


def status(api, ref):
    response = api.kernels_status(ref)
    return str(response.status).split(".")[-1].upper(), redact(response.failure_message or "")


def logs(api, ref, run):
    log = redact(api.kernels_logs(ref) or "")
    if log:
        path = run/"execution.log"
        previous = path.read_text(encoding="utf-8") if path.exists() else ""
        if log != previous:
            print((log[len(previous):] if log.startswith(previous) else log)[-1600:])
            path.write_text(log, encoding="utf-8")


def verify(out, name):
    files = [p for p in out.rglob("*") if p.is_file() and p.suffix != ".log"]
    if not files:
        raise ValueError("Không có artifact.")
    if name == "cpu_smoke":
        result = read(out/"smoke.json")
        if result["sum_squares"] != 385:
            raise ValueError("Sai kết quả smoke test.")
        return result
    if name == "01_data_preparation":
        reports = list(out.rglob("handoff_*.json"))
        if not reports:
            raise ValueError("Thiếu handoff.")
        report = read(max(reports, key=lambda f: f.stat().st_mtime))
        base = reports[0].parent
        for f in ("audit/summary.json", "audit/issues.csv", "run_metadata.json"):
            if not (base/f).is_file():
                raise ValueError(f"Thiếu {f}")
        if report["export"]:
            n = report["export"]["summary"]["image_count"]
            for d in ("images", "labels"):
                if len(list((base/"dataset"/d).glob("*/*"))) != n:
                    raise ValueError(f"Thiếu {d}")
            if not (base/"dataset/data.yaml").is_file():
                raise ValueError("Thiếu data.yaml")
        return {k: report[k] for k in ("status", "preparation_blockers", "audit_summary")}
    metrics = {}
    for p in files:
        if "metric" in p.name.lower() or p.name == "results.csv":
            if p.suffix == ".json":
                metrics[str(p.relative_to(out))] = read(p)
            elif p.suffix == ".csv":
                with p.open(encoding="utf-8-sig", newline="") as f:
                    rows = csv.DictReader(f)
                    last = None
                    for last in rows:
                        pass
                    metrics[str(p.relative_to(out))] = last
    return {"files": len(files), "metrics_last_record": metrics,
            "models": [str(p.relative_to(out)) for p in files if p.suffix in {".pt", ".onnx"}]}


def unpack_archive(out):
    archive = out/"nb01_artifacts.zip"
    with zipfile.ZipFile(archive) as bundle:
        names = bundle.namelist()
        if len(names) != len(set(names)):
            raise ValueError("Duplicate archive members.")
        for item in bundle.infolist():
            dest = (out/item.filename).resolve()
            if out.resolve() not in dest.parents or item.filename.startswith(("/", "\\")) or ":" in item.filename:
                raise ValueError("Unsafe archive member.")
            if (item.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError("Archive symlink.")
        checksums = json.loads(bundle.read("artifact_checksums.json"))
        if set(checksums) != set(names)-{"artifact_checksums.json"}:
            raise ValueError("Incomplete archive inventory.")
        for name, expected in checksums.items():
            content = bundle.read(name)
            if hashlib.sha256(content).hexdigest() != expected:
                raise ValueError("Archive checksum mismatch.")
            dest = out/name
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists():
                if hashlib.sha256(dest.read_bytes()).hexdigest() != expected:
                    raise ValueError("Existing output differs.")
            else:
                with dest.open("xb") as handle:
                    handle.write(content)
    return len(checksums)


def monitor(api, run, state, interval, once=False, download=False):
    ref = state["ref"]
    errors = 0
    while True:
        try:
            current, failure = status(api, ref)
            with (run/"events.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps([now(), current, failure])+"\n")
            print(ref, current, failure, flush=True)
            state.update(status=current, failure=failure)
            save(run/"state.json", state)
            try:
                logs(api, ref, run)
            except Exception as exc:
                print("Log:", redact(exc)[:300])
            if once:
                return
            if current == "COMPLETE":
                if state.get("invalid_inputs"):
                    raise ValueError("Kaggle từ chối input. Xem state.json.")
                if not download:
                    print("Output remains on Kaggle. Use --resume with --download to fetch it.")
                    return
                out = run/"output"
                paths, remaining = api.kernels_output(ref, str(out), page_size=100,
                    file_pattern=r"^nb01_artifacts\.zip$" if state.get("archive") else None)
                if remaining or any(not Path(p).is_file() for p in paths):
                    raise ValueError("Download chưa đủ file.")
                if state.get("archive"):
                    print("Verified archive files:", unpack_archive(out))
                result = verify(out, run.parent.name)
                save(run/"summary.json", result)
                print(redact(json.dumps(result, ensure_ascii=False))[:1800])
                return
            if current in FINISHED:
                raise SystemExit("Kaggle dừng. Xem execution.log và events.jsonl trước khi sửa.")
            if current not in {"QUEUED", "RUNNING", "PENDING", "STARTING", "INITIALIZING"}:
                raise SystemExit("Trạng thái bất thường. Xem quota, events.jsonl và dùng --resume.")
            errors = 0
        except Exception as exc:
            errors += 1
            print(redact(exc)[:500], flush=True)
            if errors >= 3 or once or isinstance(exc, (ValueError, KeyError)):
                raise SystemExit(f"Kiểm tra kết nối/quota/output. Tiếp tục với --resume {run.name}")
        time.sleep(interval)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--notebook", required=True, type=Path)
    for arg in ("gpu", "internet", "dry-run", "status", "archive", "download"):
        parser.add_argument("--"+arg, action="store_true")
    parser.add_argument("--resume", nargs="?", const="latest")
    parser.add_argument("--retry", metavar="FAILED_RUN")
    parser.add_argument("--interval", type=int, choices=range(30,61), default=40, metavar="30..60")
    a = parser.parse_args()
    path = a.notebook.resolve()
    name = path.stem
    base = RUNS/name
    meta = read(ROOT/"configs/kaggle"/name/"kernel-metadata.json")
    ref = meta["id"]
    if a.resume or a.status:
        key = a.resume or "latest"
        run = max(p.parent for p in base.glob("*/state.json")) if key=="latest" else base/key
        if run.resolve().parent != base.resolve():
            raise ValueError("Invalid run ID")
        state = read(run/"state.json")
        if state["ref"].rsplit("/",1)[0] != ref:
            raise ValueError("Sai notebook/version.")
        return monitor(client(),run,state,a.interval,a.status,download=a.download)
    source, deps = check(path)
    if name == "01_data_preparation":
        helper = (ROOT/"src/data/preparation.py").read_text(encoding="utf-8").strip()
        if not any("".join(c["source"]).strip()==helper for c in json.loads(source)["cells"]):
            raise ValueError("Helper nhúng trong NB01 chưa đồng bộ.")
    if name == "cpu_smoke" and a.gpu:
        raise ValueError("Smoke test chỉ dùng CPU.")
    meta.update(is_private=True, enable_gpu=a.gpu, enable_internet=a.internet, code_file=path.name)
    print(meta, flush=True)
    if a.dry_run:
        return
    api = client()
    if api.config_values.get("username") != ref.split("/")[0]:
        raise ValueError("Sai tài khoản Kaggle.")
    for data in meta["dataset_sources"]:
        api.dataset_list_files(data, page_size=1)
    for parent in meta["kernel_sources"]:
        if status(api,parent)[0] != "COMPLETE":
            raise ValueError(f"Input chưa hoàn thành: {parent}")
    base.mkdir(parents=True, exist_ok=True)
    lock = base/"push.lock"
    with lock.open("x") as f:
        f.write(str(os.getpid()))
    try:
        mine = []
        page = 1
        while True:
            batch = api.kernels_list(mine=True, page=page, page_size=100) or []
            mine.extend(batch)
            if len(batch) < 100 or any(k.ref == ref for k in batch):
                break
            page += 1
        if any(k.ref==ref for k in mine or []) or list(base.glob("*/state.json")):
            if status(api,ref)[0] not in FINISHED:
                raise ValueError("Notebook đang chạy hoặc chưa rõ trạng thái. Dùng --resume.")
        attempt = 0
        if a.retry:
            prev = base/a.retry
            if prev.resolve().parent != base.resolve() or prev != max(p.parent for p in base.glob("*/state.json")):
                raise ValueError("Chỉ retry lần gần nhất.")
            old = read(prev/"state.json")
            attempt = old["attempt"]+1
            if attempt>3 or old["status"] not in FINISHED-{"COMPLETE"}:
                raise ValueError("Không được retry hoặc đã đạt giới hạn 3 lần.")
            if (prev/"push"/path.name).read_text(encoding="utf-8")==source:
                raise ValueError("Cần sửa notebook trước khi retry.")
        run = base/now()
        folder = run/"push"
        folder.mkdir(parents=True)
        save(folder/"kernel-metadata.json", meta)
        (folder/path.name).write_text(source,encoding="utf-8")
        print("Run:",run,flush=True)
        result = api.kernels_push(str(folder))
        if result.error or not result.version_number:
            raise ValueError(result.error or "Thiếu version, kiểm tra Kaggle trước khi push lại.")
        invalid = [str(x) for key in ("invalid_dataset_sources", "invalid_kernel_sources",
                   "invalid_competition_sources") for x in (getattr(result,key,None) or [])]
        state = dict(ref=f"{ref}/{result.version_number}", url=result.url, attempt=attempt, invalid_inputs=invalid, archive=a.archive,
                     status="SUBMITTED", dependencies=deps, sha256=hashlib.sha256(source.encode()).hexdigest())
        save(run/"state.json",state)
        print(state,flush=True)
    finally:
        lock.unlink()
    monitor(api,run,state,a.interval,download=a.download)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        sys.exit(redact(exc)[:800])

