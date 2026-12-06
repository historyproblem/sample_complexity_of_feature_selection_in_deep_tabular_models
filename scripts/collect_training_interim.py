"""Snapshot current pruning metadata/logs without touching training or checkpoints."""
import argparse
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import tarfile

RUNS = (
    "outputs/runs/resnet_recovery4_then_mobilenet8_20261206",
    "outputs/runs/pruning_stochastic_weaker_lambda2_20261206",
    "outputs/runs/pruning_stochastic_large_search3_20261205",
)
LOGS = ("resnet_recovery4_mobile8*.log", "pruning_stochastic_weaker_lambda2*.log",
        "pruning_stochastic_large_search3*.log")
TEXT = {".json", ".jsonl", ".csv", ".tsv", ".yaml", ".yml", ".log", ".txt"}


def collect(root, output=None):
    root = Path(root).resolve()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = Path(output or root / f"pruning_interim_{stamp}_{os.getpid()}.tar.gz").resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    manifest = {"created_utc": stamp, "roots": list(RUNS), "missing_roots": [],
                "files": [], "skipped_large": [], "errors": [], "nonempty_files": 0,
                "scope": "text metadata/log byte snapshots; no weights, predictions or channel history"}
    files = set()
    for relative in RUNS:
        directory = root / relative
        if not directory.is_dir():
            manifest["missing_roots"].append(relative)
            continue
        for parent, directories, names in os.walk(directory, followlinks=False):
            directories[:] = [n for n in directories if n not in {"checkpoints", ".ipynb_checkpoints"}]
            for name in names:
                path = Path(parent) / name
                if path.suffix.lower() in TEXT and "channel_history" not in name:
                    files.add(path)
    for pattern in LOGS:
        files.update(root.glob(pattern))
    with tarfile.open(output, "w:gz") as archive:
        for path in sorted(files):
            relative = path.relative_to(root).as_posix()
            try:
                if path.is_symlink() or not path.is_file():
                    continue
                info = path.stat()
                if info.st_size > 64 * 1024 * 1024:
                    manifest["skipped_large"].append({"path": relative, "bytes": info.st_size})
                    continue
                # Pack the read byte snapshot, avoiding tar's file-changed warning
                # when live training appends logs or replaces status/history files.
                content = path.read_bytes()
                member = tarfile.TarInfo(relative)
                member.size, member.mtime = len(content), int(info.st_mtime)
                archive.addfile(member, io.BytesIO(content))
                manifest["files"].append({"path": relative, "bytes": len(content)})
                manifest["nonempty_files"] += bool(content)
            except OSError as exc:
                manifest["errors"].append({"path": relative, "error": str(exc)})
        content = (json.dumps(manifest, indent=2) + "\n").encode()
        member = tarfile.TarInfo("COLLECTION_MANIFEST.json")
        member.size = len(content)
        archive.addfile(member, io.BytesIO(content))
    print(f"Archive: {output}")
    print(f"Nonempty files: {manifest['nonempty_files']}; missing run dirs: {manifest['missing_roots']}; "
          f"read errors: {len(manifest['errors'])}; skipped large files: {len(manifest['skipped_large'])}")
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    manifest = collect(args.root, args.output)
    return 0 if manifest["nonempty_files"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
