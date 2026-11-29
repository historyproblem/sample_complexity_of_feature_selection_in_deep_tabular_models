"""Snapshot intermediate cohort metadata from its config, without loading models."""
from __future__ import annotations

import argparse
from datetime import datetime
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
from zoneinfo import ZoneInfo


def repository_root(explicit):
    if explicit is not None:
        return explicit.expanduser().resolve()
    result = subprocess.run(["git", "rev-parse", "--show-toplevel"],
                            text=True, capture_output=True)
    if result.returncode:
        raise ValueError("Cannot locate the training checkout; pass --repo-root /path/to/repository")
    return Path(result.stdout.strip()).resolve()


def metadata_files(root):
    if not root.is_dir():
        return
    for directory, names, files in os.walk(root, followlinks=False):
        names[:] = sorted(name for name in names if name != "checkpoints")
        for name in sorted(files):
            path = Path(directory) / name
            if (path.is_symlink() or name == ".launcher.lock"
                    or name.endswith((".tar.gz", ".tgz"))
                    or path.suffix in {".pt", ".pth", ".ckpt", ".safetensors", ".tmp"}):
                continue
            yield path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/mobilenet_six_handoff.json"))
    parser.add_argument("--run-root", type=Path, help="Same custom output path as runner --output, if used")
    parser.add_argument("--log", type=Path)
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args(argv)
    try:
        repo = repository_root(args.repo_root)
        config = args.config if args.config.is_absolute() else repo / args.config
        manifest = json.loads(config.read_text(encoding="utf-8"))
        run = (args.run_root or Path(manifest["output"])).expanduser()
        run = (run if run.is_absolute() else repo / run).resolve()
        log = (args.log or repo / "outputs/logs" / (run.name + ".log")).expanduser()
        log = (log if log.is_absolute() else repo / log).resolve()
        diagnostic = {"repo_root": str(repo), "collection_cwd": str(Path.cwd()),
                      "config": str(config), "run_root": str(run), "run_exists": run.is_dir(),
                      "log": str(log), "log_exists": log.is_file(),
                      "files": [], "errors": [], "weights_included": False}
        snapshots = []
        for path in metadata_files(run):
            try:
                content = path.read_bytes()
                if content:
                    name = "outputs/runs/" + run.name + "/" + str(path.relative_to(run))
                    snapshots.append((name, content))
                    diagnostic["files"].append({"path": str(path), "bytes": len(content)})
            except OSError as exc:
                diagnostic["errors"].append(f"{path}: {exc}")
        if log.is_file():
            content = log.read_bytes()
            if content:
                snapshots.append(("outputs/logs/" + log.name, content))
                diagnostic["files"].append({"path": str(log), "bytes": len(content)})
        diagnostic["data_files"] = len(snapshots)
        diagnostic["status"] = "data_collected" if snapshots else "NO_DATA_FOUND"
        runs = repo / "outputs/runs"
        diagnostic["other_mobilenet_directories"] = (
            sorted(path.name for path in runs.iterdir() if path.name.startswith("mobilenet"))
            if runs.is_dir() else []
        )
        diagnostic_bytes = (json.dumps(diagnostic, indent=2, ensure_ascii=False) + "\n").encode()
        stamp = datetime.now(ZoneInfo("Europe/Moscow")).strftime("%Y%m%d_%H%M%S_%f")
        archive = (args.archive or repo / f"mobilenet_partial_{stamp}.tar.gz").expanduser()
        archive = (archive if archive.is_absolute() else repo / archive).resolve()
        if archive.exists():
            raise FileExistsError(f"Refusing to replace existing archive: {archive}")
        archive.parent.mkdir(parents=True, exist_ok=True)
        temporary = archive.with_suffix(archive.suffix + ".tmp")
        try:
            with tarfile.open(temporary, "w:gz") as output:
                for name, content in [("COLLECTION_DIAGNOSTICS.json", diagnostic_bytes), *snapshots]:
                    info = tarfile.TarInfo(name)
                    info.size = len(content)
                    output.addfile(info, io.BytesIO(content))
            temporary.replace(archive)
        finally:
            temporary.unlink(missing_ok=True)
        print(f"Run directory: {run}\nLog: {log}")
        print(f"Archive: {archive}\nData files: {len(snapshots)}\nBytes: {archive.stat().st_size}")
        if not snapshots:
            print("NO DATA FOUND: archive contains diagnostics only, not training results.", file=sys.stderr)
            return 2
        return 0
    except (OSError, ValueError, KeyError) as exc:
        print(f"COLLECTION ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
