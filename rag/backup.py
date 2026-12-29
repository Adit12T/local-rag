"""Backup and restore of everything that cannot be rebuilt, and the lock that keeps one server per data folder.

    python -m rag backup  backups/monday
    python -m rag restore backups/monday     (with the server stopped)

The search index is left out: it is rebuilt from the documents on the next start.
"""
from __future__ import annotations

import argparse
import shutil
import sqlite3
import time
from pathlib import Path

from .config import load_config

REBUILT = {"index.sqlite", "vectors.sqlite", "media.sqlite"}
FOLDERS = ("uploads", "collections", "api_staging")


def lock_data_dir(data_dir: Path):
    """Two servers on one folder would index the same files twice, so refuse to start a second one."""
    data_dir.mkdir(parents=True, exist_ok=True)
    f = (data_dir / "server.lock").open("a+")
    try:
        try:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except ImportError:  # Windows
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        f.close()
        raise SystemExit(f"Another local-rag server is already using {data_dir}. Stop it first, or set another data_dir.") from None
    return f


def backup(data_dir: Path, target: Path) -> list[str]:
    if target.exists() and any(target.iterdir()):
        raise SystemExit(f"{target} is not empty")
    target.mkdir(parents=True, exist_ok=True)
    target.chmod(0o700)  # password hashes, webhook secrets and private documents
    done = []
    for db in sorted(data_dir.glob("*.sqlite")):
        if db.name in REBUILT:
            continue
        src, dst = sqlite3.connect(str(db)), sqlite3.connect(str(target / db.name))
        try:
            src.backup(dst)  # consistent even while the server is running
        finally:
            src.close()
            dst.close()
        done.append(db.name)
    for name in FOLDERS:
        if (data_dir / name).is_dir():
            shutil.copytree(data_dir / name, target / name, ignore=shutil.ignore_patterns(".part-*"))
            done.append(name + "/")
    (target / "BACKUP").write_text(time.strftime("%Y-%m-%dT%H:%M:%SZ\n", time.gmtime()))
    return done


def restore(data_dir: Path, source: Path) -> list[str]:
    if not (source / "BACKUP").is_file():
        raise SystemExit(f"{source} is not a backup made by `python -m rag backup`")
    lock = lock_data_dir(data_dir)
    kept = data_dir / f"before-restore-{time.strftime('%Y%m%d-%H%M%S')}"
    done = []
    try:
        for item in sorted(data_dir.iterdir()):  # nothing is deleted: the old state moves aside
            if item.name not in ("server.lock", "models") and not item.name.startswith("before-restore-"):
                kept.mkdir(exist_ok=True)
                shutil.move(str(item), str(kept / item.name))
        for item in sorted(source.iterdir()):
            if item.name == "BACKUP":
                continue
            if item.is_dir():
                shutil.copytree(item, data_dir / item.name)
            else:
                shutil.copy2(item, data_dir / item.name)
            done.append(item.name)
    finally:
        lock.close()
    return done


def cli(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog=f"python -m rag {argv[0]}")
    parser.add_argument("folder", type=Path)
    parser.add_argument("-c", "--config", default="config.yaml")
    args = parser.parse_args(argv[1:])
    cfg = load_config(args.config)
    if argv[0] == "backup":
        print("saved: " + ", ".join(backup(cfg.data_dir, args.folder)))
    else:
        print("restored: " + ", ".join(restore(cfg.data_dir, args.folder)))
        print("The index is rebuilt on the next start. The previous data is in a before-restore-... folder.")
    return 0
