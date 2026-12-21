"""Collections and documents as the API sees them.

Every configured folder (and the uploads folder) is a read-only collection. Collections made through the
API live in data_dir/collections/<id>/, each with its own groups. Callers get opaque ids and names, never
server paths, and only see what their key may read.
"""
from __future__ import annotations

import hashlib
import json
import re
import secrets
import shutil
import threading
import time
from pathlib import Path

from ..access import EVERYONE, Principal, clean_group, user_group
from .db import Db
from .problems import ApiError, not_found


def doc_id(path: str) -> str:
    return "doc_" + hashlib.sha256(path.encode()).hexdigest()[:24]


def _folder_id(path) -> str:
    return "fld_" + hashlib.sha256(str(path).encode()).hexdigest()[:16]


class Collections:
    def __init__(self, ctx, db: Db):
        self.ctx, self.db = ctx, db
        self.cfg, self.indexer, self.policy = ctx.cfg, ctx.indexer, ctx.policy
        self.dir = (self.cfg.data_dir / "collections").resolve()
        self.lock = threading.RLock()
        self.policy.collections_dir = self.dir
        for row in db.all("SELECT * FROM collections"):
            self._attach(row)

    def _attach(self, row: dict) -> Path:
        d = self.dir / row["id"]
        d.mkdir(parents=True, exist_ok=True)
        self.policy.collection_groups[row["id"]] = self._groups(row)
        if d not in self.cfg.paths:
            self.cfg.paths.append(d)
        return d

    @staticmethod
    def _groups(row: dict) -> list[str]:
        return json.loads(row["groups"]) if row["groups"] else [user_group(row["owner"])]

    # ---------- read ----------

    def _docs_by_root(self, p: Principal) -> dict[str, list[dict]]:
        out: dict[str, list[dict]] = {}
        for d in self.indexer.documents(p if self.cfg.access_control else None):
            root = self.indexer._root_of(d["path"])
            out.setdefault(str(root), []).append(d)
        return out

    def visible(self, p: Principal) -> list[dict]:
        docs, rows = self._docs_by_root(p), {r["id"]: r for r in self.db.all("SELECT * FROM collections")}
        everything = p.admin or not self.cfg.access_control
        out = []
        for root in list(self.cfg.paths):
            mine = docs.get(str(root), [])
            if root.parent == self.dir:
                row = rows.get(root.name)
                if row is None or not (everything or p.can_read(",".join(self._groups(row)))):
                    continue
                out.append({"id": row["id"], "name": row["name"], "writable": self._may_write(row, p),
                            "groups": json.loads(row["groups"]) if row["groups"] else None, "documents": len(mine),
                            "created": row["created"], "_root": str(root)})
            elif mine or everything:  # an unreadable folder is not even named
                out.append({"id": _folder_id(root), "name": root.name, "writable": False, "groups": None,
                            "documents": len(mine), "created": None, "_root": str(root)})
        return sorted(out, key=lambda c: c["id"])

    def get(self, cid: str, p: Principal) -> dict:
        c = next((c for c in self.visible(p) if c["id"] == cid), None)
        if c is None:
            raise not_found("collection")
        return c

    def roots(self, ids: list[str], p: Principal) -> list[str]:
        by_id = {c["id"]: c["_root"] for c in self.visible(p)} if ids else {}
        if any(i not in by_id for i in ids):
            raise not_found("collection")
        return [by_id[i] for i in dict.fromkeys(ids)]

    def id_of(self, path: str) -> str:
        root = self.indexer._root_of(path)
        return "" if root is None else root.name if root.parent == self.dir else _folder_id(root)

    def describe(self, d: dict) -> dict:
        return {"id": doc_id(d["path"]), "name": d["name"], "collection_id": self.id_of(d["path"]), "size": d["size"],
                "chunks": d["chunks"], "modified": d["mtime"], "indexed": d["indexed_at"]}

    def documents(self, cid: str, p: Principal) -> list[dict]:
        root = self.get(cid, p)["_root"]
        return sorted((self.describe(d) for d in self._docs_by_root(p).get(root, [])), key=lambda d: d["id"])

    def document(self, did: str, p: Principal) -> tuple[dict, str]:
        for d in self.indexer.documents(p if self.cfg.access_control else None):
            if doc_id(d["path"]) == did:
                return self.describe(d), d["path"]
        raise not_found("document")

    # ---------- write ----------

    def _may_write(self, row: dict, p: Principal) -> bool:
        if not self.cfg.access_control or p.admin:
            return True
        return row["owner"] == p.name and p.can_read(",".join(self._groups(row)))

    def writable(self, cid: str, p: Principal) -> Path:
        c = self.get(cid, p)
        if not c["writable"]:
            raise ApiError(403, "forbidden", "This collection is read-only for this key.")
        return self.dir / c["id"]

    def _clean_groups(self, groups: list[str] | None, p: Principal) -> list[str] | None:
        if not self.cfg.access_control:
            if groups:
                raise ApiError(400, "invalid_request", "groups need access_control: true")
            return None
        if groups is None:
            if p.private:
                return None  # private to the owner
            groups = sorted(p.groups)  # a key limited to groups cannot make something it could not read back
        try:
            groups = sorted({clean_group(g) for g in groups})
        except ValueError as e:
            raise ApiError(400, "invalid_request", str(e)) from None
        if not groups or (not p.admin and set(groups) - p.groups - {EVERYONE}):
            raise ApiError(403, "forbidden", "You can only share a collection with groups this key has.")
        return groups

    def create(self, name: str, groups: list[str] | None, p: Principal) -> dict:
        groups = self._clean_groups(groups, p)
        row = {"id": "col_" + secrets.token_hex(8), "name": name, "owner": p.name,
               "groups": None if groups is None else json.dumps(groups), "created": time.time()}
        with self.lock:
            self.db.run("INSERT INTO collections (id, name, owner, groups, created) VALUES (?,?,?,?,?)", *row.values())
            self._attach(row)
        return self.get(row["id"], p)

    def update(self, cid: str, p: Principal, name: str | None, groups: list[str] | None) -> dict:
        d = self.writable(cid, p)
        if name is not None:
            self.db.run("UPDATE collections SET name=? WHERE id=?", name, cid)
        if groups is not None:
            groups = self._clean_groups(groups, p)
            with self.lock:
                self.db.run("UPDATE collections SET groups=? WHERE id=?", json.dumps(groups), cid)
                self.policy.collection_groups[cid] = groups
                for f in sorted(d.iterdir()):  # re-label before answering: a removed group loses access now
                    self.indexer.index_file(f)
        return self.get(cid, p)

    def delete(self, cid: str, p: Principal):
        d = self.writable(cid, p)
        with self.lock:
            self.db.run("DELETE FROM collections WHERE id=?", cid)
            self.policy.collection_groups.pop(cid, None)
            shutil.rmtree(d, ignore_errors=True)
            self.indexer.remove_path(d)
            if d in self.cfg.paths:
                self.cfg.paths.remove(d)

    def delete_document(self, did: str, p: Principal):
        info, path = self.document(did, p)
        d = self.writable(info["collection_id"], p)
        f = Path(path)
        if f.parent != d:
            raise not_found("document")
        with self.lock:
            f.unlink(missing_ok=True)
            self.indexer.remove_path(f)

    def add_file(self, cid: str, staged: Path, name: str) -> dict:
        """Move one staged file into the collection and index it. Safe to repeat."""
        sha = hashlib.sha256(staged.read_bytes()).hexdigest()
        with self.lock:
            d = self.dir / cid
            if cid not in self.policy.collection_groups:
                raise ApiError(404, "not_found", "The collection was deleted.")
            store = self.indexer.store
            for path in store.paths():
                if Path(path).parent == d and store.get(path)[2] == sha:
                    return {"name": name, "document_id": doc_id(path),
                            "status": "unchanged" if Path(path).name == name else "duplicate"}
            target = d / name
            known = store.get(str(target))
            tmp = d / f".part-{secrets.token_hex(6)}"
            shutil.copyfile(staged, tmp)
            tmp.replace(target)
        status = self.indexer.index_file(target)
        if status in ("skipped", "removed"):
            raise RuntimeError("could not be indexed (unreadable file, or the embedding model is not available)")
        return {"name": name, "document_id": doc_id(str(target)), "status": "updated" if known else "added"}


_PDF, _ZIP = (b"%PDF-",), (b"PK\x03\x04",)
MAGIC = {".pdf": _PDF, ".docx": _ZIP, ".xlsx": _ZIP, ".png": (b"\x89PNG",), ".jpg": (b"\xff\xd8",), ".jpeg": (b"\xff\xd8",)}


def content_matches(ext: str, head: bytes) -> bool:
    """The first bytes must fit the file type its name claims."""
    if ext in MAGIC:
        if ext == ".pdf":
            return b"%PDF-" in head[:1024]
        return head.startswith(MAGIC[ext])
    return b"\x00" not in head  # everything else we index is text


def clean_name(raw: str) -> str:
    name = str(raw or "").replace("\\", "/").split("/")[-1]
    return re.sub(r"[^\w.\- ()]+", "_", name).strip(" ._")[-120:]
