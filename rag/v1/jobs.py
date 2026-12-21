"""Background ingestion: a queue in SQLite and one worker thread, no extra services.

Files are saved first and indexed later, so an upload returns at once and survives a restart.
One worker, separate from the answer slots: a big upload slows itself down, not the questions.
"""
from __future__ import annotations

import json
import logging
import secrets
import shutil
import threading
import time
from pathlib import Path

from .db import Db
from .problems import ApiError, not_found

log = logging.getLogger("rag.jobs")
MAX_ATTEMPTS = 3
FINAL = ("succeeded", "failed", "cancelled")


def _public(r: dict) -> dict:
    return {"id": r["id"], "kind": r["kind"], "status": r["status"], "collection_id": r["collection"],
            "created": r["created"], "started": r["started"], "finished": r["finished"], "attempts": r["attempts"],
            "documents": json.loads(r["result"] or "[]"), "error": r["error"]}


class Jobs:
    def __init__(self, cfg, db: Db, collections, webhooks, metrics):
        self.db, self.collections, self.webhooks, self.metrics = db, collections, webhooks, metrics
        self.staging = (cfg.data_dir / "api_staging").resolve()
        self.staging.mkdir(parents=True, exist_ok=True)
        self.wake, self.stop = threading.Event(), threading.Event()
        self.thread: threading.Thread | None = None
        self.retry_s = 5.0
        db.run("UPDATE jobs SET status='queued' WHERE status='running'")  # cut off by a restart: do it again
        known = {r["id"] for r in db.all("SELECT id FROM jobs WHERE status='queued'")}
        for d in self.staging.iterdir():
            if d.name not in known:
                shutil.rmtree(d, ignore_errors=True)

    def new_dir(self) -> tuple[str, Path]:
        jid = "job_" + secrets.token_hex(10)
        d = self.staging / jid
        d.mkdir()
        return jid, d

    def discard(self, jid: str):
        shutil.rmtree(self.staging / jid, ignore_errors=True)

    def add(self, jid: str, key, collection: str, files: list[dict]) -> dict:
        """files: [{"file": name inside the staging folder, "name": document name}]"""
        self.db.run("INSERT INTO jobs (id, kind, key_id, owner, collection, status, payload, created)"
                    " VALUES (?,?,?,?,?,?,?,?)", jid, "ingest", key.id, key.owner, collection, "queued",
                    json.dumps(files), time.time())
        self.wake.set()
        return _public(self.db.one("SELECT * FROM jobs WHERE id=?", jid))

    # A key limited to some groups must not read its owner's other jobs (they name documents).
    def _mine(self, key) -> tuple[str, tuple]:
        if "admin" in key.scopes:
            return "1=1", ()
        return ("owner=?", (key.owner,)) if key.full else ("key_id=?", (key.id,))

    def get(self, jid: str, key) -> dict:
        where, args = self._mine(key)
        r = self.db.one(f"SELECT * FROM jobs WHERE id=? AND {where}", jid, *args)
        if not r:
            raise not_found("job")
        return _public(r)

    def list(self, key, status: str | None) -> list[dict]:
        where, args = self._mine(key)
        rows = self.db.all(f"SELECT * FROM jobs WHERE {where} AND (? IS NULL OR status=?) ORDER BY id LIMIT 5000",
                           *args, status, status)
        return [_public(r) for r in rows]

    def cancel(self, jid: str, key) -> dict:
        if self.get(jid, key)["status"] in FINAL:
            raise ApiError(409, "conflict", "The job has already finished.")
        self.db.run("UPDATE jobs SET status='cancelled', finished=? WHERE id=? AND status IN ('queued','running')",
                    time.time(), jid)
        return self.get(jid, key)

    def queued(self) -> int:
        return self.db.one("SELECT COUNT(*) n FROM jobs WHERE status IN ('queued','running')")["n"]

    # ---------- worker ----------

    def run_next(self) -> bool:
        now = time.time()
        with self.db.lock:
            job = self.db.one("SELECT * FROM jobs WHERE status='queued' AND next_at<=? ORDER BY created LIMIT 1", now)
            if not job:
                return False
            self.db.run("UPDATE jobs SET status='running', started=COALESCE(started,?), attempts=attempts+1 WHERE id=?",
                        now, job["id"])
        jid, attempt = job["id"], job["attempts"] + 1
        done = {d["name"]: d for d in json.loads(job["result"] or "[]") if d["status"] != "failed"}
        results, failed, retry = [], 0, False
        for f in json.loads(job["payload"]):
            if self.stop.is_set():  # finish on the next start
                self.db.run("UPDATE jobs SET status='queued', attempts=attempts-1 WHERE id=? AND status='running'", jid)
                return False
            if self.db.one("SELECT status FROM jobs WHERE id=?", jid)["status"] == "cancelled":
                break
            if f["name"] in done:
                results.append(done[f["name"]])
                continue
            try:
                results.append(self.collections.add_file(job["collection"], self.staging / jid / f["file"], f["name"]))
            except ApiError as e:
                failed += 1
                results.append({"name": f["name"], "status": "failed", "detail": e.detail})
            except Exception as e:
                log.warning("job %s: %s: %s", jid, f["name"], e)
                failed, retry = failed + 1, True
                results.append({"name": f["name"], "status": "failed",
                                "detail": str(e) if isinstance(e, RuntimeError) else "could not be processed"})
            self.db.run("UPDATE jobs SET result=? WHERE id=?", json.dumps(results), jid)
        if failed and retry and attempt < MAX_ATTEMPTS:
            self.db.run("UPDATE jobs SET status='queued', next_at=? WHERE id=? AND status='running'",
                        time.time() + self.retry_s * 4 ** (attempt - 1), jid)
            return True
        status = "failed" if failed else "succeeded"
        self.db.run("UPDATE jobs SET status=?, result=?, error=?, finished=? WHERE id=? AND status='running'", status,
                    json.dumps(results), f"{failed} of {len(results)} documents failed" if failed else None,
                    time.time(), jid)
        self.discard(jid)
        status = self.db.one("SELECT status FROM jobs WHERE id=?", jid)["status"]
        self.metrics.jobs.labels("ingest", status).inc()
        if status != "cancelled":
            self.webhooks.emit(job["owner"], f"job.{status}", {"job_id": jid, "kind": "ingest", "status": status,
                                                              "collection_id": job["collection"]})
        return True

    def start(self):
        def loop():
            while not self.stop.is_set():
                self.wake.clear()
                try:
                    if self.run_next():
                        continue
                except Exception:
                    log.exception("job loop")
                self.wake.wait(2)
        self.thread = threading.Thread(target=loop, daemon=True, name="rag-jobs")
        self.thread.start()

    def close(self, timeout: float = 10):
        self.stop.set()
        self.wake.set()
        if self.thread:
            self.thread.join(timeout)
