"""Signed webhooks (the Standard Webhooks format) for finished jobs.

The receiver's address comes from an API user, so it must not become a way into the private network
(SSRF): https only, every resolved address must be public, the connection goes to the address that was
checked (no DNS rebinding), and redirects are not followed. Hosts in `webhook_allow_hosts` are exempt.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import http.client
import ipaddress
import json
import logging
import secrets
import socket
import ssl
import threading
import time
from urllib.parse import urlsplit

from .db import Db
from .problems import ApiError

log = logging.getLogger("rag.webhooks")
EVENTS = ("job.succeeded", "job.failed")
RETRY_AFTER = (5, 60, 600, 3600, 6 * 3600)  # seconds before attempts 2-6
DISABLE_AFTER = 5  # events in a row that never got through


def new_secret() -> str:
    return "whsec_" + base64.b64encode(secrets.token_bytes(32)).decode()


def sign(secret: str, msg_id: str, timestamp: int, body: str) -> str:
    key = base64.b64decode(secret.removeprefix("whsec_"))
    mac = hmac.new(key, f"{msg_id}.{timestamp}.{body}".encode(), hashlib.sha256).digest()
    return "v1," + base64.b64encode(mac).decode()


def check_url(url: str, allow: list[str]) -> tuple[str, str, int, str, str]:
    """(scheme, host, port, path, address to connect to), or ValueError when the target is not allowed."""
    u = urlsplit(url)
    host = (u.hostname or "").lower()
    if u.username or u.password or not host or u.scheme not in ("http", "https"):
        raise ValueError("the URL must look like https://host/path")
    trusted = host in {h.lower() for h in allow}
    if u.scheme != "https" and not trusted:
        raise ValueError("the URL must use https")
    port = u.port or (443 if u.scheme == "https" else 80)
    try:
        found = list(dict.fromkeys(i[4][0] for i in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)))
    except (OSError, UnicodeError):
        raise ValueError("the host name cannot be resolved") from None
    if not trusted:
        for a in found:
            ip = ipaddress.ip_address(a.split("%")[0])
            ip = getattr(ip, "ipv4_mapped", None) or ip
            if not ip.is_global or ip.is_multicast:
                raise ValueError("the host is not a public address")
    path = (u.path or "/") + (f"?{u.query}" if u.query else "")
    return u.scheme, host, port, path, found[0]


def post(url: str, body: str, headers: dict, allow: list[str], timeout: float = 10) -> int:
    scheme, host, port, path, address = check_url(url, allow)
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    conn.sock = socket.create_connection((address, port), timeout)
    try:
        if scheme == "https":  # certificate checked against the name, connection pinned to the checked address
            conn.sock = ssl.create_default_context().wrap_socket(conn.sock, server_hostname=host)
        conn.request("POST", path, body.encode(), headers)
        r = conn.getresponse()
        r.read(65536)
        return r.status
    finally:
        conn.close()


class Webhooks:
    def __init__(self, cfg, db: Db, metrics):
        self.cfg, self.db, self.metrics = cfg, db, metrics
        self.wake, self.stop = threading.Event(), threading.Event()
        self.thread: threading.Thread | None = None

    def create(self, owner: str, url: str, events: list[str]) -> dict:
        try:
            check_url(url, self.cfg.webhook_allow_hosts)
        except ValueError as e:
            raise ApiError(400, "invalid_request", f"This webhook URL is not allowed: {e}.") from None
        wid, secret = "whk_" + secrets.token_hex(8), new_secret()
        self.db.run("INSERT INTO webhooks (id, owner, url, events, secret, created) VALUES (?,?,?,?,?,?)",
                    wid, owner, url, json.dumps(sorted(set(events))), secret, time.time())
        return {**next(w for w in self.list(owner) if w["id"] == wid), "secret": secret}

    def list(self, owner: str | None) -> list[dict]:
        rows = self.db.all("SELECT * FROM webhooks WHERE (? IS NULL OR owner=?) ORDER BY id", owner, owner)
        return [{"id": r["id"], "url": r["url"], "events": json.loads(r["events"]), "created": r["created"],
                 "disabled": bool(r["disabled"])} for r in rows]

    def delete(self, owner: str | None, wid: str) -> bool:
        done = self.db.run("DELETE FROM webhooks WHERE id=? AND (? IS NULL OR owner=?)", wid, owner, owner)
        self.db.run("DELETE FROM deliveries WHERE webhook=? AND NOT EXISTS (SELECT 1 FROM webhooks WHERE id=?)", wid, wid)
        return bool(done)

    def emit(self, owner: str, event: str, data: dict):
        body = json.dumps({"type": event, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "data": data})
        for w in self.db.all("SELECT id, events FROM webhooks WHERE owner=? AND disabled=0", owner):
            if event in json.loads(w["events"]):
                self.db.run("INSERT INTO deliveries (id, webhook, body, next_at, created) VALUES (?,?,?,?,?)",
                            "msg_" + secrets.token_hex(12), w["id"], body, time.time(), time.time())
        self.wake.set()

    def deliver_due(self) -> int:
        due = self.db.all("SELECT d.*, w.url, w.secret FROM deliveries d JOIN webhooks w ON w.id=d.webhook"
                          " WHERE d.status='pending' AND d.next_at<=? AND w.disabled=0 ORDER BY d.next_at LIMIT 20",
                          time.time())
        for d in due:
            if self.stop.is_set():
                break
            ts = int(time.time())
            headers = {"Content-Type": "application/json", "User-Agent": "local-rag-webhooks", "webhook-id": d["id"],
                       "webhook-timestamp": str(ts), "webhook-signature": sign(d["secret"], d["id"], ts, d["body"])}
            try:
                status = post(d["url"], d["body"], headers, self.cfg.webhook_allow_hosts)
                ok, last = 200 <= status < 300, f"HTTP {status}"
            except (OSError, ValueError, http.client.HTTPException) as e:
                ok, last = False, type(e).__name__
            self.metrics.webhooks.labels("ok" if ok else "failed").inc()
            n = d["attempts"] + 1
            if ok:
                self.db.run("UPDATE deliveries SET status='sent', attempts=?, last=? WHERE id=?", n, last, d["id"])
                self.db.run("UPDATE webhooks SET failures=0 WHERE id=?", d["webhook"])
            elif n <= len(RETRY_AFTER):
                self.db.run("UPDATE deliveries SET attempts=?, last=?, next_at=? WHERE id=?", n, last,
                            time.time() + RETRY_AFTER[n - 1], d["id"])
            else:
                self.db.run("UPDATE deliveries SET status='failed', attempts=?, last=? WHERE id=?", n, last, d["id"])
                self.db.run("UPDATE webhooks SET failures=failures+1, disabled=(failures+1>=?) WHERE id=?",
                            DISABLE_AFTER, d["webhook"])
        return len(due)

    def start(self):
        def loop():
            while not self.stop.is_set():
                self.wake.clear()
                try:
                    if self.deliver_due():
                        continue
                    self.db.run("DELETE FROM deliveries WHERE status!='pending' AND created<?", time.time() - 7 * 86400)
                except Exception:
                    log.exception("webhook delivery loop")
                self.wake.wait(5)
        self.thread = threading.Thread(target=loop, daemon=True, name="rag-webhooks")
        self.thread.start()

    def close(self):
        self.stop.set()
        self.wake.set()
