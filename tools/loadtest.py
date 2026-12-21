"""Load test for the API: latency, time to first text, and how it behaves when overloaded.

    python tools/loadtest.py --key lrag_... --users 8 --seconds 30 "When do deploys happen?" "..."

Use a key with high limits: python -m rag keys create load --scopes query,search
Numbers depend on the machine, the model and the documents: measure your own.
"""
from __future__ import annotations

import argparse
import collections
import statistics
import threading
import time

import requests


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("questions", nargs="+")
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--key", required=True)
    ap.add_argument("--users", type=int, default=4)
    ap.add_argument("--seconds", type=float, default=30)
    ap.add_argument("--search", action="store_true", help="test /v1/search (no language model)")
    ap.add_argument("--cache", action="store_true", help="allow cached answers")
    a = ap.parse_args()
    stop, lock = time.time() + a.seconds, threading.Lock()
    codes, total, first = collections.Counter(), [], []

    def user(n):
        s, i = requests.Session(), n
        s.headers["Authorization"] = f"Bearer {a.key}"
        while time.time() < stop:
            q, i, t, t1, code = a.questions[i % len(a.questions)], i + 1, time.time(), None, "ok"
            try:
                if a.search:
                    r = s.post(a.url + "/v1/search", json={"query": q}, timeout=60)
                    code = "ok" if r.ok else r.status_code
                else:
                    with s.post(a.url + "/v1/query", json={"question": q, "stream": True, "cache": a.cache}, stream=True,
                                timeout=330) as r:
                        code = "ok" if r.ok else r.status_code
                        for line in r.iter_lines():
                            if t1 is None and line == b"event: delta":
                                t1 = time.time() - t
                            if line == b"event: error":
                                code = "stream error"
            except requests.RequestException as e:
                code = type(e).__name__
            with lock:
                codes[code] += 1
                if code == "ok":
                    total.append(time.time() - t)
                    if t1:
                        first.append(t1)
            if code != "ok":
                time.sleep(0.2)

    threads = [threading.Thread(target=user, args=(n,)) for n in range(a.users)]
    [t.start() for t in threads]
    [t.join() for t in threads]

    def show(name, xs):
        if len(xs) > 1:
            q = statistics.quantiles(xs, n=100)
            print(f"{name:22} p50 {q[49] * 1000:8.0f} ms   p95 {q[94] * 1000:8.0f} ms   max {max(xs) * 1000:8.0f} ms")
    print(f"{a.users} users, {a.seconds:g} s: {dict(codes)}, {len(total) / a.seconds:.1f} answered per second")
    show("total", total)
    show("first text", first)


if __name__ == "__main__":
    main()
