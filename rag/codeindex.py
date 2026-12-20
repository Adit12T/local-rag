"""Code intelligence for the Code tab: symbols, references, repo map, grep, line reads, git history.

- Symbols and references come from tree-sitter (MIT; grammars for Python, Java, JavaScript,
  TypeScript, Go, and C#, Rust, Kotlin when their wheels are installed). Other code files fall back
  to a regex extractor, so every language gets at least definitions.
- The repo map follows Aider: files are nodes, "file A uses a name defined in file B" are edges,
  and a personalised PageRank (seeded with the files and names in the question) picks the most
  relevant files; their definitions are listed within a character budget.
- Every path is resolved inside its repository root (symlink escapes refused) and checked against
  the caller's access rights before anything is read. No repository code, hooks or build scripts are
  ever executed; git is called with fixed arguments and no shell.
"""
from __future__ import annotations

import hashlib
import importlib
import logging
import os
import re
import sqlite3
import subprocess
import threading
from collections import Counter, defaultdict
from pathlib import Path

log = logging.getLogger("rag.code")

GRAMMARS = {  # extension -> (module, function returning the language pointer)
    ".py": ("tree_sitter_python", "language"),
    ".java": ("tree_sitter_java", "language"),
    ".js": ("tree_sitter_javascript", "language"), ".jsx": ("tree_sitter_javascript", "language"),
    ".mjs": ("tree_sitter_javascript", "language"), ".cjs": ("tree_sitter_javascript", "language"),
    ".ts": ("tree_sitter_typescript", "language_typescript"), ".tsx": ("tree_sitter_typescript", "language_tsx"),
    ".go": ("tree_sitter_go", "language"),
    ".cs": ("tree_sitter_c_sharp", "language"),
    ".rs": ("tree_sitter_rust", "language"),
    ".kt": ("tree_sitter_kotlin", "language"),
}
CODE_EXTS = set(GRAMMARS) | {".c", ".h", ".cpp", ".hpp", ".cc", ".rb", ".php", ".swift", ".scala", ".sql", ".sh",
                             ".gradle", ".groovy", ".lua", ".r", ".m"}
DEF_TYPES = {
    "class_definition": "class", "function_definition": "function",                      # python
    "class_declaration": "class", "interface_declaration": "interface", "enum_declaration": "enum",
    "record_declaration": "record", "method_declaration": "method", "constructor_declaration": "constructor",
    "annotation_type_declaration": "interface",                                          # java / c#
    "function_declaration": "function", "method_definition": "method", "type_alias_declaration": "type",
    "abstract_class_declaration": "class",                                               # js / ts
    "type_spec": "type",                                                                 # go
    "struct_declaration": "struct",                                                      # c#
    "function_item": "function", "struct_item": "struct", "enum_item": "enum", "trait_item": "trait",
    "mod_item": "module",                                                                # rust
    "object_declaration": "object",                                                      # kotlin
}
REF_TYPES = {"identifier", "type_identifier", "field_identifier", "property_identifier", "simple_identifier",
             "constant", "scoped_identifier"}
_REGEX_DEF = re.compile(
    r"^\s*(?:(?:public|private|protected|internal|static|final|abstract|async|export|default|virtual|override|"
    r"inline|pub|open|suspend)\s+)*(?:(def|class|interface|struct|enum|trait|function|func|fun|fn|module|object|"
    r"record|type)\s+([A-Za-z_]\w*)|[\w<>\[\],.? ]+\s+([A-Za-z_]\w*)\s*\([^;]*\)\s*(?:throws [\w., ]+)?\{)", re.M)
_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")
KEYWORDS = set("""if else for while return class def function import from public private protected static final
void int long string bool boolean true false null none self this new try catch except finally throw throws raise
with as in is not and or var let const async await yield lambda super extends implements interface package
struct enum type func fn pub mut use mod impl trait object val fun override abstract default switch case break
continue do goto sizeof print println console log""".split())


def _language(ext: str):
    spec = GRAMMARS.get(ext)
    if not spec:
        return None
    try:
        from tree_sitter import Language
        mod = importlib.import_module(spec[0])
        return Language(getattr(mod, spec[1])())
    except Exception:
        return None


class Parsers:
    def __init__(self):
        self._cache: dict[str, object] = {}
        self.lock = threading.Lock()

    def get(self, ext: str):
        with self.lock:
            if ext not in self._cache:
                lang = _language(ext)
                if lang is None:
                    self._cache[ext] = None
                else:
                    from tree_sitter import Parser
                    self._cache[ext] = Parser(lang)
            return self._cache[ext]

    def available(self) -> list[str]:
        return sorted(e for e in GRAMMARS if self.get(e) is not None)


def extract(path: str, text: str, parsers: Parsers) -> tuple[list[dict], list[tuple[str, int]]]:
    """(symbols, refs) for one source file. Lines are 1-based."""
    ext = Path(path).suffix.lower()
    parser = parsers.get(ext)
    if parser is None:
        return _regex_extract(text)
    data = text.encode("utf-8", "replace")
    tree = parser.parse(data)
    symbols, refs, defs_at = [], [], set()

    def name_of(node):
        n = node.child_by_field_name("name")
        if n is None and node.type == "impl_item":
            n = node.child_by_field_name("type")
        if n is None:  # kotlin / some grammars: first identifier child
            n = next((c for c in node.children if c.type in ("identifier", "type_identifier", "simple_identifier")), None)
        return data[n.start_byte:n.end_byte].decode("utf-8", "replace") if n is not None else None, n

    stack = [(tree.root_node, None)]
    while stack:
        node, parent = stack.pop()
        kind = DEF_TYPES.get(node.type)
        if node.type == "variable_declarator":  # const handler = () => {...}
            val = node.child_by_field_name("value")
            if val is not None and val.type in ("arrow_function", "function_expression", "function"):
                kind = "function"
        if node.type == "impl_item":
            kind = "impl"
        here = parent
        if kind:
            name, n = name_of(node)
            if name:
                first = data[node.start_byte:node.end_byte].decode("utf-8", "replace").split("\n", 1)[0]
                if kind == "function" and parent and parent[1] in ("class", "interface", "impl", "struct", "object", "trait"):
                    kind = "method"
                symbols.append({"name": name, "kind": kind, "parent": parent[0] if parent else "",
                                "start": node.start_point[0] + 1, "end": node.end_point[0] + 1,
                                "signature": first.strip()[:200]})
                defs_at.add((n.start_point[0] + 1, name))
                here = (name, kind)
        elif node.type in REF_TYPES and node.child_count == 0:
            word = data[node.start_byte:node.end_byte].decode("utf-8", "replace")
            if len(word) > 2 and word.lower() not in KEYWORDS:
                refs.append((word, node.start_point[0] + 1))
        for child in reversed(node.children):
            stack.append((child, here))
    refs = [(w, ln) for w, ln in refs if (ln, w) not in defs_at][:20000]
    return symbols, refs


def _regex_extract(text: str) -> tuple[list[dict], list[tuple[str, int]]]:
    symbols, lines = [], text.split("\n")
    starts = []
    for m in _REGEX_DEF.finditer(text):
        name = m.group(2) or m.group(3)
        if not name or name.lower() in KEYWORDS:
            continue
        line = text.count("\n", 0, m.start()) + 1
        kind = {"def": "function", "func": "function", "fun": "function", "fn": "function"}.get(m.group(1) or "", m.group(1) or "method")
        starts.append(line)
        symbols.append({"name": name, "kind": kind, "parent": "", "start": line, "end": line,
                        "signature": lines[line - 1].strip()[:200]})
    for s, nxt in zip(symbols, starts[1:] + [len(lines) + 1]):
        s["end"] = max(s["start"], nxt - 1)
    defined = {(s["start"], s["name"]) for s in symbols}
    refs = [(w, i) for i, line in enumerate(lines, 1) for w in _WORD.findall(line)
            if w.lower() not in KEYWORDS and (i, w) not in defined][:20000]
    return symbols, refs


class CodeIndex:
    """SQLite symbol and reference tables, kept in sync with the main index through a listener."""

    def __init__(self, db_path: Path, indexer):
        self.indexer = indexer
        self.parsers = Parsers()
        self.db = sqlite3.connect(str(db_path), check_same_thread=False)
        self.lock = threading.RLock()
        with self.lock, self.db:
            self.db.executescript("""
                CREATE TABLE IF NOT EXISTS cfiles (path TEXT PRIMARY KEY, sha TEXT, lines INTEGER);
                CREATE TABLE IF NOT EXISTS symbols (path TEXT, name TEXT, kind TEXT, parent TEXT, start INTEGER,
                    end INTEGER, signature TEXT);
                CREATE INDEX IF NOT EXISTS symbols_name ON symbols (name);
                CREATE INDEX IF NOT EXISTS symbols_path ON symbols (path);
                CREATE TABLE IF NOT EXISTS refs (path TEXT, name TEXT, line INTEGER);
                CREATE INDEX IF NOT EXISTS refs_name ON refs (name);
                CREATE INDEX IF NOT EXISTS refs_path ON refs (path);
            """)
        indexer.listeners.append(self.on_change)

    @staticmethod
    def is_code(path: str) -> bool:
        return Path(path).suffix.lower() in CODE_EXTS

    def on_change(self, action: str, path: str):
        if not self.is_code(path):
            return
        if action == "removed":
            self.forget(path)
        elif action in ("added", "updated"):
            self.update(path)

    def forget(self, path: str):
        with self.lock, self.db:
            for t in ("cfiles", "symbols", "refs"):
                self.db.execute(f"DELETE FROM {t} WHERE path=?", (path,))

    def update(self, path: str, force: bool = False):
        try:
            raw = Path(path).read_bytes()
        except OSError:
            return self.forget(path)
        sha = hashlib.sha256(raw).hexdigest()
        with self.lock:
            row = self.db.execute("SELECT sha FROM cfiles WHERE path=?", (path,)).fetchone()
        if row and row[0] == sha and not force:
            return
        text = raw.decode("utf-8", "replace")
        try:
            symbols, refs = extract(path, text, self.parsers)
        except Exception as e:
            log.warning("Could not parse %s: %s", path, e)
            symbols, refs = _regex_extract(text)
        with self.lock, self.db:
            for t in ("symbols", "refs"):
                self.db.execute(f"DELETE FROM {t} WHERE path=?", (path,))
            self.db.executemany("INSERT INTO symbols VALUES (?,?,?,?,?,?,?)",
                                [(path, s["name"], s["kind"], s["parent"], s["start"], s["end"], s["signature"])
                                 for s in symbols])
            self.db.executemany("INSERT INTO refs VALUES (?,?,?)", [(path, w, ln) for w, ln in refs])
            self.db.execute("INSERT OR REPLACE INTO cfiles VALUES (?,?,?)", (path, sha, text.count("\n") + 1))

    def sync(self):
        """Parse every indexed code file that changed (used at start-up and after a rescan)."""
        known = set(self.indexer.store.paths())
        with self.lock:
            have = {r[0] for r in self.db.execute("SELECT path FROM cfiles")}
        for p in have - known:
            self.forget(p)
        for p in sorted(known):
            if self.is_code(p):
                self.update(p)

    # ---------- queries (callers pass the paths the user may read) ----------

    def files(self, under: str, readable) -> list[str]:
        prefix = under.rstrip(os.sep) + os.sep
        with self.lock:
            rows = [r[0] for r in self.db.execute("SELECT path FROM cfiles ORDER BY path")]
        return [p for p in rows if (p == under or p.startswith(prefix)) and readable(p)]

    def definitions(self, name: str, allowed: set[str], limit: int = 10) -> list[dict]:
        with self.lock:
            rows = self.db.execute("SELECT path, name, kind, parent, start, end, signature FROM symbols "
                                   "WHERE name=? OR name=? COLLATE NOCASE ORDER BY length(path) LIMIT 200",
                                   (name, name)).fetchall()
        keys = ("path", "name", "kind", "parent", "start", "end", "signature")
        return [dict(zip(keys, r)) for r in rows if r[0] in allowed][:limit]

    def references(self, name: str, allowed: set[str], limit: int = 50) -> list[dict]:
        with self.lock:
            rows = self.db.execute("SELECT path, line FROM refs WHERE name=? ORDER BY path, line LIMIT 2000",
                                   (name,)).fetchall()
        return [{"path": p, "line": ln} for p, ln in rows if p in allowed][:limit]

    def symbols_in(self, path: str) -> list[dict]:
        with self.lock:
            rows = self.db.execute("SELECT name, kind, parent, start, end, signature FROM symbols WHERE path=? "
                                   "ORDER BY start", (path,)).fetchall()
        return [dict(zip(("name", "kind", "parent", "start", "end", "signature"), r)) for r in rows]

    def stats(self) -> dict:
        with self.lock:
            f, s, r = (self.db.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in ("cfiles", "symbols", "refs"))
        return {"files": f, "symbols": s, "refs": r, "tree_sitter": self.parsers.available()}

    def repo_map(self, files: list[str], focus_files: set[str], focus_names: set[str], budget: int = 4000) -> str:
        """Aider-style map: personalised PageRank over the 'uses a name defined in' graph."""
        if not files:
            return ""
        fset = set(files)
        with self.lock:
            defs = defaultdict(set)
            for p, n in self.db.execute("SELECT path, name FROM symbols"):
                if p in fset:
                    defs[n].add(p)
            uses = defaultdict(Counter)
            for p, n, c in self.db.execute("SELECT path, name, COUNT(*) FROM refs GROUP BY path, name"):
                if p in fset and n in defs:
                    uses[p][n] += c
        edges = defaultdict(float)
        for src, names in uses.items():
            for n, c in names.items():
                targets = defs[n] - {src}
                if not targets:
                    continue
                w = (10 if n in focus_names else 1) * (c ** 0.5) / len(targets) * (1 if len(n) > 4 else 0.3)
                for dst in targets:
                    edges[(src, dst)] += w
        rank = pagerank(files, edges, {f: 1.0 for f in files if f in focus_files or defs_overlap(f, defs, focus_names)})
        out, used = [], 0
        for f in sorted(files, key=lambda x: -rank.get(x, 0)):
            syms = self.symbols_in(f)
            if not syms:
                continue
            block = [f]
            for s in syms[:40]:
                indent = "    " if s["parent"] else "  "
                block.append(f"{indent}{s['kind']} {s['name']} (L{s['start']}): {s['signature'][:120]}")
            text = "\n".join(block)
            if used + len(text) > budget:
                if not out:
                    out.append(text[:budget])
                break
            out.append(text)
            used += len(text) + 1
        return "\n".join(out)


def defs_overlap(path: str, defs: dict, names: set[str]) -> bool:
    return any(path in defs.get(n, ()) for n in names)


def pagerank(nodes: list[str], edges: dict, personal: dict, d: float = 0.85, iters: int = 40) -> dict:
    n = len(nodes)
    if n == 0:
        return {}
    tot = sum(personal.values())
    p = {k: personal.get(k, 0) / tot for k in nodes} if tot else {k: 1 / n for k in nodes}
    out_w = defaultdict(float)
    for (a, _), w in edges.items():
        out_w[a] += w
    r = {k: 1 / n for k in nodes}
    for _ in range(iters):
        nxt = {k: (1 - d) * p[k] for k in nodes}
        dangling = sum(r[k] for k in nodes if out_w[k] == 0)
        for k in nodes:
            nxt[k] += d * dangling * p[k]
        for (a, b), w in edges.items():
            if a in r and b in nxt:
                nxt[b] += d * r[a] * w / out_w[a]
        r = nxt
    return r


# ---------- grep, read, git ----------

_NESTED = re.compile(r"\([^)]*[+*][^)]*\)\s*[+*{]|\\\d")  # (a+)+ style or backreferences: refused (ReDoS)


def safe_regex(pattern: str) -> re.Pattern:
    if not pattern or len(pattern) > 200:
        raise ValueError("pattern must be 1-200 characters")
    if _NESTED.search(pattern):
        raise ValueError("nested quantifiers and backreferences are not allowed; simplify the pattern")
    return re.compile(pattern)


def grep(files: list[str], pattern: str, limit: int = 60, literal: bool = False) -> list[dict]:
    rx = re.compile(re.escape(pattern)) if literal else safe_regex(pattern)
    out = []
    for f in files:
        try:
            if os.path.getsize(f) > 2_000_000:
                continue
            with open(f, encoding="utf-8", errors="replace") as fh:
                for i, line in enumerate(fh, 1):
                    if len(line) > 2000:
                        line = line[:2000]
                    if rx.search(line):
                        out.append({"path": f, "line": i, "text": line.rstrip()[:300]})
                        if len(out) >= limit:
                            return out
        except OSError:
            continue
    return out


def read_lines(path: str, start: int, end: int, max_lines: int = 200) -> tuple[str, int, int]:
    start = max(1, int(start))
    end = max(start, min(int(end), start + max_lines - 1))
    lines = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for i, line in enumerate(fh, 1):
            if i > end:
                break
            if i >= start:
                lines.append(f"{i:>5}  {line.rstrip()[:400]}")
    return "\n".join(lines), start, min(end, start + len(lines) - 1)


def line_range(path: str, chunk: str) -> tuple[int, int] | None:
    """Where a retrieved chunk sits in its file (for path:line citations)."""
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    probe = chunk.strip()[:200]
    at = text.find(probe) if probe else -1
    if at < 0:
        first = next((ln.strip() for ln in chunk.splitlines() if len(ln.strip()) > 12), "")
        at = text.find(first) if first else -1
    if at < 0:
        return None
    start = text.count("\n", 0, at) + 1
    return start, start + chunk.strip().count("\n")


def _git(root: str, args: list[str], timeout: float = 8) -> str:
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "GIT_CONFIG_NOSYSTEM": "1", "GIT_TERMINAL_PROMPT": "0",
           "HOME": os.environ.get("HOME", "/tmp"), "LC_ALL": "C"}
    out = subprocess.run(["git", "-c", f"safe.directory={root}", "-c", "core.fsmonitor=false", "-C", root, *args],
                         capture_output=True, text=True, timeout=timeout, env=env, check=False)
    if out.returncode != 0:
        raise RuntimeError(out.stderr.strip()[:200] or "git failed")
    return out.stdout


def git_root(path: str) -> str | None:
    p = Path(path)
    for d in [p, *p.parents]:
        if (d / ".git").exists():
            return str(d)
    return None


def git_log(root: str, rel: str, n: int = 10) -> str:
    return _git(root, ["log", "--no-color", "-n", str(min(n, 30)), "--date=short",
                       "--pretty=format:%h %ad %an: %s", "--", rel])[:4000]


def git_blame(root: str, rel: str, start: int, end: int) -> str:
    end = min(end, start + 80)
    return _git(root, ["blame", "--no-textconv", "--date=short", "-L", f"{start},{end}", "--", rel])[:6000]


def git_head(root: str) -> str | None:
    try:
        return _git(root, ["rev-parse", "--short", "HEAD"]).strip()
    except Exception:
        return None
