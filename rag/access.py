"""Who may read what.

Every indexed file gets one ACL *label*: the sorted, comma-joined set of groups allowed to read it
(for example "eng,hr"). The label is stamped on every chunk of the file in the vector store and the
keyword index, so retrieval filters on it *before* ranking (OWASP LLM08: permission-aware stores).
A post-filter would leak through result counts, scores, agent tools and caches.

Labels come from rules (path prefix -> groups, the longest matching prefix wins), from the upload
folder (uploads/<user>/... is readable by that user only) and from `default_groups` for the rest.
With access control off, every file is labelled "all" and nothing is filtered.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

EVERYONE = "all"
_GROUP = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,63}$")


def clean_group(name: str) -> str:
    g = str(name).strip().lower()
    if not _GROUP.match(g):
        raise ValueError(f"invalid group name {name!r}: use a-z, 0-9, '_', '.', '-' (max 64)")
    return g


def user_group(user: str) -> str:
    return f"user:{user}"


@dataclass(frozen=True)
class Principal:
    name: str
    groups: frozenset = field(default_factory=frozenset)
    admin: bool = False
    private: bool = True  # False for an API key limited to some groups: it cannot read its owner's own uploads

    @property
    def all_groups(self) -> frozenset:
        """Explicit groups + everyone + the user's private group (own uploads)."""
        own = {user_group(self.name)} if self.private else set()
        return frozenset(self.groups) | {EVERYONE} | own

    def can_read(self, label: str) -> bool:
        return self.admin or bool(self.all_groups & set(label.split(",")))


# Access control off, or a request with the server's auth_token (CLI / API scripts).
SYSTEM = Principal("system", frozenset(), admin=True)


def _is_under(path: str, parent: str) -> bool:
    return path == parent or path.startswith(parent.rstrip(os.sep) + os.sep)


class AccessPolicy:
    def __init__(self, enabled: bool, rules: list[dict] | None = None, default_groups: list[str] | None = None,
                 upload_dir: Path | None = None):
        self.enabled = enabled
        self.upload_dir = upload_dir
        self.collections_dir: Path | None = None        # API collections: <dir>/<collection id>/<file>
        self.collection_groups: dict[str, list[str]] = {}
        self.default_groups = sorted({clean_group(g) for g in (default_groups or [EVERYONE])}) or [EVERYONE]
        self.set_rules(rules or [])

    def set_rules(self, rules: list[dict]):
        parsed = []
        for r in rules:
            path = str(Path(os.path.expanduser(str(r["path"]))).resolve())
            groups = sorted({clean_group(g) for g in r.get("groups") or []})
            if not groups:
                raise ValueError(f"access rule for {path} has no groups")
            parsed.append({"path": path, "groups": groups})
        # longest prefix first, so the most specific rule wins
        self.rules = sorted(parsed, key=lambda r: len(r["path"]), reverse=True)

    def groups_for(self, path: str) -> list[str]:
        if not self.enabled:
            return [EVERYONE]
        if self.upload_dir and _is_under(path, str(self.upload_dir)):
            rel = Path(path).relative_to(self.upload_dir).parts
            # uploads/<user>/file: private to that user; anything else in uploads/: admins only
            return [user_group(rel[0])] if len(rel) > 1 else ["admin"]
        if self.collections_dir and _is_under(path, str(self.collections_dir)):
            rel = Path(path).relative_to(self.collections_dir).parts
            return self.collection_groups.get(rel[0] if rel else "", ["admin"])  # unknown collection: admins only
        for rule in self.rules:
            if _is_under(path, rule["path"]):
                return rule["groups"]
        return self.default_groups

    def label(self, path: str) -> str:
        return ",".join(self.groups_for(str(path)))

    def can_read_path(self, principal: Principal, path: str) -> bool:
        return principal.can_read(self.label(path))

    def allowed_labels(self, principal: Principal, known: list[str]) -> list[str] | None:
        """Labels this principal may read, for the retrieval pre-filter. None = no filter."""
        if not self.enabled or principal.admin:
            return None
        return [label for label in known if principal.can_read(label)]
