"""Citation grounding: for each cited sentence, find the exact supporting quote in each cited source.

The model only writes [n] markers. The quote is located by code, not by the model, so it is always a
verbatim span of the source (never invented):

1. split the source into sentences;
2. score each sentence, and each pair of adjacent sentences, against the claim: content-word
   recall (how much of the claim the span covers) blended with a character-level similarity;
3. keep the best span. Its score decides the status: verified (>= 0.5), weak (>= 0.25), or
   unsupported. A sentence the verifier rejected is never shown as verified.

Page numbers come from PDF chunk headings ("page 12"); code line ranges from code chunk headings.
Metrics follow ALCE: citation recall = cited sentences with at least one verified citation;
citation precision = citations that are verified.
"""
from __future__ import annotations

import difflib
import re

from .store import STOPWORDS
from .verify import segments

_CITE = re.compile(r"\[(\d{1,2}(?:\s*,\s*\d{1,2})*)\]")
_SENT = re.compile(r"(?<=[.!?])\s+|\n+")
_PAGE = re.compile(r"\bpage (\d+)\b", re.I)
_LINES = re.compile(r"\bL(\d+)-L?(\d+)\b")
VERIFIED, WEAK = 0.5, 0.25


def _words(text: str) -> list[str]:
    return [w for w in re.findall(r"\w+", text.lower()) if w not in STOPWORDS and len(w) > 1]


def _spans(text: str) -> list[tuple[int, int]]:
    """Sentence spans (start, end) in `text`, plus adjacent pairs."""
    bounds, start = [], 0
    for m in _SENT.finditer(text):
        if m.start() > start:
            bounds.append((start, m.start()))
        start = m.end()
    if start < len(text):
        bounds.append((start, len(text)))
    bounds = [(a, b) for a, b in bounds if text[a:b].strip()]
    pairs = [(bounds[i][0], bounds[i + 1][1]) for i in range(len(bounds) - 1)]
    return bounds + pairs


def best_quote(claim: str, source: str) -> tuple[str, float]:
    """The verbatim span of `source` that best supports `claim`, and its score (0-1)."""
    cw = set(_words(claim))
    if not cw or not source.strip():
        return "", 0.0
    claim_n = " ".join(_words(claim))
    best, best_score = "", 0.0
    for a, b in _spans(source):
        span = source[a:b].strip()
        if len(span) > 600:
            span = span[:600]
        sw = set(_words(span))
        if not sw:
            continue
        recall = len(cw & sw) / len(cw)
        if recall == 0:
            continue
        ratio = difflib.SequenceMatcher(None, claim_n, " ".join(_words(span)), autojunk=False).ratio()
        # shorter spans win ties: a single sentence beats a pair that adds nothing
        score = 0.75 * recall + 0.25 * ratio - 0.0005 * max(0, len(span) - 200)
        if score > best_score:
            best, best_score = span, score
    return best, round(max(0.0, min(1.0, best_score)), 3)


def locate(hit: dict) -> dict:
    """Page / line range for a source chunk, when known."""
    heading = hit.get("heading", "") or ""
    out = {}
    m = _PAGE.search(heading)
    if m:
        out["page"] = int(m.group(1))
    m = _LINES.search(heading) or (_LINES.search(hit.get("lines", "")) if hit.get("lines") else None)
    if hit.get("start_line"):
        out["lines"] = [hit["start_line"], hit.get("end_line", hit["start_line"])]
    elif m:
        out["lines"] = [int(m.group(1)), int(m.group(2))]
    return out


def ground(answer: str, hits: list[dict], verification: dict | None = None) -> dict:
    """{"items": [...], "recall", "precision", "uncited"} for an answer and the sources it was given."""
    segs = segments(answer)
    vsegs = (verification or {}).get("segments") or []
    verdict = {i: s.get("s") for i, s in enumerate(vsegs)} if len(vsegs) == len(segs) else {}
    items, cited_sentences, ok_sentences, uncited = [], 0, 0, 0
    for i, seg in enumerate(segs):
        if not seg["check"]:
            continue
        nums = sorted({int(x) for m in _CITE.findall(seg["t"]) for x in m.split(",")})
        claim = _CITE.sub("", seg["t"]).strip()
        if not nums:
            uncited += 1
            continue
        cited_sentences += 1
        any_ok = False
        for n in nums:
            if not 1 <= n <= len(hits):
                items.append({"seg": i, "n": n, "status": "invalid", "quote": "", "score": 0.0})
                continue
            h = hits[n - 1]
            quote, score = best_quote(claim, h.get("text", ""))
            status = "verified" if score >= VERIFIED else "weak" if score >= WEAK else "unsupported"
            if verdict.get(i) is False and status == "verified":
                status = "weak"  # the verifier says the sentence as a whole is not supported
            any_ok = any_ok or status == "verified"
            items.append({"seg": i, "n": n, "quote": quote, "score": score, "status": status,
                          "path": h.get("source", ""), "name": h.get("name", ""), **locate(h)})
        ok_sentences += any_ok
    valid = [x for x in items if x["status"] != "invalid"]
    return {
        "items": items,
        "recall": ok_sentences / cited_sentences if cited_sentences else None,
        "precision": sum(x["status"] == "verified" for x in valid) / len(items) if items else None,
        "uncited": uncited,
    }


_NUM = re.compile(r"\d+(?:[.,:]\d+)*")


def cite_uncited(answer: str, hits: list[dict]) -> tuple[str, int]:
    """Add [n] to sentences that cite nothing, when one source verifiably states them.

    Small models often answer correctly but leave out the marker ("Deploys run on Tuesdays."). A
    sentence gets a citation only when the best span of one source scores as verified (>= 0.5) and
    holds every number the sentence states. Returns the answer and how many markers were added.
    """
    if not hits or _CITE.search(answer):
        return answer, 0
    out, added = [], 0
    for seg in segments(answer):
        text = seg["t"]
        if seg["check"]:
            claim = text.strip()
            nums = set(_NUM.findall(claim))
            best_n, best = 0, 0.0
            for n, h in enumerate(hits, 1):
                src = h.get("text", "")
                if not nums <= set(_NUM.findall(src)):
                    continue
                _, score = best_quote(claim, src)
                if score > best:
                    best_n, best = n, score
            if best >= VERIFIED:
                core = text.rstrip()
                tail = text[len(core):]
                text = (f"{core[:-1]} [{best_n}]{core[-1]}" if core[-1:] in ".!?" else f"{core} [{best_n}]") + tail
                added += 1
        out.append(text)
    return "".join(out), added
