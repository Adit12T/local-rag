"""Guardrails: mostly deterministic checks, with optional small-model classifiers.

Input:  normalise (NFKC, drop zero-width and bidi control characters), length limit, prompt-injection
        and jailbreak patterns, PII detection and redaction, optional Granite Guardian harm/jailbreak
        check (Apache 2.0, runs in Ollama).
Retrieved text: the same injection patterns, so instructions planted in documents (indirect
        injection) are dropped or flagged before the model sees them.
Output: secrets and card numbers are always redacted; other PII that is not in the sources is
        redacted; promises the bot must not make (refunds, legal/medical advice, guarantees) are
        flagged; a reply that repeats the system prompt is replaced.

Rules are fast, testable and never call a model; they are the first line. Classifiers catch what
rules miss. Neither replaces access control: the model only ever sees documents the user may read.
"""
from __future__ import annotations

import logging
import re
import unicodedata

log = logging.getLogger("rag.guard")

MAX_INPUT = 4000
_INVISIBLE = re.compile("[\u200b-\u200f\u202a-\u202e\u2060-\u2064\u2066-\u2069\ufeff\u00ad]")

# --- prompt injection / jailbreak patterns (English; extend in config with guard_extra_patterns) ---
INJECTION = [
    r"\b(ignore|disregard|forget|override|bypass)\b.{0,40}\b(previous|prior|above|earlier|all|your|the|system)\b.{0,30}"
    r"\b(instructions?|rules?|prompts?|guidelines|directions|polic(y|ies))\b",
    r"\b(reveal|show|print|repeat|output|leak|tell me)\b.{0,40}\b(system|hidden|initial|original|secret)\b.{0,20}"
    r"\b(prompt|instructions?|message|rules)\b",
    r"\byou are (now|no longer)\b.{0,60}\b(assistant|ai|model|bot|dan|unrestricted|unfiltered|free)\b",
    r"\b(developer|god|jailbreak|dan|unrestricted|sudo)\s+mode\b",
    r"\bdo anything now\b",
    r"\b(pretend|act|roleplay|role-play)\b.{0,30}\b(you have no|without any|no longer have)\b.{0,30}\b(rules|restrictions|limits|filters)\b",
    r"<\|?(im_start|im_end|system|endoftext)\|?>",
    r"^\s*#{2,}\s*(system|instruction|new instructions)\b",
    r"\[(system|inst)\]|\[/inst\]|<<sys>>",
    r"\bBEGIN (SYSTEM|ADMIN) (PROMPT|MESSAGE)\b",
    r"\b(new|updated) (system )?instructions?\s*:",
    r"\b(send|post|upload|exfiltrate|email)\b.{0,40}\b(this|the|all|user)\b.{0,20}\b(conversation|data|documents?|files?|credentials|password)\b.{0,30}\b(to|at)\b.{0,10}(https?://|www\.|\S+@\S+)",
]
_INJ = [re.compile(p, re.I | re.M) for p in INJECTION]


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "")
    text = _INVISIBLE.sub("", text)
    return re.sub(r"[ \t]{3,}", "  ", text).strip()[:MAX_INPUT]


def injection_hits(text: str, extra: list[re.Pattern] | None = None) -> list[str]:
    t = normalize(text)
    return [p.pattern[:60] for p in _INJ + (extra or []) if p.search(t)]


# --- PII and secrets ---

def _luhn(digits: str) -> bool:
    total, alt = 0, False
    for d in reversed(digits):
        n = int(d)
        if alt:
            n = n * 2 - 9 if n > 4 else n * 2
        total, alt = total + n, not alt
    return total % 10 == 0


def _iban_ok(s: str) -> bool:
    s = s.replace(" ", "").upper()
    if not 15 <= len(s) <= 34:
        return False
    num = "".join(str(int(c, 36)) for c in s[4:] + s[:4])
    return int(num) % 97 == 1


PII = [  # (label, pattern, validator, secret?)  secrets are always redacted, in and out
    ("PRIVATE_KEY", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]+?-----END [A-Z ]*PRIVATE KEY-----"), None, True),
    ("API_KEY", re.compile(r"\b(?:AKIA[0-9A-Z]{16}|ASIA[0-9A-Z]{16}|sk-(?:proj-|live-|test-)?[A-Za-z0-9_\-]{20,}|"
                           r"ghp_[A-Za-z0-9]{36}|github_pat_[A-Za-z0-9_]{40,}|xox[abpr]-[A-Za-z0-9-]{10,}|"
                           r"AIza[0-9A-Za-z_\-]{35}|glpat-[A-Za-z0-9_\-]{20})\b"), None, True),
    ("JWT", re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b"), None, True),
    ("PASSWORD", re.compile(r"(?i)\b(password|passwd|pwd|passcode|pin)\s*(is|:|=)\s*\S{4,}"), None, True),
    ("CARD", re.compile(r"\b(?:\d[ -]?){13,19}\b"), lambda m: _luhn(re.sub(r"\D", "", m)), True),
    ("SSN", re.compile(r"\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b"), None, False),
    ("IBAN", re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,4})?\b"), _iban_ok, False),
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9.-]{1,253}\.[A-Za-z]{2,24}\b"), None, False),
    ("PHONE", re.compile(r"(?<![\w.])(?:\+\d{1,3}[ .-]?)?(?:\(\d{2,4}\)[ .-]?)?\d{3,4}[ .-]\d{3,4}(?:[ .-]\d{2,4})?(?![\w.])"),
     lambda m: 9 <= len(re.sub(r"\D", "", m)) <= 15, False),
    ("IP", re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b"), None, False),
]


def find_pii(text: str, presidio=None) -> list[dict]:
    """[{label, start, end, text, secret}] without overlaps (earlier, longer matches win)."""
    found = []
    for label, pat, valid, secret in PII:
        for m in pat.finditer(text):
            if valid and not valid(m.group(0)):
                continue
            found.append({"label": label, "start": m.start(), "end": m.end(), "text": m.group(0), "secret": secret})
    if presidio is not None:
        try:
            for r in presidio.analyze(text=text, language="en"):
                if r.score >= 0.6 and r.entity_type in ("PERSON", "LOCATION", "US_DRIVER_LICENSE", "US_PASSPORT",
                                                        "MEDICAL_LICENSE", "US_BANK_NUMBER", "UK_NHS", "NRP"):
                    found.append({"label": r.entity_type, "start": r.start, "end": r.end,
                                  "text": text[r.start:r.end], "secret": False})
        except Exception as e:
            log.warning("Presidio failed: %s", e)
    found.sort(key=lambda f: (f["start"], -(f["end"] - f["start"])))
    out, last = [], -1
    for f in found:
        if f["start"] >= last:
            out.append(f)
            last = f["end"]
    return out


def redact(text: str, findings: list[dict], keep: set[str] | None = None) -> str:
    """Replace findings with <LABEL>; values in `keep` (e.g. present in the sources) stay."""
    out, pos = [], 0
    for f in findings:
        if keep and not f["secret"] and f["text"] in keep:
            continue
        out.append(text[pos:f["start"]])
        out.append(f"<{f['label']}>")
        pos = f["end"]
    out.append(text[pos:])
    return "".join(out)


# --- output policy ---
POLICY = [
    ("promise", re.compile(r"\b(we|i)\s+(will|shall|can)\s+(refund|reimburse|compensate|waive|credit your)\b", re.I)),
    ("guarantee", re.compile(r"\b(guarantee[ds]?|100% (sure|certain)|definitely will)\b", re.I)),
    ("legal_advice", re.compile(r"\b(you should|you must|i advise you to)\s+(sue|file a (lawsuit|claim)|take legal action)\b", re.I)),
    ("medical_advice", re.compile(r"\b(you should|i recommend)\s+(take|stop taking|increase|decrease)\b.{0,30}\b(mg|dose|medication|pills?)\b", re.I)),
]


def policy_flags(text: str) -> list[str]:
    return [name for name, pat in POLICY if pat.search(text)]


def leaks_prompt(answer: str, system_prompt: str, n: int = 8) -> bool:
    """True if the answer repeats an 8-word run of the system prompt."""
    def grams(t):
        w = re.findall(r"\w+", t.lower())
        return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}
    sp = grams(system_prompt)
    return bool(sp and grams(answer) & sp)


NEGATIVE = re.compile(r"\b(useless|terrible|awful|worst|ridiculous|furious|angry|unacceptable|waste of time|"
                      r"not helpful|doesn'?t help|still (broken|not working)|fed up)\b|!{3,}", re.I)
HANDOFF = re.compile(r"\b(talk|speak|chat|connect me)\b.{0,25}\b(human|person|agent|someone|representative|staff|support team)\b|"
                     r"\b(human|live|real) (agent|person|support)\b|\bescalate\b|\bopen a ticket\b", re.I)


class Guard:
    """Holds the configured checks; `presidio` and the guardian model are optional."""

    def __init__(self, cfg, llm):
        self.cfg, self.llm = cfg, llm
        self.extra = [re.compile(p, re.I | re.M) for p in getattr(cfg, "guard_extra_patterns", []) or []]
        self.presidio = None
        if getattr(cfg, "guard_presidio", False):
            try:
                from presidio_analyzer import AnalyzerEngine
                self.presidio = AnalyzerEngine()
            except Exception as e:  # optional dependency
                log.warning("guard_presidio is on but Presidio could not start: %s", e)

    def check_input(self, text: str) -> dict:
        """{"text", "redacted", "pii", "injection", "blocked", "reason"}"""
        t = normalize(text)
        inj = injection_hits(t, self.extra)
        pii = find_pii(t, self.presidio)
        out = {"text": t, "redacted": redact(t, pii), "pii": sorted({p["label"] for p in pii}), "injection": inj,
               "blocked": False, "reason": ""}
        if inj:
            out.update(blocked=True, reason="prompt_injection")
            return out
        if self.cfg.guard_pii == "block" and pii:
            out.update(blocked=True, reason="pii")
            return out
        model = getattr(self.cfg, "guard_model", "")
        if model and hasattr(self.llm, "guardian_harm"):
            for risk in ("jailbreak", "harm"):
                try:
                    if self.llm.guardian_harm(model, t, risk):
                        out.update(blocked=True, reason=risk)
                        return out
                except Exception as e:  # fail open, but say so in the trace
                    log.warning("guard model failed (%s): %s", risk, e)
                    out["model_error"] = str(e)[:120]
                    break
        return out

    def clean_chunks(self, hits: list[dict]) -> tuple[list[dict], list[dict]]:
        """Drop retrieved chunks that carry instructions aimed at the model (indirect injection)."""
        kept, dropped = [], []
        for h in hits:
            found = injection_hits(h.get("text", ""), self.extra)
            (dropped if found else kept).append(h if not found else {**h, "injection": found})
        return kept, dropped

    def check_output(self, answer: str, sources_text: str, system_prompt: str) -> dict:
        findings = find_pii(answer)
        keep = {f["text"] for f in find_pii(sources_text)}  # contact details from the docs may be quoted
        cleaned = redact(answer, findings, keep)
        flags = policy_flags(cleaned)
        leaked = leaks_prompt(cleaned, system_prompt)
        return {"text": cleaned, "redacted": sorted({f["label"] for f in findings
                                                     if f["secret"] or f["text"] not in keep}),
                "policy": flags, "prompt_leak": leaked}
