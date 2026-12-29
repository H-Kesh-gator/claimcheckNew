"""Applies the rules in rules.json. No LLM is involved, so results are repeatable."""

import json
import re
from pathlib import Path

from .models import Finding, Label, Section, Severity, Status, Verdict
from .store import Store
from .text import sentences, terms

_FILE = json.loads((Path(__file__).parent / "rules.json").read_text(encoding="utf-8"))
RULES_VERSION: str = _FILE["version"]
RULES: list[dict] = _FILE["rules"]
_ORDER = {Severity.BLOCKER: 0, Severity.MAJOR: 1, Severity.MINOR: 2}


def risk_text(store: Store, drug: dict, section: Section) -> str:
    return " ".join(sentences(store.section_text(drug["id"], section))[:2])[:400]


def _mentions(copy_text: str, section_text: str, drug_name: str) -> bool:
    """True if half of some copy sentence, and three or more words, is about this section."""
    ignore = terms(drug_name)
    section_terms = terms(section_text) - ignore
    if len(section_terms) < 5:  # the section is absent, or just says "None."
        return True
    for sentence in sentences(copy_text):
        copy_terms = terms(sentence) - ignore
        shared = len(copy_terms & section_terms)
        if shared >= 3 and shared / len(copy_terms) >= 0.5:
            return True
    return False


def apply_rules(store: Store, drug: dict, copy_text: str, verdicts: list[Verdict]) -> list[Finding]:
    findings: list[Finding] = []
    for rule in RULES:
        base = {"rule": rule["id"], "severity": rule["severity"], "title": rule["title"]}
        if rule["kind"] == "verdict":
            for v in verdicts:
                kind = "needs_review" if v.needs_review else v.label.value
                if kind == rule["when"]:
                    findings.append(Finding(**base, detail=v.reason, start=v.start, end=v.end,
                                            section=v.section, quote=v.quote))
        elif rule["kind"] == "must_mention":
            section = Section(rule["section"])
            if not _mentions(copy_text, store.section_text(drug["id"], section), drug["name"]):
                findings.append(Finding(**base, detail=rule["basis"], section=section,
                                        quote=risk_text(store, drug, section)))
        elif rule["kind"] == "phrase":
            for match in re.finditer(rule["pattern"], copy_text, re.IGNORECASE):
                findings.append(Finding(**base, detail="",
                                        start=match.start(), end=match.end()))
    return sorted(findings, key=lambda f: (_ORDER[f.severity], f.start is not None, f.start or 0))


def status_of(findings: list[Finding]) -> Status:
    severities = {f.severity for f in findings}
    if Severity.BLOCKER in severities:
        return Status.BLOCKED
    return Status.NEEDS_CHANGES if Severity.MAJOR in severities else Status.READY_FOR_REVIEW
