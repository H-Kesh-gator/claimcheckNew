import asyncio

import pytest

from claimcheck.checkers import RuleChecker
from claimcheck.llm import LLMError
from claimcheck.models import Claim, Label, Section, Status, Verdict
from claimcheck.plant import build_benchmark, plant_errors
from claimcheck.retrieval import Retriever
from claimcheck.rules import apply_rules, status_of
from claimcheck.service import ClaimCheckService
from claimcheck.workflow import MAX_REWRITES, Workflow

BAD_COPY = ("Velorapine lowers blood pressure in adults with hypertension. Start with 40 mg once daily. "
            "Velorapine is completely safe during pregnancy. Ask your doctor about velorapine today.")


def service_with(store, retriever, checker) -> ClaimCheckService:
    return ClaimCheckService(store, retriever, Workflow(store, checker))


def test_findings_point_at_the_exact_words(store, retriever):
    report = asyncio.run(service_with(store, retriever, RuleChecker(retriever))
                         .check("velorapine", BAD_COPY))
    marked = {f.rule: BAD_COPY[f.start:f.end] for f in report.findings if f.start is not None}
    assert marked["CLM-1"] == "Start with 40 mg once daily."
    assert marked["LANG-1"] == "completely safe"
    assert report.status is Status.BLOCKED
    assert report.not_checked == ["Ask your doctor about velorapine today."]


def test_rewrite_is_rechecked_and_passes(store, retriever):
    steps = []
    report = asyncio.run(service_with(store, retriever, RuleChecker(retriever))
                         .check("velorapine", BAD_COPY, on_step=steps.append))
    assert steps[-2:] == ["write_fix", "recheck_fix"]
    assert report.rewrite.passed and "20 mg" in report.rewrite.text
    assert "completely safe" not in report.rewrite.text


def test_rewrite_can_be_turned_off(store, retriever):
    report = asyncio.run(service_with(store, retriever, RuleChecker(retriever))
                         .check("velorapine", BAD_COPY, suggest_rewrite=False))
    assert report.rewrite is None and report.status is Status.BLOCKED


class Scripted(RuleChecker):
    """The baseline, with chosen steps replaced."""

    def __init__(self, retriever: Retriever, **replace):
        super().__init__(retriever)
        for name, function in replace.items():
            setattr(self, name, function)


def test_a_rewrite_that_never_improves_stops_and_is_not_passed(store, retriever):
    calls = []

    async def rewrite(copy_text, findings, verdicts, drug):
        calls.append(1)
        return copy_text, 0

    report = asyncio.run(service_with(store, retriever, Scripted(retriever, rewrite=rewrite))
                         .check("velorapine", BAD_COPY))
    assert len(calls) == MAX_REWRITES and not report.rewrite.passed and report.rewrite.remaining


def test_a_failed_rewrite_keeps_the_review(store, retriever):
    async def rewrite(*_):
        raise LLMError("down")

    report = asyncio.run(service_with(store, retriever, Scripted(retriever, rewrite=rewrite))
                         .check("velorapine", BAD_COPY))
    assert report.findings and not report.rewrite.passed


def test_one_failed_claim_is_flagged_and_the_report_is_not_cached(store, retriever):
    async def verify(claim, drug):
        if "40 mg" in claim:
            raise LLMError("down")
        return Verdict(claim=claim, label=Label.SUPPORTED)

    service = service_with(store, retriever, Scripted(retriever, verify=verify))
    first = asyncio.run(service.check("velorapine", BAD_COPY, suggest_rewrite=False))
    assert [v.needs_review for v in first.verdicts] == [False, True, False]
    assert "CLM-3" in {f.rule for f in first.findings}
    assert not asyncio.run(service.check("velorapine", BAD_COPY, suggest_rewrite=False)).cached


def test_failed_second_review_is_flagged(store, retriever):
    async def challenge(verdict, drug):
        raise LLMError("down")

    workflow = Workflow(store, Scripted(retriever, challenge=challenge))
    claims = [Claim(text="Velorapine may be taken with or without food.")]
    [verdict] = asyncio.run(workflow.judge(claims, store.find_drug("velorapine")))
    assert verdict.needs_review


@pytest.mark.parametrize("text,rule", [
    ("It has no side effects at all.", "LANG-1"),
    ("The #1 choice for migraine.", "LANG-2"),
    ("Works better than other medicines.", "LANG-2"),
    ("Results guaranteed.", "LANG-3"),
])
def test_language_rules(store, text, rule):
    # dornivast has no boxed warning, so BAL-1 must stay quiet
    found = {f.rule for f in apply_rules(store, store.find_drug("dornivast"), text, [])}
    assert rule in found and "BAL-1" not in found


def test_no_findings_means_ready_for_review_not_approved():
    assert status_of([]).value == "ready_for_human_review"


def test_planted_errors_change_the_meaning():
    planted = plant_errors("The recommended starting dose is 20 mg taken once daily in adults.",
                           Section.INDICATIONS)
    assert "40 mg" in planted["amount"] and "twice daily" in planted["frequency"]
    assert "adults and children" in planted["population"]
    assert plant_errors("Correct volume depletion first.", Section.WARNINGS) == {}


def test_benchmark_is_repeatable_and_has_both_answers(store):
    rows = build_benchmark(store, limit=60)
    assert rows == build_benchmark(store, limit=60) and len(rows) <= 60
    assert {r["true"] for r in rows} == {True, False}
