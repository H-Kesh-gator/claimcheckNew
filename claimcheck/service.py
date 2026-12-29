"""Wraps the workflow with the cache, the audit log and human reviews."""

import hashlib
import json
import time
import uuid
from collections.abc import Callable

from .checkers import AgentChecker, Checker, RuleChecker
from .config import Settings
from .embeddings import make_embedder
from .llm import OpenAICompatible
from .models import Report, ReviewRequest
from .retrieval import Retriever
from .rules import RULES_VERSION, status_of
from .store import Store
from .text import locate, overlaps, sentences
from .workflow import State, Workflow


class NotFound(LookupError):
    pass


class ClaimCheckService:
    def __init__(self, store: Store, retriever: Retriever, workflow: Workflow):
        self.store = store
        self.retriever = retriever
        self.workflow = workflow

    def find_drug(self, name: str) -> dict:
        drug = self.store.find_drug(name)
        if drug is None:
            raise NotFound(f"No label loaded for {name!r}.")
        return drug

    async def check(self, drug_name: str, copy_text: str, suggest_rewrite: bool = True,
                    on_step: Callable[[str], None] | None = None) -> Report:
        started = time.perf_counter()
        drug = self.find_drug(drug_name)
        # Label and rules versions are in the key, so changing either clears old answers.
        key = hashlib.sha256(json.dumps(
            [drug["name"], drug["version"], RULES_VERSION, self.workflow.checker.name,
             self.workflow.use_challenger, suggest_rewrite, copy_text]).encode()).hexdigest()
        if cached := self.store.cached_check(key):
            return cached

        state = await self.workflow.run(drug, copy_text, suggest_rewrite, on_step)
        report = Report(
            id=uuid.uuid4().hex, drug=drug["name"], status=status_of(state["findings"]),
            verdicts=state["verdicts"], findings=state["findings"],
            not_checked=_not_checked(copy_text, state), rewrite=state.get("rewrite"),
            checker=self.workflow.checker.name,
            latency_ms=round((time.perf_counter() - started) * 1000), tokens=state["tokens"])
        self.store.save_check(drug["id"], key, copy_text, report)
        return report

    def review(self, check_id: str, decision: ReviewRequest) -> None:
        report = self.store.get_check(check_id)
        if report is None or decision.claim_index >= len(report.verdicts):
            raise NotFound("No such check or claim.")
        self.store.save_review(check_id, decision.claim_index, decision.label.value, decision.note)


def _not_checked(copy_text: str, state: State) -> list[str]:
    missed = []
    for sentence in sentences(copy_text):
        start, end = locate(copy_text, sentence) or (None, None)
        if not any(overlaps(start, end, c.start, c.end) for c in state["claims"]):
            missed.append(sentence)
    return missed


def build_service(settings: Settings, checker_name: str = "auto",
                  use_challenger: bool = True) -> ClaimCheckService:
    store = Store(settings.db_path)
    embedder = make_embedder(settings)
    if store.embedders() - {embedder.name}:
        raise SystemExit("Some labels were loaded with a different embedding model. "
                         f"Delete {settings.db_path} and run claimcheck.ingest again.")
    retriever = Retriever(store, embedder)
    if checker_name == "agent" and not settings.llm_model:
        raise SystemExit("Set LLM_MODEL (see .env.example) to use the agent.")
    if checker_name == "rules" or not settings.llm_model:
        checker: Checker = RuleChecker(retriever)
    else:
        checker = AgentChecker(OpenAICompatible(settings), retriever, store, settings.max_steps)
    workflow = Workflow(store, checker, settings.max_parallel_claims, use_challenger)
    return ClaimCheckService(store, retriever, workflow)
