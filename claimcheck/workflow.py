"""The review workflow, as a LangGraph state graph.

extract_claims -> verify_claims -> challenge_approvals -> apply_rules
    -> done, if nothing is wrong or no rewrite is wanted
    -> write_fix -> recheck_fix -> write_fix again (at most twice) or done
"""

import asyncio
from collections.abc import Callable
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from .checkers import Checker
from .llm import LLMError
from .models import Claim, Finding, Label, Rewrite, Status, Verdict
from .rules import apply_rules, status_of
from .store import Store

MAX_REWRITES = 2


class State(TypedDict, total=False):
    drug: dict
    copy_text: str
    want_rewrite: bool
    claims: list[Claim]
    verdicts: list[Verdict]
    findings: list[Finding]
    rewrite: Rewrite
    tokens: int


class Workflow:
    def __init__(self, store: Store, checker: Checker, max_parallel_claims: int = 4,
                 use_challenger: bool = True):
        self.checker = checker
        self.use_challenger = use_challenger
        self._store = store
        self._slots = asyncio.Semaphore(max_parallel_claims)
        self._graph = self._build()

    def _build(self):
        graph = StateGraph(State)
        graph.add_node("extract_claims", self._extract)
        graph.add_node("verify_claims", self._verify)
        graph.add_node("challenge_approvals", self._challenge)
        graph.add_node("apply_rules", self._rules)
        graph.add_node("write_fix", self._write_fix)
        graph.add_node("recheck_fix", self._recheck_fix)
        graph.add_edge(START, "extract_claims")
        graph.add_edge("extract_claims", "verify_claims")
        graph.add_edge("verify_claims", "challenge_approvals")
        graph.add_edge("challenge_approvals", "apply_rules")
        graph.add_conditional_edges("apply_rules", self._after_rules, ["write_fix", END])
        graph.add_edge("write_fix", "recheck_fix")
        graph.add_conditional_edges("recheck_fix", self._after_recheck, ["write_fix", END])
        return graph.compile()

    async def run(self, drug: dict, copy_text: str, want_rewrite: bool,
                  on_step: Callable[[str], None] | None = None) -> State:
        state: State = {"drug": drug, "copy_text": copy_text, "want_rewrite": want_rewrite,
                        "tokens": 0}
        async for update in self._graph.astream(state, stream_mode="updates"):
            for node, changes in update.items():
                state.update(changes)
                if on_step:
                    on_step(node)
        return state

    # Nodes. Each returns only the fields it changed.

    async def _extract(self, state: State) -> dict:
        claims, tokens = await self.checker.extract(state["copy_text"])
        return {"claims": claims, "tokens": state["tokens"] + tokens}

    async def _verify(self, state: State) -> dict:
        verdicts = await self._verify_all(state["claims"], state["drug"])
        return {"verdicts": verdicts, "tokens": state["tokens"] + sum(v.tokens for v in verdicts)}

    async def _challenge(self, state: State) -> dict:
        before = state["verdicts"]
        after = await self._challenge_all(before, state["drug"])
        spent = sum(v.tokens for v in after) - sum(v.tokens for v in before)
        return {"verdicts": after, "tokens": state["tokens"] + spent}

    async def _rules(self, state: State) -> dict:
        return {"findings": apply_rules(self._store, state["drug"], state["copy_text"],
                                        state["verdicts"])}

    async def _write_fix(self, state: State) -> dict:
        previous = state.get("rewrite")
        text = previous.text if previous else state["copy_text"]
        problems = previous.remaining if previous else state["findings"]
        attempts = previous.attempts + 1 if previous else 1
        try:
            fixed, tokens = await self.checker.rewrite(text, problems, state["verdicts"], state["drug"])
        except LLMError:
            # The review is still useful without a rewrite, so keep it.
            fixed, tokens, attempts = text, 0, MAX_REWRITES
        return {"rewrite": Rewrite(text=fixed, passed=False, attempts=attempts, remaining=problems),
                "tokens": state["tokens"] + tokens}

    async def _recheck_fix(self, state: State) -> dict:
        """The rewrite goes through the same checks as the original. It gets no free pass."""
        rewrite, drug = state["rewrite"], state["drug"]
        try:
            claims, tokens = await self.checker.extract(rewrite.text)
            verdicts = await self._challenge_all(await self._verify_all(claims, drug), drug)
        except LLMError:
            return {"rewrite": rewrite.model_copy(update={"attempts": MAX_REWRITES})}
        remaining = apply_rules(self._store, drug, rewrite.text, verdicts)
        passed = bool(claims) and status_of(remaining) is Status.READY_FOR_REVIEW
        return {"rewrite": rewrite.model_copy(update={"passed": passed, "remaining": remaining}),
                "tokens": state["tokens"] + tokens + sum(v.tokens for v in verdicts)}

    # Routing

    @staticmethod
    def _after_rules(state: State) -> str:
        clean = status_of(state["findings"]) is Status.READY_FOR_REVIEW
        return END if clean or not state["want_rewrite"] else "write_fix"

    @staticmethod
    def _after_recheck(state: State) -> str:
        rewrite = state["rewrite"]
        return END if rewrite.passed or rewrite.attempts >= MAX_REWRITES else "write_fix"

    # Claims run in parallel. One failed model call must not lose the others.

    async def judge(self, claims: list[Claim], drug: dict) -> list[Verdict]:
        return await self._challenge_all(await self._verify_all(claims, drug), drug)

    async def _verify_all(self, claims: list[Claim], drug: dict) -> list[Verdict]:
        async def one(claim: Claim) -> tuple[Verdict, LLMError | None]:
            place = {"start": claim.start, "end": claim.end}
            async with self._slots:
                try:
                    verdict = await self.checker.verify(claim.text, drug)
                    return verdict.model_copy(update=place), None
                except LLMError as error:
                    return Verdict(claim=claim.text, label=Label.NOT_ENOUGH_EVIDENCE,
                                   needs_review=True, **place,
                                   reason="The model call failed, so this was not checked."), error

        results = await asyncio.gather(*(one(c) for c in claims))
        errors = [error for _, error in results if error]
        if errors and len(errors) == len(results):
            raise errors[0]  # nothing was checked, so there is no report to give
        return [verdict for verdict, _ in results]

    async def _challenge_all(self, verdicts: list[Verdict], drug: dict) -> list[Verdict]:
        if not self.use_challenger:
            return verdicts

        async def one(verdict: Verdict) -> Verdict:
            async with self._slots:
                try:
                    return await self.checker.challenge(verdict, drug)
                except LLMError:
                    return verdict.model_copy(update={
                        "needs_review": True, "challenge": "The second review could not run."})

        return await asyncio.gather(*(one(v) for v in verdicts))
