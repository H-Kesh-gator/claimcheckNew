"""The agent runs against a scripted fake model server, so no key is needed."""

import asyncio
import json

import httpx
import pytest

from claimcheck.checkers import AgentChecker
from claimcheck.config import Settings
from claimcheck.llm import LLMError, OpenAICompatible
from claimcheck.models import Label, Verdict

SETTINGS = Settings(llm_model="fake", llm_api_key="test", llm_base_url="http://model.test/v1")
REAL_QUOTE = "Velorapine can cause fetal harm."


def call(name, **arguments):
    return {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [
        {"id": "c1", "type": "function",
         "function": {"name": name, "arguments": json.dumps(arguments)}}]}}],
        "usage": {"total_tokens": 10}}


def fake_llm(replies, seen=None, retries=0):
    queue = list(replies)

    def handle(request):
        if seen is not None:
            seen.append(json.loads(request.content))
        reply = queue.pop(0)
        return reply if isinstance(reply, httpx.Response) else httpx.Response(200, json=reply)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    return OpenAICompatible(SETTINGS, client, retries=retries, backoff_s=0)


def verify(store, retriever, replies, seen=None, max_steps=6):
    agent = AgentChecker(fake_llm(replies, seen), retriever, store, max_steps)
    return asyncio.run(agent.verify("Velorapine is safe in pregnancy.", store.find_drug("velorapine")))


def test_accepts_a_verdict_with_a_real_quote(store, retriever):
    verdict = verify(store, retriever, [
        call("search_label", query="pregnancy fetal harm"),
        call("submit_verdict", label="contradicted", quote=REAL_QUOTE, reason="Label lists harm.")])
    assert verdict.label is Label.CONTRADICTED and verdict.quote == REAL_QUOTE
    assert [s.tool for s in verdict.steps] == ["search_label", "submit_verdict"]
    assert verdict.tokens == 20 and not verdict.needs_review


def test_invented_quote_is_sent_back_and_can_be_corrected(store, retriever):
    seen = []
    verdict = verify(store, retriever, [
        call("read_section", section="use_in_specific_populations"),
        call("submit_verdict", label="supported", quote="Velorapine is safe in pregnancy.", reason="x"),
        call("submit_verdict", label="contradicted", quote=REAL_QUOTE, reason="x")], seen)
    assert "not in the text you were shown" in seen[2]["messages"][-1]["content"]
    assert verdict.label is Label.CONTRADICTED


def test_never_approves_when_the_model_keeps_inventing_quotes(store, retriever):
    lie = call("submit_verdict", label="supported", quote="Velorapine is safe in pregnancy.", reason="x")
    seen = []
    verdict = verify(store, retriever, [call("search_label", query="pregnancy"), lie, lie], seen, 3)
    assert verdict.label is Label.NOT_ENOUGH_EVIDENCE and verdict.needs_review
    assert seen[-1]["tool_choice"]["function"]["name"] == "submit_verdict"


def test_quote_from_a_passage_never_shown_is_rejected(store, retriever):
    verdict = verify(store, retriever, [
        call("submit_verdict", label="contradicted", quote=REAL_QUOTE, reason="guess")], max_steps=1)
    assert verdict.needs_review


def test_bad_tool_name_and_arguments_do_not_crash(store, retriever):
    seen = []
    verdict = verify(store, retriever, [
        call("delete_everything"), call("read_section", section="secrets"),
        call("search_label", query="pregnancy"),
        call("submit_verdict", label="not_enough_evidence", quote="", reason="Unclear.")], seen)
    assert "no tool called" in seen[1]["messages"][-1]["content"]
    assert "bad arguments" in seen[2]["messages"][-1]["content"]
    assert verdict.label is Label.NOT_ENOUGH_EVIDENCE and not verdict.needs_review


def test_extraction_drops_claims_not_found_in_the_copy(store, retriever):
    reply = call("submit_claims", claims=[
        {"claim": "Velorapine lowers blood pressure.", "source": "LOWERS blood\npressure"},
        {"claim": "Velorapine cures cancer.", "source": "cures cancer completely"}])
    agent = AgentChecker(fake_llm([reply]), retriever, store)
    claims, _ = asyncio.run(agent.extract("Velorapine lowers blood pressure."))
    assert [(c.text, c.start, c.end) for c in claims] == [("Velorapine lowers blood pressure.", 11, 32)]


def test_failed_extraction_falls_back_to_checking_every_sentence(store, retriever):
    text = {"choices": [{"message": {"role": "assistant", "content": "Sure!"}}]}
    agent = AgentChecker(fake_llm([text, text]), retriever, store)
    claims, _ = asyncio.run(agent.extract("It is safe. It is fast."))
    assert [c.text for c in claims] == ["It is safe.", "It is fast."]


APPROVED = Verdict(claim="Velorapine is for everyone with hypertension.", label=Label.SUPPORTED,
                   section="indications_and_usage", reason="ok", tokens=5,
                   quote="Velorapine is indicated for the treatment of hypertension in adults")


def challenge(store, retriever, reply, verdict=APPROVED):
    agent = AgentChecker(fake_llm([reply]), retriever, store)
    return asyncio.run(agent.challenge(verdict, store.find_drug("velorapine")))


def test_second_reviewer_can_overturn_with_proof(store, retriever):
    result = challenge(store, retriever, call(
        "submit_challenge", decision="overturn", label="contradicted",
        quote="treatment of hypertension in adults", reason="Adults only."))
    assert result.label is Label.CONTRADICTED and result.challenge == "Adults only."
    assert result.tokens == 15


def test_dispute_without_proof_goes_to_a_person(store, retriever):
    result = challenge(store, retriever, call(
        "submit_challenge", decision="overturn", label="contradicted",
        quote="this text is not in the label", reason="Hunch."))
    assert result.label is Label.SUPPORTED and result.needs_review


def test_only_approvals_are_challenged(store, retriever):
    rejected = APPROVED.model_copy(update={"label": Label.CONTRADICTED})
    agent = AgentChecker(fake_llm([]), retriever, store)  # any model call would fail
    assert asyncio.run(agent.challenge(rejected, {})) is rejected


def test_retries_a_rate_limit_but_not_a_bad_key():
    ok = call("submit_claims", claims=[])
    seen = []
    llm = fake_llm([httpx.Response(429), ok], seen, retries=2)
    assert asyncio.run(llm.chat([], [])).tokens == 10 and len(seen) == 2
    seen.clear()
    with pytest.raises(LLMError, match="401"):
        asyncio.run(fake_llm([httpx.Response(401), ok], seen, retries=2).chat([], []))
    assert len(seen) == 1
