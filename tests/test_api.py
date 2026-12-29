import json
import re

import pytest
from fastapi.testclient import TestClient

from claimcheck.api import create_app
from claimcheck.checkers import RuleChecker
from claimcheck.config import Settings
from claimcheck.embeddings import HashingEmbedder
from claimcheck.evaluate import Example, verdict_scores
from claimcheck.ingest import SAMPLE_FILE, ingest_record
from claimcheck.llm import LLMError
from claimcheck.models import Label, Verdict
from claimcheck.service import ClaimCheckService
from claimcheck.workflow import Workflow

GOOD = ("Velorapine is indicated for the treatment of hypertension in adults. "
        "When pregnancy is detected, discontinue velorapine as soon as possible. "
        "Velorapine is contraindicated in patients with a history of angioedema.")


@pytest.fixture
def client(store, retriever):
    service = ClaimCheckService(store, retriever, Workflow(store, RuleChecker(retriever)))
    with TestClient(create_app(Settings(), service)) as client:
        client.service = service
        yield client


def check(client, copy, drug="velorapine"):
    return client.post("/v1/checks", json={"drug": drug, "copy_text": copy})


def test_accurate_and_balanced_copy_has_no_issues(client):
    body = check(client, GOOD).json()
    assert body["status"] == "ready_for_human_review" and body["findings"] == []
    assert body["rewrite"] is None


def test_wrong_dose_and_missing_warnings_are_reported(client):
    body = check(client, "The recommended starting dose is 40 mg taken orally once daily.").json()
    assert body["status"] == "blocked"
    assert {f["rule"] for f in body["findings"]} == {"CLM-1", "BAL-1", "BAL-2"}


def test_repeat_is_cached_until_the_label_changes(client):
    assert not check(client, GOOD).json()["cached"]
    assert check(client, GOOD).json()["cached"]
    record = json.loads(SAMPLE_FILE.read_text(encoding="utf-8"))[0]
    record["contraindications"] = ["Contraindicated in patients with severe kidney disease or gout."]
    ingest_record(client.service.store, HashingEmbedder(), "velorapine", record, "test")
    assert not check(client, GOOD).json()["cached"]


def test_saved_checks_and_stats(client):
    report = check(client, GOOD).json()
    assert client.get(f"/v1/checks/{report['id']}").json()["id"] == report["id"]
    assert client.get("/v1/checks/nope").status_code == 404
    assert client.get("/v1/stats").json()["drugs"][0]["claims"] == 3


def test_input_errors(client):
    assert check(client, GOOD, drug="unknown").status_code == 404
    assert check(client, "short").status_code == 422
    assert client.get("/v1/search", params={"drug": "velorapine", "q": "dose", "k": 99}).status_code == 422
    assert len(client.get("/v1/search", params={"drug": "velorapine", "q": "dose"}).json()) == 5


def test_model_outage_returns_502(client, monkeypatch):
    async def down(claim, drug):
        raise LLMError("secret provider detail")
    monkeypatch.setattr(client.service.workflow.checker, "verify", down)
    response = check(client, GOOD)
    assert response.status_code == 502 and "secret" not in response.text
    stream = client.post("/v1/checks/stream", json={"drug": "velorapine", "copy_text": GOOD}).text
    assert "event: error" in stream and "secret" not in stream


def test_stream_sends_steps_then_the_report(client):
    text = client.post("/v1/checks/stream", json={"drug": "velorapine", "copy_text": GOOD}).text
    assert re.findall(r"event: (\w+)", text) == ["step"] * 4 + ["report"]


def test_human_decisions_become_evaluation_examples(client):
    report = check(client, GOOD).json()
    url = f"/v1/checks/{report['id']}/reviews"
    assert client.post(url, json={"claim_index": 0, "label": "supported"}).status_code == 200
    assert client.post(url, json={"claim_index": 0, "label": "contradicted"}).status_code == 200
    assert client.post(url, json={"claim_index": 99, "label": "supported"}).status_code == 404
    example = Example.model_validate_json(client.get("/v1/reviews/export").text)
    assert example.label is Label.CONTRADICTED  # the newest decision wins
    stats = client.get("/v1/stats").json()
    assert (stats["reviewed_claims"], stats["reviewer_agreed"]) == (1, 0)


def test_health_and_page(client):
    assert client.get("/healthz").json()["drugs"] == 4
    assert "ClaimCheck" in client.get("/").text


def test_false_approval_rate_counts_only_bad_claims_marked_supported():
    S, C = Label.SUPPORTED, Label.CONTRADICTED
    examples = [Example(drug="d", claim="c", label=x) for x in (S, C, C)]
    verdicts = [Verdict(claim="c", label=x) for x in (S, S, C)]
    scores = verdict_scores(examples, verdicts)
    assert scores["false_approval_rate"] == 0.5 and scores["accuracy"] == 0.667
