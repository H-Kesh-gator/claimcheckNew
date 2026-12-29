"""Measure retrieval and verdict quality on labelled claims.

    python -m claimcheck.evaluate --checker rules
    python -m claimcheck.evaluate --checker agent --file evals/my_claims.jsonl
    python -m claimcheck.evaluate --checker agent --planted      errors planted in loaded labels
    python -m claimcheck.evaluate --checker agent --no-challenger    is the second agent worth it?
"""

import argparse
import asyncio
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from pydantic import BaseModel

from .config import Settings
from .llm import LLMError
from .models import Claim, Label, Section, Verdict
from .plant import build_benchmark
from .retrieval import MODES, Retriever
from .service import ClaimCheckService, build_service
from .store import Store

LABELS = [label.value for label in Label]


class Example(BaseModel):
    drug: str
    claim: str
    label: Label
    section: Section | None = None
    kind: str = "other"


def load(path: Path) -> list[Example]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [Example.model_validate_json(line) for line in lines if line.strip()]


def retrieval_scores(examples: list[Example], store: Store, retriever: Retriever,
                     k: int = 5) -> dict[str, dict]:
    """Did the section that settles the claim appear in the top k passages?"""
    cases = [e for e in examples if e.section]
    scores = {}
    for mode in MODES:
        ranks = []
        for example in cases:
            hits = retriever.search(store.find_drug(example.drug)["id"], example.claim, k, mode)
            ranks.append(next((i for i, h in enumerate(hits, 1) if h.section == example.section), 0))
        scores[mode] = {
            "recall_at_1": round(sum(r == 1 for r in ranks) / len(cases), 3),
            f"recall_at_{k}": round(sum(r > 0 for r in ranks) / len(cases), 3),
            "mrr": round(sum(1 / r for r in ranks if r) / len(cases), 3),
        } if cases else {}
    return scores


def verdict_scores(examples: list[Example], verdicts: list[Verdict]) -> dict:
    pairs = [(e.label.value, v.label.value) for e, v in zip(examples, verdicts, strict=True)]
    confusion = Counter(pairs)
    f1 = {}
    for label in LABELS:
        hit = confusion[label, label]
        predicted = sum(n for (_, p), n in confusion.items() if p == label)
        actual = sum(n for (a, _), n in confusion.items() if a == label)
        f1[label] = round(2 * hit / (predicted + actual), 3) if predicted + actual else 0.0
    by_kind: dict[str, list[bool]] = defaultdict(list)
    for example, (actual, predicted) in zip(examples, pairs, strict=True):
        by_kind[example.kind].append(actual == predicted)
    bad = [p for a, p in pairs if a != "supported"]
    return {
        "accuracy": round(sum(a == p for a, p in pairs) / len(pairs), 3),
        "macro_f1": round(sum(f1.values()) / len(f1), 3),
        # The costly mistake here: telling a reviewer that a bad claim is fine.
        "false_approval_rate": round(bad.count("supported") / len(bad), 3) if bad else 0.0,
        "needs_review_rate": round(sum(v.needs_review for v in verdicts) / len(verdicts), 3),
        "f1": f1,
        "confusion": {a: {p: confusion[a, p] for p in LABELS} for a in LABELS},
        "accuracy_by_kind": {k: f"{sum(v)}/{len(v)}" for k, v in sorted(by_kind.items())},
        "tokens_per_claim": round(sum(v.tokens for v in verdicts) / len(verdicts)),
    }


def planted_scores(rows: list[dict], verdicts: list[Verdict]) -> dict:
    """How many planted errors were caught, and how many true sentences were flagged?"""
    caught: dict[str, list[bool]] = defaultdict(list)
    flagged = []
    for row, verdict in zip(rows, verdicts, strict=True):
        approved = verdict.label is Label.SUPPORTED and not verdict.needs_review
        if row["true"]:
            flagged.append(not approved)
        else:
            caught[row["kind"]].append(not approved)
    errors = [hit for hits in caught.values() for hit in hits]
    return {
        "planted_errors": len(errors),
        "catch_rate": round(sum(errors) / len(errors), 3) if errors else 0.0,
        "true_sentences": len(flagged),
        "false_alarm_rate": round(sum(flagged) / len(flagged), 3) if flagged else 0.0,
        "caught_by_kind": {k: f"{sum(v)}/{len(v)}" for k, v in sorted(caught.items())},
    }


async def run(service: ClaimCheckService, claims: list[tuple[str, str]]) -> list[Verdict]:
    """Judge (drug, claim) pairs through the same steps the workflow uses."""
    by_drug: dict[str, list[int]] = defaultdict(list)
    for i, (drug, _) in enumerate(claims):
        by_drug[drug].append(i)
    verdicts: dict[int, Verdict] = {}
    for drug, positions in by_drug.items():
        batch = [Claim(text=claims[i][1]) for i in positions]
        try:
            results = await service.workflow.judge(batch, service.find_drug(drug))
        except LLMError as error:
            sys.exit(f"Every model call failed for {drug}: {error}")
        verdicts.update(zip(positions, results, strict=True))
    return [verdicts[i] for i in range(len(claims))]


def write_csv(path: Path, examples: list[Example], verdicts: list[Verdict]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["drug", "claim", "kind", "expected", "predicted", "correct", "quote", "reason"])
        for e, v in zip(examples, verdicts, strict=True):
            writer.writerow([e.drug, e.claim, e.kind, e.label.value, v.label.value,
                             int(e.label == v.label), v.quote or "", v.reason])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--file", type=Path, default=Path("evals/sample_claims.jsonl"))
    parser.add_argument("--checker", choices=["rules", "agent"], default="rules")
    parser.add_argument("--no-challenger", action="store_true", help="skip the second reviewer")
    parser.add_argument("--planted", action="store_true", help="use errors planted in loaded labels")
    parser.add_argument("--limit", type=int, default=200, help="most claims to use with --planted")
    parser.add_argument("--out", type=Path, help="write one CSV row per claim, to open in Excel")
    parser.add_argument("--min-macro-f1", type=float, default=0.0)
    parser.add_argument("--max-false-approval", type=float, default=1.0)
    args = parser.parse_args()

    settings = Settings.from_env()
    service = build_service(settings, args.checker, not args.no_challenger)
    about = {"checker": service.workflow.checker.name, "challenger": not args.no_challenger}
    if args.planted:
        rows = build_benchmark(service.store, args.limit)
        if not rows:
            sys.exit("Load some labels first: python -m claimcheck.ingest --sample")
        verdicts = asyncio.run(run(service, [(r["drug"], r["claim"]) for r in rows]))
        print(json.dumps(about | planted_scores(rows, verdicts), indent=2))
        return

    examples = load(args.file)
    missing = sorted({e.drug for e in examples if service.store.find_drug(e.drug) is None})
    if missing:
        sys.exit(f"Load these labels first (python -m claimcheck.ingest): {', '.join(missing)}")

    verdicts = asyncio.run(run(service, [(e.drug, e.claim) for e in examples]))
    scores = verdict_scores(examples, verdicts)
    print(json.dumps(about | {"claims": len(examples),
                      "retrieval": retrieval_scores(examples, service.store, service.retriever),
                      "verdicts": scores}, indent=2))
    if args.out:
        write_csv(args.out, examples, verdicts)
    if scores["macro_f1"] < args.min_macro_f1 or scores["false_approval_rate"] > args.max_false_approval:
        sys.exit("Quality gate failed.")


if __name__ == "__main__":
    main()
