# ClaimCheck

Reviews pharma marketing copy against the drug's FDA label. It finds claims the label contradicts or
does not back, shows the exact label words, writes a corrected version, and then checks that version
the same way.

Pharma companies review adverts for medical, legal and regulatory problems before they run.
ClaimCheck does a first pass so a human reviewer starts from evidence. It never approves copy, and
it is not medical advice.

## Run it

Needs Python 3.11 or newer.

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
python -m claimcheck.ingest --sample                 # four fictional drugs, works offline
uvicorn claimcheck.api:app                           # http://localhost:8000, API docs at /docs
```

This runs a word-matching baseline that needs no key. To use the LLM agents, copy `.env.example` to
`.env`, set `LLM_API_KEY` and `LLM_MODEL`, and restart. Load real labels from openFDA with:

```bash
python -m claimcheck.ingest --fetch metformin atorvastatin warfarin
```

## How it works

The workflow is a LangGraph state graph:

```mermaid
flowchart LR
    A[extract_claims] --> B[verify_claims] --> C[challenge_approvals] --> D[apply_rules]
    D -->|no problems| Z([report])
    D -->|problems| E[write_fix] --> F[recheck_fix]
    F -->|passed, or two tries used| Z
    F -->|problems left| E
```

| Step | What it does |
|---|---|
| `extract_claims` | Splits copy into claims. A claim must point to real words in the copy or it is dropped |
| `verify_claims` | An agent searches one drug's label and gives a verdict. Code checks its quote is real |
| `challenge_approvals` | A second agent tries to prove each approval wrong, and needs a label quote to overturn it |
| `apply_rules` | Applies versioned rules from `rules.json`: missing risks, "no side effects", "better than" |
| `write_fix`, `recheck_fix` | Writes corrected copy, then puts it through every check above |

Design choices:

- **Search covers one drug at a time**, so another drug's label can never be cited.
- **Keyword (BM25) and vector results are merged by rank**, because their scores use different scales.
- **Only approvals are challenged.** A wrong approval is the costly mistake, so that is where the extra model call goes.
- **A dispute without proof goes to a person.** Neither agent wins by sounding confident.
- **Cached answers depend on the label and rules versions**, so changing either clears them.
- **Sentences nobody checked are listed** in the report, so nothing is skipped silently.
- **Human decisions are saved** and can be exported as new test cases.

## Evaluation

```bash
python -m claimcheck.evaluate --checker rules
python -m claimcheck.evaluate --checker agent --out results.csv
python -m claimcheck.evaluate --checker agent --no-challenger   # is the second agent worth its cost?
python -m claimcheck.evaluate --checker agent --planted         # errors planted in every loaded label
```

**Labelled claims.** 48 claims about the four fictional drugs in `evals/sample_claims.jsonl`.

| Checker | Accuracy | Macro F1 | False approval rate |
|---|---|---|---|
| Baseline | 62.5% | 0.622 | 3.3% |
| Agent, no challenger | not run yet | | |
| Agent with challenger | not run yet | | |

*False approval rate* is the share of bad claims marked as supported.

**Planted errors.** `--planted` takes true sentences from the loaded labels and plants one mistake in
each. It works on real labels with no hand labelling. On the four fictional labels:

| Checker | Caught | Amount | Frequency | Negation | Population | False alarms |
|---|---|---|---|---|---|---|
| Baseline | 45/58 (77.6%) | 27/29 | 0/7 | 18/18 | 0/4 | 0/49 |

The baseline catches changed numbers and flipped negatives, but misses every "once daily" turned into
"twice daily" and every "adults" turned into "adults and children". True sentences here are copied
word for word from the label, so expect more false alarms on paraphrased copy.

**Retrieval.** With the built-in hashing embedder, keyword search has the best MRR (0.875, against
0.854 for hybrid). The labels are short and that embedder matches spelling, not meaning. Set
`EMBED_MODEL` and use real labels before drawing a conclusion.

## API

| Route | Purpose |
|---|---|
| `POST /v1/checks` | Check copy: `{"drug": "...", "copy_text": "...", "suggest_rewrite": true}` |
| `POST /v1/checks/stream` | The same, with live progress as server-sent events |
| `GET /v1/checks/{id}` | Read a saved report |
| `POST /v1/checks/{id}/reviews` | Save a human decision on one claim |
| `GET /v1/reviews/export` | Human decisions as evaluation examples |
| `GET /v1/search?drug=&q=` | Search one label |
| `GET /v1/stats` | Verdicts for each drug, and how often reviewers agreed |

## Limits

- A real quote can still be misread. The quote check proves the words exist, not that the verdict is right.
- Both agents use the same model, so they can share a blind spot.
- Missing-risk detection uses word overlap. It can miss a paraphrase or accept a weak mention.
- The rules are illustrative. A regulatory team would have to write the real ones.
- It reads text only, not images, layout or font size.
- There is no login or rate limiting. Do not expose it publicly with a paid key.

## Related projects

These shaped the design. No code was copied from them.

- [Loki / OpenFactVerification](https://github.com/Libr-AI/OpenFactVerification): splitting text into claims, skipping statements that are not factual, marking results in the original text.
- [pre-mlr-review-agent](https://github.com/zubertaj123/pre-mlr-review-agent): rules as versioned data with severity levels, and rejecting findings whose quoted words do not exist.
- [multi-agent-research-system](https://github.com/KimjiP/multi-agent-research-system): testing a reviewer by planting errors.
- [pharma-mlr-compliance](https://github.com/sriram36/pharma-mlr-compliance): a draft, check and revise loop with human sign-off.
