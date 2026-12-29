import json

from claimcheck.embeddings import HashingEmbedder
from claimcheck.ingest import SAMPLE_FILE, ingest_record, pick_record
from claimcheck.models import Section
from claimcheck.text import chunk, contains_quote


def test_chunks_keep_whole_sentences_and_overlap():
    text = " ".join(f"Sentence number {i} has exactly seven words." for i in range(10))
    pieces = chunk(text, max_words=21)
    assert all(p.startswith("Sentence") and p.endswith("words.") for p in pieces)
    assert pieces[0].split(". ")[-1].rstrip(".") in pieces[1]


def test_a_very_long_sentence_is_split_without_losing_words():
    text = " ".join(f"w{i}" for i in range(250))
    assert " ".join(chunk(text, max_words=90)) == text


def test_quote_match_ignores_case_spacing_and_fancy_punctuation():
    source = "The dose isn\u2019t  established in\nchildren."
    assert contains_quote(source, "the dose isn't established")
    assert not contains_quote(source, "the dose is established")
    assert not contains_quote(source, "dose")  # too short to prove anything


def test_search_never_returns_another_drugs_label(store, retriever):
    drug = store.find_drug("Velorapine")
    allowed = set(store.vectors(drug["id"])[0])
    for mode in ("keyword", "vector", "hybrid"):
        hits = retriever.search(drug["id"], "thyroid tumors migraine cholesterol dose", 20, mode)
        assert hits and {h.id for h in hits} <= allowed


def test_search_survives_query_syntax_characters(store, retriever):
    drug = store.find_drug("velorapine")
    assert retriever.search(drug["id"], 'dose" OR (NEAR * AND -- ;')


def test_loading_a_label_again_replaces_it(store):
    before = store.drugs()
    record = json.loads(SAMPLE_FILE.read_text(encoding="utf-8"))[0]
    old = store.find_drug("velorapine")
    ingest_record(store, HashingEmbedder(), "velorapine", record, "test")
    assert store.find_drug("velorapine")["version"] == old["version"]
    record["contraindications"] = ["Completely new contraindication wording for this label."]
    ingest_record(store, HashingEmbedder(), "velorapine", record, "test")
    new = store.find_drug("velorapine")
    assert new["id"] == old["id"] and new["version"] != old["version"]
    assert "Completely new" in store.section_text(new["id"], Section.CONTRAINDICATIONS)
    assert len(store.drugs()) == len(before)


def test_picks_the_single_ingredient_prescription_label():
    def record(substances, kind):
        return {"openfda": {"substance_name": substances, "product_type": [kind]},
                "indications_and_usage": ["text"]}
    combo = record(["METFORMIN HYDROCHLORIDE", "SITAGLIPTIN"], "HUMAN PRESCRIPTION DRUG")
    single = record(["METFORMIN HYDROCHLORIDE"], "HUMAN PRESCRIPTION DRUG")
    assert pick_record("metformin", [combo, single]) is single
    assert pick_record("metformin", [combo]) is None
