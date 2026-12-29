"""Load drug labels into the database.

    python -m claimcheck.ingest --sample                  fictional labels, works offline
    python -m claimcheck.ingest --fetch metformin warfarin  real labels from openFDA
"""

import argparse
import hashlib
import json
from pathlib import Path

import httpx

from .config import Settings
from .embeddings import Embedder, make_embedder
from .llm import LLMError
from .models import Section
from .store import Store
from .text import chunk

OPENFDA_URL = "https://api.fda.gov/drug/label.json"
SAMPLE_FILE = Path(__file__).resolve().parent.parent / "data" / "sample_labels.json"
# Older labels keep warnings under different field names.
FIELD_ALIASES = {Section.WARNINGS: ("warnings_and_cautions", "warnings", "precautions")}


def parse_label(record: dict) -> dict[Section, str]:
    sections: dict[Section, str] = {}
    for section in Section:
        for field in FIELD_ALIASES.get(section, (section.value,)):
            text = "\n".join(record.get(field) or []).strip()
            if text:
                sections[section] = text
                break
    return sections


def ingest_record(store: Store, embedder: Embedder, name: str, record: dict, source: str) -> int:
    sections = parse_label(record)
    if not sections:
        raise ValueError(f"The label for {name} has none of the sections ClaimCheck reads.")
    chunks = [(section, piece) for section, text in sections.items() for piece in chunk(text)]
    vectors = embedder.embed([f"{section.value.replace('_', ' ')}: {t}" for section, t in chunks])
    fingerprint = json.dumps([embedder.name, sorted((s.value, t) for s, t in sections.items())])
    store.save_label(
        name=name.lower(),
        manufacturer=", ".join(record.get("openfda", {}).get("manufacturer_name", [])[:1]),
        effective_date=record.get("effective_time", ""),
        source=source,
        embedder=embedder.name,
        version=hashlib.sha256(fingerprint.encode()).hexdigest()[:16],
        sections=sections,
        chunks=chunks,
        vectors=vectors,
    )
    return len(chunks)


def pick_record(name: str, results: list[dict]) -> dict | None:
    """Prefer a prescription label for this drug alone, not a combination product."""
    wanted = name.lower()

    def rank(record: dict) -> tuple:
        info = record.get("openfda", {})
        substances = info.get("substance_name", [])
        single = len(substances) == 1 and wanted.split()[0] in substances[0].lower()
        prescription = "HUMAN PRESCRIPTION DRUG" in info.get("product_type", [])
        return single, prescription, len(parse_label(record)), record.get("effective_time", "")

    usable = [r for r in results if parse_label(r) and rank(r)[0]]
    return max(usable, key=rank) if usable else None


def fetch_label(name: str, client: httpx.Client) -> dict:
    response = client.get(OPENFDA_URL, params={
        "search": f'openfda.generic_name:"{name}"', "limit": "50"})
    if response.status_code == 404:
        raise ValueError(f"openFDA has no label for {name!r}.")
    response.raise_for_status()
    record = pick_record(name, response.json().get("results", []))
    if record is None:
        raise ValueError(f"openFDA has no single-ingredient label for {name!r}.")
    return record


def ingest_sample(store: Store, embedder: Embedder) -> int:
    records = json.loads(SAMPLE_FILE.read_text(encoding="utf-8"))
    for record in records:
        ingest_record(store, embedder, record["openfda"]["generic_name"][0], record,
                      "fictional sample")
    return len(records)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--fetch", nargs="+", metavar="DRUG", default=[])
    args = parser.parse_args()
    if not args.sample and not args.fetch:
        parser.error("choose --sample, --fetch, or both")

    settings = Settings.from_env()
    store, embedder = Store(settings.db_path), make_embedder(settings)
    if args.sample:
        print(f"Loaded {ingest_sample(store, embedder)} fictional labels")
    with httpx.Client(timeout=30) as client:
        for name in args.fetch:
            try:
                record = fetch_label(name, client)
                count = ingest_record(store, embedder, name, record, "openFDA")
                print(f"Loaded {name}: {count} chunks, label dated {record.get('effective_time')}")
            except (ValueError, httpx.HTTPError, LLMError) as error:
                print(f"Skipped {name}: {error}")


if __name__ == "__main__":
    main()
