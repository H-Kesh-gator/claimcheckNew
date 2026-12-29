"""Makes a benchmark from any loaded label by planting errors in true sentences.

Each label sentence gives one true claim, plus a false copy for each planted error that
fits it. This tests the checker on real labels without weeks of labelling by hand.
"""

import random
import re

from .models import Section
from .store import Store
from .text import sentences

_AMOUNT = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)(?=\s?(?:%|mg|mcg|mL|weeks?|months?|years?|days?|mmHg)(?!\w))")
_FREQUENCY = [("once daily", "twice daily"), ("twice daily", "once daily"),
              ("once weekly", "once daily"), ("once a day", "three times a day")]
_NEGATION = [("have not been established", "have been established"),
             ("has not been established", "has been established"),
             ("is not recommended", "is recommended"), ("is not indicated", "is indicated"),
             ("is contraindicated in", "is safe for"), ("should not", "should"),
             ("Do not use", "You can use")]
_POPULATION = [("in adults", "in adults and children"), ("in adult patients", "in patients of any age")]


def _swap(sentence: str, pairs: list[tuple[str, str]]) -> str | None:
    for old, new in pairs:
        if old in sentence:
            return sentence.replace(old, new, 1)
    return None


def _change_amount(sentence: str) -> str | None:
    match = _AMOUNT.search(sentence)
    if not match:
        return None
    old = float(match.group(1))
    # Stay believable: a percentage above 100 would give the error away.
    new = old / 2 if "%" in sentence[match.end() : match.end() + 2] and old > 40 else old * 2
    if new == old:
        return None
    return sentence[: match.start()] + f"{new:g}" + sentence[match.end() :]


def plant_errors(sentence: str, section: Section) -> dict[str, str]:
    planted = {
        "amount": _change_amount(sentence),
        "frequency": _swap(sentence, _FREQUENCY),
        "negation": _swap(sentence, _NEGATION),
        # Outside the indications, "in adults" may just describe who was in a trial.
        "population": _swap(sentence, _POPULATION) if section is Section.INDICATIONS else None,
    }
    return {kind: text for kind, text in planted.items() if text and text != sentence}


def build_benchmark(store: Store, limit: int = 200, seed: int = 7) -> list[dict]:
    """Return {drug, claim, true, kind} rows. Both halves of a pair stay together."""
    groups = []
    for info in store.drugs():
        drug = store.find_drug(info["name"])
        for section in Section:
            for sentence in dict.fromkeys(sentences(store.section_text(drug["id"], section))):
                if not 6 <= len(sentence.split()) <= 45:
                    continue
                planted = plant_errors(sentence, section)
                if planted:
                    rows = [{"drug": drug["name"], "claim": sentence, "true": True, "kind": "true"}]
                    rows += [{"drug": drug["name"], "claim": text, "true": False, "kind": kind}
                             for kind, text in planted.items()]
                    groups.append(rows)
    random.Random(seed).shuffle(groups)
    chosen: list[dict] = []
    for rows in groups:
        if len(chosen) + len(rows) > limit:
            break
        chosen.extend(rows)
    return chosen
