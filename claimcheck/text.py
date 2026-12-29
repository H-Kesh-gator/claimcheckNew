"""Small text helpers: sentences, tokens, chunks and quote matching."""

import re

STOPWORDS = set(
    "a an the of in on at to for and or with by from as is are was were be been it its this that "
    "these those you your can may will has have had do does than then their they who which when "
    "if into about our we us".split()
)
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(•\[])")
_WORD = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
_FANCY = str.maketrans({"\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"',
                        "\u2013": "-", "\u2014": "-", "\u00a0": " "})


def sentences(text: str) -> list[str]:
    parts: list[str] = []
    for line in text.splitlines():
        parts.extend(s.strip() for s in _SENTENCE_END.split(line.strip()) if s.strip())
    return parts


def stem(word: str) -> str:
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[: -len(suffix)]
    return word


def words(text: str) -> list[str]:
    return _WORD.findall(text.translate(_FANCY).lower().replace(",", ""))


def terms(text: str) -> set[str]:
    return {stem(w) for w in words(text) if w not in STOPWORDS}


def normalize(text: str) -> str:
    return " ".join(text.translate(_FANCY).lower().split())


def contains_quote(source: str, quote: str) -> bool:
    """True if the quote appears word for word, ignoring case and spacing."""
    cleaned = normalize(quote).strip(" .\"'")
    return len(cleaned) >= 12 and cleaned in normalize(source)


def chunk(text: str, max_words: int = 90, overlap: int = 1) -> list[str]:
    """Group whole sentences into chunks that share `overlap` sentences.

    Splitting mid-sentence can separate "not" from "recommended", so a sentence
    is only cut when it is longer than a whole chunk by itself.
    """
    units: list[str] = []
    for sentence in sentences(text):
        tokens = sentence.split()
        units.extend(
            " ".join(tokens[i : i + max_words]) for i in range(0, len(tokens), max_words)
        )
    chunks: list[str] = []
    current: list[str] = []
    for unit in units:
        if current and sum(len(u.split()) for u in current) + len(unit.split()) > max_words:
            chunks.append(" ".join(current))
            current = current[-overlap:] if overlap else []
            if sum(len(u.split()) for u in current) + len(unit.split()) > max_words:
                current = []
        current.append(unit)
    if current:
        chunks.append(" ".join(current))
    return chunks


def locate(text: str, part: str) -> tuple[int, int] | None:
    """Character span of `part` in `text`, ignoring case and line breaks."""
    pieces = [re.escape(p) for p in part.split()]
    match = re.search(r"\s+".join(pieces), text, re.IGNORECASE) if pieces else None
    return match.span() if match else None


def overlaps(a_start: int | None, a_end: int | None, b_start: int | None, b_end: int | None) -> bool:
    if None in (a_start, a_end, b_start, b_end):
        return False
    return a_start < b_end and b_start < a_end
