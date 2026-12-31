"""Turn extracted blocks into located sentences.

Sentences are the unit of *evidence*: matches are reported sentence-by-sentence
so that a reviewer reads one precise quote instead of a 200-token chunk. Each
sentence inherits the block's page/paragraph or start/end timestamps.

A rule-based splitter is used instead of an NLP model so that segmentation is
deterministic, dependency-free and fast. It protects common abbreviations
(e.g., Ltd., Dr.), single-letter initials (M. E. Porter) and decimals (4.2%).
"""

from __future__ import annotations

import re
from typing import Iterable, List

from .models import Block, Sentence, SentenceKind
from .normalize import collapse_whitespace

_ABBREVIATIONS = {
    "e.g", "i.e", "etc", "vs", "mr", "mrs", "ms", "dr", "prof", "inc", "ltd", "co", "corp",
    "no", "nos", "fig", "al", "approx", "est", "dept", "rs", "st", "jr", "sr", "pvt", "govt",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
    "vol", "pp", "ed", "eds", "cf", "u.s", "u.k", "a.m", "p.m",
}
# A sentence boundary candidate: terminal punctuation (+ optional closing
# quote/bracket), whitespace, then something that can start a sentence.
_BOUNDARY = re.compile(r"([.!?][\"')\]]*)\s+(?=[\"'(\[]?[A-Z0-9])")
_WORD = re.compile(r"[A-Za-z0-9]+(?:['\-][A-Za-z0-9]+)*")
_REFERENCE_HEADING = re.compile(
    r"^(references|reference list|bibliography|works cited|sources|citations)\s*:?$", re.I
)
# Bibliography-entry patterns, applied only to SHORT blocks (see is_citation;
# inside a References section see _is_reference_entry):
#   "Porter, M. E. (1980). Competitive Strategy..."   (surname + initials)
#   "Kestrel Foods Ltd. (2026). Case Data Pack..."    (author/org, then "(year).")
#   a block with a DOI, ISBN, URL or "Retrieved from" (outside a References
#   section only if little else is in it, see is_citation).
_CITATION_PATTERNS = [
    re.compile(r"^(\[\d+\]\s*)?[A-Z][\w'\-]+,\s(?:[A-Z]\.\s?)+"),
    re.compile(r"^(\[\d+\]\s*)?[A-Z][^()]{0,100}\(\d{4}[a-z]?\)\.\s+\S"),
    re.compile(r"\bdoi:|\bdoi\.org/|\bISBN\b|https?://|\bRetrieved from\b", re.I),
]
_CITATION_MAX_WORDS = 60
_LINK = re.compile(r"\(?(?:https?://|doi:\s*|(?:www\.|dx\.)?doi\.org/)\S+", re.I)
_LINK_ENTRY_MAX_WORDS = 12  # words next to the link; more than that is prose that cites a page
# A short entry without a final full stop ("Porter M E, Competitive Strategy,
# Free Press, 1980") is classified as a heading; inside a References section a
# "heading" with a comma or a year is such an entry, not the next section.
_ENTRY_LIKE = re.compile(r",|\b(?:1[5-9]|20)\d\d\b")
_YEAR = re.compile(r"\b(?:1[5-9]|20)\d\d[a-z]?\b")


def count_words(text: str) -> int:
    return len(_WORD.findall(text))


def split_sentences(text: str) -> List[str]:
    """Split a paragraph into sentences (see module docstring for the rules)."""
    text = collapse_whitespace(text)
    if not text:
        return []
    sentences, start = [], 0
    for match in _BOUNDARY.finditer(text):
        candidate = text[start:match.end(1)]
        if match.group(1).startswith("."):
            last_token = candidate.split()[-1].rstrip(".!?\"')]").lower().lstrip("(\"'[")
            if (
                last_token in _ABBREVIATIONS
                or re.fullmatch(r"[a-z]", last_token)  # initials: "M. E. Porter"
                or re.fullmatch(r"(?:[a-z]\.)+[a-z]", last_token)  # "u.s", "e.g"
            ):
                continue
        sentences.append(candidate.strip())
        start = match.end()
    tail = text[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences


def is_citation(text: str) -> bool:
    """Heuristic bibliography-entry detector for blocks outside a References
    section. Long blocks are never treated as citations so that ordinary
    prose mentioning "(2025)." or a URL is not silently excluded. A shorter
    block with a link is one only if it holds little besides the link:
    otherwise adding a URL to a copied paragraph would hide it."""
    if count_words(text) > _CITATION_MAX_WORDS:
        return False
    if any(p.search(text) for p in _CITATION_PATTERNS[:2]):
        return True
    if not _CITATION_PATTERNS[2].search(text):
        return False
    return count_words(_LINK.sub(" ", text)) <= _LINK_ENTRY_MAX_WORDS


def _is_reference_entry(text: str) -> bool:
    """Inside a References section a short block is an entry if it has a year
    or looks like one (any citation pattern); a longer one only if it begins
    like one ("Surname, X." or "Author (year)."), so that a long multi-author
    entry still counts. Short prose with neither is text, so splitting pasted
    text into short paragraphs does not hide it."""
    if count_words(text) <= _CITATION_MAX_WORDS:
        return bool(_YEAR.search(text)) or any(p.search(text) for p in _CITATION_PATTERNS)
    return any(p.search(text) for p in _CITATION_PATTERNS[:2])


def blocks_to_sentences(
    blocks: Iterable[Block], doc_index: int, min_sentence_words: int
) -> List[Sentence]:
    """Segment blocks into sentences and decide which are eligible evidence.

    * Blocks under a "References"/"Bibliography" heading, or that look like a
      bibliography entry, become one CITATION sentence each (never evidence).
      A long prose block under that heading ends the section instead.
    * Headings and table rows are kept for context but are not evidence.
    * Prose sentences shorter than ``min_sentence_words`` are not evidence:
      phrases such as "Thank you." match everything and prove nothing.
    """
    sentences: List[Sentence] = []
    in_references = False

    for block in blocks:
        text = collapse_whitespace(block.text)
        if not text:
            continue
        kind = block.kind
        if kind != SentenceKind.TABLE and _REFERENCE_HEADING.match(text):
            # "References:" ends with a colon, so it is not classified as a heading.
            in_references, kind = True, SentenceKind.HEADING
        elif kind == SentenceKind.HEADING and not (in_references and _ENTRY_LIKE.search(text)):
            in_references = False
        elif in_references and _is_reference_entry(text):
            kind = SentenceKind.CITATION
        elif in_references:
            # A block that does not look like an entry is assessed like any
            # other paragraph. Only a long one is prose placed after the list
            # (e.g. pasted text with no heading) and ends the section; a short
            # one may be an entry without a year, with more entries after it.
            in_references = count_words(text) <= _CITATION_MAX_WORDS
        elif is_citation(text):
            kind = SentenceKind.CITATION

        if kind == SentenceKind.TEXT and not block.is_sentence:
            pieces = split_sentences(text)
        else:
            pieces = [text]

        for piece in pieces:
            n_words = count_words(piece)
            sentences.append(
                Sentence(
                    doc_index=doc_index,
                    index=len(sentences),
                    text=piece,
                    n_words=n_words,
                    kind=kind,
                    page=block.page,
                    paragraph=block.paragraph,
                    start=block.start,
                    end=block.end,
                    eligible=kind == SentenceKind.TEXT and n_words >= min_sentence_words,
                )
            )
    return sentences
