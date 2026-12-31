"""Normalisation, sentence segmentation, citation handling and chunking."""

from integrity.chunker import build_chunks
from integrity.extractors.base import ParagraphCounter, classify_short_line, lines_to_blocks
from integrity.models import Block, SentenceKind
from integrity.normalize import normalize_text, remove_headers_footers
from integrity.segmentation import blocks_to_sentences, count_words, is_citation, split_sentences


def test_normalize_repairs_ligatures_hyphenation_and_controls():
    text = normalize_text("The ﬁle is compet-\nitive  here­.\x7f “Quote”")
    assert text == 'The file is competitive here. "Quote"'


def test_header_footer_removal_masks_page_numbers():
    pages = [
        ["ACME CASE | TEAM X", "Body text one.", "Page 1 of 3"],
        ["ACME CASE | TEAM X", "Body text two.", "Page 2 of 3"],
        ["ACME CASE | TEAM X", "Body text three.", "3"],
    ]
    cleaned, removed = remove_headers_footers(pages)
    assert cleaned == [["Body text one."], ["Body text two."], ["Body text three."]]
    assert removed == 6


def test_single_page_keeps_content_lines():
    cleaned, removed = remove_headers_footers([["Title line", "Only page body."]])
    assert cleaned == [["Title line", "Only page body."]] and removed == 0


def test_sentence_splitter_protects_abbreviations_initials_and_decimals():
    text = ("Kestrel Foods Ltd. grew 4.2% in Q3. Prices rose, e.g. edible oil. M. E. Porter (1980) disagrees! "
            "Did the U.S. market matter? Yes.")
    assert split_sentences(text) == [
        "Kestrel Foods Ltd. grew 4.2% in Q3.",
        "Prices rose, e.g. edible oil.",
        "M. E. Porter (1980) disagrees!",
        "Did the U.S. market matter?",
        "Yes.",
    ]


def test_citation_detection_is_conservative():
    assert is_citation("Porter, M. E. (1980). Competitive Strategy. New York: Free Press.")
    assert is_citation("Kestrel Foods Ltd. (2026). Case Competition Data Pack, Round 1.")
    long_prose = ("Sales peaked in the festive season of last year and then dropped sharply across all of the "
                  "regions we studied in detail and in every channel we looked at (2025). After that it fell.")
    assert not is_citation(long_prose)


def test_a_link_does_not_hide_a_short_paragraph():
    assert is_citation("Gross margin. Wikipedia. Retrieved from https://en.wikipedia.org/wiki/Gross_margin")
    assert is_citation("https://example.org/report.pdf")
    assert not is_citation("Procurement cost drives most of the margin decline in every region that we studied, and "
                           "hedging would limit it (see https://example.org).")


def test_reference_section_sentences_are_citations_not_evidence():
    blocks = [
        Block("Our analysis shows that procurement drives the margin decline in every region.", SentenceKind.TEXT),
        Block("References", SentenceKind.HEADING),
        Block("Kotler, P., & Keller, K. L. (2016). Marketing Management. Pearson.", SentenceKind.TEXT),
    ]
    sentences = blocks_to_sentences(blocks, 0, 6)
    assert [s.kind for s in sentences] == [SentenceKind.TEXT, SentenceKind.HEADING, SentenceKind.CITATION]
    assert [s.eligible for s in sentences] == [True, False, False]


def test_reference_heading_with_colon_and_entries_without_full_stop():
    """"References:" is not classified as a heading, and a short entry with no
    final full stop is; neither may let a shared bibliography count as copying."""
    blocks = [
        Block("Our analysis shows that procurement drives the margin decline in every region.", SentenceKind.TEXT),
        Block("References:", SentenceKind.TEXT),
        Block("Porter M E, Competitive Strategy, Free Press, New York, 1980", SentenceKind.HEADING),
        Block("Kotler P, Keller K L. Marketing Management, 15th edition, Pearson Education, New Delhi, 2016.",
              SentenceKind.TEXT),
        Block("Appendix", SentenceKind.HEADING),
        Block("The appendix lists the store audit results for each of the four pilot regions.", SentenceKind.TEXT),
    ]
    sentences = blocks_to_sentences(blocks, 0, 6)
    assert [s.kind for s in sentences] == [
        SentenceKind.TEXT, SentenceKind.HEADING, SentenceKind.CITATION, SentenceKind.CITATION,
        SentenceKind.HEADING, SentenceKind.TEXT,
    ]
    assert [s.eligible for s in sentences] == [True, False, False, False, False, True]


def test_long_prose_after_references_is_assessed_not_a_citation():
    """Prose placed after a reference list (no heading in between) ends the
    section, also when it is split into short paragraphs; a long entry that
    begins like one is still a citation."""
    prose = ("Kestrel should sign forward contracts for edible oil covering half of its annual requirement, "
             "and it should pilot contract farming for potatoes with two farmer producer organisations so that "
             "the board can track gross margin by product family and trade spend as a share of revenue. ") * 3
    long_entry = "Kotler, P., " + "Keller, K. L., " * 25 + "(2016). Marketing Management. Pearson."
    assert count_words(long_entry) > 60
    blocks = [
        Block("References", SentenceKind.HEADING),
        Block("Porter, M. E. (1980). Competitive Strategy. Free Press.", SentenceKind.TEXT),
        Block(long_entry, SentenceKind.TEXT),
        Block(prose, SentenceKind.TEXT),
    ]
    sentences = blocks_to_sentences(blocks, 0, 6)
    assert [s.kind for s in sentences] == [
        SentenceKind.HEADING, SentenceKind.CITATION, SentenceKind.CITATION,
        SentenceKind.TEXT, SentenceKind.TEXT, SentenceKind.TEXT,
    ]
    assert all(s.eligible for s in sentences[3:])

    short = prose.split(". ")[0] + "."      # one short paragraph of the same prose
    assert count_words(short) <= 60
    sentences = blocks_to_sentences(blocks[:2] + [Block(short, SentenceKind.TEXT)], 0, 6)
    assert [s.kind for s in sentences] == [SentenceKind.HEADING, SentenceKind.CITATION, SentenceKind.TEXT]


def test_an_entry_without_a_year_does_not_end_the_reference_list():
    blocks = [Block("References", SentenceKind.HEADING)] + [Block(t, SentenceKind.TEXT) for t in (
        "Tata Motors annual report and investor presentation, company website.",
        "Barney J, Firm resources and sustained competitive advantage, Journal of Management, 1991.",
        "Porter M E, Competitive strategy: techniques for analyzing industries, Free Press, 1980.",
    )]
    sentences = blocks_to_sentences(blocks, 0, 6)
    assert [s.kind for s in sentences[2:]] == [SentenceKind.CITATION, SentenceKind.CITATION]


def test_short_sentences_are_not_evidence():
    sentences = blocks_to_sentences([Block("Thank you. This longer sentence certainly counts as evidence here.")], 0, 6)
    assert [s.eligible for s in sentences] == [False, True]


def test_full_width_line_with_few_hyphenated_words_is_not_a_heading():
    lines = [
        "Prices of edible oil and potatoes rose sharply, modern-trade retailers asked",
        "demanded deeper discounts, and two venture-funded direct-to-consumer brands",
        "entered its core categories over the past three years of the review.",
        "Next heading",
    ]
    blocks = lines_to_blocks(lines, 1, ParagraphCounter())
    assert blocks[0].kind == SentenceKind.TEXT and "venture-funded" in blocks[0].text
    assert blocks[-1].kind == SentenceKind.HEADING and blocks[-1].text == "Next heading"


def test_table_rows_are_classified_as_table():
    assert classify_short_line("2024 458 33% 111") == SentenceKind.TABLE
    assert classify_short_line("Financial impact") == SentenceKind.HEADING
    assert classify_short_line("This is a sentence.") is None


def test_chunker_respects_budget_overlap_and_order():
    text = " ".join(f"Sentence number {i} has exactly seven words." for i in range(12))
    sentences = blocks_to_sentences([Block(text, page=1)], 0, 6)
    chunks = build_chunks(sentences, 0, lambda texts: [count_words(t) for t in texts], 21, 1)
    assert all(c.n_tokens <= 21 for c in chunks)
    for previous, current in zip(chunks, chunks[1:]):
        assert previous.sentence_ids[-1] == current.sentence_ids[0]  # one-sentence overlap
    covered = {i for c in chunks for i in c.sentence_ids}
    assert covered == {s.index for s in sentences}


def test_chunker_skips_boilerplate_sentences():
    sentences = blocks_to_sentences([Block("Shared template sentence that appears everywhere in the corpus. "
                                           "Original analysis sentence written by this team only.")], 0, 6)
    sentences[0].boilerplate = True
    chunks = build_chunks(sentences, 0, lambda texts: [count_words(t) for t in texts], 200, 1)
    assert len(chunks) == 1 and chunks[0].sentence_ids == [1]


def test_hyphenation_is_repaired_when_extracted_lines_have_trailing_spaces():
    # pypdf often leaves a space before the line break: "compet- \nitive".
    assert normalize_text("a compet- \n itive market") == "a competitive market"


def test_sentence_running_over_a_page_break_is_rejoined():
    from integrity.extractors.pdf_extractor import join_page_continuations

    blocks = [
        Block("Kestrel should renegotiate its trade terms because the listing fees and", page=1, paragraph=1),
        Block("promotional funding now absorb four points of margin. The board agreed.", page=2, paragraph=2),
        Block("Next steps", SentenceKind.HEADING, page=2, paragraph=3),
    ]
    joined = join_page_continuations(blocks)
    assert [b.text for b in joined] == [
        "Kestrel should renegotiate its trade terms because the listing fees and "
        "promotional funding now absorb four points of margin.",
        "The board agreed.",
        "Next steps",
    ]
    assert [b.page for b in joined] == [1, 2, 2]  # the sentence is located where it starts
    # A finished sentence or a capitalised new paragraph is left alone.
    untouched = [Block("A complete sentence ends here.", page=1), Block("another paragraph starts.", page=2),
                 Block("No terminal punctuation", page=2), Block("Capitalised next page.", page=3)]
    assert [b.text for b in join_page_continuations(untouched)] == [b.text for b in untouched]


def test_ai_detector_skips_non_latin_text_without_loading_models(config):
    from integrity.ai_detect import AIDetector, latin_letter_share
    from integrity.models import Document

    hindi = "केस्ट्रेल फूड्स को अपने व्यापार की शर्तों पर फिर से बातचीत करनी चाहिए क्योंकि लागत बढ़ रही है। " * 12
    assert latin_letter_share(hindi) == 0.0 and latin_letter_share("Café déjà vu, naïve façade.") == 1.0
    document = Document(doc_id="hi.docx", path="", file_type="docx")
    document.sentences = blocks_to_sentences([Block(hindi)], 0, 6)
    detector = AIDetector(config)
    result = detector.assess(document)
    assert result["status"] == "UNSUPPORTED_LANGUAGE" and result["probability"] is None
    assert detector._lm is None and detector._clf is None  # English-only models never ran
