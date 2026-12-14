"""PDF text extraction with page numbers and header/footer removal."""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from ..models import Block, SentenceKind, Status
from ..normalize import normalize_text, remove_headers_footers
from ..segmentation import split_sentences
from .base import _SENTENCE_END, ExtractionError, ParagraphCounter, lines_to_blocks


def extract_pdf(path: Path) -> Tuple[List[Block], int, int]:
    """Return (blocks, page_count, removed_header_footer_lines).

    Raises ExtractionError for unreadable, password-protected or text-less PDFs.
    """
    try:
        reader = PdfReader(str(path), strict=False)
    except (PdfReadError, ValueError, OSError) as exc:
        raise ExtractionError(Status.CORRUPT_FILE, f"PDF could not be parsed: {exc}") from exc

    if reader.is_encrypted:
        # Many PDFs are encrypted only with an *owner* password (print/copy
        # restrictions) and open with an empty user password.
        try:
            unlocked = bool(reader.decrypt(""))
        except Exception:  # unsupported cipher or missing crypto backend
            unlocked = False
        if not unlocked:
            raise ExtractionError(Status.PASSWORD_PROTECTED, "PDF is password-protected")

    try:
        pages = [normalize_text(page.extract_text() or "").split("\n") for page in reader.pages]
    except Exception as exc:  # malformed content streams
        raise ExtractionError(Status.CORRUPT_FILE, f"PDF text extraction failed: {exc}") from exc

    if not pages:
        raise ExtractionError(Status.CORRUPT_FILE, "PDF has no pages")

    cleaned, removed = remove_headers_footers(pages)
    counter = ParagraphCounter()
    blocks: List[Block] = []
    for page_number, lines in enumerate(cleaned, start=1):
        blocks.extend(lines_to_blocks(lines, page_number, counter))
    blocks = join_page_continuations(blocks)

    if not any(block.text.strip() for block in blocks):
        raise ExtractionError(
            Status.NO_TEXT,
            "PDF contains no extractable text (likely scanned images; OCR is out of scope)",
        )
    return blocks, len(pages), removed


def join_page_continuations(blocks: List[Block]) -> List[Block]:
    """Re-attach a sentence that runs over a page break.

    Paragraphs are rebuilt page by page, so a sentence that starts at the
    bottom of page N and ends at the top of page N+1 would otherwise become two
    fragments: neither is a real sentence, and the short tail is usually too
    short to count as evidence. When a page's last prose block ends without
    terminal punctuation and the next page starts with a lower-case prose
    block, the first sentence of that block is moved back. The joined sentence
    keeps page N, where it starts; the rest of the paragraph keeps page N+1.
    """
    joined: List[Block] = []
    for block in blocks:
        previous = joined[-1] if joined else None
        if (
            previous is not None
            and previous.page != block.page
            and previous.kind == SentenceKind.TEXT
            and block.kind == SentenceKind.TEXT
            and not _SENTENCE_END.search(previous.text)
            and block.text[:1].islower()
        ):
            pieces = split_sentences(block.text)
            previous.text = f"{previous.text} {pieces[0]}"
            block.text = " ".join(pieces[1:])
            if not block.text:
                continue
        joined.append(block)
    return joined
