"""Malformed and unusual inputs must be flagged with a clear status, never crash."""

import zipfile

import pytest
from conftest import PARAGRAPH, make_docx, make_pdf, make_video

from integrity.extractors import detect_file_type, extract_document
from integrity.models import Modality, Status


def _extract(path, transcriber):
    return extract_document(path, path.name, transcriber)


def test_valid_pdf_with_pages_and_header_removal(tmp_path, transcriber):
    path = make_pdf(tmp_path / "ok.pdf", [PARAGRAPH, "<pagebreak>", PARAGRAPH], header="CASE 2026 | TEAM Z")
    document = _extract(path, transcriber)
    assert document.status == Status.OK and document.n_pages == 2
    assert {b.page for b in document.blocks} == {1, 2}
    assert not any("CASE 2026" in b.text for b in document.blocks)
    assert document.removed_header_footer_lines >= 2


def test_docx_page_numbers_follow_explicit_breaks(tmp_path, transcriber):
    path = make_docx(tmp_path / "ok.docx", [PARAGRAPH, PARAGRAPH], page_break_after=0)
    document = _extract(path, transcriber)
    assert document.status == Status.OK
    assert [b.page for b in document.blocks] == [1, 2]


def test_zero_byte_file(tmp_path, transcriber):
    path = tmp_path / "empty.pdf"
    path.write_bytes(b"")
    document = _extract(path, transcriber)
    assert document.status == Status.EMPTY_FILE and document.warnings


def test_random_bytes_named_pdf_is_corrupt(tmp_path, transcriber):
    path = tmp_path / "broken.pdf"
    path.write_bytes(b"\x00\x01garbage" * 100)
    assert _extract(path, transcriber).status == Status.CORRUPT_FILE


def test_truncated_pdf_is_corrupt_or_textless(tmp_path, transcriber):
    good = make_pdf(tmp_path / "good.pdf", [PARAGRAPH])
    path = tmp_path / "truncated.pdf"
    path.write_bytes(good.read_bytes()[:300])
    assert _extract(path, transcriber).status in (Status.CORRUPT_FILE, Status.NO_TEXT)


def test_password_protected_pdf(tmp_path, transcriber):
    from pypdf import PdfReader, PdfWriter

    source = make_pdf(tmp_path / "plain.pdf", [PARAGRAPH])
    writer = PdfWriter()
    for page in PdfReader(str(source)).pages:
        writer.add_page(page)
    writer.encrypt(user_password="secret", owner_password="owner", algorithm="RC4-128")
    path = tmp_path / "locked.pdf"
    with open(path, "wb") as handle:
        writer.write(handle)
    assert _extract(path, transcriber).status == Status.PASSWORD_PROTECTED


def test_image_only_pdf_reports_no_text(tmp_path, transcriber):
    from reportlab.pdfgen import canvas

    path = tmp_path / "scan.pdf"
    page = canvas.Canvas(str(path))
    page.rect(100, 100, 300, 300, fill=1)  # graphics only, like a scanned page
    page.save()
    assert _extract(path, transcriber).status == Status.NO_TEXT


def test_partly_scanned_pdf_warns_about_the_pages_without_text(tmp_path, transcriber):
    from reportlab.pdfgen import canvas

    path = tmp_path / "partly.pdf"
    page = canvas.Canvas(str(path))
    page.drawString(72, 700, PARAGRAPH[:90])
    page.showPage()
    for _ in range(2):
        page.rect(100, 100, 300, 300, fill=1)
        page.showPage()
    page.save()
    document = _extract(path, transcriber)
    assert document.status == Status.OK
    assert any("2 of 3 pages" in w for w in document.warnings)


def test_corrupt_docx(tmp_path, transcriber):
    path = tmp_path / "bad.docx"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("hello.txt", "not a word document")
    assert _extract(path, transcriber).status in (Status.CORRUPT_FILE, Status.UNSUPPORTED_TYPE)


def test_pdf_with_wrong_extension_is_read_by_content(tmp_path, transcriber):
    source = make_pdf(tmp_path / "real.pdf", [PARAGRAPH])
    path = tmp_path / "actually_pdf.docx"
    path.write_bytes(source.read_bytes())
    document = _extract(path, transcriber)
    assert document.status == Status.OK and document.file_type == "pdf"
    assert any("does not match" in w for w in document.warnings)


def test_unsupported_and_plain_text_files(tmp_path, transcriber):
    image = tmp_path / "photo.png"
    image.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 64)
    assert _extract(image, transcriber).status == Status.UNSUPPORTED_TYPE
    text = tmp_path / "notes.txt"
    text.write_text(PARAGRAPH, encoding="utf-8")
    assert _extract(text, transcriber).status == Status.OK


def test_magic_byte_detection(tmp_path):
    pdf = make_pdf(tmp_path / "a.pdf", [PARAGRAPH])
    docx_path = make_docx(tmp_path / "a.docx", [PARAGRAPH])
    assert detect_file_type(pdf) == "pdf"
    assert detect_file_type(docx_path) == "docx"


def test_video_without_audio_track(tmp_path, transcriber):
    path = make_video(tmp_path / "mute.mp4", audio="none")
    document = _extract(path, transcriber)
    assert document.status == Status.NO_AUDIO_TRACK
    assert document.modality == Modality.SPEECH


@pytest.mark.slow
def test_video_with_silent_audio_track_does_not_hallucinate(tmp_path, transcriber):
    """Whisper is known to invent "Thank you." on silence; VAD must stop that."""
    path = make_video(tmp_path / "silent.mp4", seconds=4.0, audio="silent")
    document = _extract(path, transcriber)
    assert document.status == Status.NO_SPEECH
    assert not document.blocks


def test_truncated_docx_is_corrupt_not_unsupported(tmp_path, transcriber):
    """An interrupted upload leaves a ZIP without a readable word/document.xml."""
    good = make_docx(tmp_path / "good.docx", [PARAGRAPH] * 20)
    path = tmp_path / "truncated.docx"
    path.write_bytes(good.read_bytes()[: good.stat().st_size // 2])
    document = _extract(path, transcriber)
    assert document.status == Status.CORRUPT_FILE
    assert "docx" in document.warnings[-1]


def test_utf16_text_file_with_bom_is_read(tmp_path, transcriber):
    path = tmp_path / "notepad_unicode.txt"
    path.write_bytes(PARAGRAPH.encode("utf-16"))  # Windows Notepad "Unicode"
    document = _extract(path, transcriber)
    assert document.status == Status.OK
    assert document.blocks[0].text.startswith("Kestrel should sign forward contracts")


def test_docx_containing_an_uncompressed_pdf_is_still_a_docx(tmp_path):
    """The lenient '%PDF-' search must not override the ZIP signature at offset 0."""
    source = make_docx(tmp_path / "source.docx", [PARAGRAPH])
    path = tmp_path / "with_attachment.docx"
    with zipfile.ZipFile(source) as original, zipfile.ZipFile(path, "w") as rebuilt:
        rebuilt.writestr(zipfile.ZipInfo("embedded/appendix.pdf"), b"%PDF-1.4 stored without compression")
        for item in original.infolist():
            rebuilt.writestr(item, original.read(item.filename))
    assert b"%PDF-" in path.read_bytes()[:1024]
    assert detect_file_type(path) == "docx"


def _tracked(runs, tag):
    """Wrap python-docx runs in <w:ins> or <w:del>, as Word does with Track Changes on."""
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    for run in [r._r for r in runs]:
        wrapper = OxmlElement(tag)
        wrapper.set(qn("w:id"), "1")
        wrapper.set(qn("w:author"), "a")
        run.addprevious(wrapper)
        wrapper.append(run)
        if tag == "w:del":
            for t in run.findall(qn("w:t")):
                t.tag = qn("w:delText")


def test_docx_text_typed_with_track_changes_is_kept_and_deleted_text_is_not(tmp_path, transcriber):
    import docx

    first, second, third = PARAGRAPH.split(". ", 2)
    document = docx.Document()
    document.add_paragraph(first + ".")
    _tracked(document.add_paragraph(second + ".").runs, "w:ins")
    paragraph = document.add_paragraph(third)
    _tracked([paragraph.add_run(" Removed text that the author deleted later.")], "w:del")
    document.save(str(tmp_path / "tracked.docx"))
    blocks = _extract(tmp_path / "tracked.docx", transcriber).blocks
    assert [b.text for b in blocks] == [first + ".", second + ".", third]


def test_docx_content_controls_and_nested_tables_are_read_in_order(tmp_path, transcriber):
    import docx
    from docx.oxml import OxmlElement

    first, second, third = PARAGRAPH.split(". ", 2)
    document = docx.Document()
    document.add_paragraph(first + ".")
    control, content = OxmlElement("w:sdt"), OxmlElement("w:sdtContent")
    control.append(content)
    inside = document.add_paragraph(second + ".")
    inside._p.addprevious(control)
    content.append(inside._p)
    outer = document.add_table(rows=1, cols=1)
    outer.cell(0, 0).add_table(1, 1).cell(0, 0).text = third
    document.save(str(tmp_path / "controls.docx"))
    blocks = _extract(tmp_path / "controls.docx", transcriber).blocks
    assert [b.text for b in blocks] == [first + ".", second + ".", third]


def test_docx_vertically_merged_cell_is_read_once(tmp_path, transcriber):
    import docx

    document = docx.Document()
    table = document.add_table(rows=3, cols=2)
    table.cell(0, 0).merge(table.cell(2, 0)).text = PARAGRAPH
    for row in range(3):
        table.cell(row, 1).text = f"Q{row + 1}"
    document.save(str(tmp_path / "merged.docx"))
    blocks = _extract(tmp_path / "merged.docx", transcriber).blocks
    assert [b.text for b in blocks] == [PARAGRAPH, "Q1", "Q2", "Q3"]
