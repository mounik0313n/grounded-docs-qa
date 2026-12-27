import pytest

from grounded_qa.ingest import IngestError, chunk_document, doc_id_for, split_text
from tests.conftest import HANDBOOK, make_docx, make_pdf


def test_markdown_keeps_heading_as_section():
    chunks = chunk_document("handbook.md", HANDBOOK)
    sections = {c.section for c in chunks}
    assert {"Vacation", "Equipment"} <= sections
    vacation = next(c for c in chunks if c.section == "Vacation")
    assert "24 days" in vacation.text
    assert vacation.source == "handbook.md"
    assert vacation.page is None


def test_txt_is_ingested_as_plain_text():
    chunks = chunk_document("notes.txt", b"Line one.\nLine two about refunds.")
    assert len(chunks) == 1
    assert "refunds" in chunks[0].text


def test_txt_falls_back_to_cp1252():
    chunks = chunk_document("legacy.txt", "Caf\xe9 opens at nine.".encode("cp1252"))
    assert "Café" in chunks[0].text


def test_pdf_chunks_carry_page_numbers():
    pdf = make_pdf(["Page one talks about onboarding.", "Page two covers the refund policy."])
    chunks = chunk_document("guide.pdf", pdf)
    pages = {c.page: c.text for c in chunks}
    assert set(pages) == {1, 2}
    assert "refund" in pages[2]


def test_docx_headings_become_sections():
    data = make_docx("Security", ["Passwords must be at least 14 characters.", "Use MFA."])
    chunks = chunk_document("policy.docx", data)
    assert chunks[0].section == "Security"
    assert "14 characters" in chunks[0].text


def test_unsupported_extension_rejected():
    with pytest.raises(IngestError, match="Unsupported"):
        chunk_document("malware.exe", b"MZ...")


def test_empty_document_rejected():
    with pytest.raises(IngestError, match="No extractable text"):
        chunk_document("empty.md", b"   \n\n")


def test_corrupt_pdf_rejected():
    with pytest.raises(IngestError):
        chunk_document("broken.pdf", b"%PDF-1.4 this is not really a pdf")


def test_doc_id_is_content_hash():
    assert doc_id_for(b"abc") == doc_id_for(b"abc")
    assert doc_id_for(b"abc") != doc_id_for(b"abd")


def test_split_text_respects_size_and_overlaps():
    words = [f"word{i}" for i in range(400)]
    text = " ".join(words)
    chunks = split_text(text, chunk_size=200, overlap=50)
    assert len(chunks) > 5
    assert all(len(c) <= 200 for c in chunks)
    # consecutive chunks share words (overlap) and never split a word
    for a, b in zip(chunks, chunks[1:], strict=False):
        assert set(a.split()) & set(b.split())
    joined = set(" ".join(chunks).split())
    assert joined == set(words)


def test_split_text_prefers_sentence_boundaries():
    sentence = "This sentence is about the refund policy and nothing else. "
    chunks = split_text(sentence * 20, chunk_size=300, overlap=40)
    assert all(c.endswith(".") for c in chunks[:-1])


def test_split_text_validates_arguments():
    with pytest.raises(ValueError):
        split_text("abc", chunk_size=100, overlap=100)
