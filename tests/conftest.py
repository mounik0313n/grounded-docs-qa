from __future__ import annotations

import io

import pytest
from fastapi.testclient import TestClient

from grounded_qa.api import create_app
from grounded_qa.config import Settings
from grounded_qa.providers import ExtractiveProvider

HANDBOOK = b"""# Acme Handbook

## Vacation

Full-time employees receive 24 days of paid vacation per year. Up to 5 unused days carry over.

## Equipment

Every new hire receives a laptop and a 600 dollar home office stipend.
"""

FAQ = b"""# Widget FAQ

## Pricing

The Pro plan costs 12 dollars per user per month. The Free plan includes 2 GB of storage.
"""


@pytest.fixture
def settings(tmp_path) -> Settings:
    s = Settings()
    s.data_dir = tmp_path / "data"
    s.log_dir = tmp_path / "logs"
    s.provider = "extractive"
    s.max_upload_mb = 0.05  # 50 KB keeps the oversize test fast
    return s


@pytest.fixture
def client(settings) -> TestClient:
    return TestClient(create_app(settings, provider=ExtractiveProvider()))


def make_pdf(pages: list[str]) -> bytes:
    canvas_mod = pytest.importorskip("reportlab.pdfgen.canvas")
    buffer = io.BytesIO()
    pdf = canvas_mod.Canvas(buffer)
    for text in pages:
        y = 800
        for line in text.split("\n"):
            pdf.drawString(72, y, line)
            y -= 16
        pdf.showPage()
    pdf.save()
    return buffer.getvalue()


def make_docx(heading: str, paragraphs: list[str]) -> bytes:
    import docx

    document = docx.Document()
    document.add_heading(heading, level=1)
    for p in paragraphs:
        document.add_paragraph(p)
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()
