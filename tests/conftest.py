"""Shared pytest fixtures for isolated sandbox testing."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import pytest
from docx import Document
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

import fs_tools


@pytest.fixture()
def isolated_sandbox(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Tuple[Path, Path, Path]:
    """
    Redirects fs_tools PROJECT_ROOT, READ_ROOTS, and WRITE_ROOTS to temporary
    directories under tmp_path so unit tests never pollute project output/ or resumes/.
    """
    resumes_dir = tmp_path / "resumes"
    output_dir = tmp_path / "output"
    resumes_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(fs_tools, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(fs_tools, "READ_ROOTS", (resumes_dir, output_dir))
    monkeypatch.setattr(fs_tools, "WRITE_ROOTS", (output_dir,))
    return tmp_path, resumes_dir, output_dir


def make_pdf(path: Path, pages: list[str]) -> Path:
    """Helper to generate a single- or multi-page PDF inside tmp_path."""
    c = canvas.Canvas(str(path), pagesize=letter)
    for idx, text in enumerate(pages):
        if idx > 0:
            c.showPage()
        y = 750
        for line in text.splitlines():
            c.drawString(50, y, line)
            y -= 15
    c.save()
    return path


def make_docx(
    path: Path,
    paragraphs: list[str],
    header_text: str = "",
    footer_text: str = "",
    merged_table_banner: str = "",
    table_rows: list[tuple[str, str]] | None = None,
) -> Path:
    """Helper to generate a DOCX with optional header, footer, and merged-cell tables."""
    doc = Document()
    if header_text:
        doc.sections[0].header.paragraphs[0].text = header_text
    if footer_text:
        doc.sections[0].footer.paragraphs[0].text = footer_text

    for p in paragraphs:
        doc.add_paragraph(p)

    if merged_table_banner or table_rows:
        table = doc.add_table(rows=0, cols=2)
        if merged_table_banner:
            cells = table.add_row().cells
            cells[0].merge(cells[1])
            cells[0].text = merged_table_banner
        for left, right in table_rows or []:
            cells = table.add_row().cells
            cells[0].text = left
            cells[1].text = right

    doc.save(str(path))
    return path
