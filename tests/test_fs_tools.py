"""
tests/test_fs_tools.py - Isolated Unit & Security Tests for fs_tools.py (Part A)
---------------------------------------------------------------------------------
Covers document extraction (PDF/DOCX/TXT), metadata, directory listing, atomic writes,
literal & cross-line searching, symlink/path-traversal sandboxing, and ground-truth dataset checks.
"""

from __future__ import annotations

import io
import os
import struct
import zlib

import pytest
from docx import Document
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

import dummy_data_generator
import fs_tools
from tests.conftest import make_docx, make_pdf


# ============================================================================
# 1. SAMPLE DATASET GROUND-TRUTH VALIDATION (READ-ONLY)
# ============================================================================

def test_sample_dataset_matches_ground_truth_manifest():
    files = fs_tools.list_files("resumes")
    names = [f["name"] for f in files]
    assert sorted(names) == sorted(dummy_data_generator.GROUND_TRUTH_MANIFEST.keys())

    for fname, expected in dummy_data_generator.GROUND_TRUTH_MANIFEST.items():
        res = fs_tools.read_file(f"resumes/{fname}")
        assert res["success"] is True
        assert res["extension"] == expected["format"]
        if "expected_pages" in expected:
            assert res["metadata"]["page_count"] == expected["expected_pages"]
        for skill in expected["expected_skills"]:
            assert skill.lower() in res["content"].lower()

        py_search = fs_tools.search_in_file(f"resumes/{fname}", "Python")
        assert (py_search["match_count"] > 0) is expected["expected_python_match"]
        for kw, expected_count in expected.get("expected_search_counts", {}).items():
            kw_search = fs_tools.search_in_file(f"resumes/{fname}", kw)
            assert kw_search["success"] is True
            assert kw_search["match_count"] == expected_count


# ============================================================================
# 2. READ_FILE TESTS (ISOLATED SANDBOX)
# ============================================================================

def test_read_file_multipage_pdf(isolated_sandbox):
    _, resumes_dir, _ = isolated_sandbox
    pdf_path = make_pdf(resumes_dir / "multi.pdf", ["Page One Python", "Page Two Cloud"])

    res = fs_tools.read_file(str(pdf_path))
    assert res["success"] is True
    assert res["extension"] == ".pdf"
    assert res["metadata"]["page_count"] == 2
    assert res["metadata"]["extraction_status"] == "success"
    assert "Page One Python" in res["content"]
    assert "Page Two Cloud" in res["content"]
    assert res["warnings"] == []


def test_read_file_empty_pdf_warns(isolated_sandbox):
    _, resumes_dir, _ = isolated_sandbox
    empty_pdf = make_pdf(resumes_dir / "blank.pdf", [""])

    res = fs_tools.read_file(str(empty_pdf))
    assert res["success"] is True
    assert res["metadata"]["extraction_status"] == "empty"
    assert "no_extractable_text" in res["warnings"]


def test_read_file_corrupted_pdf(isolated_sandbox):
    _, resumes_dir, _ = isolated_sandbox
    bad_pdf = resumes_dir / "corrupt.pdf"
    bad_pdf.write_bytes(b"NOT A VALID PDF FILE")

    res = fs_tools.read_file("resumes/corrupt.pdf")
    assert res["success"] is False
    assert res["error_code"] == "EXTRACTION_FAILED"


def test_read_file_docx_tables_merged_cells_header_footer(isolated_sandbox):
    _, resumes_dir, _ = isolated_sandbox
    make_docx(
        resumes_dir / "complex.docx",
        paragraphs=["Alice Candidate"],
        header_text="HEADER_CONTACT_TOKEN",
        footer_text="FOOTER_CONFIDENTIAL_TOKEN",
        merged_table_banner="UNIQUE_MERGED_BANNER",
        table_rows=[("Skills", "Python, FastAPI")],
    )

    res = fs_tools.read_file("resumes/complex.docx")
    assert res["success"] is True
    content = res["content"]
    assert "Alice Candidate" in content
    assert "HEADER_CONTACT_TOKEN" in content
    assert "FOOTER_CONFIDENTIAL_TOKEN" in content
    assert "Skills | Python, FastAPI" in content
    # Merged cell spanning 2 columns must only appear once, not duplicated
    assert content.count("UNIQUE_MERGED_BANNER") == 1


def test_read_file_txt_encodings_and_fallback(isolated_sandbox):
    _, resumes_dir, _ = isolated_sandbox
    utf8_bom = resumes_dir / "bom.txt"
    utf8_bom.write_bytes(b"\xef\xbb\xbfResume UTF8 BOM")
    res_bom = fs_tools.read_file("resumes/bom.txt")
    assert res_bom["success"] is True
    assert res_bom["metadata"]["encoding"] == "utf-8-sig"
    assert res_bom["content"] == "Resume UTF8 BOM"

    cp1252_file = resumes_dir / "win1252.txt"
    cp1252_file.write_bytes("Smart quote \x93Python\x94".encode("latin-1"))
    res_cp = fs_tools.read_file("resumes/win1252.txt")
    assert res_cp["success"] is True
    assert any(w.startswith("encoding_fallback:") for w in res_cp["warnings"])


def test_read_file_not_found_and_unsupported_and_oversized(isolated_sandbox, monkeypatch):
    _, resumes_dir, _ = isolated_sandbox
    missing = fs_tools.read_file("resumes/does_not_exist.pdf")
    assert missing["success"] is False
    assert missing["error_code"] == "FILE_NOT_FOUND"

    bad_ext = resumes_dir / "binary.exe"
    bad_ext.write_bytes(b"MZ")
    unsupported = fs_tools.read_file("resumes/binary.exe")
    assert unsupported["success"] is False
    assert unsupported["error_code"] == "UNSUPPORTED_FILE_TYPE"

    big_txt = resumes_dir / "huge.txt"
    big_txt.write_text("A" * 200, encoding="utf-8")
    monkeypatch.setattr(fs_tools, "MAX_FILE_SIZE_BYTES", 50)
    too_big = fs_tools.read_file("resumes/huge.txt")
    assert too_big["success"] is False
    assert too_big["error_code"] == "FILE_TOO_LARGE"


def test_read_file_truncation_and_posix_paths(isolated_sandbox):
    _, resumes_dir, _ = isolated_sandbox
    txt = resumes_dir / "long.txt"
    txt.write_text("word " * 100, encoding="utf-8")

    res = fs_tools.read_file("resumes/long.txt", max_chars=40)
    assert res["success"] is True
    assert res["filepath"] == "resumes/long.txt"
    assert res["metadata"]["truncated"] is True
    assert "content_truncated" in res["warnings"]


# ============================================================================
# 3. LIST_FILES TESTS
# ============================================================================

def test_list_files_filtering_sorting_and_temp_exclusion(isolated_sandbox):
    _, resumes_dir, _ = isolated_sandbox
    (resumes_dir / "b_resume.txt").write_text("B", encoding="utf-8")
    (resumes_dir / "a_resume.PDF").write_text("A", encoding="utf-8")
    (resumes_dir / "~$lock.docx").write_text("lock", encoding="utf-8")
    (resumes_dir / ".DS_Store").write_text("junk", encoding="utf-8")
    (resumes_dir / "nested_dir").mkdir()

    all_files = fs_tools.list_files("resumes")
    assert [f["name"] for f in all_files] == ["a_resume.PDF", "b_resume.txt"]
    for item in all_files:
        assert set(item.keys()) == {"name", "path", "extension", "size", "modified_date"}
        assert "\\" not in item["path"]

    pdfs = fs_tools.list_files("resumes", extension="pdf")
    assert [f["name"] for f in pdfs] == ["a_resume.PDF"]


def test_list_files_missing_directory_raises(isolated_sandbox):
    with pytest.raises(FileNotFoundError):
        fs_tools.list_files("resumes/missing_subdir")


# ============================================================================
# 4. WRITE_FILE & SANDBOX SECURITY TESTS
# ============================================================================

def test_write_file_atomic_nested_and_overwrite_policy(isolated_sandbox):
    tmp_path, _, _ = isolated_sandbox
    target = "output/reports/summary.txt"

    first = fs_tools.write_file(target, "First line — UTF8 ✓")
    assert first["success"] is True
    assert first["created"] is True
    assert first["overwritten"] is False
    assert first["bytes_written"] == len("First line — UTF8 ✓".encode("utf-8"))
    assert (tmp_path / target).read_text(encoding="utf-8") == "First line — UTF8 ✓"

    # Default overwrite=False protects existing files unless explicitly enabled
    default_blocked = fs_tools.write_file(target, "Second")
    assert default_blocked["success"] is False
    assert default_blocked["error_code"] == "OVERWRITE_DENIED"
    assert (tmp_path / target).read_text(encoding="utf-8") == "First line — UTF8 ✓"

    blocked_overwrite = fs_tools.write_file(target, "Second", overwrite=False)
    assert blocked_overwrite["success"] is False
    assert blocked_overwrite["error_code"] == "OVERWRITE_DENIED"
    assert (tmp_path / target).read_text(encoding="utf-8") == "First line — UTF8 ✓"

    allowed_overwrite = fs_tools.write_file(target, "Second", overwrite=True)
    assert allowed_overwrite["success"] is True
    assert allowed_overwrite["created"] is False
    assert allowed_overwrite["overwritten"] is True

    invalid_flag = fs_tools.write_file(target, "Third", overwrite="yes")  # type: ignore[arg-type]
    assert invalid_flag["success"] is False
    assert invalid_flag["error_code"] == "INVALID_ARGUMENT"


def test_write_file_atomic_failure_preserves_existing(isolated_sandbox, monkeypatch):
    tmp_path, _, output_dir = isolated_sandbox
    target = output_dir / "safe.txt"
    target.write_text("ORIGINAL_CONTENT", encoding="utf-8")

    def boom(src, dst):
        raise OSError("Simulated disk failure")

    monkeypatch.setattr(os, "replace", boom)
    res = fs_tools.write_file("output/safe.txt", "NEW_CORRUPT_CONTENT", overwrite=True)
    assert res["success"] is False
    assert res["error_code"] == "FILE_WRITE_ERROR"
    assert target.read_text(encoding="utf-8") == "ORIGINAL_CONTENT"
    assert list(output_dir.glob("*.tmp")) == []


def test_sandbox_blocks_traversal_source_read_and_unsafe_writes(isolated_sandbox):
    tmp_path, _, _ = isolated_sandbox
    (tmp_path / ".env").write_text("OPENAI_API_KEY=secret", encoding="utf-8")
    (tmp_path / "fs_tools.py").write_text("# code", encoding="utf-8")

    assert fs_tools.read_file(".env")["error_code"] == "ACCESS_DENIED"
    assert fs_tools.read_file("../.env")["error_code"] == "ACCESS_DENIED"
    assert fs_tools.read_file("fs_tools.py")["error_code"] == "ACCESS_DENIED"

    assert fs_tools.write_file("resumes/hijack.txt", "bad")["error_code"] == "ACCESS_DENIED"
    assert fs_tools.write_file("output/malware.py", "print(1)")["error_code"] == "UNSUPPORTED_FILE_TYPE"

    with pytest.raises(PermissionError):
        fs_tools.list_files(".")


def test_symlink_outside_sandbox_is_blocked(isolated_sandbox, monkeypatch):
    tmp_path, resumes_dir, _ = isolated_sandbox
    outside_secret = tmp_path / "outside_secret.txt"
    outside_secret.write_text("TOP_SECRET", encoding="utf-8")

    # Simulate symlink component detection portably even when Windows blocks os.symlink
    monkeypatch.setattr(fs_tools, "_has_symlink_component", lambda p, stop: p.name == "evil_link.txt")
    fake_link = resumes_dir / "evil_link.txt"
    fake_link.write_text("placeholder", encoding="utf-8")

    res = fs_tools.read_file("resumes/evil_link.txt")
    assert res["success"] is False
    assert res["error_code"] == "ACCESS_DENIED"


def test_read_encrypted_pdf_handled_gracefully(isolated_sandbox, monkeypatch):
    _, resumes_dir, _ = isolated_sandbox
    enc_pdf = resumes_dir / "locked.pdf"
    enc_pdf.write_bytes(b"%PDF-1.4")

    class _LockedReader:
        is_encrypted = True
        pages = []

        def __init__(self, _path):
            pass

        def decrypt(self, _pwd):
            return 0

    monkeypatch.setattr(fs_tools, "PdfReader", _LockedReader)
    res = fs_tools.read_file("resumes/locked.pdf")
    assert res["success"] is False
    assert res["error_code"] == "ENCRYPTED_PDF"


def test_list_files_not_a_directory_and_write_invalid_inputs(isolated_sandbox):
    _, resumes_dir, output_dir = isolated_sandbox
    (resumes_dir / "file.txt").write_text("hi", encoding="utf-8")
    with pytest.raises(NotADirectoryError):
        fs_tools.list_files("resumes/file.txt")

    (output_dir / "folder").mkdir()
    assert fs_tools.write_file("output/folder", "x")["error_code"] == "UNSUPPORTED_FILE_TYPE"
    assert fs_tools.write_file("output/bad.txt", 123)["error_code"] == "INVALID_ARGUMENT"  # type: ignore[arg-type]
    assert fs_tools.read_file("")["error_code"] == "INVALID_PATH"


# ============================================================================
# 5. SEARCH_IN_FILE TESTS
# ============================================================================

def test_search_literal_special_chars_multiline_and_bounds(isolated_sandbox):
    _, resumes_dir, _ = isolated_sandbox
    doc = resumes_dir / "wrapped.txt"
    doc.write_text(
        "Line 1: Senior Python\n"
        "experience engineer.\n"
        "Line 3: Built C++ and .NET modules; Python Python Python.\n"
        + ("Python " * 25),
        encoding="utf-8",
    )

    # Multi-word phrase across PDF/TXT line break preserves line 1
    phrase_res = fs_tools.search_in_file("resumes/wrapped.txt", "Python experience")
    assert phrase_res["success"] is True
    assert phrase_res["match_count"] == 1
    assert phrase_res["matches"][0]["line_number"] == 1

    # Literal escaping for C++ and .NET
    cpp_res = fs_tools.search_in_file("resumes/wrapped.txt", "C++")
    dotnet_res = fs_tools.search_in_file("resumes/wrapped.txt", ".NET")
    assert cpp_res["match_count"] == 1
    assert dotnet_res["match_count"] == 1

    # Accurate total match_count + snippet truncation cap
    bounded = fs_tools.search_in_file("resumes/wrapped.txt", "Python", max_matches=5)
    assert bounded["match_count"] >= 29
    assert len(bounded["matches"]) == 5
    assert bounded["matches_truncated"] is True


def test_search_empty_keyword_returns_validation_error(isolated_sandbox):
    _, resumes_dir, _ = isolated_sandbox
    (resumes_dir / "a.txt").write_text("hello", encoding="utf-8")
    res = fs_tools.search_in_file("resumes/a.txt", "   ")
    assert res["success"] is False
    assert res["error_code"] == "EMPTY_KEYWORD"


def test_read_and_search_reject_zero_and_negative_limits(isolated_sandbox):
    _, resumes_dir, _ = isolated_sandbox
    (resumes_dir / "a.txt").write_text("Python " * 10, encoding="utf-8")

    assert fs_tools.read_file("resumes/a.txt", max_chars=0)["error_code"] == "INVALID_ARGUMENT"
    assert fs_tools.read_file("resumes/a.txt", max_chars=-5)["error_code"] == "INVALID_ARGUMENT"
    assert fs_tools.search_in_file("resumes/a.txt", "Python", max_matches=0)["error_code"] == "INVALID_ARGUMENT"
    assert fs_tools.search_in_file("resumes/a.txt", "Python", max_matches=-1)["error_code"] == "INVALID_ARGUMENT"
    assert fs_tools.search_in_file("resumes/a.txt", "Python", context_radius=-1)["error_code"] == "INVALID_ARGUMENT"

    zero_ctx = fs_tools.search_in_file("resumes/a.txt", "Python", context_radius=0, max_matches=2)
    assert zero_ctx["success"] is True
    assert zero_ctx["match_count"] == 10
    assert len(zero_ctx["matches"]) == 2
    assert zero_ctx["matches_truncated"] is True


def test_read_file_image_only_pdf_warns_without_ocr(isolated_sandbox):
    _, resumes_dir, _ = isolated_sandbox

    def _png_chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
        + _png_chunk(b"IDAT", zlib.compress(b"\x00\xff\x00\x00"))
        + _png_chunk(b"IEND", b"")
    )

    img_pdf = resumes_dir / "scanned_image.pdf"
    c = canvas.Canvas(str(img_pdf))
    c.drawImage(ImageReader(io.BytesIO(png_bytes)), 100, 500, width=120, height=120)
    c.save()

    res = fs_tools.read_file("resumes/scanned_image.pdf")
    assert res["success"] is True
    assert res["metadata"]["page_count"] == 1
    assert res["metadata"]["extraction_status"] == "empty"
    assert "possible_scanned_or_blank_pdf" in res["warnings"]


def test_read_file_docx_preserves_order_and_first_even_headers_footers(isolated_sandbox):
    _, resumes_dir, _ = isolated_sandbox
    doc = Document()
    doc.settings.odd_and_even_pages_header_footer = True
    section = doc.sections[0]
    section.different_first_page_header_footer = True
    section.first_page_header.paragraphs[0].text = "FIRST_PAGE_HDR"
    section.first_page_footer.paragraphs[0].text = "FIRST_PAGE_FTR"
    section.even_page_header.paragraphs[0].text = "EVEN_PAGE_HDR"
    section.even_page_footer.paragraphs[0].text = "EVEN_PAGE_FTR"
    section.header.paragraphs[0].text = "DEFAULT_HDR"
    section.footer.paragraphs[0].text = "DEFAULT_FTR"

    doc.add_paragraph("PARA_ONE")
    tbl1 = doc.add_table(rows=1, cols=2)
    tbl1.rows[0].cells[0].text = "TBL_ONE_K"
    tbl1.rows[0].cells[1].text = "TBL_ONE_V"
    doc.add_paragraph("PARA_TWO")
    tbl2 = doc.add_table(rows=1, cols=2)
    tbl2.rows[0].cells[0].text = "TBL_TWO_K"
    tbl2.rows[0].cells[1].text = "TBL_TWO_V"
    doc.save(str(resumes_dir / "ordered.docx"))

    res = fs_tools.read_file("resumes/ordered.docx")
    assert res["success"] is True
    content = res["content"]
    for token in ("FIRST_PAGE_HDR", "FIRST_PAGE_FTR", "EVEN_PAGE_HDR", "EVEN_PAGE_FTR", "DEFAULT_HDR", "DEFAULT_FTR"):
        assert token in content
    assert (
        content.index("PARA_ONE")
        < content.index("TBL_ONE_K | TBL_ONE_V")
        < content.index("PARA_TWO")
        < content.index("TBL_TWO_K | TBL_TWO_V")
    )


def test_partial_processing_with_unsupported_file_in_resumes(isolated_sandbox):
    _, resumes_dir, _ = isolated_sandbox
    (resumes_dir / "valid.txt").write_text("Python Engineer", encoding="utf-8")
    (resumes_dir / "photo.png").write_bytes(b"\x89PNG\r\n\x1a\n")

    listed = fs_tools.list_files("resumes")
    assert [f["name"] for f in listed] == ["photo.png", "valid.txt"]

    ok_res = fs_tools.read_file("resumes/valid.txt")
    bad_res = fs_tools.read_file("resumes/photo.png")
    bad_search = fs_tools.search_in_file("resumes/photo.png", "Python")
    assert ok_res["success"] is True
    assert bad_res["success"] is False and bad_res["error_code"] == "UNSUPPORTED_FILE_TYPE"
    assert bad_search["success"] is False and bad_search["error_code"] == "UNSUPPORTED_FILE_TYPE"


# ============================================================================
# 6. V4 HARDENING & EDGE-CASE REGRESSION TESTS
# ============================================================================

def test_read_file_rejects_binary_disguised_as_txt(isolated_sandbox):
    _, resumes_dir, _ = isolated_sandbox
    nul_txt = resumes_dir / "nul_payload.txt"
    nul_txt.write_bytes(b"PK\x03\x04\x00\x00binary_payload")
    res_nul = fs_tools.read_file("resumes/nul_payload.txt")
    assert res_nul["success"] is False
    assert res_nul["error_code"] == "EXTRACTION_FAILED"

    png_txt = resumes_dir / "fake_png.txt"
    png_txt.write_bytes(b"\x89PNG\r\n\x1a\n")
    res_png = fs_tools.read_file("resumes/fake_png.txt")
    assert res_png["success"] is False
    assert res_png["error_code"] == "EXTRACTION_FAILED"


def test_write_file_rejects_output_traversal_and_overwrite(isolated_sandbox):
    _, resumes_dir, _ = isolated_sandbox
    assert fs_tools.write_file("output/../resumes/evil.txt", "bad")["error_code"] == "ACCESS_DENIED"
    assert fs_tools.write_file("../evil.txt", "bad")["error_code"] == "ACCESS_DENIED"
    assert not (resumes_dir / "evil.txt").exists()


def test_read_file_empty_txt_and_empty_docx(isolated_sandbox):
    _, resumes_dir, _ = isolated_sandbox
    (resumes_dir / "empty.txt").write_text("   \n\t ", encoding="utf-8")
    txt_res = fs_tools.read_file("resumes/empty.txt")
    assert txt_res["success"] is True
    assert txt_res["metadata"]["extraction_status"] == "empty"
    assert "empty_document" in txt_res["warnings"]

    make_docx(resumes_dir / "blank.docx", paragraphs=[""])
    docx_res = fs_tools.read_file("resumes/blank.docx")
    assert docx_res["success"] is True
    assert docx_res["metadata"]["extraction_status"] == "empty"
    assert "no_extractable_text" in docx_res["warnings"]


def test_resumes_vs_output_read_extensions_policy(isolated_sandbox):
    _, resumes_dir, _ = isolated_sandbox
    (resumes_dir / "notes.json").write_text('{"k": "v"}', encoding="utf-8")
    res_bad = fs_tools.read_file("resumes/notes.json")
    assert res_bad["success"] is False
    assert res_bad["error_code"] == "UNSUPPORTED_FILE_TYPE"

    written = fs_tools.write_file("output/report.json", '{"status": "ok"}')
    assert written["success"] is True
    res_ok = fs_tools.read_file("output/report.json")
    assert res_ok["success"] is True
    assert '"status": "ok"' in res_ok["content"]


def test_read_file_handles_os_read_and_permission_errors(isolated_sandbox, monkeypatch):
    from pathlib import Path

    _, resumes_dir, _ = isolated_sandbox
    sample = resumes_dir / "locked.txt"
    sample.write_text("Hello", encoding="utf-8")

    orig_read_bytes = Path.read_bytes

    def _perm_fail(self):
        if self.name == "locked.txt":
            raise PermissionError("File locked by another process")
        return orig_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", _perm_fail)
    perm_res = fs_tools.read_file("resumes/locked.txt")
    assert perm_res["success"] is False
    assert perm_res["error_code"] == "ACCESS_DENIED"

    def _io_fail(self):
        if self.name == "locked.txt":
            raise OSError("Simulated disk I/O error")
        return orig_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", _io_fail)
    io_res = fs_tools.read_file("resumes/locked.txt")
    assert io_res["success"] is False
    assert io_res["error_code"] == "FILE_READ_ERROR"

    orig_stat = Path.stat

    def _stat_perm_fail(self, *args, **kwargs):
        if self.name == "locked.txt":
            raise PermissionError("Stat permission denied")
        return orig_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", _stat_perm_fail)
    stat_perm_res = fs_tools.read_file("resumes/locked.txt")
    assert stat_perm_res["success"] is False
    assert stat_perm_res["error_code"] == "ACCESS_DENIED"

    def _stat_fail(self, *args, **kwargs):
        if self.name == "locked.txt":
            raise OSError("Simulated stat failure")
        return orig_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", _stat_fail)
    stat_res = fs_tools.read_file("resumes/locked.txt")
    assert stat_res["success"] is False
    assert stat_res["error_code"] == "FILE_READ_ERROR"


def test_search_cr_line_numbers_and_list_files_invalid_extension(isolated_sandbox):
    _, resumes_dir, _ = isolated_sandbox
    cr_file = resumes_dir / "mac_cr.txt"
    cr_file.write_bytes(b"Line1\rLine2 Python\rLine3")

    res = fs_tools.search_in_file("resumes/mac_cr.txt", "Python")
    assert res["success"] is True
    assert res["match_count"] == 1
    assert res["matches"][0]["line_number"] == 2

    with pytest.raises(ValueError, match="extension must be a string"):
        fs_tools.list_files("resumes", extension=123)  # type: ignore[arg-type]
