"""
tests/test_fs_tools.py - Isolated Unit & Security Tests for fs_tools.py (Part A)
---------------------------------------------------------------------------------
Covers document extraction (PDF/DOCX/TXT), metadata, directory listing, atomic writes,
literal & cross-line searching, symlink/path-traversal sandboxing, and ground-truth dataset checks.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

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

    blocked_overwrite = fs_tools.write_file(target, "Second", overwrite=False)
    assert blocked_overwrite["success"] is False
    assert blocked_overwrite["error_code"] == "OVERWRITE_DENIED"
    assert (tmp_path / target).read_text(encoding="utf-8") == "First line — UTF8 ✓"

    allowed_overwrite = fs_tools.write_file(target, "Second", overwrite=True)
    assert allowed_overwrite["success"] is True
    assert allowed_overwrite["created"] is False
    assert allowed_overwrite["overwritten"] is True


def test_write_file_atomic_failure_preserves_existing(isolated_sandbox, monkeypatch):
    tmp_path, _, output_dir = isolated_sandbox
    target = output_dir / "safe.txt"
    target.write_text("ORIGINAL_CONTENT", encoding="utf-8")

    def boom(src, dst):
        raise OSError("Simulated disk failure")

    monkeypatch.setattr(os, "replace", boom)
    res = fs_tools.write_file("output/safe.txt", "NEW_CORRUPT_CONTENT")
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
