"""
fs_tools.py - Core File System Tools Module (Part A)
Author: Gaurang Agarwal
----------------------------------------------------
Provides four sandboxed, structured file-system tools for document intelligence:
1. read_file(filepath: str, max_chars: Optional[int] = 12000) -> dict
2. list_files(directory: str = "resumes", extension: Optional[str] = None) -> list
3. write_file(filepath: str, content: str, overwrite: bool = False) -> dict
4. search_in_file(filepath: str, keyword: str, context_radius: int = 60, max_matches: int = 15) -> dict

Design & Security Guarantees:
- Separate Read (`resumes/`, `output/`) and Write (`output/`) sandboxes.
- Symlink-escape and `..` path traversal prevention anchored to PROJECT_ROOT.
- Strategy-based extraction for PDF (empty/encrypted detection), DOCX (paragraphs,
  deduplicated merged table cells, headers, footers), and TXT (UTF-8/BOM/CP1252/Latin-1).
- Windows-safe atomic writes via same-directory temporary file + `os.replace()`.
- Literal keyword escaping (`re.escape`) + cross-line whitespace matching preserving
  accurate original line numbers and bounded snippet payloads.
"""

from __future__ import annotations

import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None

try:
    from docx import Document
    from docx.table import Table
    from docx.text.paragraph import Paragraph
except ImportError:
    Document = None
    Table = None
    Paragraph = None

# ============================================================================
# 1. WORKSPACE CONFIGURATION & SECURITY POLICY
# ============================================================================

PROJECT_ROOT = Path(__file__).resolve().parent
READ_ROOTS: Tuple[Path, ...] = (PROJECT_ROOT / "resumes", PROJECT_ROOT / "output")
WRITE_ROOTS: Tuple[Path, ...] = (PROJECT_ROOT / "output",)

ALLOWED_RESUME_EXTENSIONS = {".pdf", ".docx", ".txt"}
ALLOWED_OUTPUT_EXTENSIONS = {".txt", ".md", ".json", ".csv"}
ALLOWED_READ_EXTENSIONS = ALLOWED_RESUME_EXTENSIONS | ALLOWED_OUTPUT_EXTENSIONS | {".log"}
ALLOWED_WRITE_EXTENSIONS = ALLOWED_OUTPUT_EXTENSIONS
MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB safety cap
DEFAULT_MAX_CHARS = 12000
DEFAULT_CONTEXT_RADIUS = 60
DEFAULT_MAX_MATCHES = 15
IGNORED_FILENAMES = {".DS_Store", "Thumbs.db", "desktop.ini"}


class ExtractionError(Exception):
    """Raised when document parsing fails with a structured error code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _format_utc_iso(timestamp: float) -> str:
    """Formats a UNIX timestamp as UTC ISO-8601."""
    return datetime.fromtimestamp(timestamp, tz=timezone.utc).isoformat()


def _to_rel_posix(path: Path) -> str:
    """Converts a path to a clean POSIX relative path (forward slashes) when inside PROJECT_ROOT."""
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _has_symlink_component(path: Path, stop_at: Path) -> bool:
    """Checks whether the target path or any ancestor up to stop_at is a symlink."""
    current = path
    resolved_stop = stop_at.resolve()
    while True:
        if current.is_symlink():
            return True
        if current == stop_at or current.resolve() == resolved_stop or current.parent == current:
            break
        current = current.parent
    return False


def _resolve_safe_path(target_path: str | Path, allowed_roots: Iterable[Path]) -> Path:
    """
    Resolves a path relative to PROJECT_ROOT and enforces containment inside allowed_roots.
    Blocks `..` traversals, outside absolute paths, and symlink escapes.
    """
    if not isinstance(target_path, (str, Path)) or not str(target_path).strip():
        raise ValueError("File path cannot be empty.")

    raw_path = Path(str(target_path).strip())
    candidate = raw_path if raw_path.is_absolute() else (PROJECT_ROOT / raw_path)
    resolved = candidate.resolve()

    for root in allowed_roots:
        resolved_root = root.resolve()
        if resolved.is_relative_to(resolved_root):
            # Also reject symlinks inside the sandbox pointing elsewhere or any symlink chain
            if _has_symlink_component(candidate, root) or resolved != candidate.absolute() and candidate.is_symlink():
                raise PermissionError(
                    f"Access denied: Symbolic links are not permitted for '{target_path}'."
                )
            return resolved

    allowed_names = ", ".join(_to_rel_posix(r) for r in allowed_roots)
    raise PermissionError(
        f"Access denied: Path '{target_path}' resolves outside allowed directories ({allowed_names})."
    )


def _error_payload(
    filepath: str,
    error_code: str,
    message: str,
    **extra: Any,
) -> Dict[str, Any]:
    """Builds a consistent structured error dictionary."""
    path_obj = Path(str(filepath)) if filepath else Path("")
    payload: Dict[str, Any] = {
        "success": False,
        "filepath": str(filepath),
        "filename": path_obj.name,
        "extension": path_obj.suffix.lower(),
        "error_code": error_code,
        "error": message,
    }
    payload.update(extra)
    return payload


# ============================================================================
# 2. EXTRACTION STRATEGIES (TXT, PDF, DOCX)
# ============================================================================

def _extract_txt(path: Path) -> Tuple[str, Dict[str, Any], List[str]]:
    """Extracts plain text using strict UTF-8/BOM first, then CP1252 and Latin-1 fallbacks."""
    try:
        raw_bytes = path.read_bytes()
    except PermissionError as perm_err:
        raise ExtractionError(
            "ACCESS_DENIED", f"Permission denied reading text file '{path.name}': {perm_err}"
        ) from perm_err
    except OSError as txt_err:
        raise ExtractionError(
            "FILE_READ_ERROR", f"Failed to read text file '{path.name}': {txt_err}"
        ) from txt_err

    warnings: List[str] = []

    if raw_bytes:
        # Reject binary payloads disguised as .txt before permissive 8-bit fallback decoding
        control_bytes = sum(1 for b in raw_bytes if b < 32 and b not in (9, 10, 12, 13))
        if b"\x00" in raw_bytes or (control_bytes / len(raw_bytes)) > 0.05:
            raise ExtractionError(
                "EXTRACTION_FAILED",
                f"File '{path.name}' appears to contain binary data and cannot be read as text.",
            )

    if raw_bytes.startswith(b"\xef\xbb\xbf"):
        encoding_order = ("utf-8-sig", "utf-8", "cp1252", "latin-1")
    else:
        encoding_order = ("utf-8", "cp1252", "latin-1")

    for enc in encoding_order:
        try:
            text = raw_bytes.decode(enc).replace("\r\n", "\n").replace("\r", "\n")
            if enc in ("cp1252", "latin-1"):
                warnings.append(f"encoding_fallback:{enc}")
            status = "empty" if not text.strip() else "success"
            if status == "empty":
                warnings.append("empty_document")
            return text, {"encoding": enc, "extraction_status": status}, warnings
        except UnicodeDecodeError:
            continue

    raise ExtractionError("EXTRACTION_FAILED", f"Unable to decode text file '{path.name}'.")


def _extract_pdf(path: Path) -> Tuple[str, Dict[str, Any], List[str]]:
    """Extracts text page-by-page from PDF documents with empty/encrypted diagnostics."""
    if PdfReader is None:
        raise ExtractionError("MISSING_DEPENDENCY", "pypdf library is not installed. Run 'pip install pypdf'.")

    try:
        reader = PdfReader(str(path))
        if reader.is_encrypted:
            try:
                decrypt_ok = reader.decrypt("")
                if not decrypt_ok:
                    raise ExtractionError("ENCRYPTED_PDF", f"PDF '{path.name}' is encrypted and cannot be read.")
            except ExtractionError:
                raise
            except Exception as enc_err:
                raise ExtractionError("ENCRYPTED_PDF", f"PDF '{path.name}' is encrypted: {enc_err}") from enc_err

        page_count = len(reader.pages)
        pages_text: List[str] = []
        empty_pages = 0

        for page in reader.pages:
            page_content = (page.extract_text() or "").replace("\r\n", "\n").replace("\r", "\n").strip()
            if not page_content:
                empty_pages += 1
            pages_text.append(page_content)

        extracted_text = "\n\n".join(p for p in pages_text if p).strip()
        warnings: List[str] = []

        if page_count == 0 or not extracted_text:
            extraction_status = "empty"
            warnings.extend(["no_extractable_text", "possible_scanned_or_blank_pdf"])
        elif empty_pages > 0:
            extraction_status = "partial"
            warnings.append("partial_page_extraction")
        else:
            extraction_status = "success"

        return (
            extracted_text,
            {
                "page_count": page_count,
                "extraction_status": extraction_status,
            },
            warnings,
        )
    except ExtractionError:
        raise
    except Exception as pdf_err:
        raise ExtractionError("EXTRACTION_FAILED", f"Failed to extract PDF '{path.name}': {pdf_err}") from pdf_err


def _extract_docx_tables(tables: Iterable[Any]) -> List[str]:
    """Extracts rows from python-docx tables while deduplicating merged cells via _tc."""
    lines: List[str] = []
    for table in tables:
        for row in table.rows:
            seen_cells: set[int] = set()
            row_values: List[str] = []
            for cell in row.cells:
                tc_id = id(cell._tc)
                if tc_id in seen_cells:
                    continue
                seen_cells.add(tc_id)
                cell_text = " ".join(cell.text.split())
                if cell_text:
                    row_values.append(cell_text)
            if row_values:
                lines.append(" | ".join(row_values))
    return lines


def _collect_docx_header_footer(
    parts: Iterable[Any], seen_blocks: set[str], blocks: List[str]
) -> None:
    """Extracts unique non-empty paragraphs and tables from DOCX header/footer parts."""
    for part in parts:
        if part is None:
            continue
        lines = [p.text.strip() for p in getattr(part, "paragraphs", ()) if p.text.strip()]
        lines.extend(_extract_docx_tables(getattr(part, "tables", ())))
        block_text = "\n".join(lines).strip()
        if block_text and block_text not in seen_blocks:
            seen_blocks.add(block_text)
            blocks.append(block_text)


def _extract_docx(path: Path) -> Tuple[str, Dict[str, Any], List[str]]:
    """
    Extracts DOCX headers (default, first-page, even-page), body blocks in original
    paragraph/table order with merged-cell deduplication, and footers.
    """
    if Document is None:
        raise ExtractionError("MISSING_DEPENDENCY", "python-docx library is not installed. Run 'pip install python-docx'.")

    try:
        doc = Document(str(path))
        blocks: List[str] = []
        seen_header_footer: set[str] = set()

        for section in doc.sections:
            _collect_docx_header_footer(
                (
                    getattr(section, "header", None),
                    getattr(section, "first_page_header", None),
                    getattr(section, "even_page_header", None),
                ),
                seen_header_footer,
                blocks,
            )

        body = getattr(getattr(doc, "element", None), "body", None)
        if body is not None and Paragraph is not None and Table is not None:
            for child in body.iterchildren():
                if child.tag.endswith("}p"):
                    text = Paragraph(child, doc).text.strip()
                    if text:
                        blocks.append(text)
                elif child.tag.endswith("}tbl"):
                    blocks.extend(_extract_docx_tables([Table(child, doc)]))
        else:
            blocks.extend(p.text.strip() for p in doc.paragraphs if p.text.strip())
            blocks.extend(_extract_docx_tables(doc.tables))

        for section in doc.sections:
            _collect_docx_header_footer(
                (
                    getattr(section, "footer", None),
                    getattr(section, "first_page_footer", None),
                    getattr(section, "even_page_footer", None),
                ),
                seen_header_footer,
                blocks,
            )

        extracted_text = "\n".join(blocks).strip()
        warnings: List[str] = []
        status = "success" if extracted_text else "empty"
        if status == "empty":
            warnings.append("no_extractable_text")

        return extracted_text, {"extraction_status": status}, warnings
    except ExtractionError:
        raise
    except Exception as docx_err:
        raise ExtractionError("EXTRACTION_FAILED", f"Failed to extract DOCX '{path.name}': {docx_err}") from docx_err


_EXTRACTORS: Dict[str, Callable[[Path], Tuple[str, Dict[str, Any], List[str]]]] = {
    ".txt": _extract_txt,
    ".md": _extract_txt,
    ".json": _extract_txt,
    ".csv": _extract_txt,
    ".log": _extract_txt,
    ".pdf": _extract_pdf,
    ".docx": _extract_docx,
}


# ============================================================================
# 3. CORE FILE SYSTEM TOOLS (PART A)
# ============================================================================

def read_file(filepath: str, max_chars: Optional[int] = DEFAULT_MAX_CHARS) -> Dict[str, Any]:
    """
    Read a supported document (.pdf, .docx, .txt, etc.) inside the read sandbox
    and return extracted text, lean metadata, and warnings/errors.
    """
    if max_chars is not None and (
        isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars <= 0
    ):
        return _error_payload(
            filepath,
            "INVALID_ARGUMENT",
            "max_chars must be a positive integer or None.",
            content="",
            metadata={},
            warnings=[],
        )

    try:
        target = _resolve_safe_path(filepath, READ_ROOTS)
    except ValueError as val_err:
        return _error_payload(filepath, "INVALID_PATH", str(val_err), content="", metadata={}, warnings=[])
    except PermissionError as perm_err:
        return _error_payload(filepath, "ACCESS_DENIED", str(perm_err), content="", metadata={}, warnings=[])

    try:
        exists = target.exists()
        if not exists:
            return _error_payload(
                filepath,
                "FILE_NOT_FOUND",
                f"File not found: '{filepath}'",
                content="",
                metadata={},
                warnings=[],
            )

        if not target.is_file():
            return _error_payload(
                filepath,
                "INVALID_PATH",
                f"Target path is a directory, not a file: '{filepath}'",
                content="",
                metadata={},
                warnings=[],
            )
    except PermissionError as perm_err:
        return _error_payload(filepath, "ACCESS_DENIED", str(perm_err), content="", metadata={}, warnings=[])
    except OSError as os_err:
        return _error_payload(
            filepath, "FILE_READ_ERROR", f"Failed to inspect file: {os_err}", content="", metadata={}, warnings=[]
        )

    ext = target.suffix.lower()
    in_output_root = any(target.is_relative_to(root.resolve()) for root in WRITE_ROOTS)
    allowed_exts = ALLOWED_READ_EXTENSIONS if in_output_root else ALLOWED_RESUME_EXTENSIONS
    if ext not in allowed_exts or ext not in _EXTRACTORS:
        supported = ", ".join(sorted(allowed_exts))
        return _error_payload(
            filepath,
            "UNSUPPORTED_FILE_TYPE",
            f"Unsupported file extension '{ext or '(none)'}'. Supported here: {supported}",
            content="",
            metadata={},
            warnings=[],
        )

    try:
        stat = target.stat()
    except PermissionError as perm_err:
        return _error_payload(filepath, "ACCESS_DENIED", str(perm_err), content="", metadata={}, warnings=[])
    except OSError as os_err:
        return _error_payload(
            filepath, "FILE_READ_ERROR", f"Failed to stat file: {os_err}", content="", metadata={}, warnings=[]
        )
    if stat.st_size > MAX_FILE_SIZE_BYTES:
        return _error_payload(
            filepath,
            "FILE_TOO_LARGE",
            f"File '{target.name}' ({stat.st_size} bytes) exceeds max allowed size ({MAX_FILE_SIZE_BYTES} bytes).",
            content="",
            metadata={"name": target.name, "size": stat.st_size},
            warnings=[],
        )

    try:
        extracted_text, extra_meta, warnings = _EXTRACTORS[ext](target)
    except ExtractionError as ext_err:
        return _error_payload(
            filepath,
            ext_err.code,
            ext_err.message,
            content="",
            metadata={"name": target.name, "size": stat.st_size},
            warnings=[],
        )

    full_char_count = len(extracted_text)
    word_count = len(extracted_text.split())
    truncated = False

    if max_chars is not None and full_char_count > max_chars:
        extracted_text = (
            extracted_text[:max_chars]
            + f"\n[... Truncated at {max_chars} of {full_char_count} chars ...]"
        )
        truncated = True
        warnings.append("content_truncated")

    metadata: Dict[str, Any] = {
        "name": target.name,
        "size": stat.st_size,
        "modified_date": _format_utc_iso(stat.st_mtime),
        "word_count": word_count,
        "character_count": full_char_count,
        "truncated": truncated,
        **extra_meta,
    }

    return {
        "success": True,
        "filepath": _to_rel_posix(target),
        "filename": target.name,
        "extension": ext,
        "content": extracted_text,
        "metadata": metadata,
        "warnings": warnings,
        "error": None,
        "error_code": None,
    }


def list_files(directory: str = "resumes", extension: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    List regular files inside an allowed directory, optionally filtered by extension.

    Raises:
        FileNotFoundError: If directory does not exist.
        NotADirectoryError: If path is not a directory.
        PermissionError: If directory escapes the read sandbox.
    """
    target_dir = _resolve_safe_path(directory, READ_ROOTS)

    if not target_dir.exists():
        raise FileNotFoundError(f"Directory not found: '{directory}'")
    if not target_dir.is_dir():
        raise NotADirectoryError(f"Path is not a directory: '{directory}'")

    filter_ext: Optional[str] = None
    if extension is not None:
        if not isinstance(extension, str):
            raise ValueError("extension must be a string or None.")
        if extension.strip():
            filter_ext = extension.strip().lower()
            if not filter_ext.startswith("."):
                filter_ext = f".{filter_ext}"

    results: List[Dict[str, Any]] = []
    for item in sorted(target_dir.iterdir(), key=lambda p: p.name.lower()):
        if item.is_symlink() or not item.is_file():
            continue
        if item.name.startswith(".") or item.name.startswith("~$") or item.name in IGNORED_FILENAMES:
            continue

        item_ext = item.suffix.lower()
        if filter_ext and item_ext != filter_ext:
            continue

        stat = item.stat()
        results.append(
            {
                "name": item.name,
                "path": _to_rel_posix(item),
                "extension": item_ext,
                "size": stat.st_size,
                "modified_date": _format_utc_iso(stat.st_mtime),
            }
        )

    return results


def write_file(filepath: str, content: str, overwrite: bool = False) -> Dict[str, Any]:
    """
    Atomically write UTF-8 text content to a safe file inside the `output/` sandbox.
    Protects existing files unless `overwrite=True` and creates missing folders inside `output/`.
    """
    if not isinstance(overwrite, bool):
        return _error_payload(
            filepath,
            "INVALID_ARGUMENT",
            "overwrite must be a boolean.",
            bytes_written=0,
            created=False,
            overwritten=False,
        )
    if not isinstance(content, str):
        return _error_payload(
            filepath,
            "INVALID_ARGUMENT",
            "Content must be a string.",
            bytes_written=0,
            created=False,
            overwritten=False,
        )

    try:
        target = _resolve_safe_path(filepath, WRITE_ROOTS)
    except ValueError as val_err:
        return _error_payload(
            filepath, "INVALID_PATH", str(val_err), bytes_written=0, created=False, overwritten=False
        )
    except PermissionError as perm_err:
        return _error_payload(
            filepath, "ACCESS_DENIED", str(perm_err), bytes_written=0, created=False, overwritten=False
        )

    ext = target.suffix.lower()
    if ext not in ALLOWED_WRITE_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_WRITE_EXTENSIONS))
        return _error_payload(
            filepath,
            "UNSUPPORTED_FILE_TYPE",
            f"Write blocked for extension '{ext or '(none)'}'. Allowed output extensions: {allowed}.",
            bytes_written=0,
            created=False,
            overwritten=False,
        )

    if target.exists() and target.is_dir():
        return _error_payload(
            filepath,
            "INVALID_PATH",
            f"Target path is an existing directory: '{filepath}'",
            bytes_written=0,
            created=False,
            overwritten=False,
        )

    existed = target.exists()
    if existed and not overwrite:
        return _error_payload(
            filepath,
            "OVERWRITE_DENIED",
            f"File '{_to_rel_posix(target)}' already exists and overwrite is disabled.",
            bytes_written=0,
            created=False,
            overwritten=False,
        )

    tmp_path: Optional[Path] = None
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=target.parent,
            delete=False,
            suffix=".tmp",
        ) as tmp_file:
            tmp_file.write(content)
            tmp_file.flush()
            tmp_path = Path(tmp_file.name)

        if not overwrite and target.exists():
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            return _error_payload(
                filepath,
                "OVERWRITE_DENIED",
                f"File '{_to_rel_posix(target)}' already exists and overwrite is disabled.",
                bytes_written=0,
                created=False,
                overwritten=False,
            )

        os.replace(tmp_path, target)
    except Exception as write_err:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        return _error_payload(
            filepath,
            "FILE_WRITE_ERROR",
            f"Failed to write file: {write_err}",
            bytes_written=0,
            created=False,
            overwritten=False,
        )

    bytes_written = len(content.encode("utf-8"))
    return {
        "success": True,
        "filepath": _to_rel_posix(target),
        "bytes_written": bytes_written,
        "created": not existed,
        "overwritten": existed,
        "error": None,
        "error_code": None,
    }


def search_in_file(
    filepath: str,
    keyword: str,
    context_radius: int = DEFAULT_CONTEXT_RADIUS,
    max_matches: int = DEFAULT_MAX_MATCHES,
) -> Dict[str, Any]:
    """
    Search for a keyword/phrase case-insensitively in a document.
    Safely escapes regex metacharacters (e.g., C++, .NET), matches multi-word phrases
    across PDF line breaks while preserving exact original line numbers, and caps
    returned snippets for minimal LLM token usage.
    """
    if isinstance(context_radius, bool) or not isinstance(context_radius, int) or context_radius < 0:
        return _error_payload(
            filepath,
            "INVALID_ARGUMENT",
            "context_radius must be a non-negative integer.",
            keyword=keyword,
            match_count=0,
            matches_truncated=False,
            matches=[],
        )

    if isinstance(max_matches, bool) or not isinstance(max_matches, int) or max_matches <= 0:
        return _error_payload(
            filepath,
            "INVALID_ARGUMENT",
            "max_matches must be a positive integer.",
            keyword=keyword,
            match_count=0,
            matches_truncated=False,
            matches=[],
        )

    if not isinstance(keyword, str) or not keyword.strip():
        return _error_payload(
            filepath,
            "EMPTY_KEYWORD",
            "Search keyword cannot be empty.",
            keyword=keyword,
            match_count=0,
            matches_truncated=False,
            matches=[],
        )

    file_result = read_file(filepath, max_chars=None)
    if not file_result.get("success"):
        return _error_payload(
            filepath,
            file_result.get("error_code") or "FILE_READ_ERROR",
            file_result.get("error", "Unable to read file for searching."),
            keyword=keyword,
            match_count=0,
            matches_truncated=False,
            matches=[],
        )

    content = file_result.get("content", "")
    parts = [re.escape(part) for part in keyword.strip().split()]
    pattern = re.compile(r"\s+".join(parts), re.IGNORECASE)

    total_matches = 0
    matches: List[Dict[str, Any]] = []

    for match in pattern.finditer(content):
        total_matches += 1
        if len(matches) < max_matches:
            line_number = content[: match.start()].count("\n") + 1
            start_pos = max(0, match.start() - context_radius)
            end_pos = min(len(content), match.end() + context_radius)

            prefix = "..." if start_pos > 0 else ""
            suffix = "..." if end_pos < len(content) else ""

            before = " ".join(content[start_pos : match.start()].split())
            matched_text = " ".join(match.group(0).split())
            after = " ".join(content[match.end() : end_pos].split())

            before_sep = " " if before and not before.endswith("(") else ""
            after_sep = " " if after and not after.startswith((",", ".", ")", ":", ";")) else ""
            snippet = f"{prefix}{before}{before_sep}[{matched_text}]{after_sep}{after}{suffix}".strip()

            matches.append(
                {
                    "match_index": total_matches,
                    "line_number": line_number,
                    "snippet": snippet,
                }
            )

    return {
        "success": True,
        "filepath": file_result["filepath"],
        "keyword": keyword,
        "match_count": total_matches,
        "matches_truncated": total_matches > max_matches,
        "matches": matches,
        "error": None,
        "error_code": None,
    }
