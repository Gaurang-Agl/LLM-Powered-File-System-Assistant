# LLM-Powered File System Assistant

**Author:** Gaurang Agarwal | **Language:** Python 3.10+ (verified on 3.14.6)

[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.14-3776AB?logo=python&logoColor=white)](requirements.txt)
[![Tool Calling](https://img.shields.io/badge/LLM-Function%20Calling-orange.svg)](https://platform.openai.com/docs/guides/function-calling)
[![Security](https://img.shields.io/badge/Sandbox-Read%2FWrite%20Isolated-blue.svg)](fs_tools.py)

A modular, sandboxed Python file-system assistant powered by Large Language Model (LLM) function calling. It discovers local directories, parses multi-format resume documents (`.pdf`, `.docx`, `.txt`), performs case-insensitive literal and cross-line keyword searches with contextual snippets, and atomically writes structured summary reports onto the filesystem.

Designed around clean separation of concerns (`fs_tools.py` for sandboxed I/O and `llm_file_assistant.py` for multi-turn tool orchestration), strict Pydantic argument validation, overwrite-safe writes, minimal token overhead, and deterministic offline verification.

---

## Table of Contents

- [Objectives & Requirement Coverage](#objectives--requirement-coverage)
- [Version Evolution (Version 1.0 → Version 4.0)](#version-evolution-version-10--version-40)
- [System Architecture & Execution Flow](#system-architecture--execution-flow)
- [Security, Sandboxing & Token Optimization](#security-sandboxing--token-optimization)
- [Project Structure](#project-structure)
- [Quickstart & Installation](#quickstart--installation)
- [Usage & CLI Modes](#usage--cli-modes)
- [Core Tools Reference (`fs_tools.py`)](#core-tools-reference-fs_toolspy)
- [Error Codes & Response Contracts](#error-codes--response-contracts)
- [Sample Resume Dataset](#sample-resume-dataset)
- [Automated Testing & Coverage](#automated-testing--coverage)
- [Demo Video Walkthrough (2–3 Minutes)](#demo-video-walkthrough-23-minutes)
- [Engineering Design Decisions & Limitations](#engineering-design-decisions--limitations)

---

## Objectives & Requirement Coverage

- **LLM Function Calling / Tool Use (`llm_file_assistant.py`)**: Standard OpenAI-compatible JSON tool schemas (`tools=[{"type": "function", ...}]`) plus programmatic `to_anthropic_tools()` translation, executing an iterative multi-turn loop with multi-call `tool_call_id` correlation and sequential deterministic tool execution.
- **Structured Tool Interfaces (`fs_tools.py`)**: Predictable dictionary/list contracts with UTC ISO-8601 timestamps, POSIX-normalized paths, positive limit validation, and machine-readable `error_code` diagnostics.
- **Programmatic File I/O & Atomic Safety**: Windows- and POSIX-safe atomic writes via same-directory temporary files and `os.replace()`, automatic directory creation inside `output/`, safe `overwrite=False` default protection, and explicit overwrite tracking (`created` / `overwritten`).
- **Multi-Format Document Parsing**:
  - **PDF (`pypdf`)**: Multi-page extraction with page counts, encrypted PDF detection, and empty/image-only warnings.
  - **DOCX (`python-docx`)**: Preserves original body paragraph/table order via block iteration, deduplicates merged table cells via `_tc`, and extracts default, first-page, and even-page headers/footers.
  - **TXT**: Encoding cascade (`utf-8` / `utf-8-sig` → `cp1252` → `latin-1`) with binary rejection and fallback warnings.
- **Live LLM vs. Offline Deterministic Mock Execution**:
  - **Live Mode**: OpenAI, Google Gemini API, Groq, and local Ollama endpoints share the unified `openai` Chat Completions client (via `base_url`), while Anthropic uses its native Messages API adapter (`to_anthropic_tools()` / `_call_anthropic()`). Live API errors are surfaced visibly and are never silently replaced with mock outputs.
  - **Offline Deterministic Mock (`--mock` or when no API key is configured)**: A deterministic rule-based simulator (`DeterministicMockEngine`) that dynamically runs real `fs_tools` functions, asks for clarification on ambiguous queries rather than guessing keywords/filenames, and prints explicit `[Offline Deterministic Mock]` banners.

### Requirement Coverage Matrix

| Requirement | Implementation | Verification Evidence |
| :--- | :--- | :--- |
| **Part A (60%): `read_file(filepath) -> dict`** | `fs_tools.read_file()` (PDF, DOCX, TXT, metadata, warnings) | `tests/test_fs_tools.py` (multi-page PDF, image-only PDF, DOCX block order & headers/footers, TXT encodings) |
| **Part A (60%): `list_files(directory, extension=None) -> list`** | `fs_tools.list_files()` (extension filter, metadata, temp exclusion) | `tests/test_fs_tools.py` (`test_list_files_*`) |
| **Part A (60%): `write_file(filepath, content) -> dict`** | `fs_tools.write_file()` (`output/` sandbox, atomic replace, `overwrite=False`) | `tests/test_fs_tools.py` (`test_write_file_*`) |
| **Part A (60%): `search_in_file(filepath, keyword) -> dict`** | `fs_tools.search_in_file()` (`re.escape`, wrapped lines, capped snippets) | `tests/test_fs_tools.py` (`test_search_*`, manifest counts) |
| **Part B (40%): LLM Integration & 3 Benchmark Queries** | `llm_file_assistant.py` (`TOOLS_SCHEMA`, `execute_tool_call`, `LLMFileAssistant`) | `tests/test_assistant.py` & `python demo.py --auto` |
| **Deliverables: Dependencies, Sample Data, Docs, Demo** | `requirements.txt`, `resumes/` (8 files), `README.md`, `demo.py`, `demo_script.md` | `GROUND_TRUTH_MANIFEST`, `pytest`, `demo.py --auto` |

---

## Version Evolution (Version 1.0 → Version 4.0)

This repository evolved iteratively across four documented versions, moving from a baseline prototype to a hardened, token-optimized submission:

### Version 1.0 — Initial Baseline Build
- **What was built initially:** Core Part A module (`fs_tools.py`), Part B orchestration (`llm_file_assistant.py`), synthetic dataset generator (`dummy_data_generator.py`), initial `README.md`, `demo_script.md`, and 20 baseline unit tests.
- **Initial limitations identified:** Single `PROJECT_ROOT` path containment permitted reading non-resume workspace files and writing broadly under root; non-atomic writes lacked temporary-file replacement; keyword search ran line-by-line without regex escaping or wrapped-line handling; mock workflows sliced only the first four resumes (`[:4]`) with hardcoded summary fields; and tests wrote directly to `output/`.

### Version 2.0 — Sandboxing, Document Parsing & Multi-Provider Hardening
- **Filesystem & parser upgrades:** Split `READ_ROOTS` (`resumes/`, `output/`) from `WRITE_ROOTS` (`output/`), added `_has_symlink_component()` traversal blocking, `MAX_FILE_SIZE_BYTES = 10 MB`, Windows-safe atomic writes (`NamedTemporaryFile` + `os.replace()`), Strategy extractors for PDF (`page_count`, `ENCRYPTED_PDF`, empty/image-only warnings), DOCX (tables, merged-cell `_tc` deduplication, headers/footers), and TXT (`utf-8-sig`/`utf-8` → `cp1252` → `latin-1`), plus literal `re.escape()` cross-line search preserving 1-based `line_number`.
- **LLM orchestration & testing:** Added lean `TOOLS_SCHEMA`, `to_anthropic_tools()` / `_call_anthropic()`, strict Pydantic (`extra="forbid"`) validation, bounded multi-turn loop (`8` turns / `20` tool calls) with `tool_call_id` correlation, duplicate-call blocking, compact JSON, static `SYSTEM_PROMPT`, REPL compaction, `demo.py`, and isolated `tmp_path` tests (29 tests).

### Version 3.0 — Correctness, Overwrite Protection & Answer-Delivery Upgrades
- **Safety & validation:** Switched `write_file()` to safe `overwrite=False` default (`OVERWRITE_DENIED`), validated `bool` and positive bounds (`max_chars`, `max_matches`, `context_radius`), and added pre-call `TOOL_TIMEOUT` normalization.
- **DOCX & Mock quality:** Switched `_extract_docx()` to `doc.element.body.iterchildren()` preserving exact paragraph/table order alongside default/first-page/even-page headers and footers; removed hardcoded `"Python"` mock defaults in favor of honest clarification; added dynamic candidate identity extraction plus explicit `No matches` and `Skipped/unreadable` reporting; made `reasoning_effort` opt-in; added canonical duplicate-call normalization and `expected_search_counts` in `GROUND_TRUTH_MANIFEST` (40 isolated tests).

### Version 4.0 — Final Submission Hardening, Bug Remediation & Minimum-Token Optimization *(Current Latest)*
- **Minimum AI token usage:** Added `_slim_tool_payload_for_llm()` inside `execute_tool_call()` (strips zero-information `error: null`, `error_code: null`, empty `warnings: []`, and duplicate `filename`/`extension`/`metadata.name` on success, and caps LLM-facing search snippets at `DEFAULT_LLM_MAX_MATCHES = 5` while keeping `match_count` exact), raised `DEFAULT_COMPACT_THRESHOLD_CHARS` from `600` to `1500`, and added concise-output instructions to `SYSTEM_PROMPT`. Across the 8 resumes, LLM-boundary payloads dropped from `10,852 → 9,791` bytes (`read_file`) and `5,916 → 4,999` bytes (`search_in_file`, **48.9% reduction** vs. slimmed full reads).
- **Security & reliability fixes:** Separated `ALLOWED_RESUME_EXTENSIONS` (`.pdf`, `.docx`, `.txt`) from `ALLOWED_OUTPUT_EXTENSIONS` (`.txt`, `.md`, `.json`, `.csv`), added NUL/control-byte binary rejection in `_extract_txt()`, added pre-replace `overwrite` re-check and user-intent `allow_overwrite` gating in `process_query()`, mapped `NotADirectoryError` to `NOT_A_DIRECTORY`, isolated `OPENAI_BASE_URL` to `openai`/`ollama`, guarded `_call_anthropic()` malformed-JSON history replay + raised `max_tokens=2048`, guarded empty `response.choices` and repeated post-budget loops, fixed REPL `EOFError` exit, resolved Mock edge cases (`Python.`, `"without"` false-trigger, singular file reads, `MAX_FILES_PER_REQUEST = 10`, and batch `TOOL_LIMIT_EXCEEDED` reporting), and expanded isolated tests to **52 passing** (**87% total coverage**).

---

## System Architecture & Execution Flow

### High-Level Component Architecture

```mermaid
flowchart TD
    User["User Query (CLI / Interactive REPL / Demo)"] --> Assistant["LLMFileAssistant (llm_file_assistant.py)"]
    Assistant --> Loop["Bounded Iterative Loop<br/>(max_turns=8, max_tool_calls=20)"]
    Loop --> Provider["Provider Adapter<br/>(OpenAI-Compat / Anthropic / Mock)"]
    Provider -->|"tool_calls"| Dispatcher["Registry & Pydantic Dispatcher<br/>(Allowlisted TOOL_DISPATCHER)"]

    subgraph CoreTools ["Part A: Sandboxed File System Tools (fs_tools.py)"]
        Dispatcher --> ListFiles["list_files(directory, extension)"]
        Dispatcher --> SearchFile["search_in_file(filepath, keyword)"]
        Dispatcher --> ReadFile["read_file(filepath)"]
        Dispatcher --> WriteFile["write_file(filepath, content)"]
    end

    CoreTools -->|"Read Sandbox: resumes/, output/"| ReadFS[("resumes/")]
    CoreTools -->|"Write Sandbox: output/ (.txt,.md,.json,.csv)"| WriteFS[("output/")]
    CoreTools -->|"Compact JSON Result"| Loop
    Loop --> Final["Grounded Final Response + Usage Telemetry"]
```

### Multi-Step Tool-Calling Sequence

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant Agent as LLMFileAssistant
    participant Dispatcher as Tool Dispatcher
    participant FS as fs_tools (Sandboxed)

    User->>Agent: "Find resumes mentioning Python experience"
    Agent->>Dispatcher: list_files(directory="resumes")
    Dispatcher->>FS: list_files("resumes")
    FS-->>Dispatcher: 8 sorted file metadata entries
    Dispatcher-->>Agent: Compact JSON list

    Agent->>Dispatcher: Multiple search_in_file(..., keyword="Python") calls in one response
    Dispatcher->>FS: Sequential search_in_file(...) per file
    FS-->>Dispatcher: {match_count, matches_truncated, snippets}
    Dispatcher-->>Agent: Tool results correlated by tool_call_id

    Agent-->>User: Lists 6 matching candidates (L# + snippets) & 2 non-matches
```

### Design Patterns Applied
1. **Strategy Pattern (`fs_tools.py`)**: Format-specific extraction strategies (`_extract_pdf`, `_extract_docx`, `_extract_txt`) sit cleanly behind `read_file()` with zero LLM SDK imports.
2. **Registry / Dispatcher Pattern (`llm_file_assistant.py`)**: An explicit allowlisted mapping (`TOOL_DISPATCHER`) paired with strict Pydantic models (`TOOL_ARG_MODELS`, `extra="forbid"`). Never uses `eval()` or `exec()`.
3. **Adapter Pattern (`llm_file_assistant.py`)**: OpenAI, Google Gemini, Groq, and Ollama share an OpenAI-compatible Chat Completions path via `base_url`, while Anthropic uses `to_anthropic_tools()` / `_call_anthropic()` for native Messages API tool blocks.

---

## Security, Sandboxing & Token Optimization

### Security Boundaries
- **Split Read / Write Sandboxes**: `_resolve_safe_path()` anchors relative paths to `PROJECT_ROOT` and resolves `..` segments and symlinks before checking containment:
  - `read_file`, `list_files`, `search_in_file`: restricted to `resumes/` (`.pdf`, `.docx`, `.txt`) and `output/` (`.txt`, `.md`, `.json`, `.csv`, `.log`). `.env`, `.py` source files, and parent directories are blocked with `ACCESS_DENIED`, and binary payloads disguised as `.txt` are rejected with `EXTRACTION_FAILED`.
  - `write_file`: restricted strictly to `output/` with an explicit extension allowlist (`.txt`, `.md`, `.json`, `.csv`) and safe `overwrite=False` default (`OVERWRITE_DENIED` unless explicitly authorized in the user's request).
- **Symlink Escape Prevention**: Symlink components inside permitted folders are rejected by `_has_symlink_component()` and skipped during `list_files()`.
- **Indirect Prompt Injection Defense**: The static system prompt instructs the model to treat file contents strictly as untrusted data, while Python-level path sandboxing and user-intent `overwrite` gating block unauthorized reads/overwrites even if a model proposes them.
- **Runaway Loop, Limit & File-Size Guards**: Enforces `MAX_FILE_SIZE_BYTES = 10 MB`, positive integer validation on `max_chars` / `max_matches` (rejecting `0` or negative bypasses), `DEFAULT_MAX_TURNS = 8`, `DEFAULT_MAX_TOOL_CALLS = 20`, `MAX_FILES_PER_REQUEST = 10`, and canonical JSON/path normalization for duplicate-call blocking (`DUPLICATE_CALL_BLOCKED`).

### Token-Minimization Design
- **Search-First Policy**: Instructs the model to run `list_files` → `search_in_file` (with concise core keywords such as `"Python"`) before calling `read_file`, avoiding unnecessary full-document payloads (`4,999` bytes vs. `9,791` bytes across all 8 sample resumes after LLM-boundary slimming).
- **LLM-Boundary Payload Slimming & Compact JSON**: Tool results are serialized with `json.dumps(..., separators=(",", ":"))` and `_slim_tool_payload_for_llm()` strips zero-information boilerplate keys (`error: null`, `error_code: null`, `warnings: []`, duplicate `filename`/`extension`) and caps LLM-facing search snippets at `5` (`DEFAULT_LLM_MAX_MATCHES`) while preserving exact `match_count` and full Python return contracts in `fs_tools.py`.
- **Lean Schemas & Static Prefix**: Internal bounds (`max_chars=12000`, `context_radius=60`, `max_matches=15`) remain Python defaults rather than schema properties, and concise `SYSTEM_PROMPT` + `TOOLS_SCHEMA` remain byte-for-byte static across turns to preserve provider prefix caching.
- **Completed-Turn REPL Compaction**: `_compact_prior_read_outputs()` runs only after a query completes, collapsing bulky `read_file` payloads (`>= 1500` chars by default, configurable via `compact_threshold_chars` / `LLM_COMPACT_THRESHOLD_CHARS`) into metadata stubs while retaining `filepath` and `extraction_status`. `/clear` resets history cleanly.

---

## Project Structure

```text
LLM-Powered-File-System-Assistant/
├── fs_tools.py                  # Part A: Sandboxed core tools & document extractors
├── llm_file_assistant.py        # Part B: Tool schemas, Pydantic dispatcher, loop & CLI
├── dummy_data_generator.py      # Generates 8 fictional resumes + GROUND_TRUTH_MANIFEST
├── demo.py                      # Guided interactive & --auto walkthrough runner
├── demo_script.md               # 2:30 video recording script & storyboard
├── requirements.txt             # Tested minimum dependency bounds (verified on Python 3.14.6)
├── pytest.ini                   # Pytest discovery & coverage configuration
├── .env.example                 # Template for optional live LLM provider keys
├── .gitignore                   # Excludes .env, caches, coverage & temp files
├── README.md                    # Project documentation
├── resumes/                     # 8 fictional sample resumes (.pdf, .docx, .txt)
│   ├── resume_alice_smith.docx  # Senior ML Engineer (DOCX w/ header, footer & merged table)
│   ├── resume_bob_williams.txt  # Senior Frontend Developer (TXT, no Python)
│   ├── resume_carol_davis.pdf   # Staff SRE & DevOps Engineer (PDF)
│   ├── resume_david_miller.docx # Full Stack Developer (DOCX)
│   ├── resume_eva_green.pdf     # Lead BI & Data Analyst (PDF, no Python)
│   ├── resume_frank_moore.txt   # Backend Go/Python Engineer (TXT)
│   ├── resume_grace_hopper.docx # Principal Systems Architect (DOCX w/ C++ & .NET)
│   └── resume_john_doe.pdf      # Lead Python & Cloud Architect (2-page PDF)
├── output/                      # Write sandbox for generated summaries & reports
│   └── sample_summary_john_doe.txt
└── tests/                       # Isolated pytest suite
    ├── conftest.py              # tmp_path sandbox fixtures & document helpers
    ├── test_fs_tools.py         # Core tools, edge cases, security & manifest tests
    └── test_assistant.py        # Schemas, call correlation, loop guards & mock tests
```

---

## Quickstart & Installation

### 1. Prerequisites
- Python **3.10+** (verified on Python `3.14.6`)
- `pip` and `git`

### 2. Clone & Set Up Virtual Environment
```bash
git clone https://github.com/Gaurang-Agl/LLM-Powered-File-System-Assistant.git
cd LLM-Powered-File-System-Assistant

python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Generate Sample Resumes (Optional — pre-generated in `resumes/`)
```bash
python dummy_data_generator.py
```

### 4. Configure Live LLM Provider (Optional)
Copy `.env.example` to `.env` and add one provider key (for example `GEMINI_API_KEY`, `OPENAI_API_KEY`, `GROQ_API_KEY`, `ANTHROPIC_API_KEY`, or `OPENAI_BASE_URL` for local Ollama):
```bash
cp .env.example .env
```
Optional overrides:
- `LLM_PROVIDER`: `gemini` | `openai` | `groq` | `anthropic` | `ollama` | `mock`
- `LLM_MODEL`: override default model ID for the active provider

> **Offline Evaluation Mode:** When no API key is configured (or when `--mock` is passed), the CLI explicitly starts in `[MODE] Offline Deterministic Mock` so all tools and multi-step queries can be evaluated deterministically with zero API cost. If a live provider key is configured and an API request fails, the real error is reported rather than masked by mock execution.

---

## Usage & CLI Modes

### A. Guided Live Demo (`demo.py`)
```bash
# Interactive mode (pauses on Enter between scenes for walkthrough recording)
python demo.py

# Continuous automated run
python demo.py --auto
```

### B. Direct Single-Query Execution (`--query`)
```bash
# 1. Read and catalog all resumes
python llm_file_assistant.py --query "Read all resumes in the resumes folder"

# 2. Search across resumes for a skill
python llm_file_assistant.py --query "Find resumes mentioning Python experience"

# 3. Read a resume and write a structured summary into output/
python llm_file_assistant.py --query "Create a summary file for resume_john_doe.pdf"
```

**Sample Observed Tool Trace (Query 2):**
```text
[MODE] Offline Deterministic Mock (zero-cost; no API key active)

=== USER QUERY ===
Find resumes mentioning Python experience

> [TOOL CALL] list_files({"directory":"resumes"})
v [TOOL RESULT] [{"name":"resume_alice_smith.docx","path":"resumes/resume_alice_smith.docx",...
> [TOOL CALL] search_in_file({"filepath":"resumes/resume_alice_smith.docx","keyword":"Python"})
...
> [TOOL CALL] search_in_file({"filepath":"resumes/resume_john_doe.pdf","keyword":"Python"})
v [TOOL RESULT] {"success":true,"filepath":"resumes/resume_john_doe.pdf","keyword":"Python","match_count":9,...

=== ASSISTANT RESPONSE ===
[Offline Deterministic Mock] Searched 8 file(s); found **6** matching `Python`:
- resume_alice_smith.docx (4 match(es))
- resume_carol_davis.pdf (3 match(es))
- resume_david_miller.docx (3 match(es))
- resume_frank_moore.txt (3 match(es))
- resume_grace_hopper.docx (4 match(es))
- resume_john_doe.pdf (9 match(es))

No matches (2): resume_bob_williams.txt, resume_eva_green.pdf
```

### C. Interactive REPL Mode
```bash
python llm_file_assistant.py
```
Built-in REPL commands:
- `/tools` — print registered tool schemas
- `/usage` — inspect cumulative token & tool-call telemetry
- `/clear` — reset conversation history
- `/help` — show sample queries
- `/exit` — quit session

CLI flags: `--provider [auto|gemini|openai|groq|anthropic|ollama|mock]`, `--model <model-id>`, `--mock`, `--quiet`.

---

## Core Tools Reference (`fs_tools.py`)

### 1. `read_file(filepath: str, max_chars: Optional[int] = 12000) -> dict`
Extracts text content, metadata, and extraction warnings from `.pdf`, `.docx`, or `.txt` resumes in `resumes/` (and `.txt`, `.md`, `.json`, `.csv`, `.log` reports in `output/`).
```python
import fs_tools

res = fs_tools.read_file("resumes/resume_john_doe.pdf")
# {
#   "success": True,
#   "filepath": "resumes/resume_john_doe.pdf",
#   "filename": "resume_john_doe.pdf",
#   "extension": ".pdf",
#   "content": "John Doe\nLead Python & Cloud Architect...",
#   "metadata": {
#     "name": "resume_john_doe.pdf",
#     "size": 3513,
#     "modified_date": "2026-12-02T12:46:04+00:00",
#     "word_count": 213,
#     "character_count": 1590,
#     "truncated": False,
#     "page_count": 2,
#     "extraction_status": "success"
#   },
#   "warnings": [],
#   "error": None,
#   "error_code": None
# }
```

### 2. `list_files(directory: str = "resumes", extension: Optional[str] = None) -> list`
Lists regular files in an allowed directory (ignoring subdirectories, symlinks, and temp/hidden files like `~$*.docx` and `.DS_Store`), sorted alphabetically. Raises `FileNotFoundError`, `NotADirectoryError`, or `PermissionError` on invalid paths (caught and converted into structured tool errors by `execute_tool_call`).
```python
pdfs = fs_tools.list_files("resumes", extension=".pdf")
# [
#   {
#     "name": "resume_carol_davis.pdf",
#     "path": "resumes/resume_carol_davis.pdf",
#     "extension": ".pdf",
#     "size": 2302,
#     "modified_date": "2026-12-02T12:46:00+00:00"
#   },
#   ...
# ]
```

### 3. `write_file(filepath: str, content: str, overwrite: bool = False) -> dict`
Atomically writes UTF-8 text to a file inside `output/`, automatically creating parent subdirectories and blocking silent overwrites unless `overwrite=True`.
```python
res = fs_tools.write_file("output/summary_resume_john_doe.txt", "Resume Summary: John Doe...")
# {
#   "success": True,
#   "filepath": "output/summary_resume_john_doe.txt",
#   "bytes_written": 820,
#   "created": True,
#   "overwritten": False,
#   "error": None,
#   "error_code": None
# }
```

### 4. `search_in_file(filepath: str, keyword: str, context_radius: int = 60, max_matches: int = 15) -> dict`
Performs case-insensitive literal search (escaping regex characters like `C++` and `.NET`) and matches multi-word phrases across PDF line wraps while preserving exact line numbers.
```python
res = fs_tools.search_in_file("resumes/resume_grace_hopper.docx", "C++")
# {
#   "success": True,
#   "filepath": "resumes/resume_grace_hopper.docx",
#   "keyword": "C++",
#   "match_count": 3,
#   "matches_truncated": False,
#   "matches": [
#     {"match_index": 1, "line_number": 5, "snippet": "...and high-performance backend platforms in Python, [C++], and .NET."}
#   ],
#   "error": None,
#   "error_code": None
# }
```

---

## Error Codes & Response Contracts

| Error Code | Source | Meaning |
| :--- | :--- | :--- |
| `INVALID_PATH` | `fs_tools` | Empty path or directory target where a file path is required |
| `FILE_NOT_FOUND` / `DIRECTORY_NOT_FOUND` / `NOT_A_DIRECTORY` | `fs_tools` / Dispatcher | Target file, directory, or non-directory path error |
| `ACCESS_DENIED` | `fs_tools` / Dispatcher | Path traversal (`..`), unauthorized folder, or symlink escape blocked |
| `UNSUPPORTED_FILE_TYPE` | `fs_tools` | File extension outside allowed resume or output extensions |
| `FILE_TOO_LARGE` | `fs_tools` | File exceeds 10 MB safety cap |
| `ENCRYPTED_PDF` / `EXTRACTION_FAILED` | `fs_tools` | Encrypted, corrupted, binary-disguised, or undecodable document |
| `MISSING_DEPENDENCY` | `fs_tools` | Required parsing library (`pypdf` or `python-docx`) is not installed |
| `EMPTY_KEYWORD` | `fs_tools` | Empty or whitespace-only search keyword |
| `OVERWRITE_DENIED` | `fs_tools` / Dispatcher | File exists with `overwrite=False` or overwrite not authorized by user request |
| `FILE_WRITE_ERROR` / `FILE_READ_ERROR` | `fs_tools` | Atomic disk write failure or search pre-read failure |
| `UNKNOWN_TOOL` / `INVALID_JSON` / `INVALID_ARGUMENT` | Dispatcher / `fs_tools` | Unregistered tool, broken JSON, invalid limits (`<= 0`), or Pydantic schema mismatch |
| `TOOL_TIMEOUT` / `TOOL_EXECUTION_ERROR` | Dispatcher | Tool timed out or raised an unexpected runtime error |
| `TOOL_LIMIT_EXCEEDED` / `DUPLICATE_CALL_BLOCKED` | Orchestrator | Tool-call budget exhausted or normalized duplicate call stopped |

---

## Sample Resume Dataset

Generated by `dummy_data_generator.py` with synthetic contact details (`@example.com`) and verified against `GROUND_TRUTH_MANIFEST`:

| Filename | Format | Candidate & Role | Python Match | Edge Cases Covered |
| :--- | :---: | :--- | :---: | :--- |
| `resume_john_doe.pdf` | PDF | John Doe — Lead Python & Cloud Architect | Yes | 2-page PDF (`page_count == 2`), multi-line phrase |
| `resume_alice_smith.docx` | DOCX | Alice Smith — Senior ML & AI Engineer | Yes | Header, footer, merged-cell table deduplication |
| `resume_bob_williams.txt` | TXT | Bob Williams — Senior Frontend Developer | No | Negative control for Python searches |
| `resume_carol_davis.pdf` | PDF | Carol Davis — Staff SRE & DevOps Engineer | Yes | Mixed cloud/Kubernetes + Python text |
| `resume_david_miller.docx` | DOCX | David Miller — Full Stack Developer | Yes | DOCX paragraph + table extraction |
| `resume_eva_green.pdf` | PDF | Eva Green — Lead BI & Data Analyst | No | Negative control for Python searches |
| `resume_frank_moore.txt` | TXT | Frank Moore — Backend Engineer | Yes | Multi-skill Go/Python text |
| `resume_grace_hopper.docx` | DOCX | Grace Hopper — Principal Systems Architect | Yes | Literal escaping for `C++` and `.NET` |

---

## Automated Testing & Coverage

All tests use isolated `tmp_path` fixtures via `tests/conftest.py` so running `pytest` leaves `output/` and `resumes/` untouched.

```bash
pytest --cov=fs_tools --cov=llm_file_assistant --cov-report=term-missing
```

Verified offline baseline on Python `3.14.6`: **52 passed in 1.31s** (`fs_tools.py` **91%**, `llm_file_assistant.py` **85%**, overall **87%** coverage across PDF/DOCX/TXT extraction, binary-TXT rejection, image-only PDF warnings, DOCX block order & first/even headers/footers, limit validation, atomic writes & overwrite/intent protection, sandbox containment, normalized duplicate detection, LLM-boundary payload slimming, and mock/client orchestration).

> **Live API Configuration Note:** Automated unit tests use isolated `tmp_path` fixtures and mocked/deterministic clients so the suite runs cleanly with zero API cost. To execute queries against a live model endpoint, copy `.env.example` to `.env`, set one provider key (`OPENAI_API_KEY`, `GEMINI_API_KEY`, `GROQ_API_KEY`, or `ANTHROPIC_API_KEY`), and run `python llm_file_assistant.py --query "Find resumes mentioning Python experience"`.

---

## Demo Video Walkthrough (2–3 Minutes)

See [demo_script.md](demo_script.md) for the complete storyboard synchronized with `python demo.py`:
1. **0:00 – 0:25** — Architecture overview (`fs_tools.py` vs. `llm_file_assistant.py`)
2. **0:25 – 0:55** — Automated verification (`pytest`)
3. **0:55 – 1:25** — Query 1: `Read all resumes in the resumes folder`
4. **1:25 – 1:55** — Query 2: `Find resumes mentioning Python experience`
5. **1:55 – 2:20** — Query 3: `Create a summary file for resume_john_doe.pdf` + verify `output/summary_resume_john_doe.txt`
6. **2:20 – 2:35** — Security & overwrite checks (`read_file('.env')` → `ACCESS_DENIED`, `write_file` → `OVERWRITE_DENIED`) & closing summary

---

## Engineering Design Decisions & Limitations

### Key Design Trade-Offs (Author Notes — Gaurang Agarwal)
- **Decoupled File Tools (`fs_tools.py`) vs. Orchestrator (`llm_file_assistant.py`):** Kept `fs_tools.py` free of any LLM SDK imports so all file extraction, path validation, and search behaviors can be unit-tested and reused directly from Python without network or model dependencies.
- **Application Sandbox & Overwrite Safety:** Enforced split `READ_ROOTS` (`resumes/`, `output/`) vs. `WRITE_ROOTS` (`output/`) in Python rather than relying on system-prompt instructions alone, paired with `overwrite=False` default and user-intent gating so untrusted resume text cannot force file overwrites.
- **Unified Single-SDK Adapter vs. Heavy Frameworks:** Built directly on the standard `openai` Python SDK (serving OpenAI, Google Gemini API, Groq, and local Ollama via `base_url`) plus a lightweight native translator for Anthropic rather than introducing orchestration frameworks like LangChain, keeping behavior deterministic and easy to inspect.
- **Document Parsing & Token Discipline:** Handled real-world layout issues encountered during testing—PDF line-wrapped phrases (`"Python\nexperience"` in `resume_john_doe.pdf`), Word merged-cell XML duplication (`_tc`), and literal regex escaping for `C++`/`.NET` (`resume_grace_hopper.docx`)—and slimmed tool payloads at the LLM boundary to cut 8-resume search payloads from `10,852` down to `4,999` bytes.

### Known Limitations & Future Scope
- **No OCR:** Image-only scanned PDFs are detected and flagged (`"no_extractable_text"`, `"possible_scanned_or_blank_pdf"`) rather than OCR-processed.
- **Single-User Local CLI:** Built as a lightweight local tool-calling CLI without a web UI, persistent database, or OS container isolation.
- **Future Scope:** Optional Tesseract OCR fallback, structured multi-candidate ranking reports, and optional `anthropic` SDK packaging.
