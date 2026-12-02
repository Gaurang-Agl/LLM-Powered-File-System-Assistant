# LLM-Powered File System Assistant

**Author:** Gaurang Agarwal | **Runtime:** Python 3.10+ (verified on 3.14.6)

[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.14-3776AB?logo=python&logoColor=white)](requirements.txt)
[![Tool Calling](https://img.shields.io/badge/LLM-Function%20Calling-orange.svg)](https://platform.openai.com/docs/guides/function-calling)
[![Security](https://img.shields.io/badge/Sandbox-Read%2FWrite%20Isolated-blue.svg)](fs_tools.py)

A modular, sandboxed Python assistant that pairs LLM function calling (`llm_file_assistant.py`) with document-parsing file tools (`fs_tools.py`). It lists directories, extracts text from PDF, DOCX, and TXT resumes, runs case-insensitive literal searches with bounded context snippets, and atomically writes structured summaries under `output/`.

---

## Table of Contents

- [Assignment Coverage](#assignment-coverage)
- [Architecture and Design](#architecture-and-design)
- [Version Evolution (v1 to v4)](#version-evolution-v1-to-v4)
- [Setup and Usage](#setup-and-usage)
- [Step-by-Step Verification Walkthrough (4 Steps)](#step-by-step-verification-walkthrough-4-steps)
- [Tools and Security Contract](#tools-and-security-contract)
- [Token Optimization](#token-optimization)
- [Dataset and Testing](#dataset-and-testing)
- [Project Structure and Limitations](#project-structure-and-limitations)

---

## Assignment Coverage

| Component | Weight | Required Scope | Implementation & Verification |
|---|---:|---|---|
| **Part A (`fs_tools.py`)** | 60% | `read_file`, `list_files`, `write_file`, `search_in_file` (PDF/DOCX/TXT, metadata, directory creation, case-insensitive context search, graceful errors) | Strategy extractors (`pypdf`, `python-docx`, UTF-8/CP1252/Latin-1 cascade + binary guard), atomic `os.replace()` writes, literal `re.escape()` cross-line search; verified by 28 unit/security tests (`90%` coverage). |
| **Part B (`llm_file_assistant.py`)** | 40% | LLM integration, dynamic tool selection, end-to-end execution of the 3 benchmark queries | Strict Pydantic (`extra="forbid"`) dispatcher, multi-turn `tool_call_id` loop (`max_turns=8`, `max_tool_calls=20`), OpenAI-compat + Anthropic adapters, deterministic `--mock` mode; verified by 31 tests (`85%` coverage). |
| **Deliverables** | Required | Source docs, `requirements.txt`, 5–10 dummy resumes, `README.md` | Documented modules, dependency spec (`pip check` clean), 8 synthetic resumes + `GROUND_TRUTH_MANIFEST`, guided `demo.py`. |

---

## Architecture and Design

```mermaid
flowchart LR
    U["User Query (CLI / REPL / demo.py)"] --> A["LLMFileAssistant (llm_file_assistant.py)"]
    A <-->|"OpenAI-Compat / Anthropic / Mock"| M["LLM Provider"]
    A -->|"tool_calls"| D["Pydantic Registry & Dispatcher"]
    D -->|"validate + authorize"| T["fs_tools.py (read, list, write, search)"]
    T -->|"Read: resumes/, output/"| R[("resumes/")]
    T -->|"Write: output/ (atomic)"| W[("output/")]
    T -->|"Slimmed Compact JSON"| A
```

### Design Patterns & Engineering Trade-Offs
- **Strategy Pattern (`fs_tools.py`):** Format-specific extractors (`_extract_pdf`, `_extract_docx`, `_extract_txt`) sit behind `read_file()` with zero LLM SDK imports, keeping Part A independently testable and reusable.
- **Registry & Dispatcher (`llm_file_assistant.py`):** Tool calls map strictly through `TOOL_DISPATCHER` and Pydantic `_StrictArgs` (`extra="forbid"`). Never uses `eval()` or shell execution.
- **Adapter Pattern (`llm_file_assistant.py`):** OpenAI, Google Gemini API, Groq, and local Ollama share one `openai` Chat Completions client via `base_url` (avoiding framework overhead like LangChain), paired with a thin native translator (`to_anthropic_tools()` / `_call_anthropic()`) for Anthropic.
- **Defense in Depth:** Prompt wording treats resume content as untrusted data, while Python enforces split `READ_ROOTS`/`WRITE_ROOTS`, symlink checks, `overwrite=False` default, and user-intent `overwrite` gating even if a model proposes an unsafe call.

---

## Version Evolution (v1 to v4)

| Version | Focus | Key Milestones |
|---|---|---|
| **v1.0** | Initial Baseline | Built `fs_tools.py`, `llm_file_assistant.py`, `dummy_data_generator.py`, and 20 initial tests; identified gaps in broad `PROJECT_ROOT` containment, non-atomic writes, line-by-line search, and fixed `[:4]` mock slices. |
| **v2.0** | Sandboxing & Parsing | Split `READ_ROOTS`/`WRITE_ROOTS` + symlink blocks; added atomic `os.replace()` writes, Strategy PDF/DOCX/TXT extractors, `re.escape()` cross-line search, Pydantic `extra="forbid"` dispatcher, compact JSON, `demo.py`, and 29 `tmp_path`-isolated tests. |
| **v3.0** | Safety & Accuracy | Made `overwrite=False` default (`OVERWRITE_DENIED`), validated positive limits (`max_chars`, `max_matches`), preserved DOCX paragraph/table order + first/even headers/footers, replaced mock defaults with honest clarification, added canonical duplicate detection and 40 tests. |
| **v4.0** *(Latest)* | Hardening & Token Minimization | Separated resume vs. output read extensions, rejected binary `.txt` payloads, added user-intent `overwrite` gating, mapped `NOT_A_DIRECTORY` & OS `FILE_READ_ERROR`/`ACCESS_DENIED`, added `_slim_tool_payload_for_llm()` + 5-snippet LLM cap (`4,999` vs. `9,791` bytes), REPL history rollback on API errors, DOCX/single-file Mock & CLI fixes (**59 tests**, **87%** coverage). |

---

## Setup and Usage

### 1. Environment Setup
```bash
git clone https://github.com/Gaurang-Agl/LLM-Powered-File-System-Assistant.git
cd LLM-Powered-File-System-Assistant
python -m venv .venv
.\.venv\Scripts\Activate.ps1   # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Optional Live Provider Configuration
Copy `.env.example` to `.env` and configure one key (`OPENAI_API_KEY`, `GEMINI_API_KEY`, `GROQ_API_KEY`, `ANTHROPIC_API_KEY`, or `OPENAI_BASE_URL` for Ollama). Without a key (or with `--mock`), the assistant runs in explicit `[Offline Deterministic Mock]` mode; live API errors are surfaced directly without silent fallback.

### 3. Running Queries, Walkthrough & REPL
```bash
# Required benchmark queries (--mock runs offline; omit for configured live provider)
python llm_file_assistant.py --query "Read all resumes in the resumes folder"
python llm_file_assistant.py --query "Find resumes mentioning Python experience"
python llm_file_assistant.py --query "Create a summary file for resume_john_doe.pdf"

# Guided walkthrough (interactive pauses or --auto) & interactive REPL
python demo.py --auto
python llm_file_assistant.py        # REPL commands: /tools, /usage, /clear, /help, /exit
```

---

## Step-by-Step Verification Walkthrough (4 Steps)

Use this 4-step sequence in **Offline Deterministic Mock Mode** to verify every deliverable end-to-end:

### Step 1 — Project Structure & Sample Dataset Overview
Inspect `fs_tools.py`, `llm_file_assistant.py`, `requirements.txt`, and verify the 8 synthetic resumes (`.pdf`, `.docx`, `.txt`) in `resumes/`:
```powershell
Get-ChildItem resumes | Select-Object Name, Length   # macOS/Linux: ls -lh resumes/
```

### Step 2 — Automated Tests & Coverage (`pytest`)
Run the isolated `tmp_path` test suite (**59 passed**, `90%` on `fs_tools.py`, `85%` on `llm_file_assistant.py`, **87%** overall):
```bash
pytest --cov=fs_tools --cov=llm_file_assistant --cov-report=term-missing
```

### Step 3 — Tool Calling, 3 Benchmark Queries & Security Guards (Offline Mock)
Run the automated walkthrough in explicit offline mock mode to observe Part A checks (`8` files, 2-page PDF, literal `C++` match), `[TOOL CALL]` / `[TOOL RESULT]` traces for all 3 assignment queries, and `ACCESS_DENIED` / `OVERWRITE_DENIED` security guards *(omit `--auto` for interactive `Enter` pauses)*:
```bash
python demo.py --auto --provider mock
```

### Step 4 — Generated Output Deliverable & Dependency Check
Inspect the generated summary created by Step 3 (`output/summary_resume_john_doe.txt`, `820` bytes) and confirm clean package integrity (`No broken requirements found.`):
```powershell
Get-Content output\summary_resume_john_doe.txt      # macOS/Linux: cat output/summary_resume_john_doe.txt
python -m pip check
```

---

## Tools and Security Contract

| Tool | Signature & Limits | Output Contract |
|---|---|---|
| `read_file` | `read_file(filepath, max_chars=12000)` — `resumes/` (`.pdf`, `.docx`, `.txt`) & `output/` (`.txt`, `.md`, `.json`, `.csv`, `.log`), 10 MB cap | `{success, filepath, filename, extension, content, metadata, warnings, error, error_code}` (PDF `page_count`, TXT `encoding`, `extraction_status`) |
| `list_files` | `list_files(directory="resumes", extension=None)` — non-recursive, excludes symlinks, hidden files & `~$*` lock files | Sorted `[{name, path, extension, size, modified_date}]` (UTC ISO-8601) |
| `write_file` | `write_file(filepath, content, overwrite=False)` — `output/` only (`.txt`, `.md`, `.json`, `.csv`), auto-creates subdirs, atomic `os.replace()` | `{success, filepath, bytes_written, created, overwritten, error, error_code}` |
| `search_in_file` | `search_in_file(filepath, keyword, context_radius=60, max_matches=15)` — case-insensitive literal + wrapped-line matching | `{success, filepath, keyword, match_count, matches_truncated, matches:[{match_index, line_number, snippet}], error, error_code}` |

**Error Codes (`fs_tools.py` & Dispatcher):** `INVALID_PATH`, `FILE_NOT_FOUND`, `DIRECTORY_NOT_FOUND`, `NOT_A_DIRECTORY`, `ACCESS_DENIED`, `UNSUPPORTED_FILE_TYPE`, `FILE_TOO_LARGE`, `ENCRYPTED_PDF`, `MISSING_DEPENDENCY`, `EXTRACTION_FAILED`, `EMPTY_KEYWORD`, `OVERWRITE_DENIED`, `FILE_WRITE_ERROR`, `FILE_READ_ERROR`, `UNKNOWN_TOOL`, `INVALID_JSON`, `INVALID_ARGUMENT`, `TOOL_TIMEOUT`, `TOOL_EXECUTION_ERROR`, `TOOL_LIMIT_EXCEEDED`, `DUPLICATE_CALL_BLOCKED`.

---

## Token Optimization

- **Search-First Routing:** `SYSTEM_PROMPT` directs keyword queries to `list_files` → `search_in_file` (core token e.g. `"Python"`), avoiding full resume reads.
- **LLM-Boundary Payload Slimming:** `execute_tool_call()` keeps `fs_tools.py` contracts unchanged for Python callers while stripping `error: null`, `error_code: null`, empty `warnings: []`, and duplicate filename keys, and caps LLM-facing search snippets at `5` (`DEFAULT_LLM_MAX_MATCHES`) while preserving exact `match_count`.
- **Measured 8-Resume Payload Baseline:** Across all 8 files in `resumes/`, compact search payloads drop from `10,852` bytes (raw full reads) / `9,791` bytes (slimmed full reads) down to **`4,999` bytes** (**48.9% reduction** vs. slimmed full reads).
- **Static Prefix & Completed-Turn Compaction:** `SYSTEM_PROMPT` + `TOOLS_SCHEMA` stay byte-for-byte static for prefix caching; `_compact_prior_read_outputs()` compacts read payloads `>= 1500` chars only after a query completes.

---

## Dataset and Testing

Eight synthetic resumes (`@example.com`) generated via `dummy_data_generator.py` and verified against `GROUND_TRUTH_MANIFEST`:
- **Python matches (6):** `resume_john_doe.pdf` (2-page PDF, `Python=9`, `AWS=4`), `resume_alice_smith.docx` (DOCX w/ header, footer & merged table, `Python=4`), `resume_carol_davis.pdf` (`Python=3`), `resume_david_miller.docx` (`Python=3`), `resume_frank_moore.txt` (`Python=3`), `resume_grace_hopper.docx` (`Python=4`, `C++=3`, `.NET=3`).
- **Negative controls (2):** `resume_bob_williams.txt` (`Python=0`), `resume_eva_green.pdf` (`Python=0`).

```bash
pytest --cov=fs_tools --cov=llm_file_assistant --cov-report=term-missing
```
**Verified Offline Result (Python 3.14.6):** **59 passed** (`fs_tools.py` **90%**, `llm_file_assistant.py` **85%**, **87%** overall) using isolated `tmp_path` fixtures with zero changes to real `output/` or `resumes/`. Live API smoke testing requires setting one provider key in `.env`.

---

## Project Structure and Limitations

```text
LLM-Powered-File-System-Assistant/
├── fs_tools.py                  # Part A: Sandboxed file tools & PDF/DOCX/TXT extractors
├── llm_file_assistant.py        # Part B: Schemas, Pydantic dispatcher, adapters, loop & CLI
├── dummy_data_generator.py      # Generates 8 synthetic resumes + GROUND_TRUTH_MANIFEST
├── demo.py                      # Interactive & --auto walkthrough script
├── requirements.txt             # Verified minimum dependency constraints
├── pytest.ini                   # Pytest discovery & coverage config
├── .env.example                 # Template for optional live LLM API keys
├── .gitignore                   # Excludes .env, caches & runtime summaries
├── resumes/                     # 8 synthetic resumes (.pdf, .docx, .txt)
├── output/
│   └── sample_summary_john_doe.txt
└── tests/                       # Isolated unit, security & orchestration tests (59 tests)
```

**Known Limitations:** Image-only scanned PDFs are detected and flagged (`possible_scanned_or_blank_pdf`) without OCR; search is literal/case-insensitive rather than semantic; and sandboxing is application-level path containment for a single-user local CLI rather than OS container isolation.
