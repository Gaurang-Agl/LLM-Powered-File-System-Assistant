# 2–3 Minute Video Demonstration Script & Storyboard
**Project:** LLM-Powered File System Assistant | **Author:** Gaurang Agarwal

Personal walkthrough plan for the **2:30–2:45 demonstration video** using `demo.py` (interactive pause mode) or `llm_file_assistant.py`.

---

### Pre-Recording Checklist
- Terminal window (16–18pt font) open at the project root.
- Editor showing `fs_tools.py`, `llm_file_assistant.py`, and `resumes/`.
- `.env` configured with a live provider key (`OPENAI_API_KEY`, `GEMINI_API_KEY`, `GROQ_API_KEY`, or `ANTHROPIC_API_KEY`) for live tool-call traces, or run with `--mock` for zero-cost offline determinism.

---

### Scene-by-Scene Timeline (~2:35 Total)

| Time | Scene | Command / Action | Talking Points |
| :--- | :--- | :--- | :--- |
| **0:00 – 0:25** | **1. Intro & Architecture** | Show repo layout | Explain the 60/40 split: `fs_tools.py` (sandboxed file I/O + Strategy extractors) decoupled from `llm_file_assistant.py` (tool schemas, Pydantic validation, iterative orchestration loop). |
| **0:25 – 0:55** | **2. Automated Tests** | `pytest` | Highlight isolated `tmp_path` fixtures, 52 passing unit/security/integration tests (2-page & image-only PDF, binary-TXT guard, ordered DOCX tables + merged cells + first/even headers/footers, `C++`/`.NET` escaping, `overwrite=False` + intent gating, LLM payload slimming, prompt-injection defense). |
| **0:55 – 1:25** | **3. Query 1: Read All** | `python demo.py` (or `--query "Read all resumes in the resumes folder"`) | Show `list_files` discovering all 8 resumes (PDF, DOCX, TXT) and `read_file` extracting candidate names, roles, and metadata (`name`, `size`, `modified_date`, `page_count`, `word_count`). |
| **1:25 – 1:55** | **4. Query 2: Python Search** | Next step in `demo.py` (`"Find resumes mentioning Python experience"`) | Show search-first optimization (`list_files` → `search_in_file`), multi-call `tool_call_id` correlation across all 8 files, 6 accurate Python matches + 2 non-matches (`Bob Williams`, `Eva Green`), and bounded snippets. |
| **1:55 – 2:20** | **5. Query 3: Summary Write** | Next step in `demo.py` (`"Create a summary file for resume_john_doe.pdf"`) | Show multi-step chaining (`read_file` → synthesize → atomic `write_file` into `output/summary_resume_john_doe.txt`), then inspect the generated file. |
| **2:20 – 2:35** | **6. Security & Closing** | Final step in `demo.py` | Show `read_file('.env')` blocked with `ACCESS_DENIED` and `write_file` overwrite guard (`OVERWRITE_DENIED`), highlight live token telemetry (`[USAGE]`), and summarize next steps. |

---

### Quick Recording Commands

```bash
# Run automated test verification first
pytest

# Option A: Guided step-by-step demo (pauses at Enter between scenes)
python demo.py

# Option B: Continuous automated demo
python demo.py --auto

# Option C: Direct single-query CLI runs
python llm_file_assistant.py --query "Read all resumes in the resumes folder"
python llm_file_assistant.py --query "Find resumes mentioning Python experience"
python llm_file_assistant.py --query "Create a summary file for resume_john_doe.pdf"
```
