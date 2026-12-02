"""
demo.py - Guided & Automated Walkthrough Script
Author: Gaurang Agarwal
-------------------------------------------------
Walks through all core capabilities interactively or in automated mode:
1. Part A smoke verification (list_files, 2-page PDF, DOCX table/header, C++ search)
2. Query 1: "Read all resumes in the resumes folder"
3. Query 2: "Find resumes mentioning Python experience"
4. Query 3: "Create a summary file for resume_john_doe.pdf"
5. Security & edge-case recovery demo (blocked traversal + literal C++ match)

Usage:
    python demo.py         # Interactive mode with Enter pauses
    python demo.py --auto  # Automated non-stop run
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import fs_tools
from llm_file_assistant import LLMFileAssistant


def _banner(title: str, char: str = "=") -> None:
    print(f"\n{char * 72}\n  {title}\n{char * 72}")


def _pause(auto_mode: bool, label: str = "Press Enter for next step...") -> None:
    if auto_mode:
        time.sleep(0.5)
        return
    try:
        input(f"\n[{label}] ")
    except (EOFError, KeyboardInterrupt):
        print("\nDemo stopped.")
        sys.exit(0)


def run_demo(auto_mode: bool = False, provider: str = "auto", model: str | None = None) -> None:
    _banner("LLM-POWERED FILE SYSTEM ASSISTANT - DEMO", "*")
    assistant = LLMFileAssistant(provider=provider, model_name=model, verbose=True)
    print(f"Active Mode: {assistant.provider} ({assistant.model_name})")

    _pause(auto_mode, "Press Enter to verify Part A Core File System Tools")
    _banner("PART A: CORE FILE SYSTEM TOOLS CHECK")
    files = fs_tools.list_files("resumes")
    print(f"Discovered {len(files)} resume files in resumes/:")
    for f in files:
        print(f"  - {f['name']} ({f['extension']}, {f['size']} bytes)")

    john = fs_tools.read_file("resumes/resume_john_doe.pdf")
    print(
        f"\nMulti-page PDF check (resume_john_doe.pdf): "
        f"pages={john['metadata'].get('page_count')}, words={john['metadata'].get('word_count')}"
    )
    cpp_res = fs_tools.search_in_file("resumes/resume_grace_hopper.docx", "C++")
    print(f"Literal special-char search ('C++' in resume_grace_hopper.docx): match_count={cpp_res['match_count']}")

    default_summary_rel = "output/summary_resume_john_doe.txt"
    summary_file = fs_tools.PROJECT_ROOT / default_summary_rel
    if summary_file.exists():
        summary_file.unlink()

    queries = [
        ("QUERY 1: READ ALL RESUMES", "Read all resumes in the resumes folder"),
        ("QUERY 2: SEARCH PYTHON EXPERIENCE", "Find resumes mentioning Python experience"),
        ("QUERY 3: CREATE SUMMARY FILE", "Create a summary file for resume_john_doe.pdf"),
    ]

    for title, query in queries:
        _pause(auto_mode, f"Press Enter to run {title}")
        _banner(title)
        print(f"User > {query}\n")
        response = assistant.process_query(query)
        print(f"\nAssistant >\n{response}")

    written_rel = default_summary_rel
    for item in reversed(assistant.last_trace):
        if item.get("tool") == "write_file":
            try:
                parsed_out = json.loads(item["output"])
                if parsed_out.get("success") and parsed_out.get("filepath"):
                    written_rel = parsed_out["filepath"]
                    break
            except Exception:
                pass
    summary_file = fs_tools.PROJECT_ROOT / written_rel

    _pause(auto_mode, "Press Enter to verify output file & sandbox security")
    _banner("SECURITY GUARD & OUTPUT VERIFICATION")
    blocked = fs_tools.read_file(".env")
    print(f"Sandbox check read_file('.env') -> success={blocked['success']}, error_code={blocked['error_code']}")
    overwrite_blocked = fs_tools.write_file(written_rel, "overwrite probe")
    print(
        f"Overwrite guard write_file('{written_rel}', ...) "
        f"-> success={overwrite_blocked['success']}, error_code={overwrite_blocked['error_code']}"
    )
    if summary_file.exists():
        print(f"Verified output file: {written_rel} ({summary_file.stat().st_size} bytes)")
        print("-" * 48)
        print(summary_file.read_text(encoding="utf-8").strip())
        print("-" * 48)
    else:
        print("Warning: expected summary output file was not found.")

    _banner("DEMO COMPLETE", "*")
    print(f"Cumulative Session Usage: {assistant.total_usage}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run guided or automated demo.")
    parser.add_argument("--auto", action="store_true", help="Run continuously without waiting for Enter.")
    parser.add_argument(
        "--provider",
        default="auto",
        choices=["auto", "gemini", "openai", "groq", "anthropic", "ollama", "mock"],
        help="LLM provider to use.",
    )
    parser.add_argument("--model", default=None, help="Optional model override.")
    args = parser.parse_args()
    run_demo(auto_mode=args.auto, provider=args.provider, model=args.model)


if __name__ == "__main__":
    main()
