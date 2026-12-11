#!/usr/bin/env python3
"""Send one supplied or custom question to the running local Q&A API."""
from __future__ import annotations
import argparse
import csv
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
API = os.getenv("API_URL", "http://127.0.0.1:8000")


def question_by_id(question_id: str) -> str:
    with (ROOT / "test_questions.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["id"] == str(question_id):
                return row["question"]
    raise ValueError(f"No test question has id {question_id!r}; choose 1–15.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Ask one question of the running local policy API.")
    parser.add_argument("--id", help="Use a question from test_questions.csv (1–15).")
    parser.add_argument("question", nargs="?", help="Ask a custom question.")
    args = parser.parse_args()
    if args.id and args.question:
        parser.error("provide either --id or a custom question, not both")
    question = question_by_id(args.id) if args.id else args.question
    if question is None:
        question = input("Question: ")
    payload = json.dumps({"question": question}).encode("utf-8")
    req = urllib.request.Request(
        API.rstrip("/") + "/ask", data=payload,
        headers={"Content-Type": "application/json"}, method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=58) as response:
            print(f"HTTP {response.status}")
            print(json.dumps(json.loads(response.read().decode("utf-8")), ensure_ascii=False, indent=2))
    except urllib.error.HTTPError as exc:
        print(f"HTTP {exc.code}", file=sys.stderr)
        print(exc.read().decode("utf-8", errors="replace"), file=sys.stderr)
        return 1
    except urllib.error.URLError as exc:
        print(f"Could not reach {API}: {exc}. Is the API running?", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
