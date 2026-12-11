#!/usr/bin/env python3
"""Call the running RAG API for all 15 questions and write contract-format results.csv.

Outcome labels are a lightweight checklist against expected facts; review the generated
answers/citations before treating the outcomes as final human evaluation.
"""
from __future__ import annotations
import csv
import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
API = os.getenv("API_URL", "http://127.0.0.1:8000")
QUESTIONS = ROOT / "test_questions.csv"
OUTPUT = ROOT / "results.csv"
REVIEW_OUTPUT = ROOT / "results_review.json"
EXPECTED_ANSWERED = {str(i): True for i in range(1, 13)} | {str(i): False for i in range(13, 16)}
# Every listed group is a required fact; entries inside a group are acceptable phrasings.
FACTS = {
    "1": [["20 working days", "20 days of paid annual leave"]],
    "2": [["5 unused days", "up to 5 days"], ["31 march"]],
    "3": [["more than 2 consecutive working days", "over 2 consecutive working days"]],
    "4": [["tuesday"], ["thursday"]],
    "5": [["21 days"]],
    "6": [["30 days"]],
    "7": [["24 hours"]],
    "8": [["400,000", "400000"]],
    "9": [["10 working days"]],
    "10": [["compliance"], ["5 working days"]],
    "11": [["80,000", "80000"], ["line manager"], ["finance"]],
    "12": [["150,000", "150000"], ["paid out"], ["basic daily rate"]],
}


def norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def ask(question: str) -> tuple[int, dict]:
    body = json.dumps({"question": question}).encode("utf-8")
    req = urllib.request.Request(
        API.rstrip("/") + "/ask",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=58) as response:
            return response.status, json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        payload = exc.read().decode("utf-8", errors="replace")
        try:
            return exc.code, json.loads(payload)
        except json.JSONDecodeError:
            return exc.code, {"error": payload}


def main() -> int:
    with QUESTIONS.open(newline="", encoding="utf-8") as source:
        questions = list(csv.DictReader(source))
    if len(questions) != 15:
        raise SystemExit(f"Expected 15 questions, found {len(questions)}")
    rows = []
    review_rows = []
    for item in questions:
        status, result = ask(item["question"])
        review_rows.append({"id": item["id"], "question": item["question"], "http_status": status, "api_response": result})
        if status != 200:
            rows.append({
                "id": item["id"], "question": item["question"],
                "answered": "", "answer": result.get("error", f"HTTP {status}"),
                "citations": "", "outcome": "incorrect",
                "notes": f"API returned HTTP {status} error instead of a 200 answer/refusal.",
            })
            continue
        if result.get("question") != item["question"]:
            raise RuntimeError(f"Question echo mismatch for id {item['id']}")
        citations = result.get("citations", [])
        expected = EXPECTED_ANSWERED[item["id"]]
        actual = result.get("answered") is True
        if expected and not actual:
            outcome, notes = "wrong_refusal", "Expected policy information is present, but the API refused."
        elif not expected and actual:
            outcome, notes = "missed_refusal", "The provided policies do not cover this question, but the API answered."
        elif not actual:
            outcome, notes = "correct_refusal", ""
        else:
            answer_text = norm(result.get("answer", ""))
            missing = [" / ".join(group) for group in FACTS[item["id"]]
                       if not any(norm(phrase) in answer_text for phrase in group)]
            if not citations:
                outcome, notes = "incorrect", "Answered without the mandatory supporting citations."
            elif missing:
                matched_count = len(FACTS[item["id"]]) - len(missing)
                outcome = "partially_correct" if matched_count else "incorrect"
                notes = "Checklist facts not found in the answer: " + "; ".join(missing)
            else:
                outcome, notes = "correct", ""
        refs = []
        for cite in citations:
            ref = f"{cite['doc_id']}#{cite['section']}"
            if ref not in refs:
                refs.append(ref)
        rows.append({
            "id": item["id"], "question": item["question"],
            "answered": str(actual).lower(), "answer": result.get("answer", ""),
            "citations": ";".join(refs), "outcome": outcome, "notes": notes,
        })
    with OUTPUT.open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=["id", "question", "answered", "answer", "citations", "outcome", "notes"])
        writer.writeheader()
        writer.writerows(rows)
    REVIEW_OUTPUT.write_text(json.dumps(review_rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    counts = {name: sum(row["outcome"] == name for row in rows) for name in
              ("correct", "correct_refusal", "partially_correct", "incorrect", "wrong_refusal", "missed_refusal")}
    failures = sum(counts[name] for name in ("partially_correct", "incorrect", "wrong_refusal", "missed_refusal"))
    print(f"Wrote {OUTPUT}")
    print(f"Wrote full API responses and exact citation quotes to {REVIEW_OUTPUT}")
    print(f"Correct answers: {counts['correct']}; correct refusals: {counts['correct_refusal']}; failures: {failures}")
    print("Review generated answers and citations manually before submitting; checklist matching is not a substitute for human evaluation.")
    return 0

if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except urllib.error.URLError as exc:
        print(f"Could not reach {API}: {exc}. Start Ollama and the API first.", file=sys.stderr)
        raise SystemExit(1)
