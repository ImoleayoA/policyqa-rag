# Evaluation, Limitations, and Improvement Plan

## Summary

This project implements a local retrieval-augmented generation (RAG) assistant over the ten fictional Kestrel Nova Ltd policy documents. It uses `nomic-embed-text` through Ollama to embed policy chunks and questions, retrieves the four most similar chunks by cosine similarity, and uses `qwen2.5:3b` (temperature 0, JSON mode) to formulate an answer from those excerpts. The API maps the model's selected evidence IDs back to exact source text for citations and validates that each cited quote appears in the named policy file. When the model reports that the retrieved excerpts do not answer a question, the service returns the contract's exact refusal response.

I reviewed the 15-question local Ollama run against the source policies (see `results.csv` and `results_review.json`). The reviewed results were **5 correct answers, 3 correct refusals, and 7 failures**. The failures comprise 6 partially correct answers (Q1, Q4, Q7, Q10, Q11, Q12) and 1 wrong refusal (Q6). The three correct refusals are Q13 (pension contribution percentage), Q14 (bringing a dog to the office), and Q15 (stock-option vesting schedule); none of these topics is covered by the supplied policies.

## Where the assistant failed

- **Q1 — Annual leave after probation (partially correct):** The answer gave the 20-working-day entitlement but omitted key qualifications from the cited policy: the 20 days apply to full-time employees after probation, and employees with more than 5 years of continuous service receive 25 working days.
- **Q4 — Office days (partially correct):** The answer correctly named Tuesday and Thursday but omitted that these are anchor days for hybrid staff and that the standard pattern is a minimum of two office days per week.
- **Q6 — Expense-claim deadline (wrong refusal):** The assistant refused even though `05_expense_reimbursement_policy.md` §2 states that claims must be submitted within 30 days of the expense (or within 30 days of trip return for travel claims). This is a retrieval/refusal failure: the relevant expense-policy chunk was not surfaced/used strongly enough for the model to answer.
- **Q7 — Lost laptop (partially correct):** The answer correctly instructed the employee to report the device to IT Support within 24 hours and noted that IT will remotely lock and wipe it. However, it overstated the police-report requirement by presenting it as required for a lost device; the policy requires a police report (and sharing the report reference with IT) in cases of theft.
- **Q10 — Supplier gift (partially correct):** The answer correctly identified the NGN 15,000 declaration threshold and the 5-working-day deadline, but it incorrectly concluded “not allowed to keep the gift.” The policy says Compliance decides whether the gift may be kept, returned, or donated.
- **Q11 — Hotel limit and claim approval (partially correct):** The answer correctly confirmed that NGN 70,000/night is within the NGN 80,000 domestic hotel limit (citing `04_business_travel_policy#4`). But the approval part was wrong and unsupported: it claimed Travel Desk approval based on a NGN 30,000 “daily limit,” confusing per-diem/travel-booking rules with claim approval. The correct approval rule is in `05_expense_reimbursement_policy#3`: items above NGN 50,000 require line-manager and Finance approval. This is a multi-policy retrieval/composition failure.
- **Q12 — Certification repayment and unused leave (partially correct):** The repayment calculation was correct (50% of NGN 300,000 = NGN 150,000, because resignation was within 12 months). The leave answer was directionally right but omitted the policy qualification that payout applies to accrued but unused annual leave for the current year.

## Improvements

1. **Better multi-part / multi-policy retrieval.** Q11 needed evidence from both the travel policy (hotel cap) and the expense policy (claim approval). A single top-k embedding query missed the expense-approval chunk. Improvements: increase `top_k` cautiously, run per-subquestion retrieval, add a lightweight reranker, or require coverage checks for compound questions before generation.
2. **Stronger grounding instructions.** The prompt should explicitly instruct the model to preserve policy qualifiers (employee type, tenure, theft vs. loss, “current year”, approval thresholds) and to avoid adding unsupported conclusions (e.g., Q10 “cannot keep”). A structured “answer each part with evidence” format would help.
3. **Refusal calibration.** Q6 shows the model can refuse when evidence is actually present but not retrieved/selected. Retrieval diagnostics (scores, retrieved IDs) and a “retry with broader retrieval” fallback for low-confidence answers would reduce wrong refusals.
4. **Broader evaluation.** The 15-question set is small. Add paraphrases, near-miss questions (e.g., lost vs. stolen device), multi-document questions, and adversarial prompt-injection questions. After any prompt/model/retrieval change, rerun the 15-question evaluation and manually regrade `results.csv`.

## Known limitations

- The evaluation set is only 15 questions over 10 short policies, so results do not establish broad accuracy.
- A small local 3B model can omit qualifiers, conflate similar rules, or refuse supported questions depending on retrieval quality and local runtime.
- Latency/availability depend on local hardware and on Ollama running with the configured models pulled. `/health` confirms the API process is up, not that Ollama is ready.
- Citation-quote validation proves the quoted text exists in the cited source file, but it does not mechanically prove every claim is fully entailed by that quote; human review remains necessary.
- The assistant should continue to refuse when the documents do not support an answer rather than use outside knowledge.
