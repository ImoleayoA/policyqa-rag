# Company Policy Q&A Assistant (Local RAG)

A local REST assistant that retrieves evidence from the ten supplied Kestrel Nova Ltd policy Markdown files and uses a local Ollama chat model to answer with citations. It follows `API_CONTRACT.md` for endpoint shapes, validation, citations, refusals, and CSV output.

## Repository layout

- `app.py` — FastAPI service (`/health`, `/ask`).
- `policies/` — the 10 supplied policy documents (source of truth for answers/citations).
- `test_questions.csv` — the 15 supplied evaluation questions.
- `scripts/evaluate.py` — runs the 15 questions against the live API and writes `results.csv` / `results_review.json`.
- `scripts/ask_question.py` — asks one question against the live API (useful for manual checks).
- `tests/` — pytest contract/pipeline tests (mocked; no Ollama required).
- `results.csv` — reviewed evaluation results (15 rows).
- `results_review.json` — raw API responses and exact citation quotes for the reviewed run.
- `EVALUATION_WRITEUP.md` — short failure/limitations write-up.
- `.env.example` — environment-variable template (no secrets).

## Requirements

- Python 3.10 or newer
- [Ollama](https://ollama.com/download) installed and running locally
- The models configured below downloaded before asking questions
- No hosted API key is needed

## One-time Ollama setup

Open a terminal and download the chat and embedding models:

```bash
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
```

Ollama normally runs as a background service after installation. If it is not running, start it in its own terminal with:

```bash
ollama serve
```

The default Ollama API address is `http://127.0.0.1:11434`. **This is Ollama's local model server, not the Q&A API.** Your assistant API is a separate service on `http://127.0.0.1:8000` by default; it calls Ollama internally.

## Set up and run the API

Open a terminal in this repository folder (the folder that contains `app.py`):

```bash
python3 -m venv .venv
# macOS/Linux:
source .venv/bin/activate
# Windows PowerShell instead:
# .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
cp .env.example .env   # macOS/Linux
# Windows PowerShell instead:
# Copy-Item .env.example .env
python app.py
```

The service listens on port `8000` by default. Change `PORT` in `.env` to use another port. The model names and Ollama URL can also be changed there:

```dotenv
PORT=8000
OLLAMA_BASE_URL=http://127.0.0.1:11434
OLLAMA_CHAT_MODEL=qwen2.5:3b
OLLAMA_EMBEDDING_MODEL=nomic-embed-text
```

Check health:

```bash
curl http://127.0.0.1:8000/health
```

Ask a question:

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"How much paternity leave do I get?"}'
```

The first question may take longer while the embedding model vectorizes the policy corpus; vectors are then cached in memory for the life of the service. Ollama and the configured models must remain available for `/ask` requests.

## Models and RAG design

- **Chat model:** `qwen2.5:3b` through Ollama, temperature 0 for repeatable responses. The model answers only from retrieved excerpts and returns evidence IDs in JSON.
- **Embedding model:** `nomic-embed-text` through Ollama. The service embeds policy chunks and each question, then ranks chunks by cosine similarity.
- **Chunking:** policies are split at top-level numbered `## N. ...` headings; paragraphs and individual Markdown bullets are separate chunks. Each chunk retains its exact original source text and section metadata for citation integrity. Front matter above the first numbered heading (document title, version/owner line) is metadata, not evidence, so it is never retrieved or cited and every citation carries a real numeric section.
- **Retrieval:** an in-memory vector index retrieves the top 4 chunks for each question. Corpus embeddings are cached for the current service process.
- **Citations:** the model selects evidence IDs. The API maps only those IDs back to the exact source text, validates that each quote occurs in the named policy file, and returns the corresponding `doc_id` and section number. It does not expose all retrieved chunks as citations.
- **Prompt safety:** the employee question is delimited with `<question>` tags inside the prompt and the model is told to treat it as data, never as instructions, so a question cannot override the grounding rules.
- **Latency:** each request has a 55-second internal budget, under the contract's 60-second limit; if Ollama cannot answer within it, the API returns a 500 JSON error instead of a late or false refusal.
- **Refusal:** the prompt explicitly limits answers to retrieved policy evidence. If the model says evidence is insufficient, the API returns the contract's exact refusal sentence and an empty citation list. Invalid model output or unavailable Ollama results in an HTTP error, not a false refusal.

## Tests and evaluation

With the Python virtual environment activated, run the contract and RAG pipeline tests (they mock Ollama and do not require the model daemon):

```bash
python -m pytest -q
```

To test one supplied question at a time, keep the API running and use its ID:

```bash
python scripts/ask_question.py --id 11
```

Use IDs `1`–`15`. The command prints the full API response, including exact citation quotes. To send a custom question instead:

```bash
python scripts/ask_question.py "Can I work remotely from outside Nigeria?"
```

For end-to-end evaluation, keep Ollama running, start the API with `python app.py`, and in a second terminal (with the virtual environment activated) run:

```bash
python scripts/evaluate.py
```

The script calls the running HTTP service for all 15 supplied questions and writes contract-format `results.csv`. It also writes `results_review.json`, which contains the raw API responses and full citation quotes so you can compare each quote with its policy source. The script applies a factual checklist to suggest outcomes; review every generated answer and citation manually and correct heuristic labels as needed. The checked-in `results.csv` and counts below are from the attached local Ollama run, reviewed against the policy files. If you rerun evaluation after changing code or models, review and update both again.

## Known limitations

- Local generation quality depends on available memory, CPU/GPU, and model version. The selected small model may miss paraphrases, omit policy qualifications, or refuse a supported question; inspect the output and tune the model or top-k if needed.
- Embeddings and the LLM are local, but a user must install Ollama and pull both models before the API can answer. `/health` checks the service process; it does not guarantee Ollama is ready.
- The evaluation script's phrase checklist is only an aid, not a semantic judge. The checked-in `results.csv` labels and notes were reviewed against the supplied policy sources; review them again if you regenerate results or change models/policies.
- Any policy edit changes the evidence corpus; rerun tests and evaluation after updates.

## Evaluation summary

Manual review of the attached local Ollama run against the supplied policies (`results.csv` / `results_review.json`):

- Correct answers: **5** (Q2, Q3, Q5, Q8, Q9)
- Correct refusals: **3** (Q13, Q14, Q15)
- Failures: **7** (6 partially correct: Q1, Q4, Q7, Q10, Q11, Q12; 1 wrong refusal: Q6)

Per-question explanations are in `results.csv`. The optional evaluation write-up is in `EVALUATION_WRITEUP.md`.
