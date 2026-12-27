# grounded-docs-qa

[![CI](https://github.com/mounik0313n/grounded-docs-qa/actions/workflows/ci.yml/badge.svg)](https://github.com/mounik0313n/grounded-docs-qa/actions/workflows/ci.yml)

A document Q&A service you can stand up for a customer in a day: upload PDFs, Word files, text or Markdown, ask questions, and get short answers in which every claim cites a numbered source chunk, or a plain "Not found in the documents."

It runs fully offline by default (hybrid BM25 + TF-IDF retrieval and a deterministic extractive answerer), and switches to Claude or AWS Bedrock (for example Llama 3) with one environment variable.

## Architecture

```mermaid
flowchart LR
    U[Browser UI<br/>static/index.html] -->|upload| API[FastAPI<br/>grounded_qa.api]
    U -->|ask| API
    API --> ING[Ingest<br/>pypdf / python-docx / text / md]
    ING --> CH[Chunker<br/>~700 chars, 120 overlap,<br/>page + section metadata]
    CH --> ST[(data/index.json<br/>chunk store)]
    ST --> RET[Hybrid retrieval<br/>BM25 + TF-IDF<br/>reciprocal rank fusion]
    API --> QA[QA pipeline<br/>grounded_qa.qa]
    QA --> RET
    QA --> G1{Confidence gate<br/>term coverage + cosine}
    G1 -->|low| NF[Not found]
    G1 -->|ok| P[Provider]
    P --> EX[Extractive<br/>offline default]
    P --> CL[Claude<br/>anthropic SDK]
    P --> BR[Bedrock<br/>Converse API]
    P --> G2{Citation check<br/>drop unknown ids,<br/>block uncited answers}
    G2 --> ANS[Answer + citations + metadata]
    QA --> LOG[(logs/requests.jsonl<br/>latency, tokens, cost)]
```

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[claude,bedrock]"
python -m grounded_qa                                  # open http://127.0.0.1:8000
```

Drop the files from `evals/docs/` into the page to try it with the sample documents, or use the API:

```bash
curl -F "files=@evals/docs/tidewater_sync_faq.md" http://127.0.0.1:8000/api/documents
curl -X POST http://127.0.0.1:8000/api/ask -H "Content-Type: application/json" \
     -d '{"question": "Which identity providers are tested for SSO?"}'
```

The answer comes back with `citations` (source file, page for PDFs, section heading, chunk text) and `meta` (provider, model, retrieval / generation / total latency in ms, token counts and an estimated cost when a real LLM answered). Interactive API docs are at `/docs`.

Development: `pip install -e ".[claude,bedrock,dev]"`, then `ruff check . && pytest -q && python -m evals.run`.

## Switching providers

| `GDQA_PROVIDER` | What answers | Needs |
|---|---|---|
| `extractive` | Best-matching sentences from the retrieved chunks, each cited. Deterministic, no network. | nothing |
| `anthropic` | Claude, default model `claude-opus-5-6` (`GDQA_CLAUDE_MODEL`), effort `medium` (`GDQA_CLAUDE_EFFORT`) | credentials, see below |
| `bedrock` | Any Bedrock chat model through the Converse API, e.g. `meta.llama3-1-70b-instruct-v1:0` | `GDQA_BEDROCK_MODEL_ID`, `AWS_REGION`, AWS credentials |
| `auto` (default) | `anthropic` if `ANTHROPIC_API_KEY` is set, else `bedrock` if `GDQA_BEDROCK_MODEL_ID` is set, else `extractive` | |

Claude credentials:

```bash
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
```

`auto` only detects `ANTHROPIC_API_KEY`; with an `ant auth login` profile, set `GDQA_PROVIDER=anthropic` explicitly. Claude Opus 5.6 requires 30-day data retention on the account; under zero data retention, set `GDQA_CLAUDE_MODEL=claude-opus-5-5`. Requests to models that support it include the server-side refusal fallback (`fallbacks="default"`); set `GDQA_CLAUDE_FALLBACKS=off` to disable it. All settings are listed in [.env.example](.env.example).

If the model call fails (network, quota, bad model ID), the request does not fail: it falls back to the extractive answer and sets `meta.degraded=true` and `meta.error`.

## Evaluation

`python -m evals.run` indexes the four sample documents in `evals/docs/` (a fictional employee handbook, product FAQ, IT security policy and travel policy, written for this repo) and asks 18 questions from `evals/questions.json`: 14 that have an answer and 4 that do not. It exits non-zero if a metric falls under its threshold, and CI runs it on every push.

Measured on 2026-12-27, extractive provider, k=4 (Windows 11, Python 3.13):

| Metric | Result | CI threshold |
|---|---|---|
| hit@1 (expected document is the top chunk) | 14/14 = 1.00 | |
| hit@4 | 14/14 = 1.00 | 0.90 |
| Citation accuracy (answered, and every citation is from the expected document) | 14/14 = 1.00 | 0.85 |
| Key-fact match (answer contains e.g. "24", "8 weeks") | 14/14 = 1.00 | 0.85 |
| False refusals (answerable question returned "not found") | 0/14 | |
| Refusal accuracy (unanswerable question returned "not found") | 3/4 = 0.75 | 0.75 |
| Latency per question, end to end | p50 0.7 ms, p95 1.2 ms | |

How to read these numbers honestly:

- The corpus is 21 chunks on four clearly separated topics, so retrieval is easy. These scores are a regression check for this code, not an estimate of quality on a real customer corpus.
- The confidence thresholds (`GDQA_MIN_COVERAGE=0.3`, `GDQA_MIN_TFIDF=0.08`) were picked by looking at this same question set. There is no held-out set. My first threshold (coverage 0.5) refused 2 of the 14 answerable questions ("minimum password length" vs. a document that says "at least 14 characters").
- The failure is "Who is the CEO of Kestrel Labs?": the company name matches many chunks, so the lexical gate passes and the extractive answerer returns unrelated sentences about Kestrel Labs. Only a model that reads the sources can say "the documents do not name a CEO"; the LLM providers are prompted to reply `NOT_FOUND` in that case, which the pipeline turns into "Not found in the documents."
- Key-fact match is a substring check, and extractive answers are up to three whole sentences, so it is lenient.
- I have not run the eval against Claude or Bedrock (no keys on the build machine). To do it: `GDQA_PROVIDER=anthropic python -m evals.run`; the report then also prints the estimated cost of the run.

## Decisions and trade-offs

- **Lexical retrieval, no embeddings.** BM25 and TF-IDF need no model download, no GPU and no API calls, so the whole service and its tests run offline and in CI in seconds. The cost is vocabulary mismatch: "length" does not match "characters". For a real customer I would add an embedding retriever as a third ranked list in the fusion (see below).
- **Reciprocal rank fusion instead of score blending.** BM25 scores are unbounded and corpus-dependent, so adding them to cosine similarities needs per-corpus tuning. RRF only uses ranks. Absolute confidence comes from a separate check (query-term coverage and TF-IDF cosine of the best chunk).
- **Indexes are rebuilt from JSON, not pickled.** Chunks persist in `data/index.json` (written atomically); BM25 and TF-IDF are rebuilt on start and after each upload. That takes well under a second for this corpus and means the app never unpickles files from disk. It will get slow somewhere in the tens of thousands of chunks.
- **Citations are enforced in code, not only requested in the prompt.** Citation markers that point at sources the model was not shown are removed; an answer with no valid citation is replaced by "Not found in the documents." (`guardrail: uncited_answer_blocked`).
- **Document text is treated as data.** Sources are wrapped in `<source>` tags, the system prompt says their content is not instructions, and tag look-alikes inside documents are neutralised so a file cannot close its own wrapper. This lowers prompt-injection risk; it does not remove it.
- **Chunks stay inside one PDF page or one heading section,** so a citation's page and section are always exact. Chunks are about 700 characters with 120 characters of overlap and prefer to end on a sentence boundary.
- **Degrade, don't fail.** An LLM outage returns a cited extractive answer flagged `degraded`, instead of an error page.
- **Privacy in logs.** `logs/requests.jsonl` records latency, provider, model, tokens, estimated cost, guardrail outcome and a hash of the question. The question text is logged only with `GDQA_LOG_QUESTIONS=true`.
- **Cost estimates** use Anthropic list prices for the default Claude models (in `observability.py`, dated). Bedrock prices vary by model and region, so set `GDQA_PRICE_IN_PER_MTOK` / `GDQA_PRICE_OUT_PER_MTOK` for it; otherwise cost is reported as `null`.

## Limitations

- No authentication or multi-tenancy: anyone who can reach the port can upload, read and delete documents. Run it behind a VPN or an authenticating proxy.
- Scanned PDFs (images) return "No extractable text"; there is no OCR. Tables in PDFs come through as pypdf's flattened text.
- The extractive answerer selects sentences; it does not synthesise across sources, and it can quote neighbouring sentences that are not needed.
- Uploaded files are not kept, only their extracted chunks. Re-uploading identical bytes replaces the document (content hash); a changed file is a new document.
- Single process: the store is guarded by a lock and kept in memory, so it does not scale horizontally as written.
- The upload size cap (`GDQA_MAX_UPLOAD_MB`, default 10) is enforced per file while reading, plus an early `Content-Length` check; put a body-size limit on the reverse proxy too.
- The Dockerfile is untested: Docker was not available on the machine this was built on.
- The Claude and Bedrock providers are covered by unit tests with fake clients (request shape, response parsing, refusal handling), but have not been run against the live services from this repo.

## What I'd do next for a real customer

1. Sit with the people who will ask the questions and collect 50-100 real questions with the document that answers each; make that the eval set, with a held-out half for threshold tuning.
2. Add an embedding retriever (Bedrock Titan or Cohere embeddings, or a local model) as a third list in the rank fusion, and measure hit@k against the lexical baseline before keeping it.
3. Add SSO in front of the app and per-document access control, so answers only cite documents the asker may read.
4. Move the store to Postgres with pgvector (or OpenSearch) once the corpus passes a few thousand documents, and ingest from where the documents already live (SharePoint, Confluence, S3) on a schedule.
5. Add OCR (Textract) for scanned PDFs, and table-aware parsing.
6. Ship the JSONL request log to the customer's monitoring stack and add a thumbs up / down in the UI, so bad answers turn into new eval cases.

## Project layout

```
grounded_qa/      app: ingest, chunking, store + retrieval, providers, QA pipeline, API, UI
evals/            sample documents, questions, `python -m evals.run`
tests/            pytest suite (49 tests, offline)
```

## Note on how this was built

Built with substantial help from AI coding tools (Claude Code). The test and eval numbers in this README come from actual runs of `pytest` and `python -m evals.run`, not from estimates.

## License

MIT, see [LICENSE](LICENSE).
