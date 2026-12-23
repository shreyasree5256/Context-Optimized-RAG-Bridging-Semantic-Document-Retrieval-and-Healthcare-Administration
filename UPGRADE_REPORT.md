# Upgrade report — Context-Optimized RAG Healthcare System (2026-12-07)

Engineering record of the upgrade. All numbers below are measured on this machine
(12 logical CPUs, Python 3.12.10, CPU only). Raw outputs are in `evaluation/results/`.
College abstract / report / PPT were **not** modified.

## 1. Data safety
- Backup before any schema change: `backups/2026-12-07_pre_upgrade/` (users.db, appointments.db,
  data/vectorstore, instance/uploads).
- All migrations are additive (`ADD COLUMN`, `CREATE TABLE/INDEX IF NOT EXISTS`); nothing dropped.
- Only data removed: the test account `meena.sharma` (DB rows, 5 vectors, 2 files), as you approved.
  Accounts `demo`, `demo.patient` and their chat history are intact.
- Load/smoke tests ran against **copies** of the databases and a separate research index.

## 2. New / modified files
New modules: `rag_config.py`, `retrieval.py`, `llm_provider.py`, `answer_validation.py`,
`research_service.py`, `clinical_service.py`, `research_routes.py`.
Modified: `app.py`, `main.py`, `rag_engine.py`, `upload_rag.py`, `database.py`,
`appointments_service.py`, `security.py`, `medical_highlighting.py`, `create_memory_with_llm.py`,
`requirements.txt`, `.env.example`, `.gitignore`, `README.md` (retrieval tuning section only).
Templates new: `_flash.html`, `confirm_action.html`, `admin_patient.html`, `admin_verify.html`,
`research.html`, `clinical.html`, `admin_research.html`. Templates edited: `index.html`, `dashboard.html`,
`admin_dashboard.html`, `appointment.html`, `login.html`, `signup.html`, `patient_history.html`.
Model/scripts: `models/en_ner_bc5cdr_md/` (scispaCy BC5CDR, CC BY-SA 3.0), `models/README.md`,
`scripts/setup_ner_model.py`, `scripts/calibrate_rag_threshold.py`.
Evaluation: `evaluation/{eval_retrieval,eval_end_to_end,perf_test,smoke_test}.py`,
`evaluation/datasets/{hospital_qa,routing}.json`, `tests/eval/{ner_gold.jsonl,eval_ner.py}`.
Tests: 15 new test files; suite total **327 tests, all passing**.

## 3. Dependencies
Added: `pypdf>=4.0`, `rank-bm25>=0.2.2`. The scispaCy model is loaded directly by spaCy
(the `scispacy` package is NOT installed — it would downgrade numpy). medSpaCy was evaluated
but cannot install on Windows (leveldb has no wheel).

## 4. Database migrations (additive)
users.db: `users.role`, `uploaded_documents.source`, tables `audit_log`, `legacy_record_links`,
`research_documents`, `research_chunks`, `evidence_reviews`, chat-history index, WAL mode.
appointments.db: `status`, `created_at`, `cancelled_at`, `cancelled_time`, `status_updated_at`.
Passwords: plaintext passwords are re-hashed (scrypt) at the user's next login.

## 5. Architecture
Question → keyword pre-router → LLM router (9 routes) → retrieval-confidence override
(GENERAL_HEALTHCARE → HOSPITAL_SPECIFIC when a hospital passage has dense distance ≤ 0.88)
→ handler:
- HOSPITAL_SPECIFIC / ADMINISTRATIVE: hybrid retrieval (FAISS dense + BM25, RRF k=60,
  distance gate 1.45, dedup, metadata) → contextual summarisation (condensed, validated
  bullet-by-bullet; falls back to raw context) → answer → answer validation (unknown citations
  stripped, unsupported claims flagged, evidence strength).
- PATIENT_HISTORY: only the requesting patient's records, minimised to 3000 chars.
- RESEARCH_LITERATURE: separate research FAISS index (PubMed abstracts + admin PDFs), citation
  validation against PMIDs/DOIs.
- CLINICAL_EVIDENCE: clinicians only; structured evidence summary stored as `pending_review`
  until a clinician approves/rejects; no diagnosis/prescription wording.
- APPOINTMENT / GENERAL / INVALID handled separately.
LLM: Gemini primary, Groq fallback on 429/timeout/5xx/bad key/model missing (30 s timeout,
1 retry, 30 s cool-down).

## 6. Security
Hashed passwords, CSRF on every POST form/API, login lockout (5 attempts / 15 min),
username validation (fixes legacy path traversal), HMAC-signed QR codes + admin token
verification, POST-only logout/cancel, security headers (CSP, X-Frame-Options DENY, nosniff),
audit log, role checks (patient / clinician / admin), per-patient data isolation tests,
API docs switchable (`ENABLE_API_DOCS=0`). No compliance (HIPAA/DPDP/ABDM) is claimed.

## 7. Measured results
### Retrieval (40 hand-labelled hospital questions, k=5) — `evaluation/results/retrieval.json`
| Metric | Dense only | Hybrid (BM25+FAISS, RRF) |
|---|---|---|
| Hit@1 / @3 / @5 | 0.80 / 0.90 / 0.95 | 0.875 / 1.00 / 1.00 |
| Precision@1 / @3 / @5 | 0.80 / 0.492 / 0.405 | 0.875 / 0.533 / 0.405 |
| Recall@1 / @3 / @5 | 0.704 / 0.846 / 0.925 | 0.779 / 0.946 / 0.979 |
| MRR | 0.857 | 0.933 |
| Off-topic questions rejected | 8/8 | 8/8 |
| Retrieval latency median / p95 | 9.5 / 12.4 ms | 9.2 / 11.8 ms |

### End-to-end with real LLM — `evaluation/results/end_to_end.json`
| Metric | Before routing fix | After routing fix | After citation-bracket fix (final) |
|---|---|---|---|
| Routing accuracy (68 labelled questions, 9 routes) | 62/68 | 65/68 | 64/68 |
| Answer contains gold keyword (40 questions) | 29/40 | 32/40 | 32/40 |
| Cites a gold page | 17/40 | 24/40 | 30/40 |
| No unsupported-claim flags (answered from documents) | 18/22 | 26/35 | 29/33 |
| Median / p95 answer time | 2.56 / 14.4 s | 2.58 / 15.4 s | 3.13 / 16.4 s |
Final run had 4 failures where **both** free-tier providers returned rate-limit errors
(24 rate-limit events logged); excluding them: 32/37 correct, 30/37 cite a gold page.
Summarisation: condensed context was used for 25 answers (24 correct) vs raw for 8 (7 correct).
Routing results vary slightly between runs because the LLM router is non-deterministic.

### Medical NER (112 sentences, 357 spans, self-labelled) — `tests/eval/ner_eval_results.json`
| System | Exact P / R / F1 | Relaxed P / R / F1 |
|---|---|---|
| Lexicon + regex + general spaCy | 0.937 / 0.868 / 0.901 | 0.958 / 0.888 / 0.922 |
| + scispaCy BC5CDR (deployed) | 0.944 / 0.938 / 0.941 | 0.972 / 0.966 / 0.969 |
Caveat: the gold set and lexicons were written by the same developer; scores are optimistic.

### Performance (isolated server, no LLM) — `evaluation/results/performance.json`
- Embedding model load 6.9 s; batch embedding 102 chunks/s; single query embedding 11 ms.
- Ingestion of all 6 hospital PDFs (108 chunks): 1.49 s total.
- Retrieval: 136 queries/s single-thread (median 7 ms); ~90–100 queries/s at 4–16 threads
  (searches are serialised by the index lock, so latency rises with concurrency).
- SQLite queries: ≈0.01 ms median.
- HTTP, 25 concurrent clients, 0 errors: dashboard 433 req/s (median 43 ms), chat page 88 req/s
  (median 257 ms — server-side markdown + entity highlighting of history), chat-history API
  475 req/s, appointment page 444 req/s.
- Server memory: 1450 MB at start, 1497 MB after the load test (models + indexes resident).
- LLM-bound /api/ask throughput is limited by provider free-tier quotas (Gemini 15 req/min).

### Smoke test over HTTP — `evaluation/results/smoke_test.json`
27/28 checks passed on the first run; the failing check (research question via chat → 503)
was caused by both LLM providers being rate-limited while the evaluation ran concurrently.
Re-checked afterwards: 200, "Research literature answer", 2 PubMed citations.

## 8. Feature status
Fully implemented: hybrid retrieval with RRF and calibrated thresholds; configurable chunking/top-K;
contextual summarisation with validation and logging; biomedical NER highlighting (13 categories,
tooltips); router with 9 categories; LLM fallback; answer validation + evidence strength + source-type
labels; research library (PubMed import, admin PDF upload, approve/remove, separate index, citations);
clinician evidence summaries with review workflow; QR booking slip + token verification; admin
management (roles, patients, documents, appointments, audit log); security hardening; test suite;
evaluation scripts.

Partially implemented / limitations:
- Research answers use abstracts only (not full text); not a systematic review.
- Retraction status checked only at import time.
- A clinician can approve their own evidence summary (reviewer and time are recorded).
- No rate limit on /research and /clinical POSTs.
- Concurrency is bounded by a single in-process FAISS index lock and by LLM quotas.
- Per-department doctor capacity was not implemented.

Not implemented: medSpaCy (no Windows install); downloading copyrighted full-text articles (by design).

## 9. Run instructions
```
cd <project folder>
.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```
Open http://127.0.0.1:8000. Tests: `.venv\Scripts\python.exe -m unittest discover -s tests`.
NER model (if missing): `.venv\Scripts\python.exe scripts\setup_ner_model.py`.

## 10. Environment variables (see `.env.example`)
Required: `GEMINI_API_KEY`, `GROQ_API_KEY` (fallback), `FLASK_SECRET_KEY`, `ADMIN_USERNAME`,
`ADMIN_PASSWORD`. Optional: `GEMINI_MODEL`, `LLM_TIMEOUT`, `LLM_MAX_RETRIES`, `RAG_CHUNK_SIZE`,
`RAG_CHUNK_OVERLAP`, `RAG_TOP_K`, `RAG_MAX_DISTANCE`, `RAG_HYBRID`, `RAG_RRF_K`,
`HOSPITAL_ROUTE_OVERRIDE_DISTANCE`, `RESEARCH_MAX_DISTANCE`, `RESEARCH_INDEX_DIR`,
`MEDICAL_NER_MODEL`, `MEDICAL_NER_PRELOAD`, `ENABLE_API_DOCS`, `USERS_DB_PATH`, `APPOINTMENTS_DB_PATH`,
`TESSERACT_CMD`.
Note: `.env` line 7 is malformed (python-dotenv warns on every start); fix it and rotate that key.

## 11. Chat History Sidebar (added 2026-12-07)
- Chat page sidebar lists the user's conversations (title = first question, last activity time,
  message count), most recent first; clicking one reloads it (`/chat?c=<id>`); "+ New chat"
  starts an empty conversation (`/chat?new=1`). Follow-up questions only use the open
  conversation as context.
- Storage: new table `conversations`, new nullable column `chat_history.conversation_id`
  (additive; backup in `backups/2026-12-07_pre_chat_sidebar/`). Existing messages were grouped
  into conversations by 30-minute gaps: 21 messages → 4 conversations, none lost.
- API: `GET /api/conversations`; `/api/ask` accepts/returns `conversation_id`;
  `GET /api/chat/history?conversation_id=`. Clients that omit `conversation_id` continue the
  latest conversation (old behaviour). Another patient's conversation id is ignored.
- "Clear Chat History" still deletes all of the user's chats (and their conversations).
- Tests: `tests/test_chat_sidebar.py` (12 tests). Full suite: 338 tests pass.

## 12. Four-feature upgrade (2026-12-07)
### Feature 1 — Clickable source citations
- New module `citations.py`. Each saved answer now stores, inside `chat_history.sources` JSON
  (key `citations`, no schema change), one record per cited label: document name, page, type,
  the exact retrieved passage(s) given to the LLM, and the upload id / hospital file name.
  Records come only from the documents the validated answer actually cites.
- `[Source: …]` labels render as numbered buttons (only when they match a stored record; others
  stay plain text). Source chips under the answer are clickable too.
- Right-side panel: answer statement citing the source, exact retrieved passage (supporting
  sentences highlighted), real extracted text of the cited PDF page with the passage (light) and
  supporting sentences (strong) highlighted, "Preview PDF at page N" (same-origin iframe) and
  "Open in new tab"; PubMed link for research sources.
- Older answers (saved before this change) still open the real page and highlight the sentences
  most similar to the answer, with a note that the exact passage was not stored.
- APIs: `GET /api/citations/<message_id>/<index>` (own messages only),
  `GET /documents/hospital/<file>` (signed-in users; only files in data/documents).
### Feature 2 — Uploaded file management (chat page, "Your uploaded files")
- List shows name, type, size, upload date/time, status; actions View (side panel: PDF/image/TXT/CSV
  inline, DOCX as extracted text), Download, Delete (confirmation; success/failure message).
- Delete reuses the existing transactional path: FAISS vectors removed and index saved, DB rows
  (chunks, extracted record) removed, stored file removed; BM25 cache keys on the index fingerprint
  so deleted text is no longer retrievable. Hospital-added reports cannot be deleted by patients.
- APIs: `GET /api/uploads/<id>/file[?download=1]`, `GET /api/uploads/<id>/text`; `GET /api/uploads`
  now also returns `size` and `available`.
### Feature 3 — Chat loading animation
- `POST /api/ask/stream` (Server-Sent Events) runs the same pipeline as `/api/ask` and emits a
  `stage` event only when that step really starts in `rag_engine` (understanding → searching →
  evidence → generating; general questions skip searching/evidence), then one `result` or `error`.
- UI: three-dot typing indicator, spinner during document search/evidence preparation, completed
  stages ticked, button disabled (no duplicate submits), 160 s client timeout, clear messages for
  rate limits / provider outages / timeouts / lost connection; indicator removed on every outcome.
### Tests
- `tests/test_citations_files_loading.py` (21 tests) — citation records, rendering, real page text
  and highlight spans for Hospital_Overview.pdf p. 7, privacy, traversal, legacy messages; SSE stage
  order/error/auth; engine stage order; file list/view/download/DOCX preview/isolation; delete removes
  file + vectors + search text while other files, other patients and appointments remain.
### Feature 4 — RAG evaluation dashboard + PDF (admin: /admin/evaluation)
- Files: `evaluation_service.py`, `evaluation_report.py`, `evaluation_routes.py`,
  `templates/admin_evaluation.html`, `evaluation/run_rag_evaluation.py`,
  `evaluation/datasets/rag_eval_dataset.json` (47 questions, passages copied verbatim from the PDFs and
  re-verified every run), `tests/test_evaluation.py` (27 tests). Wired in `app.py` via
  `evaluation_routes.init_evaluation(...)`; nav link added to the admin dashboard and research pages.
- Real run 1ca8d76c80c3 (2026-12-07, k=5, Gemini, Groq unused):
  Dense Hit@5 97.9%, MRR 0.780, P@5 35.7%, R@5 97.9%; Hybrid (app default) Hit@5 100%, MRR 0.894,
  P@5 39.1%, R@5 100%; answer correctness 87.2% (41/47), citation accuracy 93.6% (44/47),
  faithfulness 95.7% (45/47), mean response 1.74 s (generation 1.72 s, retrieval ~0.02 s).
- Report: `evaluation/results/rag_evaluation_report.pdf` (7 pages). Corpus gaps stated in it: no fee
  amounts in the PDFs, phone numbers are masked placeholders, booking is handled by the appointment module.
- Full test suite after integration: 386 tests, OK.
