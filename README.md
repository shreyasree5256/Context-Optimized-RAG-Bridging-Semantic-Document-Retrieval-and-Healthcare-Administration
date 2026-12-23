# Sunrise Hospital RAG Assistant

A hospital web application with an AI chat assistant, patient document Q&A,
appointment booking, a medical research library, and an admin dashboard.

It uses **retrieval-augmented generation (RAG)**: hospital questions are answered from
indexed hospital documents (with citations), patient questions use that patient's own
records, and general health questions are answered by the language model (Gemini,
with Groq as a fallback).

| Part | Technology |
| --- | --- |
| Web server | FastAPI + Uvicorn (Flask pages mounted inside FastAPI) |
| Database | SQLite (`users.db`, `appointments.db`, created automatically) |
| Language model | Google Gemini (default `gemini-3.5-flash-lite`), Groq fallback |
| Semantic search | Sentence-BERT `all-MiniLM-L6-v2` + FAISS + BM25 (hybrid) |
| Highlighting | spaCy `en_core_web_sm` + bundled medical NER model |
| UI motion | GSAP (ScrollTrigger, SplitText) + Lenis smooth scroll, vendored in `static/vendor/` |

---

## Quick start (Windows) — one click

**Double-click `run.bat`** in the project folder. That's it.

- **First time:** it creates the `.venv` with Python 3.12 and installs everything
  (several minutes). If `.env` is missing it opens one in Notepad for your API key and
  admin password.
- **Every time:** it starts the server and **opens the browser automatically** when the
  app is ready. Keep the black window open while using the app; close it (or press
  Ctrl+C) to stop.
- If the app is already running, it just opens the browser.
- If the `.venv` was copied from another computer and is broken, it rebuilds it.

Python 3.12 must be installed (see [Requirements](#requirements)).

### Manual start

If you prefer the terminal, open **PowerShell** in the project folder and run:

```powershell
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Then open **<http://127.0.0.1:8000/>**.

For a first-time setup, follow all the steps below.

---

## Requirements

| Requirement | Notes |
| --- | --- |
| **Windows 10/11** | Commands below are for PowerShell and CMD. |
| **Python 3.12** (required) | Use 3.12 exactly. Newer versions (3.13, 3.14) are not supported by all of the AI libraries. Check with `py -0` to see which versions you have. Download: <https://www.python.org/downloads/release/python-31210/> |
| **Internet connection** | Needed for installing packages, the first model download, and LLM answers. |
| **Gemini API key** (or Groq) | Free key from <https://aistudio.google.com/apikey>. Groq: <https://console.groq.com/keys>. |
| ~3 GB free disk space | PyTorch and the AI models are large. |
| Tesseract OCR (optional) | Only needed to read **image** uploads and scanned PDFs. See [Optional: image OCR](#optional-image-ocr). |

---

## Setup (first time only)

Run every command from the **project folder** (the folder that contains `main.py`).

### Step 1 — Open the project folder

PowerShell:

```powershell
cd "C:\Users\<you>\OneDrive\Desktop\IT-B-B13"
```

CMD:

```bat
cd /d "C:\Users\<you>\OneDrive\Desktop\IT-B-B13"
```

Replace the path with where the folder actually is. Keep the quotes.

### Step 2 — Create the virtual environment with Python 3.12

> **Important:** if you copied this project from another computer, delete the copied
> `.venv` folder first. A virtual environment cannot be moved between computers; it
> fails with `No Python at 'C:\Users\...\python.exe'`.
>
> PowerShell: `Remove-Item -Recurse -Force .venv`  CMD: `rmdir /s /q .venv`

Use the `py` launcher so that Python **3.12** is used even if a newer Python is
installed (same command in PowerShell and CMD):

```powershell
py -3.12 -m venv .venv
```

Check it:

```powershell
.\.venv\Scripts\python.exe --version
```

It must print `Python 3.12.x`.

### Step 3 — Install the dependencies

PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m spacy download en_core_web_sm
```

CMD:

```bat
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m spacy download en_core_web_sm
```

This takes several minutes (PyTorch is about 200 MB).

### Step 4 — Create the `.env` file

Skip this step if `.env` already exists.

PowerShell:

```powershell
Copy-Item .env.example .env
notepad .env
```

CMD:

```bat
copy .env.example .env
notepad .env
```

Fill in at least these values and save:

```dotenv
GEMINI_API_KEY=your_gemini_api_key_here
ADMIN_USERNAME=admin
ADMIN_PASSWORD=choose-a-strong-password
```

Rules for `.env`:

- Every line must be `NAME=value`, or a comment starting with `#`. A line without `=`
  is skipped and prints `python-dotenv could not parse statement starting at line N`.
- You can use `GROQ_API_KEY` instead of, or as well as, `GEMINI_API_KEY`.
- Admin login stays disabled until both `ADMIN_USERNAME` and `ADMIN_PASSWORD` are set.
- Never share or upload `.env`; it contains your secret keys.

All optional settings are listed with their defaults in `.env.example`.

---

## Run the application

PowerShell:

```powershell
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```

CMD:

```bat
.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```

The first start takes 30–90 seconds while the AI models load. Wait until you see:

```
INFO:     Application startup complete.
INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
```

Then open **<http://127.0.0.1:8000/>** in your browser.

### Using the app

On the login page:

- **Quick demo:** click **⚡ Try the demo** to sign in instantly as a sample patient
  (`demo.patient`, created automatically). Turn it off with `DEMO_LOGIN_ENABLED=0`
  in `.env`, and always turn it off for a real deployment.
- **Patient:** click **Sign up**, create an account, then log in.
- **Admin:** select the **Admin** tab and log in with `ADMIN_USERNAME` /
  `ADMIN_PASSWORD` from `.env`.
- **Clinician:** an admin assigns the clinician role to a user from the admin
  dashboard; that user can then open the clinical page.

| Page | Address | Who |
| --- | --- | --- |
| Login | <http://127.0.0.1:8000/> | everyone |
| Dashboard | <http://127.0.0.1:8000/dashboard> | patient |
| AI chat | <http://127.0.0.1:8000/chat> | patient |
| Book appointment | <http://127.0.0.1:8000/appointment> | patient |
| Medical history | <http://127.0.0.1:8000/patient_history> | patient |
| Research library (ask, browse, contribute) | <http://127.0.0.1:8000/research> | signed-in users |
| Clinical assistant | <http://127.0.0.1:8000/clinical> | clinician |
| Admin dashboard | <http://127.0.0.1:8000/admin_dashboard> | admin |
| RAG evaluation dashboard | <http://127.0.0.1:8000/admin/evaluation> | admin |
| API documentation | <http://127.0.0.1:8000/docs> | everyone |

Try asking the chat questions such as *"What are the cardiology OPD timings?"*
(answered from hospital documents with a citation) or *"What causes high blood
pressure?"* (general knowledge).

### Stop / restart

- Press **Ctrl + C** in the server window to stop it.
- Run the start command again to restart. The server does **not** reload code by
  itself, so restart it after editing a `.py` file, a template, or `.env`.

---

## Troubleshooting

| Problem | Fix |
| --- | --- |
| `No Python at 'C:\Users\...\python.exe'` | The `.venv` was copied from another computer. Delete it and repeat [Step 2](#step-2--create-the-virtual-environment-with-python-312) and [Step 3](#step-3--install-the-dependencies). |
| `'py' is not recognized` | Install Python 3.12 from python.org and tick **"Add python.exe to PATH"** / **"py launcher"**. |
| `python --version` shows 3.13 or 3.14 | That is fine. Always create the venv with `py -3.12 -m venv .venv` and run through `.\.venv\Scripts\python.exe`. |
| `ModuleNotFoundError: No module named ...` | Dependencies are missing or you used the system Python. Run Step 3 again, and start the app with `.\.venv\Scripts\python.exe`, not plain `python`. |
| `Activate.ps1 cannot be loaded because running scripts is disabled` | Activating is optional (the commands above don't need it). To activate anyway: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`, then `.\.venv\Scripts\Activate.ps1`. |
| `python-dotenv could not parse statement starting at line N` | Line N of `.env` has no `=`. Fix it to `NAME=value` or put `#` in front of it. |
| Chat says the AI service is unavailable | Check that `GEMINI_API_KEY` (or `GROQ_API_KEY`) in `.env` is correct and you are online, then restart the server. |
| Admin login refused | Set both `ADMIN_USERNAME` and `ADMIN_PASSWORD` in `.env` and restart. Five wrong attempts lock the login for 15 minutes. |
| `[Errno 10048] ... address already in use` | Port 8000 is taken (often an older copy of the server). Close it, or use another port: `--port 8010`. Find it with `netstat -ano \| findstr :8000` (CMD) or `Get-NetTCPConnection -LocalPort 8000` (PowerShell). |
| `OCR is unavailable. Install Tesseract OCR...` | Image uploads need Tesseract; see below. Text PDFs, DOCX, TXT and CSV work without it. |
| Warning `[W095] Model 'en_ner_bc5cdr_md' ... trained with spaCy v3.7.4` | Harmless. The bundled medical NER model works with spaCy 3.8. |
| Warning `You are sending unauthenticated requests to the HF Hub` | Harmless. Optionally set `HF_TOKEN` to download models faster. |
| Research library says it is empty | An admin must import PubMed records or upload papers at `/admin/research` (or approve user submissions). |
| "PubMed could not be reached" | Temporary network problem; requests are already retried 3 times. Wait a minute and try again. |
| Hospital answers say "no relevant information" for everything | The search index is missing. Rebuild it: `.\.venv\Scripts\python.exe create_memory_with_llm.py`. |

---

## Optional: image OCR

To read text from uploaded images (JPG, PNG, WEBP) and scanned PDFs, install Tesseract:

```powershell
winget install --id UB-Mannheim.TesseractOCR -e
```

Restart the terminal afterwards. If Tesseract is installed somewhere unusual, add its
full path to `.env`:

```dotenv
TESSERACT_CMD=C:\Program Files\Tesseract-OCR\tesseract.exe
```

---

## Tests and evaluation (optional)

PowerShell (in CMD, drop the leading `.\`):

```powershell
# Unit tests (about 2 minutes, no API key needed; ~386 tests)
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

# RAG evaluation: retrieval only (no API key needed)
.\.venv\Scripts\python.exe evaluation\run_rag_evaluation.py --retrieval-only

# RAG evaluation with live LLM answers (paced for free-tier limits)
.\.venv\Scripts\python.exe evaluation\run_rag_evaluation.py --pace 8
```

Results are written to `evaluation\results\rag_evaluation_latest.json` and
`evaluation\results\rag_evaluation_report.pdf`, and shown on the admin evaluation
dashboard.

**End-to-end smoke test.** `evaluation\smoke_test.py` signs up users, books an
appointment, uses admin and clinician features, and asks real chat questions over
HTTP. It writes test accounts into the database, so run it against **copies** of the
databases on a separate port. See the instructions at the top of that file.

---

## Research library

The research library is separate from the hospital documents and patient records. It
holds PubMed abstracts and open-access papers and guidelines, and answers questions with
citations to those studies.

| Who | Can do |
| --- | --- |
| Everyone signed in | Ask the literature, browse and search the library (`/research`) |
| Patients and clinicians | **Contribute a resource**: upload a PDF, DOCX or TXT with title, authors and licence confirmation. It shows as *waiting for review* under **My submissions**. Up to 5 can wait for review per user. |
| Admin (`/admin/research`) | Import from PubMed, upload documents (published immediately), and **approve or reject user submissions** |

User submissions are indexed when they are uploaded, but **they are never used in answers
until an admin approves them**. Rejecting a submission deletes its search vectors.
Approved contributions are labelled *user-contributed* wherever they are cited.

If `users.db` is restored from an older backup, the research index can contain entries
for papers that no longer exist. They are never shown, but you can clean them up with:

```powershell
.\.venv\Scripts\python.exe scripts\repair_research_index.py          # report only
.\.venv\Scripts\python.exe scripts\repair_research_index.py --apply  # remove (backs up first)
```

PubMed requests are retried automatically when the network drops briefly. If PubMed is
still unreachable, the admin page says so; try again a minute later.

---

## Rebuilding the hospital search index

The hospital knowledge base is built from the PDFs in `data/documents/` and stored in
`data/vectorstore/db_faiss/`. After adding or changing PDFs:

```powershell
# Preview what would be indexed
.\.venv\Scripts\python.exe create_memory_with_llm.py --dry-run
# Rebuild (the old index is kept as db_faiss.bak-<timestamp>)
.\.venv\Scripts\python.exe create_memory_with_llm.py
```

Patient uploads marked `ready` are re-added automatically. If one cannot be re-indexed,
the rebuild stops unless you add `--force`.

---

## Project structure

```
run.bat                  One-click launcher (setup + start + open browser)
main.py                  FastAPI entry point (run this with uvicorn)
app.py                   Flask web pages: login, chat, appointments, admin
rag_engine.py            Question routing + answer generation
retrieval.py             Hybrid FAISS + BM25 search with per-patient scoping
upload_rag.py            Text extraction / chunking for PDF, DOCX, TXT, CSV, images
llm_provider.py          Gemini / Groq client with fallback
rag_config.py            Retrieval settings (read from environment)
appointments_service.py  Booking, tokens, PDF slips with QR codes
research_service.py      Research library (PubMed import)
clinical_service.py      Clinician summaries with review workflow
evaluation_*.py          RAG evaluation service, routes and PDF report
security.py              CSRF, login rate limiting, security headers
create_memory_with_llm.py  Rebuilds the hospital FAISS index
data/documents/          Hospital PDFs (knowledge base)
data/vectorstore/        FAISS indexes
models/                  Bundled medical NER model (see models/README.md)
templates/, static/      HTML templates, CSS and images
static/fx.js, fx.css     Site-wide animations (split text, reveals, magnetic buttons,
                         spotlight cards, click sparks, aurora, smooth scroll)
static/vendor/           GSAP + Lenis (served locally; no CDN needed)
tests/                   Unit tests
evaluation/              Evaluation datasets, scripts and results
```

---

## How it works

1. **Classification.** Each chat question is classified as hospital-specific,
   patient history, research, or general.
2. **Retrieval.** Hospital questions search the FAISS index with hybrid dense
   (Sentence-BERT) + keyword (BM25) search, fused with Reciprocal Rank Fusion.
   Patients only ever see hospital documents plus their **own** uploads.
3. **Context summary.** When several passages are found, they are condensed into one
   context that keeps every `[Source: ...]` label and exact value. If the summary
   adds sources or numbers that are not in the passages, the original passages are
   used instead (disable with `RAG_CONTEXT_SUMMARY=0`).
4. **Answer.** The LLM answers from that context with inline citations. If no
   relevant source is found, the user is pointed to hospital support instead of a
   guessed answer. General health questions are answered from general knowledge and
   labelled as such.
5. **Medical scope only.** Questions that are not about health, medicine or the
   hospital (sport, coding, general knowledge, and so on) are politely refused without
   generating an answer. Greetings such as "hi" get a short reply explaining what the
   assistant can help with. As a backup, the medical answer prompt itself refuses
   anything off-topic that was misclassified.

Other features: private document/image uploads (PDF, DOCX, TXT, CSV, JPG, PNG, WEBP),
chat history, medical history page, appointment booking with `SR-####` tokens and
QR-coded PDF slips, a PubMed research library that users can contribute to (with admin
review), a clinician review workflow, and one-click demo login.

### Retrieval settings

Set these in `.env` if needed (defaults shown; full list in `.env.example`):

| Variable | Default | Meaning |
| --- | --- | --- |
| `RAG_CHUNK_SIZE` / `RAG_CHUNK_OVERLAP` | 500 / 50 | Chunk length and overlap (characters) |
| `RAG_TOP_K` | 5 | Passages returned per scope |
| `RAG_MAX_DISTANCE` | 1.45 | Relevance cut-off (squared L2; calibrated on this corpus) |
| `RAG_HYBRID` | 1 | `0` = dense search only (no BM25) |
| `RAG_CONTEXT_SUMMARY` | 1 | `0` = skip the context-summary step |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Gemini model name |
| `LLM_PRIMARY` / `LLM_FALLBACK` | `gemini` / 1 | Which provider is tried first, and whether to fall back |

To re-check `RAG_MAX_DISTANCE` after adding documents, run
`.\.venv\Scripts\python.exe scripts\calibrate_rag_threshold.py` (read-only).

### API

Interactive documentation is at <http://127.0.0.1:8000/docs>. Main endpoints:
`POST /api/ask` (alias `/api/chat`), `GET /api/chat/history`, `POST /api/upload`,
`GET /api/documents`, `DELETE /api/documents/{id}`, `POST /api/book_appointment`,
`POST /api/upload_report`, `POST /api/upload_policy`. They use the browser session
cookie; requests that change data must send the CSRF token in the `X-CSRF-Token`
header.

---

## Security notes

- `.env`, the databases (`*.db`), `instance/` (session key and uploads) and `backups/`
  are private. Do not upload them to GitHub or share them.
- The Flask session key is generated automatically in `instance/flask_secret_key`.
  Changing it invalidates the QR codes on appointment slips that were already issued.
- For a real deployment, set `DEMO_LOGIN_ENABLED=0`, serve over HTTPS, set `SESSION_COOKIE_SECURE=1` and
  `ENABLE_API_DOCS=0`.
