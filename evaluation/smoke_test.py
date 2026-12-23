"""End-to-end smoke test over HTTP (Phase 15).

Run it ONLY against an isolated server that uses copies of the databases, e.g.:
    set USERS_DB_PATH=<copy>\\users.db & set APPOINTMENTS_DB_PATH=<copy>\\appointments.db
    set RESEARCH_INDEX_DIR=<copy>\\research_faiss
    .venv\\Scripts\\python.exe -m uvicorn main:app --port 8150
    .venv\\Scripts\\python.exe evaluation\\smoke_test.py --base http://127.0.0.1:8150 --users-db <copy>\\users.db

It creates two accounts in that copy, books an appointment, verifies the QR token as
admin, assigns the clinician role through the admin route, imports PubMed records into
the copy's research index, and asks chat / research / clinical questions (real LLM calls).
Admin credentials are read from the environment (.env) and never printed.
"""
import argparse
import datetime as dt
import json
import os
import re
import sqlite3
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append({"check": name, "ok": bool(ok), "detail": str(detail)[:300]})
    print(("PASS " if ok else "FAIL ") + name + (f" — {detail}" if detail else ""))
    return ok


def token_from(html, pattern=r'name="csrf_token" value="([^"]+)"'):
    match = re.search(pattern, html)
    return match.group(1) if match else ""


def signup_and_login(base, username, password):
    s = requests.Session()
    page = s.get(f"{base}/signup").text
    s.post(f"{base}/signup", data={"fullname": username.replace(".", " ").title(), "mobile": "9000000000",
                                   "username": username, "password": password,
                                   "csrf_token": token_from(page)})
    page = s.get(f"{base}/login").text
    r = s.post(f"{base}/login", data={"username": username, "password": password,
                                      "csrf_token": token_from(page)})
    return s, r


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="http://127.0.0.1:8150")
    p.add_argument("--users-db", required=True, help="the COPY of users.db the test server uses")
    p.add_argument("--out", default=str(ROOT / "evaluation/results/smoke_test.json"))
    a = p.parse_args()
    base = a.base
    if Path(a.users_db).resolve() == (ROOT / "users.db").resolve():
        sys.exit("Refusing to run against the live users.db")

    # --- Patient account, password hashing ---------------------------------
    patient, r = signup_and_login(base, "smoke.patient", "Smoke-Test-2026")
    check("patient signup + login", "/dashboard" in r.url or r.url.rstrip("/").endswith("/chat"), r.url)
    row = sqlite3.connect(a.users_db).execute(
        "SELECT password, role FROM users WHERE username='smoke.patient'").fetchone()
    check("password stored hashed", row and row[0].startswith(("scrypt:", "pbkdf2:")), (row or [""])[0][:7])
    check("default role patient", row and row[1] == "patient", row and row[1])
    dash = patient.get(f"{base}/dashboard").text
    check("dashboard shows research link", 'href="/research"' in dash)
    check("dashboard hides clinical link for patient", 'href="/clinical"' not in dash)
    hdr = patient.get(f"{base}/dashboard").headers
    check("security headers", "Content-Security-Policy" in hdr and hdr.get("X-Frame-Options") == "DENY",
          {k: hdr.get(k) for k in ("X-Frame-Options", "X-Content-Type-Options")})

    # --- Booking + QR ---------------------------------------------------------
    page = patient.get(f"{base}/appointment").text
    day = dt.date.today() + dt.timedelta(days=1)
    while day.weekday() == 6:
        day += dt.timedelta(days=1)
    slots = patient.post(f"{base}/appointment", data={"doctor": "Cardiology", "date": day.isoformat(),
                                                      "csrf_token": token_from(page)}).text
    slot = re.search(r'<option value="(\d{2}:\d{2})"', slots)
    booked = patient.post(f"{base}/book_slot", data={"doctor": "Cardiology", "date": day.isoformat(),
                                                     "time": slot.group(1) if slot else "10:00",
                                                     "csrf_token": token_from(slots) or token_from(page)},
                          allow_redirects=False)
    token = re.search(r"booked_token=([A-Za-z0-9-]+)", booked.headers.get("Location", ""))
    check("appointment booked", token is not None, booked.status_code)
    apt = sqlite3.connect(a.users_db.replace("users.db", "appointments.db")).execute(
        "SELECT id, status FROM appointments WHERE username='smoke.patient' ORDER BY id DESC").fetchone()
    slip = patient.get(f"{base}/download_slip/{apt[0]}") if apt else None
    check("slip PDF with QR downloads", slip is not None and slip.headers.get("Content-Type", "").startswith(
        "application/pdf") and len(slip.content) > 2000, slip and len(slip.content))

    # --- Admin -----------------------------------------------------------------
    admin = requests.Session()
    page = admin.get(f"{base}/login").text
    r = admin.post(f"{base}/admin_login", data={"admin_user": os.getenv("ADMIN_USERNAME", ""),
                                                "admin_pass": os.getenv("ADMIN_PASSWORD", ""),
                                                "csrf_token": token_from(page)})
    check("admin login", "admin_dashboard" in r.url, r.url)
    admin_html = r.text
    admin_token = token_from(admin_html)
    check("admin nav has research library", 'href="/admin/research"' in admin_html)
    if token:
        verify = admin.post(f"{base}/admin/verify", data={"code": token.group(1), "csrf_token": admin_token}).text
        check("admin verifies booking token", "smoke.patient" in verify and "Cardiology" in verify)
        bad = admin.post(f"{base}/admin/verify", data={"code": "SUN-FAKE-0000", "csrf_token": admin_token}).text
        check("admin rejects unknown token", "smoke.patient" not in bad)
    check("patient cannot open admin dashboard",
          patient.get(f"{base}/admin_dashboard", allow_redirects=False).status_code in (302, 403))

    # --- Clinician role assigned by admin ------------------------------------------
    clinician, _ = signup_and_login(base, "smoke.clinician", "Smoke-Test-2026")
    r = admin.post(f"{base}/admin/users/smoke.clinician/role", data={"role": "clinician", "csrf_token": admin_token})
    role = sqlite3.connect(a.users_db).execute(
        "SELECT role FROM users WHERE username='smoke.clinician'").fetchone()[0]
    check("admin assigns clinician role", role == "clinician", role)
    check("patient blocked from /clinical", patient.get(f"{base}/clinical").status_code == 403)
    check("clinician opens /clinical", clinician.get(f"{base}/clinical").status_code == 200)

    # --- Research library: PubMed preview/import ---------------------------------
    research_admin = admin.get(f"{base}/admin/research").text
    rtoken = token_from(research_admin)
    check("admin research page", "PubMed" in research_admin and bool(rtoken))
    preview = admin.post(f"{base}/admin/research/pubmed/search",
                         data={"term": "salt substitute blood pressure randomized trial", "retmax": "5",
                               "csrf_token": rtoken}).text
    pmids = sorted(set(re.findall(r'name="pmids" value="(\d+)"', preview)))
    in_library = len(re.findall(r'badge badge-plain">in library<', preview))
    check("PubMed search preview", len(pmids) + in_library > 0,
          f"importable={pmids} already_in_library={in_library}")
    imported = admin.post(f"{base}/admin/research/pubmed/import",
                          data={"pmids": pmids[:5], "csrf_token": token_from(preview) or rtoken}).text
    count = sqlite3.connect(a.users_db).execute(
        "SELECT count(*) FROM research_documents WHERE status='approved'").fetchone()[0]
    check("PubMed records imported into copy" if pmids else "PubMed results already in library",
          count > 0, count)

    # --- Chat routes (real LLM) ----------------------------------------------------
    chat = patient.get(f"{base}/chat").text
    patient.headers["X-CSRF-Token"] = token_from(chat, r'name="csrf-token" content="([^"]+)"')
    asks = {
        "hospital": "What are the ICU visiting hours?",
        "general": "What is hypertension?",
        "research": "Do salt substitutes lower blood pressure according to research?",
        "clinical_as_patient": "Summarize clinical guideline evidence on statins for primary prevention.",
    }
    for name, question in asks.items():
        r = patient.post(f"{base}/api/ask", json={"question": question}, timeout=180)
        body = r.json() if r.headers.get("Content-Type", "").startswith("application/json") else {}
        check(f"chat {name}", r.status_code == 200 and body.get("answer"),
              {"status": r.status_code, "label": body.get("source_label") or body.get("label"),
               "sources": len(body.get("sources") or []), "context_mode": body.get("context_mode")})
        RESULTS[-1]["answer"] = (body.get("answer") or "")[:500]
    check("chat clinical blocked for patient", "clinician" in RESULTS[-1]["answer"].lower())

    page = patient.get(f"{base}/research").text
    r = patient.post(f"{base}/research", data={"question": "Do salt substitutes lower blood pressure?",
                                                "csrf_token": token_from(page)}, timeout=180)
    check("research page answer with PubMed citation", r.status_code == 200 and "PMID" in r.text)

    page = clinician.get(f"{base}/clinical").text
    r = clinician.post(f"{base}/clinical", data={"question": "Evidence for salt substitution to lower blood pressure",
                                                 "csrf_token": token_from(page)}, timeout=180)
    review = sqlite3.connect(a.users_db).execute(
        "SELECT id, status FROM evidence_reviews ORDER BY id DESC").fetchone()
    check("clinical summary stored pending review", review and review[1] == "pending_review", review)
    if review:
        page = clinician.get(f"{base}/clinical/reviews").text
        clinician.post(f"{base}/clinical/reviews/{review[0]}", data={
            "decision": "approve", "notes": "Smoke test review", "csrf_token": token_from(page)})
        status = sqlite3.connect(a.users_db).execute(
            "SELECT status, reviewer FROM evidence_reviews WHERE id=?", (review[0],)).fetchone()
        check("clinician approves review", status and status[0] == "approved", status)

    # --- Logout ----------------------------------------------------------------------
    page = patient.get(f"{base}/dashboard").text
    patient.post(f"{base}/logout", data={"csrf_token": token_from(page)})
    check("logout ends session", patient.get(f"{base}/dashboard", allow_redirects=False).status_code == 302)

    Path(a.out).write_text(json.dumps(RESULTS, indent=2), encoding="utf-8")
    passed = sum(r["ok"] for r in RESULTS)
    print(f"\n{passed}/{len(RESULTS)} checks passed")


if __name__ == "__main__":
    main()
