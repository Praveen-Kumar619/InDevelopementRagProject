# Project Demonstration Guide & Screenshot Checklist

Use this guide for a concise **3–5 minute live demonstration** of the local Enterprise Agentic RAG Platform. Never expose real `.env` secrets, JWT tokens, or personal documents during demos or screenshots.

---

## 1. Pre-Demo Preparation

1. Confirm containers are running and healthy:
   ```powershell
   docker compose --profile app ps
   ```
2. Confirm `/health/ready` returns `"status": "ready"` at http://127.0.0.1:8000/health/ready.
3. Keep the fictional demo PDF ready: `data/processed/acme_hr_policy_2027.pdf` (2 pages, `.gitignore`d).
   - **Page 1 facts:** 24 paid annual leave days (2.0/month, 14-day notice for >5 days); 1,200 EUR home office stipend after 90-day probation.
   - **Page 2 facts:** Max 5 carried-forward leave days (expire April 1); WireGuard VPN SLA of 15 min response / 60 min RTO.
4. Use your locally generated demo password (do **not** hardcode or commit it in Git).

---

## 2. 3–5 Minute Demo Script

| Time | Step | What to Show / Say | Expected Behaviour |
|---|---|---|---|
| 0:00–0:30 | **Problem** | Explain why enterprise search needs more than keyword lookup or an ungrounded chatbot (hallucinations, stale answers, private documents, access control). | Clear framing. |
| 0:30–0:50 | **Login** | Open http://127.0.0.1:5173 and log in as `manager@acme.local` (`acme-corp`). | Lands on workspace with `document_manager` permissions. |
| 0:50–1:20 | **Upload & Ingest** | Go to Documents, upload `acme_hr_policy_2027.pdf`, and show the background ingestion job completing. | Document transitions to completed and is indexed with physical page provenance. |
| 1:20–1:55 | **Grounded Answer** | Ask: *"How many annual leave days do employees receive and what is the home office stipend?"* | Returns **24 days** and **1,200 EUR** with `[S1]` citation pointing to **Page 1**. |
| 1:55–2:15 | **Citation Viewer** | Click the citation chip to inspect the exact source excerpt and physical page metadata. | Shows `page 1` and matching policy text. |
| 2:15–2:45 | **Follow-Up Memory** | Ask: *"Can those unused days be carried forward, and when do they expire?"* | Resolves *"those"* from conversation history and cites **5 days** / **April 1** on **Page 2**. |
| 2:45–3:10 | **Safe Abstention** | Ask: *"What is the company's international relocation budget?"* | Abstains cleanly with insufficient-evidence status (0 fabricated citations). |
| 3:10–3:45 | **Access Isolation** | Sign out, log in as `employee@acme.local` (`acme-corp`), and check Documents + ask about the stipend. | Document is **invisible** and answer abstains until explicitly granted via ACL. |
| 3:45–4:15 | **Evaluation / Admin** | Show the Evaluation / Admin view (if logged in as `admin@acme.local` or `auditor@acme.local`). | Displays real benchmark artifacts and security audit events. |
| 4:15–4:45 | **Architecture & Local Stack** | Briefly highlight Docker Compose (`rag_frontend`, `rag_backend`, `rag_pgvector`, host Ollama), 3 DB roles, and LangGraph. | Shows engineering depth without cloud lock-in. |

### Backup Steps if Local CPU Inference Is Slow
- Pre-run one warm-up query before presenting so Ollama keeps `llama3:latest` loaded in memory.
- Keep `RAG_EXECUTION_PROFILE=fast_local` (default) during live demos.
- If a live turn exceeds comfort time, switch briefly to the Evaluation view or Swagger UI (`/docs`) while the request finishes.

---

## 3. Manual Screenshot Checklist

Actual desktop browser screenshots have not been captured automatically. After taking clean screenshots with fictional demo data, save them in `docs/assets/screenshots/` and embed selected ones in [README.md](../README.md#application-screenshots):

- [ ] `01_login.png` — Login screen (ensure password field is masked)
- [ ] `02_document_upload.png` — Upload screen with `acme_hr_policy_2027.pdf`
- [ ] `03_ingestion_complete.png` — Document list showing completed ingestion status
- [ ] `04_grounded_answer_citations.png` — Chat answer showing 24 days / 1,200 EUR + citation chip
- [ ] `05_citation_viewer.png` — Expanded source excerpt showing physical Page 1 provenance
- [ ] `06_followup_conversation.png` — Multi-turn follow-up resolving *"those unused days"*
- [ ] `07_abstention.png` — Unsupported question returning safe abstention
- [ ] `08_employee_isolation.png` — `employee@acme.local` unable to see restricted document
- [ ] `09_admin_or_acl.png` — Document ACL / role management view
- [ ] `10_evaluation_dashboard.png` — Evaluation metrics / benchmark view

**Safety check before committing screenshots:** Confirm no passwords, JWT tokens, `.env` values, or personal files appear in any image.

