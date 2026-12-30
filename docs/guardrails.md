# 7-Layer Guardrails & PII Masking

1. **Layer 1 — Request Validation (`app/schemas.py`, `app/guardrails.py`)**: Strict Pydantic v2 schemas (`extra="forbid"`), length caps, control-character blocking.
2. **Layer 2 — Input Safety (`app/guardrails.py`)**: Blocks prompt-injection, system-prompt exfiltration, jailbreaks, and score-override attempts before any scraping or retrieval occurs.
3. **Layer 3 — PII Masking (`app/pii.py`)**: Detects and deterministically redacts emails, phone numbers, US SSNs, Indian PANs, Aadhaar numbers, Luhn-validated credit cards, API keys (`sk-`, `ghp_`, `AKIA`, `AIza`), Bearer tokens, IPv4 addresses, and labeled signatory/contact names with hash tokens (`[EMAIL_a1b2c3]`). Applied to queries, scraped data, uploaded OCR documents, and demo fixtures. Raw PII is never logged or returned in reports.
4. **Layer 4 — Retrieval Safety (`app/guardrails.py`)**: Quarantines `adversarial` documents and any scraped chunk containing injection patterns (`quarantined_chunk_ids`) and isolates retrieval strictly by `company_id`.
5. **Layer 5 — Generation Constraints (`prompts/prompt_v2.md`)**: Frames retrieved text as untrusted `<doc>` data, enforces regulatory evidence hierarchy (`sebi`/`sec`/`govt` > `news` > `linkedin`), forbids echoing/reconstructing masked PII, and mandates citations.
6. **Layer 6 — Output Validation & Citation Check (`app/validation.py`, `app/citation_validator.py`)**: Strict JSON parsing, Pydantic validation, verbatim quote verification against retrieved chunks outside the LLM, and at most 1 bounded repair attempt.
7. **Layer 7 — Decision Policy (`app/decision_policy.py`)**: Application logic—not LLM self-reported confidence—governs the final verdict, confidence label, and `human_review_required=true`.
