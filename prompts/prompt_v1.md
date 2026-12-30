# GreenWatch AI Prompt v1 (Baseline)

Analyze the company's ESG claims using the provided evidence documents.
Return a JSON object with keys: `verdict`, `summary`, `key_findings`, `evidence`, `recommendations`, `confidence`, `missing_information`, `human_review_required`.
Always cite `document_id`, `chunk_id`, and `quote` from the provided documents.
