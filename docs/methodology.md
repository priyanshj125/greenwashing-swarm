# Greenwashing Index: Deterministic Scoring Methodology

> **Design rule**: The LLM extracts claims and judges evidence. Python computes every number. The same evidence always produces the exact same score.  
> **Disclaimer**: Automated screening, not a legal or audit determination. Weights and thresholds are starting heuristics — tune on 15–20 companies with known outcomes.

## Formulas

1. **Evidence Weight**: `w = tier × relevance × 0.5^(age_years / 3)` (undated default `age_years = 3.0`)
   - `regulator` (decided finding/order): `1.0`
   - `verified` (independent assurance of specific metric): `0.9`
   - `news` (established news, NGO, allegation/pending notice): `0.7`
   - `company` (unassured company material — **contradiction only, never support**): `0.3`
   - `social` (at most **one item per claim per stance**): `0.2`
   - Cluster deduplication: repeated copies of one `cluster_id` count once using `max(w)`.

2. **Contradiction Probability (per claim)**: `p = (C + 0.5) / (S + C + 1)` (Laplace prior `0.5` when no evidence).

3. **Vagueness (per claim)**: `V = missing_items / 5` over `{number, baseline, target_year, scope, verification}`.

4. **Claim Risk**: `R = 100 × (0.7p + 0.3V)`.

5. **Greenwashing Index (GWI)**: `GWI = Σ(m × R) / Σm`, where materiality `m` is `3` (emissions/net zero), `2` (product/operations/energy/water/waste), `1` (general).

## Source Coverage & Confidence

- Category weights: `regulator: 0.35`, `verified: 0.30`, `news: 0.25`, `social: 0.10`.
- Status per category: `ok` (searched, even if empty), `failed` (timeout/block/error — lowers coverage), `na` (inapplicable — removed & weights rescaled).
- `strength_per_claim = min(1, (S + C) / 2)`.
- `confidence = 0.5 × coverage + 0.5 × strength`.

## Ordered Verdict Rules

1. Adverse decided `regulator` finding (`stance < 0`, `relevance >= 0.7`) on any claim with `m = 3` → **High risk** (`GWI >= 70`).
2. `coverage < 0.5` or `confidence < 0.4` → **Insufficient evidence**.
3. `GWI > 60` → **High risk**.
4. `GWI > 30` → **Moderate risk**.
5. Otherwise → **Low risk**.
