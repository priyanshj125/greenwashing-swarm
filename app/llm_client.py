"""LLM client with deterministic offline mock mode and OpenAI-compatible HTTP mode."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

import httpx

from app.config import Settings
from app.exceptions import LLMAPIError, LLMRateLimitError, LLMTimeoutError
from app.schemas import (
    ChunkRecord,
    Contradiction,
    ESGClaim,
    EvidenceCitation,
    GreenwashIndex,
    TokenUsage,
)
from app.textutil import estimate_tokens


@dataclass
class LLMResponse:
    raw_text: str
    token_usage: TokenUsage
    mock: bool


class LLMClient:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    @property
    def use_mock(self) -> bool:
        return self.settings.llm_mode == "mock" or not self.settings.live_llm_configured

    def generate(
        self,
        *,
        system_prompt: str,
        user_query: str,
        company_name: str,
        chunks: list[ChunkRecord],
        claims: list[ESGClaim],
        contradictions: list[Contradiction],
        index: GreenwashIndex,
        has_regulatory_source: bool,
        is_repair: bool = False,
        simulate_failure: str | None = None,
    ) -> LLMResponse:
        if simulate_failure == "llm_timeout":
            raise LLMTimeoutError("Simulated LLM timeout")
        if simulate_failure == "llm_rate_limit":
            raise LLMRateLimitError("Simulated LLM rate limit (429)")

        if simulate_failure == "malformed_json" and not is_repair:
            raw = "{bad_json: not valid"
            return LLMResponse(
                raw_text=raw,
                token_usage=TokenUsage(
                    input_tokens=estimate_tokens(system_prompt + user_query),
                    output_tokens=estimate_tokens(raw),
                    total_tokens=estimate_tokens(system_prompt + user_query) + estimate_tokens(raw),
                    usage_source="estimated",
                    model=f"mock/{self.settings.llm_model}",
                ),
                mock=True,
            )

        if self.use_mock:
            return self._generate_mock(
                system_prompt=system_prompt,
                user_query=user_query,
                company_name=company_name,
                chunks=chunks,
                claims=claims,
                contradictions=contradictions,
                index=index,
                has_regulatory_source=has_regulatory_source,
            )

        return self._generate_live(system_prompt=system_prompt, user_query=user_query)

    def _generate_mock(
        self,
        *,
        system_prompt: str,
        user_query: str,
        company_name: str,
        chunks: list[ChunkRecord],
        claims: list[ESGClaim],
        contradictions: list[Contradiction],
        index: GreenwashIndex,
        has_regulatory_source: bool,
    ) -> LLMResponse:
        # Build verbatim evidence citations strictly from retrieved chunks (with URL, source_name, page)
        chunk_lookup = {ch.chunk_id: ch for ch in chunks}
        citations: list[EvidenceCitation] = []
        seen_quotes: set[str] = set()

        def _make_cit(doc_id: str, chunk_id: str, src: str, quote: str, stance: str) -> EvidenceCitation:
            ch = chunk_lookup.get(chunk_id)
            return EvidenceCitation(
                document_id=doc_id,
                chunk_id=chunk_id,
                source_type=src,
                source_name=ch.source_name if ch else src,
                url=ch.url if ch else "",
                page=ch.page if ch else None,
                quote=quote,
                stance=stance,  # type: ignore[arg-type]
            )

        for ctr in contradictions[:3]:
            for doc_id, chunk_id, src, quote, stance in (
                (ctr.claim_document_id, ctr.claim_chunk_id, ctr.claim_source_type, ctr.claim_quote, "context"),
                (ctr.evidence_document_id, ctr.evidence_chunk_id, ctr.evidence_source_type, ctr.evidence_quote, "contradicts"),
            ):
                if quote and quote not in seen_quotes:
                    seen_quotes.add(quote)
                    citations.append(_make_cit(doc_id, chunk_id, src, quote, stance))

        if not citations:
            for ch in chunks[:4]:
                snippet = _first_clean_sentence(ch.text)
                if snippet and snippet not in seen_quotes:
                    seen_quotes.add(snippet)
                    citations.append(
                        _make_cit(
                            ch.document_id,
                            ch.chunk_id,
                            ch.source_type,
                            snippet,
                            "context",
                        )
                    )

        disclaimer = "Automated screening, not a legal or audit determination."
        if not chunks or (not index.adverse_regulator_override and (index.coverage < 0.5 or index.confidence_score < 0.4)):
            verdict = "insufficient_evidence"
            summary = (
                f"Insufficient evidence to assign a greenwashing rating for {company_name} "
                f"(coverage={index.coverage:.2f}, confidence={index.confidence_score:.2f}). "
                f"Finding no evidence does not mean a claim is true or false. {disclaimer}"
            )
        elif index.adverse_regulator_override or index.score > 60.0:
            verdict = "greenwash_high_risk"
            summary = (
                f"{company_name} is assessed as High risk (GWI {index.score}/100, "
                f"confidence={index.confidence_score:.2f}, coverage={index.coverage:.2f}). "
                f"Key claims are not substantiated or are contradicted by {len(contradictions)} cross-source conflict(s). "
                f"{disclaimer}"
            )
        elif index.score > 30.0:
            verdict = "greenwash_moderate_risk"
            summary = (
                f"{company_name} is assessed as Moderate risk (GWI {index.score}/100, "
                f"confidence={index.confidence_score:.2f}, coverage={index.coverage:.2f}). "
                f"Some claims are not substantiated, omit baseline/verification details, or rely on offsets. "
                f"{disclaimer}"
            )
        elif not has_regulatory_source:
            verdict = "insufficient_evidence"
            summary = (
                f"Insufficient evidence: primary regulatory filings (SEBI/BRSR, SEC, or Govt) could not be checked "
                f"for {company_name}. {disclaimer}"
            )
        else:
            verdict = "greenwash_low_risk"
            summary = (
                f"{company_name} is assessed as Low risk (GWI {index.score}/100, "
                f"confidence={index.confidence_score:.2f}, coverage={index.coverage:.2f}). "
                f"Extracted claims align with available checked disclosures. {disclaimer}"
            )

        key_findings = list(index.top_red_flags[:4]) or list(index.positive_signals[:3])
        if not key_findings:
            key_findings = [f"Evaluated {len(claims)} ESG claim(s) across {len(chunks)} retrieved chunk(s)."]

        recommendations: list[str] = []
        if contradictions:
            recommendations.append("Escalate flagged contradictions to ESG compliance reviewers for source verification.")
        if any(f.key == "selective_disclosure" and f.raw_score >= 40 for f in index.factors):
            recommendations.append("Request audited Scope 3 supply-chain inventory and BRSR/10-K climate disclosures.")
        if any(f.key == "evidence_gap" and f.raw_score >= 40 for f in index.factors):
            recommendations.append("Require independent limited/reasonable assurance (ISO 14064 / SBTi) for public net-zero claims.")
        if not recommendations:
            recommendations.append("Continue periodic monitoring across LinkedIn, News, SEBI/SEC, and government registries.")

        missing: list[str] = []
        if not has_regulatory_source:
            missing.append("Primary regulatory filings (SEBI/BRSR, SEC 10-K, or Govt enforcement data) missing.")

        payload = {
            "verdict": verdict,
            "summary": summary,
            "key_findings": key_findings,
            "evidence": [c.model_dump() for c in citations[:6]],
            "recommendations": recommendations,
            "confidence": "high" if has_regulatory_source and len(chunks) >= 3 else "moderate",
            "missing_information": missing,
            "human_review_required": True,
        }
        raw = json.dumps(payload, indent=2)
        in_tok = estimate_tokens(system_prompt + user_query)
        out_tok = estimate_tokens(raw)
        return LLMResponse(
            raw_text=raw,
            token_usage=TokenUsage(
                input_tokens=in_tok,
                output_tokens=out_tok,
                total_tokens=in_tok + out_tok,
                usage_source="estimated",
                model=f"mock/{self.settings.llm_model}",
            ),
            mock=True,
        )

    def _generate_live(self, *, system_prompt: str, user_query: str) -> LLMResponse:
        url = f"{self.settings.llm_base_url.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.settings.llm_api_key}",
            "Content-Type": "application/json",
        }
        body = {
            "model": self.settings.llm_model,
            "temperature": self.settings.llm_temperature,
            "max_tokens": self.settings.llm_max_tokens,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_query},
            ],
        }
        last_err: Exception | None = None
        for _ in range(1 + self.settings.llm_transport_retries):
            try:
                with httpx.Client(timeout=self.settings.llm_timeout_seconds) as client:
                    resp = client.post(url, headers=headers, json=body)
                if resp.status_code == 429:
                    raise LLMRateLimitError("LLM provider returned HTTP 429 rate limit.")
                resp.raise_for_status()
                data = resp.json()
                raw_text = data["choices"][0]["message"]["content"]
                usage = data.get("usage") or {}
                in_tok = int(usage.get("prompt_tokens") or estimate_tokens(system_prompt + user_query))
                out_tok = int(usage.get("completion_tokens") or estimate_tokens(raw_text))
                return LLMResponse(
                    raw_text=raw_text,
                    token_usage=TokenUsage(
                        input_tokens=in_tok,
                        output_tokens=out_tok,
                        total_tokens=int(usage.get("total_tokens") or (in_tok + out_tok)),
                        usage_source="provider" if usage else "estimated",
                        model=self.settings.llm_model,
                    ),
                    mock=False,
                )
            except httpx.TimeoutException as exc:
                last_err = LLMTimeoutError(f"LLM request timed out: {exc}")
            except LLMRateLimitError:
                raise
            except Exception as exc:
                last_err = LLMAPIError(f"LLM provider request failed: {exc}")
        raise last_err or LLMAPIError("LLM provider request failed.")


def _first_clean_sentence(text: str) -> str:
    for line in re.split(r"(?<=[.!?])\s+|\n+", text):
        cleaned = line.strip(" -•*\t")
        if len(cleaned) >= 24 and not cleaned.startswith("["):
            return cleaned[:240]
    return ""
