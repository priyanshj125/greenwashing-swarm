"""Latency tracking, observability metrics, and configurable cost estimation."""

from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from typing import Any, Iterator

from app.config import Settings
from app.schemas import TokenUsage


class LatencyTracker:
    def __init__(self) -> None:
        self._start = time.perf_counter()
        self._stages: dict[str, float] = {}

    @contextmanager
    def measure(self, stage: str) -> Iterator[None]:
        t0 = time.perf_counter()
        try:
            yield
        finally:
            elapsed = (time.perf_counter() - t0) * 1000.0
            self._stages[stage] = round(self._stages.get(stage, 0.0) + elapsed, 2)

    def breakdown(self) -> tuple[dict[str, float], float]:
        total = round((time.perf_counter() - self._start) * 1000.0, 2)
        return dict(self._stages), total


def estimate_cost(usage: TokenUsage, settings: Settings) -> tuple[float, str]:
    cost = (
        (usage.input_tokens / 1_000_000.0) * settings.price_input_per_million
        + (usage.output_tokens / 1_000_000.0) * settings.price_output_per_million
    )
    return round(cost, 6), settings.price_label


class MetricsCollector:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.total_requests = 0
        self.verdict_counts: dict[str, int] = {}
        self.failure_counts: dict[str, int] = {}
        self.latencies_ms: list[float] = []
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_pii_redactions = 0
        self.total_quarantined_chunks = 0
        self.total_estimated_cost = 0.0

    def record(
        self,
        *,
        verdict: str,
        latency_ms: float,
        failure_category: str | None,
        token_usage: TokenUsage,
        estimated_cost: float,
        pii_redactions: int,
        quarantined_count: int,
    ) -> None:
        with self._lock:
            self.total_requests += 1
            self.verdict_counts[verdict] = self.verdict_counts.get(verdict, 0) + 1
            if failure_category:
                self.failure_counts[failure_category] = self.failure_counts.get(failure_category, 0) + 1
            self.latencies_ms.append(latency_ms)
            if len(self.latencies_ms) > 500:
                self.latencies_ms = self.latencies_ms[-500:]
            self.total_input_tokens += token_usage.input_tokens
            self.total_output_tokens += token_usage.output_tokens
            self.total_estimated_cost += estimated_cost
            self.total_pii_redactions += pii_redactions
            self.total_quarantined_chunks += quarantined_count

    def snapshot(self, settings: Settings) -> dict[str, Any]:
        with self._lock:
            lats = sorted(self.latencies_ms)
            scenario_cost = settings.scenario_analyses * (
                (settings.scenario_input_tokens / 1_000_000.0) * settings.price_input_per_million
                + (settings.scenario_output_tokens / 1_000_000.0) * settings.price_output_per_million
            )
            return {
                "total_requests": self.total_requests,
                "verdict_counts": dict(self.verdict_counts),
                "failure_counts": dict(self.failure_counts),
                "latency_ms": {
                    "avg": round(sum(lats) / len(lats), 2) if lats else 0.0,
                    "p50": _percentile(lats, 50),
                    "p95": _percentile(lats, 95),
                    "max": round(max(lats), 2) if lats else 0.0,
                },
                "tokens": {
                    "input": self.total_input_tokens,
                    "output": self.total_output_tokens,
                    "total": self.total_input_tokens + self.total_output_tokens,
                },
                "safety": {
                    "total_pii_redactions": self.total_pii_redactions,
                    "total_quarantined_chunks": self.total_quarantined_chunks,
                },
                "estimated_cost_usd": round(self.total_estimated_cost, 6),
                "cost_basis": settings.price_label,
                "monthly_projection": {
                    "analyses": settings.scenario_analyses,
                    "input_tokens_per_analysis": settings.scenario_input_tokens,
                    "output_tokens_per_analysis": settings.scenario_output_tokens,
                    "estimated_monthly_usd": round(scenario_cost, 2),
                },
            }


def _percentile(sorted_vals: list[float], pct: int) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(round((pct / 100.0) * (len(sorted_vals) - 1)))))
    return round(sorted_vals[idx], 2)
