from __future__ import annotations

from dataclasses import dataclass
from math import log2
from typing import Mapping, Sequence

from .core import AdaptiveReranker, Candidate, ContextClass, QueryContext


@dataclass(frozen=True)
class QueryDocumentJudgment:
    """A context-conditioned relevance label for one query-document pair."""

    candidate_id: str
    relevance: float
    context_fit: float | None = None


@dataclass(frozen=True)
class JudgedQuery:
    query: str
    candidates: Sequence[Candidate]
    judgments: Sequence[QueryDocumentJudgment]
    context: ContextClass | None = None


@dataclass(frozen=True)
class RankingMetrics:
    ndcg: float
    mrr: float
    context_fit_at_k: float
    judged_at_k: int


@dataclass(frozen=True)
class EvaluationReport:
    adaptive: RankingMetrics
    semantic_baseline: RankingMetrics
    balanced_baseline: RankingMetrics

    @property
    def adaptive_lift_over_semantic(self) -> float:
        return self.adaptive.ndcg - self.semantic_baseline.ndcg

    @property
    def adaptive_lift_over_balanced(self) -> float:
        return self.adaptive.ndcg - self.balanced_baseline.ndcg


class RerankEvaluator:
    """Evaluate whether adaptive ranking improves context-conditioned relevance."""

    def __init__(self, reranker: AdaptiveReranker) -> None:
        self.reranker = reranker

    def evaluate(self, queries: Sequence[JudgedQuery], *, k: int = 10) -> EvaluationReport:
        adaptive_rows: list[RankingMetrics] = []
        semantic_rows: list[RankingMetrics] = []
        balanced_rows: list[RankingMetrics] = []

        for judged_query in queries:
            judgment_map = {
                judgment.candidate_id: judgment for judgment in judged_query.judgments
            }
            context = self._forced_context(judged_query)

            adaptive = self.reranker.rerank(
                judged_query.query,
                judged_query.candidates,
                top_k=k,
                context=context,
            )
            balanced = self.reranker.rerank(
                judged_query.query,
                judged_query.candidates,
                top_k=k,
                context=QueryContext(ContextClass.BALANCED, 1.0, ()),
            )
            semantic = sorted(
                judged_query.candidates,
                key=lambda candidate: (-candidate.semantic_score, candidate.id),
            )[:k]

            adaptive_rows.append(
                ranking_metrics(
                    [row.candidate.id for row in adaptive],
                    judgment_map,
                    k,
                )
            )
            balanced_rows.append(
                ranking_metrics(
                    [row.candidate.id for row in balanced],
                    judgment_map,
                    k,
                )
            )
            semantic_rows.append(
                ranking_metrics(
                    [candidate.id for candidate in semantic],
                    judgment_map,
                    k,
                )
            )

        return EvaluationReport(
            adaptive=average_metrics(adaptive_rows),
            semantic_baseline=average_metrics(semantic_rows),
            balanced_baseline=average_metrics(balanced_rows),
        )

    def _forced_context(self, judged_query: JudgedQuery) -> QueryContext | None:
        if judged_query.context is None:
            return None
        return QueryContext(judged_query.context, 1.0, ())


def ranking_metrics(
    ranked_ids: Sequence[str],
    judgments: Mapping[str, QueryDocumentJudgment],
    k: int,
) -> RankingMetrics:
    visible_ids = list(ranked_ids[:k])
    gains = [max(judgments.get(candidate_id, _ZERO).relevance, 0.0) for candidate_id in visible_ids]
    ideal_gains = sorted(
        (max(judgment.relevance, 0.0) for judgment in judgments.values()),
        reverse=True,
    )[:k]

    ndcg = dcg(gains) / dcg(ideal_gains) if ideal_gains else 0.0
    mrr = reciprocal_rank(visible_ids, judgments)
    context_fits = [
        judgments[candidate_id].context_fit
        for candidate_id in visible_ids
        if candidate_id in judgments and judgments[candidate_id].context_fit is not None
    ]
    context_fit_at_k = sum(context_fits) / len(context_fits) if context_fits else 0.0
    judged_at_k = sum(1 for candidate_id in visible_ids if candidate_id in judgments)
    return RankingMetrics(ndcg, mrr, context_fit_at_k, judged_at_k)


def dcg(gains: Sequence[float]) -> float:
    return sum(gain / log2(index + 2) for index, gain in enumerate(gains))


def reciprocal_rank(
    ranked_ids: Sequence[str],
    judgments: Mapping[str, QueryDocumentJudgment],
) -> float:
    for index, candidate_id in enumerate(ranked_ids, start=1):
        if judgments.get(candidate_id, _ZERO).relevance > 0:
            return 1.0 / index
    return 0.0


def average_metrics(rows: Sequence[RankingMetrics]) -> RankingMetrics:
    if not rows:
        return RankingMetrics(0.0, 0.0, 0.0, 0)
    return RankingMetrics(
        ndcg=sum(row.ndcg for row in rows) / len(rows),
        mrr=sum(row.mrr for row in rows) / len(rows),
        context_fit_at_k=sum(row.context_fit_at_k for row in rows) / len(rows),
        judged_at_k=round(sum(row.judged_at_k for row in rows) / len(rows)),
    )


_ZERO = QueryDocumentJudgment(candidate_id="", relevance=0.0, context_fit=0.0)
