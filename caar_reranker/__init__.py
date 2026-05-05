"""Context-aware adaptive reranking.

This package implements a small, deterministic CAAR-style reranker:
classify query context, extract lightweight candidate features, then
adaptively reweight the existing retrieval candidates.
"""

from .core import (
    AdaptiveReranker,
    Candidate,
    ContextClass,
    QueryContext,
    QueryContextClassifier,
    RankedCandidate,
    RerankWeights,
)
from .evaluation import EvaluationReport, JudgedQuery, QueryDocumentJudgment, RerankEvaluator

__all__ = [
    "AdaptiveReranker",
    "Candidate",
    "ContextClass",
    "QueryContext",
    "QueryContextClassifier",
    "RankedCandidate",
    "RerankWeights",
    "EvaluationReport",
    "JudgedQuery",
    "QueryDocumentJudgment",
    "RerankEvaluator",
]
