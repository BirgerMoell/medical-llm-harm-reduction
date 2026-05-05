from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from enum import Enum
from math import exp, log1p
import re
from typing import Any, Iterable, Mapping, Sequence


TOKEN_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9_+-]*")
YEAR_RE = re.compile(r"\b(19|20)\d{2}\b")


class ContextClass(str, Enum):
    """Ranking contexts that change what "relevant" means."""

    BALANCED = "balanced"
    RECENCY = "recency"
    DEPTH = "depth"
    AUTHORITY = "authority"
    EXPLORATION = "exploration"


@dataclass(frozen=True)
class Candidate:
    """A retrieval candidate produced by an upstream retriever."""

    id: str
    text: str
    semantic_score: float
    title: str = ""
    published_at: date | datetime | str | None = None
    source_reputation: float | None = None
    citation_count: int | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class QueryContext:
    context_class: ContextClass
    confidence: float
    matched_terms: tuple[str, ...] = ()


@dataclass(frozen=True)
class RerankWeights:
    semantic: float
    recency: float
    depth: float
    authority: float
    specificity: float
    diversity: float = 0.0


@dataclass(frozen=True)
class RankedCandidate:
    candidate: Candidate
    score: float
    rank: int
    context: QueryContext
    features: Mapping[str, float]
    contributions: Mapping[str, float]


class QueryContextClassifier:
    """A lightweight intent classifier for ranking criteria.

    This is deliberately deterministic. In production, the same interface can
    be backed by a distilled classifier while preserving the reranking layer.
    """

    TERM_SETS: Mapping[ContextClass, tuple[str, ...]] = {
        ContextClass.RECENCY: (
            "latest",
            "recent",
            "new",
            "newest",
            "current",
            "today",
            "this week",
            "this month",
            "update",
            "2023",
            "2024",
            "2025",
            "2026",
        ),
        ContextClass.DEPTH: (
            "mechanism",
            "mechanisms",
            "technical",
            "deep",
            "in depth",
            "quantitative",
            "methodology",
            "implementation",
            "architecture",
            "pathway",
        ),
        ContextClass.AUTHORITY: (
            "evidence",
            "definitive",
            "canonical",
            "guideline",
            "consensus",
            "review",
            "meta-analysis",
            "highly cited",
            "source of truth",
        ),
        ContextClass.EXPLORATION: (
            "overview",
            "compare",
            "options",
            "landscape",
            "survey",
            "map",
            "examples",
            "alternatives",
            "what are",
        ),
    }

    def classify(self, query: str) -> QueryContext:
        normalized = query.casefold()
        hits: dict[ContextClass, list[str]] = {}

        for context_class, terms in self.TERM_SETS.items():
            for term in terms:
                if term in normalized:
                    hits.setdefault(context_class, []).append(term)

        if not hits:
            if YEAR_RE.search(query):
                return QueryContext(ContextClass.RECENCY, 0.62, (YEAR_RE.search(query).group(0),))
            return QueryContext(ContextClass.BALANCED, 0.5, ())

        best_class, best_hits = max(
            hits.items(),
            key=lambda item: (len(item[1]), self._priority(item[0])),
        )
        confidence = min(0.55 + 0.15 * len(best_hits), 0.95)
        return QueryContext(best_class, confidence, tuple(best_hits))

    @staticmethod
    def _priority(context_class: ContextClass) -> int:
        priority = {
            ContextClass.RECENCY: 4,
            ContextClass.DEPTH: 3,
            ContextClass.AUTHORITY: 2,
            ContextClass.EXPLORATION: 1,
            ContextClass.BALANCED: 0,
        }
        return priority[context_class]


class AdaptiveReranker:
    """Context-aware adaptive reranking over an existing candidate set."""

    DEFAULT_WEIGHTS: Mapping[ContextClass, RerankWeights] = {
        ContextClass.BALANCED: RerankWeights(0.48, 0.12, 0.14, 0.14, 0.12),
        ContextClass.RECENCY: RerankWeights(0.32, 0.38, 0.08, 0.08, 0.14),
        ContextClass.DEPTH: RerankWeights(0.30, 0.06, 0.34, 0.10, 0.20),
        ContextClass.AUTHORITY: RerankWeights(0.30, 0.08, 0.10, 0.38, 0.14),
        ContextClass.EXPLORATION: RerankWeights(0.34, 0.10, 0.12, 0.10, 0.14, 0.20),
    }

    DOMAIN_TERMS = {
        "algorithm",
        "analysis",
        "architecture",
        "benchmark",
        "causal",
        "clinical",
        "dataset",
        "evaluation",
        "experimental",
        "inference",
        "mechanism",
        "method",
        "model",
        "pathway",
        "protocol",
        "quantitative",
        "retrieval",
        "statistical",
        "system",
        "technical",
    }

    def __init__(
        self,
        classifier: QueryContextClassifier | None = None,
        weights: Mapping[ContextClass, RerankWeights] | None = None,
        today: date | None = None,
    ) -> None:
        self.classifier = classifier or QueryContextClassifier()
        self.weights = dict(weights or self.DEFAULT_WEIGHTS)
        self.today = today or datetime.now(timezone.utc).date()

    def rerank(
        self,
        query: str,
        candidates: Sequence[Candidate],
        *,
        top_k: int | None = None,
        context: QueryContext | None = None,
    ) -> list[RankedCandidate]:
        if not candidates:
            return []

        query_context = context or self.classifier.classify(query)
        weights = self.weights[query_context.context_class]
        feature_rows = self._extract_features(query, candidates)

        scored = [
            self._score_candidate(candidate, feature_rows[candidate.id], weights, query_context)
            for candidate in candidates
        ]
        scored.sort(key=lambda row: (-row.score, row.candidate.id))

        if weights.diversity > 0:
            scored = self._apply_diversity(query, scored, weights.diversity)

        limit = len(scored) if top_k is None else max(top_k, 0)
        return [
            RankedCandidate(
                candidate=row.candidate,
                score=row.score,
                rank=index + 1,
                context=row.context,
                features=row.features,
                contributions=row.contributions,
            )
            for index, row in enumerate(scored[:limit])
        ]

    def _score_candidate(
        self,
        candidate: Candidate,
        features: Mapping[str, float],
        weights: RerankWeights,
        context: QueryContext,
    ) -> RankedCandidate:
        contributions = {
            "semantic": weights.semantic * features["semantic"],
            "recency": weights.recency * features["recency"],
            "depth": weights.depth * features["depth"],
            "authority": weights.authority * features["authority"],
            "specificity": weights.specificity * features["specificity"],
        }
        score = sum(contributions.values())
        return RankedCandidate(candidate, score, 0, context, dict(features), contributions)

    def _extract_features(
        self,
        query: str,
        candidates: Sequence[Candidate],
    ) -> dict[str, Mapping[str, float]]:
        citations = [candidate.citation_count or 0 for candidate in candidates]
        max_citations = max(citations) if citations else 0
        query_tokens = tokenize(query)

        return {
            candidate.id: {
                "semantic": clamp(candidate.semantic_score),
                "recency": self._recency_score(candidate),
                "depth": self._depth_score(candidate, query_tokens),
                "authority": self._authority_score(candidate, max_citations),
                "specificity": self._specificity_score(candidate, query_tokens),
            }
            for candidate in candidates
        }

    def _recency_score(self, candidate: Candidate) -> float:
        published = parse_date(candidate.published_at or candidate.metadata.get("published_at"))
        if published is None:
            return 0.35
        age_days = max((self.today - published).days, 0)
        return clamp(exp(-age_days / 365.0))

    def _depth_score(self, candidate: Candidate, query_tokens: set[str]) -> float:
        text = f"{candidate.title} {candidate.text}"
        tokens = tokenize(text)
        if not tokens:
            return 0.0

        domain_density = len(tokens & self.DOMAIN_TERMS) / max(len(tokens), 1)
        query_overlap = len(tokens & query_tokens) / max(len(query_tokens), 1)
        length_score = clamp(len(tokens) / 240.0)
        numbers_score = clamp(len(re.findall(r"\b\d+(?:\.\d+)?%?\b", text)) / 8.0)
        return clamp(0.38 * length_score + 0.25 * query_overlap + 0.22 * domain_density * 20 + 0.15 * numbers_score)

    def _authority_score(self, candidate: Candidate, max_citations: int) -> float:
        reputation = candidate.source_reputation
        if reputation is None:
            reputation = float(candidate.metadata.get("source_reputation", 0.5))
        reputation = clamp(float(reputation))

        citations = candidate.citation_count
        if citations is None:
            citations = int(candidate.metadata.get("citation_count", 0) or 0)
        citation_score = 0.0 if max_citations <= 0 else log1p(citations) / log1p(max_citations)

        peer_reviewed = bool(candidate.metadata.get("peer_reviewed", False))
        primary_source = bool(candidate.metadata.get("primary_source", False))
        source_bonus = 0.08 * peer_reviewed + 0.07 * primary_source
        return clamp(0.58 * reputation + 0.35 * citation_score + source_bonus)

    def _specificity_score(self, candidate: Candidate, query_tokens: set[str]) -> float:
        if not query_tokens:
            return 0.0
        text = f"{candidate.title} {candidate.text}".casefold()
        candidate_tokens = tokenize(text)
        coverage = len(candidate_tokens & query_tokens) / len(query_tokens)
        phrase_bonus = 0.15 if " ".join(sorted(query_tokens)) in text else 0.0
        title_bonus = 0.12 * (
            len(tokenize(candidate.title) & query_tokens) / max(len(query_tokens), 1)
        )
        return clamp(coverage + phrase_bonus + title_bonus)

    def _apply_diversity(
        self,
        query: str,
        rows: list[RankedCandidate],
        diversity_weight: float,
    ) -> list[RankedCandidate]:
        selected: list[RankedCandidate] = []
        remaining = rows[:]
        query_tokens = tokenize(query)

        while remaining:
            best_index = 0
            best_value = float("-inf")
            for index, row in enumerate(remaining):
                novelty = self._novelty(row, selected, query_tokens)
                value = (1 - diversity_weight) * row.score + diversity_weight * novelty
                if value > best_value:
                    best_index = index
                    best_value = value
            selected.append(remaining.pop(best_index))
        return selected

    @staticmethod
    def _novelty(
        row: RankedCandidate,
        selected: Sequence[RankedCandidate],
        query_tokens: set[str],
    ) -> float:
        if not selected:
            return 1.0
        tokens = tokenize(f"{row.candidate.title} {row.candidate.text}") - query_tokens
        if not tokens:
            return 0.5

        max_similarity = 0.0
        for other in selected:
            other_tokens = tokenize(f"{other.candidate.title} {other.candidate.text}") - query_tokens
            max_similarity = max(max_similarity, jaccard(tokens, other_tokens))
        return 1.0 - max_similarity


def tokenize(text: str) -> set[str]:
    return {match.group(0).casefold() for match in TOKEN_RE.finditer(text)}


def normalize(value: float, minimum: float, maximum: float) -> float:
    if maximum <= minimum:
        return clamp(value)
    return clamp((value - minimum) / (maximum - minimum))


def clamp(value: float, minimum: float = 0.0, maximum: float = 1.0) -> float:
    return min(max(value, minimum), maximum)


def parse_date(value: date | datetime | str | None) -> date | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%Y"):
        try:
            parsed = datetime.strptime(value, fmt)
            return parsed.date()
        except ValueError:
            pass
    return None


def jaccard(left: Iterable[str], right: Iterable[str]) -> float:
    left_set = set(left)
    right_set = set(right)
    if not left_set and not right_set:
        return 1.0
    return len(left_set & right_set) / len(left_set | right_set)
