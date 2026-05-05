from datetime import date
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from caar_reranker import (
    AdaptiveReranker,
    Candidate,
    ContextClass,
    JudgedQuery,
    QueryDocumentJudgment,
    RerankEvaluator,
)


def main() -> None:
    candidates = [
        Candidate(
            id="review-2012",
            title="BRCA1 and DNA repair: a classic review",
            text="A broad review of BRCA1 mechanisms, pathways, and clinical implications.",
            semantic_score=0.94,
            published_at="2012-04-10",
            source_reputation=0.92,
            citation_count=1800,
            metadata={"peer_reviewed": True},
        ),
        Candidate(
            id="paper-2025",
            title="Recent evidence on BRCA1 repair pathway regulation",
            text="Experimental study with quantitative assays, protocol details, and pathway analysis.",
            semantic_score=0.88,
            published_at="2025-10-08",
            source_reputation=0.82,
            citation_count=22,
            metadata={"peer_reviewed": True, "primary_source": True},
        ),
        Candidate(
            id="primer",
            title="BRCA1 explained",
            text="Accessible overview of BRCA1, inherited risk, and common terminology.",
            semantic_score=0.90,
            published_at="2024-06-02",
            source_reputation=0.58,
            citation_count=3,
        ),
    ]

    reranker = AdaptiveReranker(today=date(2026, 5, 5))

    for query in ("BRCA1 mechanisms", "most recent evidence on BRCA1"):
        print(f"\nQuery: {query}")
        for result in reranker.rerank(query, candidates):
            print(
                f"{result.rank}. {result.candidate.id:<12} "
                f"score={result.score:.3f} context={result.context.context_class.value}"
            )

    judged = JudgedQuery(
        query="most recent evidence on BRCA1",
        context=ContextClass.RECENCY,
        candidates=candidates,
        judgments=[
            QueryDocumentJudgment("paper-2025", relevance=3.0, context_fit=1.0),
            QueryDocumentJudgment("primer", relevance=1.0, context_fit=0.45),
            QueryDocumentJudgment("review-2012", relevance=0.5, context_fit=0.1),
        ],
    )
    report = RerankEvaluator(reranker).evaluate([judged], k=2)
    print("\nEvaluation @2")
    print(f"semantic ndcg={report.semantic_baseline.ndcg:.3f}")
    print(f"adaptive ndcg={report.adaptive.ndcg:.3f}")
    print(f"adaptive lift={report.adaptive_lift_over_semantic:.3f}")


if __name__ == "__main__":
    main()
