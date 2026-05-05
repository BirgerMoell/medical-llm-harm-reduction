from datetime import date
import unittest

from caar_reranker import (
    AdaptiveReranker,
    Candidate,
    ContextClass,
    JudgedQuery,
    QueryDocumentJudgment,
    RerankEvaluator,
)


class RerankEvaluatorTests(unittest.TestCase):
    def test_evaluation_reports_adaptive_lift(self) -> None:
        candidates = [
            Candidate(
                id="classic",
                title="Classic BRCA1 review",
                text="Highly cited BRCA1 DNA repair review.",
                semantic_score=0.98,
                published_at="2012-03-01",
                source_reputation=0.96,
                citation_count=2200,
            ),
            Candidate(
                id="new",
                title="Recent BRCA1 evidence",
                text="New experimental evidence on BRCA1 repair pathway regulation.",
                semantic_score=0.88,
                published_at="2026-01-12",
                source_reputation=0.82,
                citation_count=18,
                metadata={"primary_source": True, "peer_reviewed": True},
            ),
            Candidate(
                id="primer",
                title="BRCA1 primer",
                text="General primer for non-specialists.",
                semantic_score=0.90,
                published_at="2025-05-01",
            ),
        ]
        judged = JudgedQuery(
            query="latest evidence on BRCA1",
            context=ContextClass.RECENCY,
            candidates=candidates,
            judgments=[
                QueryDocumentJudgment("new", relevance=3.0, context_fit=1.0),
                QueryDocumentJudgment("primer", relevance=1.0, context_fit=0.4),
                QueryDocumentJudgment("classic", relevance=0.5, context_fit=0.1),
            ],
        )

        report = RerankEvaluator(AdaptiveReranker(today=date(2026, 5, 5))).evaluate(
            [judged],
            k=2,
        )

        self.assertGreater(report.adaptive.ndcg, report.semantic_baseline.ndcg)
        self.assertGreater(report.adaptive.context_fit_at_k, report.semantic_baseline.context_fit_at_k)


if __name__ == "__main__":
    unittest.main()
