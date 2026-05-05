from datetime import date
import unittest

from caar_reranker import AdaptiveReranker, Candidate, ContextClass


class AdaptiveRerankerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.reranker = AdaptiveReranker(today=date(2026, 5, 5))

    def test_recency_query_promotes_newer_candidate(self) -> None:
        candidates = [
            Candidate(
                id="classic",
                title="BRCA1 definitive review",
                text="Canonical review of BRCA1 mechanisms and DNA repair pathway biology.",
                semantic_score=0.96,
                published_at="2012-03-01",
                source_reputation=0.96,
                citation_count=2200,
                metadata={"peer_reviewed": True},
            ),
            Candidate(
                id="new",
                title="Recent BRCA1 pathway evidence",
                text="New experimental evidence on BRCA1 mechanisms with quantitative assays.",
                semantic_score=0.89,
                published_at="2026-01-12",
                source_reputation=0.78,
                citation_count=12,
                metadata={"peer_reviewed": True, "primary_source": True},
            ),
        ]

        ranked = self.reranker.rerank("latest evidence on BRCA1", candidates)

        self.assertEqual(ranked[0].candidate.id, "new")
        self.assertEqual(ranked[0].context.context_class, ContextClass.RECENCY)

    def test_authority_query_promotes_source_quality(self) -> None:
        candidates = [
            Candidate(
                id="blog",
                title="A quick guide to retrieval benchmarks",
                text="Short practical notes about retrieval benchmark choices.",
                semantic_score=0.95,
                published_at="2026-02-01",
                source_reputation=0.38,
                citation_count=1,
            ),
            Candidate(
                id="survey",
                title="Definitive retrieval evaluation survey",
                text="Peer reviewed survey of retrieval evaluation methodology and benchmark design.",
                semantic_score=0.86,
                published_at="2023-09-11",
                source_reputation=0.95,
                citation_count=420,
                metadata={"peer_reviewed": True},
            ),
        ]

        ranked = self.reranker.rerank("definitive evidence on retrieval benchmarks", candidates)

        self.assertEqual(ranked[0].candidate.id, "survey")
        self.assertEqual(ranked[0].context.context_class, ContextClass.AUTHORITY)

    def test_depth_query_promotes_technical_specificity(self) -> None:
        candidates = [
            Candidate(
                id="overview",
                title="Context aware retrieval overview",
                text="A simple overview of retrieval systems.",
                semantic_score=0.93,
                published_at="2026-01-01",
            ),
            Candidate(
                id="technical",
                title="Context aware retrieval architecture",
                text=(
                    "Technical implementation of adaptive ranking methodology with model "
                    "features, evaluation protocol, quantitative benchmark analysis, "
                    "statistical inference, and retrieval system architecture."
                ),
                semantic_score=0.87,
                published_at="2025-11-01",
            ),
        ]

        ranked = self.reranker.rerank("technical implementation of context aware retrieval", candidates)

        self.assertEqual(ranked[0].candidate.id, "technical")
        self.assertEqual(ranked[0].context.context_class, ContextClass.DEPTH)

    def test_top_k_limits_results(self) -> None:
        candidates = [
            Candidate(id=str(index), text="retrieval", semantic_score=1 - index * 0.1)
            for index in range(5)
        ]

        ranked = self.reranker.rerank("retrieval", candidates, top_k=2)

        self.assertEqual(len(ranked), 2)
        self.assertEqual([row.rank for row in ranked], [1, 2])

    def test_exploration_query_prefers_diverse_second_result(self) -> None:
        candidates = [
            Candidate(
                id="vector-a",
                title="Vector retrieval overview",
                text="Vector embeddings semantic retrieval dense nearest neighbor index.",
                semantic_score=0.95,
            ),
            Candidate(
                id="vector-b",
                title="Dense vector retrieval basics",
                text="Vector embeddings semantic retrieval dense nearest neighbor index.",
                semantic_score=0.94,
            ),
            Candidate(
                id="graph",
                title="Knowledge graph retrieval",
                text="Graph traversal entity relationships provenance symbolic retrieval.",
                semantic_score=0.90,
            ),
        ]

        ranked = self.reranker.rerank("compare retrieval options", candidates, top_k=2)

        self.assertEqual(ranked[0].context.context_class, ContextClass.EXPLORATION)
        self.assertEqual([row.candidate.id for row in ranked], ["vector-a", "graph"])


if __name__ == "__main__":
    unittest.main()
