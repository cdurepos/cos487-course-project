"""Tests for Model 2: the reranker and its run files.

Run from the repository root:
    python -m unittest discover -s apps/llm/tests -t .
"""
import tempfile
import unittest
from pathlib import Path

from apps.llm.common import JsonlCache
from apps.llm.tests.fakes import FakeReranker


class TestRerank(unittest.TestCase):
    def test_yes_probability(self):
        from apps.llm.reranking.rerank import yes_probability
        self.assertAlmostEqual(yes_probability(0.0, 0.0), 0.5)
        self.assertGreater(yes_probability(5.0, -5.0), 0.99)
        self.assertAlmostEqual(yes_probability(1000.0, 0.0), 1.0)   # no overflow

    def test_prompt_format_matches_model_card(self):
        from apps.llm.reranking.rerank import SUFFIX, SYSTEM, format_pair
        self.assertEqual(format_pair("q", "d", "inst"), "<Instruct>: inst\n<Query>: q\n<Document>: d")
        self.assertIn("Judge whether the Document meets the requirements", SYSTEM)
        self.assertTrue(SUFFIX.endswith("<think>\n\n</think>\n\n"))

    def test_rerank_orders_by_score_and_caches(self):
        from apps.llm.reranking import rerank as rr
        with tempfile.TemporaryDirectory() as d:
            cache = JsonlCache(Path(d) / "s.jsonl")
            cands = {"1": [("p_1", 9.0), ("p_2", 8.0)]}
            texts = {"p_1": "off topic", "p_2": "the answer"}
            rr.rerank_candidates(cands, {"1": "q"}, cache, FakeReranker(), texts=texts)
            self.assertEqual([p for p, _ in rr.reranked(cands, cache)["1"]], ["p_2", "p_1"])
            self.assertEqual(len(cache), 2)

    def test_model2_paper_run_uses_fallback(self):
        from apps.llm.retrieval.model2_rerank_run import build_runs
        para, paper = build_runs({"1": [("A_1", 0.9)]}, {"1": [("Z", 1.0)]}, top_k=2)
        self.assertEqual([p for p, _ in paper["1"]], ["A", "Z"])


if __name__ == "__main__":
    unittest.main()
