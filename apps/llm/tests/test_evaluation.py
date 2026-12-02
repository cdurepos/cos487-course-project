"""Tests for evaluation, packaging and the pipeline stage list.

Run from the repository root:
    python -m unittest discover -s apps/llm/tests -t .
"""
import unittest


class TestEvaluation(unittest.TestCase):
    def test_package_names_follow_spec(self):
        from apps.llm.evaluation.package_results import required_names
        names = required_names(["Model1", "Model2", "Model3"])
        self.assertEqual(len(names), 12)
        self.assertIn("marcelsSearchParty_paragraph_Model3_test.tsv", names)

    def test_significance_keeps_spec_comparisons_and_writes_sentences(self):
        from apps.llm.evaluation.significance import rows_for, sentence
        m = "ndcg@5 (any)"
        result = {"scores": {"BM25": {m: 0.4}, "SPLADE-ft": {m: 0.5}, "Model2": {m: 0.6}},
                  "pairs": {"BM25 vs SPLADE-ft": {m: {"p_value": 0.01, "significant": True, "better": "SPLADE-ft", "win_tie_loss": "1/1/1"}},
                            "SPLADE-ft vs Model2": {m: {"p_value": 0.02, "significant": True, "better": "Model2", "win_tie_loss": "1/1/1"}}}}
        rows = rows_for(result, m)
        self.assertEqual([(r["model_a"], r["model_b"]) for r in rows], [("SPLADE-ft", "Model2")])
        self.assertIn("Model 2 was significantly better than SPLADE",
                      sentence(rows[0], {"Model2": "Model 2", "SPLADE-ft": "SPLADE"}, "paragraph"))

    def test_pipeline_has_every_stage_in_order(self):
        from apps.llm.pipeline import stage_commands
        self.assertEqual(list(stage_commands()), ["candidates", "expand_queries", "model1", "rerank", "model2",
                                                  "expand_paragraphs", "model3", "workflow4", "evaluate",
                                                  "figures", "package"])


if __name__ == "__main__":
    unittest.main()
