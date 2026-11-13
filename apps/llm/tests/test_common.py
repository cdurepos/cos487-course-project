"""Tests for apps/llm/common.py (shared setup).

Run from the repository root:
    python -m unittest discover -s apps/llm/tests -t .
"""
import json
import tempfile
import unittest
from pathlib import Path

from apps.llm import common
from apps.llm.common import JsonlCache, atomic_path, paper_run_from_paragraphs, read_candidates, write_candidates


class TestCommon(unittest.TestCase):
    def test_run_name_follows_spec(self):
        self.assertEqual(common.run_name("Model1", "paper", "study"), "marcelsSearchParty_paper_Model1_study")

    def test_paper_score_is_best_paragraph(self):
        run = paper_run_from_paragraphs({"1": [("A_1", 0.2), ("A_2", 0.9), ("B_1", 0.5)]}, k=10)
        self.assertEqual(run["1"], [("A", 0.9), ("B", 0.5)])

    def test_paper_run_fills_from_fallback_below_found_papers(self):
        run = paper_run_from_paragraphs({"1": [("A_1", 0.9)]}, k=3,
                                        fallback={"1": [("A", 5.0), ("C", 4.0), ("D", 3.0), ("E", 2.0)]})
        self.assertEqual([p for p, _ in run["1"]], ["A", "C", "D"])
        scores = [s for _, s in run["1"]]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_jsonl_cache_resumes_and_skips_broken_line(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "c.jsonl"
            JsonlCache(path).add_many([{"id": 1, "x": "a"}, {"id": "2", "x": "b"}])
            with open(path, "a") as f:
                f.write('{"id": "3", "x": ')            # line cut off by a crash
            cache = JsonlCache(path)
            self.assertEqual(len(cache), 2)
            self.assertEqual(cache.missing(["1", "2", "3"]), ["3"])

    def test_atomic_path_leaves_nothing_on_error(self):
        with tempfile.TemporaryDirectory() as d:
            target = Path(d) / "out.tsv"
            with self.assertRaises(RuntimeError):
                with atomic_path(target) as tmp:
                    tmp.write_text("half")
                    raise RuntimeError
            self.assertFalse(target.exists())
            self.assertEqual(list(Path(d).iterdir()), [])

    def test_candidates_round_trip_and_depth(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "c.tsv"
            write_candidates(path, {"2": [("p_1", 3.0), ("p_2", 2.0), ("p_3", 1.0)]})
            self.assertEqual(read_candidates(path, depth=2), {"2": [("p_1", 3.0), ("p_2", 2.0)]})

    def test_load_paragraph_texts_reads_only_needed_papers(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "2401.1.json").write_text(json.dumps({"paragraphs": {"2401.1_1": "Text [12] here", "2401.1_2": "x"}}))
            texts = common.load_paragraph_texts(["2401.1_1", "9999.9_1"], json_dir=d)
            self.assertEqual(texts, {"2401.1_1": "Text here"})


if __name__ == "__main__":
    unittest.main()
