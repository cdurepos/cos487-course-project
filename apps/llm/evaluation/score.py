"""Step 9: score every Part 3 run on the Study queries, next to the frozen Part 1 and Part 2 baselines.

Spec: nDCG, nDCG@5, MRR, P@5, P@10 with grades 1 and 2 relevant, plus MRR and P@5 with only
grade 2 relevant; significance tests between the Part 3 models and against the best Part 1
(BM25) and Part 2 (fine-tuned SPLADE) models. The metric code is Part 2's
(part2.evaluate_part2), so Part 2 and Part 3 numbers are computed the same way.

Only reads files (no GPU). Run from the repository root:
    python -m apps.llm.evaluation.score

Saves data/evaluation/:
    results_<level>.json   every score, p-value and win/tie/loss
    results_<level>.md     readable tables
    per_query_<level>.csv  per-query nDCG@5 and MRR per model (for analysis and difficulty)
"""
import argparse
import csv
import json

from apps.llm.common import EVAL_DIR, LEVELS, RUN_DIR, atomic_path, atomic_write, baseline_run_path, run_name

PART3_MODELS = ["Model1", "Model2", "Model3", "Model4"]
DISPLAY = {"BM25": "BM25 (Part 1)", "SPLADE-ft": "Fine-tuned SPLADE (Part 2)",
           "Model1": "Model 1: question expansion", "Model2": "Model 2: reranking",
           "Model3": "Model 3: paragraph expansion", "Model4": "Workflow 4: all three"}


def collect_runs(level, split="study", models=PART3_MODELS):
    """{name: {qid: {doc: score}}} for the baselines and every Part 3 run that exists."""
    from part2.evaluate_part2 import read_run
    runs = {}
    for name, path in (("BM25", baseline_run_path("bm25", level, split)),
                       ("SPLADE-ft", baseline_run_path("splade_ft", level, split))):
        if not path.exists():
            raise SystemExit(f"Missing frozen baseline {path}; copy it into place first (see README)")
        runs[name] = read_run(path)
    for m in models:
        path = RUN_DIR / f"{run_name(m, level, split)}.tsv"
        if path.exists():
            runs[m] = read_run(path)
        else:
            print(f"[{level}] {path.name} not found yet; skipped")
    return runs


def write_per_query(path, pq, qids):
    names = list(pq)
    with atomic_path(path) as tmp:
        with open(tmp, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["query_id"] + [f"{n} {m}" for n in names for m in ("ndcg@5", "mrr")])
            for qid in sorted(qids, key=int):
                w.writerow([qid] + [round(pq[n].get(qid, {}).get(m, 0.0), 4) for n in names for m in ("ndcg@5", "mrr")])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--levels", nargs="+", default=list(LEVELS))
    p.add_argument("--max_p", type=float, default=0.05)
    args = p.parse_args()

    from part2.data import load_qrels
    from part2.evaluate_part2 import evaluate_level, markdown_table, per_query
    for level in args.levels:
        runs = collect_runs(level)
        qrels = load_qrels("Study", level)
        result = evaluate_level(level, runs, qrels, "student", args.max_p)
        result["display_names"] = {n: DISPLAY.get(n, n) for n in runs}
        atomic_write(EVAL_DIR / f"results_{level}.json", json.dumps(result, indent=2))
        table = markdown_table(level, result)
        atomic_write(EVAL_DIR / f"results_{level}.md", table)
        write_per_query(EVAL_DIR / f"per_query_{level}.csv", per_query(runs, qrels), qrels)
        print(table)
    print(f"Saved to {EVAL_DIR}/")


if __name__ == "__main__":
    main()
