"""Significance summary for the paper: the comparisons the spec asks for, as sentences.

Part 2 feedback: "We usually don't include a table for significance testing; just a mention of
it is enough." So this script turns data/evaluation/results_<level>.json (made by score.py)
into (1) a CSV of the comparisons that matter and (2) ready-to-edit sentences.

Comparisons kept: every Part 3 model against BM25 (Part 1) and fine-tuned SPLADE (Part 2), and
every pair of Part 3 models.

Run from the repository root (after score.py):
    python -m apps.llm.evaluation.significance

Saves data/evaluation/significance_<level>.csv and significance_<level>.txt
"""
import argparse
import csv
import json

from apps.llm.common import EVAL_DIR, LEVELS, atomic_path, atomic_write

BASELINES = ("BM25", "SPLADE-ft")


def wanted(pair):
    """Keep Part 3 vs baseline and Part 3 vs Part 3; drop BM25 vs SPLADE-ft (already in Part 2)."""
    a, b = pair.split(" vs ")
    return not (a in BASELINES and b in BASELINES)


def rows_for(result, metric="ndcg@5 (any)"):
    rows = []
    for pair, metrics in result["pairs"].items():
        if wanted(pair) and metric in metrics:
            a, b = pair.split(" vs ")
            v = metrics[metric]
            rows.append({"model_a": a, "model_b": b, "metric": metric,
                         "score_a": result["scores"][a][metric], "score_b": result["scores"][b][metric],
                         "p_value": v["p_value"], "significant": v["significant"],
                         "better": v["better"], "win_tie_loss": v["win_tie_loss"]})
    return rows


def p_text(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def sentence(row, names, level):
    a, b = names.get(row["model_a"], row["model_a"]), names.get(row["model_b"], row["model_b"])
    if row["significant"]:
        better, worse = (a, b) if row["better"] == row["model_a"] else (b, a)
        return (f"At the {level} level, {better} was significantly better than {worse} on {row['metric']} "
                f"(paired t-test, {p_text(row['p_value'])}).")
    return (f"At the {level} level, {a} and {b} did not differ significantly on {row['metric']} "
            f"(paired t-test, {p_text(row['p_value'])}).")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--levels", nargs="+", default=list(LEVELS))
    p.add_argument("--metrics", nargs="+", default=["ndcg@5 (any)", "mrr (any)", "mrr (full)"])
    args = p.parse_args()
    for level in args.levels:
        result = json.loads((EVAL_DIR / f"results_{level}.json").read_text())
        names = result.get("display_names", {})
        rows = [r for m in args.metrics for r in rows_for(result, m)]
        with atomic_path(EVAL_DIR / f"significance_{level}.csv") as tmp:
            with open(tmp, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["model_a"])
                w.writeheader()
                w.writerows(rows)
        atomic_write(EVAL_DIR / f"significance_{level}.txt", "\n".join(sentence(r, names, level) for r in rows) + "\n")
        print(f"[{level}] {sum(r['significant'] for r in rows)} of {len(rows)} comparisons significant")
    print(f"Saved to {EVAL_DIR}/")


if __name__ == "__main__":
    main()
