"""MRR by query difficulty (Easy / Medium / Hard) and queries no model answered.

Reads data/evaluation/per_query_<level>.csv (score.py) and the labels in data/Study.json.
Uses the same averaging as Part 2 (part2.difficulty_chart.mrr_by_difficulty).

Run from the repository root (after score.py):
    python -m apps.llm.evaluation.by_difficulty

Saves data/evaluation/mrr_by_difficulty_<level>.csv
      data/evaluation/unanswered_<level>.csv   queries where every model has MRR = 0, with difficulty
"""
import argparse
import csv
import json

from apps.llm.common import DATA_DIR, EVAL_DIR, LEVELS, atomic_path

DIFFS = ["Easy", "Medium", "Hard"]


def unanswered(per_query_csv, labels):
    rows = list(csv.DictReader(open(per_query_csv, encoding="utf-8")))
    cols = [c for c in rows[0] if c.endswith(" mrr")]
    return [(r["query_id"], labels.get(r["query_id"], "?")) for r in rows if all(float(r[c]) == 0 for c in cols)]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--levels", nargs="+", default=list(LEVELS))
    args = p.parse_args()
    from part2.difficulty_chart import mrr_by_difficulty
    labels = {str(q["query_id"]): q["label"] for q in json.load(open(DATA_DIR / "Study.json"))}
    for level in args.levels:
        pq = EVAL_DIR / f"per_query_{level}.csv"
        means, counts = mrr_by_difficulty(pq, labels)
        with atomic_path(EVAL_DIR / f"mrr_by_difficulty_{level}.csv") as tmp:
            with open(tmp, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["model"] + [f"{d} (n={counts[d]})" for d in DIFFS])
                for m, by in means.items():
                    w.writerow([m] + [round(by[d], 3) for d in DIFFS])
        missed = unanswered(pq, labels)
        with atomic_path(EVAL_DIR / f"unanswered_{level}.csv") as tmp:
            with open(tmp, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["query_id", "difficulty"])
                w.writerows(missed)
        print(f"[{level}] no model answered {len(missed)} queries "
              f"({sum(d == 'Hard' for _, d in missed)} Hard)")
    print(f"Saved to {EVAL_DIR}/")


if __name__ == "__main__":
    main()
