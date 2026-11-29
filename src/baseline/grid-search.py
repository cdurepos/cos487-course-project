"""
Grid search for BM25 k1 and b parameters.

Evaluates all combinations of k1 and b across:
    - paper- and paragraph-level retrieval
    - stemmed and unstemmed indexes

Results are evaluated using nDCG, nDCG@5, MRR, Precision@5,
and Precision@10, and saved as CSV files under data/evaluation/.

Run from the repository root:
    python -m src.retrieval.grid-search
"""


from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path
from tqdm import tqdm

from ranx import Qrels, Run, evaluate

ROOT = Path(__file__).resolve().parents[2]
if __name__ == "__main__" and __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from src.retrieval import retrieve
from src.utils import QRELS_DIR, QUERY_DIR, ROOT_DIR, TRAINING_DIR

LEVELS = [
    "paper",
    "paragraph",
]

# Number of documents retained for each query/run.
K = 100

K1_VALUES = [
    0.0,
    0.25,
    0.5,
    0.75,
    1.0,
    1.25,
    1.5,
    1.75,
    2.0,
    2.25,
    2.5,
    2.75,
    3.0,
]

B_VALUES = [
    0.0,
    0.25,
    0.5,
    0.75,
    1.0,
]

METRICS = [
    "ndcg",
    "ndcg@5",
    "mrr",
    "precision@5",
    "precision@10",
]


def make_parameter_grid() -> list[tuple[float, float]]:
    """Return all k1/b combinations in deterministic order."""
    return [
        (k1, b)
        for k1 in K1_VALUES
        for b in B_VALUES
    ]


def load_train_queries() -> list[tuple[str, str]]:
    """Load the original Train questions."""
    rows = json.loads((QUERY_DIR / "Train.json").read_text())
    return [
        (str(row["query_id"]), row["query"])
        for row in rows
    ]


def build_runs(
    queries: list[tuple[str, str]],
    parameter_grid: list[tuple[float, float]],
    level: str,
    stem: bool,
) -> list[Run]:
    """Build a ranx Run for every k1/b combination."""
    ranked_runs: list[dict[str, dict[str, float]]] = []
    for k1, b in parameter_grid:
        ranked = {}
        for qid, question in tqdm(
            queries,
            desc=f"k1={k1:g} b={b:g}",
            unit="query",
        ):
            ranking = retrieve(
                question,
                level=level,
                k=K,
                k_1=k1,
                b=b,
            )
            ranked[qid] = dict(ranking)
        ranked_runs.append(ranked)
    runs = []
    for (k1, b), ranked in zip(parameter_grid, ranked_runs):
        name = (
            f"bm25_{level}_"
            f"{'stem' if stem else 'no-stem'}_"
            f"k1-{k1:g}_b-{b:g}"
        )
        runs.append(Run.from_dict(ranked, name=name))
    return runs


def evaluate_level(
    queries: list[tuple[str, str]],
    level: str,
    stem: bool,
) -> list[dict]:
    """Evaluate the BM25 parameter grid for one level."""
    print(
        f"\n{'=' * 75}\n"
        f"BM25 GRID SEARCH\n"
        f"level={level}, stem={stem}, k={K}\n"
        f"{'=' * 75}",
        flush=True,
    )
    query_ids = {query[0] for query in queries}
    qrel_path = QRELS_DIR / f"Train_{level}_qrel.tsv"
    if not qrel_path.exists():
        raise FileNotFoundError(qrel_path)
    judged = Qrels.from_file(str(qrel_path), kind="trec").to_dict()
    qrels = Qrels.from_dict({
        qid: docs
        for qid, docs in judged.items()
        if qid in query_ids
    })
    qrels.set_relevance_level(rel_lvl=1)
    parameter_grid = make_parameter_grid()
    print(
        f"Queries: {len(queries)}"
        f" | Combinations: {len(parameter_grid)}"
        f" | k1 values: {len(K1_VALUES)}"
        f" | b values: {len(B_VALUES)}",
        flush=True,
    )
    started = time.perf_counter()
    runs = build_runs(queries, parameter_grid, level, stem)
    print(
        f"\nRetrieval completed in {time.perf_counter() - started:.2f}s.",
        flush=True,
    )
    results = []
    for (k1, b), run in zip(parameter_grid, runs):
        scores = evaluate(qrels, run, METRICS, make_comparable=True)
        results.append({
            "k1": k1,
            "b": b,
            **{metric: float(scores[metric]) for metric in METRICS},
        })
    print(
        f"Evaluation complete for {len(parameter_grid)} combinations.",
        flush=True,
    )
    return results


def print_results(results: list[dict], sort_metric: str = "ndcg") -> None:
    """Print all results sorted by the selected metric."""
    results = sorted(results, key=lambda row: row[sort_metric], reverse=True)
    print(f"\n--- Results sorted by {sort_metric} ---")
    header = (
        f"{'Rank':>4} "
        f"{'k1':>6} "
        f"{'b':>6} "
        f"{'nDCG':>10} "
        f"{'nDCG@5':>10} "
        f"{'MRR':>10} "
        f"{'P@5':>10} "
        f"{'P@10':>10}"
    )
    print(header)
    print("-" * len(header))
    for rank, row in enumerate(results, start=1):
        print(
            f"{rank:4d} "
            f"{row['k1']:6.2f} "
            f"{row['b']:6.2f} "
            f"{row['ndcg']:10.4f} "
            f"{row['ndcg@5']:10.4f} "
            f"{row['mrr']:10.4f} "
            f"{row['precision@5']:10.4f} "
            f"{row['precision@10']:10.4f}"
        )


def save_results(results: list[dict], level: str, stem: bool) -> Path:
    """Save grid-search results to CSV."""
    TRAINING_DIR.mkdir(parents=True, exist_ok=True)
    stem_name = "stemmed" if stem else "unstemmed"
    path = TRAINING_DIR / f"{level}_{stem_name}.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["k1", "b", *METRICS])
        writer.writeheader()
        writer.writerows(results)
    return path


def main():
    """Run BM25 grid search on the original Train questions."""
    queries = load_train_queries()
    print(f"Loaded {len(queries)} original Train queries.", flush=True)
    total_combinations = len(K1_VALUES) * len(B_VALUES)
    print(
        f"\nGrid: {len(K1_VALUES)} k1 values × "
        f"{len(B_VALUES)} b values = {total_combinations} combinations"
    )
    print(
        f"Total evaluations: {len(LEVELS)} levels × "
        f"{total_combinations} combinations = "
        f"{len(LEVELS) * total_combinations}"
    )
    overall_start = time.perf_counter()
    for level in LEVELS:
        results = evaluate_level(queries, level, stem=True)
        print_results(results, sort_metric="ndcg")
        path = save_results(results, level, stem=True)
        print(f"\nSaved results → {path.relative_to(ROOT_DIR)}", flush=True)
    print(f"\nGrid search complete in {time.perf_counter() - overall_start:.2f}s.")


if __name__ == "__main__":
    main()
