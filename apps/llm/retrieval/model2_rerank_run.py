"""Model 2 run files: SPLADE's top 100 paragraphs reordered by the Qwen3-Reranker-4B scores.

Reads the candidates (step 1) and the cached reranker scores (step 4); needs no GPU.
Paper run: papers found in the reranked top 100 come first (score = best paragraph). If they
cover fewer than 100 papers, the list is filled from the Part 2 fine-tuned SPLADE paper run,
in its own order, below them.

Run from the repository root:
    python -m apps.llm.retrieval.model2_rerank_run --split study
    python -m apps.llm.retrieval.model2_rerank_run --split test

Saves data/runs/marcelsSearchParty_{paragraph,paper}_Model2_<split>.tsv (+ run_info)
"""
import argparse

from apps.llm.common import (CAND_DIR, RUN_DIR, JsonlCache, baseline_run_path, paper_run_from_paragraphs,
                             read_candidates, read_run, run_name, save_run, save_run_info)


def build_runs(reranked_run, fallback_papers, top_k=100):
    para = {q: items[:top_k] for q, items in reranked_run.items()}
    paper = paper_run_from_paragraphs(para, k=top_k, fallback=fallback_papers)
    return para, paper


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", default="study", choices=["study", "test"])
    p.add_argument("--depth", type=int, default=100)
    p.add_argument("--top_k", type=int, default=100)
    args = p.parse_args()

    from apps.llm.reranking.rerank import reranked, scores_path
    cands = read_candidates(CAND_DIR / f"{args.split}_top300.tsv", args.depth)
    cache = JsonlCache(scores_path(args.split))
    run = reranked(cands, cache)
    short = [q for q in cands if len(run.get(q, [])) < len(cands[q])]
    if short:
        raise SystemExit(f"{len(short)} queries are missing reranker scores; run apps.llm.reranking.rerank first")
    fallback = read_run(baseline_run_path("splade_ft", "paper", args.split))
    para, paper = build_runs(run, fallback, args.top_k)
    for level, r in (("paragraph", para), ("paper", paper)):
        print(f"Wrote {save_run(r, 'Model2', level, args.split, args.top_k)}")
    save_run_info(RUN_DIR / f"{run_name('Model2', 'run_info', args.split)}.json", step="model2_rerank_run",
                  scores=str(scores_path(args.split)), depth=args.depth,
                  paper_fallback=str(baseline_run_path("splade_ft", "paper", args.split)))


if __name__ == "__main__":
    main()
