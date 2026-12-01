"""Workflow 4 run files: all three LLM steps chained in one search.

    1. Model 1 step:  fine-tuned SPLADE searches with question + Qwen3-4B pseudo-answer (step 2 file)
    2. Model 3 step:  the top candidates get their Qwen3-4B questions (shared cache, only new
                      paragraphs are generated) and SPLADE re-scores the expanded text
    3. Model 2 step:  Qwen3-Reranker-4B orders the final top 100 against the ORIGINAL question
                      (reranker scores are shared with Model 2, so known pairs are not rescored)

It answers whether the three LLM steps add up or overlap. Every intermediate result is saved:
    data/llm/candidates/model1_<split>_top<depth>.tsv   step 1 candidates
    data/llm/expansions/paragraphs.jsonl                step 2 questions (shared with Model 3)
    data/llm/rescore/workflow4_<split>.tsv              step 2 re-scored candidates
    data/llm/rerank/scores_<split>.jsonl                step 3 scores (shared with Model 2)

Run from the repository root (GPU server), after Models 1 to 3:
    python -m apps.llm.retrieval.workflow4_combined --split study
    python -m apps.llm.retrieval.workflow4_combined --split test

Saves data/runs/marcelsSearchParty_{paragraph,paper}_Model4_<split>.tsv (+ run_info)
The spec names only Model1-Model3 files, so package_results leaves Model4 out unless asked.
"""
import argparse
import gc

from apps.llm.common import (CAND_DIR, RESCORE_DIR, RUN_DIR, JsonlCache, baseline_run_path, paper_run_from_paragraphs,
                             queries_dict, read_candidates, read_run, run_name, save_run, save_run_info,
                             write_candidates)


def free_gpu():
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", default="study", choices=["study", "test"])
    p.add_argument("--cand_depth", type=int, default=300, help="Model 1 candidates saved per query")
    p.add_argument("--expand_depth", type=int, default=100, help="candidates expanded and re-scored per query")
    p.add_argument("--top_k", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=16)
    args = p.parse_args()

    from apps.llm.expansion.query_expansion import load_expanded_queries
    split = args.split
    questions = queries_dict(split)
    expanded = load_expanded_queries(split)

    # Step 1: Model 1 retrieval, saved as a candidate file
    cand_path = CAND_DIR / f"model1_{split}_top{args.cand_depth}.tsv"
    if not cand_path.exists():
        from apps.llm.candidates.splade_candidates import SpladeIndex
        index = SpladeIndex()
        write_candidates(cand_path, index.search(expanded, args.cand_depth))
        del index
        free_gpu()
    cands = read_candidates(cand_path, args.expand_depth)

    # Step 2: Model 3 paragraph expansion for paragraphs not expanded yet, then re-scoring
    from apps.llm.expansion.paragraph_expansion import PARAGRAPHS, expand_paragraphs
    qcache = JsonlCache(PARAGRAPHS)
    pids = list(dict.fromkeys(pid for items in cands.values() for pid, _ in items))
    if qcache.missing(pids):
        from apps.llm.expansion.generator import QwenGenerator
        gen = QwenGenerator(max_new_tokens=120)
        expand_paragraphs(pids, qcache, gen, args.batch_size)
        del gen
        free_gpu()
    rescored_path = RESCORE_DIR / f"workflow4_{split}.tsv"
    if not rescored_path.exists():
        from apps.llm.candidates.splade_candidates import load_splade_model
        from apps.llm.retrieval.model3_rescore import rescore
        model = load_splade_model()
        write_candidates(rescored_path, rescore(model, cands, expanded))
        del model
        free_gpu()
    top = read_candidates(rescored_path, args.top_k)

    # Step 3: Model 2 reranking of the final top 100, against the original question
    from apps.llm.reranking.rerank import QwenReranker, pair_key, rerank_candidates, reranked, scores_path
    scores = JsonlCache(scores_path(split))
    if any(pair_key(q, pid) not in scores for q, items in top.items() for pid, _ in items):
        rerank_candidates(top, questions, scores, QwenReranker(), args.batch_size)
        free_gpu()
    final = reranked(top, scores)

    fallback_path = RUN_DIR / f"{run_name('Model1', 'paper', split)}.tsv"
    if not fallback_path.exists():
        fallback_path = baseline_run_path("splade_ft", "paper", split)
    para = {q: items[:args.top_k] for q, items in final.items()}
    paper = paper_run_from_paragraphs(para, k=args.top_k, fallback=read_run(fallback_path))
    for level, r in (("paragraph", para), ("paper", paper)):
        print(f"Wrote {save_run(r, 'Model4', level, split, args.top_k)}")
    save_run_info(RUN_DIR / f"{run_name('Model4', 'run_info', split)}.json", step="workflow4_combined",
                  cand_depth=args.cand_depth, expand_depth=args.expand_depth, candidates=str(cand_path),
                  rescored=str(rescored_path), rerank_scores=str(scores_path(split)),
                  paper_fallback=str(fallback_path))


if __name__ == "__main__":
    main()
