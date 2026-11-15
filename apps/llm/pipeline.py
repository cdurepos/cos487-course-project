"""Run the Part 3 (LLM-based retrieval) experiments, one stage at a time or all in order.

    bash bin/run.sh --llm                          # all stages (hours, needs a CUDA GPU)
    bash bin/run.sh --llm candidates expand_queries # only some stages
    bash bin/run.sh --llm --dry-run                # print the commands without running them
    python -m apps.llm.pipeline ...                # the same, without bin/run.sh

Stages, in order (each saves its output before the next starts; LLM steps resume if stopped):
    candidates        fine-tuned SPLADE top 300 per query        -> data/llm/candidates/
    expand_queries    Model 1: Qwen3-4B pseudo-answers           -> data/llm/expansions/queries_*.jsonl
    model1            Model 1 runs                               -> data/runs/*_Model1_*.tsv
    rerank            Model 2: Qwen3-Reranker-4B pair scores     -> data/llm/rerank/scores_*.jsonl
    model2            Model 2 runs                               -> data/runs/*_Model2_*.tsv
    expand_paragraphs Model 3: Qwen3-4B questions per paragraph  -> data/llm/expansions/paragraphs.jsonl
    model3            Model 3 runs                               -> data/runs/*_Model3_*.tsv
    workflow4         all three chained                          -> data/runs/*_Model4_*.tsv
    evaluate          metrics, significance, difficulty          -> data/evaluation/
    figures           charts for the paper (no titles inside)    -> data/evaluation/figures/
    package           Model1-3 run files, checked                -> Retrieval Results/

Before the first run, the frozen baselines must be in place (see apps/llm/README.md):
data/part1_runs/TheSearchParty_*_bm25_*.tsv, data/part2_runs/*_sparseFinetuned_*.tsv,
data/part2_models/sparse_ft/ and the Part 2 SPLADE index in data/part2_cache/.
"""
import argparse
import subprocess
import sys

PY = sys.executable
SPLITS = ("study", "test")
EXPAND_DEPTH = "100"       # candidates per query that Models 2 and 3 use (raise to 300 if time allows)


def m(module, *args):
    return [PY, "-m", "apps.llm." + module, *args]


def stage_commands():
    per_split = lambda module, *extra: [m(module, "--split", s, *extra) for s in SPLITS]  # noqa: E731
    return {
        "candidates": per_split("candidates.splade_candidates"),
        "expand_queries": per_split("expansion.query_expansion"),
        "model1": per_split("retrieval.model1_search"),
        "rerank": per_split("reranking.rerank", "--depth", EXPAND_DEPTH),
        "model2": per_split("retrieval.model2_rerank_run", "--depth", EXPAND_DEPTH),
        "expand_paragraphs": [m("expansion.paragraph_expansion", "--candidates",
                                "data/llm/candidates/study_top300.tsv", "data/llm/candidates/test_top300.tsv",
                                "--depth", EXPAND_DEPTH)],
        "model3": per_split("retrieval.model3_rescore", "--depth", EXPAND_DEPTH),
        "workflow4": per_split("retrieval.workflow4_combined", "--expand_depth", EXPAND_DEPTH),
        "evaluate": [m("evaluation.score"), m("evaluation.significance"), m("evaluation.by_difficulty")],
        "figures": [m("reporting.plot_results")],
        "package": [m("evaluation.package_results")],
    }


def main():
    cmds = stage_commands()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stages", nargs="*", help=f"any of: {', '.join(cmds)} (default: all)")
    p.add_argument("--dry-run", action="store_true", help="print the commands only")
    args = p.parse_args()
    unknown = [s for s in args.stages if s not in cmds]
    if unknown:
        p.error(f"unknown stage(s): {', '.join(unknown)}")
    for stage in args.stages or list(cmds):
        for cmd in cmds[stage]:
            print(f"[{stage}] {' '.join(cmd[1:])}", flush=True)
            if not args.dry_run:
                subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
