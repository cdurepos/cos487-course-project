"""Step 1: SPLADE candidates. Fine-tuned SPLADE (Part 2) retrieves the top paragraphs per query.

Models 2 and 3 and Workflow 4 all start from these candidates. Nothing is retrained and the
2.28M-paragraph index is not re-encoded: it is loaded from the Part 2 cache
(data/part2_cache/data__part2_models__sparse_ft_top256.npz). Only the queries are encoded.

Run from the repository root (GPU server):
    python -m apps.llm.candidates.splade_candidates --split study
    python -m apps.llm.candidates.splade_candidates --split test

Saves data/llm/candidates/<split>_top<depth>.tsv  (qid, paragraph_id, rank, score)
"""
import argparse
import time

from apps.llm.common import CAND_DIR, SPLADE_FT_MODEL, pick_device, queries_dict, save_run_info, write_candidates


def load_splade_model(model_path=SPLADE_FT_MODEL, max_seq_length=512):
    """The fine-tuned SPLADE encoder on the GPU (no corpus index)."""
    from sentence_transformers import SparseEncoder
    device = pick_device()
    if device == "cpu":
        raise SystemExit("No GPU found. Run Part 3 on the GPU server (see apps/llm/README.md).")
    model = SparseEncoder(str(model_path), device=device)
    model.max_seq_length = max_seq_length
    return model


class SpladeIndex:
    """Fine-tuned SPLADE model + its cached paragraph index, loaded once and searched many times."""

    def __init__(self, model_path=SPLADE_FT_MODEL, max_seq_length=512, max_active_dims=256, batch_size=64):
        from part2.sparse_retrieve import load_or_encode_corpus

        self.model_path = str(model_path)
        self.batch_size = batch_size
        self.model = load_splade_model(model_path, max_seq_length)
        t = time.time()
        self.para_ids, self.matrix = load_or_encode_corpus(self.model, self.model_path, batch_size,
                                                           max_active_dims, None)
        print(f"SPLADE index: {len(self.para_ids):,} paragraphs ({time.time() - t:.0f}s to load)")

    def encode_queries(self, texts):
        from part2.sparse_retrieve import to_csr
        return to_csr(self.model.encode_query(list(texts), batch_size=self.batch_size,
                                              convert_to_sparse_tensor=True))

    def search(self, queries, k):
        """queries: {qid: text} -> {qid: [(paragraph_id, score), ...]} best first, k per query."""
        from part2.sparse_retrieve import search
        qids = list(queries)
        scores, idx = search(self.encode_queries(queries[q] for q in qids), self.matrix, k=k)
        return {qid: [(self.para_ids[j], float(s)) for s, j in zip(scores[n].tolist(), idx[n].tolist())]
                for n, qid in enumerate(qids)}


def candidates_path(split, depth):
    return CAND_DIR / f"{split}_top{depth}.tsv"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", default="study", choices=["study", "test"])
    p.add_argument("--depth", type=int, default=300, help="candidates kept per query")
    p.add_argument("--model", default=str(SPLADE_FT_MODEL))
    p.add_argument("--force", action="store_true", help="recompute even if the file exists")
    args = p.parse_args()

    out = candidates_path(args.split, args.depth)
    if out.exists() and not args.force:
        print(f"Already saved: {out} (use --force to recompute)")
        return
    index = SpladeIndex(args.model)
    cands = index.search(queries_dict(args.split), args.depth)
    write_candidates(out, cands)
    save_run_info(out.with_suffix(".run_info.json"), step="splade_candidates", model=args.model,
                  split=args.split, depth=args.depth, max_seq_length=512, max_active_dims=256)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
