"""Step 4 (Model 2): Qwen3-Reranker-4B scores every (question, candidate paragraph) pair.

The reranker reads the question and the paragraph together and answers "yes" or "no" to
"does this paragraph meet the requirement?". The score is the probability of "yes"
(log-softmax over the "yes" and "no" logits at the last position), exactly as on the
Qwen/Qwen3-Reranker-4B model card. Every score is cached per pair, so Workflow 4 only scores
pairs it has not seen.

Run from the repository root (GPU server), after the candidate step:
    python -m apps.llm.reranking.rerank --split study
    python -m apps.llm.reranking.rerank --split test

Saves data/llm/rerank/scores_<split>.jsonl   {"id": "<qid>|<paragraph_id>", "score": P(yes)}
      data/llm/rerank/scores_<split>.run_info.json
"""
import argparse
import math

from apps.llm.common import (CAND_DIR, RERANK_DIR, JsonlCache, load_paragraph_texts, pick_device,
                             queries_dict, read_candidates, save_run_info)

MODEL = "Qwen/Qwen3-Reranker-4B"
INSTRUCTION = ("Given a scientific research question, retrieve paragraphs from arXiv papers that "
               "answer the question")
SYSTEM = ('<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and '
          'the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n')
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def format_pair(query, doc, instruction=INSTRUCTION):
    return f"<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {doc}"


def yes_probability(yes_logit, no_logit):
    """P(yes) from the two logits, as a numerically stable 2-way softmax."""
    m = max(yes_logit, no_logit)
    ey, en = math.exp(yes_logit - m), math.exp(no_logit - m)
    return ey / (ey + en)


def pair_key(qid, pid):
    return f"{qid}|{pid}"


def scores_path(split):
    return RERANK_DIR / f"scores_{split}.jsonl"


class QwenReranker:
    def __init__(self, model_name=MODEL, max_length=2048, dtype="bfloat16"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.device = pick_device()
        if self.device == "cpu":
            raise SystemExit("No GPU found. Run the reranker on the GPU server.")
        self.model_name = model_name
        self.max_length = max_length
        self.tok = AutoTokenizer.from_pretrained(model_name, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=getattr(torch, dtype)).to(self.device).eval()
        self.yes_id = self.tok.convert_tokens_to_ids("yes")
        self.no_id = self.tok.convert_tokens_to_ids("no")
        self.prefix = self.tok.encode(SYSTEM, add_special_tokens=False)
        self.suffix = self.tok.encode(SUFFIX, add_special_tokens=False)

    def score(self, pairs):
        """[(query, paragraph), ...] -> [P(yes), ...]"""
        torch = self.torch
        enc = self.tok([format_pair(q, d) for q, d in pairs], padding=False, truncation="longest_first",
                       return_attention_mask=False,
                       max_length=self.max_length - len(self.prefix) - len(self.suffix))
        enc["input_ids"] = [self.prefix + ids + self.suffix for ids in enc["input_ids"]]
        batch = self.tok.pad(enc, padding=True, return_tensors="pt", max_length=self.max_length).to(self.device)
        with torch.no_grad():
            last = self.model(**batch, logits_to_keep=1).logits[:, -1, :]
        pair_logits = torch.stack([last[:, self.no_id], last[:, self.yes_id]], dim=1).float()
        return torch.nn.functional.log_softmax(pair_logits, dim=1)[:, 1].exp().tolist()

    def settings(self):
        return {"model": self.model_name, "max_length": self.max_length, "instruction": INSTRUCTION,
                "score": "P(yes) from log-softmax over yes/no logits"}


def rerank_candidates(cands, queries, cache, reranker, batch_size=16, texts=None):
    """Score every (qid, paragraph) pair in cands that is not in the cache yet."""
    pairs = [(q, pid) for q, items in cands.items() for pid, _ in items]
    todo = [(q, pid) for q, pid in pairs if pair_key(q, pid) not in cache]
    print(f"{len(pairs) - len(todo):,} pairs already scored, {len(todo):,} to score")
    texts = texts if texts is not None else load_paragraph_texts({pid for _, pid in todo})
    for start in range(0, len(todo), batch_size):
        chunk = todo[start:start + batch_size]
        scores = reranker.score([(queries[q], texts.get(pid, "")) for q, pid in chunk])
        cache.add_many({"id": pair_key(q, pid), "score": s} for (q, pid), s in zip(chunk, scores))
        done = start + len(chunk)
        if done % (batch_size * 100) == 0 or done == len(todo):
            print(f"  {done:,} / {len(todo):,}")
    return cache


def reranked(cands, cache):
    """{qid: [(paragraph_id, P(yes)), ...]} sorted best first, from cached scores."""
    out = {}
    for q, items in cands.items():
        scored = [(pid, cache.get(pair_key(q, pid))["score"]) for pid, _ in items if pair_key(q, pid) in cache]
        out[q] = sorted(scored, key=lambda x: -x[1])
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", default="study", choices=["study", "test"])
    p.add_argument("--candidates", default="", help="default: data/llm/candidates/<split>_top300.tsv")
    p.add_argument("--depth", type=int, default=100, help="rerank the top N candidates per query")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--max_length", type=int, default=2048)
    p.add_argument("--limit", type=int, default=0, help="only the first N queries (quick test on the server)")
    args = p.parse_args()

    cand_file = args.candidates or CAND_DIR / f"{args.split}_top300.tsv"
    cands = read_candidates(cand_file, args.depth)
    if args.limit:
        cands = dict(list(cands.items())[:args.limit])
    cache = JsonlCache(scores_path(args.split))
    if not [1 for q, items in cands.items() for pid, _ in items if pair_key(q, pid) not in cache]:
        print(f"All pairs already scored in {cache.path}")
        return
    rr = QwenReranker(max_length=args.max_length)
    rerank_candidates(cands, queries_dict(args.split), cache, rr, args.batch_size)
    save_run_info(RERANK_DIR / f"scores_{args.split}.run_info.json", step="rerank", split=args.split,
                  candidates=str(cand_file), depth=args.depth, **rr.settings())
    print(f"Saved {cache.path}")


if __name__ == "__main__":
    main()
