"""Fine-tune the sparse model (SPLADE) on the Train queries (never Study or Test).

Spec: "Models must be fine-tuned only on the training queries. The study set and
test set must not be used for any training purposes. In your report, include a
loss diagram per epoch/step for both the training and validation sets."

Same data and split as part2.dense_finetune (1,800 train / 200 validation Train
queries, seed 42), so the two fine-tuned models are directly comparable.

Loss = SpladeLoss, which is two things added together:
  1. SparseMultipleNegativesRankingLoss - the same matching game as the dense model:
     each query must pick its own paragraph out of the batch.
  2. A sparsity penalty (FLOPS regularizer) - punishes vectors with many non-zero
     words, so SPLADE keeps short, searchable word lists instead of
     "turning on" thousands of words to win the matching game.

Run from the repo root on the GPU server (inside tmux):
    python -m part2.sparse_finetune
    python -m part2.sparse_finetune --max_train_queries 50 --epochs 1   # quick test

Then search with the fine-tuned copy (new run name so the pretrained runs stay):
    python -m part2.sparse_retrieve --model data/part2_models/sparse_ft --split study --run_tag sparseFinetuned
"""
import argparse
import random
import shutil
from pathlib import Path

from part2.data import load_qrels, load_queries, train_val_split
from part2.dense_finetune import (MODEL_DIR, build_pairs, check_train_only, load_paragraph_texts,
                                  loss_rows, save_loss_chart)
from part2.sparse_retrieve import DEFAULT_MODEL


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base_model", default=DEFAULT_MODEL)
    p.add_argument("--out", default=str(MODEL_DIR / "sparse_ft"))
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch_size", type=int, default=16,
                   help="SPLADE scores every vocabulary word, so it needs more GPU memory than dense")
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--max_seq_length", type=int, default=256)
    p.add_argument("--doc_reg", type=float, default=3e-5, help="sparsity penalty weight for paragraphs")
    p.add_argument("--query_reg", type=float, default=5e-5, help="sparsity penalty weight for queries")
    p.add_argument("--val_ratio", type=float, default=0.1)
    p.add_argument("--val_distractor_papers", type=int, default=300)
    p.add_argument("--max_train_queries", type=int, default=0, help="only use N train queries (testing)")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    import torch
    from datasets import Dataset
    from sentence_transformers import SparseEncoder, SparseEncoderTrainer, SparseEncoderTrainingArguments
    from sentence_transformers.sparse_encoder.evaluation import SparseInformationRetrievalEvaluator
    from sentence_transformers.sparse_encoder.losses import SparseMultipleNegativesRankingLoss, SpladeLoss
    from sentence_transformers.training_args import BatchSamplers

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    # ---- data: Train only (identical to the dense fine-tuning) ----
    queries = dict(load_queries("train"))
    qrels = load_qrels("Train", "paragraph")
    train_ids, val_ids = train_val_split([q for q in queries if q in qrels], args.val_ratio, args.seed)
    if args.max_train_queries:
        train_ids = train_ids[:args.max_train_queries]
        val_ids = val_ids[:max(5, args.max_train_queries // 9)]
    check_train_only(train_ids + val_ids)

    needed = {d for q in train_ids + val_ids for d in qrels[q]}
    para_texts = load_paragraph_texts(needed, extra_papers=args.val_distractor_papers, seed=args.seed)
    train_pairs = build_pairs(train_ids, queries, qrels, para_texts)
    val_pairs = build_pairs(val_ids, queries, qrels, para_texts)
    print(f"Train queries {len(train_ids)} -> {len(train_pairs)} pairs | "
          f"Validation queries {len(val_ids)} -> {len(val_pairs)} pairs")

    train_ds = Dataset.from_dict({"anchor": [a for a, _ in train_pairs], "positive": [b for _, b in train_pairs]})
    val_ds = Dataset.from_dict({"anchor": [a for a, _ in val_pairs], "positive": [b for _, b in val_pairs]})

    val_corpus = {d: t for d, t in para_texts.items()
                  if d not in {x for q in train_ids for x in qrels[q]}}
    evaluator = SparseInformationRetrievalEvaluator(
        queries={q: queries[q] for q in val_ids},
        corpus=val_corpus,
        relevant_docs={q: set(qrels[q]) & set(val_corpus) for q in val_ids},
        ndcg_at_k=[10], mrr_at_k=[10], accuracy_at_k=[1, 10], precision_recall_at_k=[10],
        map_at_k=[100], name="val", show_progress_bar=False,
    )
    print(f"Validation corpus: {len(val_corpus):,} paragraphs")

    # ---- model + loss ----
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")
    model = SparseEncoder(args.base_model, device=device)
    model.max_seq_length = args.max_seq_length
    loss = SpladeLoss(model, loss=SparseMultipleNegativesRankingLoss(model),
                      document_regularizer_weight=args.doc_reg, query_regularizer_weight=args.query_reg)

    print("Validation BEFORE fine-tuning:", evaluator(model))

    targs = SparseEncoderTrainingArguments(
        output_dir=str(Path(args.out) / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.lr,
        warmup_ratio=0.1,
        fp16=(device == "cuda"),
        batch_sampler=BatchSamplers.NO_DUPLICATES,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        logging_steps=max(1, len(train_pairs) // args.batch_size // 20),
        seed=args.seed,
        report_to="none",
    )
    trainer = SparseEncoderTrainer(model=model, args=targs, train_dataset=train_ds,
                                   eval_dataset=val_ds, loss=loss, evaluator=evaluator)
    trainer.train()

    print("Validation AFTER fine-tuning (best epoch):", evaluator(model))
    out = Path(args.out)
    model.save(str(out))
    shutil.rmtree(out / "checkpoints", ignore_errors=True)
    save_loss_chart(loss_rows(trainer.state.log_history), out,
                    ylabel="SpladeLoss (ranking + sparsity penalty)")
    print(f"Saved model, loss_chart.png and loss_history.csv to {out}")


if __name__ == "__main__":
    main()
