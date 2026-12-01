# Part 2 Pipeline (marcelsSearchParty)

Personal working notes for COS487 Project Part 2. Submission **Nov 11**, presentation **Nov 12**.
**Everything (code, runs, paper, slides) done by Nov 7** so Nov 8-11 is presentation prep.

## What the spec asks (Project-Part_2.pdf)
> "Students will implement one dense retrieval model and one sparse neural retrieval model. You are welcome to explore innovative data cleaning and preprocessing techniques prior to retrieval. For each query, your system should retrieve the top-100 results."

> "Fine-tuning: Models must be fine-tuned only on the training queries. The study set and test set must not be used for any training purposes. In your report, include a loss diagram per epoch/step for both the training and validation sets."

## The one-sentence version
A Hugging Face model turns each paragraph and query into an embedding (a list of numbers capturing meaning); paragraphs whose numbers point the same direction as the query's rank highest. A sparse neural model does the same job with weighted words instead.

## Data (what Part 1 used, and what Part 2 uses)
| File | What it is | Part 2 use |
|---|---|---|
| `data/JSON Files/` | 34,308 papers, 2,275,574 paragraphs (raw text) | The corpus. Use raw text, keep stopwords |
| `data/Train.json` | 2,000 training queries (IDs 1-2000) | **Fine-tuning only**, split 90% train / 10% validation |
| `data/qrels/Train_paragraph_qrel.tsv` | 5,720 relevant (query, paragraph) pairs | The "right answers" fine-tuning learns from |
| `data/Study.json` + `data/qrels/Study_*` | 250 queries + judgments | Evaluation + significance only |
| `data/Test.json` | 250 queries, no judgments | Final runs + manual qrels |
| `data/processed/*.tsv` | Part 1 cleaned text (stopwords removed) | **Not** for transformers |

Note: Part 1 already read `data/Train.json` (`apps/processing/preprocess.py` lines 359-361) and Ella tuned BM25 on it (`apps/retrieval/bm25_grid_search.py` line 464). It is missing from Grace's local `data/` copy -> get it from the course download or Ella.

## Pipeline
1. **Load + light clean** raw paragraphs (strip markup, keep stopwords).
2. **Fine-tune dense model** on Train (90/10 split) starting from a science model on Hugging Face. Save loss chart (train + val).
3. **Dense retrieve**: embed all paragraphs + queries, top 100 paragraphs; paper score = best paragraph -> top 100 papers.
4. **Sparse neural model** (e.g. SPLADE): same outputs.
5. **Evaluate on Study**: nDCG, nDCG@5, MRR, P@5, P@10 (MRR/P@5 "any" and "full") + significance: dense vs sparse, each vs Part 1 BM25.
6. **Manual qrels**: grade best model's top-1 paragraph for all 250 Test queries (2 / 1 / 0).
7. **Paper + slides.**

## Where the Hugging Face model plugs in
- `fine_tune_sbert.py` line 69 `--base_model`: starting point that gets fine-tuned.
- Fine-tuned copy (`best_sbert_model`, line 70) encodes all paragraphs + queries (lines 180-194).
- `pretrained_sbert.py` line 31 `--model`: optional no-fine-tuning baseline.
- Test-only slices to remove before final runs: `fine_tune_sbert.py` line 102 `[:5]`, `pretrained_sbert.py` line 44 `[:2000]`.

## Dense model candidates
| Model | Analogy | Fits our code? |
|---|---|---|
| SciNCL (`malteos/scincl`) | Learned which papers belong together by following citations | Yes, drop-in `SentenceTransformer` |
| SPECTER2 (`allenai/specter2_base`) | Same idea, 6M+ citation triplets, separate query/paper adapters | Needs adapter code |
Both trained on title + abstract, not paragraph questions -> fine-tuning matters.

## Sparse vs dense
| | BM25 (Part 1) | Sparse neural (SPLADE) | Dense |
|---|---|---|---|
| Query becomes | weighted query words | weighted words + learned related words | 768 numbers |
| Zeros | almost all | almost all (~30,522 vocab) | none |
| Stored as | dict + inverted index | dict + inverted index | tensor |
| Explainable? | yes | yes | not directly |
Slogans: sparse "match the words, but smarter"; dense "match the meaning, whatever the words".

## Paper ranking choice
- Best paragraph ("find the needle, credit the haystack") = main method. 33 of 728 relevant Study paragraph judgments point at paragraph 1 (usually the abstract) -> ~95% of answers are in the body.
- Title + abstract ("judge the book by its cover") = optional extra model, Test only.

## Output files (Retrieval Results folder, names must be exact)
- `marcelsSearchParty_paper_dense_study.tsv`, `marcelsSearchParty_paragraph_dense_study.tsv`
- `marcelsSearchParty_paper_sparse_study.tsv`, `marcelsSearchParty_paragraph_sparse_study.tsv`
- `marcelsSearchParty_paper_dense_test.tsv`, `marcelsSearchParty_paragraph_dense_test.tsv`
- `marcelsSearchParty_paper_sparse_test.tsv`, `marcelsSearchParty_paragraph_sparse_test.tsv`
- `marcelsSearchParty_qrel_part2_test.tsv` (qid 0 paraid relevance)

## Plan (done by Nov 7, prep Nov 8-11)
| Day | Do | Check yourself |
|---|---|---|
| Fri Oct 30 | Get `Train.json`; set up env on school GPU server; quick pretrained test of SciNCL vs SPECTER2 on Study | Train.json has 2,000 queries, IDs 1-2000 |
| Sat Oct 31 - Sun Nov 1 | Fine-tune dense on Train; loss chart; full dense Study + Test runs | Loss goes down; no Study/Test IDs in training |
| Mon Nov 2 - Tue Nov 3 | Sparse neural model runs | 100 results per query, right file names |
| Wed Nov 4 | Evaluation + significance; pick best model | Numbers match `evaluate.py` output |
| Thu Nov 5 | Manual qrels (250 Test queries); success/failure examples | Grades are consistent |
| Fri Nov 6 | Paper draft (Grace drafts from skeleton, Claude reviews) | Every claim has a number or table |
| Sat Nov 7 | Paper final, slides draft, package Retrieval Results + code zip | File names exact |
| Sun Nov 8 - Wed Nov 11 | Presentation prep; submit by 11:59 PM Nov 11 | |

## Open questions (for the professor)
1. Is `Train.json` the right training set? (Part 1 used it.)
2. Must the sparse model also be fine-tuned?
3. Which science model was the hint?
4. GPU memory on the school server (~7 GB for 2.28M x 768 vectors).
