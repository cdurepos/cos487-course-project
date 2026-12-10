# COS487 Information Retrieval - Course Project
Search Party's course project for COS487 Information Retrieval at the University of Southern Maine. The repository holds the search interface and the retrieval experiments.

## Team Details
Name: Search Party

Members:
- Clayton Durepos (Contact)
- Ella Hawkins

## Repository Structure

```text
src/                   Corpus, queries, qrels, indexes, generated replies, metrics, and runs
bin/                   Install and run scripts
src/
├── processing/        Corpus preprocessing for BM25
├── baseline/          BM25 indexing and search code from part1
├── generate.py        Generate and save one reply per query
├── retrieval.py       BM25 search of the original query or a saved reply
├── evaluate.py        Run retrieval and score the results
└── utils.py           Paths and prompts shared by more than one module
```

## Use Guide

### Data Setup
Users must download COS487 Information Retrieval course data files. For installation, ~9GB of disk space is required. Arrange data files as specified below.
```text
data/
├── JSON Files/     Unzipped data corpus
├── qrels/          QREL files
└── queries/        Query files
    ├── Train.json
    ├── Study.json
    └── Test.json
```

This part of the project (Part 3) reuses runs from Part 1's best performing BM25 system and Part 2's best performing dense model, in evaluation:
```bash
TheSearchParty_paper_bm25_study.tsv
TheSearchParty_paragraph_bm25_study.tsv
TheSearchParty_paper_qwen_finetuned_from_paragraphs_study.tsv
TheSearchParty_paragraph_qwen_finetuned_study.tsv
```

 To reproduce the BM25 runs, 
```bash
git checkout part1
```

And follow the README instructions. 

Similarly, to reproduce the dense model runs,
```bash
git checkout part2
```

And follow the README instructions.

If you already have access to the run files, place them in `data/runs/`.

### Quick Run
To run generation, retrieval, and evaluation on Linux or MacOS, first set up the data (as outlined above). Then, run the following commands in a bash terminal from the repository root.

To set up environment and install dependencies:

```bash
bash bin/install.sh
```

To run retrieval and evaluation:

```bash
# with default data directory (./data)
bash bin/run.sh

# with other data directory (e.g., ./path/to/data)
bash bin/run.sh --data_dir ./path/to/data
```

### Manual Run
Install Python dependencies once from the repository root:

```bash
pip install -r requirements.txt
```

From the repository root, with dependencies installed:

```bash
python -m src.generate
```
Writes one reply file per query set and prompt under `data/generated/`. Study generation time and token count are written under `data/metrics/generation/`. The run uses seed 42.

```bash
python -m src.processing.preprocess
python -m src.baseline.index
```

Preprocessing writes the cleaned corpus. Indexing builds the stemmed paragraph and paper indexes under `data/indexes/`.

`src/baseline/config.yaml` contains the parameters utilized in Part 1 of this project for the best-performing BM25 system. To reproduce these values:
```bash
python src/baseline/grid-search.py
```
This step is optional.

```bash
python -m src.evaluate
```
Searches the saved replies with BM25 on Study and Test. Study scores include the Part 1 BM25 runs and the Part 2 Qwen runs, and those runs are part of the significance tests. Study retrieval metrics are written under `data/metrics/` and runs are written to `data/runs/`.

## Course Required Documentation

### Team Member Contributions

#### Clayton Durepos

##### Repo
- Evaluation pipeline: `src/evaluate.py`
- Retrieval wrapper: `src/retrieval.py`
- Generation:  `src/generate.py`
- Repo utils: `src/utils.py`

##### Paper
- Introduction
- Methodology
- Results

#### Ella Hawkins

##### Repo
- BM25 indexing and retrieval: `src/baseline/index.py`, `src/baseline/bm25.py`
- Grid search: `src/baseline/grid-search.py`
- Bash scripts: `bin/install.sh`, `bin/run.sh`

##### Paper
- Abstract
- Analysis
- Conclusion