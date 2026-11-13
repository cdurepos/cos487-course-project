"""Shared pieces for Part 3 (LLM-based retrieval): paths, loading, run files and output caching.

Every Part 3 step saves its output to disk before the next step starts, so evaluation only
reads files and no LLM output is ever generated twice. The helpers here make that easy:
    - atomic_write / atomic_path: a file only appears once it is complete
    - JsonlCache: append-only cache keyed by id, so a crashed job resumes where it stopped
    - save_run_info: records model, prompt, seed and date next to every LLM output

Run every Part 3 script from the repository root, e.g.  python -m apps.llm.pipeline
"""
import contextlib
import datetime
import json
import os
import platform
from pathlib import Path

from part2.data import DATA_DIR, JSON_DIR, clean_text, load_queries, write_run  # noqa: F401 (re-exported)

TEAM = "marcelsSearchParty"
LLM_DIR = DATA_DIR / "llm"                       # everything Part 3 generates (not in git)
CAND_DIR = LLM_DIR / "candidates"
EXP_DIR = LLM_DIR / "expansions"
RERANK_DIR = LLM_DIR / "rerank"
RESCORE_DIR = LLM_DIR / "rescore"
RUN_DIR = DATA_DIR / "runs"                      # Part 3 run files
EVAL_DIR = DATA_DIR / "evaluation"               # Part 3 results
FIG_DIR = EVAL_DIR / "figures"

# Frozen baselines from Parts 1 and 2 (read only, never rerun)
PART1_RUN_DIR = DATA_DIR / "part1_runs"
PART2_RUN_DIR = DATA_DIR / "part2_runs"
BM25_RUN = "TheSearchParty_{level}_bm25_{split}.tsv"
SPLADE_FT_RUN = "marcelsSearchParty_{level}_sparseFinetuned_{split}.tsv"
SPLADE_FT_MODEL = DATA_DIR / "part2_models" / "sparse_ft"

LEVELS = ("paper", "paragraph")
SPLITS = ("study", "test")


def run_name(model, level, split, team=TEAM):
    """Spec file name, e.g. marcelsSearchParty_paragraph_Model1_study."""
    return f"{team}_{level}_{model}_{split}"


def paper_of(para_id):
    """'2408.00001_7' -> '2408.00001'"""
    return para_id.rsplit("_", 1)[0]


# ---------------------------------------------------------------- saving files safely

@contextlib.contextmanager
def atomic_path(path):
    """Yield a temporary path; rename it to `path` only if the block finishes without error."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        yield tmp
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def atomic_write(path, text):
    with atomic_path(path) as tmp:
        Path(tmp).write_text(text, encoding="utf-8")


def save_run_info(path, **info):
    """Write <path> as JSON with the settings that produced an output (for reproducibility)."""
    info.setdefault("date", datetime.datetime.now().isoformat(timespec="seconds"))
    info.setdefault("python", platform.python_version())
    for lib in ("torch", "transformers", "sentence_transformers"):
        try:
            info.setdefault(f"{lib}_version", __import__(lib).__version__)
        except Exception:      # library not installed (e.g. when running tests)
            pass
    atomic_write(path, json.dumps(info, indent=2, default=str))


class JsonlCache:
    """Append-only JSON-lines cache: one {"id": ..., <fields>} object per line.

    Lines are flushed as they are written, so if a long LLM job stops halfway, the next
    run loads what is already there and only generates the missing ids.
    """

    def __init__(self, path):
        self.path = Path(path)
        self.data = {}
        if self.path.exists():
            with open(self.path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:   # a line cut off by a crash: ignore it
                        continue
                    self.data[str(row["id"])] = row

    def __contains__(self, key):
        return str(key) in self.data

    def __len__(self):
        return len(self.data)

    def get(self, key, default=None):
        return self.data.get(str(key), default)

    def missing(self, keys):
        return [k for k in keys if str(k) not in self.data]

    def add_many(self, rows):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            for row in rows:
                row = dict(row, id=str(row["id"]))
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                self.data[row["id"]] = row
            f.flush()


# ---------------------------------------------------------------- run files

def read_run(path):
    """TREC run file -> {qid: [(doc_id, score), ...]} in file (rank) order."""
    run = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            p = line.split()
            if len(p) >= 5:
                run.setdefault(p[0], []).append((p[2], float(p[4])))
    return run


def save_run(run, model, level, split, top_k=100, run_dir=RUN_DIR):
    """Write one spec-named run file atomically and return its path."""
    name = run_name(model, level, split)
    path = Path(run_dir) / f"{name}.tsv"
    with atomic_path(path) as tmp:
        write_run(run, tmp, name, top_k)
    return path


def baseline_run_path(which, level, split):
    """Path of a frozen Part 1 / Part 2 run ('bm25' or 'splade_ft')."""
    if which == "bm25":
        return PART1_RUN_DIR / BM25_RUN.format(level=level, split=split)
    return PART2_RUN_DIR / SPLADE_FT_RUN.format(level=level, split=split)


def paper_run_from_paragraphs(para_run, k=100, fallback=None):
    """Paper score = score of its best paragraph (same rule as Part 2).

    para_run: {qid: [(paragraph_id, score), ...]} (any order).
    fallback: {qid: [(paper_id, score), ...]} used to fill the list up to k papers when the
    paragraphs cover fewer than k papers (e.g. a reranked top 100). Fallback papers are added
    in their own order, below every paper found from the paragraphs.
    """
    out = {}
    for qid, items in para_run.items():
        best = {}
        for pid, s in items:
            paper = paper_of(pid)
            if paper not in best or s > best[paper]:
                best[paper] = s
        ranked = sorted(best.items(), key=lambda x: -x[1])[:k]
        if fallback and len(ranked) < k:
            floor = (min(s for _, s in ranked) if ranked else 0.0)
            seen = {p for p, _ in ranked}
            extra = [p for p, _ in fallback.get(qid, []) if p not in seen][:k - len(ranked)]
            ranked += [(p, floor - 1.0 - i * 1e-3) for i, p in enumerate(extra)]
        out[qid] = ranked
    return out


# ---------------------------------------------------------------- candidates and paragraph text

def read_candidates(path, depth=None):
    """Candidate file (qid, paragraph_id, rank, score) -> {qid: [(paragraph_id, score), ...]}."""
    cands = {}
    with open(path, encoding="utf-8") as f:
        next(f)                                    # header
        for line in f:
            qid, pid, rank, score = line.rstrip("\n").split("\t")
            if depth is None or int(rank) <= depth:
                cands.setdefault(qid, []).append((pid, float(score)))
    return cands


def write_candidates(path, cands):
    with atomic_path(path) as tmp:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write("qid\tparagraph_id\trank\tscore\n")
            for qid in sorted(cands, key=int):
                for rank, (pid, s) in enumerate(cands[qid], start=1):
                    f.write(f"{qid}\t{pid}\t{rank}\t{s:.6f}\n")


def load_paragraph_texts(para_ids, json_dir=JSON_DIR):
    """{paragraph_id: cleaned text} for only the paragraphs we need (opens only their papers)."""
    wanted = {}
    for pid in para_ids:
        wanted.setdefault(paper_of(pid), set()).add(pid)
    texts = {}
    for paper, pids in wanted.items():
        path = Path(json_dir) / f"{paper}.json"
        if not path.exists():
            continue
        with open(path, encoding="utf-8") as f:
            paras = json.load(f)["paragraphs"]
        for pid in pids:
            if pid in paras:
                texts[pid] = clean_text(paras[pid])
    return texts


def queries_dict(split):
    return dict(load_queries(split))


def pick_device():
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"
