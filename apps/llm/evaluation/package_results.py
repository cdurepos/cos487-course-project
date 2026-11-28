"""Step 10: build and check the "Retrieval Results" folder for submission.

Spec: 12 tab-separated, 6-column TREC files named teamName_{paper,paragraph}_Model{1,2,3}_{study,test}.tsv
in a folder named "Retrieval Results"; incorrect names or formats score zero. The format checks
are Part 2's (part2.package_results.check_run): 6 columns, Q0, every query present, at most 100
results, ranks in order, no duplicates.

Workflow 4 (Model4) is beyond the three models the spec names, so it is left out unless
--include_model4 is given (ask the professor first).

Run from the repository root:
    python -m apps.llm.evaluation.package_results
"""
import argparse
import json
import shutil
from pathlib import Path

from apps.llm.common import DATA_DIR, LEVELS, RUN_DIR, SPLITS, run_name

OUT = Path("Retrieval Results")


def required_names(models):
    return [f"{run_name(m, level, split)}.tsv" for split in SPLITS for level in LEVELS for m in models]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--include_model4", action="store_true")
    p.add_argument("--out", default=str(OUT))
    args = p.parse_args()

    from part2.package_results import check_run
    models = ["Model1", "Model2", "Model3"] + (["Model4"] if args.include_model4 else [])
    qids = {s: [str(q["query_id"]) for q in json.load(open(DATA_DIR / f"{s.capitalize()}.json"))] for s in SPLITS}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ok = True
    for name in required_names(models):
        src = RUN_DIR / name
        if not src.exists():
            print(f"MISSING  {name}")
            ok = False
            continue
        problems = check_run(src, qids["study" if name.endswith("_study.tsv") else "test"])
        hard = [x for x in problems if not x.startswith("note:")]
        ok &= not hard
        shutil.copy2(src, out / name)
        print(f"{'OK     ' if not hard else 'PROBLEM'}  {name}" + "".join(f"\n         - {x}" for x in problems))
    print(f"\n{'All files ready' if ok else 'Fix the items above before submitting'}: {out}/")


if __name__ == "__main__":
    main()
