"""Run the whole pipeline (or selected stages) end to end.

    python run_all.py                 # everything, A1 -> A10, A12, then manifest (A11)
    python run_all.py --stage audit   # one stage (its inputs must already exist)
    python run_all.py --from evaluate # a stage and everything after it
    python run_all.py --quick         # 200 bootstrap replicates (fast check)
"""
import argparse
import sys
import time

from src import config as C

STAGES = ["load", "clean", "split", "eda", "features", "train", "evaluate",
          "audit", "mitigation", "privacy", "robustness", "multiseed", "manifest"]
LABELS = {"load": "A1 load + schema", "clean": "A2 clean", "split": "A2 split",
          "eda": "A3 EDA + inference", "features": "A4 features",
          "train": "A5 train models", "evaluate": "A6 evaluate",
          "audit": "A7 fairness audit", "mitigation": "A8 mitigation",
          "privacy": "A9 differential privacy", "robustness": "A10 robustness",
          "multiseed": "A12 multi-seed mitigation",
          "manifest": "A11 results manifest"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=STAGES, nargs="+")
    ap.add_argument("--from", dest="start", choices=STAGES)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if a.quick:
        C.N_BOOT = 200
    stages = a.stage or (STAGES[STAGES.index(a.start):] if a.start else STAGES)

    import importlib
    C.ensure_dirs()
    t_all = time.time()
    for s in stages:
        mod = importlib.import_module(f"src.{s}")
        t0 = time.time()
        print(f"\n=== {LABELS[s]} ===", flush=True)
        mod.run()
        print(f"--- {LABELS[s]} finished in {time.time() - t0:.1f}s", flush=True)
    print(f"\nAll done in {(time.time() - t_all) / 60:.1f} min. Outputs: results/tables, "
          "results/figures. Run `python -m pytest -q` for the test-suite.")


if __name__ == "__main__":
    sys.exit(main())
