"""Headless queue runner: what cell 3 of 03_train does, for a machine without a notebook.

    python -m petinterp.jobs p5_unet_x_k4 [more exp_ids]
    python -m petinterp.jobs --evaluate --subset val --ct air --ct mirror --ct shift p5_unet_x_k4

The MareNostrum job (scripts/mn5_job.sh) calls the first form. It resumes exactly like the notebook
does. The second scores finished runs again without training: --subset (default val and test) and
--ct (default real; the others are the CT-swap check, see evaluation/run.py) can be repeated.
"""

from __future__ import annotations

import argparse
import json
import sys

import petinterp.runtime as rt
from petinterp.evaluation import run as ev


def main(argv: list[str]) -> None:
    p = argparse.ArgumentParser(prog="petinterp.jobs")
    p.add_argument("exp_ids", nargs="+")
    p.add_argument("--evaluate", action="store_true", help="score finished runs, train nothing")
    p.add_argument("--subset", action="append", choices=ev.SUBSETS)
    p.add_argument("--ct", action="append", choices=ev.CT_MODES)
    a = p.parse_args(argv)
    for c in rt.queue(" ".join(a.exp_ids)):
        run = rt.start(c)
        if "train" in run.cfg:
            if a.evaluate:
                h = run.dir / "train_history.json"
                epochs = len(json.loads(h.read_text(encoding="utf-8"))) if h.exists() else 0
            else:  # torch is imported only here: classical baselines need no GPU stack
                from petinterp.train import train
                epochs = len(train(run))
            if epochs < run.cfg["train"]["epochs"]:
                run.log("training unfinished: submit the run again to resume it")
                continue  # evaluating now would score a half-trained checkpoint and cache it per patient
        for ct in a.ct or ["real"]:
            for subset in a.subset or ev.SUBSETS:
                ev.evaluate(run, subset, ct)


if __name__ == "__main__":
    main(sys.argv[1:])
