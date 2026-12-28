"""Headless queue runner: what cell 3 of 03_train does, for a machine without a notebook.

    python -m petinterp.jobs p5_unet_x_k4 [more exp_ids]

The MareNostrum job (scripts/mn5_job.sh) calls this. It resumes exactly like the notebook does.
"""

from __future__ import annotations

import sys

import petinterp.runtime as rt


def main(argv: list[str]) -> None:
    for c in rt.queue(" ".join(argv)):
        run = rt.start(c)
        if "train" in run.cfg:  # torch is imported only here: classical baselines need no GPU stack
            from petinterp.train import train
            if len(train(run)) < run.cfg["train"]["epochs"]:
                run.log("training unfinished: submit the run again to resume it")
                continue  # evaluating now would score a half-trained checkpoint and cache it per patient
        from petinterp.evaluation.run import evaluate
        evaluate(run)


if __name__ == "__main__":
    main(sys.argv[1:])
