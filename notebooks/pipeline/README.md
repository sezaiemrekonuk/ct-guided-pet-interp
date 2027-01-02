# Pipeline notebooks

The tools. A small fixed set of notebooks, each parameterised by a config YAML and run many
times with different configs:

| Notebook | Job |
| --- | --- |
| `download.ipynb` | fetch a public dataset (DEEP-PSMA / Zenodo) onto Drive, resumable |
| `00_inspect.ipynb` | geometry and SUV sanity check on one case |
| `suv_check.ipynb` | cohort-wide SUV conversion check: paired-FDG liver, liver variance shared with other organs, tumour sink |
| `01_preprocess.ipynb` | DICOM → NIfTI, SUV conversion, QC gate, CT onto the PET grid, body mask, splits |
| `02_degrade.ipynb` | frozen LR volumes by slice averaging |
| `03_train.ipynb` | trains whatever model the config names, resumes from the last epoch |
| `04_evaluate.ipynb` | evaluates a model or a baseline on val or test, writes `metrics_val.json` or `metrics.json`; also the CT-swap check |

Experiment identity lives in the config, not in the filename — twenty experiments produce twenty
YAMLs and no new notebooks. Adding a notebook here means adding a new *kind of job*, not a new
run.

`03_train` and `04_evaluate` take the runs of a session from the `QUEUE` form field in cell 2
(exp_ids or config paths, comma-separated; a headless run sets `$PETINTERP_CONFIGS`). Fill it in
Colab and leave it empty in git: a committed queue gets overwritten by the next experiment and
collides between people. What has run is in [`EXPERIMENTS.md`](../../EXPERIMENTS.md), why it ran is
in `paper/experiment_log.md`.

Every notebook opens with the same three cells:

```python
# 1 — bootstrap
!git clone $REPO /content/petinterp 2>/dev/null || git -C /content/petinterp pull
%pip install -qe /content/petinterp

# 2 — start the run
import petinterp
run = petinterp.start("configs/p4_unet_k2.yaml")

# 3 — do the work
petinterp.train(run)
```

Cells hold setup, config selection, calls into `src/petinterp` and display. No `def`, no
`class` — see CLAUDE.md rule 11. A helper written while experimenting moves into `src/` before
the commit.
