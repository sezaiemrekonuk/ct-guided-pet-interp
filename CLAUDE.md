# CLAUDE.md — working rules

Governs every session in this repository. When a request conflicts with a rule here, say so
before acting.

Project: CT-guided PET through-plane slice interpolation (PSMA PET/CT). Two people, training on
Colab and MareNostrum 5, paper as the deliverable. See `README.md` for the layout.

## Problem spec

Input `PET_sparse ∈ R^(H×W×(D/k))` + `CT_full ∈ R^(H×W×D)` → output `PET_dense ∈ R^(H×W×D)`.
PSMA is primary; FDG only in the generalization experiment. Every model reports k = 2, 3 and 4.
Always apply measurement consistency, in the loss or after inference:
`pred ← pred + upsample(measured − avg_k(pred))`. No model ships without it.

## Working rules

1. **Configs, not constants.** Every run is a versioned YAML in `configs/`, prefixed `p<N>_` where
   N is its phase directory under `docs/phases/` (0–6, the only phase numbering this repo uses) —
   the 2.5D U-Net at k=2 is `p4_unet_k2.yaml`. No hard-coded parameters leak into code: paths,
   hyperparameters, seeds, degradation factors and split file names all come from the config.
   A run is reproducible from its YAML alone. The config carries the `exp_id`, and every run
   archives its own config snapshot, git SHA and a working-tree `dirty` flag into
   `runs/<exp_id>/` — a run made on a dirty tree cannot go into the paper, because nobody can
   say which code produced it.

2. **Metrics in, tables out.** Every experiment writes `results/<exp_id>/metrics.json`;
   `scripts/make_tables.py` turns those into `paper/tables/` as CSV and LaTeX (booktabs). Tables
   are NEVER written by hand — a wrong number is fixed in the metrics or the generator. An
   analysis notebook calls that generator; it never grows its own copy of it.
   `EXPERIMENTS.md` is generated the same way, by `scripts/make_experiments_index.py`: every
   config with its owner, status and headline numbers, regenerated in the same commit as a new
   config or new results, so every run is visible from a checkout without reading history.

3. **Figures are generated.** Comparison figures (axial / coronal / sagittal + error map + lesion
   zoom) come from `scripts/make_figures.py` into `paper/figures/` as 300-dpi PDFs. No
   screenshots, no manual cropping, and no figure assembled inside a notebook cell — the
   notebook calls the generator and displays what comes back.

4. **`paper/references.bib` is live.** The moment a method, baseline, dataset or tool is used, its
   BibTeX entry is added — not at writing time. Datasets use the mandatory citation format on
   their TCIA / Zenodo page (data citation + publication citation + TCIA acknowledgement).

5. **Log it the day it happens, in your own voice.** `paper/experiment_log.md` gets an entry per
   run — date, exp_id, hypothesis, result, decision — and for anything else that moves the
   project: a dataset obtained, a preprocessing choice, an idea dropped, a bug that changed a
   number. Failed runs too; a negative result we can cite beats a run we forgot. Write like a
   person telling a colleague what you did and why — prose, first person, reasoning included. No
   template dumps, no status-report voice, no bullet skeletons; this is the raw material for
   Methods and Discussion.

6. **Baselines share one interface.** RIFE, FILM, SAINT and I3Net are separate modules under
   `baselines/`, all driven through `scripts/evaluate.py` (input: LR volume + CT, output: HR
   volume). Metric code exists exactly once, in `src/petinterp/evaluation/` — neither a
   baseline nor a notebook carries its own PSNR/SSIM. Baselines are retrained under OUR averaging degradation, our split
   and our metric code, never their published decimation protocol, or the comparison is unfair.

7. **Splits and seeds are immutable.** `splits/*.json` and degradation seeds are frozen once
   written. A change means a NEW versioned file (`split_v2.json`) plus a rationale entry in the
   experiment log. Never edit an existing split file in place. The same applies to derived data
   on Drive: `data/processed/v1/` and `data/degraded/v1/` are frozen once written, each carries a
   `manifest.json` (config snapshot, config hash, date, patient count, exclusions), and a change
   creates `v2` rather than overwriting `v1`. Splits are 70/10/20, patient-level,
   stratified by lesion presence. Degraded test volumes are generated once and written to disk —
   never re-sampled per epoch; a fixed seed alone does not guarantee this.

8. **Everything long resumes — not just training.** Colab disconnects, quota exhaustion and the
   session ceiling are the normal working mode; a one-shot run that restarts from zero is
   unaffordable. Two mechanisms, never conflated:
   - **Splittable stages** (preprocessing, degradation, inference, metrics) write one output file
     per patient and skip what already exists — the filesystem is the checkpoint. Prefer this
     wherever a stage can be split at all.
   - **Training** writes a checkpoint every epoch to Drive: model, optimizer, scheduler, epoch,
     RNG state and the config hash. `max_session_hours` in the config stops the loop cleanly when
     the session budget runs out; re-running the same cell continues from the last epoch.

   **Every write is atomic**: write `<name>.tmp`, then `os.replace` onto the final name. Without
   it, a runtime killed mid-write leaves a truncated file that *exists*, is therefore skipped on
   the next pass, and enters training as silently corrupt data.

9. **Milestones update the docs.** At each milestone, update the corresponding phase README under
   `docs/phases/` and the relevant draft section under `paper/draft/`. Then tag
   `phase-X-complete`, X matching that same 0–6 numbering.

10. **Code by function, docs by phase, notebooks by job.** Code is organized by function under
    `src/petinterp/`, never by phase. Phase directories under `docs/` hold narrative and evidence
    only, importing from `src/petinterp` rather than duplicating code. Notebooks are named for
    the job they do, never for the phase or the experiment they happen to serve.

11. **Two execution surfaces, and a notebook holds no logic.** A run trains on Colab, from a
    notebook, or on MareNostrum 5, from `scripts/launch.py` (`petinterp.jobs` runs the same
    train-then-evaluate queue as cell 3 of `03_train`). Data jobs run on Colab only. One exp_id is
    trained in one place: `runs/<exp_id>/site.txt` names it, and `train()` refuses elsewhere.
    Notebooks: `notebooks/pipeline/` for the config-driven tools (inspect, preprocess, degrade,
    train, evaluate), `notebooks/analysis/` for paper assets — one notebook per section or
    figure, created when the result it describes exists, never pre-created empty. A cell may
    contain setup, config selection, a call into `src/petinterp` and display; a `def` or `class`
    in a cell is forbidden and moves to `src/` before the commit. The run queue is a form field,
    filled per session and never committed (`runtime.queue()`): a committed list is overwritten by
    the next experiment and collides between people. Notebooks are committed with
    outputs stripped; the executed copy goes to `runs/<exp_id>/notebook.html` on Drive (a
    MareNostrum run has `log.txt` instead). Runs that are compared with each other should share a
    GPU type; `provenance.json` records site and GPU. Training needs a CUDA GPU: TPU is not
    supported and no `torch_xla` path is opened. The Mac is for development and smoke runs only; the 4070/5080 are optional and run
    the same configs through a different `paths.local.yaml`.

12. **Drive is the root of heavy I/O, and configs never name a machine path.** Data, checkpoints
    and run archives live in the shared `PETInterp/` Drive folder; the repository carries no
    data. Configs address everything relative to a root, and the root comes from the gitignored
    `paths.local.yaml`, so one config runs unchanged on Colab, on MareNostrum, on a GPU laptop and
    on the Mac. MareNostrum cannot reach Drive: `scripts/launch.py` copies the frozen data there and
    the runs back, and Drive stays the permanent copy.
    Each run gets `runs/<exp_id>/` on Drive holding `config.yaml`, `provenance.json`, an
    append-only `log.txt`, `checkpoints/`, `metrics.json` and `notebook.html`. `metrics.json` is
    additionally committed under `results/<exp_id>/` so the table generator runs from a git
    checkout alone, with no Drive access.

## Adding an experiment

The procedure for a new run, by a person or an agent. Every step is one of the rules above; this is
the order they apply in.

1. Write `configs/p<N>_<name>.yaml` (rule 1). Its first comment line says what the run is and why,
   in one sentence — EXPERIMENTS.md shows that sentence. Never edit a config that has started
   training: train.py refuses to resume once the config's hash changes; make a new config.
2. Do **not** touch cell 2 of `03_train.ipynb` or `04_evaluate.ipynb`. Launch the run as described
   below, or give the person the queue to paste into the `QUEUE` field, e.g.
   `p5_unet_x_k4, p5_unet_x_k3, p5_unet_x_k2`.
3. Write the `paper/experiment_log.md` entry (rule 5), including the queue order and why.
4. Run `python scripts/make_experiments_index.py` and commit `EXPERIMENTS.md` with the config.
   The pre-commit hook fails the commit if it is stale (`pre-commit install`, once per machine).
5. When results arrive: commit `results/<exp_id>/metrics.json`, regenerate tables (rule 2) and
   EXPERIMENTS.md in the same commit.

To answer "what has run / what is pending / who ran it", read `EXPERIMENTS.md`, not git log.

## Launching a run

The person says **"run X on marenostrum"** or **"run X on colab"**. `docs/launching.md` is the manual.
If X or the site is unclear, ask; never pick a site or add an experiment yourself. GPU hours are a
shared, limited budget.

Both start the same way:

1. Resolve X to exp_ids and look them up in `EXPERIMENTS.md`. Say so if one is already done.
2. If anything has to change first, get it to `main`: a new config with its log entry and
   `EXPERIMENTS.md` may be committed directly, a change to code goes through a PR. Commit with the
   person's own git identity and credentials, with no co-author or "generated by" lines. If nothing
   has to change, make no commit.
3. Check that the commit is on `origin/main`. With a PR open, stop and ask the person to merge it.

**"Run on marenostrum": prepare it, but do not submit it.** End with one block the person can paste,
the real path and exp_ids filled in, and say what it will use (jobs, GPUs, queue):

```
cd /path/to/ct-guided-pet-interp && git switch main && git pull --ff-only && \
python3 scripts/launch.py mn5 submit p5_unet_x_k4 p5_unet_x_k3
```

It is for the laptop's own terminal, not for an ssh session on the cluster: the cluster reaches
neither GitHub nor Drive. Several exp_ids become several jobs with one GPU each. For the first run of
new model code use one exp_id and `--debug`. When the person asks later, `mn5 status`, `mn5 log` and
`mn5 pull` are yours to run; `submit`, `cancel` and `setup` are theirs.

**"Run on colab": start it if a session is open.** `colab sessions` shows that. If one is, run
`python3 scripts/launch.py colab submit EXP_ID ..` and name the session and exp_ids. If not, give the
person this block, because Google asks them for their Drive consent:

```
cd /path/to/ct-guided-pet-interp && git switch main && git pull --ff-only && \
python3 scripts/launch.py colab open && python3 scripts/launch.py colab submit p5_unet_x_k4
```

For someone working in the browser, give the `QUEUE` string for `03_train.ipynb` instead.

On both sites:

- `--takeover` moves an unfinished run between sites. Use it only when the person confirms that the
  other site has stopped.
- MareNostrum accounts are personal. Work through the ssh alias that is already set up; never ask
  for, read or print a password or a private key, and keep usernames out of commits.
- No institutional patient data goes to either site without the person confirming that it may.

## Domain guardrails

Non-negotiable. Violating one invalidates the experiment, not just the code.

- **Degradation is slice AVERAGING, never decimation.** A thick slice is the mean of the thin
  slices, as the scanner integrates counts. Decimation is a physically different problem.
- **PET intensities are absolute SUV.** Never patient-wise min-max normalization. The PSMA
  transform is `log(1+SUV)/log(1+50)`; the [0, 50] clip is an ablation, never the default, and
  [0, 15] crushes lesion peaks. Metrics are computed in SUV space after the inverse transform.
- **CT onto the PET grid, never the reverse**, with HU clipped [−1000, +1000] → [−1, 1].
  Same-session PET/CT is already aligned — grid matching only, no deformable registration.
- **Data splits are patient-level, never slice-level.** Slice-level splitting leaks neighboring
  anatomy into the test set and inflates every metric.
- **SUV conversion check per patient**: FDG liver SUVmean 1.3–3.0 (EANM guideline,
  Boellaard 2015; log 2026-11-18). Out-of-range FDG means
  broken SUV conversion (decay correction, injected dose, weight units) — fix the conversion
  before trusting anything downstream. PSMA liver SUVmean is recorded, never a gate: it falls with
  tumour burden and varies with tracer and uptake time (DEEP-PSMA: 39/100 below 4 with the paired
  FDG liver in range in 38 of them, log 2026-10-12). A PSMA scan is checked through its paired FDG
  scan where one exists; a PSMA source without one needs its own conversion check before use. On
  PSMA, kidneys and bladder must also be the brightest structures present.
- **QC gate before a patient enters a split:** affine orientation consistent, no NaN or negative
  SUV, at least 40 slices. Anything else is excluded, and the exclusion is logged.
- **Never augment along z** — the problem is defined in z. L-R flip and in-plane rotation only.
- **No adversarial / GAN loss.** Hallucinated SUV values are not clinically defensible.
- **Default loss is `0.84·MS-SSIM + 0.16·L1`**, never a pure SSIM-family loss alone (training is
  unstable); lesion voxels are weighted 5–10× or they vanish into the aggregate.
- **Report lesion-stratified metrics** — SUVmax bias, small lesions (<1 mL), bladder-adjacent
  lesions (within 2 cm of the bladder mask) — alongside global PSNR/SSIM/NRMSE computed inside
  the body mask only. Air inflates full-FOV metrics; global numbers hide the failures that matter.
  Significance is Wilcoxon signed-rank, patient-paired, Bonferroni-corrected.

## Background

`docs/problem-definition.md` is the reference framing document — clinical motivation, dataset
choices, the model ladder, literature baselines, rejected alternatives. Read it before writing
paper text or when a design decision needs justification.

`docs/superpowers/specs/2026-08-27-colab-first-workflow-design.md` is the reference document for
rules 8, 11 and 12 — why the code is cloned rather than kept on Drive, why notebooks split into
`pipeline/` and `analysis/`, why resume is two mechanisms, and what was rejected on the way. Read
it before changing how a run is launched, stored or resumed.
