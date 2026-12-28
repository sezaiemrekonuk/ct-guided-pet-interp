#!/bin/bash -l
# One experiment on one H100 of MareNostrum 5 ACC. Submitted by scripts/launch.py, which passes
# account, qos, time, name and log file. Arguments: base scratch commit exp_id [modules]
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --gres=gpu:1
set -eo pipefail
base=$1 scratch=$2 commit=$3 exp_id=$4 modules=$5
# shellcheck disable=SC2086
[ -z "$modules" ] || module load $modules
unset PYTHONPATH PYTHONHOME                # set by the python modules; ours comes below
export PETINTERP_SITE=mn5
export PETINTERP_ROOT=$base/PETInterp
export PETINTERP_SCRATCH=$scratch          # the patient cache survives the job, unlike $TMPDIR
export HF_HOME=$base/hf HF_HUB_OFFLINE=1   # no internet on the cluster
export PYTHONPATH=$base/code/$commit/src
cd "$base/code/$commit"
exec "$base/venv/bin/python" -u -m petinterp.jobs "$exp_id"
