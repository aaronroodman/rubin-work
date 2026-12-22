#!/bin/bash
#SBATCH --job-name=refit_shift_fam
#SBATCH --partition=torino
#SBATCH --account=rubin:developers@torino
#SBATCH --qos=normal
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=03:00:00
#SBATCH --array=0-99
#SBATCH --output=smatrix/sparse_fit/output/logs/refit_shift_fam_%A_%a.log
#
# Danish fitted shift at all 770 FAM configurations, k = -2..2, three fit sets: the input of
# the fitted Z2/Z3 rows. Task = 2 x DOF + chunk (about 80 min each; MaxArraySize is 100).
# Make the run directory first, then submit from the repository root on an s3df node:
#   (cd smatrix/sparse_fit/code && python refit_shift.py --setup --date 20261222 --label refit_shift_fam)
#   cd ~/notebooks/rubin-work && SHIFT_DATE=20261222 sbatch smatrix/sparse_fit/code/run_refit_shift_fam.sbatch
set -eo pipefail                 # NOT -u: the lsst/conda activate scripts use unbound vars
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../../..}"
set +e
source "$HOME/u/LSST/setup.sh"
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd smatrix/sparse_fit/code
python refit_shift.py --dof $((SLURM_ARRAY_TASK_ID / 2)) --chunk $((SLURM_ARRAY_TASK_ID % 2)) \
    --nchunks 2 --fam-every 1 --cwfs-every 0 --no-check --ks -2 -1 0 1 2 --no-template \
    --label refit_shift_fam --date "${SHIFT_DATE:?set SHIFT_DATE}"
