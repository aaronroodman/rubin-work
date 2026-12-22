#!/bin/bash
#SBATCH --job-name=refit_shift
#SBATCH --partition=torino
#SBATCH --account=rubin:developers@torino
#SBATCH --qos=normal
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=02:00:00
#SBATCH --array=0-49
#SBATCH --output=smatrix/sparse_fit/output/logs/refit_shift_%A_%a.log
#
# One DOF per array task: Danish shift of 228 saved scan donuts at k = -1, 0, +1 for the
# three fit sets, and the traced positions of the same optics (about 35 min).
# Make the run directory first, then submit from the repository root on an s3df node:
#   (cd smatrix/sparse_fit/code && python refit_shift.py --setup --date 20261222)
#   cd ~/notebooks/rubin-work && SHIFT_DATE=20261222 sbatch smatrix/sparse_fit/code/run_refit_shift.sbatch
set -eo pipefail                 # NOT -u: the lsst/conda activate scripts use unbound vars
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../../..}"
set +e
source "$HOME/u/LSST/setup.sh"
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd smatrix/sparse_fit/code
python refit_shift.py --dof "$SLURM_ARRAY_TASK_ID" --date "${SHIFT_DATE:?set SHIFT_DATE}"
