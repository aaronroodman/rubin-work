#!/bin/bash
#SBATCH --job-name=tilt_rows
#SBATCH --partition=torino
#SBATCH --account=rubin:developers@torino
#SBATCH --qos=normal
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=01:30:00
#SBATCH --array=0-49
#SBATCH --output=smatrix/tilt_rows/output/logs/trace_%A_%a.log
#
# One DOF per array task: image positions at the 940 sparse_fit scan points (about 35 min).
# Submit from an s3df login node, from the repository root:
#   cd ~/notebooks/rubin-work && TRACE_DATE=20261222 sbatch smatrix/tilt_rows/code/run_trace.sbatch
set -eo pipefail                 # NOT -u: the lsst/conda activate scripts use unbound vars
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../../..}"
set +e
source "$HOME/u/LSST/setup.sh"
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python smatrix/tilt_rows/code/trace_rows.py --dof "$SLURM_ARRAY_TASK_ID" --date "${TRACE_DATE:?set TRACE_DATE}"
