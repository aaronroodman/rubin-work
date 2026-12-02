#!/bin/bash
#SBATCH --job-name=optatmo_fits
#SBATCH --partition=milano
#SBATCH --account=rubin:developers
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=14:00:00
#SBATCH --output=optatmo/logs/optatmo_fits_%A_%a.log
#
# Fit a list of visits into one optatmo_fits variant. Array task i of n fits visits
# i, i + n, ... of VISIT_FILE; about 48 min per visit, so keep n near visits / 12
# for the 14 h limit. Resumable: visits with a complete partition are skipped.
# MIN_DETECTORS (default 0) skips visits whose stars cover fewer detectors.
#
# Submit from an s3df login node, from the repository root:
#   cd ~/notebooks/rubin-work && sbatch --array=0-99 \
#       --export=ALL,VISIT_FILE=<file>,FITS_VARIANT=se50_34-ftf \
#       rubinwork/products/optatmo_fits/run_build.sbatch
set -eo pipefail                 # NOT -u: the lsst/conda activate scripts use unbound vars
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../../..}"
set +e
source "$HOME/u/LSST/setup.sh"
set -e
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
V=${FITS_VARIANT:-se50_34-ftf}
N=${SLURM_ARRAY_TASK_COUNT:-1}
I=${SLURM_ARRAY_TASK_ID:-0}
echo "== $(date) $(hostname)  optatmo_fits variant=$V task $I of $N  file=$VISIT_FILE"
python -m rubinwork.products.optatmo_fits.builders.build --variant "$V" \
    --visit-file "${VISIT_FILE:?set VISIT_FILE via --export}" \
    --task "$I" --n-tasks "$N" --skip-existing --min-detectors "${MIN_DETECTORS:-0}"
echo "== $(date)  done"
