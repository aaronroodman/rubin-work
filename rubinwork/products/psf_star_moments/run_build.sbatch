#!/bin/bash
#SBATCH --job-name=psf_star_moments
#SBATCH --partition=milano
#SBATCH --account=rubin:developers
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=08:00:00
#SBATCH --output=optatmo/logs/psf_star_moments_%A_%a.log
#
# Measure a list of visits into one psf_star_moments variant. Array task i of n
# measures visits i, i + n, ... of VISIT_FILE. Resumable: complete partitions are
# skipped.
#
# Submit from an s3df login node, from the repository root:
#   cd ~/notebooks/rubin-work && sbatch --array=0-49 \
#       --export=ALL,VISIT_FILE=<file>,STARS_VARIANT=nv-s80-c45 \
#       rubinwork/products/psf_star_moments/run_build.sbatch
set -eo pipefail                 # NOT -u: the lsst/conda activate scripts use unbound vars
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../../..}"
set +e
source "$HOME/u/LSST/setup.sh"
set -e
V=${STARS_VARIANT:-nv-s80-c45}
N=${SLURM_ARRAY_TASK_COUNT:-1}
I=${SLURM_ARRAY_TASK_ID:-0}
echo "== $(date) $(hostname)  psf_star_moments variant=$V task $I of $N  file=$VISIT_FILE"
python -m rubinwork.products.psf_star_moments.builders.build --variant "$V" \
    --visit-file "${VISIT_FILE:?set VISIT_FILE via --export}" \
    --task "$I" --n-tasks "$N" --skip-existing
echo "== $(date)  done"
