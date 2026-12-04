#!/bin/bash
#SBATCH --job-name=fam_covariance
#SBATCH --partition=milano
#SBATCH --account=rubin:developers@milano
#SBATCH --qos=normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=6:00:00
#SBATCH --output=logs/fam_covariance_%j.log
#
# One fam_covariance build: per-side DZ fits of the program's FAM triplets, then the
# intra-minus-extra and second-difference covariances. Not set current.
#
# Submit from an s3df login node, from the aos/ dir:
#   cd ~/notebooks/rubin-work/aos && sbatch --export=NONE run_fam_covariance.sbatch d14s-T614 20261204
# Watch:  tail -f "$(ls -t ~/notebooks/rubin-work/aos/logs/fam_covariance_*.log | head -1)"
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
mkdir -p logs
set +e
source "$HOME/u/LSST/setup.sh"
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd ..
echo "== $(date)  fam_covariance $1@$2"
python -m rubinwork.products.fam_covariance.builders.build_fam_covariance \
    --variant "$1" --build "$2" --workers 6
echo "== $(date)  done"
