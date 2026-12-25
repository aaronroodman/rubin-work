#!/bin/bash
#SBATCH --job-name=full_smatrix
#SBATCH --partition=torino
#SBATCH --account=rubin:developers@torino
#SBATCH --qos=normal
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --output=smatrix/logs/full_smatrix_%j.log
#
# The sensitivity stage of one full_smatrix build, whose modes stage has already run:
# 1 + ndof perturbed telescopes over 32 processes.
#
# Submit from an s3df login node, from the repository root:
#   cd ~/notebooks/rubin-work && FSM_VARIANT=bend_zemax FSM_BUILD=20261225 \
#       sbatch rubinwork/products/full_smatrix/run_build.sbatch
set -eo pipefail                 # NOT -u: the lsst/conda activate scripts use unbound vars
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../../..}"
set +e
source "$HOME/u/LSST/setup.sh"
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
: "${FSM_VARIANT:?set FSM_VARIANT}" "${FSM_BUILD:?set FSM_BUILD}"
echo "== $(date)  full_smatrix variant=$FSM_VARIANT build=$FSM_BUILD"
python -m rubinwork.products.full_smatrix.builders.build --variant "$FSM_VARIANT" \
    --build "$FSM_BUILD" --stage smatrix --jobs "${SLURM_CPUS_PER_TASK:-32}"
echo "== $(date)  done"
