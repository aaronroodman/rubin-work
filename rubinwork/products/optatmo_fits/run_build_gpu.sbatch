#!/bin/bash
#SBATCH --job-name=optatmo_fits_gpu
#SBATCH --partition=hopper
#SBATCH --account=kipac:kipac@hopper
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=optatmo/logs/optatmo_fits_gpu_%A_%a.log
#
# GPU version of run_build.sbatch: the same builder and fits, on one hopper GPU. The
# stack python runs with the CUDA JAX plugin of /sdf/group/rubin/u/roodman/venvs/jax_cuda
# on PYTHONPATH. The venv is not activated: its interpreter belongs to the weekly it was
# made from and cannot load a later weekly's libraries. The plugin (0.10.2) must match
# the stack's jax version. Array task i of n fits visits i, i + n, ... of VISIT_FILE. Resumable:
# visits with a complete partition are skipped. MIN_DETECTORS (default 0) skips visits
# whose stars cover fewer detectors. SKIP_EXISTING=0 refits (overwrites) visits that
# already have a partition.
#
# Submit from an s3df login node, from the repository root:
#   cd ~/notebooks/rubin-work && sbatch --array=0-3 \
#       --export=ALL,VISIT_FILE=<file>,FITS_VARIANT=se50_34-ftf \
#       rubinwork/products/optatmo_fits/run_build_gpu.sbatch
set -eo pipefail                 # NOT -u: the lsst/conda activate scripts use unbound vars
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../../..}"
set +e
source "$HOME/u/LSST/setup.sh"
export PYTHONPATH="/sdf/group/rubin/u/roodman/venvs/jax_cuda/lib/python3.13/site-packages${PYTHONPATH:+:$PYTHONPATH}"
set -e
V=${FITS_VARIANT:-se50_34-ftf}
N=${SLURM_ARRAY_TASK_COUNT:-1}
I=${SLURM_ARRAY_TASK_ID:-0}
echo "== $(date) $(hostname)  optatmo_fits variant=$V task $I of $N  file=$VISIT_FILE"
python -c "import jax; print(jax.devices())"
python -m rubinwork.products.optatmo_fits.builders.build --variant "$V" \
    --visit-file "${VISIT_FILE:?set VISIT_FILE via --export}" \
    --task "$I" --n-tasks "$N" --min-detectors "${MIN_DETECTORS:-0}" \
    $([ "${SKIP_EXISTING:-1}" = 1 ] && echo --skip-existing)
echo "== $(date)  done"
