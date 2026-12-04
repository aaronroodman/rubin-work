#!/bin/bash
#SBATCH --job-name=refit_focal_gpu
#SBATCH --partition=hopper
#SBATCH --account=rubin:developers@hopper
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=optatmo/logs/refit_focal_gpu_%j.log
#SBATCH --open-mode=append
#
# refit_diag.py on one hopper GPU, Danish 1.2 corner start and old rotator angle: 20
# famcwfs_prod visits, five settings for the focal Zernike terms of the basis. Needs the
# CUDA JAX venv /sdf/group/rubin/u/roodman/venvs/jax_cuda.
# Preemptable-safe: the run date is fixed at first start (kept across a requeue, same
# job ID) and refit_diag.py skips fits already done. RUN_DATE (YYYYMMDD) adds to an
# earlier run directory.
# Submit from the repository root:
#   cd ~/notebooks/rubin-work && sbatch optatmo/psf_vs_cwfs/code/batch/refit_focal_gpu.sbatch
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../../../..}"
set +e
source "$HOME/u/LSST/setup.sh"
source /sdf/group/rubin/u/roodman/venvs/jax_cuda/bin/activate
set -e
python -c "import jax; print(jax.devices())"
DATEFILE=optatmo/logs/refit_focal_gpu_${SLURM_JOB_ID:-local}.date
[ -n "${RUN_DATE:-}" ] && echo "$RUN_DATE" > "$DATEFILE"
[ -s "$DATEFILE" ] || date +%Y%m%d > "$DATEFILE"
echo "== $(date) $(hostname) run date $(cat "$DATEFILE") restart ${SLURM_RESTART_COUNT:-0}"
python optatmo/psf_vs_cwfs/code/refit_diag.py --n-visits 20 --maxiter 5000 \
    --start old_table --rot old --label refit_focal \
    --settings old_300 old_long k6w6_long k6_long full_long \
    --run-date "$(cat "$DATEFILE")"
