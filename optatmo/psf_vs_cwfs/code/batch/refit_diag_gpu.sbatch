#!/bin/bash
#SBATCH --job-name=refit_diag_gpu
#SBATCH --partition=hopper
#SBATCH --account=rubin:developers@hopper
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=optatmo/logs/refit_diag_gpu_%j.log
#
# refit_diag.py on one hopper GPU: 20 famcwfs_prod visits, new and old basis, iteration
# limit 5000 and 300. Needs the CUDA JAX venv /sdf/group/rubin/u/roodman/venvs/jax_cuda.
# Submit from the repository root:
#   cd ~/notebooks/rubin-work && sbatch optatmo/psf_vs_cwfs/code/batch/refit_diag_gpu.sbatch
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../../../..}"
set +e
source "$HOME/u/LSST/setup.sh"
source /sdf/group/rubin/u/roodman/venvs/jax_cuda/bin/activate
set -e
python -c "import jax; print(jax.devices())"
python optatmo/psf_vs_cwfs/code/refit_diag.py --n-visits 20 --maxiter 5000
