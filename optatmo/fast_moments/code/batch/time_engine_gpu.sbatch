#!/bin/bash
#SBATCH --job-name=fast_moments_gpu
#SBATCH --partition=hopper
#SBATCH --account=rubin:developers@hopper
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=optatmo/logs/fast_moments_gpu_%j.log
#
# Engine timing on one H200 GPU, float64 then float32. Needs the CUDA JAX venv
# /sdf/group/rubin/u/roodman/venvs/jax_cuda (stack site-packages plus jax[cuda12]).
# Submit from the repository root:
#   cd ~/notebooks/rubin-work && sbatch optatmo/fast_moments/code/batch/time_engine_gpu.sbatch
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../../../..}"
set +e
source "$HOME/u/LSST/setup.sh"
source /sdf/group/rubin/u/roodman/venvs/jax_cuda/bin/activate
set -e
python -c "import jax; print(jax.devices())"
python optatmo/fast_moments/code/time_engine.py --visit 2026031500200 --n-bins 742
python optatmo/fast_moments/code/time_engine.py --visit 2026031500200 --n-bins 742 --x32
