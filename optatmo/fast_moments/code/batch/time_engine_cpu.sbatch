#!/bin/bash
#SBATCH --job-name=fast_moments_cpu
#SBATCH --partition=milano
#SBATCH --account=rubin:developers
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=optatmo/logs/fast_moments_cpu_%j.log
#
# Engine timing on a production-sized CPU allocation (4 cores), float64 then float32.
# Submit from the repository root:
#   cd ~/notebooks/rubin-work && sbatch optatmo/fast_moments/code/batch/time_engine_cpu.sbatch
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../../../..}"
set +e
source "$HOME/u/LSST/setup.sh"
set -e
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} NUMEXPR_MAX_THREADS=${SLURM_CPUS_PER_TASK:-4}
python optatmo/fast_moments/code/time_engine.py --visit 2026031500200 --n-bins 742
python optatmo/fast_moments/code/time_engine.py --visit 2026031500200 --n-bins 742 --x32
