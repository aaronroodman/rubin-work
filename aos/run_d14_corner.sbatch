#!/bin/bash
#SBATCH --job-name=d14_corner
#SBATCH --partition=torino
#SBATCH --account=rubin:developers@torino
#SBATCH --qos=normal
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/d14_corner_%j.log
#
# wfs_corner_compare d14s-fam_infocus and its aos/cwfs plots, against the cwfs_tables and
# fam_tables builds of the same date.  The corner chain of run_d14_sparse.sbatch, run on
# its own.
#
# Submit from an s3df login node, from the aos/ dir:
#   cd ~/notebooks/rubin-work/aos && sbatch run_d14_corner.sbatch
# Watch:  tail -f "$(ls -t ~/notebooks/rubin-work/aos/logs/d14_corner_*.log | head -1)"
set -eo pipefail                 # NOT -u: the lsst/conda activate scripts use unbound vars
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
mkdir -p logs
set +e
source "$HOME/u/LSST/setup.sh"
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
N=${SLURM_CPUS_PER_TASK:-16}
B=${D14S_BUILD:-20261202}
W=d14s-fam_infocus
cd ..
echo "== $(date)  wfs_corner_compare $W @ $B"
python -m snakemake -s rubinwork/products/wfs_corner_compare/Snakefile \
    --config variant="$W" build="$B" cwfs_build="$B" fam_build="$B" \
    workers="$N" -c"$N" --keep-going -q
python -m rubinwork.products.catalog set-current wfs_corner_compare "$W" "$B"
echo "== $(date)  corner-compare plots"
python aos/cwfs/code/run_wfs_corner_compare.py --variant "$W" --build "$B"
echo "== $(date)  done"
