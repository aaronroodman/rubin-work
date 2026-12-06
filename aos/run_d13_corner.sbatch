#!/bin/bash
#SBATCH --job-name=d13_corner
#SBATCH --partition=torino
#SBATCH --account=rubin:developers@torino
#SBATCH --qos=normal
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/d13_corner_%j.log
#
# wfs_corner_compare d13-blitz_unpaired on the current 20261028b cwfs_tables and
# fam_tables danish_1_3 builds, then the cwfs_covariance d13-T614 build from it.
#
# Submit from an s3df login node, from the aos/ dir:
#   cd ~/notebooks/rubin-work/aos && sbatch run_d13_corner.sbatch
# Watch:  tail -f "$(ls -t ~/notebooks/rubin-work/aos/logs/d13_corner_*.log | head -1)"
set -eo pipefail                 # NOT -u: the lsst/conda activate scripts use unbound vars
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
mkdir -p logs
set +e
source "$HOME/u/LSST/setup.sh"
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
N=${SLURM_CPUS_PER_TASK:-16}
B=20261206
W=d13-blitz_unpaired
cd ..
echo "== $(date)  wfs_corner_compare $W @ $B"
python -m snakemake -s rubinwork/products/wfs_corner_compare/Snakefile \
    --config variant="$W" build="$B" cwfs_build=20261028b fam_build=20261028b \
    workers="$N" -c"$N" --keep-going -q
python -m rubinwork.products.catalog set-current wfs_corner_compare "$W" "$B"
echo "== $(date)  cwfs_covariance d13-T614 @ $B"
python -m rubinwork.products.cwfs_covariance.builders.build_cwfs_covariance \
    --variant d13-T614 --build "$B"
python -m rubinwork.products.catalog set-current cwfs_covariance d13-T614 "$B"
echo "== $(date)  done"
