#!/bin/bash
#SBATCH --job-name=d14_sparse
#SBATCH --partition=torino
#SBATCH --account=rubin:developers@torino
#SBATCH --qos=normal
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=12:00:00
#SBATCH --output=logs/d14_sparse_%j.log
#
# Danish 1.4 sparse (with Z22, spider fit) FAM and in-focus products, and their validation:
#   1. fam_tables d14-sparse with the k=1..3 and k=1..6 DZ fits (v3.14 Batoid intrinsic
#      from the blitz table), set current;
#   then two chains in parallel:
#   2a. dzfit plots and residual movies into dzfit/output/d14-sparse/, and the
#       elevation x rotator coverage plot;
#   2b. cwfs_tables d14s-fam_infocus, wfs_corner_compare d14s-fam_infocus (each set
#       current), and the aos/cwfs corner-compare plots.
#
# Submit from an s3df login node, from the aos/ dir:
#   cd ~/notebooks/rubin-work/aos && sbatch run_d14_sparse.sbatch
# Watch:  tail -f "$(ls -t ~/notebooks/rubin-work/aos/logs/d14_sparse_*.log | head -1)"
set -eo pipefail                 # NOT -u: the lsst/conda activate scripts use unbound vars
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
mkdir -p logs
set +e
source "$HOME/u/LSST/setup.sh"
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
N=${SLURM_CPUS_PER_TASK:-16}
# NOT named BUILD: the stack exports BUILD=x86_64-conda-linux-gnu.
B=${D14S_BUILD:-$(date -u +%Y%m%d)}
V=d14-sparse
W=d14s-fam_infocus
P=/sdf/group/rubin/u/roodman/LSST/rubin-work/products/fam_tables/$V/$B
REPO=$(cd .. && pwd)

echo "== $(date)  fam_tables $V @ $B"
python -m rubinwork.products.fam_tables.builders.run_blitz_mktable \
    --param-set "$V" --build "$B" --fit --workers "$N" --overwrite
(cd "$REPO" && python -m rubinwork.products.catalog set-current fam_tables "$V" "$B")

# Each movie renders in its own directory: the JPEG frames and frame_list.txt have fixed
# names, so a shared directory would race.  The two plot runs go one after the other
# because each loads the whole donut table.
O=dzfit/output/$V
mkdir -p "$O/movies/z1toz3" "$O/movies/z1toz6"
(
    echo "== $(date)  plots and z1toz6 movie"
    python dzfit/code/run_dz_plots.py "$P/donuts.parquet" "$P/fits.parquet" \
        --coord-sys OCS --movie-prefix z1toz6 --movie-name residuals_z1toz6.mp4 \
        --output-dir "$O/movies/z1toz6" > "logs/d14_sparse_plots_z1toz6.log" 2>&1
    echo "== $(date)  z1toz3 movie"
    python dzfit/code/run_dz_plots.py "$P/donuts.parquet" "$P/fits.parquet" \
        --coord-sys OCS --movie-prefix z1toz3 --movie-name residuals_z1toz3.mp4 \
        --no-fit-params --no-trio \
        --output-dir "$O/movies/z1toz3" > "logs/d14_sparse_plots_z1toz3.log" 2>&1
    python -c "
from pathlib import Path
from rubinwork.products.fam_tables.qa.plot_visits_summary import plot_param_set
plot_param_set('$V', Path('$P/visits.parquet'), Path('$O'))"
    echo "== $(date)  plots done"
) &
pid_plots=$!

(
    cd "$REPO"
    echo "== $(date)  cwfs_tables $W @ $B"
    python -m snakemake -s rubinwork/products/cwfs_tables/Snakefile \
        --config variant="$W" build="$B" fam_build="$B" -c4 --keep-going -q
    python -m rubinwork.products.catalog set-current cwfs_tables "$W" "$B"
    echo "== $(date)  wfs_corner_compare $W @ $B"
    python -m snakemake -s rubinwork/products/wfs_corner_compare/Snakefile \
        --config variant="$W" build="$B" cwfs_build="$B" fam_build="$B" \
        workers=$((N - 4)) -c"$((N - 4))" --keep-going -q
    python -m rubinwork.products.catalog set-current wfs_corner_compare "$W" "$B"
    echo "== $(date)  corner-compare plots"
    python aos/cwfs/code/run_wfs_corner_compare.py --variant "$W" --build "$B"
    echo "== $(date)  corner chain done"
) > "logs/d14_sparse_corner.log" 2>&1 &
pid_corner=$!

rc=0
wait $pid_plots || rc=1
wait $pid_corner || rc=1
tail -n 3 logs/d14_sparse_plots_z1toz6.log logs/d14_sparse_plots_z1toz3.log logs/d14_sparse_corner.log
ls -la "$O" "$O"/movies/*
echo "== $(date)  done, rc=$rc"
exit $rc
