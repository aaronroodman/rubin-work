#!/bin/bash
#SBATCH --job-name=d14_plots
#SBATCH --partition=torino
#SBATCH --account=rubin:developers@torino
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=200G
#SBATCH --time=12:00:00
#SBATCH --output=logs/d14_plots_%j.log
#
# dzfit trio PDFs and the k=1..6 and k=1..3 residual movies for fam_tables d14-sparse
# @ 20261202, and the elevation x rotator coverage plot, into dzfit/output/d14-sparse/.
# The fit-parameter PDF was made by run_d14_sparse.sbatch, so it is skipped here.  The
# two plot runs go one after the other because each loads the whole donut table.
#
# Submit from an s3df login node, from the aos/ dir:
#   cd ~/notebooks/rubin-work/aos && sbatch run_d14_plots.sbatch
# Watch:  tail -f "$(ls -t ~/notebooks/rubin-work/aos/logs/d14_plots_*.log | head -1)"
set -eo pipefail                 # NOT -u: the lsst/conda activate scripts use unbound vars
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
mkdir -p logs
set +e
source "$HOME/u/LSST/setup.sh"
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
V=d14-sparse
B=${D14S_BUILD:-20261202}
P=/sdf/group/rubin/u/roodman/LSST/rubin-work/products/fam_tables/$V/$B
O=dzfit/output/$V
mkdir -p "$O/movies/z1toz3" "$O/movies/z1toz6"

echo "== $(date)  coverage plot"
python -c "
from pathlib import Path
from rubinwork.products.fam_tables.qa.plot_visits_summary import plot_param_set
plot_param_set('$V', Path('$P/visits.parquet'), Path('$O'))"
echo "== $(date)  trio PDFs and z1toz6 movie"
python dzfit/code/run_dz_plots.py "$P/donuts.parquet" "$P/fits.parquet" \
    --coord-sys OCS --movie-prefix z1toz6 --movie-name residuals_z1toz6.mp4 \
    --no-fit-params --output-dir "$O/movies/z1toz6" > "logs/d14_plots_z1toz6.log" 2>&1
echo "== $(date)  z1toz3 movie"
python dzfit/code/run_dz_plots.py "$P/donuts.parquet" "$P/fits.parquet" \
    --coord-sys OCS --movie-prefix z1toz3 --movie-name residuals_z1toz3.mp4 \
    --no-fit-params --no-trio \
    --output-dir "$O/movies/z1toz3" > "logs/d14_plots_z1toz3.log" 2>&1
tail -n 3 logs/d14_plots_z1toz6.log logs/d14_plots_z1toz3.log
ls -la "$O" "$O"/movies/*/*.pdf "$O"/movies/*/*.mp4
echo "== $(date)  done"
