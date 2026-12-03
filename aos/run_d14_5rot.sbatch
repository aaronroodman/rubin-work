#!/bin/bash
#SBATCH --job-name=d14_5rot
#SBATCH --partition=milano
#SBATCH --account=rubin:developers@milano
#SBATCH --qos=normal
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=6:00:00
#SBATCH --output=logs/d14_5rot_%j.log
#
# Danish 1.4 sparse with-Z22 MIW on the 5 in-family rotator bins, then the per-FAM-block
# coadds against it. Both read the pair-cut fam_tables build d14-sparse@20261203.
#   1. miw d14s-A_50_34_i_fsm_with22_5rot (reuses the 9-bin build's grids)
#   2. coadds d14s-A_50_34_i_fsm_with22_5rot
# No build is set current.
#
# Submit from an s3df login node, from the aos/ dir:
#   cd ~/notebooks/rubin-work/aos && sbatch run_d14_5rot.sbatch
# Watch:  tail -f "$(ls -t ~/notebooks/rubin-work/aos/logs/d14_5rot_*.log | head -1)"
set -eo pipefail                 # NOT -u: the lsst/conda activate scripts use unbound vars
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
mkdir -p logs
set +e
source "$HOME/u/LSST/setup.sh"
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
N=${SLURM_CPUS_PER_TASK:-16}
B=20261203
V=d14s-A_50_34_i_fsm_with22_5rot
cd ..

smk() {
    echo "== $(date)  $*"
    snakemake -s "rubinwork/products/$1/Snakefile" --config "${@:2}" \
        -c"$N" --resources mem_mb=120000 --rerun-incomplete -q
}

smk miw variant="$V" build="$B" fam_build="$B" src_build="$B"
OMP_NUM_THREADS=4 NUMEXPR_MAX_THREADS=4 \
    smk coadds variant="$V" build="$B" fam_build="$B" miw_build="$B"
echo "== $(date)  done"
