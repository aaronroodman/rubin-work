#!/bin/bash
#SBATCH --job-name=z11x_miw
#SBATCH --partition=milano
#SBATCH --account=rubin:developers@milano
#SBATCH --qos=normal
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --output=logs/z11x_miw_%j.log
#
# aos/astro_state plan_3h.md: the FAM tables and MIW with Z11 from the extra-focal donut.
# The first argument picks the step:
#   fam FAM_BUILD                        fam_tables d14-sparse-z11x@FAM_BUILD from
#                                        d14-sparse@20261203 (refit_build
#                                        --extra-only-noll 11), and its DZ fits
#   miw FAM_BUILD MIW_VARIANT MIW_BUILD [SRC_BUILD]
#                                        one MIW on that fam_tables build; SRC_BUILD is the
#                                        parent build of a build_from variant
# No build is set current.
#
# Submit from an s3df login node, from the aos/ dir, with --export=NONE; each step waits on
# the one before with --dependency:
#   cd ~/notebooks/rubin-work/aos && J1=$(sbatch --parsable --export=NONE \
#       run_z11x_miw.sbatch fam 20270102)
#   J2=$(sbatch --parsable --export=NONE --dependency=afterok:$J1 run_z11x_miw.sbatch \
#       miw 20270102 d14sx-A_50_34_i_fsm_sparse_with22 20270102)
#   sbatch --export=NONE --dependency=afterok:$J2 run_z11x_miw.sbatch \
#       miw 20270102 d14sx-A_50_34_i_fsm_with22_5rot 20270102 20270102
# Watch:  tail -f "$(ls -t ~/notebooks/rubin-work/aos/logs/z11x_miw_*.log | head -1)"
set -eo pipefail                 # NOT -u: the lsst/conda activate scripts use unbound vars
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
mkdir -p logs
set +e
source "$HOME/u/LSST/setup.sh"
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
N=${SLURM_CPUS_PER_TASK:-16}
cd ..

case "$1" in
fam)
    echo "== $(date)  fam_tables d14-sparse-z11x@$2 from d14-sparse@20261203, Z11 extra-focal"
    python -m rubinwork.products.fam_tables.builders.refit_build \
        --variant d14-sparse-z11x --source-variant d14-sparse --source 20261203 \
        --build "$2" --extra-only-noll 11 ;;
miw)
    echo "== $(date)  miw $3@$4 on fam_tables build $2${5:+, parent build $5}"
    snakemake -s rubinwork/products/miw/Snakefile \
        --config variant="$3" build="$4" fam_build="$2" ${5:+src_build="$5"} \
        -c"$N" --resources mem_mb=120000 --rerun-incomplete -q ;;
*)
    echo "first argument must be fam or miw, got '$1'" >&2; exit 2 ;;
esac
echo "== $(date)  done"
