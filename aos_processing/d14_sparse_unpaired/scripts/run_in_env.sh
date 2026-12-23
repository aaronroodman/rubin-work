#!/bin/bash
# Run a command in a clean shell with the d14_sparse_unpaired environment.
#
# PATH keeps /opt/slurm/slurm-curr/bin: allocateNodes.py calls sbatch.
# A clean shell (env -i) keeps the login shell's stack (e.g. w_latest from cvmfs) out of
# the pinned w_2026_48 setup. Passed through: HOME, USER, TMPDIR, SCRATCH (allocateNodes
# needs it for user scratch) and the butler / S3 / registry settings of the login shell.
# HTCondor jobs inherit this environment from `bps submit`.
#
# D14_TS_WEP is passed through (see setup_d14_sparse_unpaired.sh).
#
# Usage: run_in_env.sh bps submit bps/bps_validation_20261110.yaml
HERE=$(cd "$(dirname "$0")/.." && pwd)
pass=()
for v in HOME USER TMPDIR SCRATCH S3_ENDPOINT_URL PGPASSFILE PGUSER AWS_SHARED_CREDENTIALS_FILE \
         DAF_BUTLER_REPOSITORY_INDEX AWS_REQUEST_CHECKSUM_CALCULATION \
         AWS_RESPONSE_CHECKSUM_VALIDATION D14_TS_WEP; do
    [[ -n "${!v:-}" ]] && pass+=("$v=${!v}")
done
exec env -i PATH=/usr/bin:/bin:/opt/slurm/slurm-curr/bin "${pass[@]}" bash -c \
    'source "$0/setup_d14_sparse_unpaired.sh" > /dev/null 2>&1 && exec "${@}"' "$HERE" "$@"
