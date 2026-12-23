# aos_processing

> **Status:** active · **Last updated:** 2026-12-23 · **Kind:** topic index

Running AOS wavefront processing campaigns with the LSST batch processing service (BPS)
at S3DF: corner wavefront sensor (CWFS) and full-array-mode (FAM) donut fits with the
Danish blitz pipelines, written to Butler collections in `/repo/main`.

The outputs are Butler collections, not rubin-work products; `cwfs_science` and the
other products read them.

| directory | what |
|---|---|
| [`d14_sparse_unpaired/`](d14_sparse_unpaired/README.md) | Danish 1.4 sparse unpaired CWFS blitz, the RSO-1224 configuration; validation night and new nights |
| [`dashboard/`](dashboard/) | BPS progress pages, written to `~/public_html/BPS/` (https://s3df.slac.stanford.edu/people/roodman/BPS/index.html) |
| [`docs/aos-reprocessing/`](docs/aos-reprocessing/README.md) | Chris Suberlak's campaign toolkit and notes (copied 2026-12-23): SKILL.md, HANDOFF.md, references |

Package checkouts and run directories (BPS submit trees, logs) live on the data disk, in
`/sdf/group/rubin/u/roodman/LSST/aos_processing/<campaign>/`, so a campaign can be purged
in one place once it no longer needs reproducing.
