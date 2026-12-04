# Proposed MTAOS check for finite corner Zernikes

> **Status:** superseded: fixed in ts_mtaos v0.32.0 · **Last updated:** 2026-12-04 · **Kind:** reference (code change)

J. Bryce Kalmbach fixed this in ts_mtaos on 2026-11-19 (commits 714de7d and 42edb27,
released in v0.32.0). `WavefrontCollection.append` now drops any corner whose `average`
row has `used` False or a NaN Zernike. `calculate_corrections` then raises
`NotEnoughWaveFrontDataError` when fewer than `num_expected_tables_min` corners remain.
In the closed loop, `run_closed_loop` catches that exception, counts it as an OFC
failure and skips the image. The proposal below is kept for reference only.

A change to the Main Telescope Active Optics System (MTAOS) code, ts_mtaos
v0.30.0-alpha.5. It makes MTAOS skip an image unless at least `num_expected_tables_min`
corners (4 in config v13) have finite Zernikes. At present a corner table counts when it
has at least one row, even if its `average` row is NaN; see
[visit_20261108_00468.md](visit_20261108_00468.md#mtaos-skip-logic).

The check sits in `Model._poll_butler_outputs` (`python/lsst/ts/mtaos/model.py`). There a
shortfall raises `NotEnoughWaveFrontDataError`, which the closed loop catches: it skips
the image and continues.

New method on `Model`:

```python
    def _has_finite_zernikes(self, table: QTable | np.ndarray) -> bool:
        """Return True if the table's average Zernikes are all finite.

        WEP writes a table for a corner even when no donut pairs were
        measured; its average row is then NaN, but the table is not empty.

        Parameters
        ----------
        table : `astropy.table.QTable` or `np.ndarray`
            Zernike table for one detector.

        Returns
        -------
        finite : `bool`
            True if every selected Zernike in the average row is finite.
        """
        if not isinstance(table, QTable):
            return bool(np.all(np.isfinite(table)))
        z_columns = table.meta.get(self.zernike_column_pattern, [])
        average = table[table["label"] == "average"]
        if len(z_columns) == 0 or len(average) == 0:
            return False
        return bool(np.all(np.isfinite([average[0][c].to_value(u.um) for c in z_columns])))
```

Replacement for the table loop and count check in `_poll_butler_outputs`:

```python
        wavefront_errors = []
        rejected = []
        for ref in refs:
            table = self.butler.get(
                self.zernike_table_name,
                dataId=ref.dataId,
                collections=[self.run_name],
            )

            if len(table) > 0 and self._has_finite_zernikes(table):
                wavefront_errors.append((ref.dataId["detector"], table))
            else:
                rejected.append(ref.dataId["detector"])

        if rejected:
            self.log.warning(f"Detectors with empty or non-finite Zernikes, not used: {rejected}.")

        if len(wavefront_errors) < n_tables_min:
            raise NotEnoughWaveFrontDataError(
                f"Only {len(wavefront_errors)} tables with finite Zernikes found "
                f"(expected at least {n_tables_min})."
            )
        else:
            self.log.info(
                f"Found {len(wavefront_errors)} tables with finite Zernikes "
                f"out of {len(refs)} total tables after polling."
            )
```

The helper was tested only on synthetic tables. It returns True for a finite average
row, and False both for a NaN average row and for a table with no `average` row. It has
not been run under the ts_mtaos unit tests or in a Commandable SAL Component (CSC)
simulation.

Two related points:

- The message "If fewer than 3 are found, this image will be skipped" in
  `calculate_corrections` (`model.py:1573`) describes no existing check. It should name
  `num_expected_tables_min`, or be removed.
- For paired intra/extra Full Array Mode (FAM) data, the same function uses
  `n_tables_min = 100`. The new check also rejects FAM detectors whose average is NaN.
