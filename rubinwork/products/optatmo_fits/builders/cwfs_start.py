"""Corner wavefront tables for the fit's start, from the Danish CWFS products.

A FAM in-focus visit takes its corners from ``cwfs_tables`` (one row per donut, OCS field
angle of each donut); any other visit from ``cwfs_science`` (one row per corner raft,
placed at the mean of its two half-sensor median donut positions). Both give the total
wavefront in the OCS for the Noll terms the Danish fit solved for, and the rotator angle
their OCS frame used.
"""
import numpy as np
import pandas as pd

from ... import catalog

__all__ = ["CwfsStart"]


class CwfsStart:
    """Per-visit corner tables from one ``cwfs_tables`` and one ``cwfs_science`` variant.

    Parameters
    ----------
    fam_variant, science_variant : `str` or `None`
        Variants of ``cwfs_tables`` (FAM in-focus visits) and ``cwfs_science``.
    """

    def __init__(self, fam_variant=None, science_variant=None):
        self.sources = {}
        self.fam = self.sci = None
        if fam_variant:
            from ...cwfs_tables import reader as ct
            d = ct.load_table('donuts', fam_variant)
            v = ct.load_table('visits', fam_variant)
            d['visit'] = d.day_obs.astype(np.int64) * 100000 + d.seq_num.astype(np.int64)
            v['visit'] = v.day_obs.astype(np.int64) * 100000 + v.seq_num.astype(np.int64)
            self.fam = d.groupby('visit')
            self.fam_visits = v.set_index('visit')
            self.sources['cwfs_tables'] = (f'{fam_variant}@'
                                           f'{catalog.path("cwfs_tables", fam_variant).name}')
        if science_variant:
            p = catalog.path('cwfs_science', science_variant)
            r = pd.read_parquet(p / 'raft_visits.parquet')
            c = pd.read_parquet(p / 'ccd_visits.parquet',
                                columns=['visit', 'raft', 'thx_OCS_median', 'thy_OCS_median'])
            self.sci_noll = sorted(int(col.rsplit('_z', 1)[1]) for col in r.columns
                                   if col.startswith('zk_OCS_mtaos_z'))
            self.sci = r.set_index('visit')
            self.sci_pos = c.groupby(['visit', 'raft'])[['thx_OCS_median',
                                                         'thy_OCS_median']].mean()
            self.sources['cwfs_science'] = (f'{science_variant}@'
                                            f'{catalog.path("cwfs_science", science_variant).name}')

    def table(self, visit):
        """Corner table for one visit.

        Returns
        -------
        table : `pandas.DataFrame` or `None`
            ``detector``, ``thx_OCS``, ``thy_OCS`` (rad), ``ztot_<i>`` (µm, total OPD for
            Noll ``noll[i]``); `None` if neither product has the visit.
        noll : `list` [`int`]
        rot_deg : `float`
            The rotator angle (deg) the product's OCS frame used.
        source : `str`
        """
        visit = int(visit)
        if self.fam is not None and visit in self.fam_visits.index:
            d = self.fam.get_group(visit)
            noll = [int(j) for j in self.fam_visits.loc[visit, 'nollIndices']]
            zk = np.stack(d.zk_OCS.to_numpy())
            t = pd.DataFrame({'detector': d.detector.to_numpy(),
                              'thx_OCS': d.thx_OCS.to_numpy(float),
                              'thy_OCS': d.thy_OCS.to_numpy(float)})
            for i in range(len(noll)):
                t[f'ztot_{i}'] = zk[:, i]
            return (t, noll, float(self.fam_visits.loc[visit, 'rotator_angle']),
                    f'cwfs_tables ({len(t)} donuts)')
        if self.sci is not None and visit in self.sci.index:
            r = self.sci.loc[[visit]]
            recs = []
            for row in r.itertuples():
                if (visit, row.raft) not in self.sci_pos.index:
                    continue
                x, y = self.sci_pos.loc[(visit, row.raft)]
                rec = {'detector': f'{row.raft}_SW0', 'thx_OCS': np.deg2rad(x),
                       'thy_OCS': np.deg2rad(y)}
                rec.update({f'ztot_{i}': float(getattr(row, f'zk_OCS_mtaos_z{j}'))
                            for i, j in enumerate(self.sci_noll)})
                recs.append(rec)
            if not recs:
                return None, self.sci_noll, np.nan, 'none'
            return (pd.DataFrame(recs), self.sci_noll, float(r.rot_tel_pos.iloc[0]),
                    f'cwfs_science ({len(recs)} corners)')
        return None, [], np.nan, 'none'
