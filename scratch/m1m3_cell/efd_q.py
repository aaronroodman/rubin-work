"""Small helper: grouped InfluxQL means from the USDF EFD."""
import asyncio, pandas as pd
from rubinwork.common.telemetry_clients import make_efd_client
_c = None
def client():
    global _c
    if _c is None: _c = make_efd_client()
    return _c
async def _q(s):
    return await client().influx_client.query(s)
def q(s):
    r = asyncio.get_event_loop().run_until_complete(_q(s))
    return r if isinstance(r, pd.DataFrame) else pd.DataFrame()
def means(topic, fields, t0, t1, every="60s", fn="mean"):
    sel = ", ".join(f'{fn}("{f}") AS "{f}"' for f in fields)
    return q(f'SELECT {sel} FROM "efd"."autogen"."{topic}" WHERE time >= \'{t0}\' AND time < \'{t1}\' GROUP BY time({every})')
