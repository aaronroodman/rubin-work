import pandas as pd
from efd_q import q
d=q('SELECT "detailedState" FROM "efd"."autogen"."lsst.sal.MTM1M3.logevent_detailedState" WHERE time >= \'2025-04-01T00:00:00Z\' AND time < \'2026-12-04T12:00:00Z\'')
d.to_parquet("detailedState.parquet"); print(len(d)); print(d.detailedState.value_counts().sort_index().to_string())
