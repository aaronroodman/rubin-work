"""Giant-donut (8 mm defocus) tools: stamps, danish fits through blitz, pupil masks,
radial profiles, spider-shadow tracing and exposure selection.

Shared by ``aos/giant_donut_pupil`` and ``aos/intra_extra``.
"""
import pathlib

#: The v1000 ``maskParams``, written by `gen_mask_params`, committed beside this package's
#: modules. Here rather than in `fit_giant_donut`, whose import puts the blitz checkout
#: first on ``sys.path``.
MASK_PARAMS_V1000 = pathlib.Path(__file__).with_name('maskParams_v1000.yaml')
