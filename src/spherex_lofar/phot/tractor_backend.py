"""Reference backend using The Tractor (as in the IRSA Spectrophotometry Tool). NOT IMPLEMENTED.

Purpose: cross-validate the linear backend on a handful of sources (Milestone 4). Install with
`pip install spherex-lofar[tractor]` (may need a compiler)."""


def fit_tractor(*args, **kwargs):
    raise NotImplementedError("Tractor reference backend is a planned validation tool")
