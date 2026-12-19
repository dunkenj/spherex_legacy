"""SPHEREx nominal spectral channels and the wavelength bins of the binned spectra.

The nominal channels (6 detectors x 17 = 102) are the SPECTRAL_CHANNELS table of the IRSA SPHEREx
mosaic-cube tutorial file (data/spherex_channels.csv: centre, WL_MIN, WL_MAX, bandwidth, R). The
detector ranges agree with the band table of the IRSA SPHEREx Data Overview notebook (0.75-1.09,
1.10-1.62, 1.63-2.41, 2.42-3.82, 3.83-4.41, 4.42-5.00 um).

Channel ranges [WL_MIN, WL_MAX] overlap slightly, within a detector and between detectors (e.g.
D1 channel 17 reaches 1.116 um, D2 channel 1 starts at 1.099 um). Bins are therefore made disjoint
*per detector*: inside a detector the edge between two channels is the midpoint of their centres
(in ln wavelength), and the outer edges are WL_MIN of the first and WL_MAX of the last channel. A
measurement is binned by its detector and its wavelength, so the detector overlaps never mix.

Coarser bins (`bins_per_detector` < 17) merge contiguous nominal channels as evenly as possible
(e.g. 4 per detector: 5 + 4 + 4 + 4 channels), so every bin is a union of nominal channels and a
coarse binning is consistent with the nominal one.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

N_DETECTORS = 6
N_SUBCHAN = 17


@lru_cache(maxsize=1)
def spherex_channels() -> pd.DataFrame:
    """The 102 nominal channels: detector, subchan (1-17), channel (0-101), wave_um (centre),
    wl_min, wl_max, bandwidth_um, R, and disjoint per-detector edges lo, hi.
    """
    t = pd.read_csv(Path(__file__).parent / "data" / "spherex_channels.csv", comment="#")
    t = t.rename(columns={"wavelength": "wave_um", "bandwidth": "bandwidth_um"}).sort_values(
        ["detector", "subchan"]
    )
    t = t.reset_index(drop=True)
    t.insert(2, "channel", np.arange(len(t)))
    lo, hi = np.empty(len(t)), np.empty(len(t))
    for _, g in t.groupby("detector"):
        i = g.index.to_numpy()
        lc = np.log(g.wave_um.to_numpy())
        mid = np.exp(0.5 * (lc[1:] + lc[:-1]))
        lo[i] = np.concatenate([[g.wl_min.iloc[0]], mid])
        hi[i] = np.concatenate([mid, [g.wl_max.iloc[-1]]])
    t["lo"], t["hi"] = lo, hi
    return t


def _per_detector(n) -> list[int]:
    n = [int(n)] * N_DETECTORS if np.ndim(n) == 0 else [int(v) for v in n]
    if len(n) != N_DETECTORS or not all(1 <= v <= N_SUBCHAN for v in n):
        raise ValueError(
            f"bins_per_detector: one integer, or {N_DETECTORS} (one per detector), each "
            f"1-{N_SUBCHAN}; got {n}"
        )
    return n


def make_bins(per_detector=N_SUBCHAN) -> pd.DataFrame:
    """Bins: bin (0..n-1), detector, lo, hi (um), centre (geometric mean of lo, hi), wave_nominal
    (mean of the member channel centres), subchan_first, subchan_last, n_channels.
    """
    ch = spherex_channels()
    rows = []
    for det, n in zip(range(1, N_DETECTORS + 1), _per_detector(per_detector), strict=False):
        g = ch[ch.detector == det].reset_index(drop=True)
        for part in np.array_split(np.arange(len(g)), n):
            a, b = g.iloc[part[0]], g.iloc[part[-1]]
            rows.append(
                dict(
                    detector=det,
                    lo=a.lo,
                    hi=b.hi,
                    centre=float(np.sqrt(a.lo * b.hi)),
                    wave_nominal=float(g.wave_um.iloc[part].mean()),
                    subchan_first=int(a.subchan),
                    subchan_last=int(b.subchan),
                    n_channels=len(part),
                )
            )
    out = pd.DataFrame(rows)
    out.insert(0, "bin", np.arange(len(out), dtype=np.int16))
    return out


def assign_bin(wave, detector, bins: pd.DataFrame, tol: float = 0.5) -> np.ndarray:
    """Bin index per measurement (-1: none). With a detector, only that detector's bins are used;
    without (NaN), among the bins containing the wavelength (detectors overlap slightly) the one
    whose nominal centre is nearest. Wavelengths just beyond a detector's outer edge (within tol x
    the width of that end's nominal channel, in ln wavelength) go to the end bin.
    """
    wave = np.asarray(wave, float)
    det = np.broadcast_to(
        np.asarray(detector if detector is not None else np.nan, float), wave.shape
    )
    out = np.full(wave.shape, -1, int)
    best = np.full(wave.shape, np.inf)  # no detector: distance to the chosen bin's centre
    lw = np.log(np.where(wave > 0, wave, np.nan))
    known = np.isfinite(det)
    for d, g in bins.groupby("detector"):
        lo, hi = np.log(g.lo.to_numpy()), np.log(g.hi.to_numpy())
        edges = np.concatenate([lo, hi[-1:]])
        k = np.searchsorted(edges, lw, side="right") - 1
        inside = (k >= 0) & (k < len(g))
        k = np.clip(k, 0, len(g) - 1)
        ch = spherex_channels()
        ch = ch[ch.detector == d]  # tolerance from the NOMINAL end channels, so
        # coarse bins hold exactly the union of their channels
        w0 = np.log(ch.hi.iloc[0] / ch.lo.iloc[0])
        w1 = np.log(ch.hi.iloc[-1] / ch.lo.iloc[-1])
        below = (lw < edges[0]) & (lw >= edges[0] - tol * w0)
        above = (lw >= edges[-1]) & (lw <= edges[-1] + tol * w1)
        k = np.where(below, 0, np.where(above, len(g) - 1, k))
        hit = (inside | below | above) & np.isfinite(lw)
        b = g.bin.to_numpy()[k]
        mine = known & (det == d)
        out = np.where(mine & hit, b, out)
        dist = np.abs(lw - np.log(g.wave_nominal.to_numpy()[k]))
        free = ~known & hit & (dist < best)  # no detector: the nearest nominal centre
        out = np.where(free, b, out)
        best = np.where(free, dist, best)
    return out
