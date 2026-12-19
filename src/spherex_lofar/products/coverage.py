"""Coverage diagnostics: are all detectors / spectral channels requested, fetched and fitted?

Channels: the SPHEREx mosaic cube has 102 channels (6 bands x 17). The exact channel edges live in the
cube's SPECTRAL_CHANNELS table; here a NOMINAL grid is used for diagnostics only: 17 channels per
band, equal in ln(lambda), band edges from the IRSA intro tutorial. Measurements themselves are never
binned - each carries its own wavelength.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

BANDS = [(1, 0.75, 1.09), (2, 1.10, 1.62), (3, 1.63, 2.41), (4, 2.42, 3.82), (5, 3.83, 4.41), (6, 4.42, 5.00)]
N_PER_BAND = 17


def nominal_channels() -> pd.DataFrame:
    rows = []
    for band, lo, hi in BANDS:
        e = np.exp(np.linspace(np.log(lo), np.log(hi), N_PER_BAND + 1))
        for k in range(N_PER_BAND):
            rows.append(dict(band=band, channel=(band - 1) * N_PER_BAND + k, lo=e[k], hi=e[k + 1],
                             centre=np.sqrt(e[k] * e[k + 1])))
    return pd.DataFrame(rows)


def assign_channel(wave: np.ndarray, ch: pd.DataFrame) -> np.ndarray:
    """Nominal channel index for each wavelength (-1 if outside every band, e.g. in the gaps)."""
    out = np.full(len(wave), -1, int)
    for r in ch.itertuples():
        out[(wave >= r.lo) & (wave < r.hi)] = r.channel
    # tolerate the small inter-band gaps: snap to the nearest channel centre within half a channel width
    miss = out < 0
    if miss.any():
        c = ch.centre.to_numpy()
        w = np.asarray(wave)[miss]
        j = np.abs(np.log(w)[:, None] - np.log(c)[None]).argmin(axis=1)
        half = 0.5 * np.log(ch.hi / ch.lo).to_numpy()[j]
        ok = np.abs(np.log(w) - np.log(c[j])) <= half * 1.5
        tmp = np.full(len(w), -1)
        tmp[ok] = ch.channel.to_numpy()[j[ok]]
        out[miss] = tmp
    return out


def stage_table(idx: pd.DataFrame, plan: pd.DataFrame, fetched: set, meas: pd.DataFrame | None) -> pd.DataFrame:
    """Images per detector at each stage: indexed -> planned -> fetched -> with measurements."""
    det = lambda df: df["detector"].fillna(-1).astype(int) if "detector" in df else pd.Series(-1, index=df.index)
    t = pd.DataFrame({"indexed": idx.assign(_d=det(idx)).groupby("_d").image_id.nunique()})
    if plan is not None and len(plan):
        t["planned"] = plan.assign(_d=det(plan)).groupby("_d").image_id.nunique()
        t["fetched"] = plan[plan.image_id.isin(fetched)].assign(_d=det(plan[plan.image_id.isin(fetched)])).groupby("_d").image_id.nunique()
    if meas is not None and len(meas):
        t["with_measurements"] = meas.assign(_d=det(meas)).groupby("_d").image_id.nunique()
        t["n_measurements"] = meas.assign(_d=det(meas)).groupby("_d").size()
    t = t.fillna(0).astype(int)
    t.index.name = "detector"
    return t


def channel_table(meas: pd.DataFrame, n_owned: int) -> pd.DataFrame:
    ch = nominal_channels()
    ch["n_meas"] = 0
    ch["n_sources"] = 0
    idx = assign_channel(meas.wave_um.to_numpy(float), ch)
    m = meas.assign(_ch=idx)
    m = m[m._ch >= 0]
    cnt = m.groupby("_ch").size()
    nsrc = m.groupby("_ch").src_id.nunique()
    ch["n_meas"] = ch.channel.map(cnt).fillna(0).astype(int)
    ch["n_sources"] = ch.channel.map(nsrc).fillna(0).astype(int)
    ch["frac_owned"] = ch.n_sources / max(n_owned, 1)
    return ch


def report(cfg, plot: bool = False) -> str:
    from ..archive.cache import Cache
    from ..archive.index import ExposureIndex
    work = cfg.work
    cache = Cache(work, cfg.spherex_release)
    idx = ExposureIndex(cache.root / "exposures.sqlite").frame(cfg.spherex_release)
    plan = pd.read_parquet(work / "fetch_plan.parquet") if (work / "fetch_plan.parquet").exists() else pd.DataFrame()
    fetched = {str(i) for i in plan.get("image_id", []) if cache.has(str(i))} if len(plan) else set()
    files = sorted((work / "meas").glob("*.parquet")) if (work / "meas").exists() else []
    frames = [pd.read_parquet(f) for f in files]
    frames = [f for f in frames if "image_id" in f]
    meas = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if len(meas) and "detector" not in meas and len(plan) and "detector" in plan:   # detector lives in the plan
        meas = meas.merge(plan[["image_id", "detector"]].drop_duplicates("image_id"), on="image_id", how="left")
    lines = []
    if idx.empty or "image_id" not in idx:
        return "Exposure index is empty or from an older schema: run `sxforce index` again."
    st = stage_table(idx, plan if len(plan) and "image_id" in plan else None, fetched, meas if len(meas) else None)
    st.to_csv(work / "coverage_by_detector.csv")
    lines += ["Images per detector at each stage (expect all six detectors, 1-6):", st.to_string(), ""]
    missing = [d for d in range(1, 7) if d not in st.index or st.loc[d, "indexed"] == 0]
    if missing:
        lines.append(f"WARNING: no indexed images for detector(s) {missing}")
    if len(meas):
        n_t = int(pd.read_parquet(work / "model.parquet", columns=["owned"]).owned.sum())
        ct = channel_table(meas, n_t)
        ct.to_csv(work / "coverage_by_channel.csv", index=False)
        empty = ct[ct.n_meas == 0]
        lines.append(f"Nominal channels with measurements: {int((ct.n_meas > 0).sum())}/102 "
                     f"(measured sources per channel: median {ct.n_sources.median():.0f} of {n_t} owned)")
        if len(empty):
            lines.append("Nominal channels with NO measurements: " + ", ".join(
                f"{int(r.channel)}(band {int(r.band)}, {r.centre:.3f}um)" for r in empty.itertuples()))
        per_src = meas.assign(_ch=assign_channel(meas.wave_um.to_numpy(float), nominal_channels()))
        per_src = per_src[per_src._ch >= 0].groupby("src_id")._ch.nunique()
        lines.append(f"Channels covered per source: median {per_src.median():.0f}, "
                     f"min {per_src.min()}, max {per_src.max()}  (n={len(per_src)})")
        if plot:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(1, 2, figsize=(13, 4))
            ax[0].bar(ct.centre, ct.n_sources, width=(ct.hi - ct.lo), color=[f"C{int(b) - 1}" for b in ct.band])
            ax[0].set(xlabel="wavelength [um]", ylabel="sources measured", xscale="log",
                      title="Owned sources measured per nominal channel (colour = band)")
            ax[1].hist(per_src, bins=np.arange(0, 104, 2))
            ax[1].set(xlabel="nominal channels covered (of 102)", ylabel="sources")
            fig.tight_layout()
            fig.savefig(work / "coverage.png", dpi=110)
            lines.append(f"plot: {work / 'coverage.png'}")
    else:
        lines.append("No measurements yet (run `sxforce phot`).")
    return "\n".join(lines)
