"""`sxforce wings`: measure the PSF wing table (psf/wings.py) from a finished run's bright Gaia
stars.

For a sample of the run's images (fetched again through the configured backend when not cached, and
removed afterwards unless keep_cache), each isolated bright PSF-type Gaia star with a high S/N
measurement has every neighbour's fitted model subtracted (the run's fluxes and templates); the
azimuthal mean of what remains, about the star, minus a local background from an outer annulus, is
its radial profile. Profiles are divided by the star's fitted *core* flux (fitted flux x the run's
core fraction) and median-combined per detector. The outer annulus also holds wing light: that is
added back from the power-law continuation of the profile (iterated).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..archive.cache import Cache, safe_name
from ..archive.fetch import fetch_all
from ..catalog.epoch import propagate
from ..models.render import render_template
from . import wings as wings_mod

EDGES = [
    (3.5, 4.5),
    (4.5, 5.5),
    (5.5, 7),
    (7, 9),
    (9, 11.5),
    (11.5, 14.5),
    (14.5, 18.5),
    (18.5, 23.5),
    (23.5, 29.5),
    (29.5, 37),
    (37, 45),
]
BG = (48.0, 62.0)
H = 64


def _clipped_mean(v, nsig=3.0, n_iter=3):
    """Mean after iterative MAD clipping: robust to unmodelled faint sources (whose positive tail
    would bias a plain mean high relative to a median) and the same estimator for every annulus.
    """
    v = v[np.isfinite(v)]
    for _ in range(n_iter):
        if len(v) < 5:
            return np.nan
        med = np.median(v)
        s = 1.4826 * np.median(np.abs(v - med))
        v = v[np.abs(v - med) <= nsig * max(s, 1e-30)]
    return float(v.mean()) if len(v) else np.nan


def _star_profiles(cfg, exp, mm, model, stars, corr, wing, comp_cols):
    sub = model.loc[mm.index]
    ra, dec = propagate(sub.ra, sub.dec, sub.pmra, sub.pmdec, sub.ref_epoch, exp.mjd)
    X, Y = exp.world_to_pix(ra, dec)
    pos = pd.DataFrame({"x": X, "y": Y}, index=mm.index)
    h, w = exp.shape
    zones = dict(
        zip(mm.index, exp.zones_for(np.clip(X, 0, w - 1), np.clip(Y, 0, h - 1)), strict=False)
    )
    core_frac = wing.norm if wing is not None else 1.0  # run flux -> core (ePSF) flux
    out = []
    for sid, r in mm[mm.index.isin(stars)].iterrows():
        xi, yi = pos.loc[sid]
        ix, iy = int(round(xi)), int(round(yi))
        if ix < H + 2 or iy < H + 2 or ix > w - H - 3 or iy > h - H - 3:
            continue
        cut = exp.flux[iy - H : iy + H + 1, ix - H : ix + H + 1].copy()
        iv = exp.ivar[iy - H : iy + H + 1, ix - H : ix + H + 1]
        yy, xx = np.mgrid[iy - H : iy + H + 1, ix - H : ix + H + 1]
        rr = np.hypot(xx - xi, yy - yi)
        if (iv[rr < EDGES[-1][1]] == 0).mean() > 0.03:
            continue
        near = pos[
            (np.abs(pos.x - xi) < H + 40) & (np.abs(pos.y - yi) < H + 40) & (pos.index != sid)
        ]
        for nid, (xn, yn) in near.iterrows():
            c = model.loc[nid, comp_cols].to_numpy(float)
            whs = 0
            if wing is not None:
                whs = int(
                    np.ceil(wing.radius_for(max(mm.loc[nid, "flux_ujy"], 0), 1e-3 * r.err_ujy))
                )
            t = render_template(
                exp.epsf.kernel(zones[nid]),
                exp.epsf.ovsmp,
                xn,
                yn,
                [tuple(c[:5]), tuple(c[5:])],
                exp.cd_arcsec,
                cfg.stamp_halfsize_pix,
                cfg.point_like_r_arcsec,
                corr,
                cfg.ls_shape_flip_sign,
                wing,
                whs,
            )
            N = t.stamp.shape[0]
            ox, oy = t.ix0 - (ix - H), t.iy0 - (iy - H)
            a0, a1, b0, b1 = max(ox, 0), min(ox + N, 2 * H + 1), max(oy, 0), min(oy + N, 2 * H + 1)
            if a1 > a0 and b1 > b0:
                cut[b0:b1, a0:a1] -= (
                    mm.loc[nid, "flux_ujy"] * t.stamp[b0 - oy : b1 - oy, a0 - ox : a1 - ox]
                )
        good = iv > 0
        bg = (rr >= BG[0]) & (rr < BG[1]) & good
        if bg.sum() < 500:
            continue
        res = (cut - _clipped_mean(cut[bg])) / (r.flux_ujy * core_frac)
        prof = [_clipped_mean(res[(rr >= a) & (rr < b) & good]) for a, b in EDGES]
        out.append(prof)
    return out


def _bg_corrected(r, sb, n_iter=5):
    """Add back the wing light in the background annulus, from the profile's power-law
    continuation.
    """
    sb = np.asarray(sb, float).copy()
    corr = 0.0
    rb = np.linspace(*BG, 50)
    for _ in range(n_iter):
        s = sb + corr
        k = (r >= 7.0) & (r <= 25.0) & (s > 0)  # well-measured part of the wing
        if k.sum() < 2:
            break
        p = np.polyfit(np.log(r[k]), np.log(s[k]), 1)
        slope = float(np.clip(-p[0], 1.0, 4.0))
        amp = np.exp(p[1])
        corr = float(np.mean(amp * rb**-slope))
    return sb + corr


_W = {}


def _init(cfg, plan, model, stars):
    _W.update(
        cfg=cfg,
        plan=plan,
        model=model,
        stars=stars,
        cache=Cache(cfg.work, cfg.spherex_release),
        wing=wings_mod.load(cfg),
    )


def _one(img):
    from ..pipeline.stages import _COMP_COLS, _corr_from_json, _load_exposure

    cfg, plan, model, stars, cache, wing = (
        _W[k] for k in ("cfg", "plan", "model", "stars", "cache", "wing")
    )
    work, rec, out = cfg.work, plan.loc[img], []
    fetched = not cache.has(img)
    if fetched:
        fetch_all(cfg, cache, plan.loc[[img]])
    try:
        exp = _load_exposure(cfg, cache, rec)
        if exp is None:
            return out
        mm = pd.read_parquet(work / "meas" / f"{safe_name(img)}.parquet").set_index("src_id")
        st = mm[mm.index.isin(stars) & (mm.flux_ujy > 60 * mm.err_ujy) & (mm.valid_frac > 0.99)]
        if st.empty:
            return out
        f = work / "psf_corr" / f"{safe_name(img)}.json"
        corr, _ = _corr_from_json(cfg, json.loads(f.read_text()) if f.exists() else None)
        det = rec.get("detector", np.nan)
        key = f"D{int(det)}" if np.isfinite(det) else "all"
        for p in _star_profiles(
            cfg,
            exp,
            mm,
            model,
            st.index,
            corr,
            wing.get(det) if wing is not None else None,
            _COMP_COLS,
        ):
            out.append([key] + p)
    finally:
        if fetched and not cfg.keep_cache:
            cache.remove(img)
    return out


def measure(cfg, n_images: int = 200, out: str | None = None, seed: int = 0) -> Path:
    """Measure stacked PSF wing profiles per detector from Gaia stars; write a CSV."""
    work = cfg.work
    plan = pd.read_parquet(work / "fetch_plan.parquet").set_index("image_id", drop=False)
    model = pd.read_parquet(work / "model.parquet").set_index("src_id")
    stars = model[
        model.is_gaia.fillna(False).astype(bool)
        & model.gaia_g.between(11.0, 15.5)
        & model.owned
        & ((model.ls_type.astype(str) == "PSF") if "ls_type" in model else True)
    ].index
    imgs = sorted(p.stem for p in (work / "meas").glob("*.parquet"))
    imgs = [i for i in imgs if i in plan.index]
    rng = np.random.default_rng(seed)
    imgs = list(rng.choice(imgs, min(n_images, len(imgs)), replace=False))
    from concurrent.futures import ProcessPoolExecutor

    rows = []
    with ProcessPoolExecutor(
        cfg.workers, initializer=_init, initargs=(cfg, plan, model, stars)
    ) as ex:
        for k, res in enumerate(ex.map(_one, imgs)):
            rows += res
            if (k + 1) % 20 == 0:
                print(f"  {k + 1}/{len(imgs)} images, {len(rows)} star profiles", flush=True)
    cols = [f"r{i}" for i in range(len(EDGES))]
    d = pd.DataFrame(rows, columns=["key"] + cols)
    if d.empty:
        raise SystemExit("no usable star profiles")
    path = Path(out) if out else work / "psf_wings.csv"
    d.to_csv(path.with_suffix(".stars.csv"), index=False)  # per-star profiles, for inspection
    write_table(d, path, cfg)
    print(f"wrote {path}")
    return path


def write_table(d: pd.DataFrame, path, cfg) -> pd.DataFrame:
    """Wing table (key, r, sb, n) from per-star profiles: median per annulus,
    background-corrected.
    """
    cols = [f"r{i}" for i in range(len(EDGES))]
    r = np.array([np.sqrt(a * b) for a, b in EDGES])  # log-centre of each annulus
    recs = []
    for key, g in list(d[d.key != wings_mod.GLOBAL].groupby("key")) + [(wings_mod.GLOBAL, d)]:
        sb = _bg_corrected(r, g[cols].median().to_numpy())
        recs += [
            dict(key=key, r=float(ri), sb=float(si), n=len(g))
            for ri, si in zip(r, sb, strict=False)
        ]
    t = pd.DataFrame(recs)
    t.to_csv(path, index=False)
    tab = wings_mod.WingTable.read(path, cfg.psf_wing_rmax_pix, cfg.psf_wing_rin_pix)
    for key, g in t.groupby("key"):
        prof = tab.profiles.get(key)
        note = (
            f"wing light to {cfg.psf_wing_rmax_pix:g} px W={prof.W:.4f}, tail slope "
            f"{prof.slope:.2f}"
            if prof is not None
            else "too few stars: the all-detector profile is used"
        )
        print(f"  {key}: n={int(g.n.iloc[0])}  {note}")
    return t
