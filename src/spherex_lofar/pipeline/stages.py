"""Pipeline stages. Each stage reads/writes under <workdir> and is resumable.

prepare -> index -> plan -> fetch -> psf -> phot -> collect
"""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.table import Table

from ..archive.cache import Cache, safe_name
from ..archive.fetch import fetch_all
from ..archive.index import ExposureIndex, build_index
from ..archive.plan import plan_fetch, summarise
from ..catalog.epoch import propagate
from ..catalog.gaia import fetch_gaia, gaia_from_ls
from ..catalog.ls_io import flag_targets, load_model_catalog
from ..footprint.tiling import SourceIndex, TileGrid
from ..imaging.exposure import BadExposure, Exposure
from ..models.render import PsfCorrection, render_template
from ..models.seds import ls_sed_prior
from ..phot.linear_backend import fit_linear
from ..products.spectra import MEAS_COLUMNS, collect, write_measurements
from ..psf import gaia_psf


# ----------------------------------------------------------------------------- prepare
def prepare(cfg):
    work = cfg.work
    work.mkdir(parents=True, exist_ok=True)
    model = load_model_catalog(cfg.model_catalog, cfg.ls_release)
    tg = Table.read(cfg.targets).to_pandas()
    for c in tg.columns:
        if tg[c].dtype == object:
            tg[c] = tg[c].map(lambda v: v.decode().strip() if isinstance(v, bytes) else v)
    model = flag_targets(model, tg, cfg)
    grid = TileGrid(cfg.tile_nside)
    model["tile"] = grid.tile_of(model.ra.values, model.dec.values)
    t = model[model.is_target]
    ids, counts = np.unique(t.tile.values, return_counts=True)
    cra, cdec = grid.centers(ids)
    tiles = pd.DataFrame({"tile": ids, "ra": cra, "dec": cdec, "radius_deg": grid.radius_deg(ids), "n_targets": counts})
    model.to_parquet(work / "model.parquet")
    tiles.to_parquet(work / "tiles.parquet")
    print(f"model sources: {len(model)}  targets matched: {int(model.is_target.sum())}/{len(tg)}  tiles: {len(tiles)}")


# ----------------------------------------------------------------------------- index / plan / fetch
def index(cfg, show_columns=False):
    tiles = pd.read_parquet(cfg.work / "tiles.parquet")
    cache = Cache(cfg.work, cfg.spherex_release)
    df = build_index(cfg, cache, tiles.ra.values, tiles.dec.values, tiles.radius_deg.max(), show_columns)
    print(f"{len(df)} exposures in local index")


def plan(cfg, write=True):
    tiles = pd.read_parquet(cfg.work / "tiles.parquet")
    cache = Cache(cfg.work, cfg.spherex_release)
    ex = ExposureIndex(cache.root / "exposures.sqlite").frame(cfg.spherex_release)
    if ex.empty:
        raise SystemExit("Exposure index is empty: run `sxforce index` first.")
    if "version" in ex and ex["version"].notna().any():
        from packaging.version import Version
        ok = ex["version"].dropna().map(lambda v: Version(str(v)) >= Version(cfg.min_version))
        ex = ex[ex["version"].isna() | ok.reindex(ex.index, fill_value=True)]
    p = plan_fetch(ex, tiles.ra.values, tiles.dec.values, tiles.radius_deg.values,
                   cfg.margin_arcsec / 3600.0, cfg.full_download_fraction)
    print(summarise(p))
    if write:
        p.to_parquet(cfg.work / "fetch_plan.parquet")
    return p


def fetch(cfg):
    cache = Cache(cfg.work, cfg.spherex_release)
    p = pd.read_parquet(cfg.work / "fetch_plan.parquet")
    todo = p[[not cache.has(str(o)) for o in p.image_id]]
    print(f"{len(todo)} to fetch, {len(p) - len(todo)} cached")
    res = fetch_all(cfg, cache, todo)
    bad = [r for r in res if str(r["status"]).startswith("error")]
    print(f"done: {len(res) - len(bad)} ok, {len(bad)} errors (re-run `fetch` to retry)")
    for r in bad[:5]:
        print("  ", r)


# ----------------------------------------------------------------------------- PSF refinement
def _gaia_footprint(cfg, cache, tiles, model) -> pd.DataFrame:
    if cfg.gaia_source == "ls":
        return gaia_from_ls(model, cfg.gaia_gmag_range)
    ch = TileGrid(cfg.index_chunk_nside)
    cids = np.unique(ch.tile_of(tiles.ra.values, tiles.dec.values))
    ra, dec = ch.centers(cids)
    rad = ch.radius_deg(cids) + tiles.radius_deg.max()
    frames = [fetch_gaia(r, d, rr, cfg.gaia_gmag_range, cache.gaia_dir) for r, d, rr in zip(ra, dec, rad)]
    return pd.concat(frames).drop_duplicates("source_id").reset_index(drop=True)


def _load_psf_json(d: Path) -> list:
    """Correction files of the current (image_id-keyed) schema; older obs_id-keyed ones are ignored."""
    rows = [json.loads(f.read_text()) for f in sorted(Path(d).glob("*.json"))]
    return [r for r in rows if "image_id" in r]


def _psf_stars(cfg, cache) -> pd.DataFrame:
    tiles = pd.read_parquet(cfg.work / "tiles.parquet")
    model = pd.read_parquet(cfg.work / "model.parquet")
    gaia = _gaia_footprint(cfg, cache, tiles, model)
    stars = gaia_psf.select_psf_stars(gaia, cfg)
    keep = gaia_psf.isolation_mask(stars.ra, stars.dec, gaia.ra, gaia.dec, cfg.gaia_isolation_arcsec)
    return stars[keep].reset_index(drop=True)


def _psf_json_current(f: Path, cfg) -> bool:
    """A correction file is reusable only if it was made with the current star-selection settings."""
    if not f.exists():
        return False
    j = json.loads(f.read_text())
    return j.get("max_stars") == cfg.psf_max_stars and j.get("stamp_hs") == cfg.psf_stamp_halfsize_pix


def _psf_init(cfg, stars):
    _G["cfg"], _G["stars"], _G["cache"] = cfg, stars, Cache(cfg.work, cfg.spherex_release)


def _psf_one(rec: dict):
    cfg, stars, cache = _G["cfg"], _G["stars"], _G["cache"]
    obs = str(rec["image_id"])
    exp = Exposure.load(cache.cutout_path(obs), cache.psf_path(obs), obs, rec["mjd"], cfg.subtract_zodi, cfg.ignore_flag_bits)
    res = gaia_psf.refine(exp, stars, cfg)
    c = res.pop("corr")
    out = {**res, "image_id": obs, "obs_id": rec.get("obs_id"), "detector": rec.get("detector"), "scale": c.scale, "dx": c.dx, "dy": c.dy,
           "max_stars": cfg.psf_max_stars, "stamp_hs": cfg.psf_stamp_halfsize_pix}
    out["psf_status"] = "fit" if np.isfinite(out["chi2_before"]) else "too_few_stars"
    (cfg.work / "psf_corr" / f"{safe_name(obs)}.json").write_text(json.dumps(out))
    return obs


def _psf_retry_one(task: dict):
    """Refit one poor exposure from the band-average correction; keep the first fit for provenance."""
    cfg, stars, cache = _G["cfg"], _G["stars"], _G["cache"]
    rec, first, ref = task["rec"], task["first"], task["ref"]
    obs = str(rec["image_id"])
    exp = Exposure.load(cache.cutout_path(obs), cache.psf_path(obs), obs, rec["mjd"], cfg.subtract_zodi, cfg.ignore_flag_bits)
    start = PsfCorrection(*ref)
    res = gaia_psf.refine(exp, stars, cfg, start=start, alternatives=(start,))
    c = res.pop("corr")
    chi2_ref = res.pop("chi2_alt")[0]
    out = {**res, "image_id": obs, "obs_id": rec.get("obs_id"), "detector": rec.get("detector"), "scale": c.scale, "dx": c.dx, "dy": c.dy,
           "max_stars": cfg.psf_max_stars, "stamp_hs": cfg.psf_stamp_halfsize_pix,
           "retried": True, "retry_reason": task["reason"],
           "first_scale": first["scale"], "first_dx": first["dx"], "first_dy": first["dy"],
           "first_chi2_after": first["chi2_after"],
           "start_scale": start.scale, "start_dx": start.dx, "start_dy": start.dy, "chi2_ref": chi2_ref}
    # Judge the retried fit against the same population as the first pass.
    pop = task["population"].copy()
    pop.loc[obs, list(pop.columns)] = [float(out[k]) for k in pop.columns]
    still_poor = gaia_psf.poor_fit_reasons(pop, cfg).loc[obs]
    out["retry_still_poor"] = still_poor
    out.update(retry_scale=out["scale"], retry_dx=out["dx"], retry_dy=out["dy"], retry_chi2_after=out["chi2_after"])
    if not still_poor:
        out["psf_status"] = "retry_ok"
    else:
        # Still flagged: keep whichever of the refit, the band average and the pipeline ePSF fits this
        # exposure's stars best. A refit flagged only as an outlier (e.g. a real astrometric offset)
        # survives if it genuinely fits better; a collapsed fit loses to the band average.
        pick = gaia_psf.choose_after_retry(out["chi2_after"], chi2_ref, out["chi2_before"])
        if pick == "retry":
            out["psf_status"] = "retry_best"
        elif pick == "ref":
            out.update(scale=start.scale, dx=start.dx, dy=start.dy, chi2_after=chi2_ref, psf_status="fallback_ref")
        else:
            out.update(scale=1.0, dx=0.0, dy=0.0, chi2_after=out["chi2_before"], psf_status="fallback_pipeline")
    (cfg.work / "psf_corr" / f"{safe_name(obs)}.json").write_text(json.dumps(out))
    return obs, out["psf_status"]


def _psf_run(cfg, stars, fn, items):
    if cfg.workers <= 1 or len(items) <= 1:
        _psf_init(cfg, stars)
        return [fn(i) for i in items]
    with ProcessPoolExecutor(cfg.workers, initializer=_psf_init, initargs=(cfg, stars)) as ex:
        return list(ex.map(fn, items, chunksize=4))


def _psf_retry_pass(cfg, stars, recs, out_dir):
    """Find failed optimisations among the current corrections and refit them (see gaia_psf.poor_fit_reasons)."""
    rows = {str(r["image_id"]): r for r in recs}
    js = {}
    for obs in rows:
        f = out_dir / f"{safe_name(obs)}.json"
        if f.exists():
            js[obs] = json.loads(f.read_text())
    if not js:
        return
    df = pd.DataFrame.from_dict(js, orient="index")
    cols = ["chi2_before", "chi2_after", "scale", "dx", "dy", "wave_um"]
    pop = df[cols].astype(float)
    reasons = gaia_psf.poor_fit_reasons(pop, cfg)
    retried = df["retried"].fillna(False).astype(bool) if "retried" in df else pd.Series(False, index=df.index)
    poor = (reasons != "") & ~retried
    fitted = np.isfinite(pop.chi2_before.to_numpy())
    good = fitted & (reasons == "").to_numpy() & ~retried.to_numpy()
    ref = gaia_psf.reference_corrections(pop, good)
    if not poor.any():
        print("PSF retry: no poor fits")
        return
    tasks = [{"rec": rows[o], "reason": reasons[o], "first": js[o],
              "ref": tuple(ref.loc[o, ["ref_scale", "ref_dx", "ref_dy"]].astype(float)),
              "population": pop} for o in poor[poor].index]
    print(f"PSF retry: {len(tasks)} poor fit(s), refitting from the band-average correction")
    for obs, status in _psf_run(cfg, stars, _psf_retry_one, tasks):
        j = json.loads((out_dir / f"{safe_name(obs)}.json").read_text())
        print(f"  {obs} ({j['wave_um']:.2f} um, {j['retry_reason']}): first scale={j['first_scale']:.3f} "
              f"chi2 {j['chi2_before']:.3f}->{j['first_chi2_after']:.3f}; start scale={j['start_scale']:.3f} -> "
              f"{status}: scale={j['scale']:.3f} dx={j['dx']:+.3f} dy={j['dy']:+.3f} chi2_after={j['chi2_after']:.3f}")


def _psf_fill_pass(cfg, recs, out_dir):
    """Give exposures with too few PSF stars the average correction of clean fits at similar wavelength."""
    rows = {str(r["image_id"]) for r in recs}
    js = {o: json.loads((out_dir / f"{safe_name(o)}.json").read_text())
          for o in rows if (out_dir / f"{safe_name(o)}.json").exists()}
    if not js:
        return
    df = pd.DataFrame.from_dict(js, orient="index")
    ref = gaia_psf.too_few_star_corrections(df, cfg)
    if ref.empty:
        print("PSF fill: no exposures with too few stars")
        return
    for o, r in ref.iterrows():
        j = js[o]
        j.update(scale=float(r.ref_scale), dx=float(r.ref_dx), dy=float(r.ref_dy), ref_n=int(r.ref_n),
                 psf_status="band_average")
        (out_dir / f"{safe_name(o)}.json").write_text(json.dumps(j))
    print(f"PSF fill: {len(ref)} exposure(s) with < {cfg.psf_min_stars} stars use the band-average correction "
          f"(from {int(ref.ref_n.min())}-{int(ref.ref_n.max())} clean fits)")


def psf(cfg, qa=False, qa_only=False, qa_n=None, force=False):
    """Per-exposure PSF corrections (brightest unsaturated Gaia stars, <= psf_max_stars), plus optional QA PNGs."""
    if cfg.psf_mode == "pipeline":
        print("psf_mode=pipeline: nothing to do")
        return
    cache = Cache(cfg.work, cfg.spherex_release)
    stars = _psf_stars(cfg, cache)
    print(f"{len(stars)} isolated Gaia PSF candidate stars in the footprint "
          f"(using the brightest <= {cfg.psf_max_stars} unsaturated per exposure)")
    plan_df = pd.read_parquet(cfg.work / "fetch_plan.parquet")
    out = cfg.work / "psf_corr"
    out.mkdir(exist_ok=True)
    recs = [r for r in plan_df.to_dict("records") if cache.has(str(r["image_id"]))]
    if not qa_only:
        todo = [r for r in recs if force or not _psf_json_current(out / f"{safe_name(r['image_id'])}.json", cfg)]
        print(f"PSF fits: {len(todo)} to do, {len(recs) - len(todo)} up to date")
        _psf_run(cfg, stars, _psf_one, todo)
        if cfg.psf_retry:
            _psf_retry_pass(cfg, stars, recs, out)
        if cfg.psf_fill_too_few:
            _psf_fill_pass(cfg, recs, out)
    rows = _load_psf_json(out)
    if rows:
        df = pd.DataFrame(rows)
        status = np.where(np.isfinite(df.chi2_before.astype(float)), "fit", "too_few_stars")
        df["psf_status"] = df["psf_status"].fillna(pd.Series(status, index=df.index)) if "psf_status" in df else status
        df.to_csv(cfg.work / "psf_corr_summary.csv", index=False)
        print(f"summary: {cfg.work / 'psf_corr_summary.csv'} ({len(df)} exposures)")
    if qa or qa_only:
        psf_qa(cfg, cache, stars, plan_df, qa_n or cfg.psf_qa_n)


def psf_qa(cfg, cache, stars, plan_df, n: int):
    """Before/after PNGs for n exposures spread evenly in wavelength, plus a wavelength-trend summary."""
    from ..psf.qa import make_qa_png, make_summary_png
    corr_dir = cfg.work / "psf_corr"
    df = pd.DataFrame(_load_psf_json(corr_dir))
    if df.empty or "wave_um" not in df:
        print("No PSF corrections with wavelength information: run `sxforce psf --force` first.")
        return
    qa_dir = cfg.work / "psf_qa"
    qa_dir.mkdir(exist_ok=True)
    make_summary_png(df, qa_dir / "psf_summary.png")
    elig = df[df.n_stars >= cfg.psf_min_stars].sort_values("wave_um").reset_index(drop=True)
    if elig.empty:
        print("No exposures with enough PSF stars for QA images.")
        return
    pick = np.unique(np.linspace(0, len(elig) - 1, min(n, len(elig))).round().astype(int))
    mjd = dict(zip(plan_df.image_id.astype(str), plan_df.mjd))
    for i in pick:
        r = elig.iloc[i]
        obs = str(r.image_id)
        exp = Exposure.load(cache.cutout_path(obs), cache.psf_path(obs), obs, mjd[obs], cfg.subtract_zodi, cfg.ignore_flag_bits)
        ss = gaia_psf.choose_stars(exp, stars, cfg)
        path = qa_dir / f"{safe_name(obs)}_psfqa.png"
        make_qa_png(exp, ss, PsfCorrection(r.scale, r.dx, r.dy), cfg, path)
        print(f"  QA {r.wave_um:.2f} um -> {path}")
    print(f"QA images in {qa_dir}")


# ----------------------------------------------------------------------------- photometry
_G = {}


def _init_worker(cfg):
    _G["cfg"] = cfg
    _G["model"] = pd.read_parquet(cfg.work / "model.parquet")
    _G["tiles"] = pd.read_parquet(cfg.work / "tiles.parquet")
    _G["grid"] = TileGrid(cfg.tile_nside)
    m = _G["model"]
    _G["sidx"] = SourceIndex(m.ra.values, m.dec.values)
    _G["cache"] = Cache(cfg.work, cfg.spherex_release)


def _components(row):
    return [(row.c1_n, row.c1_r, row.c1_e1, row.c1_e2, row.c1_w),
            (row.c2_n, row.c2_r, row.c2_e1, row.c2_e2, row.c2_w)]


def process_exposure(rec: dict) -> int:
    cfg, model, tiles, grid, sidx, cache = (_G[k] for k in ("cfg", "model", "tiles", "grid", "sidx", "cache"))
    obs = str(rec["image_id"])
    out = cfg.work / "meas" / f"{safe_name(obs)}.parquet"
    if out.exists():
        return 0
    if not np.isfinite(rec["mjd"]):
        raise ValueError(f"{obs}: no MJD in index (needed for proper-motion propagation)")
    try:
        exp = Exposure.load(cache.cutout_path(obs), cache.psf_path(obs), obs, rec["mjd"], cfg.subtract_zodi,
                            cfg.ignore_flag_bits, cfg.skip_bad_astrometry)
    except BadExposure as e:
        with open(cfg.work / "skipped_exposures.tsv", "a") as f:
            f.write(f"{obs}\t{e}\n")
        return 0
    cf = cfg.work / "psf_corr" / f"{safe_name(obs)}.json"
    corr, psf_mode = PsfCorrection(), "pipeline"
    if cf.exists() and cfg.psf_mode == "gaia_refined":
        j = json.loads(cf.read_text())
        if j.get("psf_status") == "band_average":                        # too few stars: band average
            if cfg.psf_fill_too_few and j["scale"] > 0:
                corr, psf_mode = PsfCorrection(j["scale"], j["dx"], j["dy"]), "band_average"
        elif j.get("n_stars", 0) >= cfg.psf_min_stars and j["scale"] > 0:
            corr, psf_mode = PsfCorrection(j["scale"], j["dx"], j["dy"]), "gaia_refined"
    h, w = exp.shape
    # model sources near this image
    xc, yc = (w - 1) / 2, (h - 1) / 2
    rra, rdec = exp.wcs.all_pix2world([[xc, yc], [0, 0], [w - 1, h - 1]], 0).T
    rad = max(np.hypot((rra[1:] - rra[0]) * np.cos(np.deg2rad(rdec[0])), rdec[1:] - rdec[0])) + 0.02
    near = sidx.cone(rra[0], rdec[0], rad)
    if len(near) == 0:
        return 0
    sub = model.iloc[near].reset_index(drop=True)
    ra, dec = propagate(sub.ra, sub.dec, sub.pmra, sub.pmdec, sub.ref_epoch, exp.mjd)
    x, y = exp.world_to_pix(ra, dec)
    hs = cfg.stamp_halfsize_pix
    marg = int(np.ceil(cfg.margin_arcsec / exp.pix_arcsec))
    zones = exp.zones_for(np.clip(x, 0, w - 1), np.clip(y, 0, h - 1))
    rows = []
    for t in tiles.itertuples():
        tsub = sub[(sub.tile == t.tile) & sub.is_target]
        if tsub.empty:
            continue
        cx, cy = grid.corners([t.tile])
        px, py = exp.world_to_pix(cx[0], cy[0])
        roi = (int(np.floor(px.min())) - marg, int(np.ceil(px.max())) + marg + 1,
               int(np.floor(py.min())) - marg, int(np.ceil(py.max())) + marg + 1)
        tmask = np.isin(np.arange(len(sub)), tsub.index.values)
        tin = tmask & (x >= 0) & (x < w) & (y >= 0) & (y < h)
        if not tin.any():
            continue
        sel = np.flatnonzero((x > roi[0] - hs) & (x < roi[1] + hs) & (y > roi[2] - hs) & (y < roi[3] + hs))
        tpl = []
        for i in sel:
            r = sub.iloc[i]
            tpl.append(render_template(exp.epsf.stamp(zones[i]), exp.epsf.ovsmp, x[i], y[i], _components(r),
                                       exp.cd_arcsec, hs, cfg.point_like_r_arcsec, corr, cfg.ls_shape_flip_sign))
        selset = set(sel.tolist())
        tcols = [int(np.flatnonzero(sel == i)[0]) for i in np.flatnonzero(tin) if i in selset]
        if not tcols:
            continue
        x0, x1, y0, y1 = max(roi[0], 0), min(roi[1], w), max(roi[2], 0), min(roi[3], h)
        good = exp.ivar[y0:y1, x0:x1] > 0
        if good.sum() < 20:
            continue
        noise = float(np.median(1 / np.sqrt(exp.ivar[y0:y1, x0:x1][good])))
        zc = exp.zones_for(np.array([np.clip((x0 + x1) / 2, 0, w - 1)]), np.array([np.clip((y0 + y1) / 2, 0, h - 1)]))[0]
        mu = ivp = None
        if cfg.prior_mode == "ls_sed":
            mu, ivp = ls_sed_prior(sub.iloc[sel], float(exp.epsf.cwave[zc]), cfg.prior_floor_nsigma * noise, cfg.prior_scale)
        res = fit_linear(exp.flux, exp.ivar, tpl, (x0, x1, y0, y1), mu, ivp, tcols, cfg.nonneg, cfg.fit_background,
                         solver=cfg.solver)
        s = sub.iloc[sel[tcols]]
        wv, bwv, wsrc = exp.wave_at(x[sel[tcols]], y[sel[tcols]], cfg.wavelength_source)
        rows.append(pd.DataFrame({
            "src_id": s.src_id.values, "target_row": s.target_row.values, "tile": t.tile, "image_id": obs, "obs_id": rec.get("obs_id"),
            "mjd": exp.mjd, "detector": rec.get("detector", np.nan),
            "wave_um": wv, "bw_um": bwv, "wave_src": wsrc,
            "flux_ujy": res.flux, "err_ujy": res.err, "chi2_red": res.chi2_red, "npix": res.npix,
            "blend_frac": res.blend_frac, "max_corr": res.max_corr, "valid_frac": res.valid_frac,
            "background_ujy": res.background, "psf_mode": psf_mode, "psf_scale": corr.scale,
            "template_total": [tpl[j].total if tpl[j] is not None else np.nan for j in tcols],
            "solver": res.solver, "n_bound": res.n_bound,
            "version": exp.version}))
    if rows:
        (cfg.work / "meas").mkdir(exist_ok=True)
        write_measurements(pd.concat(rows, ignore_index=True)[MEAS_COLUMNS], cfg.work / "meas", safe_name(obs))
    _mark_phot_done(cfg, obs)
    return len(rows)


def _phot_done_dir(cfg):
    return cfg.work / "meas" / ".done"


def _mark_phot_done(cfg, obs):
    d = _phot_done_dir(cfg)
    d.mkdir(parents=True, exist_ok=True)
    (d / safe_name(obs)).touch()


def _phot_is_done(cfg, obs):
    n = safe_name(obs)
    return (_phot_done_dir(cfg) / n).exists() or (cfg.work / "meas" / f"{n}.parquet").exists()


def phot(cfg, force=False):
    cache = Cache(cfg.work, cfg.spherex_release)
    plan_df = pd.read_parquet(cfg.work / "fetch_plan.parquet")
    recs = [r for r in plan_df.to_dict("records") if cache.has(str(r["image_id"]))]
    ntot = len(recs)
    if not force:                                   # resume: skip images already measured
        recs = [r for r in recs if not _phot_is_done(cfg, str(r["image_id"]))]
    print(f"photometry on {len(recs)} cached exposures ({ntot - len(recs)} already done)")
    if cfg.workers <= 1:
        _init_worker(cfg)
        n = sum(process_exposure(r) for r in recs)
    else:
        with ProcessPoolExecutor(cfg.workers, initializer=_init_worker, initargs=(cfg,)) as ex:
            n = sum(ex.map(process_exposure, recs))
    print(f"wrote measurements for {n} (exposure, tile) pairs")


def collect_stage(cfg):
    df = collect(cfg.work / "meas", cfg.work / "spectra.parquet")
    print(f"{len(df)} measurements for {df.src_id.nunique()} sources -> {cfg.work / 'spectra.parquet'}")
