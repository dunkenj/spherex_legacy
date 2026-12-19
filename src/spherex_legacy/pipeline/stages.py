"""Pipeline stages. Each stage reads/writes under <workdir> and is resumable.

prepare -> index -> plan -> fetch -> psf -> phot -> collect   (staged: every image kept on disk)
prepare -> index -> run                                       (streaming: fetch, PSF, phot, delete
per image)
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from ..archive.cache import Cache, safe_name
from ..archive.fetch import fetch_all
from ..archive.index import ExposureIndex, build_index
from ..archive.plan import plan_fetch, summarise
from ..catalog import avoid, ls_files
from ..catalog.epoch import propagate
from ..catalog.gaia import fetch_gaia, gaia_from_ls
from ..catalog.ls_io import build_model
from ..footprint.tiling import SourceIndex, TileGrid, roi_reach_deg
from ..footprint.tiling import _xyz as _unit_xyz
from ..imaging.exposure import BadExposureError, Exposure
from ..models.render import PsfCorrection, render_template
from ..models.seds import ls_sed_prior
from ..phot.linear_backend import fit_linear
from ..products import prior2
from ..products.spectra import MEAS_COLUMNS, TILE_FIT_COLUMNS, collect, write_measurements
from ..psf import gaia_psf, wings

MODEL_ROW_GROUP = 20_000


# ----------------------------------------------------------------------------- prepare
def prepare(cfg):
    """Model catalogue for the run: owned sources (model_catalog inside owned_box) are measured and
    reported; margin sources (outside owned_box, or from margin_catalogs) are modelled only. Margin
    sources farther than a tile ROI from every owned tile are dropped.
    """
    work = cfg.work
    work.mkdir(parents=True, exist_ok=True)
    grid = TileGrid(cfg.tile_nside, cfg.tile_ra_offset_deg)
    if cfg.model_catalog:
        model = build_model(
            cfg.model_catalog, cfg.ls_release, cfg.owned_box, cfg.margin_catalogs, cfg.photsys
        )
        model["tile"] = grid.tile_of(model.ra.values, model.dec.values)
    else:  # files found (and downloaded) for the targets by ls_files
        sel = ls_files.config_selection(cfg)
        files = ls_files.ensure_local(cfg)
        model = build_model(
            [p for p, _ in files],
            cfg.ls_release,
            cfg.owned_box,
            cfg.margin_catalogs,
            cfg.photsys,
            file_regions=dict(files),
        )
        model["tile"] = grid.tile_of(model.ra.values, model.dec.values)
        model["owned"] = ls_files.owned_mask(cfg, model, sel)
    own = model[model.owned]
    if own.empty:
        raise SystemExit("No owned sources: check model_catalog / owned_box / photsys")
    ids, counts = np.unique(own.tile.values, return_counts=True)
    cra, cdec = grid.centers(ids)
    rad = grid.radius_deg(ids)
    tiles = pd.DataFrame(
        {"tile": ids, "ra": cra, "dec": cdec, "radius_deg": rad, "n_owned": counts}
    )
    # keep margin sources that can fall in an owned tile's ROI (bounding box + margin + stamps)
    pad = roi_reach_deg(rad.max(), cfg.margin_arcsec)
    d, _ = SourceIndex(cra, cdec).tree.query(_unit_xyz(model.ra.values, model.dec.values))
    near = 2 * np.rad2deg(np.arcsin(np.clip(d / 2, 0, 1))) <= pad
    n_far = int((~near & ~model.owned).sum())
    model = (
        model[near | model.owned]
        .sort_values(["tile", "src_id"], kind="stable")
        .reset_index(drop=True)
    )
    model["avoid_bits"] = avoid.build(
        cfg, model, Cache(cfg.work, cfg.spherex_release).gaia_dir, work
    )
    # sorted by tile: per-image reads
    model.to_parquet(work / "model.parquet", row_group_size=MODEL_ROW_GROUP)
    tiles.to_parquet(work / "tiles.parquet")
    print(
        f"model sources: {len(model)} ({int(model.owned.sum())} owned, "
        f"{int((~model.owned).sum())} margin; "
        f"{n_far} distant margin sources dropped)  tiles: {len(tiles)}"
    )


# ----------------------------------------------------------------------------- index / plan /
# fetch
def index(cfg, show_columns=False):
    """Stage ``index``: query IRSA for SPHEREx images overlapping the tiles."""
    tiles = pd.read_parquet(cfg.work / "tiles.parquet")
    cache = Cache(cfg.work, cfg.spherex_release)
    df = build_index(
        cfg, cache, tiles.ra.values, tiles.dec.values, tiles.radius_deg.max(), show_columns
    )
    print(f"{len(df)} exposures in local index")


def plan(cfg, write=True):
    """Stage ``plan``: choose image versions and cutouts; write fetch_plan.parquet."""
    tiles = pd.read_parquet(cfg.work / "tiles.parquet")
    cache = Cache(cfg.work, cfg.spherex_release)
    ex = ExposureIndex(cache.root / "exposures.sqlite").frame(cfg.spherex_release)
    if ex.empty:
        raise SystemExit("Exposure index is empty: run `sxforce index` first.")
    if "version" in ex and ex["version"].notna().any():
        from packaging.version import Version

        ok = ex["version"].dropna().map(lambda v: Version(str(v)) >= Version(cfg.min_version))
        ex = ex[ex["version"].isna() | ok.reindex(ex.index, fill_value=True)]
    p = plan_fetch(
        ex,
        tiles.ra.values,
        tiles.dec.values,
        tiles.radius_deg.values,
        cfg.margin_arcsec / 3600.0,
        cfg.full_download_fraction,
    )
    print(summarise(p))
    if write:
        p.to_parquet(cfg.work / "fetch_plan.parquet")
    return p


def fetch(cfg):
    """Stage ``fetch``: download the planned images and ePSF tables to the cache."""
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
    frames = [
        fetch_gaia(r, d, rr, cfg.gaia_gmag_range, cache.gaia_dir)
        for r, d, rr in zip(ra, dec, rad, strict=False)
    ]
    return pd.concat(frames).drop_duplicates("source_id").reset_index(drop=True)


def _load_psf_json(d: Path) -> list:
    """Correction files of the current (image_id-keyed) schema; older obs_id-keyed ones are
    ignored.
    """
    rows = [json.loads(f.read_text()) for f in sorted(Path(d).glob("*.json"))]
    return [r for r in rows if "image_id" in r]


def _psf_stars(cfg, cache) -> pd.DataFrame:
    tiles = pd.read_parquet(cfg.work / "tiles.parquet")
    model = pd.read_parquet(cfg.work / "model.parquet")
    gaia = _gaia_footprint(cfg, cache, tiles, model)
    stars = gaia_psf.select_psf_stars(gaia, cfg)
    keep = gaia_psf.isolation_mask(
        stars.ra, stars.dec, gaia.ra, gaia.dec, cfg.gaia_isolation_arcsec
    )
    return stars[keep].reset_index(drop=True)


def _psf_json_current(f: Path, cfg) -> bool:
    """A correction file is reusable only if it was made with the current star-selection
    settings.
    """
    if not f.exists():
        return False
    j = json.loads(f.read_text())
    return (
        j.get("max_stars") == cfg.psf_max_stars and j.get("stamp_hs") == cfg.psf_stamp_halfsize_pix
    )


def _psf_init(cfg, stars):
    _G["cfg"], _G["stars"], _G["cache"] = cfg, stars, Cache(cfg.work, cfg.spherex_release)


def _psf_one(rec: dict):
    cfg, stars, cache = _G["cfg"], _G["stars"], _G["cache"]
    obs = str(rec["image_id"])
    exp = Exposure.load(
        cache.cutout_path(obs),
        cache.psf_path(obs),
        obs,
        rec["mjd"],
        cfg.subtract_zodi,
        cfg.ignore_flag_bits,
    )
    res = gaia_psf.refine(exp, stars, cfg)
    c = res.pop("corr")
    out = {
        **res,
        "image_id": obs,
        "obs_id": rec.get("obs_id"),
        "detector": rec.get("detector"),
        "scale": c.scale,
        "dx": c.dx,
        "dy": c.dy,
        "max_stars": cfg.psf_max_stars,
        "stamp_hs": cfg.psf_stamp_halfsize_pix,
    }
    out["psf_status"] = "fit" if np.isfinite(out["chi2_before"]) else "too_few_stars"
    (cfg.work / "psf_corr" / f"{safe_name(obs)}.json").write_text(json.dumps(out))
    return obs


def _psf_retry_one(task: dict):
    """Refit one poor exposure from the band-average correction; keep the first fit for
    provenance.
    """
    cfg, stars, cache = _G["cfg"], _G["stars"], _G["cache"]
    rec, first, ref = task["rec"], task["first"], task["ref"]
    obs = str(rec["image_id"])
    exp = Exposure.load(
        cache.cutout_path(obs),
        cache.psf_path(obs),
        obs,
        rec["mjd"],
        cfg.subtract_zodi,
        cfg.ignore_flag_bits,
    )
    start = PsfCorrection(*ref)
    res = gaia_psf.refine(exp, stars, cfg, start=start, alternatives=(start,))
    c = res.pop("corr")
    chi2_ref = res.pop("chi2_alt")[0]
    out = {
        **res,
        "image_id": obs,
        "obs_id": rec.get("obs_id"),
        "detector": rec.get("detector"),
        "scale": c.scale,
        "dx": c.dx,
        "dy": c.dy,
        "max_stars": cfg.psf_max_stars,
        "stamp_hs": cfg.psf_stamp_halfsize_pix,
        "retried": True,
        "retry_reason": task["reason"],
        "first_scale": first["scale"],
        "first_dx": first["dx"],
        "first_dy": first["dy"],
        "first_chi2_after": first["chi2_after"],
        "start_scale": start.scale,
        "start_dx": start.dx,
        "start_dy": start.dy,
        "chi2_ref": chi2_ref,
    }
    # Judge the retried fit against the same population as the first pass.
    pop = task["population"].copy()
    pop.loc[obs, list(pop.columns)] = [float(out[k]) for k in pop.columns]
    still_poor = gaia_psf.poor_fit_reasons(pop, cfg).loc[obs]
    out["retry_still_poor"] = still_poor
    out.update(
        retry_scale=out["scale"],
        retry_dx=out["dx"],
        retry_dy=out["dy"],
        retry_chi2_after=out["chi2_after"],
    )
    if not still_poor:
        out["psf_status"] = "retry_ok"
    else:
        # Still flagged: keep whichever of the refit, the band average and the pipeline ePSF fits
        # this exposure's stars best. A refit flagged only as an outlier (e.g. a real astrometric
        # offset) survives if it genuinely fits better; a collapsed fit loses to the band average.
        pick = gaia_psf.choose_after_retry(out["chi2_after"], chi2_ref, out["chi2_before"])
        if pick == "retry":
            out["psf_status"] = "retry_best"
        elif pick == "ref":
            out.update(
                scale=start.scale,
                dx=start.dx,
                dy=start.dy,
                chi2_after=chi2_ref,
                psf_status="fallback_ref",
            )
        else:
            out.update(
                scale=1.0,
                dx=0.0,
                dy=0.0,
                chi2_after=out["chi2_before"],
                psf_status="fallback_pipeline",
            )
    (cfg.work / "psf_corr" / f"{safe_name(obs)}.json").write_text(json.dumps(out))
    return obs, out["psf_status"]


def _psf_run(cfg, stars, fn, items):
    if cfg.workers <= 1 or len(items) <= 1:
        _psf_init(cfg, stars)
        return [fn(i) for i in items]
    with ProcessPoolExecutor(cfg.workers, initializer=_psf_init, initargs=(cfg, stars)) as ex:
        return list(ex.map(fn, items, chunksize=4))


def _psf_retry_pass(cfg, stars, recs, out_dir):
    """Find failed optimisations among the current corrections and refit them (see
    gaia_psf.poor_fit_reasons).
    """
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
    retried = (
        df["retried"].fillna(False).astype(bool)
        if "retried" in df
        else pd.Series(False, index=df.index)
    )
    poor = (reasons != "") & ~retried
    fitted = np.isfinite(pop.chi2_before.to_numpy())
    good = fitted & (reasons == "").to_numpy() & ~retried.to_numpy()
    ref = gaia_psf.reference_corrections(pop, good)
    if not poor.any():
        print("PSF retry: no poor fits")
        return
    tasks = [
        {
            "rec": rows[o],
            "reason": reasons[o],
            "first": js[o],
            "ref": tuple(ref.loc[o, ["ref_scale", "ref_dx", "ref_dy"]].astype(float)),
            "population": pop,
        }
        for o in poor[poor].index
    ]
    print(f"PSF retry: {len(tasks)} poor fit(s), refitting from the band-average correction")
    for obs, status in _psf_run(cfg, stars, _psf_retry_one, tasks):
        j = json.loads((out_dir / f"{safe_name(obs)}.json").read_text())
        print(
            f"  {obs} ({j['wave_um']:.2f} um, {j['retry_reason']}): first "
            f"scale={j['first_scale']:.3f} "
            f"chi2 {j['chi2_before']:.3f}->{j['first_chi2_after']:.3f}; start "
            f"scale={j['start_scale']:.3f} -> "
            f"{status}: scale={j['scale']:.3f} dx={j['dx']:+.3f} dy={j['dy']:+.3f} "
            f"chi2_after={j['chi2_after']:.3f}"
        )


def _psf_fill_pass(cfg, recs, out_dir):
    """Give exposures with too few PSF stars the average correction of clean fits at similar
    wavelength.
    """
    rows = {str(r["image_id"]) for r in recs}
    js = {
        o: json.loads((out_dir / f"{safe_name(o)}.json").read_text())
        for o in rows
        if (out_dir / f"{safe_name(o)}.json").exists()
    }
    if not js:
        return
    df = pd.DataFrame.from_dict(js, orient="index")
    ref = gaia_psf.too_few_star_corrections(df, cfg)
    if ref.empty:
        print("PSF fill: no exposures with too few stars")
        return
    for o, r in ref.iterrows():
        j = js[o]
        j.update(
            scale=float(r.ref_scale),
            dx=float(r.ref_dx),
            dy=float(r.ref_dy),
            ref_n=int(r.ref_n),
            psf_status="band_average",
        )
        (out_dir / f"{safe_name(o)}.json").write_text(json.dumps(j))
    print(
        f"PSF fill: {len(ref)} exposure(s) with < {cfg.psf_min_stars} stars use the band-average "
        f"correction (from {int(ref.ref_n.min())}-{int(ref.ref_n.max())} clean fits)"
    )


def psf(cfg, qa=False, qa_only=False, qa_n=None, force=False):
    """Per-exposure PSF corrections (brightest unsaturated Gaia stars, <= psf_max_stars), plus
    optional QA PNGs.
    """
    if cfg.psf_mode == "pipeline":
        print("psf_mode=pipeline: nothing to do")
        return
    cache = Cache(cfg.work, cfg.spherex_release)
    stars = _psf_stars(cfg, cache)
    print(
        f"{len(stars)} isolated Gaia PSF candidate stars in the footprint "
        f"(using the brightest <= {cfg.psf_max_stars} unsaturated per exposure)"
    )
    plan_df = pd.read_parquet(cfg.work / "fetch_plan.parquet")
    out = cfg.work / "psf_corr"
    out.mkdir(exist_ok=True)
    recs = [r for r in plan_df.to_dict("records") if cache.has(str(r["image_id"]))]
    if not qa_only:
        todo = [
            r
            for r in recs
            if force or not _psf_json_current(out / f"{safe_name(r['image_id'])}.json", cfg)
        ]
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
        df["psf_status"] = (
            df["psf_status"].fillna(pd.Series(status, index=df.index))
            if "psf_status" in df
            else status
        )
        df.to_csv(cfg.work / "psf_corr_summary.csv", index=False)
        print(f"summary: {cfg.work / 'psf_corr_summary.csv'} ({len(df)} exposures)")
        ref = gaia_psf.reference_from_fits(df, cfg)  # reusable by streaming runs (psf_reference)
        ref.to_parquet(cfg.work / "psf_reference.parquet")
    if qa or qa_only:
        psf_qa(cfg, cache, stars, plan_df, qa_n or cfg.psf_qa_n)


def psf_qa(cfg, cache, stars, plan_df, n: int):
    """Before/after PNGs for n exposures spread evenly in wavelength, plus a wavelength-trend
    summary.
    """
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
    mjd = dict(zip(plan_df.image_id.astype(str), plan_df.mjd, strict=False))
    for i in pick:
        r = elig.iloc[i]
        obs = str(r.image_id)
        exp = Exposure.load(
            cache.cutout_path(obs),
            cache.psf_path(obs),
            obs,
            mjd[obs],
            cfg.subtract_zodi,
            cfg.ignore_flag_bits,
        )
        ss = gaia_psf.choose_stars(exp, stars, cfg)
        path = qa_dir / f"{safe_name(obs)}_psfqa.png"
        make_qa_png(exp, ss, PsfCorrection(r.scale, r.dx, r.dy), cfg, path)
        print(f"  QA {r.wave_um:.2f} um -> {path}")
    print(f"QA images in {qa_dir}")


# ----------------------------------------------------------------------------- photometry
_G = {}


def meas_dir(cfg, pass_=1) -> Path:
    """Per-image measurement directory of a pass (pass 2: the two-pass prior refit)."""
    return cfg.work / ("meas" if pass_ == 1 else "meas_pass2")


def _init_worker(cfg, pass_=1):
    _G["cfg"] = cfg
    _G["pass"] = pass_
    _G["tiles"] = pd.read_parquet(cfg.work / "tiles.parquet").set_index("tile", drop=False)
    _G["grid"] = TileGrid(cfg.tile_nside, cfg.tile_ra_offset_deg)
    _G["cache"] = Cache(cfg.work, cfg.spherex_release)
    _G["wings"] = wings.load(cfg)
    f = cfg.work / "avoid_stars.parquet"
    _G["mask_stars"] = pd.read_parquet(f) if cfg.avoid_mask_star_gmax > 0 and f.exists() else None


def _image_model(cfg, grid, exp):
    """Model sources near an image: only the catalogue rows in tiles overlapping the image are read
    (model.parquet is sorted by tile, so the reads skip row groups), then a cone cut.
    """
    h, w = exp.shape
    xc, yc = (w - 1) / 2, (h - 1) / 2
    rra, rdec = exp.wcs.all_pix2world([[xc, yc], [0, 0], [w - 1, h - 1]], 0).T
    rad = (
        max(np.hypot((rra[1:] - rra[0]) * np.cos(np.deg2rad(rdec[0])), rdec[1:] - rdec[0])) + 0.02
    )
    tids = [int(t) for t in grid.tiles_in_cone(float(rra[0]), float(rdec[0]), float(rad))]
    m = pq.read_table(cfg.work / "model.parquet", filters=[("tile", "in", tids)]).to_pandas()
    if m.empty:
        return m
    near = SourceIndex(m.ra.values, m.dec.values).cone(rra[0], rdec[0], rad)
    return m.iloc[np.sort(near)].reset_index(drop=True)


def _corr_from_json(cfg, j: dict | None):
    """(PsfCorrection, psf_mode) from a psf_corr record."""
    if j is None or cfg.psf_mode != "gaia_refined":
        return PsfCorrection(), "pipeline"
    if j.get("psf_status") == "band_average":  # too few stars: band average
        if cfg.psf_fill_too_few and j["scale"] > 0:
            return PsfCorrection(j["scale"], j["dx"], j["dy"]), "band_average"
    elif j.get("n_stars", 0) >= cfg.psf_min_stars and j["scale"] > 0:
        return PsfCorrection(j["scale"], j["dx"], j["dy"]), "gaia_refined"
    return PsfCorrection(), "pipeline"


def _load_exposure(cfg, cache, rec):
    """Exposure, or None for a bad image (logged in skipped_exposures.tsv)."""
    obs = str(rec["image_id"])
    if not np.isfinite(rec["mjd"]):
        raise ValueError(f"{obs}: no MJD in index (needed for proper-motion propagation)")
    try:
        return Exposure.load(
            cache.cutout_path(obs),
            cache.psf_path(obs),
            obs,
            rec["mjd"],
            cfg.subtract_zodi,
            cfg.ignore_flag_bits,
            cfg.skip_bad_astrometry,
        )
    except BadExposureError as e:
        with open(cfg.work / "skipped_exposures.tsv", "a") as f:
            f.write(f"{obs}\t{e}\n")
        return None


_COMP_COLS = ["c1_n", "c1_r", "c1_e1", "c1_e2", "c1_w", "c2_n", "c2_r", "c2_e1", "c2_e2", "c2_w"]


def _components(row):
    return [
        (row.c1_n, row.c1_r, row.c1_e1, row.c1_e2, row.c1_w),
        (row.c2_n, row.c2_r, row.c2_e1, row.c2_e2, row.c2_w),
    ]


def process_exposure(rec: dict) -> int:
    """Staged `phot`: measure one cached image with its psf_corr record."""
    cfg, cache = _G["cfg"], _G["cache"]
    obs = str(rec["image_id"])
    if (meas_dir(cfg, _G.get("pass", 1)) / f"{safe_name(obs)}.parquet").exists():
        return 0
    exp = _load_exposure(cfg, cache, rec)
    if exp is None:
        _mark_phot_done(cfg, obs)
        return 0
    cf = cfg.work / "psf_corr" / f"{safe_name(obs)}.json"
    corr, psf_mode = _corr_from_json(cfg, json.loads(cf.read_text()) if cf.exists() else None)
    n = measure_exposure(cfg, exp, rec, corr, psf_mode)
    _mark_phot_done(cfg, obs)
    return n


def measure_exposure(cfg, exp, rec, corr, psf_mode) -> int:
    """Fit every owned tile the image overlaps; write meas/<image>.parquet and its tile-fit
    records.
    Returns the number of (image, tile) fits.
    """
    tiles, grid = _G["tiles"], _G["grid"]
    obs = str(rec["image_id"])
    h, w = exp.shape
    sub = _image_model(cfg, grid, exp)
    if sub.empty:
        return 0
    if _G.get("mask_stars") is not None:
        avoid.mask_pixels(exp, _G["mask_stars"], cfg)  # zero ivar around the brightest stars
    ra, dec = propagate(sub.ra, sub.dec, sub.pmra, sub.pmdec, sub.ref_epoch, exp.mjd)
    x, y = exp.world_to_pix(ra, dec)
    hs = cfg.stamp_halfsize_pix
    marg = int(np.ceil(cfg.margin_arcsec / exp.pix_arcsec))
    zones = exp.zones_for(np.clip(x, 0, w - 1), np.clip(y, 0, h - 1))
    # background mesh fixed to the parent image
    bg_origin = tuple(float(v) for v in exp.parent_pixels(0.0, 0.0))
    # 0-based parent-detector pixels
    xdet, ydet = (np.asarray(v, float) for v in exp.parent_pixels(x, y))
    rows, trecs, mrows = [], [], []
    owned = sub.owned.to_numpy()
    comp_arr = sub[_COMP_COLS].to_numpy(float)  # (n, 10): c1_* then c2_*
    tpl_cache = {}  # source -> template, shared by all tiles
    wing = _G["wings"].get(rec.get("detector")) if _G.get("wings") is not None else None
    whs = np.zeros(len(sub), int)
    if wing is not None:  # stamp half-size from each source's predicted flux vs pixel noise
        good = exp.ivar > 0
        pix_noise = float(np.median(1 / np.sqrt(exp.ivar[good]))) if good.any() else np.inf
        mu_all, _ = ls_sed_prior(sub, float(np.median(exp.epsf.cwave)), 0.0, 1.0)
        whs = np.ceil(wing.radius_for(mu_all, cfg.psf_wing_level * pix_noise)).astype(int)
    pass_ = _G.get("pass", 1)
    # pass 1 of a two-pass run: also keep margin-source rows
    margin_rows = pass_ == 1 and cfg.two_pass
    p1m = p1v = None
    if pass_ == 2:  # pass-1 likelihood per source, without this image's rows
        p1m, p1v = _pass1_likelihood(cfg, sub, exp, x, y, obs)

    def template(i):
        t_ = tpl_cache.get(i)
        if t_ is None:
            c = comp_arr[i]
            t_ = render_template(
                exp.epsf.kernel(zones[i]),
                exp.epsf.ovsmp,
                x[i],
                y[i],
                [tuple(c[:5]), tuple(c[5:])],
                exp.cd_arcsec,
                hs,
                cfg.point_like_r_arcsec,
                corr,
                cfg.ls_shape_flip_sign,
                wing,
                whs[i],
            )
            tpl_cache[i] = t_
        return t_

    for tid in np.unique(sub.tile.to_numpy()[owned]):
        if tid not in tiles.index:
            continue
        t = tiles.loc[tid]
        tsub = sub[(sub.tile == t.tile) & sub.owned]
        if tsub.empty:
            continue
        cx, cy = grid.corners([t.tile])
        px, py = exp.world_to_pix(cx[0], cy[0])
        roi = (
            int(np.floor(px.min())) - marg,
            int(np.ceil(px.max())) + marg + 1,
            int(np.floor(py.min())) - marg,
            int(np.ceil(py.max())) + marg + 1,
        )
        tmask = np.isin(np.arange(len(sub)), tsub.index.values)
        tin = tmask & (x >= 0) & (x < w) & (y >= 0) & (y < h)
        if not tin.any():
            continue
        reach = np.maximum(hs, whs)  # bright sources' wings reach further
        sel = np.flatnonzero(
            (x > roi[0] - reach)
            & (x < roi[1] + reach)
            & (y > roi[2] - reach)
            & (y < roi[3] + reach)
        )
        tpl = [template(i) for i in sel]
        selset = set(sel.tolist())
        tcols = [int(np.flatnonzero(sel == i)[0]) for i in np.flatnonzero(tin) if i in selset]
        if not tcols:
            continue
        mcols = []
        if margin_rows:  # margin sources inside the ROI and on the image
            xs, ys = x[sel], y[sel]
            mcols = np.flatnonzero(
                ~owned[sel]
                & (xs >= max(roi[0], 0))
                & (xs < min(roi[1], w))
                & (ys >= max(roi[2], 0))
                & (ys < min(roi[3], h))
            ).tolist()
        x0, x1, y0, y1 = max(roi[0], 0), min(roi[1], w), max(roi[2], 0), min(roi[3], h)
        good = exp.ivar[y0:y1, x0:x1] > 0
        if good.sum() < 20:
            continue
        noise = float(np.median(1 / np.sqrt(exp.ivar[y0:y1, x0:x1][good])))
        zc = exp.zones_for(
            np.array([np.clip((x0 + x1) / 2, 0, w - 1)]),
            np.array([np.clip((y0 + y1) / 2, 0, h - 1)]),
        )[0]
        mu = ivp = None
        if cfg.prior_mode == "ls_sed":
            mu, ivp = ls_sed_prior(
                sub.iloc[sel],
                float(exp.epsf.cwave[zc]),
                cfg.prior_floor_nsigma * noise,
                cfg.prior_scale,
            )
        ex_mu = ex_iv = None
        if p1m is not None and mu is not None:  # pass 2: neighbours held near their pass-1 spectra
            ex_mu, ex_iv = p1m[sel], prior2.likelihood_ivar(p1m[sel], p1v[sel], cfg.prior2_frac)
        # every owned source in the ROI is unbounded (not just this tile's), so a source's flux
        # does not depend on which tile or sources are being reported
        res = fit_linear(
            exp.flux,
            exp.ivar,
            tpl,
            (x0, x1, y0, y1),
            mu,
            ivp,
            tcols + mcols,
            cfg.nonneg,
            cfg.fit_background,
            solver=cfg.solver,
            unbounded=np.flatnonzero(owned[sel]),
            err_check_n=cfg.err_check_n,
            seed=int(t.tile) % 2**31,
            bg_mesh=cfg.bg_mesh_pix,
            bg_origin=bg_origin,
            extra_mu=ex_mu,
            extra_ivar=ex_iv,
            extra_cap=cfg.prior2_max_weight,
        )
        nt = len(tcols)
        if mcols:
            mc = np.asarray(mcols)
            fm = res.flux[nt:]
            # margin sources held at the bound: no estimate
            okm = np.isfinite(res.err[nt:]) & (fm != 0)
            wvm, _, _ = exp.wave_at(x[sel[mc]], y[sel[mc]], cfg.wavelength_source)
            mrows.append(
                pd.DataFrame(
                    {
                        "src_id": sub.src_id.to_numpy()[sel[mc]],
                        "tile": np.int32(t.tile),
                        "image_id": obs,
                        "wave_um": wvm,
                        "flux_ujy": fm,
                        "err_ujy": res.err[nt:],
                        "prior_ujy": mu[mc] if mu is not None else np.nan,
                        "chi2_red": res.chi2_red[nt:],
                        "valid_frac": res.valid_frac[nt:],
                    }
                )[okm]
            )
            res = _head(res, nt)
        s = sub.iloc[sel[tcols]]
        wv, bwv, wsrc = exp.wave_at(x[sel[tcols]], y[sel[tcols]], cfg.wavelength_source)
        tc = np.asarray(tcols)
        if mu is not None:
            prior = mu[tc]
            info = np.clip(1.0 - res.err**2 * ivp[tc], 0.0, 1.0)  # 1 - var_post / var_prior
        else:
            prior, info = np.full(len(tc), np.nan), np.ones(len(tc))
        cid = np.where(
            res.corr_idx >= 0, sub.src_id.to_numpy()[sel[np.clip(res.corr_idx, 0, None)]], ""
        )
        f4 = np.float32
        rows.append(
            pd.DataFrame(
                {
                    "src_id": s.src_id.values,
                    "tile": np.int32(t.tile),
                    "image_id": obs,
                    "wave_um": wv.astype(f4),
                    "bw_um": np.asarray(bwv, f4),
                    "flux_ujy": res.flux.astype(f4),
                    "err_ujy": res.err.astype(f4),
                    "prior_ujy": prior.astype(f4),
                    "info_frac": info.astype(f4),
                    "chi2_red": res.chi2_red.astype(f4),
                    "npix": res.npix.astype(np.int16),
                    "blend_frac": res.blend_frac.astype(f4),
                    "max_corr": res.max_corr.astype(f4),
                    "max_corr_id": cid,
                    "valid_frac": res.valid_frac.astype(f4),
                    "x_det": xdet[sel[tcols]].astype(f4),
                    "y_det": ydet[sel[tcols]].astype(f4),
                    "template_total": np.array(
                        [tpl[j].total if tpl[j] is not None else np.nan for j in tcols], f4
                    ),
                }
            )
        )
        trecs.append(
            dict(
                image_id=obs,
                tile=int(t.tile),
                obs_id=rec.get("obs_id"),
                mjd=exp.mjd,
                detector=rec.get("detector", np.nan),
                version=exp.version,
                wave_src=str(wsrc[0]),
                psf_mode=psf_mode,
                psf_scale=corr.scale,
                psf_dx=corr.dx,
                psf_dy=corr.dy,
                background_ujy=res.background,
                solver=res.solver,
                n_model=len(sel),
                n_owned_fit=len(tc),
                n_bound=res.n_bound,
                med_chi2=float(np.nanmedian(res.chi2_red))
                if np.isfinite(res.chi2_red).any()
                else np.nan,
                err_check=res.err_check,
                noise_ujy_pix=noise,
            )
        )
    if rows:
        md = meas_dir(cfg, pass_)
        md.mkdir(exist_ok=True)
        # tile fits and margin rows first: an existing meas/<image>.parquet marks the image as done
        # on resume
        write_measurements(pd.DataFrame(trecs)[TILE_FIT_COLUMNS], md / "tile_fits", safe_name(obs))
        if mrows:  # one row per margin source and image: the tile fit with the smallest error
            m = (
                pd.concat(mrows, ignore_index=True)
                .sort_values("err_ujy")
                .drop_duplicates("src_id")
            )
            write_measurements(m.reset_index(drop=True), md / "margin", safe_name(obs))
        write_measurements(pd.concat(rows, ignore_index=True)[MEAS_COLUMNS], md, safe_name(obs))
    return len(rows)


def _head(res, n):
    """A FitResult restricted to its first n targets."""
    from dataclasses import replace

    cut = {
        k: getattr(res, k)[:n]
        for k in (
            "flux",
            "err",
            "chi2_red",
            "npix",
            "blend_frac",
            "max_corr",
            "valid_frac",
            "corr_idx",
        )
    }
    return replace(res, **cut)


def _pass1_likelihood(cfg, sub, exp, x, y, obs):
    """Pass-1 (mean, variance) of every model source at its wavelength in this image, leaving out
    this image's own pass-1 rows (products/prior2.py).
    """
    h, w = exp.shape
    S = prior2.load_sums(cfg.work, np.unique(sub.tile.to_numpy()), sub.src_id.to_numpy())
    md, n = meas_dir(cfg, 1), safe_name(obs)
    own = [
        pd.read_parquet(f, columns=prior2.ROW_COLUMNS)
        for f in (md / f"{n}.parquet", md / "margin" / f"{n}.parquet")
        if f.exists()
    ]
    if own:
        fits = pd.read_parquet(
            md / "tile_fits" / f"{n}.parquet",
            columns=["image_id", "tile", "noise_ujy_pix", "med_chi2"],
        )
        prior2.leave_out(S, sub.src_id.to_numpy(), pd.concat(own, ignore_index=True), fits, cfg)
    wv, _, _ = exp.wave_at(np.clip(x, 0, w - 1), np.clip(y, 0, h - 1), cfg.wavelength_source)
    return prior2.likelihood_at(S, wv)


def _phot_done_dir(cfg, pass_=1):
    return meas_dir(cfg, pass_) / ".done"


def _mark_phot_done(cfg, obs, pass_=None):
    d = _phot_done_dir(cfg, _G.get("pass", 1) if pass_ is None else pass_)
    d.mkdir(parents=True, exist_ok=True)
    (d / safe_name(obs)).touch()


def _phot_is_done(cfg, obs, pass_=1):
    n = safe_name(obs)
    return (_phot_done_dir(cfg, pass_) / n).exists() or (
        meas_dir(cfg, pass_) / f"{n}.parquet"
    ).exists()


def prior2_stage(cfg, rebuild=False) -> dict | None:
    """Build prior_pass1.parquet from pass-1 rows. Kept if pass 2 has started (its images must all
    use the same prior) unless rebuild.
    """
    f = cfg.work / "prior_pass1.parquet"
    started = (_phot_done_dir(cfg, 2).exists() and any(_phot_done_dir(cfg, 2).iterdir())) or any(
        meas_dir(cfg, 2).glob("*.parquet")
    )
    if f.exists() and started and not rebuild:
        print(f"prior2: keeping {f.name} (pass 2 has started)")
        return None
    info = prior2.build(cfg)
    print("prior2: " + ", ".join(f"{k} {v}" for k, v in info.items()))
    return info


def phot(cfg, force=False, pass_=1):
    """Stage ``phot``: forced photometry on every cached image (pass 1 or 2).

    Already-measured images are skipped unless force is set.
    """
    cache = Cache(cfg.work, cfg.spherex_release)
    plan_df = pd.read_parquet(cfg.work / "fetch_plan.parquet")
    recs = [r for r in plan_df.to_dict("records") if cache.has(str(r["image_id"]))]
    ntot = len(recs)
    if pass_ == 2 and not (cfg.work / "prior_pass1.parquet").exists():
        prior2_stage(cfg)
    if not force:  # resume: skip images already measured
        recs = [r for r in recs if not _phot_is_done(cfg, str(r["image_id"]), pass_)]
    print(
        f"photometry (pass {pass_}) on {len(recs)} cached exposures ({ntot - len(recs)} already "
        "done)"
    )
    if cfg.workers <= 1:
        _init_worker(cfg, pass_)
        n = sum(process_exposure(r) for r in recs)
    else:
        with ProcessPoolExecutor(
            cfg.workers, initializer=_init_worker, initargs=(cfg, pass_)
        ) as ex:
            n = sum(ex.map(process_exposure, recs))
    print(f"wrote measurements for {n} (exposure, tile) pairs")


# ----------------------------------------------------------------------------- streaming run
def _init_stream(cfg, stars, ref, pass_=1):
    _init_worker(cfg, pass_)
    _G["stars"], _G["ref"] = stars, ref


def _psf_record_current(cfg, j: dict | None) -> bool:
    return (
        j is not None
        and j.get("max_stars") == cfg.psf_max_stars
        and j.get("stamp_hs") == cfg.psf_stamp_halfsize_pix
    )


def _psf_first_fit(cfg, exp, rec, stars) -> dict:
    """Unjudged correction fit for one image (psf_corr record with final=False)."""
    obs = str(rec["image_id"])
    res = gaia_psf.refine(exp, stars, cfg)
    c = res.pop("corr")
    out = {
        **res,
        "image_id": obs,
        "obs_id": rec.get("obs_id"),
        "detector": rec.get("detector"),
        "scale": c.scale,
        "dx": c.dx,
        "dy": c.dy,
        "max_stars": cfg.psf_max_stars,
        "stamp_hs": cfg.psf_stamp_halfsize_pix,
        "final": False,
    }
    out["psf_status"] = "fit" if np.isfinite(out["chi2_before"]) else "too_few_stars"
    return out


def _psf_finalise(cfg, exp, j: dict, stars, ref) -> dict:
    """Retry/fill decision for one image against the reference table (as the staged retry and fill
    passes do against the whole population): too few stars -> band average; poor fit -> refit from
    the band average and keep the best of refit, band average and pipeline ePSF.
    """
    key = gaia_psf.band_key(j.get("detector"), j["wave_um"])
    row = gaia_psf.reference_row(ref, key)
    refc = gaia_psf.reference_correction(row)
    j = {
        **j,
        "final": True,
        "ref_key": key if row is not None else None,
        "ref_scale": refc.scale,
        "ref_dx": refc.dx,
        "ref_dy": refc.dy,
    }
    if not np.isfinite(j["chi2_before"]):
        if cfg.psf_fill_too_few and row is not None:
            j.update(
                scale=refc.scale,
                dx=refc.dx,
                dy=refc.dy,
                psf_status="band_average",
                ref_n=int(row["n"]),
            )
        return j
    reason = gaia_psf.poor_fit_reason(j, row, cfg)
    if not reason or not cfg.psf_retry or row is None:
        j["retry_reason"] = reason
        return j
    res = gaia_psf.refine(exp, stars, cfg, start=refc, alternatives=(refc,))
    c = res.pop("corr")
    chi2_ref = res.pop("chi2_alt")[0]
    retry = {
        "chi2_before": res["chi2_before"],
        "chi2_after": res["chi2_after"],
        "scale": c.scale,
        "dx": c.dx,
        "dy": c.dy,
    }
    still = gaia_psf.poor_fit_reason(retry, row, cfg)
    j.update(
        retried=True,
        retry_reason=reason,
        retry_still_poor=still,
        first_scale=j["scale"],
        first_dx=j["dx"],
        first_dy=j["dy"],
        first_chi2_after=j["chi2_after"],
        chi2_ref=chi2_ref,
        retry_scale=c.scale,
        retry_dx=c.dx,
        retry_dy=c.dy,
        retry_chi2_after=res["chi2_after"],
    )
    if not still:
        j.update(
            scale=c.scale, dx=c.dx, dy=c.dy, chi2_after=res["chi2_after"], psf_status="retry_ok"
        )
        return j
    pick = gaia_psf.choose_after_retry(res["chi2_after"], chi2_ref, j["chi2_before"])
    if pick == "retry":
        j.update(
            scale=c.scale, dx=c.dx, dy=c.dy, chi2_after=res["chi2_after"], psf_status="retry_best"
        )
    elif pick == "ref":
        j.update(
            scale=refc.scale,
            dx=refc.dx,
            dy=refc.dy,
            chi2_after=chi2_ref,
            psf_status="fallback_ref",
        )
    else:
        j.update(
            scale=1.0, dx=0.0, dy=0.0, chi2_after=j["chi2_before"], psf_status="fallback_pipeline"
        )
    return j


def stream_one(task: dict) -> dict:
    """One image of a streaming run: PSF correction (first fit; judged against the reference unless
    this is a warm-up image), then photometry. The main process deletes the image afterwards.
    """
    import time

    cfg, cache, stars, ref = _G["cfg"], _G["cache"], _G["stars"], _G["ref"]
    rec, warm = task["rec"], task["warmup"]
    obs = str(rec["image_id"])
    t0 = time.perf_counter()
    exp = _load_exposure(cfg, cache, rec)
    if exp is None:
        if not warm:
            _mark_phot_done(cfg, obs)
        return {"image_id": obs, "n_fits": 0, "skipped": True}
    corr, psf_mode = PsfCorrection(), "pipeline"
    if cfg.psf_mode == "gaia_refined":
        cf = cfg.work / "psf_corr" / f"{safe_name(obs)}.json"
        j = json.loads(cf.read_text()) if cf.exists() else None
        if not _psf_record_current(cfg, j):
            j = _psf_first_fit(cfg, exp, rec, stars)
            _write_json(cf, j)
        if warm:
            return {"image_id": obs, "n_fits": 0, "t_psf": time.perf_counter() - t0}
        if not j.get("final", True):  # records from the staged `psf` stage are final
            j = _psf_finalise(cfg, exp, j, stars, ref)
            _write_json(cf, j)
        corr, psf_mode = _corr_from_json(cfg, j)
    t1 = time.perf_counter()
    n = measure_exposure(cfg, exp, rec, corr, psf_mode)
    _mark_phot_done(cfg, obs)
    return {"image_id": obs, "n_fits": n, "t_psf": t1 - t0, "t_phot": time.perf_counter() - t1}


def _write_json(path: Path, obj: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.part")
    tmp.write_text(json.dumps(obj))
    tmp.replace(path)


def _stream(cfg, cache, recs, warmup, stars, ref, stats, label, pass_=1):
    """Fetch -> process -> delete with at most cfg.stream_max_images images on disk.

    Fetches run in a thread pool, images are processed by a process pool, and an image's files are
    deleted (unless keep_cache) as soon as it is processed. Failed fetches and failed images are
    logged and left not-done, so a later run retries them.
    """
    import time
    from collections import deque
    from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

    from ..archive.fetch import get_backend

    backend = get_backend(cfg, cache)
    cap = cfg.stream_max_images or (2 * cfg.workers + cfg.fetch_workers)
    pending = deque(recs)
    fetching, running = {}, {}
    n_done = n_err = 0
    t0 = time.perf_counter()
    log = cfg.work / "run_errors.tsv"

    def on_disk():
        return len(fetching) + len(running)

    def note_disk():
        stats["peak_disk_bytes"] = max(stats.get("peak_disk_bytes", 0), cache.disk_bytes())
        stats["peak_images"] = max(stats.get("peak_images", 0), on_disk())

    keep = cfg.keep_cache or (cfg.two_pass and pass_ == 1 and cfg.keep_sweep_cache)

    def release(obs):
        if not keep:
            cache.remove(obs)

    with (
        ThreadPoolExecutor(cfg.fetch_workers) as fx,
        ProcessPoolExecutor(
            cfg.workers, initializer=_init_stream, initargs=(cfg, stars, ref, pass_)
        ) as px,
    ):
        while pending or fetching or running:
            while pending and on_disk() < cap:
                rec = pending.popleft()
                row = SimpleNamespace(
                    **{**rec, **({"mode": "full"} if cfg.fetch_backend == "full" else {})}
                )
                fetching[fx.submit(backend.fetch_one, row)] = rec
            note_disk()
            done, _ = wait(list(fetching) + list(running), return_when=FIRST_COMPLETED)
            for fut in done:
                if fut in fetching:
                    rec = fetching.pop(fut)
                    r = fut.result()
                    stats["bytes_fetched"] = stats.get("bytes_fetched", 0) + int(
                        r.get("nbytes", 0)
                    )
                    if str(r["status"]).startswith("error"):
                        n_err += 1
                        with open(log, "a") as f:
                            f.write(f"{label}\tfetch\t{rec['image_id']}\t{r['status']}\n")
                        continue
                    running[px.submit(stream_one, {"rec": rec, "warmup": warmup})] = rec
                    note_disk()
                else:
                    rec = running.pop(fut)
                    obs = str(rec["image_id"])
                    try:
                        r = fut.result()
                        stats["n_fits"] = stats.get("n_fits", 0) + r.get("n_fits", 0)
                        for k in ("t_psf", "t_phot"):
                            stats[k] = stats.get(k, 0.0) + r.get(k, 0.0)
                        n_done += 1
                    except Exception as e:  # keep going; retried on the next run
                        n_err += 1
                        with open(log, "a") as f:
                            f.write(f"{label}\tprocess\t{obs}\t{type(e).__name__}: {e}\n")
                    release(obs)
                    if n_done % 25 == 0 and n_done:
                        el = time.perf_counter() - t0
                        print(
                            f"  {label}: {n_done}/{len(recs)} images, {el / 60:.1f} min "
                            f"({el / n_done:.1f} s/image), fetched "
                            f"{stats.get('bytes_fetched', 0) / 1e9:.2f} GB, "
                            f"peak disk {stats.get('peak_disk_bytes', 0) / 1e6:.0f} MB",
                            flush=True,
                        )
    stats[f"{label}_wall_s"] = time.perf_counter() - t0
    stats[f"{label}_images"] = n_done
    stats[f"{label}_errors"] = n_err
    print(
        f"  {label}: {n_done} images processed, {n_err} errors, "
        f"{stats[f'{label}_wall_s'] / 60:.1f} min"
    )


def _warmup_sample(recs, n_per):
    """Deterministic warm-up images: n_per per detector, evenly spaced in image_id order."""
    df = pd.DataFrame(recs)
    det = df["detector"] if "detector" in df else pd.Series(np.nan, index=df.index)
    out = []
    for _, g in df.assign(_d=det.astype(str)).sort_values("image_id").groupby("_d"):
        k = np.unique(np.linspace(0, len(g) - 1, min(n_per, len(g))).round().astype(int))
        out.extend(g.iloc[k].drop(columns="_d").to_dict("records"))
    return out


def run(cfg, limit=None, images=None, force=False):
    """Streaming run: for each image, fetch -> PSF correction -> photometry -> delete; then
    collect.

    Needs `prepare` (and an exposure index; `plan` is run if there is no fetch plan). PSF
    retry/fill decisions are made per image against a reference table: cfg.psf_reference, or an
    existing <work>/psf_reference.parquet, or one built from a warm-up sample
    (psf_warmup_per_detector
    images
    per detector, PSF-fitted first and fetched again later unless keep_cache). Resumable: images
    with a .done marker are skipped, PSF records are reused.
    """
    import time

    t0 = time.perf_counter()
    cache = Cache(cfg.work, cfg.spherex_release)
    if not (cfg.work / "fetch_plan.parquet").exists():
        plan(cfg)
    plan_df = (
        pd.read_parquet(cfg.work / "fetch_plan.parquet")
        .sort_values("image_id")
        .reset_index(drop=True)
    )
    if images is not None:
        plan_df = plan_df[plan_df.image_id.astype(str).isin(set(map(str, images)))]
    if limit:
        plan_df = plan_df.iloc[
            np.unique(
                np.linspace(0, len(plan_df) - 1, min(limit, len(plan_df))).round().astype(int)
            )
        ]
    recs = plan_df.to_dict("records")
    for d in (
        cache.cutout_path("x").parent,
        cache.psf_path("x").parent,
    ):  # partial downloads of a killed run
        for f in d.glob("*.part*"):
            f.unlink()
    done = [r for r in recs if _phot_is_done(cfg, str(r["image_id"]))]
    if cfg.two_pass:
        done = [r for r in done if _phot_is_done(cfg, str(r["image_id"]), 2)]
    if not cfg.keep_cache:  # leftovers of an interrupted run
        for r in done:
            if cache.cutout_path(str(r["image_id"])).exists():
                cache.remove(str(r["image_id"]))
    todo = recs if force else [r for r in recs if not _phot_is_done(cfg, str(r["image_id"]))]
    print(
        f"run: {len(recs)} images in plan, {len(recs) - len(todo)} already done, {len(todo)} to "
        f"process; at most {cfg.stream_max_images or 2 * cfg.workers + cfg.fetch_workers} on disk"
        f"{' (keep_cache)' if cfg.keep_cache else ''}"
    )
    stats = {"images_in_plan": len(recs), "todo": len(todo)}
    stars, ref = None, None
    if cfg.psf_mode == "gaia_refined":
        stars = _psf_stars(cfg, cache)
        ref_path = cfg.work / "psf_reference.parquet"
        if cfg.psf_reference:
            ref = pd.read_parquet(cfg.psf_reference)
            ref.to_parquet(ref_path)
            stats["psf_reference"] = str(cfg.psf_reference)
        elif ref_path.exists():
            ref = pd.read_parquet(ref_path)
            stats["psf_reference"] = "existing"
        else:
            warm = _warmup_sample(recs, cfg.psf_warmup_per_detector)
            need = [
                r for r in warm if not _psf_record_current(cfg, _read_psf_json(cfg, r["image_id"]))
            ]
            print(f"PSF reference: warm-up on {len(warm)} images ({len(need)} to fit)")
            _stream(cfg, cache, need, True, stars, None, stats, "warmup")
            fits_ = [
                j for j in (_read_psf_json(cfg, r["image_id"]) for r in warm) if j is not None
            ]
            ref = gaia_psf.reference_from_fits(pd.DataFrame(fits_), cfg)
            ref.to_parquet(ref_path)
            stats["psf_reference"] = f"warm-up ({len(fits_)} images)"
        print("PSF reference:\n" + ref.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    _stream(cfg, cache, todo, False, stars, ref, stats, "main")
    if cfg.two_pass:  # pass 2: refit with neighbours' pass-1 priors
        collect_stage(cfg, passes=(1,))
        stats["prior2"] = prior2_stage(cfg)
        todo2 = (
            recs if force else [r for r in recs if not _phot_is_done(cfg, str(r["image_id"]), 2)]
        )
        print(
            f"run pass 2: {len(todo2)} images to process"
            f"{' (cached)' if cfg.keep_sweep_cache or cfg.keep_cache else ' (fetched again)'}"
        )
        _stream(cfg, cache, todo2, False, stars, ref, stats, "pass2", pass_=2)
    stats["wall_s"] = time.perf_counter() - t0
    stats["peak_disk_mb"] = stats.get("peak_disk_bytes", 0) / 1e6
    stats["gb_fetched"] = stats.get("bytes_fetched", 0) / 1e9
    n_img = max(stats.get("main_images", 0) + stats.get("pass2_images", 0), 1)
    stats["cpu_s_per_image"] = (stats.get("t_psf", 0) + stats.get("t_phot", 0)) / n_img
    stats["wall_s_per_image"] = stats.get("main_wall_s", 0) / n_img
    prev = (
        json.loads((cfg.work / "run_summary.json").read_text())
        if (cfg.work / "run_summary.json").exists()
        else []
    )
    _write_json(cfg.work / "run_summary.json", prev + [stats])
    print(
        f"run: {stats['main_images'] if 'main_images' in stats else 0} images in "
        f"{stats['wall_s'] / 60:.1f} min; "
        f"{stats['cpu_s_per_image']:.1f} CPU s/image (PSF {stats.get('t_psf', 0) / n_img:.1f}, "
        f"phot {stats.get('t_phot', 0) / n_img:.1f}); peak disk {stats['peak_disk_mb']:.0f} MB "
        f"({stats.get('peak_images', 0)} images); fetched {stats['gb_fetched']:.2f} GB"
    )
    collect_stage(cfg, passes=(2,) if cfg.two_pass else (1,))


def _read_psf_json(cfg, obs):
    f = cfg.work / "psf_corr" / f"{safe_name(str(obs))}.json"
    return json.loads(f.read_text()) if f.exists() else None


def collect_stage(cfg, passes=None):
    """Products of pass 1 (without two_pass: the products) and, with two_pass, of pass 2 (the
    products; pass 1's are written with a _pass1 suffix).
    """
    if passes is None:
        passes = (1, 2) if cfg.two_pass and any(meas_dir(cfg, 2).glob("*.parquet")) else (1,)
    for p in passes:
        suffix = "_pass1" if (cfg.two_pass and p == 1) else ""
        out = collect(cfg, meas_dir(cfg, p), suffix)
        print(f"-- collect pass {p}" if cfg.two_pass else "-- collect")
        for k, v in out.items():
            print(f"{k}: {v}")
