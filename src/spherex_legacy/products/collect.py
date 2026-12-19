"""Streaming `collect`: per-image measurement files -> per-source catalogue, in bounded memory.

A full sweep has ~4.6e8 measurements: too many to hold at once. collect works in three steps:

1. Self-calibration (cfg.selfcal): only the calibrator stars' rows are read (a filtered read of
   every meas file); the calibration (zero point per image, flat per detector) and the error floor
   are fitted from them.
2. Shuffle: the meas files are read in batches of about collect_batch_rows rows. Each batch gets
   everything that needs only the row itself (image index / detector / MJD, calibration factor and
   error floor, flags other than OUTLIER, FAILED values set to NaN, bin index) and is written to
   <work>/.collect_tmp<suffix>/t<tile>/ (a measurement belongs to its source's tile).
3. Per tile (process pool of cfg.collect_workers, 0 = cfg.workers): read the tile's rows, add
   OUTLIER flags (they need each source's whole spectrum), the mask and the binned spectra, and
   build the tile's catalogue rows; the main process appends them to catalogue<suffix>.parquet in
   tile order.

Peak memory is about one batch, or one tile per worker (EN1, 1 M-row batches: ~0.6 GB main, ~1.2 GB
per worker; lower collect_batch_rows or collect_workers if memory is short). The temporary files
(about the size of the meas files) are removed at the end. The result equals a whole-run in-memory
collect.
"""

from __future__ import annotations

import json
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from . import catalogue as C
from .channels import assign_bin, make_bins
from .selfcal import apply_selfcal, calibrators, fit_selfcal
from .spectra import (
    AVOID_FLAGS,
    FLAG_FAILED,
    MASK_FLAGS,
    MEAS_COLUMNS,
    QUALITY_FLAGS,
    TILE_FIT_COLUMNS,
    _read_all,
    bin_spectra,
    flag_rows,
    outlier_flags,
    source_flags,
)

_W = {}  # per-process context for the pool workers


def _check_schema(files):
    stale = [f.name for f in files if not set(MEAS_COLUMNS) <= set(pq.read_schema(f).names)]
    if stale:
        raise ValueError(
            f"{len(stale)} measurement file(s) have an older schema (e.g. {stale[0]}): rerun "
            "`sxforce phot --force` (or move the old meas/ directory aside)"
        )


def _with_fits(df: pd.DataFrame, fits_idx: pd.DataFrame, images: pd.Index) -> pd.DataFrame:
    key = pd.MultiIndex.from_arrays([df.image_id, df.tile])
    df["detector"] = fits_idx.detector.reindex(key).to_numpy(float)
    df["mjd"] = fits_idx.mjd.reindex(key).to_numpy(float)
    df["image_idx"] = images.get_indexer(df.image_id).astype(np.int32)
    return df


def _fit_calibration(cfg, files, fits, fits_idx, images, model):
    st = calibrators(model, cfg)
    if len(st) == 0:
        return None, {"status": "model has no Gaia columns"} if "is_gaia" not in model else {
            "status": "too few calibrator rows",
            "n_star_rows": 0,
            "n_stars": 0,
        }
    ids = st.tolist()
    parts = [
        pq.read_table(f, columns=MEAS_COLUMNS, filters=[("src_id", "in", ids)]).to_pandas()
        for f in files
    ]
    d = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=MEAS_COLUMNS)
    d = _with_fits(d, fits_idx, images).sort_values(["src_id", "wave_um"]).reset_index(drop=True)
    pre = flag_rows(d, fits, model, cfg, outliers=False)
    return fit_selfcal(d, d.detector.to_numpy(float), model, (pre & QUALITY_FLAGS) == 0, cfg)


def _batches(files, max_rows):
    batch, n = [], 0
    for f in files:
        k = pq.read_metadata(f).num_rows
        if batch and n + k > max_rows:
            yield batch
            batch, n = [], 0
        batch.append(f)
        n += k
    if batch:
        yield batch


def _init(ctx):
    _W.clear()
    _W.update(ctx)


def _shuffle_batch(job):
    """Row-level processing of a batch of meas files; rows written per tile. Returns per-tile row
    counts.
    """
    k, files = job
    cfg, tmp = _W["cfg"], _W["tmp"]
    df = pd.concat([pd.read_parquet(f, columns=MEAS_COLUMNS) for f in files], ignore_index=True)
    df = _with_fits(df, _W["fits_idx"], _W["images"])
    df["cal"] = np.float32(1.0)
    calib, floor = _W["calib"], _W["floor"]
    if calib is not None:
        fac = apply_selfcal(
            calib, df.image_id.to_numpy(), df.detector.to_numpy(float), df.x_det, df.y_det
        )
        df["flux_ujy"] = (df.flux_ujy / fac).astype(np.float32)
        df["err_ujy"] = (df.err_ujy / fac).astype(np.float32)
        df["cal"] = (1.0 / fac).astype(np.float32)
        if floor is not None:
            df["err_ujy"] = np.hypot(df.err_ujy, floor * np.abs(df.flux_ujy)).astype(np.float32)
    df["flag_bits"] = flag_rows(df, _W["fits"], _W["model"], cfg, outliers=False)
    failed = (df.flag_bits.to_numpy() & FLAG_FAILED) != 0
    df.loc[failed, ["flux_ujy", "err_ujy"]] = np.nan
    df["bin"] = assign_bin(
        df.wave_um.to_numpy(float), df.detector.to_numpy(float), _W["bins"]
    ).astype(np.int16)
    counts = {}
    for t, g in df.groupby("tile", sort=False):
        d = tmp / f"t{int(t)}"
        d.mkdir(exist_ok=True)
        g.to_parquet(d / f"b{k:06d}.parquet", index=False)
        counts[int(t)] = len(g)
    return counts


def _tile(t):
    """Catalogue rows (arrow table) of one tile's owned sources, and counts."""
    cfg, bins = _W["cfg"], _W["bins"]
    sources = _W["sources"]
    sources = sources[sources.tile == t].reset_index(drop=True)
    d = _W["tmp"] / f"t{int(t)}"
    files = sorted(d.glob("*.parquet")) if d.exists() else []
    if files:
        m = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
        m = m.sort_values(["src_id", "wave_um"], kind="stable").reset_index(drop=True)
        m["flag_bits"] = outlier_flags(m, m.flag_bits.to_numpy(), cfg)
    else:
        m = pd.DataFrame(
            {
                c: pd.Series(dtype=float)
                for c in [*MEAS_COLUMNS, "detector", "mjd", "image_idx", "cal", "flag_bits", "bin"]
            }
        )
        m["src_id"] = m.src_id.astype(object)
        m["max_corr_id"] = m.max_corr_id.astype(object)
    m["mask"] = (m.flag_bits.to_numpy().astype(np.int64) & MASK_FLAGS) != 0
    binned = bin_spectra(m, bins)
    tab = C.build(m, sources, binned, bins, source_flags(sources), _W["meta"])
    fb = m.flag_bits.to_numpy().astype(np.int64)
    stats = {
        "n_src": len(sources),
        "measured": int((tab.column("n_meas").to_numpy() > 0).sum()),
        "with_good": int((tab.column("n_good").to_numpy() > 0).sum()),
        "n_meas": len(m),
        "unmasked": int((~m["mask"]).sum()),
        "quality": int(((fb & QUALITY_FLAGS) > 0).sum()),
        "failed": int(((fb & FLAG_FAILED) > 0).sum()),
        "binned": len(binned),
    }
    return tab, stats


def _rss_mb():
    import resource
    import sys

    scale = 1 if sys.platform == "darwin" else 1024  # bytes on macOS, KiB on Linux
    own = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale / 1e6
    kids = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * scale / 1e6
    return own, kids


def collect(cfg, meas_dir: Path | None = None, suffix: str = "") -> dict:
    """Products from the per-image files in meas_dir (default <work>/meas), named
    <product><suffix>.parquet.
    """
    from . import spectra as S

    t0 = time.perf_counter()
    work = cfg.work
    md = Path(meas_dir) if meas_dir is not None else work / "meas"
    files = sorted(md.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No measurement files in {md}; run `sxforce phot`")
    _check_schema(files)
    fits = _read_all(md / "tile_fits", TILE_FIT_COLUMNS)
    fits["img_bad"] = fits.med_chi2 > cfg.img_chi2_max
    have = set(pq.read_schema(work / "model.parquet").names)
    model = pd.read_parquet(
        work / "model.parquet",
        columns=[c for c in C.SOURCE_COLUMNS + ["owned", "avoid_bits"] if c in have],
    )
    images = (
        fits.sort_values("image_id")
        .drop_duplicates("image_id")[["image_id", "obs_id", "mjd", "detector", "version"]]
        .reset_index(drop=True)
    )
    images.insert(0, "image_idx", np.arange(len(images), dtype=np.int32))
    fits = fits.merge(images[["image_id", "image_idx"]], on="image_id", how="left")
    fits_idx = fits.set_index(["image_id", "tile"])
    img_index = pd.Index(images.image_id)
    bins = make_bins(cfg.bins_per_detector)

    # 1. self-calibration from the calibrator stars' rows
    calib, floor, cal_note = None, None, "selfcal off"
    if cfg.selfcal:
        calib, info = _fit_calibration(cfg, files, fits, fits_idx, img_index, model)
        if calib is not None and cfg.error_floor:
            floor = info["floor"]
        (work / f"selfcal{suffix}.json").write_text(json.dumps(info, indent=1))
        cal_note = (
            f"selfcal: {info.get('status')}, {info.get('n_stars', 0)} stars / "
            f"{info.get('n_star_rows', 0)} rows; "
            + (
                f"zero-point rms {info['zp_rms']:.4f} over {info['n_images_zp']} images, error "
                f"floor {info['floor']:.4f}"
                if info.get("status") == "ok"
                else ""
            )
        )
    t_cal = time.perf_counter()

    fits.sort_values(["image_id", "tile"]).to_parquet(
        work / f"exposures{suffix}.parquet", index=False
    )
    images.to_parquet(work / f"images{suffix}.parquet", index=False)
    bins.to_parquet(work / f"bins{suffix}.parquet", index=False)

    sources = model[model.owned].reset_index(drop=True)
    meta = {
        "product": "sxforce per-source catalogue",
        "pass": suffix.strip("_") or "final",
        "release": cfg.spherex_release,
        "ls_release": cfg.ls_release,
        "info_frac_min": cfg.info_frac_min,
        "bins_per_detector": cfg.bins_per_detector,
        "mask": "True = do not use: FAILED, any of QUALITY_FLAGS, or LOW_INFO (info_frac < "
        "info_frac_min)",
        "flags": {k: v for k, v in vars(S).items() if k.startswith("FLAG_")},
        "quality_flags": QUALITY_FLAGS,
        "avoid_flags": AVOID_FLAGS,
        "mask_flags": MASK_FLAGS,
    }
    tmp = work / f".collect_tmp{suffix}"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    ctx = dict(
        cfg=cfg,
        tmp=tmp,
        fits=fits,
        fits_idx=fits_idx,
        images=img_index,
        model=model,
        calib=calib,
        floor=floor,
        bins=bins,
        sources=sources,
        meta=meta,
    )
    tiles = list(dict.fromkeys(sources.tile.astype(int).tolist()))  # model order (sorted by tile)
    jobs = list(enumerate(_batches(files, cfg.collect_batch_rows)))
    out_path = work / f"catalogue{suffix}.parquet"
    part = out_path.with_suffix(".parquet.tmp")
    tot = dict.fromkeys(
        ["n_src", "measured", "with_good", "n_meas", "unmasked", "quality", "failed", "binned"], 0
    )
    writer = pool = None
    nw = cfg.collect_workers or cfg.workers
    try:
        if nw <= 1:
            _init(ctx)
            rows_per_tile = [_shuffle_batch(j) for j in jobs]
            t_shuf = time.perf_counter()
            results = map(_tile, tiles)
        else:
            pool = ProcessPoolExecutor(nw, initializer=_init, initargs=(ctx,))
            rows_per_tile = list(pool.map(_shuffle_batch, jobs))
            t_shuf = time.perf_counter()
            results = pool.map(_tile, tiles)
        stray = set().union(*[set(c) for c in rows_per_tile]) - set(tiles)
        if stray:
            raise ValueError(f"measurements in tiles without owned sources: {sorted(stray)[:5]}")
        for tab, st in results:
            if writer is None:
                schema = tab.schema
                writer = pq.ParquetWriter(part, schema)
            writer.write_table(tab.cast(schema), row_group_size=5000)
            for k in tot:
                tot[k] += st[k]
    finally:
        if (
            pool is not None
        ):  # on an error (e.g. a worker killed for memory) do not wait for the rest
            pool.shutdown(wait=True, cancel_futures=True)
        if writer is not None:
            writer.close()
        shutil.rmtree(tmp, ignore_errors=True)
    part.replace(out_path)
    own, kids = _rss_mb()
    t1 = time.perf_counter()
    return {
        f"exposures{suffix}.parquet": f"{len(fits)} (image, tile) fits from {len(images)} images "
        f"({int(fits.img_bad.sum())} flagged img_bad)",
        f"catalogue{suffix}.parquet": f"{tot['n_src']} owned sources: {tot['measured']} "
        f"measured, {tot['with_good']} "
        f"with unmasked measurements; {tot['n_meas']} measurements, {tot['unmasked']} "
        f"unmasked ({tot['quality']} with quality flags, {tot['failed']} failed); "
        f"{len(bins)} bins, {tot['binned']} filled",
        "calibration": cal_note,
        "collect": f"{t1 - t0:.0f} s (calibration {t_cal - t0:.0f} s, shuffle "
        f"{t_shuf - t_cal:.0f} s, tiles "
        f"{t1 - t_shuf:.0f} s; {len(jobs)} batches, {len(tiles)} tiles); peak memory {own:.0f} MB "
        f"main, {kids:.0f} MB largest worker",
    }
