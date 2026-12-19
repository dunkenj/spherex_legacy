"""Glue test: synthetic cutout MEF + ePSF -> process_exposure -> measurements."""

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_area

from spherex_legacy.archive.cache import Cache
from spherex_legacy.config import Config
from spherex_legacy.footprint.tiling import TileGrid
from spherex_legacy.models.render import render_template
from spherex_legacy.pipeline import stages

PIX = 6.15
NPIX = 120


def _wcs():
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [150.0, 2.0]
    w.wcs.crpix = [NPIX / 2 + 0.5, NPIX / 2 + 0.5]
    w.wcs.cdelt = [-PIX / 3600, PIX / 3600]
    return w


def make_exposure(psf, os_, seed=3, nb_sep_pix=3.0):
    """Synthetic cutout MEF (HDUList), its WCS and the true sources {id: (ra, dec, flux)}."""
    rng = np.random.default_rng(seed)
    w = _wcs()
    cd = w.pixel_scale_matrix * 3600
    # sources: 3 targets, one close neighbour (non-target)
    true = {
        "t1": (150.01, 2.01, 200.0),
        "t2": (149.99, 1.995, 100.0),
        "t3": (150.003, 1.985, 60.0),
        "nb": (150.01 + nb_sep_pix * PIX / 3600 / np.cos(np.deg2rad(2)), 2.01, 150.0),
    }  # 3 pix: genuinely blended
    sigma = 2.0  # uJy / pixel
    img = np.zeros((NPIX, NPIX))
    for ra, dec, f in true.values():
        x, y = w.all_world2pix(ra, dec, 0)
        t = render_template(psf, os_, float(x), float(y), [(0, 0, 0, 0, 1.0)], cd, hs=7)
        img[t.iy0 : t.iy0 + 15, t.ix0 : t.ix0 + 15] += f * t.stamp
    img += rng.normal(0, sigma, img.shape) + 1.0
    to_ujy = 1e12 * np.deg2rad(1.0) ** 2 * proj_plane_pixel_area(w)
    zodi = np.full_like(img, 1.0 / to_ujy)  # background supplied via ZODI model
    img_mjy = img / to_ujy
    var = np.full_like(img, (sigma / to_ujy) ** 2)

    # ePSF table: 441 zones on a grid over the image, all with the same Gaussian
    zx, zy = np.meshgrid(np.linspace(5, NPIX - 5, 21), np.linspace(5, NPIX - 5, 21))
    n = 441
    epsf = fits.BinTableHDU.from_columns(
        [
            fits.Column("XCENTER", "D", array=zx.ravel()),
            fits.Column("YCENTER", "D", array=zy.ravel()),
            fits.Column("CWAVE", "D", array=1.1 + 0.0004 * (zy.ravel() + 1)),
            fits.Column("CBAND", "D", array=np.full(n, 0.03)),
            fits.Column("EPSF", "1089D", dim="(33,33)", array=np.tile(psf.ravel(), (n, 1))),
        ],
        name="EPSF",
    )
    epsf.header["OVSMPX"] = 5
    cp = np.linspace(1, NPIX, 11)
    vals = np.zeros((11, 11, 2))
    vals[..., 0] = (1.1 + 0.0004 * cp)[:, None]  # VALUES[iy, ix, 0]: depends on y only
    vals[..., 1] = 0.03
    wavehdu = fits.BinTableHDU.from_columns(
        [
            fits.Column("X", "11D", array=cp[None]),
            fits.Column("Y", "11D", array=cp[None]),
            fits.Column("VALUES", "242D", dim="(2,11,11)", array=vals.reshape(1, -1)),
        ],
        name="WCS-WAVE",
    )
    hdr = w.to_header()
    hdr["CRPIX1A"], hdr["CRPIX2A"] = 1.0, 1.0
    prim = fits.PrimaryHDU()
    prim.header["VERSION"] = "7.0.5"
    hl = fits.HDUList(
        [
            prim,
            fits.ImageHDU(img_mjy.astype("f4"), hdr, name="IMAGE"),
            fits.ImageHDU(np.zeros(img.shape, "i4"), name="FLAGS"),
            fits.ImageHDU(var.astype("f4"), name="VARIANCE"),
            fits.ImageHDU(zodi.astype("f4"), name="ZODI"),
            epsf,
            wavehdu,
        ]
    )
    return hl, w, true


def write_model(cfg, true):
    """model.parquet / tiles.parquet for the synthetic sources ('nb' is a margin source)."""
    rows = []
    for src, (ra, dec, _f) in true.items():
        z = dict(
            src_id=src,
            ra=ra,
            dec=dec,
            pmra=0.0,
            pmdec=0.0,
            parallax=np.nan,
            ref_epoch=2016.0,
            is_gaia=False,
            owned=src != "nb",
            maskbits=0,
            c1_n=0.0,
            c1_r=0.0,
            c1_e1=0.0,
            c1_e2=0.0,
            c1_w=1.0,
            c2_n=0.0,
            c2_r=0.0,
            c2_e1=0.0,
            c2_e2=0.0,
            c2_w=0.0,
        )
        rows.append(z)
    model = pd.DataFrame(rows)
    grid = TileGrid(cfg.tile_nside)
    model["tile"] = grid.tile_of(model.ra.values, model.dec.values)
    for c in ["flux_g", "flux_r", "flux_z", "flux_w1", "flux_w2", "flux_w3", "flux_w4"]:
        model[c] = np.nan
    ids = np.unique(model[model.owned].tile)
    cra, cdec = grid.centers(ids)
    tiles = pd.DataFrame(
        {"tile": ids, "ra": cra, "dec": cdec, "radius_deg": grid.radius_deg(ids), "n_owned": 1}
    )
    model.to_parquet(cfg.work / "model.parquet")
    tiles.to_parquet(cfg.work / "tiles.parquet")


def test_process_exposure_recovers_fluxes(tmp_path, gauss_psf):
    psf, os_ = gauss_psf
    hl, w, true = make_exposure(psf, os_)
    cfg = Config(
        workdir=str(tmp_path), tile_nside=512, workers=1, prior_mode="none", psf_mode="pipeline"
    )
    cache = Cache(cfg.work, cfg.spherex_release)
    hl.writeto(cache.cutout_path("exp1_D2"), overwrite=True)
    cache.record("exp1_D2", "cutout", cache.cutout_path("exp1_D2"))

    write_model(cfg, true)

    stages._init_worker(cfg)
    npairs = stages.process_exposure(
        {"image_id": "exp1_D2", "obs_id": "exp1", "mjd": 60800.0, "detector": 2}
    )
    assert npairs >= 1
    meas = pd.read_parquet(cfg.work / "meas" / "exp1_D2.parquet")
    fits_ = pd.read_parquet(cfg.work / "meas" / "tile_fits" / "exp1_D2.parquet")
    assert set(meas.src_id) == {
        "t1",
        "t2",
        "t3",
    }  # owned only: the margin source "nb" is not reported
    assert len(fits_) == npairs
    fr = fits_.iloc[0]
    assert (
        fr.version == "7.0.5"
        and fr.image_id == "exp1_D2"
        and fr.obs_id == "exp1"
        and fr.detector == 2
    )
    assert fr.wave_src == "wave_table" and fr.solver in ("cholmod", "superlu")
    for _, r in meas.iterrows():
        f = true[r.src_id][2]
        assert abs(r.flux_ujy - f) < 4 * r.err_ujy + 0.02 * f, (r.src_id, r.flux_ujy, f, r.err_ujy)
        assert r.image_id == "exp1_D2" and r.info_frac == 1.0  # prior_mode none: data only
        ra, dec, _ = true[r.src_id]
        _, yy = w.all_world2pix(ra, dec, 0)
        assert (
            abs(r.wave_um - (1.1 + 0.0004 * (yy + 1))) < 1e-5 and abs(r.bw_um - 0.03) < 1e-6
        )  # float32
    # t1 has a close neighbour -> more blended / larger error than the isolated t3 at lower flux
    assert (
        meas.set_index("src_id").loc["t1", "blend_frac"]
        > meas.set_index("src_id").loc["t3", "blend_frac"]
    )

    # the same exposure with the wave table disabled falls back to the (coarser) zone wavelength
    cfg2 = Config(**{**cfg.__dict__, "wavelength_source": "zone"})
    cfg2.workdir = cfg.workdir
    (cfg.work / "meas" / "exp1_D2.parquet").unlink()
    stages._init_worker(cfg2)
    stages.process_exposure(
        {"image_id": "exp1_D2", "obs_id": "exp1", "mjd": 60800.0, "detector": 2}
    )
    m2 = pd.read_parquet(cfg.work / "meas" / "tile_fits" / "exp1_D2.parquet")
    assert set(m2.wave_src) == {"zone"}

    # collect: per-source catalogue, flags and binned spectra
    from spherex_legacy.products import catalogue as C
    from spherex_legacy.products.spectra import collect

    out = collect(cfg2)
    assert set(out) == {"exposures.parquet", "catalogue.parquet", "calibration", "collect"}
    cat = pd.read_parquet(cfg.work / "catalogue.parquet")
    assert (
        sorted(cat.src_id) == ["t1", "t2", "t3"]
        and (cat.n_meas == 1).all()
        and (cat.n_good == 1).all()
    )
    assert all(
        len(cat[c].iloc[0]) == 1 for c in ("flux_ujy", "err_ujy", "mask", "image_idx", "bin")
    )
    assert all(len(cat[c].iloc[0]) == 102 for c in ("bin_flux_ujy", "bin_mask"))
    long = C.explode(cfg.work / "catalogue.parquet")
    assert (
        len(long) == 3
        and not long["mask"].any()
        and (long.image_idx == 0).all()
        and (long.detector == 2).all()
    )
    b = C.binned(cfg.work / "catalogue.parquet")
    assert set(b.src_id) == {"t1", "t2", "t3"} and (b.n == 1).all()
    assert (b.bin >= 17).all() and (b.bin < 34).all()  # detector 2's bins
    assert len(pd.read_parquet(cfg.work / "exposures.parquet")) == npairs
    assert list(pd.read_parquet(cfg.work / "images.parquet").image_id) == ["exp1_D2"]
    assert C.metadata(cfg.work / "catalogue.parquet")["bins_per_detector"] == 17
