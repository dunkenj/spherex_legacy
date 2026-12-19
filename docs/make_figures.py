"""Make the illustrative figures of the user manual from a finished run.

    python docs/make_figures.py -c <run config.yaml> --image-cache <cache root> [--out DIR]

The run directory (the config's workdir) supplies the model catalogue, tiles, PSF corrections,
Gaia star cache, avoidance zones and catalogue; --image-cache is an sxforce cache root
(<work>/cache of a staged run, or the mirror of a streaming run) that still holds the images.
Writes psf_refinement.pdf, templates.pdf, region_fit.pdf and spectrum.pdf to --out
(default docs/manual/figures). The region fit is recomputed with the package's own functions,
exactly as `phot` does it (pass 1: LS-SED prior).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.sparse as sp  # noqa: E402
from matplotlib.colors import AsinhNorm, PowerNorm, TwoSlopeNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from spherex_legacy.archive.cache import Cache, safe_name  # noqa: E402
from spherex_legacy.catalog import avoid  # noqa: E402
from spherex_legacy.catalog.epoch import propagate  # noqa: E402
from spherex_legacy.config import Config  # noqa: E402
from spherex_legacy.footprint.tiling import TileGrid  # noqa: E402
from spherex_legacy.models import render  # noqa: E402
from spherex_legacy.models.render import PsfCorrection, render_template  # noqa: E402
from spherex_legacy.models.seds import ls_sed_prior  # noqa: E402
from spherex_legacy.phot import linear_backend as LB  # noqa: E402
from spherex_legacy.pipeline import stages  # noqa: E402
from spherex_legacy.products.channels import make_bins  # noqa: E402
from spherex_legacy.products.spectra import QUALITY_FLAGS  # noqa: E402
from spherex_legacy.psf import gaia_psf, qa  # noqa: E402

# Categorical colours: the first three slots of the reference palette (they pass every pairwise
# colour-vision check); categories are also told apart by marker shape.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#d0d0d0"
IMG_CMAP = "Greys"  # sequential: one hue, light -> dark
RES_CMAP = plt.get_cmap("RdBu_r").copy()  # diverging: two hues, neutral midpoint
RES_CMAP.set_bad("#bdbdbd")  # masked pixels
TEXTW = 6.4  # manual text width, inches

plt.rcParams.update(
    {
        "font.size": 8,
        "axes.titlesize": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.edgecolor": INK2,
        "axes.linewidth": 0.6,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.labelcolor": INK,
        "text.color": INK,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
    }
)


# ------------------------------------------------------------------------------------- set-up
class Run:
    """The run's configuration, image cache and per-image metadata."""

    def __init__(self, config: str, image_cache: str):
        self.cfg = Config.from_yaml(config)
        self.work = self.cfg.work
        self.src = Cache.__new__(Cache)  # read-only view of the image cache
        self.src.root, self.src.release = Path(image_cache), self.cfg.spherex_release
        plan = pd.read_parquet(self.work / "fetch_plan.parquet")
        have = plan.image_id.map(lambda i: self.src.cutout_path(i).exists())
        self.plan = plan[have].reset_index(drop=True)
        recs = []
        for f in sorted((self.work / "psf_corr").glob("*.json")):
            recs.append(json.loads(f.read_text()))
        self.psf = pd.DataFrame(recs).set_index("image_id")
        self.grid = TileGrid(self.cfg.tile_nside, self.cfg.tile_ra_offset_deg)
        self.model_all = pd.read_parquet(self.work / "model.parquet")
        f = self.work / "avoid_stars.parquet"
        self.mask_stars = (
            pd.read_parquet(f) if self.cfg.avoid_mask_star_gmax > 0 and f.exists() else None
        )

    def record(self, image_id: str) -> dict:
        """Fetch-plan row of an image as a dict."""
        return self.plan.set_index("image_id").loc[image_id].to_dict() | {"image_id": image_id}

    def exposure(self, image_id: str, mask: bool = True):
        """The image (with the bright-star pixel mask applied, as in phot)."""
        exp = stages._load_exposure(self.cfg, self.src, self.record(image_id))
        if mask and self.mask_stars is not None:
            avoid.mask_pixels(exp, self.mask_stars, self.cfg)
        return exp

    def corr(self, image_id: str) -> PsfCorrection:
        """The PSF correction used by phot for an image."""
        j = self.psf.loc[image_id].to_dict() if image_id in self.psf.index else None
        return stages._corr_from_json(self.cfg, j)[0]

    def pick_image(self, detector: int, wave: float | None = None) -> str:
        """A well-fitted image of a detector: most PSF stars, nearest to wave if given."""
        p = self.psf[(self.psf.detector == detector) & (self.psf.psf_status == "fit")]
        p = p[p.index.isin(self.plan.image_id)]
        if wave is not None:
            p = p.assign(d=(p.wave_um - wave).abs()).sort_values("d").head(15)
        return str(p.sort_values("n_stars", ascending=False).index[0])


def _arcsec_extent(n_pix, pix_arcsec):
    h = n_pix * pix_arcsec / 2
    return [-h, h, -h, h]


def _label(ax, text):
    ax.text(
        0.03,
        0.97,
        text,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=7,
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85),
    )


def _noticks(ax):
    ax.set_xticks([])
    ax.set_yticks([])


# ----------------------------------------------------------------------------- A: PSF refinement
def fig_psf(run: Run, out: Path, image_id: str):
    """Stacked Gaia stars, residuals with pipeline and refined ePSF, and the fitted scales."""
    cfg = run.cfg
    exp = run.exposure(image_id, mask=False)
    stars = stages._psf_stars(cfg, Cache(cfg.work, cfg.spherex_release))
    ss = gaia_psf.choose_stars(exp, stars, cfg)
    corr = run.corr(image_id)
    fit0 = gaia_psf.fit_star_stamps(exp, ss, PsfCorrection(), cfg)
    fit1 = gaia_psf.fit_star_stamps(exp, ss, corr, cfg)
    good = np.isfinite(fit0["chi2"]) & np.isfinite(fit1["chi2"]) & (fit0["snr"] > 20)
    data, res0, (_, r0, rr) = qa._stacks(fit0, good)
    _, res1, (_, r1, _) = qa._stacks(fit1, good)
    peak = data.max()
    j = run.psf.loc[image_id]
    pix = exp.pix_arcsec
    hs = cfg.psf_stamp_halfsize_pix
    ext = _arcsec_extent(2 * hs + 1, pix)

    fig = plt.figure(figsize=(TEXTW, 4.4))
    gs = fig.add_gridspec(
        2,
        6,
        height_ratios=[1, 1.0],
        width_ratios=[1, 1, 1, 0.07, 0.42, 1.2],
        hspace=0.55,
        wspace=0.12,
        left=0.08,
        right=0.98,
        top=0.9,
        bottom=0.17,
    )
    zoom = 3.5 * pix  # show the central 7 x 7 pixels
    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(
        data / peak,
        cmap=IMG_CMAP,
        origin="lower",
        extent=ext,
        interpolation="nearest",
        norm=AsinhNorm(linear_width=0.02, vmin=-0.01, vmax=1),
    )
    ax.set_title(f"stacked stars ({int(good.sum())})")
    ax.set_ylabel("arcsec")
    lim = np.nanmax(np.abs(np.r_[res0.ravel(), res1.ravel()])) / peak * 100
    imgs = [ax]
    for k, (res, title, chi) in enumerate(
        (
            (res0, "residual: pipeline ePSF", j.chi2_before),
            (res1, "residual: refined", j.chi2_after),
        )
    ):
        ax = fig.add_subplot(gs[0, 1 + k])
        im = ax.imshow(
            res / peak * 100,
            cmap=RES_CMAP,
            origin="lower",
            extent=ext,
            interpolation="nearest",
            vmin=-lim,
            vmax=lim,
        )
        ax.set_title(title)
        ax.text(
            0.5,
            0.03,
            rf"median $\chi^2_\nu$ = {chi:.2f}",
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=7,
        )
        ax.set_yticklabels([])
        imgs.append(ax)
    for ax in imgs:
        ax.set_xlim(-zoom, zoom)
        ax.set_ylim(-zoom, zoom)
        ax.set_xlabel("arcsec")
    cb = fig.colorbar(im, cax=fig.add_subplot(gs[0, 3]))
    cb.ax.set_title("% of\npeak", fontsize=7)
    ax = fig.add_subplot(gs[0, 5])
    edges = np.arange(0, hs * np.sqrt(2) + 1, 1.0)
    rc = 0.5 * (edges[1:] + edges[:-1]) * pix
    for r_, col, mk, lab in ((r0, ORANGE, "o", "pipeline ePSF"), (r1, BLUE, "s", "refined")):
        m, e = qa._radial(r_, rr, peak, edges)
        ax.errorbar(rc, m, e, color=col, marker=mk, ms=3, lw=1, capsize=0, label=lab)
    ax.axhline(0, color=GRID, lw=0.8, zorder=0)
    ax.set_xlabel("radius (arcsec)")
    ax.set_ylabel("% of peak")
    ax.set_title("azimuthal mean")
    ax.legend(frameon=False, loc="upper right")
    fig.text(
        0.08,
        0.965,
        f"(a) one D{int(j.detector)} image (detector median {j.wave_um:.2f} µm): fitted width "
        f"scale {corr.scale:.3f}, shift ({corr.dx:+.2f}, {corr.dy:+.2f}) px",
        fontsize=8,
        ha="left",
    )

    # (b) all images: fitted width scale per detector (jittered strip)
    ax = fig.add_subplot(gs[1, :])
    p = run.psf
    det = p.detector.to_numpy(float)
    jit = np.random.default_rng(1).uniform(-0.28, 0.28, len(p))
    xx = det + jit
    retried = p.get("retried", pd.Series(False, index=p.index)).fillna(False).astype(bool)
    fill = (p.psf_status == "band_average").to_numpy()
    retried = retried.to_numpy() & ~fill
    plain = ~retried & ~fill
    ax.scatter(
        xx[plain],
        p.scale[plain],
        s=6,
        color=BLUE,
        marker="o",
        lw=0,
        label=f"fitted ({plain.sum()})",
    )
    ax.scatter(
        xx[retried],
        p.scale[retried],
        s=24,
        facecolor="none",
        edgecolor=ORANGE,
        marker="D",
        lw=0.9,
        label=f"fit retried ({retried.sum()})",
    )
    ax.scatter(
        xx[fill],
        p.scale[fill],
        s=22,
        color=AQUA,
        marker="^",
        lw=0,
        label=f"too few stars: detector average ({fill.sum()})",
    )
    sel = p.index.get_loc(image_id)
    ax.scatter(
        [xx[sel]],
        [corr.scale],
        s=90,
        facecolor="none",
        edgecolor=INK,
        lw=1.0,
        label="image in (a)",
    )
    bins = make_bins()
    labels = []
    for d in range(1, 7):
        b = bins[bins.detector == d]
        labels.append(f"D{d}\n{b.lo.min():.2f}–{b.hi.max():.2f} µm")
    ax.set_xticks(range(1, 7), labels)
    ax.axhline(1, color=GRID, lw=0.8, zorder=0)
    ax.text(6.45, 0.995, "pipeline ePSF (s = 1)", ha="right", va="top", fontsize=7, color=INK2)
    ax.set_xlim(0.5, 6.5)
    ax.set_ylabel("PSF width scale $s$")
    ax.set_title("(b) all images", loc="left")
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.3))
    fig.savefig(out / "psf_refinement.pdf")
    plt.close(fig)


# ----------------------------------------------------------------------------- B: templates
def _intrinsic(comps, xs, ys, ix0, iy0, N, os, cd, point_r):
    """Unconvolved profile on the fine grid (flux per fine cell); point parts in one cell."""
    xf, yf = render._fine_axes(ix0, iy0, N, os)
    fine = np.zeros((N * os, N * os))
    cell_area = abs(np.linalg.det(cd)) / os**2
    for n, r, e1, e2, w in comps:
        if w <= 0:
            continue
        if n <= 0 or r < point_r:
            fine[int(np.argmin(np.abs(yf - ys))), int(np.argmin(np.abs(xf - xs)))] += w
        else:
            fine += w * render._fine_profile(xf, yf, xs, ys, cd, (n, r, e1, e2), cell_area, False)
    return fine


def _pick_sources(run: Run, exp) -> list[tuple[str, pd.Series]]:
    """One owned example per LS type, plus the largest galaxy on the image."""
    m = run.model_all
    x, y = exp.world_to_pix(m.ra.values, m.dec.values)
    h, w = exp.shape
    on = (x > 25) & (x < w - 25) & (y > 25) & (y < h - 25) & m.owned.to_numpy()
    m = m[on & (m.avoid_bits.to_numpy() == 0)]
    out = []
    psf = m[(m.ls_type == "PSF") & m.flux_z.between(20, 200)]
    out.append(("PSF (point source)", psf.iloc[0]))
    for t, lab, rr in (
        ("REX", "REX (round exponential)", (0.8, 1.5)),
        ("EXP", "EXP (exponential)", (2.5, 4.0)),
        ("DEV", "DEV (de Vaucouleurs)", (2.0, 3.5)),
    ):
        c = m[
            (m.ls_type == t)
            & m.c1_r.between(*rr)
            & (np.hypot(m.c1_e1, m.c1_e2) >= 0.25 * (t != "REX"))
        ]
        out.append((lab, c.sort_values("flux_z", ascending=False).iloc[0]))
    comp = m[m.ls_type == "COMP"]
    if len(comp):
        out.append(("COMP (exp + dev)", comp.sort_values("flux_z", ascending=False).iloc[0]))
    big = m[m.ls_type.isin(["EXP", "DEV"])].sort_values("c1_r", ascending=False).iloc[0]
    out.append((f"large galaxy ({big.ls_type})", big))
    return out


def fig_templates(run: Run, out: Path, image_id: str):
    """ePSF, then the intrinsic profile and pixelised template of each LS morphology."""
    cfg = run.cfg
    exp = run.exposure(image_id, mask=False)
    corr = run.corr(image_id)
    os = exp.epsf.ovsmp
    pix = exp.pix_arcsec
    srcs = _pick_sources(run, exp)
    n = len(srcs)
    fig, axes = plt.subplots(2, n + 1, figsize=(TEXTW, 2.4))
    fig.subplots_adjust(left=0.035, right=0.995, top=0.76, bottom=0.02, hspace=0.05, wspace=0.06)
    zone_k = None
    for k, (lab, s) in enumerate(srcs):
        xs, ys = (float(v) for v in exp.world_to_pix(s.ra, s.dec))
        zone = int(exp.zones_for(np.array([xs]), np.array([ys]))[0])
        kern = exp.epsf.kernel(zone)
        zone_k = zone_k or kern
        comps = stages._components(s)
        t = render_template(
            kern,
            os,
            xs,
            ys,
            comps,
            exp.cd_arcsec,
            cfg.stamp_halfsize_pix,
            cfg.point_like_r_arcsec,
            corr,
            cfg.ls_shape_flip_sign,
        )
        N = t.stamp.shape[0]
        fine = _intrinsic(
            comps, xs, ys, t.ix0, t.iy0, N, os, exp.cd_arcsec, cfg.point_like_r_arcsec
        )
        ext = [
            (t.ix0 - 0.5 - xs) * pix,
            (t.ix0 + N - 0.5 - xs) * pix,
            (t.iy0 - 0.5 - ys) * pix,
            (t.iy0 + N - 0.5 - ys) * pix,
        ]
        half = 21.0 if k < n - 1 else 75.0
        for r, img in enumerate((fine, t.stamp)):
            ax = axes[r, k + 1]
            if s.ls_type == "PSF" and r == 0:
                ax.plot([0], [0], marker="+", ms=7, color=INK, mew=1)
            else:
                ax.imshow(
                    img / img.max(),
                    cmap=IMG_CMAP,
                    origin="lower",
                    extent=ext,
                    interpolation="nearest",
                    norm=AsinhNorm(linear_width=0.003, vmin=0, vmax=1)
                    if r == 0
                    else PowerNorm(0.5, vmin=0, vmax=1),
                )
            ax.set_xlim(-half, half)
            ax.set_ylim(-half, half)
            ax.set_aspect("equal")
            _noticks(ax)
        bar = 10.0 if k < n - 1 else 30.0
        axes[1, k + 1].plot(
            [-0.85 * half, -0.85 * half + bar], [-0.85 * half] * 2, color=ORANGE, lw=1.5
        )
        axes[1, k + 1].text(
            -0.85 * half + bar / 2,
            -0.78 * half,
            f"{bar:.0f}$''$",
            color=ORANGE,
            ha="center",
            va="bottom",
            fontsize=6,
        )
        axes[1, k + 1].text(
            0.96,
            0.96,
            f"{t.stamp.sum():.3f}",
            transform=axes[1, k + 1].transAxes,
            ha="right",
            va="top",
            fontsize=6,
            color=INK2,
        )
        e = np.hypot(s.c1_e1, s.c1_e2)
        sub = (
            "" if s.ls_type == "PSF" else f"\n$r_e$ {s.c1_r:.1f}$''$, $q$ {(1 - e) / (1 + e):.2f}"
        )
        if s.ls_type == "COMP":
            sub = f"\n$r_e$ {s.c1_r:.1f}$''$ + {s.c2_r:.1f}$''$"
        axes[0, k + 1].set_title(lab.replace(" (", "\n(") + sub, fontsize=7)
    ker = zone_k.centred(corr, os)
    kh = ker.shape[0] / os / 2 * pix
    ax = axes[0, 0]
    ax.imshow(
        ker / ker.max(),
        cmap=IMG_CMAP,
        origin="lower",
        extent=[-kh, kh, -kh, kh],
        norm=AsinhNorm(linear_width=0.02, vmin=0, vmax=1),
    )
    ax.set_xlim(-21, 21)
    ax.set_ylim(-21, 21)
    ax.set_title("refined ePSF\n(oversampled)", fontsize=7)
    _noticks(ax)
    axes[1, 0].axis("off")
    axes[1, 0].text(
        0.5,
        0.5,
        "convolve,\nbin to\n6.15$''$ pixels\n$\\downarrow$\ntemplate\n(sum on stamp)",
        ha="center",
        va="center",
        fontsize=7,
        transform=axes[1, 0].transAxes,
    )
    axes[0, 1].set_ylabel("intrinsic", fontsize=7)
    axes[1, 1].set_ylabel("template", fontsize=7)
    fig.savefig(out / "templates.pdf")
    plt.close(fig)


# ----------------------------------------------------------------------------- C: region fit
def fit_tile(run: Run, exp, image_id: str, tile_id: int):
    """Re-run one (image, tile) fit as phot does; return the ROI arrays and the model pieces."""
    cfg = run.cfg
    corr = run.corr(image_id)
    sub = stages._image_model(cfg, run.grid, exp)
    ra, dec = propagate(sub.ra, sub.dec, sub.pmra, sub.pmdec, sub.ref_epoch, exp.mjd)
    x, y = (np.asarray(v, float) for v in exp.world_to_pix(ra, dec))
    h, w = exp.shape
    hs = cfg.stamp_halfsize_pix
    marg = int(np.ceil(cfg.margin_arcsec / exp.pix_arcsec))
    zones = exp.zones_for(np.clip(x, 0, w - 1), np.clip(y, 0, h - 1))
    cx, cy = run.grid.corners([tile_id])
    px, py = exp.world_to_pix(cx[0], cy[0])
    roi = (
        int(np.floor(px.min())) - marg,
        int(np.ceil(px.max())) + marg + 1,
        int(np.floor(py.min())) - marg,
        int(np.ceil(py.max())) + marg + 1,
    )
    sel = np.flatnonzero(
        (x > roi[0] - hs) & (x < roi[1] + hs) & (y > roi[2] - hs) & (y < roi[3] + hs)
    )
    comp = sub[stages._COMP_COLS].to_numpy(float)
    tpl = [
        render_template(
            exp.epsf.kernel(zones[i]),
            exp.epsf.ovsmp,
            x[i],
            y[i],
            [tuple(comp[i][:5]), tuple(comp[i][5:])],
            exp.cd_arcsec,
            hs,
            cfg.point_like_r_arcsec,
            corr,
            cfg.ls_shape_flip_sign,
        )
        for i in sel
    ]
    x0, x1, y0, y1 = max(roi[0], 0), min(roi[1], w), max(roi[2], 0), min(roi[3], h)
    good = exp.ivar[y0:y1, x0:x1] > 0
    noise = float(np.median(1 / np.sqrt(exp.ivar[y0:y1, x0:x1][good])))
    zc = exp.zones_for(
        np.array([np.clip((x0 + x1) / 2, 0, w - 1)]), np.array([np.clip((y0 + y1) / 2, 0, h - 1)])
    )[0]
    mu, ivp = ls_sed_prior(
        sub.iloc[sel], float(exp.epsf.cwave[zc]), cfg.prior_floor_nsigma * noise, cfg.prior_scale
    )
    owned = sub.owned.to_numpy()
    bg_origin = tuple(float(v) for v in exp.parent_pixels(0.0, 0.0))
    res = LB.fit_linear(
        exp.flux,
        exp.ivar,
        tpl,
        (x0, x1, y0, y1),
        mu,
        ivp,
        np.arange(len(sel)),
        cfg.nonneg,
        cfg.fit_background,
        solver=cfg.solver,
        unbounded=np.flatnonzero(owned[sel]),
        bg_mesh=cfg.bg_mesh_pix,
        bg_origin=bg_origin,
    )
    W, H = x1 - x0, y1 - y0
    src_img = np.zeros((H, W))
    for f, t in zip(res.flux, tpl, strict=True):
        N = t.stamp.shape[0]
        ax0, ax1 = max(t.ix0, x0), min(t.ix0 + N, x1)
        ay0, ay1 = max(t.iy0, y0), min(t.iy0 + N, y1)
        if ax1 > ax0 and ay1 > ay0:
            src_img[ay0 - y0 : ay1 - y0, ax0 - x0 : ax1 - x0] += (
                f * t.stamp[ay0 - t.iy0 : ay1 - t.iy0, ax0 - t.ix0 : ax1 - t.ix0]
            )
    # background: the joint solution's mesh coefficients solve the bg block given the fluxes
    d = exp.flux[y0:y1, x0:x1].ravel()
    iv = exp.ivar[y0:y1, x0:x1].ravel()
    B, nodes = LB._bg_mesh_basis(x0, x1, y0, y1, float(cfg.bg_mesh_pix), bg_origin)
    BtW = B.T @ sp.diags(iv)
    Nb = (BtW @ B).tocsr()
    dn = Nb.diagonal()
    lam = LB.BG_SMOOTH * float(np.median(dn[dn > 0]))
    Nb = Nb + lam * LB._mesh_laplacian(nodes)
    Nb = Nb + sp.diags((Nb.diagonal() <= 0).astype(float))
    b = sp.linalg.spsolve(Nb.tocsc(), BtW @ (d - src_img.ravel()))
    bg_img = (B @ b).reshape(H, W)
    check = np.nan
    mf = run.work / "meas" / f"{safe_name(image_id)}.parquet"
    if mf.exists():  # compare with the pipeline's own pass-1 measurements of this tile
        m = pd.read_parquet(mf, columns=["src_id", "tile", "flux_ujy", "err_ujy"])
        m = m[m.tile == tile_id].set_index("src_id")
        ids = sub.src_id.to_numpy()[sel]
        both = np.isin(ids, m.index)
        dz = (res.flux[both] - m.flux_ujy.reindex(ids[both]).to_numpy()) / m.err_ujy.reindex(
            ids[both]
        ).to_numpy()
        check = float(np.nanmax(np.abs(dz))) if both.any() else np.nan
    return dict(
        flux_check=check,
        data=exp.flux[y0:y1, x0:x1],
        ivar=exp.ivar[y0:y1, x0:x1],
        src=src_img,
        bg=bg_img,
        box=(x0, x1, y0, y1),
        x=x[sel],
        y=y[sel],
        owned=owned[sel],
        sub=sub.iloc[sel],
        noise=noise,
        tile_roi=roi,
        wave=float(exp.epsf.cwave[zc]),
    )


def _covering(run: Run, detector: int, ra: float, dec: float, half_deg: float) -> list[str]:
    """Images of a detector whose cutout box holds a box of half-size half_deg around (ra, dec),
    nearest the cutout centre first (judged from the fetch plan's cutout geometry)."""
    p = run.plan[
        (run.plan.detector == detector)
        & run.plan.image_id.isin(run.psf.index[run.psf.psf_status == "fit"])
    ]
    cosd = np.cos(np.deg2rad(dec))
    dx, dy = np.abs(p.ra_c - ra) * cosd, np.abs(p.dec_c - dec)
    ok = (dx < p.size_deg / 2 - half_deg) & (dy < p.size_deg / 2 - half_deg)
    return p[ok].assign(d=np.hypot(dx, dy)[ok]).sort_values("d").image_id.tolist()


def _region_target(run: Run, half: int):
    """A bright, unflagged owned galaxy that D1, D3 and D6 images all cover well, and an image of
    each detector."""
    m = run.model_all
    c = m[m.owned & (m.avoid_bits == 0) & m.ls_type.isin(["EXP", "DEV"]) & (m.c1_r > 2.0)]
    pad = (half + 40) * 6.15 / 3600
    for _, s in c.sort_values("flux_z", ascending=False).head(60).iterrows():
        imgs = {d: _covering(run, d, s.ra, s.dec, pad) for d in (1, 3, 6)}
        if all(imgs.values()):
            return s, {d: v[0] for d, v in imgs.items()}
    raise RuntimeError("no galaxy covered by D1, D3 and D6 images")


def fig_region(run: Run, out: Path, half: int = 20):
    """Data with source positions, model, background mesh and residuals at three wavelengths."""
    tgt, imgs = _region_target(run, half)
    rows = []
    for det, iid in imgs.items():
        e = run.exposure(iid)
        r = fit_tile(run, e, iid, int(tgt.tile))
        xc, yc = (float(v) for v in e.world_to_pix(tgt.ra, tgt.dec))
        x0, _, y0, _ = r["box"]
        H, W = r["data"].shape
        n = 2 * half + 1  # window inside the fit region, as close to centred as it allows
        i0 = int(np.clip(round(xc) - half - x0, 0, W - n))
        j0 = int(np.clip(round(yc) - half - y0, 0, H - n))
        cut = (slice(j0, j0 + n), slice(i0, i0 + n))
        rows.append((det, r, cut, i0 + x0, j0 + y0, e.pix_arcsec))

    nr = len(rows)
    fig, axes = plt.subplots(nr, 4, figsize=(TEXTW, 1.5 * nr + 0.55))
    fig.subplots_adjust(
        left=0.085,
        right=0.885,
        top=1 - 0.3 / (1.5 * nr + 0.55),
        bottom=0.28 / (1.5 * nr + 0.55),
        wspace=0.04,
        hspace=0.04,
    )
    n = 2 * half + 1
    ext = [-0.5, n - 0.5, -0.5, n - 0.5]
    for k, (det, r, cut, gx0, gy0, _pix) in enumerate(rows):
        data, model = r["data"][cut], (r["src"] + r["bg"])[cut]
        bg, iv = r["bg"][cut], r["ivar"][cut]
        sig = np.where(iv > 0, (data - model) * np.sqrt(iv), np.nan)
        norm = AsinhNorm(
            linear_width=2 * r["noise"],
            vmin=np.median(bg) - 3 * r["noise"],
            vmax=np.nanpercentile(model, 99.8),
        )
        a = axes[k]
        a[0].imshow(
            np.where(iv > 0, data, np.nan),
            cmap=IMG_CMAP,
            origin="lower",
            norm=norm,
            extent=ext,
            interpolation="nearest",
        )
        xs, ys = r["x"] - gx0, r["y"] - gy0
        inside = (xs > 0) & (xs < n - 1) & (ys > 0) & (ys < n - 1)
        o, mg = inside & r["owned"], inside & ~r["owned"]
        a[0].scatter(xs[o], ys[o], s=1.2, color=BLUE, lw=0)
        a[0].scatter(xs[mg], ys[mg], s=5, color=ORANGE, marker="x", lw=0.5)
        a[1].imshow(
            model, cmap=IMG_CMAP, origin="lower", norm=norm, extent=ext, interpolation="nearest"
        )
        a[2].imshow(bg, cmap=IMG_CMAP, origin="lower", extent=ext, interpolation="nearest")
        im_r = a[3].imshow(
            sig,
            cmap=RES_CMAP,
            origin="lower",
            extent=ext,
            norm=TwoSlopeNorm(0, -5, 5),
            interpolation="nearest",
        )
        for ax in a:
            _noticks(ax)
        a[0].set_ylabel(f"D{det}\n{r['wave']:.2f} µm", rotation=0, ha="right", va="center")
        a[2].text(
            0.04,
            0.04,
            f"range {np.ptp(bg):.1f} µJy",
            transform=a[2].transAxes,
            fontsize=6.5,
            color=INK,
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85),
        )
        a[3].text(
            0.04,
            0.04,
            f"median {np.nanmedian(sig):+.2f}",
            transform=a[3].transAxes,
            fontsize=6.5,
            color=INK,
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85),
        )
        if k == 0:
            for ax, t in zip(
                a,
                ("data and LS sources", "model", "background (mesh)", r"residual / $\sigma$"),
                strict=True,
            ):
                ax.set_title(t)
    arcmin = 60.0 / rows[-1][5]
    axes[-1, 1].plot([2, 2 + arcmin], [2.5, 2.5], color=INK, lw=1.5)
    axes[-1, 1].text(2 + arcmin / 2, 3.5, "1$'$", color=INK, ha="center", va="bottom", fontsize=7)
    cax = fig.add_axes(
        [
            0.9,
            axes[-1, 3].get_position().y0,
            0.014,
            axes[0, 3].get_position().y1 - axes[-1, 3].get_position().y0,
        ]
    )
    cb = fig.colorbar(im_r, cax=cax)
    cb.set_label(r"residual / $\sigma$  (grey: masked pixel)")
    handles = [
        Line2D([], [], color=BLUE, marker="o", ls="", ms=2.5, label="owned LS source"),
        Line2D([], [], color=ORANGE, marker="x", ls="", ms=4, label="margin LS source"),
    ]
    fig.legend(
        handles=handles, loc="lower left", ncol=2, frameon=False, bbox_to_anchor=(0.08, 0.0)
    )
    fig.savefig(out / "region_fit.pdf")
    plt.close(fig)
    return tgt, rows


# ----------------------------------------------------------------------------- D: spectrum
def _pick_spectrum(cat: pd.DataFrame) -> pd.Series:
    """Bright galaxy with the most significant bump at 3.2-3.7 um in its binned spectrum."""
    g = cat[cat.ls_type.isin(["EXP", "DEV"]) & (cat.src_flags == 0) & (cat.n_good > 200)]
    best, score = None, -np.inf
    for _, s in g.iterrows():
        w, f, e = s.bin_wave_um, s.bin_flux_ujy, s.bin_err_ujy
        if not np.isfinite(f).sum() > 80 or np.nanmedian(f) < 30:
            continue
        sel = np.flatnonzero((w > 3.2) & (w < 3.7))
        for i in sel:
            nb = np.r_[f[max(i - 4, 0) : i - 1], f[i + 2 : i + 5]]
            if not np.isfinite(nb).any():
                continue
            z = (f[i] - np.nanmedian(nb)) / e[i]
            if np.isfinite(z) and z > score:
                best, score = s, z
    return best


def fig_spectrum(run: Run, out: Path):
    """Per-image measurements (by mask class) and the binned spectrum of one galaxy."""
    path = run.work / "catalogue.parquet"
    cols = [
        "src_id",
        "ls_type",
        "src_flags",
        "n_good",
        "gaia_g",
        "bin_wave_um",
        "bin_flux_ujy",
        "bin_err_ujy",
        "bin_mask",
        "wave_um",
        "flux_ujy",
        "err_ujy",
        "flag_bits",
        "mask",
    ]
    cat = pd.read_parquet(path, columns=cols)
    s = _pick_spectrum(cat)
    w, f, e = s.wave_um, s.flux_ujy, s.err_ujy
    q = (s.flag_bits & QUALITY_FLAGS) != 0
    low = s["mask"] & ~q
    ok = ~s["mask"]
    fig, ax = plt.subplots(figsize=(TEXTW, 2.9))
    fig.subplots_adjust(left=0.1, right=0.98, top=0.9, bottom=0.27)
    ax.errorbar(
        w[ok],
        f[ok],
        e[ok],
        fmt="o",
        ms=2,
        color=INK2,
        ecolor=GRID,
        elinewidth=0.6,
        lw=0,
        label=f"measurements ({ok.sum()})",
    )
    if low.any():
        ax.scatter(
            w[low],
            f[low],
            s=9,
            facecolor="none",
            edgecolor=AQUA,
            lw=0.7,
            label=f"masked: prior-dominated ({low.sum()})",
        )
    if q.any():
        ax.scatter(
            w[q],
            f[q],
            s=12,
            color=ORANGE,
            marker="x",
            lw=0.8,
            label=f"masked: quality flag ({q.sum()})",
        )
    bm = ~s.bin_mask
    ax.errorbar(
        s.bin_wave_um[bm],
        s.bin_flux_ujy[bm],
        s.bin_err_ujy[bm],
        fmt="s",
        ms=3,
        color=BLUE,
        elinewidth=1,
        lw=0,
        label="binned (102 channels)",
        zorder=5,
    )
    fin = np.isfinite(f) & ok
    lo, hi = np.nanpercentile(f[fin], [0.5, 99.5])
    pad = 0.15 * (hi - lo)
    ax.set_ylim(lo - pad, hi + pad)
    bins = make_bins()
    for d in range(1, 7):
        b = bins[bins.detector == d]
        if d > 1:
            ax.axvline(b.lo.min(), color=GRID, lw=0.6, zorder=0)
        ax.text(
            0.5 * (b.lo.min() + b.hi.max()),
            1.0,
            f"D{d}",
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=7,
            color=INK2,
        )
    ax.set_xlim(0.72, 5.05)
    ax.set_xlabel("wavelength (µm)")
    ax.set_ylabel("flux density (µJy)")
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.17))
    ax.text(
        0.99,
        0.96,
        f"{s.src_id} ({s.ls_type})",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7,
        color=INK2,
    )
    band = (s.bin_wave_um > 3.2) & (s.bin_wave_um < 3.8) & bm
    if band.any():
        k = np.flatnonzero(band)[np.argmax(s.bin_flux_ujy[band])]
        xk, yk = s.bin_wave_um[k], s.bin_flux_ujy[k] + s.bin_err_ujy[k]
        ax.annotate(
            "emission feature",
            (xk, yk),
            (xk, yk + 0.22 * (hi - lo)),
            ha="center",
            fontsize=7,
            color=INK2,
            arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.6, shrinkA=1, shrinkB=2),
        )
    fig.savefig(out / "spectrum.pdf")
    plt.close(fig)
    return s.src_id


def main():
    """Make every figure."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("-c", "--config", required=True)
    ap.add_argument("--image-cache", required=True)
    ap.add_argument("--out", default=str(Path(__file__).parent / "manual" / "figures"))
    ap.add_argument("--only", nargs="*", default=["psf", "templates", "region", "spectrum"])
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    run = Run(a.config, a.image_cache)
    iid = run.pick_image(3, 2.0)
    print("image:", iid)
    if "psf" in a.only:
        fig_psf(run, out, iid)
    if "templates" in a.only:
        fig_templates(run, out, iid)
    if "region" in a.only:
        tgt, rows = fig_region(run, out)
        print("region target:", tgt.src_id, [(d, r["flux_check"]) for d, r, *_ in rows])
    if "spectrum" in a.only:
        print("spectrum source:", fig_spectrum(run, out))


if __name__ == "__main__":
    main()
