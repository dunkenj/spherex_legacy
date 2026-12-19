"""Before/after PSF-refinement QA images (PNG) for a subset of exposures.

Per exposure (one wavelength): stacked star data, stacked residual with the pipeline ePSF vs the
refined ePSF (same colour scale), radial residual profiles, per-star reduced chi^2 before vs after,
and the fitted correction. Stacks are flux-normalised medians (robust to blended neighbours)
centred on the integer pixel nearest each
star (sub-pixel offsets average out identically for both residual stacks).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..models.render import PsfCorrection
from .gaia_psf import fit_star_stamps


def _stacks(fit, mask):
    f = fit["flux"][mask][:, None, None]
    data = fit["data"][mask] / f
    resid = (fit["data"][mask] - fit["model"][mask]) / f
    return np.median(data, axis=0), np.median(resid, axis=0), (data, resid, fit["r"][mask])


def _radial(resid_n, r, peak, edges):
    idx = np.digitize(r.ravel(), edges) - 1
    v = resid_n.ravel() / peak * 100.0
    mean, sem = np.full(len(edges) - 1, np.nan), np.full(len(edges) - 1, np.nan)
    for b in range(len(edges) - 1):
        s = v[idx == b]
        if len(s) > 2:
            mean[b], sem[b] = s.mean(), s.std() / np.sqrt(len(s))
    return mean, sem


def make_qa_png(exp, ss, corr: PsfCorrection, cfg, path, info: dict | None = None) -> Path:
    """Write a PSF QA figure (star stamps, residuals before/after refinement)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    info = info or {}
    hs = cfg.psf_stamp_halfsize_pix
    b = fit_star_stamps(exp, ss, PsfCorrection(), cfg)
    a = fit_star_stamps(exp, ss, corr, cfg)
    ok = (
        (a["snr"] > 5)
        & (b["snr"] > 5)
        & (a["flux"] > 0)
        & (b["flux"] > 0)
        & np.isfinite(a["chi2"])
        & np.isfinite(b["chi2"])
    )
    fig, ax = plt.subplots(2, 3, figsize=(13, 8))
    ext = [-hs - 0.5, hs + 0.5, -hs - 0.5, hs + 0.5]
    if ok.sum() < 3:
        for x in ax.ravel():
            x.axis("off")
        ax[0, 0].text(
            0,
            0.5,
            f"{exp.obs_id}\nonly {int(ok.sum())} usable stars",
            transform=ax[0, 0].transAxes,
        )
        fig.savefig(path, dpi=100)
        plt.close(fig)
        return Path(path)
    dstack, rb, (_, rb_all, r_all) = _stacks(b, ok)
    _, ra, (_, ra_all, _) = _stacks(a, ok)
    peak = float(dstack.max())
    vmax = max(float(np.percentile(np.abs(rb), 99)), 1e-6) / peak * 100.0
    im0 = ax[0, 0].imshow(dstack, origin="lower", extent=ext, cmap="viridis")
    ax[0, 0].set_title(f"Stacked stars (n={int(ok.sum())}), flux-normalised")
    fig.colorbar(im0, ax=ax[0, 0], fraction=0.046)
    for k, (res, lab) in enumerate(
        [
            (rb, "pipeline ePSF"),
            (ra, f"refined (scale {corr.scale:.3f}, dx {corr.dx:+.2f}, dy {corr.dy:+.2f})"),
        ]
    ):
        im = ax[0, k + 1].imshow(
            res / peak * 100.0, origin="lower", extent=ext, cmap="RdBu_r", vmin=-vmax, vmax=vmax
        )
        ax[0, k + 1].set_title(f"Residual, {lab}\n[% of stacked peak]", fontsize=9)
        fig.colorbar(im, ax=ax[0, k + 1], fraction=0.046)
    edges = np.arange(0, hs + 0.51, 0.5)
    mid = 0.5 * (edges[1:] + edges[:-1])
    for res, lab, c in [(rb_all, "pipeline", "C3"), (ra_all, "refined", "C0")]:
        m, s = _radial(res, r_all, peak, edges)
        ax[1, 0].errorbar(mid, m, s, color=c, marker="o", ms=3, label=lab)
    ax[1, 0].axhline(0, color="k", lw=0.6)
    ax[1, 0].set(
        xlabel="radius from star [pix]",
        ylabel="mean residual [% of peak]",
        title="Radial residual profile",
    )
    ax[1, 0].legend()
    cb = b["chi2"][ok] / b["ndof"][ok]
    ca = a["chi2"][ok] / a["ndof"][ok]
    lim = [min(cb.min(), ca.min()) * 0.8, max(cb.max(), ca.max()) * 1.2]
    ax[1, 1].loglog(cb, ca, "o", ms=4)
    ax[1, 1].plot(lim, lim, "k--", lw=0.7)
    ax[1, 1].set(
        xlabel="reduced chi2, pipeline",
        ylabel="reduced chi2, refined",
        title="Per-star fit quality (below line = improved)",
    )
    cen_b = abs(rb[hs, hs]) / peak * 100
    cen_a = abs(ra[hs, hs]) / peak * 100
    txt = "\n".join(
        [
            f"obs_id: {exp.obs_id}",
            f"file version: {exp.version}",
            (
                f"wavelength: {np.median(exp.epsf.cwave):.3f} um "
                f"({exp.epsf.cwave.min():.2f}-{exp.epsf.cwave.max():.2f})"
            ),
            f"stars used: {len(ss.x)} (of {ss.n_in_image} in image)",
            f"G range: {ss.g.min():.1f}-{ss.g.max():.1f}",
            f"scale={corr.scale:.4f}  dx={corr.dx:+.3f}  dy={corr.dy:+.3f} pix",
            f"median chi2_red: {np.median(cb):.2f} -> {np.median(ca):.2f}",
            f"|central resid|: {cen_b:.2f}% -> {cen_a:.2f}% of peak",
            (
                f"abs. resid sum in stamp: {np.abs(rb).sum() / peak * 100:.1f}% -> "
                f"{np.abs(ra).sum() / peak * 100:.1f}%"
            ),
        ]
    )
    ax[1, 2].axis("off")
    ax[1, 2].text(
        0.0, 0.95, txt, va="top", family="monospace", fontsize=9, transform=ax[1, 2].transAxes
    )
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return Path(path)


def make_summary_png(rows, path) -> Path:
    """rows: DataFrame with wave_um, scale, dx, dy, chi2_before, chi2_after, n_stars."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    r = rows[rows.n_stars > 0].sort_values("wave_um")
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    ax[0].plot(r.wave_um, r.scale, ".")
    ax[0].axhline(1, color="k", lw=0.6)
    ax[0].set(xlabel="wavelength [um]", ylabel="fitted width scale", title="ePSF width correction")
    ax[1].plot(r.wave_um, r.dx, ".", label="dx")
    ax[1].plot(r.wave_um, r.dy, ".", label="dy")
    ax[1].set(
        xlabel="wavelength [um]", ylabel="centroid shift [pix]", title="ePSF centroid correction"
    )
    ax[1].legend()
    ax[2].plot(r.wave_um, r.chi2_before, ".", label="pipeline")
    ax[2].plot(r.wave_um, r.chi2_after, ".", label="refined")
    ax[2].set(
        xlabel="wavelength [um]",
        ylabel="median reduced chi2 per star",
        title="Fit quality",
        yscale="log",
    )
    ax[2].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return Path(path)
