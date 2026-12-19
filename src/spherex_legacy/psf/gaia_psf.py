"""Gaia-star selection and per-exposure ePSF refinement.

Pipeline ePSF is the default. `refine` fits a global width scale + centroid shift of the pipeline
ePSF to isolated Gaia stars in one exposure.

Speed: at most `psf_max_stars` stars are used per exposure - the brightest ones (smallest Gaia G)
whose central pixels are unmasked (so saturated / bad-pixel stars are rejected). Each star is
fitted independently on a small stamp with a closed-form 2-parameter (flux + local background)
weighted least squares, so one cost evaluation is ~n_stars tiny solves, not a sparse fit of the
whole image.
The optimiser uses a soft-L1 loss so a blended star cannot dominate.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.spatial import cKDTree

from ..catalog.epoch import propagate
from ..models.render import PsfCorrection, render_template

POINT = [(0.0, 0.0, 0.0, 0.0, 1.0)]


def select_psf_stars(gaia: pd.DataFrame, cfg) -> pd.DataFrame:
    """Isolated, well-measured Gaia stars (cuts are configurable, tune against SPHEREx
    saturation/S/N).
    """
    g = gaia.copy()
    lo, hi = cfg.gaia_gmag_range
    g = g[g.phot_g_mean_mag.between(lo, hi)]
    if "ruwe" in g:
        g = g[~(g.ruwe > cfg.gaia_ruwe_max)]
    if "duplicated_source" in g:
        g = g[~g.duplicated_source.fillna(False).astype(bool)]
    if "phot_variable_flag" in g:
        g = g[g.phot_variable_flag.astype(str).str.strip() != "VARIABLE"]
    return g.reset_index(drop=True)


def isolation_mask(stars_ra, stars_dec, all_ra, all_dec, radius_arcsec) -> np.ndarray:
    """True where no *other* source lies within radius_arcsec (flat-sky approx, fine for small
    radii).
    """
    cosd = np.cos(np.deg2rad(np.median(stars_dec)))
    tree = cKDTree(np.c_[np.asarray(all_ra) * cosd, np.asarray(all_dec)])
    pts = np.c_[np.asarray(stars_ra) * cosd, np.asarray(stars_dec)]
    counts = np.array([len(x) for x in tree.query_ball_point(pts, radius_arcsec / 3600.0)])
    return counts <= 1


@dataclass
class StarSet:
    """Gaia stars selected in one image for PSF refinement."""

    x: np.ndarray
    y: np.ndarray
    zones: np.ndarray
    g: np.ndarray
    n_in_image: int  # candidate stars inside the image (before the brightness/mask selection)


def choose_stars(exp, stars: pd.DataFrame, cfg) -> StarSet:
    """Brightest unsaturated stars in this exposure, at most cfg.psf_max_stars (deterministic)."""
    ra, dec = propagate(stars.ra, stars.dec, stars.pmra, stars.pmdec, stars.ref_epoch, exp.mjd)
    x, y = exp.world_to_pix(ra, dec)
    g = stars.phot_g_mean_mag.to_numpy(float)
    h, w = exp.shape
    edge = cfg.psf_stamp_halfsize_pix + 2
    inside = np.flatnonzero((x >= edge) & (x <= w - 1 - edge) & (y >= edge) & (y <= h - 1 - edge))
    limit = cfg.psf_max_stars if cfg.psf_max_stars and cfg.psf_max_stars > 0 else len(inside)
    keep = []
    for i in inside[np.argsort(g[inside], kind="stable")]:  # brightest (smallest G) first
        xi, yi = int(round(x[i])), int(round(y[i]))
        if (
            exp.ivar[yi - 2 : yi + 3, xi - 2 : xi + 3] > 0
        ).all():  # no masked/saturated core pixels
            keep.append(i)
            if len(keep) >= limit:
                break
    k = np.array(keep, int)
    zones = exp.zones_for(x[k], y[k]) if len(k) else np.zeros(0, int)
    return StarSet(x[k], y[k], zones, g[k], len(inside))


def fit_star_stamps(exp, ss: StarSet, corr: PsfCorrection, cfg) -> dict:
    """Independent flux + local-background fit of every star on its own stamp (closed form)."""
    hs = cfg.psf_stamp_halfsize_pix
    N = 2 * hs + 1
    n = len(ss.x)
    out = {k: np.zeros(n) for k in ("flux", "bg", "chi2", "ndof", "snr")}
    out["data"] = np.zeros((n, N, N))
    out["model"] = np.zeros((n, N, N))  # flux * template (no background)
    out["r"] = np.zeros((n, N, N))  # pixel distance from the star
    for k in range(n):
        t = render_template(
            exp.epsf.kernel(ss.zones[k]),
            exp.epsf.ovsmp,
            ss.x[k],
            ss.y[k],
            POINT,
            exp.cd_arcsec,
            hs=hs,
            corr=corr,
        )
        sl = (slice(t.iy0, t.iy0 + N), slice(t.ix0, t.ix0 + N))
        d, wt, T = exp.flux[sl], exp.ivar[sl], t.stamp
        S, St, Stt = wt.sum(), (wt * T).sum(), (wt * T * T).sum()
        Sd, Std = (wt * d).sum(), (wt * T * d).sum()
        det = Stt * S - St**2
        if det <= 0:
            out["chi2"][k] = np.inf
            continue
        f = (Std * S - St * Sd) / det
        b = (Stt * Sd - St * Std) / det
        res = d - f * T - b
        out["flux"][k], out["bg"][k] = f, b
        out["chi2"][k] = (wt * res * res).sum()
        out["ndof"][k] = max(int((wt > 0).sum()) - 2, 1)
        out["snr"][k] = f * np.sqrt(det / S) if S > 0 else 0.0  # var(f) = S/det
        out["data"][k], out["model"][k] = d - b, f * T
        yy, xx = np.mgrid[t.iy0 : t.iy0 + N, t.ix0 : t.ix0 + N]
        out["r"][k] = np.hypot(xx - ss.x[k], yy - ss.y[k])
    return out


def _robust_cost(fit: dict) -> float:
    cr = fit["chi2"] / np.maximum(fit["ndof"], 1)
    cr = np.where(np.isfinite(cr), cr, 1e6)
    return float(np.sum(2.0 * (np.sqrt(1.0 + cr) - 1.0)))


def _median_chi2(fit: dict) -> float:
    cr = fit["chi2"] / np.maximum(fit["ndof"], 1)
    return float(np.median(cr[np.isfinite(cr)])) if np.isfinite(cr).any() else float("nan")


def refine(
    exp,
    stars: pd.DataFrame,
    cfg,
    start: PsfCorrection | None = None,
    alternatives: tuple[PsfCorrection, ...] = (),
) -> dict:
    """{'corr', 'n_in_image', 'n_stars', 'chi2_before', 'chi2_after', 'wave_um'...} for one
    exposure. chi2_* are median reduced chi^2 per star; chi2_before is always for the pipeline
    ePSF.

    start: initial correction for the optimiser (default: the pipeline ePSF, scale 1, no shift).
    alternatives: extra corrections to evaluate on the same stars; their median chi^2 are returned
    as 'chi2_alt' (used to choose a fallback when a retried fit is still poor).
    """
    ss = choose_stars(exp, stars, cfg)
    base = {
        "n_in_image": int(ss.n_in_image),
        "n_stars": int(len(ss.x)),
        "wave_um": float(np.median(exp.epsf.cwave)),
        "wave_min": float(np.min(exp.epsf.cwave)),
        "wave_max": float(np.max(exp.epsf.cwave)),
    }
    if len(ss.x) < cfg.psf_min_stars:
        return {"corr": PsfCorrection(), "chi2_before": np.nan, "chi2_after": np.nan, **base}

    def corr_of(p):
        return PsfCorrection(scale=float(np.exp(p[0])), dx=float(p[1]), dy=float(p[2]))

    def cost(p):
        return _robust_cost(fit_star_stamps(exp, ss, corr_of(p), cfg))

    start = start or PsfCorrection()
    p0 = np.array([np.log(start.scale), start.dx, start.dy])
    before = _median_chi2(fit_star_stamps(exp, ss, PsfCorrection(), cfg))
    opt = minimize(
        cost,
        p0,
        method="Nelder-Mead",
        options=dict(
            xatol=1e-3,
            fatol=1e-3,
            maxiter=200,
            initial_simplex=p0 + np.array([[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1]]),
        ),
    )
    corr = corr_of(opt.x)
    after = _median_chi2(fit_star_stamps(exp, ss, corr, cfg))
    out = {"corr": corr, "chi2_before": before, "chi2_after": after, **base}
    if alternatives:
        out["chi2_alt"] = [_median_chi2(fit_star_stamps(exp, ss, a, cfg)) for a in alternatives]
    return out


# ----------------------------------------------------------------------------- poor-fit retry
def band_of(wave_um, tol_um: float = 0.05) -> np.ndarray:
    """Group exposures by ePSF wavelength: values within tol_um share a band label."""
    w = np.asarray(wave_um, float)
    return np.round(w / tol_um) * tol_um


def poor_fit_reasons(df: pd.DataFrame, cfg) -> pd.Series:
    """Why each fitted exposure's correction looks like a failed optimisation ('' = fine).

    Only rows with a fit (finite chi2_before) are judged. A fit is poor if
      * 'chi2_worse': the refined ePSF fits worse than the pipeline ePSF
        (chi2_after > (1 + psf_retry_chi2_tol) * chi2_before);
      * 'scale_outlier': ln(scale) is further than max(psf_retry_nsigma * robust sigma,
        psf_retry_min_dlnscale) from the median of the other fits in its wavelength band;
      * 'shift_outlier': the centroid shift exceeds psf_retry_max_shift_pix.
    The band median/sigma use only fits that pass the chi2 and shift tests.
    """
    reasons = pd.Series("", index=df.index, dtype=object)
    fitted = np.isfinite(df.chi2_before.to_numpy(float))
    if not fitted.any():
        return reasons
    d = df[fitted]
    worse = d.chi2_after > (1.0 + cfg.psf_retry_chi2_tol) * d.chi2_before
    shift = np.hypot(d.dx, d.dy) > cfg.psf_retry_max_shift_pix
    lns = np.log(d.scale.astype(float))
    band = pd.Series(band_of(d.wave_um), index=d.index)
    scale_out = pd.Series(False, index=d.index)
    for b in band.unique():
        inb = band == b
        ref = lns[inb & ~worse & ~shift]
        if len(ref) < 3:  # too few in band: compare with all clean fits
            ref = lns[~worse & ~shift]
        if len(ref) < 3:
            continue
        med = np.median(ref)
        sig = 1.4826 * np.median(np.abs(ref - med))
        lim = max(cfg.psf_retry_nsigma * sig, cfg.psf_retry_min_dlnscale)
        scale_out[inb] = np.abs(lns[inb] - med) > lim
    for mask, name in (
        (worse, "chi2_worse"),
        (scale_out, "scale_outlier"),
        (shift, "shift_outlier"),
    ):
        idx = mask[mask].index
        reasons[idx] = [f"{r},{name}" if r else name for r in reasons[idx]]
    return reasons


def choose_after_retry(chi2_retry: float, chi2_ref: float, chi2_pipeline: float) -> str:
    """For a refit that is still flagged poor: 'retry', 'ref' or 'pipeline', whichever has the
    lowest median reduced chi^2 on the exposure's stars (non-finite values never win; ties prefer
    the simpler option: pipeline, then band average, then the refit).
    """
    cands = {"pipeline": chi2_pipeline, "ref": chi2_ref, "retry": chi2_retry}
    finite = {k: float(v) for k, v in cands.items() if v is not None and np.isfinite(v)}
    if not finite:
        return "pipeline"
    return min(finite, key=lambda k: (finite[k], ["pipeline", "ref", "retry"].index(k)))


GOOD_FIT_STATUSES = ("fit", "retry_ok")


def too_few_star_corrections(df: pd.DataFrame, cfg, min_ref: int = 3) -> pd.DataFrame:
    """Band-average corrections for exposures without their own fit (fewer than psf_min_stars
    stars).

    df: one row per exposure with chi2_before, chi2_after, scale, dx, dy, wave_um and psf_status.
    The average uses only clean fits: status in GOOD_FIT_STATUSES (missing status counts as 'fit')
    and no poor-fit flag, so band-average fallbacks and accepted outliers do not feed it. Returns,
    for the rows with non-finite chi2_before, columns ref_scale, ref_dx, ref_dy, ref_n.
    """
    pop = df[["chi2_before", "chi2_after", "scale", "dx", "dy", "wave_um"]].astype(float)
    fitted = np.isfinite(pop.chi2_before.to_numpy())
    status = (
        df["psf_status"].fillna("fit") if "psf_status" in df else pd.Series("fit", index=df.index)
    )
    reasons = poor_fit_reasons(pop, cfg)
    good = fitted & status.isin(GOOD_FIT_STATUSES).to_numpy() & (reasons == "").to_numpy()
    ref = reference_corrections(pop, good, min_ref=min_ref)
    return ref[~fitted]


def reference_corrections(df: pd.DataFrame, good: np.ndarray, min_ref: int = 3) -> pd.DataFrame:
    """Average correction of the good fits, per wavelength band (all good fits if a band has fewer
    than min_ref). Returns columns ref_scale (geometric mean via median of ln), ref_dx, ref_dy,
    ref_n.
    """
    good = np.asarray(good, bool)
    band = band_of(df.wave_um)
    g = df[good]
    gb = band[good]
    out = pd.DataFrame(
        index=df.index, columns=["ref_scale", "ref_dx", "ref_dy", "ref_n"], dtype=float
    )

    def summarise(sub):
        return (
            float(np.exp(np.median(np.log(sub.scale.astype(float))))),
            float(np.median(sub.dx)),
            float(np.median(sub.dy)),
            len(sub),
        )

    glob = summarise(g) if len(g) else (1.0, 0.0, 0.0, 0)
    for b in np.unique(band):
        sub = g[gb == b]
        out.loc[band == b] = summarise(sub) if len(sub) >= min_ref else glob
    return out


# ----------------------------------------------------------------------------- streaming reference
# A streaming run decides each image's correction as it is processed, so the per-band statistics
# that poor_fit_reasons / too_few_star_corrections take from the whole population come instead from
# a reference table: built from a warm-up sample of the run's images, or supplied (psf_reference).
# Bands are detectors when known (each detector's cutouts sit at one median ePSF wavelength),
# otherwise band_of(wave_um).

REF_COLUMNS = ["key", "n", "wave_um", "lns_med", "lns_sig", "dx_med", "dy_med"]
GLOBAL_KEY = "all"


def band_key(detector, wave_um) -> str:
    """Reference-table key for an image: 'D<detector>', or a wavelength band."""
    try:
        d = float(detector)
        if np.isfinite(d):
            return f"D{int(d)}"
    except (TypeError, ValueError):
        pass
    return f"w{float(band_of(wave_um)):.2f}"


def reference_from_fits(df: pd.DataFrame, cfg) -> pd.DataFrame:
    """Reference table (REF_COLUMNS) from per-exposure fits: rows with detector, wave_um,
    chi2_before, chi2_after, scale, dx, dy and optionally psf_status. Only clean fits are used
    (status in GOOD_FIT_STATUSES, or missing, and no poor-fit flag within the population).
    """
    pop = df[["chi2_before", "chi2_after", "scale", "dx", "dy", "wave_um"]].astype(float)
    fitted = np.isfinite(pop.chi2_before.to_numpy())
    status = (
        df["psf_status"].fillna("fit") if "psf_status" in df else pd.Series("fit", index=df.index)
    )
    reasons = poor_fit_reasons(pop, cfg)
    good = fitted & status.isin(GOOD_FIT_STATUSES).to_numpy() & (reasons == "").to_numpy()
    det = df["detector"] if "detector" in df else pd.Series(np.nan, index=df.index)
    keys = pd.Series(
        [band_key(d, w) for d, w in zip(det, pop.wave_um, strict=False)], index=df.index
    )
    g = pop[good].assign(key=keys[good], lns=np.log(pop.scale[good]))

    def summ(s, key):
        med = float(np.median(s.lns))
        return dict(
            key=key,
            n=len(s),
            wave_um=float(np.median(s.wave_um)),
            lns_med=med,
            lns_sig=float(1.4826 * np.median(np.abs(s.lns - med))),
            dx_med=float(np.median(s.dx)),
            dy_med=float(np.median(s.dy)),
        )

    rows = [summ(s, k) for k, s in g.groupby("key")]
    if len(g):
        rows.append(summ(g, GLOBAL_KEY))
    return pd.DataFrame(rows, columns=REF_COLUMNS)


def reference_row(ref: pd.DataFrame, key: str, min_ref: int = 3) -> dict | None:
    """The reference for a band; the global row if the band has fewer than min_ref fits."""
    r = ref[ref.key == key]
    if len(r) and int(r.n.iloc[0]) >= min_ref:
        return r.iloc[0].to_dict()
    r = ref[ref.key == GLOBAL_KEY]
    return r.iloc[0].to_dict() if len(r) and int(r.n.iloc[0]) >= min_ref else None


def reference_correction(row: dict | None) -> PsfCorrection:
    """PSF correction from a reference-table row (median scale and shifts)."""
    if row is None:
        return PsfCorrection()
    return PsfCorrection(float(np.exp(row["lns_med"])), float(row["dx_med"]), float(row["dy_med"]))


def poor_fit_reason(fit: dict, row: dict | None, cfg) -> str:
    """poor_fit_reasons for one fit (keys chi2_before, chi2_after, scale, dx, dy), with the band
    median and robust sigma of ln(scale) taken from a reference row.
    """
    if not np.isfinite(fit["chi2_before"]):
        return ""
    out = []
    if fit["chi2_after"] > (1.0 + cfg.psf_retry_chi2_tol) * fit["chi2_before"]:
        out.append("chi2_worse")
    if row is not None:
        lim = max(cfg.psf_retry_nsigma * row["lns_sig"], cfg.psf_retry_min_dlnscale)
        if abs(np.log(fit["scale"]) - row["lns_med"]) > lim:
            out.append("scale_outlier")
    if np.hypot(fit["dx"], fit["dy"]) > cfg.psf_retry_max_shift_pix:
        out.append("shift_outlier")
    return ",".join(out)
