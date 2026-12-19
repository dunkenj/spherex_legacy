"""Two-pass prior (P5): pass-1 spectra as the pass-2 prior for each source's neighbours.

Pass 1 is the ordinary run (LS-SED prior). Its rows are turned into *data-only* estimates by
removing the LS prior's pull from each posterior (1/v_d = 1/err^2 - ivp, f_d = v_d (f/err^2 - mu
ivp)), and combined per source on the nominal channel grid (coverage.nominal_channels) with a
Gaussian kernel in ln wavelength:

    S0_c = sum K w_d,  S1_c = sum K w_d f_d,  S2_c = sum K^2 w_d      (w_d = 1/v_d)

so the kernel-weighted mean at channel c is S1/S0 with variance S2/S0^2. `prior_pass1.parquet`
holds these sums (one row per source, sorted by tile).

Pass 2 refits every image. Each source's prior is the LS-SED prior times the pass-1 likelihood at
its wavelength in this image, *leaving out this image's own pass-1 row* (subtracted from the sums),
with a fractional width prior2_frac added, and its weight capped at prior2_max_weight x the
source's own data precision in the image (fit_linear's extra_cap): the swap below divides by 1 -
(ivp2 - ivp_ls) C, which an uncapped prior from ~45 stacked rows drives towards 0 for faint rows,
amplifying the small error of the local marginal variance (EN1: band-6 isolated fluxes -15%). The
source being reported then has its own prior swapped back
to the LS-SED prior by a rank-1 update of the joint posterior (exact for the linear problem, given
its marginal variance C):

    flux' = (x + C dr) / (1 + d C),   var' = C / (1 + d C),
    d = ivp_ls - ivp2,   dr = ivp_ls mu_ls - ivp2 mu2

so a reported row is a measurement of the source from this image alone (plus the weak LS prior, as
in pass 1), while its neighbours are held near what the other images say about them. Rows of
different images stay close to independent (a second-order correlation through neighbours' priors).

Margin sources (modelled, never reported) get pass-1 rows from this sweep's fits (meas/margin/,
written in pass 1 when two_pass is on; partial, since only the edge of their ROI is fitted), or, if
given, from the neighbouring sweep's own prior_pass1.parquet (prior2_tables).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .coverage import N_PER_BAND, assign_channel, nominal_channels

_CH = nominal_channels()
NCH = len(_CH)
LNC = np.log(_CH.centre.to_numpy())
DLN = np.log(_CH.hi / _CH.lo).to_numpy()  # channel width in ln wavelength
S_COLS = [f"s{k}_{c}" for k in range(3) for c in range(NCH)]
# leave_out: channels left with less than this fraction of their weight are emptied
LOO_REL_TOL = 1e-4
ROW_COLUMNS = [
    "src_id",
    "tile",
    "image_id",
    "wave_um",
    "flux_ujy",
    "err_ujy",
    "prior_ujy",
    "chi2_red",
    "valid_frac",
]


def channel_terms(wave, kernel):
    """For each wavelength, the (up to) 3 nearest channels of its band and their kernel weights.
    Returns (idx (n, 3), K (n, 3)); K = 0 where a channel is outside the band or the row
    unusable.
    """
    wave = np.asarray(wave, float)
    c0 = assign_channel(wave, _CH)
    ok = c0 >= 0
    c0s = np.where(ok, c0, 0)
    band0 = (c0s // N_PER_BAND) * N_PER_BAND
    idx = c0s[:, None] + np.array([-1, 0, 1])[None]
    inband = (idx >= band0[:, None]) & (idx < band0[:, None] + N_PER_BAND) & ok[:, None]
    idx = np.clip(idx, 0, NCH - 1)
    sig = kernel * DLN[idx]
    K = np.exp(-0.5 * ((np.log(np.where(ok, wave, 1.0))[:, None] - LNC[idx]) / sig) ** 2)
    return idx, np.where(inband, K, 0.0)


def prior_ivar(mu, noise, cfg):
    """LS-SED prior inverse variance as in the fit (models.seds.ls_sed_prior)."""
    sigma = np.maximum(cfg.prior_scale * np.abs(mu), cfg.prior_floor_nsigma * noise)
    return 1.0 / sigma**2


def row_terms(rows: pd.DataFrame, fits: pd.DataFrame, cfg):
    """Data-only estimates of pass-1 rows and their channel contributions.

    rows: ROW_COLUMNS; fits: tile fits with image_id, tile, noise_ujy_pix, med_chi2.
    Returns (src_id, idx (n, 3), t0, t1, t2) with t* = K w, K w f, K^2 w, for usable rows only.
    """
    key = pd.MultiIndex.from_arrays([rows.image_id.astype(str), rows.tile.astype(np.int64)])
    fi = fits.assign(
        image_id=fits.image_id.astype(str), tile=fits.tile.astype(np.int64)
    ).set_index(["image_id", "tile"])
    noise = fi.noise_ujy_pix.reindex(key).to_numpy(float)
    medc = fi.med_chi2.reindex(key).to_numpy(float)
    f = rows.flux_ujy.to_numpy(float)
    e = rows.err_ujy.to_numpy(float)
    mu = rows.prior_ujy.to_numpy(float)
    ivp = prior_ivar(mu, noise, cfg)
    with np.errstate(divide="ignore", invalid="ignore"):
        w = 1.0 / e**2 - ivp
        fd = (f / e**2 - mu * ivp) / w
    good = (
        np.isfinite(f)
        & np.isfinite(e)
        & (e > 0)
        & np.isfinite(ivp)
        & np.isfinite(fd)
        & (w > 0)
        & (rows.valid_frac.to_numpy(float) >= cfg.flag_valid_min)
        & (rows.chi2_red.to_numpy(float) <= cfg.flag_chi2_max)
        & ~(medc > cfg.img_chi2_max)
    )
    idx, K = channel_terms(rows.wave_um.to_numpy(float)[good], cfg.prior2_kernel)
    wg, fg = w[good][:, None], fd[good][:, None]
    return rows.src_id.to_numpy()[good], idx, K * wg, K * wg * fg, K**2 * wg


def _read_dir(d: Path, columns) -> pd.DataFrame:
    files = sorted(Path(d).glob("*.parquet"))
    if not files:
        return pd.DataFrame(columns=columns)
    return pd.concat([pd.read_parquet(f, columns=columns) for f in files], ignore_index=True)


def build(cfg) -> dict:
    """Write <work>/prior_pass1.parquet from pass-1 rows (meas/ and meas/margin/)."""
    work = cfg.work
    model = pd.read_parquet(work / "model.parquet", columns=["src_id", "tile", "owned"])
    fits = _read_dir(
        work / "meas" / "tile_fits", ["image_id", "tile", "noise_ujy_pix", "med_chi2"]
    )
    rows = pd.concat(
        [_read_dir(work / "meas", ROW_COLUMNS), _read_dir(work / "meas" / "margin", ROW_COLUMNS)],
        ignore_index=True,
    )
    if rows.empty:
        raise FileNotFoundError(f"no pass-1 measurements in {work / 'meas'}")
    sid, idx, t0, t1, t2 = row_terms(rows, fits, cfg)
    pos = pd.Index(model.src_id).get_indexer(sid)
    keep = pos >= 0
    S = np.zeros((3, len(model), NCH))
    for k, t in enumerate((t0, t1, t2)):
        flat = (pos[keep][:, None] * NCH + idx[keep]).ravel()
        S[k] = np.bincount(flat, weights=t[keep].ravel(), minlength=len(model) * NCH).reshape(
            len(model), NCH
        )
    n_ext = 0
    owned = model.owned.to_numpy(bool)
    for path in cfg.prior2_tables:  # neighbouring sweeps' own fits of our margin sources
        ext = pd.read_parquet(path)
        p = pd.Index(model.src_id).get_indexer(ext.src_id)
        m = p >= 0
        m[m] = ~owned[p[m]]
        if not m.any():
            continue
        E = ext[S_COLS].to_numpy(float)[m].reshape(-1, 3, NCH).transpose(1, 0, 2)
        better = E[0].sum(axis=1) > S[0, p[m]].sum(axis=1)
        S[:, p[m][better]] = E[:, better]
        n_ext += int(better.sum())
    out = pd.DataFrame(
        S.transpose(1, 0, 2).reshape(len(model), 3 * NCH).astype(np.float32), columns=S_COLS
    )
    out.insert(0, "tile", model.tile.to_numpy())
    out.insert(0, "src_id", model.src_id.to_numpy())
    has = S[0].sum(axis=1) > 0
    out = out[has].sort_values("tile", kind="stable")
    out.to_parquet(work / "prior_pass1.parquet", index=False, row_group_size=20000)
    return {
        "n_rows_used": int(keep.sum()),
        "n_rows": len(rows),
        "n_sources": int(has.sum()),
        "n_owned": int((has & owned).sum()),
        "n_margin": int((has & ~owned).sum()),
        "n_from_tables": n_ext,
    }


def load_sums(work: Path, tiles, src_ids) -> np.ndarray:
    """(3, n, NCH) sums for src_ids (zeros where a source has none)."""
    t = pq.read_table(
        work / "prior_pass1.parquet", filters=[("tile", "in", [int(x) for x in tiles])]
    ).to_pandas()
    S = np.zeros((3, len(src_ids), NCH))
    if t.empty:
        return S
    p = pd.Index(t.src_id).get_indexer(src_ids)
    ok = p >= 0
    S[:, ok] = t[S_COLS].to_numpy(float)[p[ok]].reshape(-1, 3, NCH).transpose(1, 0, 2)
    return S


def leave_out(S, src_ids, own_rows: pd.DataFrame, own_fits: pd.DataFrame, cfg):
    """Subtract this image's own pass-1 rows from the sums (in place)."""
    if own_rows is None or own_rows.empty:
        return
    sid, idx, t0, t1, t2 = row_terms(own_rows, own_fits, cfg)
    pos = pd.Index(src_ids).get_indexer(sid)
    ok = pos >= 0
    before = S[0].copy()
    for k, t in enumerate((t0, t1, t2)):
        np.subtract.at(S[k], (np.repeat(pos[ok], 3), idx[ok].ravel()), t[ok].ravel())
    # sums are stored in float32: a channel whose weight came (almost) only from the rows left out
    # keeps round-off residues, not information
    empty = (S[0] <= LOO_REL_TOL * before) | (S[2] <= 0)
    S[:, empty] = 0.0


def likelihood_at(S, wave):
    """Pass-1 (mean, variance) per source at its wavelength: sums interpolated linearly in ln
    wavelength between the channel centres of the wavelength's band. NaN where there is no data.
    """
    wave = np.asarray(wave, float)
    c = assign_channel(wave, _CH)
    ok = c >= 0
    b0 = (np.where(ok, c, 0) // N_PER_BAND) * N_PER_BAND
    pos = np.clip((np.log(np.where(ok, wave, 1.0)) - LNC[b0]) / DLN[b0], 0, N_PER_BAND - 1)
    j = np.minimum(np.floor(pos).astype(int), N_PER_BAND - 2)
    t = pos - j
    n = np.arange(S.shape[1])
    s = [(1 - t) * S[k, n, b0 + j] + t * S[k, n, b0 + j + 1] for k in range(3)]
    with np.errstate(divide="ignore", invalid="ignore"):
        m = s[1] / s[0]
        v = s[2] / s[0] ** 2
    bad = ~ok | ~(s[0] > 0) | ~np.isfinite(m) | ~np.isfinite(v)
    return np.where(bad, np.nan, m), np.where(bad, np.nan, v)


def likelihood_ivar(m, v, frac):
    """Inverse variance of a pass-1 prior: 1 / (v + (frac m)^2); 0 where there is none."""
    with np.errstate(divide="ignore", invalid="ignore"):
        lik = np.where(np.isfinite(m) & np.isfinite(v), 1.0 / (v + (frac * m) ** 2), 0.0)
    return np.where(np.isfinite(lik), lik, 0.0)


def combine(mu_ls, ivp_ls, m, lik):
    """LS-SED prior x pass-1 likelihood (mean m, inverse variance lik) -> (mu2, ivp2)."""
    ivp2 = ivp_ls + lik
    mu2 = (ivp_ls * mu_ls + lik * np.nan_to_num(m)) / ivp2
    return mu2, ivp2


def revert_own_prior(flux, err, mu2, ivp2, mu_ls, ivp_ls):
    """Swap each reported source's prior (mu2, ivp2) back to (mu_ls, ivp_ls): rank-1 update of the
    joint posterior given its marginal variance err^2. Returns (flux', err').
    """
    C = err**2
    d = ivp_ls - ivp2
    dr = ivp_ls * mu_ls - ivp2 * mu2
    den = 1.0 + d * C
    return (flux + C * dr) / den, np.sqrt(C / den)
