"""Primary backend: sparse linear (regularised, optionally bounded) forced photometry per exposure
x tile.

With positions and shapes fixed the model is  d = A x + b*1 + noise,  A = PSF-convolved unit-flux
templates. We minimise
    sum_pix ivar*(d - A x - b)^2  +  sum_src prior_ivar*(x - mu)^2     subject to x_j >= 0, j in B
where the bounded set B is all sources (nonneg="all"), all but the `unbounded` sources
(nonneg="neighbours_only", the default; `unbounded` defaults to the targets, and the pipeline
passes every source owned by the run, so a flux never depends on which sources are reported), or
empty ("none").

Solver: the normal equations N x = r (N = A^T W A + P, sparse, symmetric positive definite once
every source has a prior or pixels) are factorised directly: CHOLMOD (scikit-sparse) if available,
else SuperLU. Bounds use block principal pivoting (Portugal, Judice & Vicente 1994) on the free
set, with a KKT check at exit; if that fails, scipy's lsq_linear (trf/LSMR) is the fallback.
Uncertainties for the *targets* are marginal errors of the full (unbounded) normal matrix:
err_mode="exact" solves for diag(N^-1) (~1 ms per target); "local" (default) inverts each target's
block of direct neighbours, which matched the exact values to 1e-4 on EN1; `err_check_n` targets
are also solved exactly and the median local/exact ratio is returned as `err_check`.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.optimize import lsq_linear
from scipy.sparse.linalg import splu

try:  # optional: pip/conda install scikit-sparse
    from sksparse.cholmod import CholmodError, CholmodWarning
    from sksparse.cholmod import cho_factor as _cho_factor

    HAVE_CHOLMOD = True
except Exception:  # pragma: no cover - depends on the environment
    HAVE_CHOLMOD = False

NONNEG_MODES = ("all", "neighbours_only", "none")


def nonneg_mode(v) -> str:
    """Normalise the config value: True -> 'all', False -> 'none'."""
    if v is True:
        return "all"
    if v is False or v is None:
        return "none"
    if v in NONNEG_MODES:
        return v
    raise ValueError(f"nonneg must be one of {NONNEG_MODES} (or true/false), got {v!r}")


def factorize(N, solver: str = "auto"):
    """Return (solve, name) for the SPD sparse matrix N (CSC).

    N is factorised after symmetric Jacobi scaling, D N D with D = diag(N)^-1/2. The unknowns span
    orders of magnitude (a background term summed over ~1e4 pixels; sources with a few edge pixels
    and broad priors): on a real EN1 tile this lowers the condition number from ~3e11 to ~1e2.
    `solve` takes a vector or an (n, k) array of right-hand sides.
    """
    dscale = 1.0 / np.sqrt(N.diagonal())
    Dm = sp.diags(dscale)
    Ns = (Dm @ N @ Dm).tocsc()

    def wrap(inner):
        def solve(b):
            b = np.asarray(b, float)
            ds = dscale if b.ndim == 1 else dscale[:, None]
            return ds * inner(ds * b)

        return solve

    if solver in ("auto", "cholmod") and HAVE_CHOLMOD:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", CholmodWarning)
                f = _cho_factor(Ns)
                if f.rcond < 1e-12:  # still near-singular after scaling
                    raise CholmodWarning(f"rcond={f.rcond:.2g}")
            return wrap(f.solve), "cholmod"
        except (CholmodError, CholmodWarning):
            if solver == "cholmod":
                raise
    elif solver == "cholmod":
        raise ImportError("solver='cholmod' requested but scikit-sparse is not installed")
    lu = splu(Ns, permc_spec="MMD_AT_PLUS_A")
    return wrap(lu.solve), "superlu"


def solve_bounded(N, r, bounded, solver="auto", max_iter=100, full_solve=None):
    """min 1/2 x'Nx - r'x  s.t. x[bounded] >= 0, by block principal pivoting.

    Returns (x, n_factorisations, converged, solver_name). Free variables are solved exactly on the
    current free set; a bounded variable leaves the free set when negative, and a variable at zero
    re-enters when its gradient (N x - r) is negative (KKT violated). `full_solve` (a solver for
    the whole N, if already factorised) is reused for the first, all-free iteration.
    """
    n = len(r)
    free = np.ones(n, bool)
    scale_r = max(np.abs(r).max(), 1e-300)
    best, p_left, name = n + 1, 3, None
    x = np.zeros(n)
    for it in range(1, max_iter + 1):
        idx = np.flatnonzero(free)
        x = np.zeros(n)
        if it == 1 and full_solve is not None:
            x = full_solve(r)
        else:
            solve, name = factorize(N[idx][:, idx].tocsc(), solver)
            x[idx] = solve(r[idx])
        y = N @ x - r  # gradient
        tol_x = 1e-12 * max(np.abs(x).max(), 1.0)
        v1 = bounded & free & (x < -tol_x)  # bounded and negative -> clamp
        v2 = ~free & (y < -1e-10 * scale_r)  # clamped but wants to increase -> release
        ninf = int(v1.sum() + v2.sum())
        if ninf == 0:
            x[~free] = 0.0
            return x, it, True, name
        if ninf < best:  # full exchange while infeasibility drops
            best, p_left = ninf, 3
            free[v1], free[v2] = False, True
        elif p_left > 0:
            p_left -= 1
            free[v1], free[v2] = False, True
        else:  # Murty backup: single exchange, largest index
            j = int(np.flatnonzero(v1 | v2).max())
            free[j] = not free[j]
    return x, max_iter, False, name


def _bg_mesh_basis(x0, x1, y0, y1, S, origin):
    """Bilinear hat functions on nodes at array pixel k * S - origin, for the ROI pixels
    (row-major).
    """
    yy, xx = np.mgrid[y0:y1, x0:x1]
    u = (xx.ravel() + origin[0]) / S
    v = (yy.ravel() + origin[1]) / S
    iu, iv_ = np.floor(u).astype(int), np.floor(v).astype(int)
    fu, fv = u - iu, v - iv_
    ku0, kv0 = iu.min(), iv_.min()
    nu = iu.max() - ku0 + 2
    pix = np.arange(len(u))
    rows, cols, vals = [], [], []
    for du, wu in ((0, 1 - fu), (1, fu)):
        for dv, wv in ((0, 1 - fv), (1, fv)):
            rows.append(pix)
            cols.append((iv_ - kv0 + dv) * nu + (iu - ku0 + du))
            vals.append(wu * wv)
    B = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))))
    used = np.flatnonzero(np.asarray(B.sum(axis=0)).ravel() > 0)
    return B[:, used].tocsr(), np.c_[used % nu, used // nu]


BG_SMOOTH = 1e-3  # weight of the mesh smoothness prior, relative to a typical node's data weight


def _mesh_laplacian(nodes):
    """Graph Laplacian over 4-connected mesh nodes ((n, 2) integer grid positions)."""
    key = {tuple(v): k for k, v in enumerate(map(tuple, nodes))}
    ii, jj = [], []
    for k, (a, b) in enumerate(map(tuple, nodes)):
        for nb in ((a + 1, b), (a, b + 1)):
            m = key.get(nb)
            if m is not None:
                ii.append(k)
                jj.append(m)
    n = len(nodes)
    if not ii:
        return sp.csr_matrix((n, n))
    Adj = sp.csr_matrix((np.ones(len(ii)), (ii, jj)), shape=(n, n))
    Adj = Adj + Adj.T
    return (sp.diags(np.asarray(Adj.sum(axis=1)).ravel()) - Adj).tocsr()


@dataclass
class FitResult:
    """Per-source results of one linear fit (arrays aligned with the fitted sources)."""

    flux: np.ndarray
    err: np.ndarray
    chi2_red: np.ndarray
    npix: np.ndarray
    blend_frac: np.ndarray
    max_corr: np.ndarray
    valid_frac: np.ndarray
    background: float
    solver: str = ""  # cholmod | superlu | trf_fallback (| none if nothing to fit)
    n_bound: int = 0  # bounded variables held at zero
    # column index of each target's most correlated source (-1: none)
    corr_idx: np.ndarray | None = None
    err_check: float = np.nan  # median local/exact error ratio over the sampled targets


def fit_linear(
    data,
    ivar,
    templates: list,
    roi,
    prior_mu=None,
    prior_ivar=None,
    targets=None,
    nonneg="neighbours_only",
    fit_background=True,
    solver="auto",
    unbounded=None,
    err_mode="local",
    err_check_n=0,
    seed=0,
    bg_mesh=0,
    bg_origin=(0.0, 0.0),
    extra_mu=None,
    extra_ivar=None,
    extra_cap=1.0,
) -> FitResult:
    """data/ivar: 2D arrays (uJy/pix, 1/uJy^2). roi = (x0, x1, y0, y1) half-open pixel box to fit.
    templates: list of Template (None allowed for sources off the image). targets: indices to
    report (default all). unbounded: indices never bounded under nonneg="neighbours_only" (default:
    targets).

    Background (fit_background): one constant over the ROI (bg_mesh=0), or a bilinear surface with
    nodes every bg_mesh pixels on a grid fixed to the image: node k sits at array pixel
    k * bg_mesh - bg_origin (bg_origin = the parent-image coordinates of array pixel (0, 0)), so
    the background at a source depends on nearby pixels and not on where the ROI boundaries are.

    extra_mu/extra_ivar (two-pass prior, products/prior2.py): a second Gaussian prior per source
    (NaN / 0 = none), capped at extra_cap x the source's own data precision in this ROI, multiplied
    into the prior for the solve. Each *target* is then reported with only prior_mu/prior_ivar (its
    own extra prior removed by a rank-1 update of the joint posterior), and its chi2 uses that
    reported flux.
    """
    x0, x1, y0, y1 = roi
    x0, y0 = max(x0, 0), max(y0, 0)
    x1, y1 = min(x1, data.shape[1]), min(y1, data.shape[0])
    W, H = x1 - x0, y1 - y0
    nsrc = len(templates)
    targets = np.arange(nsrc) if targets is None else np.asarray(targets)
    rows, cols, vals = [], [], []
    tot = np.zeros(nsrc)
    for j, t in enumerate(templates):
        if t is None:
            continue
        tot[j] = t.total
        N = t.stamp.shape[0]
        ax0, ax1 = max(t.ix0, x0), min(t.ix0 + N, x1)
        ay0, ay1 = max(t.iy0, y0), min(t.iy0 + N, y1)
        if ax1 <= ax0 or ay1 <= ay0:
            continue
        sub = t.stamp[ay0 - t.iy0 : ay1 - t.iy0, ax0 - t.ix0 : ax1 - t.ix0]
        yy, xx = np.mgrid[ay0:ay1, ax0:ax1]
        rows.append(((yy - y0) * W + (xx - x0)).ravel())
        cols.append(np.full(sub.size, j))
        vals.append(sub.ravel())
    nan = np.full(len(targets), np.nan)
    if not rows:
        return FitResult(
            nan,
            nan,
            nan,
            np.zeros(len(targets), int),
            nan,
            nan,
            nan,
            np.nan,
            "none",
            corr_idx=np.full(len(targets), -1),
        )
    A = sp.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(W * H, nsrc)
    )
    d = data[y0:y1, x0:x1].ravel()
    iv = ivar[y0:y1, x0:x1].ravel()
    ok = iv > 0
    sw = np.sqrt(iv)

    if not fit_background:
        Bg = sp.csr_matrix((W * H, 0))
    elif bg_mesh and bg_mesh > 0:
        Bg, bg_nodes = _bg_mesh_basis(x0, x1, y0, y1, float(bg_mesh), bg_origin)
    else:
        Bg = sp.csr_matrix(np.ones((W * H, 1)))
    nbg = Bg.shape[1]
    ncol = nsrc + nbg
    Aw = sp.diags(sw) @ A
    if nbg:
        Aw = sp.hstack([Aw, sp.diags(sw) @ Bg], format="csr")
    dw = sw * d
    # normal equations  N x = r
    prior_full = np.zeros(ncol)
    mu_full = np.zeros(ncol)
    if prior_ivar is not None:
        prior_full[:nsrc] = prior_ivar
        mu_full[:nsrc] = prior_mu
    AtA = Aw.T @ Aw
    rep_mu = rep_ivp = None
    if extra_ivar is not None and prior_ivar is not None:
        from ..products.prior2 import combine

        dat = np.asarray(AtA.diagonal())[:nsrc]
        lik = np.minimum(np.nan_to_num(np.asarray(extra_ivar, float)), extra_cap * dat)
        rep_mu, rep_ivp = mu_full[:nsrc].copy(), prior_full[:nsrc].copy()
        mu_full[:nsrc], prior_full[:nsrc] = combine(
            rep_mu, rep_ivp, np.asarray(extra_mu, float), lik
        )
    N = (AtA + sp.diags(prior_full)).tocsc()
    r = Aw.T @ dw + prior_full * mu_full
    if (
        nbg > 1
    ):  # weak smoothness prior between adjacent mesh nodes: fixes nodes with no usable pixels
        dnode = N.diagonal()[nsrc:]
        lam = BG_SMOOTH * float(np.median(dnode[dnode > 0])) if (dnode > 0).any() else 1.0
        Lap = _mesh_laplacian(bg_nodes)
        N = (N + sp.block_diag([sp.csr_matrix((nsrc, nsrc)), lam * Lap])).tocsc()
    dead = np.flatnonzero(N.diagonal() <= 0)  # no pixels and no prior: pin at 0
    if len(dead):
        N = (N + sp.csc_matrix((np.ones(len(dead)), (dead, dead)), shape=N.shape)).tocsc()
        r[dead] = 0.0

    mode = nonneg_mode(nonneg)
    bounded = np.zeros(ncol, bool)
    if mode == "all":
        bounded[:nsrc] = True
    elif mode == "neighbours_only":
        bounded[:nsrc] = True
        bounded[targets if unbounded is None else np.asarray(unbounded, int)] = False

    solve_full, name = factorize(N, solver)  # full (unbounded) factor: errors + first solve
    if bounded.any():
        x, nfac, ok_kkt, name_b = solve_bounded(N, r, bounded, solver, full_solve=solve_full)
        name = name_b or name
    else:
        x, ok_kkt = solve_full(r), True
    # sanity: KKT residual on the free set
    free = ~(bounded & (x <= 0))
    g = N @ x - r
    if ok_kkt and np.abs(g[free]).max() > 1e-6 * max(np.abs(r).max(), 1e-300):
        ok_kkt = False
    if not ok_kkt:  # fallback: iterative bounded least squares
        lb = np.where(bounded, 0.0, -np.inf)
        if prior_ivar is not None:
            pj = np.flatnonzero(prior_ivar > 0)
            P = sp.csr_matrix(
                (np.sqrt(prior_ivar[pj]), (np.arange(len(pj)), pj)), shape=(len(pj), ncol)
            )
            Aaug = sp.vstack([Aw, P], format="csr")
            daug = np.concatenate([dw, np.sqrt(prior_ivar[pj]) * prior_mu[pj]])
        else:
            Aaug, daug = Aw, dw
        x = lsq_linear(
            Aaug,
            daug,
            bounds=(lb, np.full(ncol, np.inf)),
            method="trf",
            lsq_solver="lsmr",
            tol=1e-10,
            max_iter=2000,
        ).x
        name = "trf_fallback"
    x = np.where(bounded & (x < 0), 0.0, x)
    flux = x[:nsrc]
    bgpix = Bg @ x[nsrc:] if nbg else np.zeros(W * H)  # background per ROI pixel
    bg = float(np.average(bgpix, weights=iv)) if nbg and iv.sum() > 0 else 0.0
    n_bound = int((bounded & (x <= 0)).sum())

    def exact_var(idx):
        out = np.empty(len(idx))
        for c0 in range(0, len(idx), 256):  # chunk the right-hand sides
            tc = idx[c0 : c0 + 256]
            E = np.zeros((ncol, len(tc)))
            E[tc, np.arange(len(tc))] = 1.0
            out[c0 : c0 + len(tc)] = solve_full(E)[tc, np.arange(len(tc))]
        return out

    var_t = exact_var(targets) if err_mode == "exact" else None
    check_k = np.array([], int)
    if err_mode != "exact" and err_check_n > 0 and len(targets):
        check_k = np.sort(
            np.random.default_rng(seed).choice(
                len(targets), min(err_check_n, len(targets)), replace=False
            )
        )
        var_check = exact_var(targets[check_k])

    # diagnostics per target
    model = A @ flux + bgpix
    resid_w = (d - model) * sw
    N = N.tocsr()
    Acsc = A.tocsc()
    err = np.full(len(targets), np.nan)
    chi = np.full(len(targets), np.nan)
    npix = np.zeros(len(targets), int)
    blend = np.full(len(targets), np.nan)
    mcorr = np.full(len(targets), np.nan)
    cidx = np.full(len(targets), -1)
    vfrac = np.full(len(targets), np.nan)
    out_flux = flux[targets].copy()
    if rep_ivp is not None:
        from ..products.prior2 import revert_own_prior
    for k, i in enumerate(targets):
        s, e = Acsc.indptr[i], Acsc.indptr[i + 1]
        if e == s:
            continue
        r_i, a_i = Acsc.indices[s:e], Acsc.data[s:e]
        good = ok[r_i]
        npix[k] = int(good.sum())
        vfrac[k] = a_i[good].sum() / tot[i] if tot[i] > 0 else np.nan
        # neighbours = columns sharing a row with N[i]
        nb = N.indices[N.indptr[i] : N.indptr[i + 1]]
        nb = np.union1d(nb, [i])
        Nloc = N[nb][:, nb].toarray()
        ii = int(np.flatnonzero(nb == i)[0])
        if var_t is not None:
            err[k] = np.sqrt(max(var_t[k], 0.0))
        else:
            e_i = np.zeros(len(nb))
            e_i[ii] = 1.0
            try:
                err[k] = np.sqrt(max(np.linalg.solve(Nloc, e_i)[ii], 0.0))
            except np.linalg.LinAlgError:
                err[k] = np.sqrt(max(np.linalg.pinv(Nloc)[ii, ii], 0.0))
        f_rep = flux[i]
        if rep_ivp is not None and np.isfinite(err[k]):  # report with the target's own prior only
            fr, er = revert_own_prior(
                flux[i], err[k], mu_full[i], prior_full[i], rep_mu[i], rep_ivp[i]
            )
            f_rep, err[k] = float(fr), float(er)
            out_flux[k] = f_rep
        if npix[k] > 1:
            rw = resid_w[r_i] - sw[r_i] * a_i * (f_rep - flux[i])
            chi[k] = (rw[good] ** 2).sum() / (npix[k] - 1)
        dg = np.sqrt(np.clip(np.diag(Nloc), 1e-300, None))
        C = np.abs(Nloc / np.outer(dg, dg))
        C[ii, ii] = 0
        if len(nb) > 1:
            jj = int(C[ii].argmax())
            mcorr[k] = C[ii, jj]
            cidx[k] = int(nb[jj]) if nb[jj] < nsrc else -1  # -1: the background term
        else:
            mcorr[k] = 0.0
        m_other = model[r_i] - bgpix[r_i] - a_i * flux[i]
        denom = (a_i * (m_other + a_i * flux[i])).sum()
        blend[k] = np.clip((a_i * m_other).sum() / denom, 0, 1) if denom > 0 else np.nan
    err_check = (
        float(np.median(err[check_k] / np.sqrt(np.clip(var_check, 1e-300, None))))
        if len(check_k)
        else np.nan
    )
    return FitResult(
        out_flux, err, chi, npix, blend, mcorr, vfrac, float(bg), name, n_bound, cidx, err_check
    )
