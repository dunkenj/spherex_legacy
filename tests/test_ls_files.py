import hashlib
import json

import numpy as np
import pandas as pd
import pytest
from astropy.table import Table

from spherex_legacy.catalog import ls_files as L
from spherex_legacy.catalog.ls_io import build_model
from spherex_legacy.config import Config
from spherex_legacy.footprint.tiling import TileGrid


def _brute(ra, dec, ra1, ra2, dec1, dec2, n=400):
    """Minimum distance to a densely sampled rectangle boundary (or 0 inside)."""
    w = (ra2 - ra1) % 360 if ra2 - ra1 < 360 else 360.0
    t = np.linspace(0, 1, n)
    bra = np.r_[ra1 + w * t, ra1 + w * t, np.full(n, ra1), np.full(n, ra1 + w)]
    bdec = np.r_[
        np.full(n, dec1), np.full(n, dec2), dec1 + (dec2 - dec1) * t, dec1 + (dec2 - dec1) * t
    ]
    inside = ((ra - ra1) % 360 <= w) and dec1 <= dec <= dec2
    return 0.0 if inside else float(L._sep(ra, dec, bra, bdec).min())


def test_rect_distance_matches_brute_force():
    rng = np.random.default_rng(1)
    for _ in range(300):
        dec1 = rng.uniform(-85, 80)
        dec2 = min(dec1 + rng.uniform(0.1, 6), 89.9)
        ra1 = rng.uniform(0, 360)
        ra2 = (ra1 + rng.uniform(0.1, 12)) % 360  # some wrap through 0
        ra = (ra1 + rng.uniform(-20, 30)) % 360
        dec = np.clip(rng.uniform(dec1 - 10, dec2 + 10), -89.9, 89.9)
        exact = float(L.rect_distance(ra, dec, ra1, ra2, dec1, dec2))
        brute = _brute(ra, dec, ra1, ra2, dec1, dec2)
        # brute samples the boundary: never below the exact distance, and close to it
        assert exact <= brute + 1e-9
        assert brute - exact < 0.02 * (ra2 - ra1) % 360 + 0.01


def test_rect_distance_polar_cap_and_inside():
    assert L.rect_distance(10.0, 89.95, 0.0, 360.0, 89.875, 90.0) == 0.0
    assert L.rect_distance(5.0, 0.5, 4.0, 6.0, 0.0, 1.0) == 0.0
    # due south of a box: distance along the meridian
    assert abs(L.rect_distance(5.0, -1.0, 4.0, 6.0, 0.0, 1.0) - 1.0) < 1e-9


def test_rects_touching_agrees_with_rect_distance():
    rng = np.random.default_rng(2)
    rects = pd.DataFrame({"ra1": rng.uniform(0, 350, 200), "dec1": rng.uniform(-60, 55, 200)})
    rects["ra2"] = rects.ra1 + 0.25
    rects["dec2"] = rects.dec1 + 0.25
    circ = pd.DataFrame(
        {
            "ra": rng.uniform(0, 360, 50),
            "dec": rng.uniform(-60, 60, 50),
            "r": rng.uniform(0.1, 8, 50),
        }
    )
    hit = L.rects_touching(circ, rects)
    d = L.rect_distance(
        circ.ra.to_numpy()[:, None],
        circ.dec.to_numpy()[:, None],
        rects.ra1.to_numpy()[None],
        rects.ra2.to_numpy()[None],
        rects.dec1.to_numpy()[None],
        rects.dec2.to_numpy()[None],
    )
    assert np.array_equal(hit, (d <= circ.r.to_numpy()[:, None]).any(0))


def test_sweep_rect():
    assert L.sweep_rect("sweep-000m005-010p000.fits") == (0.0, 10.0, -5.0, 0.0)
    assert L.sweep_rect("sweep-355p030-360p035.fits") == (355.0, 360.0, 30.0, 35.0)
    assert L.sweep_rect("sweep-000m005-010p000-pz.fits") is None


def test_load_targets_column_names(tmp_path):
    p = tmp_path / "t.csv"
    p.write_text("# comment\nRA_deg,DEJ2000,radius_arcsec\n10.5,-3.0,36\n370.0,2.0,0\n")
    t = L.load_targets(p)
    assert np.allclose(t.ra, [10.5, 10.0]) and np.allclose(t.r, [0.01, 0.0])
    q = tmp_path / "u.csv"
    q.write_text("ra dec\n1 2\n")
    assert np.allclose(L.load_targets(q, radius_arcsec=5).r, 5 / 3600)


def test_tiles_for_circles_covers_rim():
    grid = TileGrid(256)
    t = pd.DataFrame({"ra": [150.0], "dec": [2.0], "r": [0.4]})
    tiles = L.tiles_for_circles(grid, t)
    # every point within the circle lies in a selected tile
    rng = np.random.default_rng(3)
    lon, lat = L._offset(
        150.0, 2.0, 0.4 * np.sqrt(rng.uniform(0, 1, 4000)), rng.uniform(0, 2 * np.pi, 4000)
    )
    assert np.isin(grid.tile_of(lon, lat), tiles).all()


# ---------------------------------------------------------------------- a fake legacysurvey tree
def _fake_tree(root, release="dr9"):
    """Bricks on a 0.25 deg grid over RA 150-155, Dec 30-35 (Galactic b > 0): north tractor
    files from Dec 32, south ones everywhere; two sweeps per region."""
    ra1 = np.arange(150, 155, 0.25)
    dec1 = np.arange(30, 35, 0.25)
    R, D = np.meshgrid(ra1, dec1)
    names = [
        f"{int(round((r + 0.125) * 10)):04d}p{int(round((d + 0.125) * 10)):03d}"
        for r, d in zip(R.ravel(), D.ravel(), strict=True)
    ]
    t = Table(
        {
            "BRICKNAME": names,
            "RA1": R.ravel(),
            "RA2": R.ravel() + 0.25,
            "DEC1": D.ravel(),
            "DEC2": D.ravel() + 0.25,
        }
    )
    (root / release).mkdir(parents=True)
    t.write(root / release / "survey-bricks.fits.gz")
    for reg in ("north", "south"):
        by_dir = {}
        for n, d in zip(names, D.ravel(), strict=True):
            if reg == "north" and d < 32.0:
                continue
            by_dir.setdefault(n[:3], []).append(n)
        for rrr, ns in by_dir.items():
            dd = root / release / reg / "tractor" / rrr
            dd.mkdir(parents=True)
            lines = []
            for n in ns:
                f = dd / f"tractor-{n}.fits"
                f.write_bytes(b"x" * 100)
                lines.append(f"{hashlib.sha256(b'x' * 100).hexdigest()}  {f.name}")
            (dd / f"legacysurvey_{release}_{reg}_tractor_{rrr}.sha256sum").write_text(
                "\n".join(lines)
            )
        sd = root / release / reg / "sweep" / "9.0"
        sd.mkdir(parents=True)
        lines = []
        for n in ("sweep-150p030-160p035.fits", "sweep-150p035-160p040.fits"):
            (sd / n).write_bytes(b"y" * 1000)
            lines.append(f"{hashlib.sha256(b'y' * 1000).hexdigest()}  {n}")
        (sd / f"legacysurvey_{release}_{reg}_sweep_9.0.sha256sum").write_text("\n".join(lines))


def test_find_bricks_and_sweeps_local_tree(tmp_path):
    _fake_tree(tmp_path / "ls")
    arc = L.Archive(tmp_path / "ls", tmp_path / "dl")
    grid = TileGrid(256)
    targets = pd.DataFrame({"ra": [152.5], "dec": [31.0], "r": [0.0]})  # south only
    sel = L.selection(grid, 60.0, targets=targets)
    m = L.find(arc, "dr9", sel, "bricks", log=lambda *a: None)
    assert m["kind"] == "bricks" and m["n_uncovered"] == 0
    assert {f["region"] for f in m["files"]} == {"south"}
    # exactly the bricks within reach of the owned tile(s)
    bricks = L.brick_table(arc, "dr9")
    hit = L.rects_touching(sel.circles, bricks)
    assert sorted(f["rel"].split("-")[-1][:-5] for f in m["files"]) == sorted(
        bricks.brickname[hit]
    )
    assert all(f["path"].startswith(str(tmp_path / "ls")) for f in m["files"])  # read in place
    # auto: one sweep (1000 B) beats several bricks (100 B each)
    m = L.find(arc, "dr9", sel, "auto", log=lambda *a: None)
    assert m["kind"] == "sweeps" and [f["rel"].rsplit("/", 1)[1] for f in m["files"]] == [
        "sweep-150p030-160p035.fits"
    ]


def test_find_near_boundary_uses_both_regions(tmp_path):
    _fake_tree(tmp_path / "ls")
    arc = L.Archive(tmp_path / "ls", tmp_path / "dl")
    targets = pd.DataFrame({"ra": [152.5], "dec": [32.4], "r": [0.0]})
    sel = L.selection(TileGrid(256), 60.0, targets=targets)
    m = L.find(arc, "dr9", sel, "bricks", log=lambda *a: None)
    assert {f["region"] for f in m["files"]} == {"north", "south"}
    m = L.find(arc, "dr9", sel, "bricks", region="south", log=lambda *a: None)
    assert {f["region"] for f in m["files"]} == {"south"}
    with pytest.raises(ValueError):
        L.find(arc, "dr10", sel, "bricks", region="north", log=lambda *a: None)


def test_plain_mode_pad(tmp_path):
    _fake_tree(tmp_path / "ls")
    arc = L.Archive(tmp_path / "ls", tmp_path / "dl")
    targets = pd.DataFrame({"ra": [152.6], "dec": [31.1], "r": [0.0]})
    sel = L.selection(TileGrid(256), 60.0, targets=targets, pad_arcsec=1.0)
    m = L.find(arc, "dr9", sel, "bricks", log=lambda *a: None)
    assert [f["rel"].rsplit("/", 1)[1] for f in m["files"]] == ["tractor-1526p311.fits"]


class _Resp:
    def __init__(self, data, status=200):
        self.data, self.status_code, self.ok = data, status, status < 400
        self.content = data
        self.headers = {"Content-Length": str(len(data))}

    def raise_for_status(self):
        if not self.ok:
            raise OSError(self.status_code)

    def iter_content(self, n):
        for i in range(0, len(self.data), n):
            yield self.data[i : i + n]

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class _Session:
    def __init__(self, files):
        self.files, self.calls = files, []

    def get(self, url, **kw):
        self.calls.append(url)
        key = url.split("/root/", 1)[1]
        return _Resp(self.files[key]) if key in self.files else _Resp(b"", 404)

    def head(self, url, **kw):
        return self.get(url)


def test_download_checks_sha256(tmp_path):
    data = b"z" * 3000
    files = {"dr9/south/tractor/000/tractor-0001p000.fits": data}
    arc = L.Archive("https://example.org/root", tmp_path / "dl", workers=2)
    arc._session = _Session(files)
    rel = "dr9/south/tractor/000/tractor-0001p000.fits"
    man = {
        "files": [
            {
                "rel": rel,
                "region": "south",
                "sha256": hashlib.sha256(data).hexdigest(),
                "path": str(arc.local(rel)),
            }
        ]
    }
    L.download(arc, man, log=lambda *a: None)
    assert (tmp_path / "dl" / rel).read_bytes() == data
    n = len(arc._session.calls)
    L.download(arc, man, log=lambda *a: None)  # present: not fetched again
    assert len(arc._session.calls) == n
    man["files"][0]["sha256"] = "0" * 64
    (tmp_path / "dl" / rel).unlink()
    with pytest.raises(OSError, match="SHA-256"):
        L.download(arc, man, log=lambda *a: None)
    assert not (tmp_path / "dl" / rel).exists()
    assert not list((tmp_path / "dl").rglob("*.part"))


def _cat(path, ra, dec, brick):
    n = len(ra)
    Table(
        {
            "brickname": [brick] * n,
            "objid": np.arange(n),
            "ra": ra,
            "dec": dec,
            "type": ["PSF"] * n,
            "brick_primary": [True] * n,
            "flux_g": np.ones(n),
            "flux_r": np.ones(n),
            "flux_z": np.ones(n),
        }
    ).write(path)


def test_build_model_mixed_regions_keeps_own_region(tmp_path):
    # the same brick processed in both regions straddles Dec 32.375 (b > 0 at RA 120)
    dec = np.array([32.2, 32.3, 32.45, 32.5])
    _cat(tmp_path / "n.fits", np.full(4, 120.0), dec, "1200p323")
    _cat(tmp_path / "s.fits", np.full(4, 120.0), dec, "1200p323")
    files = {str(tmp_path / "n.fits"): "north", str(tmp_path / "s.fits"): "south"}
    m = build_model(list(files), "dr9", file_regions=files)
    assert len(m) == 4 and m.src_id.is_unique
    m1 = build_model(
        [str(tmp_path / "n.fits")], "dr9", file_regions={str(tmp_path / "n.fits"): "north"}
    )
    assert len(m1) == 4  # one region only: no cut


def test_owned_mask_tiles_and_targets():
    cfg = Config(ls_cone=[150.0, 2.0, 0.01])
    sel = L.config_selection(cfg)
    grid = TileGrid(cfg.tile_nside)
    ra = np.array([150.0, 150.005, 150.1, 151.5])
    model = pd.DataFrame({"ra": ra, "dec": np.full(4, 2.0), "owned": True})
    model["tile"] = grid.tile_of(model.ra, model.dec)
    in_tiles = L.owned_mask(cfg, model, sel)
    assert in_tiles[0] and in_tiles[1] and not in_tiles[3]
    cfg.ls_owned = "targets"
    assert list(L.owned_mask(cfg, model, sel)) == [True, True, False, False]


def test_config_manifest_reused(tmp_path, monkeypatch):
    _fake_tree(tmp_path / "ls")
    cfg = Config(
        workdir=str(tmp_path / "work"),
        ls_release="dr9",
        ls_root=str(tmp_path / "ls"),
        ls_cone=[152.5, 31.0, 0.0],
        ls_files="bricks",
    )
    out = L.ensure_local(cfg, log=lambda *a: None)
    assert out and all(r == "south" for _, r in out)
    man = json.loads((cfg.work / L.MANIFEST).read_text())
    assert man["kind"] == "bricks"
    calls = []
    monkeypatch.setattr(L, "run_config", lambda *a, **k: calls.append(1))
    assert L.ensure_local(cfg, log=lambda *a: None) == out and not calls
