"""Per-measurement results -> per-source spectra."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

MEAS_COLUMNS = ["src_id", "target_row", "tile", "obs_id", "mjd", "detector", "wave_um", "bw_um",
                "flux_ujy", "err_ujy", "chi2_red", "npix", "blend_frac", "max_corr", "valid_frac",
                "background_ujy", "psf_mode", "psf_scale", "version"]


def write_measurements(df: pd.DataFrame, outdir: Path, name: str):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(outdir / f"{name}.parquet", index=False)


def collect(meas_dir: Path, out_path: Path) -> pd.DataFrame:
    files = sorted(Path(meas_dir).glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No measurement files in {meas_dir}")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df = df.sort_values(["src_id", "wave_um"]).reset_index(drop=True)
    df.to_parquet(out_path, index=False)
    return df


class Spectrum:
    """Convenience view of one source's measurements."""
    def __init__(self, df: pd.DataFrame, src_id: str):
        self.table = df[df.src_id == src_id].sort_values("wave_um")

    def arrays(self, max_blend: float = 1.0, max_chi2: float = float("inf")):
        t = self.table
        t = t[(t.blend_frac.fillna(0) <= max_blend) & (t.chi2_red.fillna(0) <= max_chi2)]
        return t.wave_um.values, t.flux_ujy.values, t.err_ujy.values
