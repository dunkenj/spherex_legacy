"""Per-measurement results -> per-source spectra."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

MEAS_COLUMNS = ["src_id", "target_row", "tile", "image_id", "obs_id", "mjd", "detector", "wave_um", "bw_um", "wave_src",
                "flux_ujy", "err_ujy", "chi2_red", "npix", "blend_frac", "max_corr", "valid_frac",
                "background_ujy", "psf_mode", "psf_scale", "template_total", "solver", "n_bound", "version"]
# template_total: sum of the target's unit-flux template over its stamp (fraction of the source's
# light on the stamp, ~1 for compact sources; < 1 only for light genuinely outside the stamp).


def write_measurements(df: pd.DataFrame, outdir: Path, name: str):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    tmp = outdir / f".{name}.parquet.tmp"            # atomic: an interrupted write leaves no partial file
    df.to_parquet(tmp, index=False)
    tmp.replace(outdir / f"{name}.parquet")


def collect(meas_dir: Path, out_path: Path) -> pd.DataFrame:
    files = sorted(Path(meas_dir).glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No measurement files in {meas_dir}")
    frames = [pd.read_parquet(f) for f in files]
    stale = [f.name for f, d in zip(files, frames) if "image_id" not in d]
    if stale:
        print(f"WARNING: ignoring {len(stale)} measurement file(s) from the old obs_id-keyed schema "
              f"(e.g. {stale[0]}); rerun `sxforce phot` for those exposures")
    frames = [d for d in frames if "image_id" in d]
    if not frames:
        raise FileNotFoundError("No measurement files with the current schema; run `sxforce phot`")
    df = pd.concat(frames, ignore_index=True)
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
