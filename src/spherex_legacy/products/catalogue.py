"""Per-source catalogue: one row per owned source, measurements as arrays.

catalogue.parquet has one row per owned source of the run (every one, measured or not):

  source columns   src_id, brickname, objid, ra, dec, ls_type, is_gaia, gaia_g, maskbits, tile,
                   src_flags (AVOID_FLAGS bits: LS MASKBITS / BRIGHTSTAR / EXTENDED), n_meas,
                   n_good
  measurements     arrays of length n_meas (the source's measurements, in wavelength order):
                   image_idx (row of images.parquet), detector, mjd, wave_um, bw_um, flux_ujy,
                   err_ujy, prior_ujy, info_frac, chi2_red, npix, blend_frac, max_corr,
                   max_corr_id, valid_frac, template_total, x_det, y_det, cal, flag_bits, bin, mask
  binned spectrum  arrays of length n_bins (bins.parquet, the same for every source): bin_wave_um,
                   bin_flux_ujy, bin_err_ujy, bin_n, bin_chi2_red, bin_info_frac, bin_mask

`mask` is True for a measurement not to be used: failed (FLAG_FAILED: non-finite flux or error,
whose values are NaN), any quality flag, or prior-dominated (info_frac < info_frac_min).
`flag_bits` says why.
Missing values: NaN in float arrays, -1 in integer arrays, "" in string arrays. Binned values are
the inverse-variance weighted mean of the measurements without quality flags (prior-dominated ones
included, with their mean info_frac in bin_info_frac); bins with none are NaN / 0 with bin_mask
True.

The file's schema metadata (key b"sxforce") holds the bin table, flag bits, mask rule and units as
JSON. `explode` and `binned` turn the arrays back into long tables.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

SOURCE_COLUMNS = [
    "src_id",
    "brickname",
    "objid",
    "ra",
    "dec",
    "ls_type",
    "is_gaia",
    "gaia_g",
    "maskbits",
    "tile",
]
# measurement arrays: name -> (arrow type, null value)
MEAS_ARRAYS = {
    "image_idx": (pa.int32(), -1),
    "detector": (pa.int8(), -1),
    "mjd": (pa.float64(), np.nan),
    "wave_um": (pa.float32(), np.nan),
    "bw_um": (pa.float32(), np.nan),
    "flux_ujy": (pa.float32(), np.nan),
    "err_ujy": (pa.float32(), np.nan),
    "prior_ujy": (pa.float32(), np.nan),
    "info_frac": (pa.float32(), np.nan),
    "chi2_red": (pa.float32(), np.nan),
    "npix": (pa.int16(), -1),
    "blend_frac": (pa.float32(), np.nan),
    "max_corr": (pa.float32(), np.nan),
    "max_corr_id": (pa.string(), ""),
    "valid_frac": (pa.float32(), np.nan),
    "template_total": (pa.float32(), np.nan),
    "x_det": (pa.float32(), np.nan),
    "y_det": (pa.float32(), np.nan),
    "cal": (pa.float32(), np.nan),
    "flag_bits": (pa.int32(), 0),
    "bin": (pa.int16(), -1),
    "mask": (pa.bool_(), True),
}
BIN_ARRAYS = {
    "wave_um": pa.float32(),
    "flux_ujy": pa.float32(),
    "err_ujy": pa.float32(),
    "n": pa.int16(),
    "chi2_red": pa.float32(),
    "info_frac": pa.float32(),
}
UNITS = {
    "ra": "deg",
    "dec": "deg",
    "mjd": "d",
    "wave_um": "um",
    "bw_um": "um",
    "flux_ujy": "uJy",
    "err_ujy": "uJy",
    "prior_ujy": "uJy",
    "x_det": "pix (0-based parent detector)",
    "y_det": "pix (0-based parent detector)",
    "cal": "applied self-calibration factor",
    "bin_wave_um": "um",
    "bin_flux_ujy": "uJy",
    "bin_err_ujy": "uJy",
}


def _fill(values: np.ndarray, typ, null):
    v = np.asarray(values)
    if pa.types.is_floating(typ):
        v = np.where(np.isfinite(v.astype(float)), v, np.nan)
    elif pa.types.is_integer(typ):
        v = np.where(pd.isna(v), null, v)
    elif pa.types.is_string(typ):
        v = np.where(pd.isna(v), null, v).astype(object)
    arr = pa.array(v, type=typ)
    return arr.combine_chunks() if isinstance(arr, pa.ChunkedArray) else arr


def build(
    meas: pd.DataFrame,
    sources: pd.DataFrame,
    binned: pd.DataFrame,
    bins: pd.DataFrame,
    src_flags: np.ndarray,
    meta: dict,
) -> pa.Table:
    """meas: one row per measurement with MEAS_ARRAYS columns and src_id; sources: one row per
    catalogue source (SOURCE_COLUMNS); binned: long (src_id, bin, wave_um, flux_ujy, err_ujy, n,
    chi2_red, info_frac).
    """
    n = len(sources)
    pos = pd.Index(sources.src_id).get_indexer(meas.src_id)
    if (pos < 0).any():
        raise ValueError(f"{int((pos < 0).sum())} measurements of sources not in the catalogue")
    meas = meas.assign(_pos=pos).sort_values(["_pos", "wave_um", "mjd"], kind="stable")
    counts = np.bincount(meas._pos.to_numpy(), minlength=n)
    offsets = pa.array(np.concatenate([[0], np.cumsum(counts)]).astype(np.int64), pa.int64())
    cols, names = [], []
    for c in SOURCE_COLUMNS:
        if c in sources:
            cols.append(pa.array(sources[c].to_numpy()))
            names.append(c)
    cols += [
        pa.array(np.asarray(src_flags, np.int32)),
        pa.array(counts.astype(np.int32)),
        pa.array(
            np.bincount(
                meas._pos.to_numpy(), weights=~meas["mask"].to_numpy(bool), minlength=n
            ).astype(np.int32)
        ),
    ]
    names += ["src_flags", "n_meas", "n_good"]
    for c, (typ, null) in MEAS_ARRAYS.items():
        cols.append(pa.LargeListArray.from_arrays(offsets, _fill(meas[c].to_numpy(), typ, null)))
        names.append(c)
    nb = len(bins)
    bp = pd.Index(sources.src_id).get_indexer(binned.src_id)
    ok = bp >= 0
    flat = bp[ok] * nb + binned.bin.to_numpy()[ok].astype(int)
    for c, typ in BIN_ARRAYS.items():
        dense = np.zeros(n * nb, np.int16) if c == "n" else np.full(n * nb, np.nan, np.float32)
        dense[flat] = binned[c].to_numpy()[ok]
        cols.append(pa.FixedSizeListArray.from_arrays(pa.array(dense, typ), nb))
        names.append(f"bin_{c}")
    has = np.zeros(n * nb, bool)
    has[flat] = True
    cols.append(pa.FixedSizeListArray.from_arrays(pa.array(~has), nb))
    names.append("bin_mask")
    md = dict(
        meta,
        bins=bins.to_dict("records"),
        units=UNITS,
        null_values={"float": "NaN", "integer": -1, "string": ""},
    )
    return pa.Table.from_arrays(cols, names=names).replace_schema_metadata(
        {b"sxforce": json.dumps(md, default=str)}
    )


def write(table: pa.Table, path: Path):
    """Write a catalogue table to Parquet atomically."""
    tmp = Path(path).with_suffix(".parquet.tmp")
    pq.write_table(table, tmp, row_group_size=5000)
    tmp.replace(path)


def metadata(path) -> dict:
    """Return the ``sxforce`` metadata (config, bins, flags) stored in a catalogue."""
    return json.loads(pq.read_schema(path).metadata[b"sxforce"])


def _table(cat) -> pa.Table:
    if isinstance(cat, (str, Path)):
        return pq.read_table(cat)
    return cat if isinstance(cat, pa.Table) else pa.Table.from_pandas(cat, preserve_index=False)


def explode(cat, columns=None, good_only=False) -> pd.DataFrame:
    """Long table of measurements (src_id + measurement arrays), from a catalogue path or table."""
    t = _table(cat)
    columns = [c for c in (columns or MEAS_ARRAYS) if c in t.column_names]
    first = t.column(columns[0])
    parent = pc.list_parent_indices(first)
    out = pd.DataFrame(
        {"src_id": pc.take(t.column("src_id"), parent).to_numpy(zero_copy_only=False)}
    )
    for c in columns:
        out[c] = pc.list_flatten(t.column(c)).to_numpy(zero_copy_only=False)
    if good_only and "mask" in t.column_names:
        out = out[~pc.list_flatten(t.column("mask")).to_numpy(zero_copy_only=False)].reset_index(
            drop=True
        )
    return out


def binned(cat, keep_empty=False) -> pd.DataFrame:
    """Long table of binned spectra: src_id, bin, then the bin_* arrays (without empty bins by
    default).
    """
    t = _table(cat)
    nb = t.schema.field("bin_flux_ujy").type.list_size
    n = t.num_rows
    out = pd.DataFrame(
        {
            "src_id": np.repeat(t.column("src_id").to_numpy(zero_copy_only=False), nb),
            "bin": np.tile(np.arange(nb, dtype=np.int16), n),
        }
    )
    for c in [*BIN_ARRAYS, "mask"]:
        out[c] = pc.list_flatten(t.column(f"bin_{c}")).to_numpy(zero_copy_only=False)
    return out if keep_empty else out[~out["mask"]].drop(columns="mask").reset_index(drop=True)
