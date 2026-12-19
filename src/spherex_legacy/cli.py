"""sxforce command line."""

from __future__ import annotations

import argparse
import os
import sys

# One BLAS thread per process: stages run several worker processes, and multi-threaded OpenBLAS in
# each of them oversubscribes the cores (lsq_linear's vector norms became ~500x slower). Must be
# set before numpy is imported; worker processes inherit it. Override by exporting the variables.
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

from .config import Config  # noqa: E402  (after the thread env vars)
from .pipeline import stages  # noqa: E402

STEPS = ["prepare", "index", "plan", "fetch", "psf", "phot", "collect"]


def main(argv=None):
    """Entry point of the ``sxforce`` command-line tool."""
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["ls-files"]:  # own options: see `sxforce ls-files -h`
        from .catalog.ls_files import main as ls_files_main

        ls_files_main(argv[1:], prog="sxforce ls-files")
        return
    ap = argparse.ArgumentParser(
        prog="sxforce",
        description=__doc__,
        epilog="sxforce ls-files -h: find/download the Legacy Surveys files covering targets",
    )
    ap.add_argument(
        "command",
        choices=STEPS
        + ["run", "prior2", "wings", "collections", "coverage", "run-all", "ls-files"],
    )
    ap.add_argument("-c", "--config", default="config/example.yaml")
    ap.add_argument("--show-columns", action="store_true", help="index: print raw archive columns")
    ap.add_argument(
        "--qa", action="store_true", help="psf: also write before/after PSF QA PNGs (work/psf_qa)"
    )
    ap.add_argument(
        "--qa-only", action="store_true", help="psf: only make QA PNGs from existing corrections"
    )
    ap.add_argument(
        "--qa-n", type=int, default=None, help="psf: number of exposures in QA (default psf_qa_n)"
    )
    ap.add_argument(
        "--plot", action="store_true", help="coverage: also write <workdir>/coverage.png"
    )
    ap.add_argument(
        "--force",
        action="store_true",
        help="psf: recompute corrections even if up to date; phot: redo images already measured",
    )
    ap.add_argument(
        "--limit", type=int, default=None, help="run: only this many images (evenly spaced; tests)"
    )
    ap.add_argument(
        "--images", default=None, help="run: file with image_ids to process (one per line)"
    )
    ap.add_argument(
        "--pass",
        dest="pass_",
        type=int,
        default=1,
        choices=[1, 2],
        help="phot: pass 1 (LS-SED prior) or 2 (two-pass prior; builds prior_pass1.parquet if "
        "missing)",
    )
    ap.add_argument("--n-images", type=int, default=200, help="wings: images to measure")
    ap.add_argument(
        "--out", default=None, help="wings: output CSV (default <workdir>/psf_wings.csv)"
    )
    a = ap.parse_args(argv)
    cfg = Config.from_yaml(a.config)
    if a.command == "collections":
        from .archive.index import list_collections

        print(list_collections())
        return
    if a.command == "coverage":
        from .products.coverage import report

        print(report(cfg, plot=a.plot))
        return
    if a.command == "wings":
        from .psf.wing_measure import measure

        measure(cfg, a.n_images, a.out)
        return
    todo = STEPS if a.command == "run-all" else [a.command]  # run-all: staged; `run`: streaming
    for s in todo:
        print(f"== {s}")
        if s == "index":
            stages.index(cfg, a.show_columns)
        elif s == "psf":
            stages.psf(cfg, qa=a.qa, qa_only=a.qa_only, qa_n=a.qa_n, force=a.force)
        elif s == "phot":
            stages.phot(cfg, force=a.force, pass_=a.pass_)
        elif s == "run":
            ims = [x.strip() for x in open(a.images) if x.strip()] if a.images else None
            stages.run(cfg, limit=a.limit, images=ims, force=a.force)
        elif s == "prior2":
            stages.prior2_stage(cfg, rebuild=a.force)
        elif s == "collect":
            stages.collect_stage(cfg)
        else:
            getattr(stages, s)(cfg)


if __name__ == "__main__":
    main()
