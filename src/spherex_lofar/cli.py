"""sxforce command line."""
from __future__ import annotations

import argparse

from .config import Config
from .pipeline import stages

STEPS = ["prepare", "index", "plan", "fetch", "psf", "phot", "collect"]


def main(argv=None):
    ap = argparse.ArgumentParser(prog="sxforce", description=__doc__)
    ap.add_argument("command", choices=STEPS + ["collections", "run-all"])
    ap.add_argument("-c", "--config", default="config/example.yaml")
    ap.add_argument("--show-columns", action="store_true", help="index: print raw archive columns")
    ap.add_argument("--qa", action="store_true", help="psf: also write before/after PSF QA PNGs (work/psf_qa)")
    ap.add_argument("--qa-only", action="store_true", help="psf: only make QA PNGs from existing corrections")
    ap.add_argument("--qa-n", type=int, default=None, help="psf: number of exposures in QA (default psf_qa_n)")
    ap.add_argument("--force", action="store_true", help="psf: recompute corrections even if up to date")
    a = ap.parse_args(argv)
    cfg = Config.from_yaml(a.config)
    if a.command == "collections":
        from .archive.index import list_collections
        print(list_collections())
        return
    todo = STEPS if a.command == "run-all" else [a.command]
    for s in todo:
        print(f"== {s}")
        if s == "index":
            stages.index(cfg, a.show_columns)
        elif s == "psf":
            stages.psf(cfg, qa=a.qa, qa_only=a.qa_only, qa_n=a.qa_n, force=a.force)
        elif s == "collect":
            stages.collect_stage(cfg)
        else:
            getattr(stages, s)(cfg)


if __name__ == "__main__":
    main()
