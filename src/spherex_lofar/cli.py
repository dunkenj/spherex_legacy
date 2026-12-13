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
        elif s == "collect":
            stages.collect_stage(cfg)
        else:
            getattr(stages, s)(cfg)


if __name__ == "__main__":
    main()
