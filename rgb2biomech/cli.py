# command line interface

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from .config import Config
from .pipeline import STAGES, run_pipeline


# re-run with OPENSIM_LIB_DIR on LD_LIBRARY_PATH
def _ensure_opensim() -> None:
    lib = os.environ.get("OPENSIM_LIB_DIR")
    if not lib or lib in os.environ.get("LD_LIBRARY_PATH", "").split(":"):
        return
    os.environ["LD_LIBRARY_PATH"] = ":".join(filter(None, [lib, os.environ.get("LD_LIBRARY_PATH")]))
    os.execv(sys.executable, [sys.executable, "-m", "rgb2biomech", *sys.argv[1:]])


# parse arguments and run the pipeline
def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="rgb2biomech", description="Multi-view RGB -> joint angles, GRF and joint moments.")
    sub = ap.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run the pipeline on a session folder")
    run.add_argument("session", type=Path, help="folder with session.json and images/<camera>/")
    run.add_argument("-o", "--out", type=Path, required=True, help="output folder")
    run.add_argument("--stages", nargs="+", choices=STAGES, default=list(STAGES))
    run.add_argument("--no-grf", action="store_true", help="stop after the joint angles (no MATLAB needed)")
    run.add_argument("--config", type=Path, help="JSON file overriding Config fields")
    run.add_argument("--force", action="store_true", help="recompute stages whose outputs exist")
    a = ap.parse_args(argv)
    _ensure_opensim()
    stages = [s for s in a.stages if not (a.no_grf and s in ("grf", "dynamics"))]
    run_pipeline(a.session, a.out, Config.load(a.config) if a.config else Config(), tuple(stages), a.force)


if __name__ == "__main__":
    main()
