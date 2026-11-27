# ground reaction forces with OpenGRF (MATLAB)

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import Config

MATLAB_DIR = Path(__file__).resolve().parent / "matlab"
OS46_RENAMES = [(r"\.setLocation\(", ".set_location("), (r"\.getLocation\b", ".get_location"),
                (r"'\\_ForceReporter_forces\.sto'", "'_ForceReporter_forces.sto'")]
CONTACT_BODIES = dict(CalcnRight="calcn_r", CalcnLeft="calcn_l", ToesRight="toes_r", ToesLeft="toes_l",
                      HandRight="hand_r", HandLeft="hand_l")


@dataclass
class OpenGRFSetup:
    matlab: str
    opengrf_dir: Path
    lp64_dir: Path | None = None

    @classmethod
    def from_env(cls) -> OpenGRFSetup:
        if "OPENGRF_DIR" not in os.environ:
            raise RuntimeError("set OPENGRF_DIR to OpenGRF's MATLAB folder (see README, 'Ground reaction forces')")
        lp64 = os.environ.get("OPENGRF_LP64")
        return cls(os.environ.get("MATLAB", "matlab"), Path(os.environ["OPENGRF_DIR"]), Path(lp64) if lp64 else None)


# patch OpenGRF for the OpenSim 4.6 API
def prepare_opengrf(src: Path, dst: Path) -> Path:
    dst.mkdir(parents=True, exist_ok=True)
    for f in Path(src).glob("*.m"):
        text = f.read_text(errors="replace")
        for old, new in OS46_RENAMES:
            text = re.sub(old, new, text)
        (dst / f.name).write_text(text)
    return dst


# run OpenGRF on the IK solution
def run_opengrf(model: Path, mot: Path, out_dir: Path, config: Config, setup: OpenGRFSetup) -> Path:
    from .io import read_mot

    out_dir = Path(out_dir).resolve()
    opengrf = prepare_opengrf(setup.opengrf_dir, out_dir / "opengrf_os46")
    # OpenGRF writes its outputs next to the IK file
    mot = Path(shutil.copy(mot, out_dir / Path(mot).name))
    # the contact spheres are calibrated inside this window
    t = read_mot(mot).index.to_numpy(float)
    start, end = config.grf_window_s or (t[0] + config.grf_margin_s, t[-1] - config.grf_margin_s)
    plane = [0.0, 0.0, 0.0]
    cfg = dict(OpenGRFDir=str(opengrf), ModelPath=str(Path(model).resolve()), IKPath=str(Path(mot).resolve()),
               ExternalForceSetupPath="", TimeStart=float(start), TimeEnd=float(end),
               PenetrationMM=config.penetration_mm, Ground_R_Foot_T_A=plane, Ground_R_Foot_T_B=plane, Ground_L_Foot_T_A=plane,
               Ground_L_Foot_T_B=plane, Ground_R_Hand_T=plane, Ground_L_Hand_T=plane, x_angle=0, z_angle=-np.pi / 2,
               AutoFreq=False, Freq=config.opengrf_filter_hz, ContactBodies=CONTACT_BODIES)
    cfg_file = out_dir / "opengrf_cfg.json"
    cfg_file.write_text(json.dumps(cfg, indent=1))
    env = dict(os.environ)
    if setup.lp64_dir:
        env["LD_LIBRARY_PATH"] = str(setup.lp64_dir)
    t0 = time.time()
    with open(out_dir / "matlab.log", "w") as log:
        p = subprocess.run([setup.matlab, "-batch", f"addpath('{MATLAB_DIR}'); run_opengrf('{cfg_file}')"],
                           stdout=log, stderr=subprocess.STDOUT, cwd=out_dir, env=env)
    if p.returncode:
        raise RuntimeError(f"OpenGRF failed after {time.time() - t0:.0f} s, see {out_dir / 'matlab.log'}")
    result = json.loads((out_dir / "opengrf_result.json").read_text())
    grf = out_dir / "grf.mot"
    shutil.copy(result["PredictedGRFFile"], grf)
    return grf
