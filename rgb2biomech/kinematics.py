# scaling and inverse kinematics with Pose2Sim

from __future__ import annotations

import contextlib
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

# Pose2Sim COCO-17 setup + RHip fix + foot markers
SETUP_DIR = Path(__file__).resolve().parent / "data" / "opensim_setup"


@dataclass
class IKResult:
    mot: Path
    model: Path
    marker_rms_median_m: float


# redirect Pose2Sim / OpenSim console output to a file
@contextlib.contextmanager
def _console_to(path: Path):
    sys.stdout.flush()
    sys.stderr.flush()
    saved = [os.dup(1), os.dup(2)]
    with open(path, "w") as f, contextlib.redirect_stdout(f), contextlib.redirect_stderr(f):
        os.dup2(f.fileno(), 1)
        os.dup2(f.fileno(), 2)
        try:
            yield
        except Exception as e:
            raise RuntimeError(f"Pose2Sim failed, see {path}") from e
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            os.dup2(saved[0], 1)
            os.dup2(saved[1], 2)
            for fd in saved:
                os.close(fd)


# Pose2Sim config for one person from a .trc file
def _config(fps: float, n_frames: int, mass: float, height, filter_hz: float, project: Path) -> dict:
    import Pose2Sim
    import rtoml
    from Pose2Sim.Pose2Sim import recursive_update

    cfg = rtoml.load(Path(Pose2Sim.__file__).resolve().parent / "Demo_SinglePerson" / "Config.toml")
    return recursive_update(cfg, {
        "project": {"project_dir": str(project), "multi_person": False, "frame_rate": fps, "frame_range": "auto",
                    "participant_height": height, "participant_mass": mass},
        "pose": {"pose_model": "COCO_17", "display_detection": False},
        "synchronization": {"synchronization_gui": False, "display_sync_plots": False},
        "triangulation": {"min_chunk_size": max(3, min(10, n_frames // 3)), "make_c3d": False},
        "filtering": {"display_figures": False, "save_filt_plots": False, "type": "butterworth", "make_c3d": False,
                      "butterworth": {"cut_off_frequency": filter_hz, "order": 4}},
        "kinematics": {"use_augmentation": False, "filter_ik": False},
    })


# filter markers, scale the model and solve IK
def run_ik(markers: np.ndarray, names: list[str], fps: float, mass: float, height, out_dir: Path,
           filter_hz: float) -> IKResult:
    if not np.isfinite(markers).all():
        raise ValueError("markers contain NaN; fill the gaps first")
    project = Path(out_dir).resolve()
    shutil.rmtree(project, ignore_errors=True)
    (project / "pose-3d").mkdir(parents=True)
    (project / "videos").mkdir()
    steps = ("poseEstimation", "personAssociation", "triangulation", "filtering", "markerAugmentation", "kinematics")
    with _console_to(project / "console.log"):
        import rtoml
        from Pose2Sim import Pose2Sim as p2s
        from Pose2Sim import kinematics as p2s_kinematics
        from Pose2Sim.triangulation import make_trc

        # run only filtering and kinematics
        cfg = _config(fps, len(markers), mass, height, filter_hz, project)
        (project / "Config.toml").write_text(rtoml.dumps(cfg, pretty=True))
        p2s_kinematics.get_opensim_setup_dir = lambda: SETUP_DIR
        make_trc(cfg, pd.DataFrame(markers.reshape(len(markers), -1)), names)
        p2s.runAll(cfg, do_calibration=False, do_synchronization=False,
                   **{f"do_{s}": s in ("filtering", "kinematics") for s in steps})
    mot = next((project / "kinematics").glob("*.mot"))
    errors = pd.read_csv(next((project / "kinematics").glob("*marker_errors.sto")), sep="\t", skiprows=6)
    return IKResult(mot, mot.with_suffix(".osim"), float(errors["marker_error_RMS"].median()))
