# detect -> sync -> triangulate -> kinematics -> grf -> dynamics

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import numpy as np

from .config import Config
from .session import Session

STAGES = ("detect", "sync", "triangulate", "kinematics", "grf", "dynamics")


# run the pipeline on a session folder
def run_pipeline(session_dir: str | Path, out_dir: str | Path, config: Config | None = None,
                 stages: tuple[str, ...] = STAGES, force: bool = False, log=print) -> dict:
    config = config or Config()
    session = Session.load(session_dir, config.sync_tolerance_s)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(config.to_dict(), indent=1))
    summary_file = out / "summary.json"
    summary = json.loads(summary_file.read_text()) if summary_file.exists() else {}
    summary.update(session=str(Path(session_dir).resolve()), frames=session.n_frames, fps=session.fps,
                   cameras=[c.name for c in session.cameras], timestamps=session.timestamp_report)
    for stage in STAGES:
        if stage not in stages:
            continue
        t0 = time.time()
        result = STAGE_FUNCTIONS[stage](session, out, config, force, log)
        summary[stage] = dict(result, seconds=round(time.time() - t0, 1))
        summary_file.write_text(json.dumps(summary, indent=1))
        log(f"[{stage}] done in {summary[stage]['seconds']:.0f} s")
    return summary


def _detect(session: Session, out: Path, config: Config, force: bool, log) -> dict:
    from .detect import Detections, detect_session

    path = out / "detections.npz"
    det = Detections.load(path) if path.exists() and not force else detect_session(session, config, log)
    det.save(path)
    return dict(person_found_frac={c: float(np.isfinite(det.box[i, :, 0]).mean()) for i, c in enumerate(det.cameras)})


def _sync(session: Session, out: Path, config: Config, force: bool, log) -> dict:
    from .detect import Detections
    from .sync import check_frame_offsets

    result = check_frame_offsets(session, Detections.load(out / "detections.npz"), config)
    for name, r in result["cameras"].items():
        if r["status"] != "ok":
            message = f"[sync] camera {name}: {r['status']} (best shift {r.get('best_shift_frames')} frames, {r})"
            if r["status"] == "offset" and config.sync_strict:
                raise RuntimeError(message)
            log(message)
    return result


def _triangulate(session: Session, out: Path, config: Config, force: bool, log) -> dict:
    from .detect import Detections
    from .triangulate import MARKERS, fill_gaps, triangulate_session

    det = Detections.load(out / "detections.npz")
    raw = triangulate_session(session, det, config)
    filled = fill_gaps(raw)
    np.savez(out / "markers.npz", names=np.array(MARKERS), raw=raw, filled=filled, times=session.times)
    seen = {n: float(np.isfinite(raw[:, i, 0]).mean()) for i, n in enumerate(MARKERS)}
    missing = [n for i, n in enumerate(MARKERS) if not np.isfinite(filled[:, i]).all()]
    if missing:
        raise RuntimeError(f"markers never triangulated in >= 2 frames: {missing}")
    return dict(triangulated_frac=seen)


def _kinematics(session: Session, out: Path, config: Config, force: bool, log) -> dict:
    from .kinematics import run_ik

    if (out / "joint_angles.mot").exists() and not force:
        return dict(skipped="exists")
    with np.load(out / "markers.npz") as m:
        names, filled = [str(n) for n in m["names"]], m["filled"]
    ik = run_ik(filled, names, session.fps, session.mass_kg, session.height_m, out / "kinematics", config.marker_filter_hz)
    shutil.copy(ik.mot, out / "joint_angles.mot")
    shutil.copy(ik.model, out / "model_scaled.osim")
    return dict(marker_rms_median_m=ik.marker_rms_median_m)


def _grf(session: Session, out: Path, config: Config, force: bool, log) -> dict:
    from .frames import grf_to_world
    from .grf import OpenGRFSetup, run_opengrf
    from .io import read_mot, write_mot

    if (out / "grf" / "grf.mot").exists() and not force:
        return dict(skipped="exists")
    log("[grf] OpenGRF (MATLAB) can take tens of minutes")
    grf = run_opengrf(out / "model_scaled.osim", out / "joint_angles.mot", out / "grf", config, OpenGRFSetup.from_env())
    table = read_mot(grf)
    write_mot(out / "grf" / "grf_world.mot", grf_to_world(table), in_degrees=False, name="grf_world")
    return dict(window_s=[float(table.index[0]), float(table.index[-1])])


def _dynamics(session: Session, out: Path, config: Config, force: bool, log) -> dict:
    from .dynamics import inverse_dynamics, model_mass

    if (out / "dynamics" / "joint_moments.sto").exists() and not force:
        return dict(skipped="exists")
    inverse_dynamics(out / "model_scaled.osim", out / "joint_angles.mot", out / "grf" / "grf.mot", out / "dynamics",
                     config.id_filter_hz)
    return dict(model_mass_kg=model_mass(out / "model_scaled.osim"))


STAGE_FUNCTIONS = dict(detect=_detect, sync=_sync, triangulate=_triangulate, kinematics=_kinematics, grf=_grf, dynamics=_dynamics)
