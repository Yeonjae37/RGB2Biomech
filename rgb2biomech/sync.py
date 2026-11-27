# frame offset check between cameras

from __future__ import annotations

import numpy as np

from .config import Config
from .detect import Detections
from .session import Session

MIN_CONTRAST = 1.2


# reprojection error with cam shifted by `shift` frames
def pair_error_px(session: Session, det: Detections, ref: int, cam: int, shift: int, frames: np.ndarray,
                  max_condition: float) -> float:
    from .triangulate import _project, triangulate_point

    errors = []
    for k in frames:
        j = k + shift
        views = [(session.cameras[ref], k, det.xy[ref, k], det.cov[ref, k]),
                 (session.cameras[cam], j, det.xy[cam, j], det.cov[cam, j])]
        for i in range(det.xy.shape[2]):
            obs = [(c.K, c.w2c[f], xy[i], cov[i]) for c, f, xy, cov in views]
            if not all(np.isfinite(o[2]).all() and np.isfinite(o[3]).all() for o in obs):
                continue
            X, status = triangulate_point(obs, max_condition)
            if status == "ok":
                errors.append(np.mean([np.linalg.norm(_project(X, K, w2c)[0] - uv) for K, w2c, uv, _ in obs]))
    return float(np.median(errors)) if errors else float("nan")


# find the frame offset of each camera
def check_frame_offsets(session: Session, det: Detections, config: Config) -> dict:
    n = config.sync_max_shift
    frames = np.arange(n, session.n_frames - n)
    if len(frames) < 5:
        raise ValueError(f"too few frames ({session.n_frames}) for a +-{n} frame sync check")
    shifts = list(range(-n, n + 1))
    result = {}
    for c in range(1, len(session.cameras)):
        err = np.array([pair_error_px(session, det, 0, c, s, frames, config.max_condition) for s in shifts])
        if not np.isfinite(err).any():
            result[session.cameras[c].name] = dict(status="inconclusive", reason="no keypoints seen by both cameras")
            continue
        # compare the minimum with shifts >= 2 frames away
        b = int(np.nanargmin(err))
        far = [e for s, e in zip(shifts, err) if abs(s - shifts[b]) >= 2 and np.isfinite(e)]
        contrast = float(np.median(far) / err[b]) if far else float("nan")
        status = "inconclusive" if not contrast >= MIN_CONTRAST else ("ok" if shifts[b] == 0 else "offset")
        result[session.cameras[c].name] = dict(
            status=status, best_shift_frames=shifts[b], contrast=round(contrast, 2),
            median_px={str(s): round(float(e), 2) for s, e in zip(shifts, err)})
    return dict(reference=session.cameras[0].name, cameras=result)
