# draw keypoints with their uncertainty ellipses on an image

from __future__ import annotations

import cv2
import numpy as np

CHI2_2D = {0.393: 1.0, 0.865: 4.0, 0.95: 5.991}   # coverage -> squared Mahalanobis radius


# ellipse axes [px] and angle [deg] of a 2x2 covariance at a squared Mahalanobis radius
def ellipse(cov: np.ndarray, r2: float) -> tuple[tuple[float, float], float]:
    vals, vecs = np.linalg.eigh(cov)
    axes = np.sqrt(np.maximum(vals, 0) * r2)
    return (float(axes[1]), float(axes[0])), float(np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1])))


# BGR image with each keypoint and its ellipse (95% by default); gt optional (drawn as crosses)
def draw_uncertainty(bgr: np.ndarray, xy: np.ndarray, cov: np.ndarray, conf: np.ndarray | None = None,
                     gt: np.ndarray | None = None, coverage: float = 0.95, color=(0, 255, 255)) -> np.ndarray:
    out = bgr.copy()
    r2 = CHI2_2D[coverage]
    for i, (p, S) in enumerate(zip(xy, cov)):
        if not np.isfinite(p).all():
            continue
        centre = tuple(int(round(v)) for v in p)
        if np.isfinite(S).all():
            axes, angle = ellipse(S, r2)
            cv2.ellipse(out, centre, (max(1, int(round(axes[0]))), max(1, int(round(axes[1])))), angle, 0, 360, color, 2,
                        cv2.LINE_AA)
            cv2.circle(out, centre, 3, color, -1, cv2.LINE_AA)
        else:
            cv2.drawMarker(out, centre, (0, 0, 255), cv2.MARKER_TILTED_CROSS, 10, 2)
        if conf is not None and np.isfinite(conf[i]):
            cv2.putText(out, f"{conf[i]:.2f}", (centre[0] + 5, centre[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1,
                        cv2.LINE_AA)
        if gt is not None and np.isfinite(gt[i]).all():
            cv2.drawMarker(out, tuple(int(round(v)) for v in gt[i]), (0, 255, 0), cv2.MARKER_CROSS, 12, 2)
    return out
