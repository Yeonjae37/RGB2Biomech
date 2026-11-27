# multi-view triangulation of 2D keypoints

from __future__ import annotations

import numpy as np

from .config import Config
from .detect import KEYPOINTS, Detections
from .session import Session

BODY_MARKERS = ["Nose", "Neck", "LShoulder", "RShoulder", "LElbow", "RElbow", "LWrist", "RWrist", "LHip", "RHip",
                "LKnee", "RKnee", "LAnkle", "RAnkle"]          # Neck = mid-shoulders
FOOT_MARKERS = ["LBigToe", "LSmallToe", "LHeel", "RBigToe", "RSmallToe", "RHeel"]
MARKERS = BODY_MARKERS + FOOT_MARKERS
MIN_DEPTH_M = 0.05


def _projection(K: np.ndarray, w2c: np.ndarray) -> np.ndarray:
    return K @ w2c[:3]


# d(pixel) / d(world point)
def _jacobian(X: np.ndarray, K: np.ndarray, w2c: np.ndarray) -> np.ndarray:
    x, y, z = w2c[:3, :3] @ X + w2c[:3, 3]
    d = np.array([[K[0, 0] / z, 0.0, -K[0, 0] * x / z ** 2], [0.0, K[1, 1] / z, -K[1, 1] * y / z ** 2]])
    return d @ w2c[:3, :3]


def _project(X: np.ndarray, K: np.ndarray, w2c: np.ndarray) -> tuple[np.ndarray, float]:
    p = w2c[:3, :3] @ X + w2c[:3, 3]
    return p[:2] / p[2] * np.diag(K)[:2] + K[:2, 2], float(p[2])


# triangulate one point from (K, w2c, uv, covariance) views
def triangulate_point(obs: list, max_condition: float, iters: int = 20) -> tuple[np.ndarray, str]:
    # DLT initial guess
    A = []
    for K, w2c, uv, _ in obs:
        P = _projection(K, w2c)
        A += [uv[0] * P[2] - P[0], uv[1] * P[2] - P[1]]
    _, _, Vt = np.linalg.svd(np.asarray(A))
    if abs(Vt[-1, 3]) < 1e-12:
        return np.full(3, np.nan), "dlt_at_infinity"
    X = Vt[-1, :3] / Vt[-1, 3]
    # refine with weighted Gauss-Newton
    for _ in range(iters):
        if any(_project(X, K, w2c)[1] <= MIN_DEPTH_M for K, w2c, _, _ in obs):
            return np.full(3, np.nan), "behind_camera"
        H, g = np.zeros((3, 3)), np.zeros(3)
        for K, w2c, uv, S in obs:
            J = _jacobian(X, K, w2c)
            W = np.linalg.inv(S)
            H += J.T @ W @ J
            g += J.T @ W @ (uv - _project(X, K, w2c)[0])
        w = np.linalg.eigvalsh(H)
        if w[0] <= 0 or w[-1] / w[0] > max_condition:
            return np.full(3, np.nan), "ill_conditioned"
        dx = np.linalg.solve(H, g)
        X = X + dx
        if np.linalg.norm(dx) < 1e-7:
            return X, "ok"
    return np.full(3, np.nan), "no_convergence"


# triangulate all markers in all frames from the views with a usable covariance
def triangulate_session(session: Session, det: Detections, config: Config) -> np.ndarray:
    Q = np.full((session.n_frames, len(MARKERS), 3), np.nan)
    for k in range(session.n_frames):
        for m, name in enumerate(MARKERS):
            if name == "Neck":
                continue
            i = KEYPOINTS.index(name)
            obs = [(cam.K, cam.w2c[k], det.xy[c, k, i], det.cov[c, k, i]) for c, cam in enumerate(session.cameras)
                   if np.isfinite(det.cov[c, k, i]).all()]
            if len(obs) >= 2:
                Q[k, m] = triangulate_point(obs, config.max_condition)[0]
    Q[:, MARKERS.index("Neck")] = (Q[:, MARKERS.index("LShoulder")] + Q[:, MARKERS.index("RShoulder")]) / 2
    return Q


# fill missing frames by linear interpolation
def fill_gaps(Q: np.ndarray) -> np.ndarray:
    out = Q.copy()
    t = np.arange(len(Q))
    for m in range(Q.shape[1]):
        for a in range(3):
            ok = np.isfinite(Q[:, m, a])
            if 2 <= ok.sum() < len(t):
                out[:, m, a] = np.interp(t, t[ok], Q[ok, m, a])
    return out
