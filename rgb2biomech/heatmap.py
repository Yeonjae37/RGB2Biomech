# keypoint position and 2D uncertainty from heatmaps (DARK decoding + 2D Gaussian fit)

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import maximum_filter

OK, LOW_CONFIDENCE, MULTI_PEAK, FIT_FALLBACK, FAILED = 0, 1, 2, 3, 4
STATUS_NAMES = {OK: "ok", LOW_CONFIDENCE: "low_confidence", MULTI_PEAK: "multi_peak", FIT_FALLBACK: "fit_fallback",
                FAILED: "failed"}


@dataclass
class HeatmapSettings:
    target_sigma: float = 3.0       # Gaussian sigma of the training targets [heatmap px]
    dark_kernel: int = 17           # DARK modulation kernel (mmpose test_cfg.modulate_kernel)
    window: int = 9                 # fit window half size [heatmap px]
    min_sigma: float = 0.5          # lower bound of the location sigma [heatmap px]
    min_confidence: float = 0.3     # below: low_confidence, no covariance
    peak_ratio: float = 0.5         # a second local maximum above this fraction of the peak is a second peak
    peak_distance: float = 6.0      # minimum distance of a second peak [heatmap px]
    multi_peak: str = "inflate"     # "inflate": widen the covariance towards the other peaks, "drop": no covariance


# DARK: Gaussian-modulated log heatmap, second-order Taylor step from the argmax (mmpose 0.x, post_process="unbiased")
def dark_decode(heatmaps: np.ndarray, kernel: int) -> tuple[np.ndarray, np.ndarray]:
    K, H, W = heatmaps.shape
    flat = heatmaps.reshape(K, -1)
    idx = flat.argmax(1)
    conf = flat.max(1)
    xy = np.stack([idx % W, idx // W], 1).astype(float)
    xy[conf <= 0] = -1
    border = (kernel - 1) // 2
    hm = heatmaps.copy()
    for k in range(K):
        peak = hm[k].max()
        padded = np.zeros((H + 2 * border, W + 2 * border), np.float32)
        padded[border:-border, border:-border] = hm[k]
        padded = cv2.GaussianBlur(padded, (kernel, kernel), 0)
        hm[k] = padded[border:-border, border:-border]
        hm[k] *= peak / max(hm[k].max(), 1e-10)
    hm = np.log(np.maximum(hm, 1e-10))
    for k in range(K):
        px, py = int(xy[k, 0]), int(xy[k, 1])
        if 1 < px < W - 2 and 1 < py < H - 2:
            h = hm[k]
            dx = 0.5 * (h[py, px + 1] - h[py, px - 1])
            dy = 0.5 * (h[py + 1, px] - h[py - 1, px])
            dxx = 0.25 * (h[py, px + 2] - 2 * h[py, px] + h[py, px - 2])
            dxy = 0.25 * (h[py + 1, px + 1] - h[py - 1, px + 1] - h[py + 1, px - 1] + h[py - 1, px - 1])
            dyy = 0.25 * (h[py + 2, px] - 2 * h[py, px] + h[py - 2, px])
            hessian = np.array([[dxx, dxy], [dxy, dyy]])
            if dxx * dyy - dxy ** 2 != 0:
                xy[k] -= np.linalg.solve(hessian, [dx, dy])
    return xy, conf


# least-squares fit of A exp(-(x - m)^T P (x - m) / 2) + b around each peak; returns mean, covariance, success
def fit_gaussians(heatmaps: np.ndarray, peaks: np.ndarray, window: int, iters: int = 30) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    K, H, W = heatmaps.shape
    offsets = np.arange(-window, window + 1)
    gx, gy = np.meshgrid(offsets, offsets)
    cx = np.clip(np.round(peaks[:, 0]).astype(int), 0, W - 1)
    cy = np.clip(np.round(peaks[:, 1]).astype(int), 0, H - 1)
    X = cx[:, None] + gx.ravel()[None]
    Y = cy[:, None] + gy.ravel()[None]
    inside = (X >= 0) & (X < W) & (Y >= 0) & (Y < H)
    Z = np.where(inside, heatmaps[np.arange(K)[:, None], Y.clip(0, H - 1), X.clip(0, W - 1)], 0.0)

    # initial guess from the moments of the positive part
    w = np.where(inside, np.maximum(Z, 0), 0)
    s = np.maximum(w.sum(1), 1e-12)
    mx, my = (w * X).sum(1) / s, (w * Y).sum(1) / s
    vxx = np.maximum((w * (X - mx[:, None]) ** 2).sum(1) / s, 0.5)
    vyy = np.maximum((w * (Y - my[:, None]) ** 2).sum(1) / s, 0.5)
    vxy = (w * (X - mx[:, None]) * (Y - my[:, None])).sum(1) / s
    vxy = np.clip(vxy, -0.9 * np.sqrt(vxx * vyy), 0.9 * np.sqrt(vxx * vyy))
    P = np.linalg.inv(np.stack([np.stack([vxx, vxy], -1), np.stack([vxy, vyy], -1)], -2))
    L = np.linalg.cholesky(P)
    theta = np.stack([Z.max(1), mx, my, np.log(L[:, 0, 0]), L[:, 1, 0], np.log(L[:, 1, 1]), np.zeros(K)], 1)

    # Levenberg-Marquardt, all keypoints at once
    lam = np.full(K, 1e-2)
    mask = inside.astype(float)

    def residual_and_jacobian(t):
        A, m_x, m_y, a, c, d, b = t.T
        dx, dy = X - m_x[:, None], Y - m_y[:, None]
        l11, l22 = np.exp(a)[:, None], np.exp(d)[:, None]
        u0, u1 = l11 * dx + c[:, None] * dy, l22 * dy
        g = np.exp(-0.5 * (u0 ** 2 + u1 ** 2))
        Ag = A[:, None] * g
        r = (Ag + b[:, None] - Z) * mask
        J = np.stack([g, Ag * (u0 * l11), Ag * (u0 * c[:, None] + u1 * l22), -Ag * u0 * dx * l11, -Ag * u0 * dy,
                      -Ag * u1 * dy * l22, np.ones_like(g)], -1) * mask[..., None]
        return r, J

    r, J = residual_and_jacobian(theta)
    cost = (r ** 2).sum(1)
    for _ in range(iters):
        JtJ = np.einsum("kni,knj->kij", J, J)
        g = np.einsum("kni,kn->ki", J, r)
        damped = JtJ + lam[:, None, None] * np.eye(7) * np.diagonal(JtJ, 0, 1, 2)[:, :, None] + 1e-9 * np.eye(7)
        with np.errstate(all="ignore"):
            step = -np.linalg.pinv(damped) @ g[..., None]
        trial = theta + step[..., 0]
        trial[:, [3, 5]] = np.clip(trial[:, [3, 5]], -6, 3)
        r2, J2 = residual_and_jacobian(trial)
        cost2 = (r2 ** 2).sum(1)
        better = np.isfinite(cost2) & (cost2 < cost)
        theta = np.where(better[:, None], trial, theta)
        r = np.where(better[:, None], r2, r)
        J = np.where(better[:, None, None], J2, J)
        cost = np.where(better, cost2, cost)
        lam = np.where(better, lam * 0.3, lam * 10)
    A, m_x, m_y, a, c, d, _ = theta.T
    # covariance = (L L^T)^-1 in closed form
    l11, l22 = np.exp(a), np.exp(d)
    with np.errstate(all="ignore"):
        det = (l11 * l22) ** 2
        cov = np.stack([np.stack([(c ** 2 + l22 ** 2) / det, -l11 * c / det], -1),
                        np.stack([-l11 * c / det, l11 ** 2 / det], -1)], -2)
    ok = np.isfinite(cov).all((1, 2)) & np.isfinite(theta).all(1) & (A > 0)
    return np.stack([m_x, m_y], 1), cov, ok


# second moments of the positive heatmap mass around the peak (fallback when the fit fails)
def moment_covariance(heatmap: np.ndarray, peak: np.ndarray, radius: int) -> np.ndarray:
    H, W = heatmap.shape
    x0, y0 = int(round(peak[0])), int(round(peak[1]))
    ys, xs = np.mgrid[max(0, y0 - radius): min(H, y0 + radius + 1), max(0, x0 - radius): min(W, x0 + radius + 1)]
    w = np.maximum(heatmap[ys, xs], 0)
    if w.sum() <= 0:
        return np.full((2, 2), np.nan)
    d = np.stack([xs - peak[0], ys - peak[1]], -1).reshape(-1, 2)
    w = w.ravel() / w.sum()
    return (d * w[:, None]).T @ d


# location covariance: fitted spread minus the training-target spread, eigenvalues floored
def location_covariance(fitted: np.ndarray, target_sigma: float, min_sigma: float) -> np.ndarray:
    vals, vecs = np.linalg.eigh(fitted)
    vals = np.maximum(vals - target_sigma ** 2, min_sigma ** 2)
    return np.einsum("...ij,...j,...kj->...ik", vecs, vals, vecs)


# other local maxima of a heatmap: (n, 2) positions and (n,) heights
def secondary_peaks(heatmap: np.ndarray, main: np.ndarray, ratio: float, distance: float) -> tuple[np.ndarray, np.ndarray]:
    peak = heatmap.max()
    local = (heatmap == maximum_filter(heatmap, size=5)) & (heatmap >= ratio * peak)
    ys, xs = np.nonzero(local)
    xy = np.stack([xs, ys], 1).astype(float)
    far = np.linalg.norm(xy - main, axis=1) >= distance
    return xy[far], heatmap[ys[far], xs[far]]


# position [heatmap px], confidence, location covariance [heatmap px^2] and status of every heatmap
def decode_with_uncertainty(heatmaps: np.ndarray, s: HeatmapSettings) -> dict:
    heatmaps = np.asarray(heatmaps, np.float32)
    K = len(heatmaps)
    xy, conf = dark_decode(heatmaps, s.dark_kernel)
    mean, fitted, ok = fit_gaussians(heatmaps, xy, s.window)
    status = np.full(K, OK)
    cov = np.full((K, 2, 2), np.nan)
    for k in range(K):
        if conf[k] < s.min_confidence:
            status[k] = LOW_CONFIDENCE
            continue
        spread = fitted[k]
        good = ok[k] and np.linalg.norm(mean[k] - xy[k]) < 1.5
        if good:
            vals = np.linalg.eigvalsh(spread)
            good = vals[0] > 0 and np.sqrt(vals[1]) < s.window
        if not good:
            spread = moment_covariance(heatmaps[k], xy[k], 2 * s.window)
            if not np.isfinite(spread).all() or np.linalg.eigvalsh(spread)[0] <= 0:
                status[k] = FAILED
                continue
            status[k] = FIT_FALLBACK
        cov[k] = location_covariance(spread, s.target_sigma, s.min_sigma)
        others, heights = secondary_peaks(heatmaps[k], xy[k], s.peak_ratio, s.peak_distance)
        if len(others):
            status[k] = MULTI_PEAK
            if s.multi_peak == "drop":
                cov[k] = np.nan
                continue
            w = heights / (heights.sum() + conf[k])
            d = others - xy[k]
            cov[k] = cov[k] + np.einsum("n,ni,nj->ij", w, d, d)
    return dict(xy=xy, conf=conf, cov=cov, fitted_cov=fitted, status=status)
