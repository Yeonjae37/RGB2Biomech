# 2D keypoints with pixel covariance: YOLOX person box + HRNet-W48 whole-body heatmaps

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import Config
from .session import Session

KEYPOINTS = ["Nose", "LEye", "REye", "LEar", "REar", "LShoulder", "RShoulder", "LElbow", "RElbow", "LWrist", "RWrist",
             "LHip", "RHip", "LKnee", "RKnee", "LAnkle", "RAnkle",
             "LBigToe", "LSmallToe", "LHeel", "RBigToe", "RSmallToe", "RHeel"]   # COCO-WholeBody channels 0-22
YOLOX_URL = "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/yolox_m_8xb8-300e_humanart-c2c7a14a.zip"


@dataclass
class Detections:
    cameras: list[str]
    xy: np.ndarray        # (C, T, 23, 2) pixels, NaN where nobody was found
    cov: np.ndarray       # (C, T, 23, 2, 2) pixel covariance [px^2], NaN = do not use
    conf: np.ndarray      # (C, T, 23) heatmap peak
    status: np.ndarray    # (C, T, 23) heatmap.STATUS_NAMES code, -1 = nobody found
    box: np.ndarray       # (C, T, 4) person box x1, y1, x2, y2

    @classmethod
    def empty(cls, cameras: list[str], T: int) -> Detections:
        C, K = len(cameras), len(KEYPOINTS)
        return cls(cameras, np.full((C, T, K, 2), np.nan), np.full((C, T, K, 2, 2), np.nan), np.zeros((C, T, K)),
                   np.full((C, T, K), -1, np.int8), np.full((C, T, 4), np.nan))

    def save(self, path: Path) -> None:
        np.savez(path, cameras=np.array(self.cameras), xy=self.xy, cov=self.cov, conf=self.conf, status=self.status,
                 box=self.box)

    @classmethod
    def load(cls, path: Path) -> Detections:
        with np.load(path) as d:
            return cls([str(c) for c in d["cameras"]], d["xy"], d["cov"], d["conf"], d["status"], d["box"])


class Detector:
    def __init__(self, config: Config):
        from rtmlib import YOLOX

        from .heatmap import HeatmapSettings
        from .hrnet import HRNetPose
        device = "cuda" if config.device.startswith("cuda") else "cpu"
        self.box = YOLOX(YOLOX_URL, model_input_size=(640, 640), backend="onnxruntime", device=device)
        self.pose = HRNetPose(config.device, HeatmapSettings(min_confidence=config.heatmap_min_confidence,
                                                             multi_peak=config.multi_peak))

    # keypoints of the person with the largest box, or None
    def __call__(self, path: Path) -> dict | None:
        import cv2

        bgr = cv2.imread(str(path))
        boxes = np.asarray(self.box(bgr)).reshape(-1, 4)
        if not len(boxes):
            return None
        box = boxes[np.argmax((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))]
        r = self.pose(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), box)
        return dict(xy=r["xy"], cov=r["cov"], conf=r["conf"], status=r["status"], box=box)


# detect keypoints in every image
def detect_session(session: Session, config: Config, log=print) -> Detections:
    detector = Detector(config)
    det = Detections.empty([c.name for c in session.cameras], session.n_frames)
    t0 = time.time()
    for c, cam in enumerate(session.cameras):
        for k, path in enumerate(session.images[cam.name]):
            for key, value in (detector(path) or {}).items():
                getattr(det, key)[c, k] = value
        log(f"[detect] {cam.name}: {session.n_frames} frames, person found in {np.isfinite(det.box[c, :, 0]).sum()} "
            f"({time.time() - t0:.0f} s)")
    return det
