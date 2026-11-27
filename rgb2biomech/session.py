# input session: images, cameras and subject

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")
# USD camera axes (y up, looks along -z) -> OpenCV (y down, looks along +z)
USD_TO_OPENCV = np.diag([1.0, -1.0, -1.0])


# USD camera-to-world -> OpenCV world-to-camera
def opencv_from_usd_c2w(c2w: np.ndarray) -> np.ndarray:
    c2w = np.asarray(c2w, float)
    R = USD_TO_OPENCV @ c2w[..., :3, :3]
    t = -np.einsum("...ij,...j->...i", R, c2w[..., 3, :3])
    w2c = np.zeros(c2w.shape)
    w2c[..., :3, :3], w2c[..., :3, 3], w2c[..., 3, 3] = R, t, 1.0
    return w2c


# pinhole camera with one pose per frame
@dataclass
class Camera:
    name: str
    K: np.ndarray
    w2c: np.ndarray                         # (T, 4, 4) world -> camera, OpenCV
    width: int
    height: int
    image_times: np.ndarray | None = None   # (T,) image capture times [s]
    pose_times: np.ndarray | None = None    # (T,) pose times [s]

    # project world points to pixels
    def project(self, points: np.ndarray, frame: int) -> tuple[np.ndarray, np.ndarray]:
        pc = points @ self.w2c[frame, :3, :3].T + self.w2c[frame, :3, 3]
        uv = pc[:, :2] / pc[:, 2:3] * np.diag(self.K)[:2] + self.K[:2, 2]
        return uv, pc[:, 2]


@dataclass
class Session:
    root: Path
    fps: float
    mass_kg: float
    height_m: float | str
    cameras: list[Camera]
    images: dict[str, list[Path]]
    timestamp_report: dict | None = None

    @property
    def n_frames(self) -> int:
        return len(next(iter(self.images.values())))

    @property
    def times(self) -> np.ndarray:
        return np.arange(self.n_frames) / self.fps

    # load session.json and the image lists
    @classmethod
    def load(cls, root: str | Path, sync_tolerance_s: float = 0.005) -> Session:
        root = Path(root)
        meta = json.loads((root / "session.json").read_text())
        images = {name: sorted(p for p in (root / "images" / name).iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
                  for name in meta["cameras"]}
        counts = {name: len(files) for name, files in images.items()}
        if len(set(counts.values())) != 1 or not min(counts.values()):
            raise ValueError(f"every camera needs the same, non-zero number of images: {counts}")
        n = next(iter(counts.values()))
        cameras = [_camera(name, spec, root, n) for name, spec in meta["cameras"].items()]
        if len(cameras) < 2:
            raise ValueError("at least two cameras are needed")
        fps = float(meta["fps"])
        report = check_timestamps(cameras, fps, sync_tolerance_s)
        subject = meta["subject"]
        return cls(root, fps, float(subject["mass_kg"]), subject.get("height_m", "auto"), cameras, images, report)


# check that cameras and poses share the same instants
def check_timestamps(cameras: list[Camera], fps: float, tolerance_s: float) -> dict | None:
    has = [c.image_times is not None for c in cameras]
    if not any(has):
        if any(c.pose_times is not None for c in cameras):
            raise ValueError("pose timestamps need image timestamps to compare with")
        return None
    if not all(has):
        raise ValueError(f"image timestamps are given for some cameras only: {[c.name for c, h in zip(cameras, has) if h]}")
    ref = cameras[0].image_times
    period = float(np.median(np.diff(ref))) if len(ref) > 1 else 1 / fps
    report = dict(tolerance_s=tolerance_s, frame_period_s=period,
                  camera_offset_max_s={c.name: float(np.abs(c.image_times - ref).max()) for c in cameras[1:]},
                  pose_offset_max_s={c.name: float(np.abs(c.pose_times - c.image_times).max())
                                     for c in cameras if c.pose_times is not None})
    problems = [f"camera {c.name}: timestamps not strictly increasing" for c in cameras if (np.diff(c.image_times) <= 0).any()]
    if abs(period - 1 / fps) > tolerance_s:
        problems.append(f"frame period {period * 1e3:.2f} ms does not match fps {fps:g} ({1e3 / fps:.2f} ms)")
    problems += [f"camera {n}: up to {d * 1e3:.2f} ms from camera {cameras[0].name}"
                 for n, d in report["camera_offset_max_s"].items() if d > tolerance_s]
    problems += [f"camera {n}: poses up to {d * 1e3:.2f} ms from the images"
                 for n, d in report["pose_offset_max_s"].items() if d > tolerance_s]
    if problems:
        raise ValueError(f"timestamps beyond the {tolerance_s * 1e3:g} ms tolerance:\n  " + "\n  ".join(problems))
    return report


# read timestamps from a list or .npy file
def _times(value, root: Path, n_frames: int, what: str) -> np.ndarray | None:
    if value is None:
        return None
    t = (np.load(root / value) if isinstance(value, str) else np.asarray(value)).astype(float).ravel()
    if len(t) != n_frames or not np.isfinite(t).all():
        raise ValueError(f"{what}: need {n_frames} finite timestamps, got {len(t)}")
    return t


# build a camera from its session.json entry
def _camera(name: str, spec: dict, root: Path, n_frames: int) -> Camera:
    ext = spec["extrinsics"]
    if "timestamps" in ext and "file" not in ext:
        raise ValueError(f"camera {name}: pose timestamps need per-frame poses (extrinsics 'file')")
    m = np.load(root / ext["file"]) if "file" in ext else np.asarray(ext["matrix"], float)
    m = np.broadcast_to(m, (n_frames, 4, 4)).astype(float) if m.ndim == 2 else m.astype(float)
    if len(m) != n_frames:
        raise ValueError(f"camera {name}: {len(m)} poses for {n_frames} frames")
    if ext["convention"] == "usd_c2w":
        m = opencv_from_usd_c2w(m)
    elif ext["convention"] != "opencv":
        raise ValueError(f"camera {name}: unknown extrinsics convention {ext['convention']!r}")
    return Camera(name, np.asarray(spec["K"], float), m, int(spec["width"]), int(spec["height"]),
                  _times(spec.get("timestamps"), root, n_frames, f"camera {name} images"),
                  _times(ext.get("timestamps"), root, n_frames, f"camera {name} poses"))
