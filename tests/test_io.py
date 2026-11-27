import json

import numpy as np
import pandas as pd
import pytest

from rgb2biomech.io import read_mot, write_mot
from rgb2biomech.session import Session


def test_mot_round_trip(tmp_path):
    df = pd.DataFrame({"knee_angle_r": [10.0, 20.5], "pelvis_ty": [0.9, 0.91]}, index=[0.0, 1 / 30])
    write_mot(tmp_path / "q.mot", df, in_degrees=True)
    back = read_mot(tmp_path / "q.mot")
    assert back.attrs["in_degrees"] and np.allclose(back.to_numpy(), df.to_numpy()) and np.allclose(back.index, df.index)


# minimal session with two static cameras
def make_session(root, counts=(3, 3), extra=None):
    cams = {}
    for i, n in enumerate(counts):
        folder = root / "images" / f"cam{i}"
        folder.mkdir(parents=True)
        for k in range(n):
            (folder / f"{k:03d}.jpg").write_bytes(b"")
        cams[f"cam{i}"] = dict(K=np.eye(3).tolist(), width=640, height=480,
                               extrinsics=dict(convention="opencv", matrix=np.eye(4).tolist()))
        cams[f"cam{i}"].update((extra or {}).get(f"cam{i}", {}))
    (root / "session.json").write_text(json.dumps(dict(fps=30, subject=dict(mass_kg=70), cameras=cams)))


def test_session_load(tmp_path):
    make_session(tmp_path)
    s = Session.load(tmp_path)
    assert s.n_frames == 3 and s.cameras[0].w2c.shape == (3, 4, 4) and np.allclose(s.times, [0, 1 / 30, 2 / 30])


def test_session_rejects_unequal_frame_counts(tmp_path):
    make_session(tmp_path, counts=(3, 2))
    with pytest.raises(ValueError):
        Session.load(tmp_path)


def test_timestamps_accepted(tmp_path):
    t = (np.arange(3) / 30).tolist()
    make_session(tmp_path, extra=dict(cam0=dict(timestamps=t), cam1=dict(timestamps=[x + 0.001 for x in t])))
    report = Session.load(tmp_path).timestamp_report
    assert abs(report["camera_offset_max_s"]["cam1"] - 0.001) < 1e-9


def test_timestamps_camera_offset_refused(tmp_path):
    t = (np.arange(3) / 30).tolist()
    make_session(tmp_path, extra=dict(cam0=dict(timestamps=t), cam1=dict(timestamps=[x + 0.010 for x in t])))
    with pytest.raises(ValueError, match="cam1"):
        Session.load(tmp_path)


def test_pose_timestamps_refused(tmp_path):
    t = np.arange(3) / 30
    np.save(tmp_path / "poses.npy", np.repeat(np.eye(4)[None], 3, 0))
    ext = dict(convention="opencv", file="poses.npy", timestamps=(t + 0.02).tolist())
    make_session(tmp_path, extra=dict(cam0=dict(timestamps=t.tolist()), cam1=dict(timestamps=t.tolist(), extrinsics=ext)))
    with pytest.raises(ValueError, match="poses"):
        Session.load(tmp_path)


def test_timestamps_some_cameras_only_refused(tmp_path):
    make_session(tmp_path, extra=dict(cam0=dict(timestamps=(np.arange(3) / 30).tolist())))
    with pytest.raises(ValueError, match="some cameras"):
        Session.load(tmp_path)
