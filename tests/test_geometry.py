import numpy as np
import pytest

from rgb2biomech.frames import model_from_world, world_from_model
from rgb2biomech.session import Camera, opencv_from_usd_c2w
from rgb2biomech.triangulate import fill_gaps, triangulate_point

K = np.array([[1100.0, 0, 960], [0, 1100.0, 540], [0, 0, 1]])


# USD camera looking from eye to target
def look_at_usd(eye, target):
    f = (target - eye) / np.linalg.norm(target - eye)
    x = np.cross(f, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    m = np.eye(4)
    m[0, :3], m[1, :3], m[2, :3], m[3, :3] = x, np.cross(x, f), -f, eye
    return m


# n cameras on a circle around the target
def ring_cameras(n=3, target=np.array([0, 0, 1.0])):
    cams = []
    for i in range(n):
        a = 2 * np.pi * i / n
        w2c = opencv_from_usd_c2w(look_at_usd(np.array([3 * np.cos(a), 3 * np.sin(a), 2.0]), target))
        cams.append(Camera(f"c{i}", K, w2c[None], 1920, 1080))
    return cams


def test_usd_conversion_puts_target_at_image_centre():
    cam = ring_cameras(1)[0]
    uv, depth = cam.project(np.array([[0, 0, 1.0]]), 0)
    assert np.allclose(uv, [[960, 540]]) and depth[0] > 0


def test_usd_conversion_image_up_is_world_up():
    cam = ring_cameras(1)[0]
    uv, _ = cam.project(np.array([[0, 0, 1.5]]), 0)
    assert uv[0, 1] < 540


@pytest.mark.parametrize("n", [2, 3, 5])
def test_triangulation_recovers_point(n):
    X = np.array([0.2, -0.1, 1.3])
    obs = []
    for cam in ring_cameras(n):
        uv, _ = cam.project(X[None], 0)
        obs.append((cam.K, cam.w2c[0], uv[0], np.eye(2)))
    Y, status = triangulate_point(obs, 1e4)
    assert status == "ok" and np.allclose(Y, X, atol=1e-9)


def test_triangulation_rejects_point_behind_camera():
    cams = ring_cameras(2)
    obs = [(c.K, c.w2c[0], np.array([960.0, 540.0]), np.eye(2)) for c in cams]
    obs[1] = (cams[1].K, cams[1].w2c[0] @ np.diag([1, 1, -1, 1.0]), obs[1][2], obs[1][3])
    _, status = triangulate_point(obs, 1e4)
    assert status != "ok"


def test_fill_gaps_interpolates_and_keeps_unseen_markers():
    Q = np.full((5, 2, 3), np.nan)
    Q[[0, 4], 0] = [[0, 0, 0], [4, 4, 4]]
    Q[2, 1] = 1.0
    out = fill_gaps(Q)
    assert np.allclose(out[:, 0, 0], [0, 1, 2, 3, 4]) and np.isnan(out[[0, 1, 3, 4], 1]).all()


def test_model_frame_round_trip():
    x = np.random.default_rng(0).normal(size=(10, 3))
    assert np.allclose(world_from_model(model_from_world(x)), x)
    assert np.allclose(model_from_world(np.array([0, 0, 1.0])), [0, 1, 0])


def test_grf_to_world_converts_every_triple():
    import pandas as pd
    from rgb2biomech.frames import grf_to_world
    cols = {f"ground_{k}_{b}_{t}{a}": [1.0 * i] for i, (k, b, t, a) in enumerate(
        (k, b, t, a) for k in ("force",) for b in ("calcn_r", "hand_l") for t in ("v", "p") for a in "xyz")}
    df = pd.DataFrame(dict(cols, contact=[7.0]), index=[0.0])
    out = grf_to_world(df)
    for b in ("calcn_r", "hand_l"):
        stem = f"ground_force_{b}_v"
        assert np.allclose(out[[stem + a for a in "xyz"]].to_numpy(), world_from_model(df[[stem + a for a in "xyz"]].to_numpy()))
    assert out["contact"].iloc[0] == 7.0


# moving person seen by two cameras, camera 1 delayed
def moving_person(delay, T=30, noise=0.5):
    from rgb2biomech.detect import Detections
    from rgb2biomech.session import Session
    rng = np.random.default_rng(1)
    cams = [Camera(c.name, c.K, np.repeat(c.w2c, T, 0), 1920, 1080) for c in ring_cameras(2)]
    base = rng.normal(scale=0.3, size=(17, 3)) + [0, 0, 1.0]
    walk = lambda k: base + [0.5 * np.sin(0.4 * k), 0.3 * np.cos(0.3 * k), 0]
    xy = np.full((2, T, 17, 2), np.nan)
    for k in range(T):
        xy[0, k] = cams[0].project(walk(k), k)[0]
        xy[1, k] = cams[1].project(walk(k - delay), k)[0]
    xy += rng.normal(scale=noise, size=xy.shape)
    cov = np.broadcast_to(np.eye(2) * noise ** 2, (2, T, 17, 2, 2)).copy()
    det = Detections(["c0", "c1"], xy, cov, np.ones((2, T, 17)), np.zeros((2, T, 17), np.int8), np.zeros((2, T, 4)))
    session = Session(None, 30.0, 70.0, "auto", cams, {"c0": [None] * T, "c1": [None] * T})
    return session, det


@pytest.mark.parametrize("delay", [0, 2, -1])
def test_sync_check_finds_frame_offset(delay):
    from rgb2biomech.config import Config
    from rgb2biomech.sync import check_frame_offsets
    r = check_frame_offsets(*moving_person(delay), Config())["cameras"]["c1"]
    assert r["best_shift_frames"] == delay and r["status"] == ("ok" if delay == 0 else "offset")
