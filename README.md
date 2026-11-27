# rgb2biomech

A modular pipeline for estimating human biomechanics from synchronized, calibrated multi-view RGB images.

## Installation

Install [uv](https://docs.astral.sh/uv/), then run from the repository root:

```bash
uv sync
uv run rgb2biomech --help
```

This creates a Python 3.12 virtual environment (`.venv`) with the dependencies pinned in `uv.lock`. HRNet weights are downloaded automatically.

For GRF and joint moment estimation, install MATLAB with the OpenSim 4.6 MATLAB bindings and obtain OpenGRF separately (non-commercial research license):

```bash
export OPENGRF_DIR=/path/to/OpenGRF/MATLAB
export MATLAB=/path/to/matlab
```

## Input

```text
session/
├── session.json
└── images/
    ├── cam_left/
    │   ├── 000000.jpg
    │   └── ...
    └── cam_right/
        ├── 000000.jpg
        └── ...
```

- Two or more synchronized, undistorted RGB image sequences of one person.
- `session.json`: frame rate (`fps`), subject mass (`mass_kg`), height (`height_m`, or `"auto"`), camera intrinsics (`K`), image dimensions, and extrinsics.
- Static cameras: a single 4×4 extrinsic matrix per camera.
- Moving cameras: per-frame extrinsics of shape `(T, 4, 4)`, with optional synchronized timestamps.

The world frame is Z-up, in metres, with the floor at `z = 0`. See `examples/isaac_render_to_session.py` for Isaac Sim input preparation.

## Usage

```bash
# Full biomechanics pipeline
uv run rgb2biomech run session/ -o out/

# Kinematics only (no MATLAB or OpenGRF required)
uv run rgb2biomech run session/ -o out/ --no-grf
```

## Output

| File | Description |
|---|---|
| `detections.npz` | 2D body and foot keypoints, confidence and 2D covariance |
| `markers.npz` | Reconstructed 3D markers |
| `model_scaled.osim` | Subject-scaled OpenSim model |
| `joint_angles.mot` | Joint angles and pelvis translation |
| `grf/grf.mot` | Per-foot ground reaction forces, center of pressure and free moments |
| `grf/grf_world.mot` | Ground reaction forces and associated quantities in the world frame |
| `dynamics/joint_moments.sto` | Joint moments |
| `summary.json` | Synchronization, estimation quality and runtime summaries |

Built with HRNet-W48 + DARK, YOLOX, Pose2Sim, OpenSim and OpenGRF.