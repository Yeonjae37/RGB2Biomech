# world (Z up) <-> OpenSim model frame (Y up)

from __future__ import annotations

import numpy as np
import pandas as pd

WORLD_TO_MODEL = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], float)


# world -> model frame
def model_from_world(x: np.ndarray) -> np.ndarray:
    return x @ WORLD_TO_MODEL.T


# model -> world frame
def world_from_model(x: np.ndarray) -> np.ndarray:
    return x @ WORLD_TO_MODEL


# convert an OpenGRF table to the world frame
def grf_to_world(grf: pd.DataFrame) -> pd.DataFrame:
    out = grf.copy()
    for col in grf.columns:
        stem = col[:-1]
        if col.endswith("x") and f"{stem}y" in grf.columns and f"{stem}z" in grf.columns:
            cols = [stem + a for a in "xyz"]
            out[cols] = world_from_model(grf[cols].to_numpy(float))
    return out
