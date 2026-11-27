# OpenSim .mot / .sto files

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


# read a table indexed by time
def read_mot(path: str | Path) -> pd.DataFrame:
    lines = Path(path).read_text().splitlines()
    end = next(i for i, line in enumerate(lines) if line.strip().lower() == "endheader")
    in_degrees = None
    for line in lines[:end]:
        if line.strip().lower().startswith("indegrees"):
            in_degrees = line.split("=")[1].strip().lower().startswith("y")
    columns = lines[end + 1].split()
    data = np.loadtxt(lines[end + 2:], ndmin=2)
    df = pd.DataFrame(data[:, 1:], columns=columns[1:len(data[0])], index=pd.Index(data[:, 0], name="time"))
    df.attrs.update(in_degrees=in_degrees, path=str(path))
    return df


# write a table indexed by time
def write_mot(path: str | Path, df: pd.DataFrame, in_degrees: bool = True, name: str | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        f.write(f"{name or path.stem}\nversion=1\nnRows={len(df)}\nnColumns={df.shape[1] + 1}\n"
                f"inDegrees={'yes' if in_degrees else 'no'}\nendheader\n")
        f.write("\t".join(["time", *map(str, df.columns)]) + "\n")
        np.savetxt(f, np.c_[df.index.to_numpy(float), df.to_numpy(float)], fmt="%.8f", delimiter="\t")
    return path
