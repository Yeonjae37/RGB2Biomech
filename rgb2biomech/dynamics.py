# joint moments with OpenSim inverse dynamics

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .io import read_mot

GRF_COLUMNS = ("ground_force_calcn_{s}_v", "ground_force_calcn_{s}_p", "ground_torque_calcn_{s}_v")


def model_mass(model: Path) -> float:
    import opensim as osim
    m = osim.Model(str(model))
    return float(m.getTotalMass(m.initSystem()))


# run inverse dynamics with the estimated GRF
def inverse_dynamics(model: Path, mot: Path, grf: Path, out_dir: Path, filter_hz: float,
                     time_range: tuple[float, float] | None = None) -> pd.DataFrame:
    import opensim as osim

    osim.Logger.setLevelString("error")
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    # apply each foot's GRF to its calcaneus
    loads = osim.ExternalLoads()
    for s in "rl":
        f = osim.ExternalForce()
        f.setName(f"grf_{s}")
        f.setAppliedToBodyName(f"calcn_{s}")
        f.setForceExpressedInBodyName("ground")
        f.setPointExpressedInBodyName("ground")
        f.setForceIdentifier(GRF_COLUMNS[0].format(s=s))
        f.setPointIdentifier(GRF_COLUMNS[1].format(s=s))
        f.setTorqueIdentifier(GRF_COLUMNS[2].format(s=s))
        loads.cloneAndAppend(f)
    loads.setDataFileName(str(Path(grf).resolve()))
    loads.printToXML(str(out_dir / "external_loads.xml"))
    t = read_mot(grf).index.to_numpy(float) if time_range is None else time_range
    tool = osim.InverseDynamicsTool()
    tool.setName("id")
    tool.setModelFileName(str(Path(model).resolve()))
    tool.setCoordinatesFileName(str(Path(mot).resolve()))
    tool.setLowpassCutoffFrequency(filter_hz)
    tool.setExternalLoadsFileName(str(out_dir / "external_loads.xml"))
    tool.setStartTime(float(t[0]))
    tool.setEndTime(float(t[-1]))
    tool.setResultsDir(str(out_dir))
    tool.setOutputGenForceFileName("joint_moments.sto")
    excluded = osim.ArrayStr()
    excluded.append("All")
    tool.setExcludedForces(excluded)
    tool.printToXML(str(out_dir / "id_setup.xml"))
    osim.InverseDynamicsTool(str(out_dir / "id_setup.xml")).run()
    return read_mot(out_dir / "joint_moments.sto")
