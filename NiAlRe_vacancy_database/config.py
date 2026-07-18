#!/usr/bin/env python3
"""Shared configuration for the Ni-Al-Re vacancy database workflow."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
DATABASE_ROOT = WORKSPACE_ROOT / "NiAlRe_vacancy_database" / "runs"
TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"

ELEMENTS = ("Ni", "Al", "Re")
TYPE_TO_ELEMENT = {1: "Ni", 2: "Al", 3: "Re"}
ELEMENT_TO_TYPE = {value: key for key, value in TYPE_TO_ELEMENT.items()}
TYPE_TO_Z = {1: 28, 2: 13, 3: 75}
ELEMENT_TO_Z = {"Ni": 28, "Al": 13, "Re": 75}
TEMPERATURES = tuple(range(300, 1401, 50))


@dataclass(frozen=True)
class HpcConfig:
    max_cores: int = 300
    unbias_ncpus: int = 16
    postprocess_ncpus: int = 1
    conda_env_lammps: str = "lmp_plmd_py"
    conda_env_postprocess: str = "lammps_post"
    lammps_bin: str = "lmp"
    python_bin: str = "python"
    walltime_lammps: str = "24:00:00"
    walltime_postprocess: str = "24:00:00"
    submit: bool = False
    poll_seconds: int = 60

    @property
    def max_unbias_jobs(self) -> int:
        return max(1, self.max_cores // self.unbias_ncpus)


@dataclass(frozen=True)
class MdConfig:
    temperatures: tuple[int, ...] = TEMPERATURES
    steps: int = 100_000
    timestep_ps: float = 0.001
    thermo_stride: int = 500
    dump_stride: int = 500
    velocity_seed: int = 3765376
    relax_steps: int = 10_000


@dataclass(frozen=True)
class AcsfConfig:
    r_cut: float = 7.0
    shell1_count: int = 12
    shell2_count: int = 6
    g2_params: tuple[tuple[float, float], ...] = (
        (0.005, 0.0),
        (0.05, 2.0),
        (0.2, 3.0),
        (1.0, 4.0),
    )
    g4_params: tuple[tuple[float, float, int], ...] = (
        (0.1, 1.0, 1),
        (0.1, 1.0, -1),
        (0.5, 2.0, 1),
        (0.5, 2.0, -1),
    )


@dataclass(frozen=True)
class WorkflowConfig:
    root: Path = DATABASE_ROOT
    potential_file: Path = WORKSPACE_ROOT / "EAM" / "NiAlRe.eam.alloy"
    hpc: HpcConfig = field(default_factory=HpcConfig)
    md: MdConfig = field(default_factory=MdConfig)
    acsf: AcsfConfig = field(default_factory=AcsfConfig)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["root"] = str(self.root)
        data["potential_file"] = str(self.potential_file)
        return data


DEFAULT_CONFIG = WorkflowConfig()

