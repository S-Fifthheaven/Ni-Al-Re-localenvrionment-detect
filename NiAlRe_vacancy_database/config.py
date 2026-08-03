#!/usr/bin/env python3
"""Shared configuration for the Ni-Al-Re vacancy database workflow."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
DATABASE_ROOT = WORKSPACE_ROOT / "NiAlRe_vacancy_database" / "runs"
TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"

ELEMENTS = ("Al", "Ni", "Re")
TYPE_TO_ELEMENT = {1: "Al", 2: "Ni", 3: "Re"}
ELEMENT_TO_TYPE = {value: key for key, value in TYPE_TO_ELEMENT.items()}
TYPE_TO_Z = {1: 13, 2: 28, 3: 75}
ELEMENT_TO_Z = {"Ni": 28, "Al": 13, "Re": 75}
BOND_TYPES = ("Al-Al", "Al-Ni", "Al-Re", "Ni-Ni", "Ni-Re", "Re-Re")
TEMPERATURES = tuple(range(300, 1401, 50))


@dataclass(frozen=True)
class HpcConfig:
    max_cores: int = 320
    unbias_ncpus: int = 32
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
class InitialStructureConfig:
    repetitions: tuple[int, int, int] = (20, 20, 20)
    lattice_constant: float = 3.57
    re_at_percent_values: tuple[float, ...] = (0.0, 1.0, 2.0, 3.0, 4.0, 6.0)
    re_a_fractions: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)
    anti_percent_values: tuple[float, ...] = (0.005, 0.15, 0.5, 0.75, 1.5)
    anti_a_fractions: tuple[float, ...] = (0.0, 0.5, 1.0)


@dataclass(frozen=True)
class PreMcmdRelaxConfig:
    npt_steps: int = 20_000
    target_pressure_bar: float = 0.0
    temp_damp_ps: float = 0.1
    pressure_damp_ps: float = 1.0


@dataclass(frozen=True)
class AdaptiveMcmdConfig:
    chunk_steps: int = 20_000
    min_chunks: int = 5
    max_chunks: int = 25
    swap_interval: int = 100
    swap_attempts_major: int = 20
    swap_attempts_minor: int = 10
    min_new_acsf: int = 3
    patience: int = 5
    signature_cap: int = 5
    min_acsf_distance: float = 0.05


@dataclass(frozen=True)
class WorkflowConfig:
    root: Path = DATABASE_ROOT
    potential_file: Path = WORKSPACE_ROOT / "EAM" / "NiAlRe.eam.alloy"
    hpc: HpcConfig = field(default_factory=HpcConfig)
    md: MdConfig = field(default_factory=MdConfig)
    acsf: AcsfConfig = field(default_factory=AcsfConfig)
    initial: InitialStructureConfig = field(default_factory=InitialStructureConfig)
    pre_mcmd_relax: PreMcmdRelaxConfig = field(default_factory=PreMcmdRelaxConfig)
    adaptive_mcmd: AdaptiveMcmdConfig = field(default_factory=AdaptiveMcmdConfig)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["root"] = str(self.root)
        data["potential_file"] = str(self.potential_file)
        return data


DEFAULT_CONFIG = WorkflowConfig()
