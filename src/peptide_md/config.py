"""Typed YAML configuration schema and strict biophysical/sampling validation."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import re
from typing import Any
import yaml

SUPPORTED_FORCE_FIELDS = ("charmm36m", "amber99sb-ildn", "oplsaa")
SUPPORTED_LIGAND_TYPES = ("peptide", "protein", "small_molecule")
SUPPORTED_LIGAND_FFS = ("gaff2", "gaff", "cgenff")
GB_MODEL_NAMES: dict[int, str] = {
    1: "GB-HCT",
    2: "GB-OBC1",
    5: "GB-OBC2",
    7: "GB-Neck",
    8: "GB-Neck2",
}
GB_RECOMMENDED_RADII: dict[int, int] = {1: 2, 2: 3, 5: 3, 7: 1, 8: 4}
GB_RADII_NAMES: dict[int, str] = {1: "bondi", 2: "mbondi", 3: "mbondi2", 4: "mbondi3"}

_MODEL_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


def _is_positive_finite(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and float(value) > 0.0
    )


def _is_nonneg_finite(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and float(value) >= 0.0
    )


def _is_exact_integer_ratio(numerator: float, denominator: float, tol: float = 1e-9) -> bool:
    ratio = numerator / denominator
    return math.isclose(ratio, round(ratio), rel_tol=0.0, abs_tol=tol)


@dataclass
class MDRunConfig:
    """Simulation setup and GROMACS execution parameters."""

    force_field: str = "charmm36m"
    water_model: str = "tip3p"
    temperature_k: float = 300.0
    ionic_strength_m: float = 0.15
    cation: str = "K"
    anion: str = "CL"
    box_padding_nm: float = 1.2
    box_type: str = "cubic"
    production_ns: float = 20.0
    dt_ps: float = 0.002
    save_interval_ps: float = 10.0
    random_seed: int = 202601

    def validate(self) -> None:
        if self.force_field not in SUPPORTED_FORCE_FIELDS:
            raise ValueError(
                f"Unsupported force_field={self.force_field!r}; choose from {SUPPORTED_FORCE_FIELDS}."
            )
        if not isinstance(self.water_model, str) or not self.water_model.strip():
            raise ValueError("water_model must be a non-empty string.")
        if not _is_positive_finite(self.temperature_k):
            raise ValueError("temperature_k must be positive and finite.")
        if not _is_nonneg_finite(self.ionic_strength_m):
            raise ValueError("ionic_strength_m must be non-negative and finite.")
        if not _is_positive_finite(self.box_padding_nm):
            raise ValueError("box_padding_nm must be positive and finite.")
        if self.box_type not in {"cubic", "dodecahedron", "octahedron"}:
            raise ValueError(
                f"Unsupported box_type={self.box_type!r}; choose 'cubic', 'dodecahedron', or 'octahedron'."
            )
        if not _is_positive_finite(self.production_ns):
            raise ValueError("production_ns must be positive and finite.")
        if not _is_positive_finite(self.dt_ps):
            raise ValueError("dt_ps must be positive and finite.")
        if not _is_positive_finite(self.save_interval_ps):
            raise ValueError("save_interval_ps must be positive and finite.")
        if not _is_exact_integer_ratio(self.save_interval_ps, self.dt_ps):
            raise ValueError("save_interval_ps must be an integer multiple of dt_ps.")


@dataclass
class AnalysisConfig:
    """Post-MD stability, free-energy landscape, and MM/GBSA-PBSA settings."""

    equil_discard_ns: float = 4.0
    analysis_begin_ns: float = 4.0
    analysis_end_ns: float = 20.0
    interaction_spacing_ns: float = 0.2
    mmpbsa_spacing_ns: float = 0.4
    mmpbsa_sensitivity_spacing_ns: float = 0.8
    block_length_ns: float = 2.0
    bootstrap_resamples: int = 2000
    random_seed: int = 20260801
    gb_model: int = 5
    gb_radii: int = 3
    internal_dielectric: float = 1.0
    external_dielectric: float = 78.5
    surface_tension: float = 0.0072
    surface_offset: float = 0.0
    gb_molsurf: int = 0
    run_pb_sensitivity: bool = True
    pb_grid_scale: float = 2.0
    pb_fill_ratio: float = 4.0
    contact_cutoff_a: float = 4.5
    hbond_da_cutoff_a: float = 3.5
    hbond_angle_cutoff_deg: float = 150.0
    interaction_entropy: bool = True
    ie_segment: int = 25
    expected_hotspots: list[str] = field(default_factory=list)

    def validate(self, production_ns: float, force_field: str) -> list[str]:
        warnings: list[str] = []
        if not _is_nonneg_finite(self.equil_discard_ns):
            raise ValueError("equil_discard_ns must be non-negative and finite.")
        if not _is_nonneg_finite(self.analysis_begin_ns) or not _is_positive_finite(self.analysis_end_ns):
            raise ValueError("analysis_begin_ns must be >= 0 and analysis_end_ns must be > 0.")
        if self.analysis_begin_ns >= self.analysis_end_ns:
            raise ValueError("analysis_begin_ns must be strictly smaller than analysis_end_ns.")
        if self.analysis_end_ns > production_ns + 1e-9:
            raise ValueError(
                f"analysis_end_ns ({self.analysis_end_ns}) cannot exceed md.production_ns ({production_ns})."
            )
        duration = self.analysis_end_ns - self.analysis_begin_ns
        for name, val in [
            ("interaction_spacing_ns", self.interaction_spacing_ns),
            ("mmpbsa_spacing_ns", self.mmpbsa_spacing_ns),
            ("mmpbsa_sensitivity_spacing_ns", self.mmpbsa_sensitivity_spacing_ns),
            ("block_length_ns", self.block_length_ns),
        ]:
            if not _is_positive_finite(val):
                raise ValueError(f"{name} must be positive and finite.")
            if not _is_exact_integer_ratio(duration, val):
                raise ValueError(
                    f"{name} ({val} ns) must divide the analysis duration ({duration} ns) evenly."
                )

        if self.mmpbsa_spacing_ns < self.interaction_spacing_ns - 1e-9 or not _is_exact_integer_ratio(
            self.mmpbsa_spacing_ns, self.interaction_spacing_ns
        ):
            raise ValueError(
                "mmpbsa_spacing_ns must be an integer multiple (>= 1) of interaction_spacing_ns."
            )
        sens_ratio = self.mmpbsa_sensitivity_spacing_ns / self.mmpbsa_spacing_ns
        if sens_ratio < 2.0 - 1e-9 or not _is_exact_integer_ratio(
            self.mmpbsa_sensitivity_spacing_ns, self.mmpbsa_spacing_ns
        ):
            raise ValueError(
                "mmpbsa_sensitivity_spacing_ns must be an integer multiple >= 2 of mmpbsa_spacing_ns."
            )

        block_count = round(duration / self.block_length_ns)
        if block_count < 2:
            raise ValueError("Analysis window must contain at least 2 temporal blocks.")
        if block_count < 5:
            warnings.append(
                f"Fewer than 5 temporal blocks ({block_count}); block-bootstrap CIs may be wide."
            )
        if self.block_length_ns < max(self.interaction_spacing_ns, self.mmpbsa_spacing_ns):
            raise ValueError("block_length_ns cannot be shorter than the primary sampling intervals.")
        if not isinstance(self.bootstrap_resamples, int) or isinstance(self.bootstrap_resamples, bool) or self.bootstrap_resamples < 100:
            raise ValueError("bootstrap_resamples must be an integer >= 100.")

        if self.gb_model not in GB_MODEL_NAMES:
            raise ValueError(f"Unsupported gb_model={self.gb_model}; choose from {sorted(GB_MODEL_NAMES)}.")
        expected_radii = GB_RECOMMENDED_RADII[self.gb_model]
        if self.gb_radii != expected_radii:
            raise ValueError(
                f"gb_model={self.gb_model} ({GB_MODEL_NAMES[self.gb_model]}) requires "
                f"PBRadii={expected_radii} ({GB_RADII_NAMES[expected_radii]}); got {self.gb_radii}."
            )

        if not _is_positive_finite(self.internal_dielectric) or not _is_positive_finite(self.external_dielectric):
            raise ValueError("Dielectric constants must be positive and finite.")
        if not _is_nonneg_finite(self.surface_tension) or not isinstance(self.surface_offset, (int, float)) or not math.isfinite(self.surface_offset):
            raise ValueError("surface_tension must be >= 0 and surface_offset must be finite.")
        if self.gb_molsurf not in {0, 1}:
            raise ValueError("gb_molsurf must be 0 (LCPO) or 1 (molsurf).")

        if self.run_pb_sensitivity:
            if not _is_positive_finite(self.pb_grid_scale):
                raise ValueError("pb_grid_scale must be positive and finite.")
            if not _is_positive_finite(self.pb_fill_ratio) or self.pb_fill_ratio <= 1.0:
                raise ValueError("pb_fill_ratio must be finite and > 1.0.")
            if force_field not in SUPPORTED_FORCE_FIELDS:
                raise ValueError(f"PB sensitivity requires a supported force_field, got {force_field!r}.")

        if not _is_positive_finite(self.contact_cutoff_a) or not _is_positive_finite(self.hbond_da_cutoff_a):
            raise ValueError("Distance cutoffs must be positive and finite.")
        if not _is_positive_finite(self.hbond_angle_cutoff_deg) or self.hbond_angle_cutoff_deg > 180.0:
            raise ValueError("hbond_angle_cutoff_deg must be in (0, 180].")
        if not isinstance(self.interaction_entropy, bool):
            raise ValueError("interaction_entropy must be a boolean.")
        if (
            not isinstance(self.ie_segment, int)
            or isinstance(self.ie_segment, bool)
            or not (1 <= self.ie_segment <= 100)
        ):
            raise ValueError("ie_segment must be an integer between 1 and 100.")

        return warnings


@dataclass
class PipelineConfig:
    """Top-level pipeline configuration covering structure prep, MD, and analysis."""

    model_name: str = "Complex"
    pdb_id: str | None = None
    ligand_type: str = "peptide"
    ligand_resname: str | None = None
    ligand_charge: int = 0
    ligand_ff: str = "gaff2"
    receptor_chains: list[str] = field(default_factory=lambda: ["A"])
    ligand_chains: list[str] = field(default_factory=lambda: ["B"])
    receptor_molecules: list[str] = field(default_factory=list)
    ligand_molecules: list[str] = field(default_factory=list)
    cofactor_resnames: list[str] = field(default_factory=list)
    trim_regions: dict[str, list[list[int]]] = field(default_factory=dict)
    md: MDRunConfig = field(default_factory=MDRunConfig)
    analysis: AnalysisConfig = field(default_factory=AnalysisConfig)

    def validate(self) -> list[str]:
        if not isinstance(self.model_name, str) or not _MODEL_NAME_RE.fullmatch(self.model_name):
            raise ValueError(
                "model_name must start with an alphanumeric character and contain only "
                "letters, numbers, underscores, dots, or hyphens."
            )
        if self.ligand_type not in SUPPORTED_LIGAND_TYPES:
            raise ValueError(
                f"Unsupported ligand_type={self.ligand_type!r}; choose from {SUPPORTED_LIGAND_TYPES}."
            )
        if not self.receptor_chains:
            raise ValueError("receptor_chains must be non-empty.")
        rec_set = set(self.receptor_chains)
        if len(rec_set) != len(self.receptor_chains):
            raise ValueError("Duplicate chain IDs found within receptor_chains.")

        if self.ligand_type in {"peptide", "protein"}:
            if not self.ligand_chains:
                raise ValueError("ligand_chains must be non-empty for peptide/protein complexes.")
            lig_set = set(self.ligand_chains)
            if len(lig_set) != len(self.ligand_chains):
                raise ValueError("Duplicate chain IDs found within ligand_chains.")
            overlap = rec_set & lig_set
            if overlap:
                raise ValueError(
                    f"receptor_chains and ligand_chains must be disjoint; overlap={sorted(overlap)}."
                )
        else:
            if (
                not isinstance(self.ligand_resname, str)
                or not self.ligand_resname.strip()
                or not self.ligand_resname.strip().isalnum()
                or len(self.ligand_resname.strip()) > 5
            ):
                raise ValueError(
                    "ligand_resname must be a non-empty 1-5 character alphanumeric residue name "
                    "when ligand_type == 'small_molecule'."
                )
            if not isinstance(self.ligand_charge, int) or isinstance(self.ligand_charge, bool):
                raise ValueError("ligand_charge must be an integer.")
            if self.ligand_ff not in SUPPORTED_LIGAND_FFS:
                raise ValueError(
                    f"Unsupported ligand_ff={self.ligand_ff!r}; choose from {SUPPORTED_LIGAND_FFS}."
                )

        if self.receptor_molecules and self.ligand_molecules:
            mol_overlap = set(self.receptor_molecules) & set(self.ligand_molecules)
            if mol_overlap:
                raise ValueError(
                    f"receptor_molecules and ligand_molecules must be disjoint; overlap={sorted(mol_overlap)}."
                )

        self.md.validate()
        return self.analysis.validate(
            production_ns=self.md.production_ns,
            force_field=self.md.force_field,
        )


def load_config(path: str | Path) -> PipelineConfig:
    """Load and validate a YAML pipeline configuration file."""
    cfg_path = Path(path)
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected a YAML mapping in {cfg_path}.")

    md_raw = raw.get("md") or {}
    an_raw = raw.get("analysis") or {}
    if not isinstance(md_raw, dict) or not isinstance(an_raw, dict):
        raise ValueError("'md' and 'analysis' sections must be YAML mappings.")

    config = PipelineConfig(
        model_name=raw.get("model_name", "Complex"),
        pdb_id=raw.get("pdb_id"),
        ligand_type=raw.get("ligand_type", "peptide"),
        ligand_resname=raw.get("ligand_resname"),
        ligand_charge=raw.get("ligand_charge", 0),
        ligand_ff=raw.get("ligand_ff", "gaff2"),
        receptor_chains=list(raw.get("receptor_chains", ["A"])),
        ligand_chains=list(raw.get("ligand_chains", ["B"])) if "ligand_chains" in raw else ["B"],
        receptor_molecules=list(raw.get("receptor_molecules", [])),
        ligand_molecules=list(raw.get("ligand_molecules", [])),
        cofactor_resnames=list(raw.get("cofactor_resnames", [])),
        trim_regions=dict(raw.get("trim_regions", {})),
        md=MDRunConfig(**md_raw),
        analysis=AnalysisConfig(**an_raw),
    )
    config.validate()
    return config
