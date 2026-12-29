"""Standardized MM/GBSA, Poisson-Boltzmann sensitivity, ProLIF, and hotspot validation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from peptide_md.config import PipelineConfig
from peptide_md.parsers import (
    parse_delta_decomposition_vectors,
    parse_delta_total_energy,
)
from peptide_md.stats import (
    autocorrelation_diagnostics,
    stationarity_split_check,
    temporal_block_ids,
    weighted_block_bootstrap_ci,
)


def compute_stripped_mmpbsa_frames(
    cfg: PipelineConfig,
    sensitivity: bool = False,
) -> tuple[int, int, int]:
    """Compute (start_frame, end_frame, interval) for stripped `complex_center.xtc`.

    `analyze_trajectory` already slices `[analysis_begin_ns, analysis_end_ns]` at
    `interaction_spacing_ns` into `complex_center.xtc`, so frame 1 corresponds to
    `analysis_begin_ns`.
    """
    duration_ns = cfg.analysis.analysis_end_ns - cfg.analysis.analysis_begin_ns
    n_frames = int(round(duration_ns / cfg.analysis.interaction_spacing_ns)) + 1
    spacing_ns = (
        cfg.analysis.mmpbsa_sensitivity_spacing_ns
        if sensitivity
        else cfg.analysis.mmpbsa_spacing_ns
    )
    interval = max(1, int(round(spacing_ns / cfg.analysis.interaction_spacing_ns)))
    return 1, n_frames, interval


def write_mmpbsa_gb_input(
    path: str | Path,
    cfg: PipelineConfig,
    start_frame: int,
    end_frame: int,
    interval: int,
    temperature_k: float | None = None,
    solvated_trajectory: int = 0,
) -> Path:
    """Write a documented gmx_MMPBSA Generalized Born + per-residue decomposition input."""
    temp = float(cfg.md.temperature_k if temperature_k is None else temperature_k)
    an = cfg.analysis
    ie_lines = (
        f"interaction_entropy=1,\n"
        f"ie_segment={int(an.ie_segment)},\n"
        if an.interaction_entropy
        else ""
    )
    text = (
        f"&general\n"
        f'sys_name="{cfg.model_name}_GB",\n'
        f"startframe={int(start_frame)},\n"
        f"endframe={int(end_frame)},\n"
        f"interval={int(interval)},\n"
        f"PBRadii={int(an.gb_radii)},\n"
        f"solvated_trajectory={int(solvated_trajectory)},\n"
        f"{ie_lines}"
        f"temperature={temp:.2f},\n"
        f"/\n"
        f"&gb\n"
        f"igb={int(an.gb_model)},\n"
        f"saltcon={cfg.md.ionic_strength_m:.4f},\n"
        f"intdiel={an.internal_dielectric:.2f},\n"
        f"extdiel={an.external_dielectric:.2f},\n"
        f"surften={an.surface_tension:.4f},\n"
        f"surfoff={an.surface_offset:.4f},\n"
        f"molsurf={int(an.gb_molsurf)},\n"
        f"/\n"
        f"&decomp\n"
        f"idecomp=2,\n"
        f"dec_verbose=0,\n"
        f'print_res="within {an.contact_cutoff_a:.1f}",\n'
        f"csv_format=1,\n"
        f"/\n"
    )
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    return out


def write_mmpbsa_pb_input(
    path: str | Path,
    cfg: PipelineConfig,
    start_frame: int,
    end_frame: int,
    interval: int,
    temperature_k: float | None = None,
    solvated_trajectory: int = 0,
) -> Path:
    """Write a Poisson-Boltzmann sensitivity input for identical trajectory snapshots."""
    temp = float(cfg.md.temperature_k if temperature_k is None else temperature_k)
    an = cfg.analysis
    pb_radii = 7 if cfg.md.force_field == "charmm36m" else 3
    inp = 1 if cfg.md.force_field == "charmm36m" else 2
    text = (
        f"&general\n"
        f'sys_name="{cfg.model_name}_PB_Sensitivity",\n'
        f"startframe={int(start_frame)},\n"
        f"endframe={int(end_frame)},\n"
        f"interval={int(interval)},\n"
        f"PBRadii={pb_radii},\n"
        f"solvated_trajectory={int(solvated_trajectory)},\n"
        f"temperature={temp:.2f},\n"
        f"/\n"
        f"&pb\n"
        f"istrng={cfg.md.ionic_strength_m:.4f},\n"
        f"indi={an.internal_dielectric:.2f},\n"
        f"exdi={an.external_dielectric:.2f},\n"
        f"scale={an.pb_grid_scale:.2f},\n"
        f"fillratio={an.pb_fill_ratio:.2f},\n"
        f"inp={inp},\n"
        f"/\n"
    )
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    return out


def resolve_parent_indices(atom_group_indices: np.ndarray | list[int], raw_indices: tuple[int, ...] | list[int]) -> tuple[int, ...]:
    """Map ProLIF local parent-molecule indices back into global trajectory atom indices."""
    parent = np.asarray(atom_group_indices, dtype=int)
    vals = tuple(int(v) for v in raw_indices)
    if not vals or not all(0 <= v < len(parent) for v in vals):
        raise ValueError("Missing or out-of-range ProLIF parent-molecule atom indices.")
    return tuple(int(parent[v]) for v in vals)


def summarize_mmpbsa_results(
    energy_csv: str | Path,
    decomp_csv: str | Path,
    cfg: PipelineConfig,
    frame_to_time: dict[int, float] | None = None,
    pb_energy_csv: str | Path | None = None,
    out_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Aggregate GB energetics, block-bootstrap 95% CIs, ACF diagnostics, and hotspot recall."""
    decomp_df = parse_delta_decomposition_vectors(decomp_csv)
    unique_frames = np.sort(decomp_df["Frame"].unique().astype(int))

    if frame_to_time is None:
        n_f = len(unique_frames)
        times = np.linspace(
            cfg.analysis.analysis_begin_ns,
            cfg.analysis.analysis_end_ns,
            n_f,
        )
        mapping = {int(f): float(t) for f, t in zip(unique_frames, times)}
    else:
        mapping = frame_to_time

    energy_df = parse_delta_total_energy(
        energy_csv, expected_frames=unique_frames, frame_to_time=mapping
    )
    block_ids, n_blocks = temporal_block_ids(
        energy_df["Time_ns"].to_numpy(float),
        begin_ns=cfg.analysis.analysis_begin_ns,
        end_ns=cfg.analysis.analysis_end_ns,
        block_length_ns=cfg.analysis.block_length_ns,
    )
    energy_df["Block"] = block_ids

    frame_to_block = dict(zip(energy_df["Frame"], energy_df["Block"]))
    decomp_df["Block"] = decomp_df["Frame"].map(frame_to_block)

    rng = np.random.default_rng(cfg.analysis.random_seed)
    draws = rng.integers(0, n_blocks, size=(cfg.analysis.bootstrap_resamples, n_blocks), dtype=np.int64)

    # Overall DELTA_TOTAL block bootstrap & diagnostics
    blk_grp = energy_df.groupby("Block")["DELTA_TOTAL"]
    blk_means = blk_grp.mean().to_numpy(dtype=float)
    blk_counts = blk_grp.count().to_numpy(dtype=float)
    tot_low, tot_high = weighted_block_bootstrap_ci(blk_means, blk_counts, draws=draws)

    acf_diag = autocorrelation_diagnostics(
        energy_df["DELTA_TOTAL"].to_numpy(float), spacing_ns=cfg.analysis.mmpbsa_spacing_ns
    )
    stat_diag = stationarity_split_check(energy_df["DELTA_TOTAL"].to_numpy(float))

    # Per-residue decomposition with block-bootstrap 95% CI
    pivot_tot = decomp_df.pivot(index="Frame", columns="Canonical_ID", values="TOTAL").loc[energy_df["Frame"]]
    res_block_means = pivot_tot.groupby(energy_df["Block"].to_numpy()).mean()
    res_block_counts = pivot_tot.groupby(energy_df["Block"].to_numpy()).count().iloc[:, 0].to_numpy(float)
    res_low, res_high = weighted_block_bootstrap_ci(
        res_block_means.to_numpy(float), res_block_counts, draws=draws
    )

    comp_means = (
        decomp_df.groupby("Canonical_ID")[
            ["Internal", "van der Waals", "Electrostatic", "Polar Solvation", "Non-Polar Solv.", "TOTAL"]
        ]
        .mean()
        .reindex(pivot_tot.columns)
    )
    decomp_summary = comp_means.copy()
    decomp_summary["CI95_Low"] = res_low
    decomp_summary["CI95_High"] = res_high
    decomp_summary = decomp_summary.sort_values("TOTAL").reset_index()

    hotspot_check: dict[str, Any] = {}
    if cfg.analysis.expected_hotspots:
        def _strip_chain(res_id: str) -> str:
            parts = [p.strip().upper() for p in res_id.split(":") if p.strip()]
            return ":".join(parts[-2:]) if len(parts) >= 2 else res_id.strip().upper()

        all_ids = set(decomp_summary["Canonical_ID"])
        all_nochain = {_strip_chain(x) for x in all_ids}
        top10_ids = set(decomp_summary.head(10)["Canonical_ID"])
        top10_nochain = {_strip_chain(x) for x in top10_ids}

        found = [
            h for h in cfg.analysis.expected_hotspots
            if h in all_ids or _strip_chain(h) in all_nochain
        ]
        in_top10 = [
            h for h in cfg.analysis.expected_hotspots
            if h in top10_ids or _strip_chain(h) in top10_nochain
        ]
        hotspot_check = {
            "expected_hotspots": cfg.analysis.expected_hotspots,
            "present_in_decomposition": found,
            "recovered_in_top_10_stabilizing": in_top10,
            "top_10_recall": len(in_top10) / len(cfg.analysis.expected_hotspots),
        }

    pb_summary: dict[str, Any] | None = None
    if pb_energy_csv is not None and Path(pb_energy_csv).is_file():
        pb_df = parse_delta_total_energy(pb_energy_csv)
        pb_summary = {
            "pb_n_frames": int(len(pb_df)),
            "pb_mean_kcal_mol": float(pb_df["DELTA_TOTAL"].mean()),
            "pb_sd_kcal_mol": float(pb_df["DELTA_TOTAL"].std(ddof=1)),
        }

    summary = {
        "model_name": cfg.model_name,
        "gb_n_frames": int(len(energy_df)),
        "gb_mean_kcal_mol": float(energy_df["DELTA_TOTAL"].mean()),
        "gb_sd_kcal_mol": float(energy_df["DELTA_TOTAL"].std(ddof=1)),
        "gb_block_ci95_low_kcal_mol": float(tot_low[0]),
        "gb_block_ci95_high_kcal_mol": float(tot_high[0]),
        "autocorrelation": acf_diag,
        "stationarity": stat_diag,
        "pb_sensitivity": pb_summary,
        "hotspot_validation": hotspot_check,
    }

    if out_dir is not None:
        odir = Path(out_dir)
        odir.mkdir(parents=True, exist_ok=True)
        decomp_summary.to_csv(odir / f"{cfg.model_name}_residue_decomposition_summary.csv", index=False)
        energy_df.to_csv(odir / f"{cfg.model_name}_frame_energies.csv", index=False)
        (odir / f"{cfg.model_name}_energetics_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )

    return {"summary": summary, "energy_df": energy_df, "decomp_summary_df": decomp_summary}


def _parse_ndx_groups(ndx_path: str | Path) -> dict[str, np.ndarray]:
    """Parse 1-based GROMACS `.ndx` atom groups into 0-based NumPy index arrays."""
    groups: dict[str, list[int]] = {}
    current: str | None = None
    for raw in Path(ndx_path).read_text(encoding="utf-8").splitlines():
        line = raw.split(";", 1)[0].strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            current = line[1:-1].strip()
            groups.setdefault(current, [])
        elif current is not None:
            groups[current].extend(int(tok) - 1 for tok in line.split())
    return {name: np.asarray(idxs, dtype=int) for name, idxs in groups.items()}


def run_prolif_fingerprints(
    tpr_path: str | Path,
    xtc_path: str | Path,
    receptor_sel: str = "Receptor",
    ligand_sel: str = "Ligand",
    out_csv: str | Path = "prolif.csv",
    step: int = 1,
    n_jobs: int = 1,
    ligand_sdf: str | Path | None = None,
    ndx_path: str | Path | None = None,
) -> pd.DataFrame:
    """Compute receptor-ligand ProLIF interaction occupancy fingerprints across a trajectory.

    Supports resolving `receptor_sel` and `ligand_sel` directly from a GROMACS
    `.ndx` file (`ndx_path`), avoiding missing `chainID` attributes in `.tpr` topologies.
    """
    import MDAnalysis as mda
    import prolif as plf

    universe = mda.Universe(str(tpr_path), str(xtc_path))
    # Populate elements from atomic masses so GAFF2/CGenFF ligands work with ProLIF/RDKit
    try:
        from MDAnalysis.topology.guessers import guess_atom_element

        mass_table = [
            (1.5, "H"), (11.5, "B"), (13.0, "C"), (15.0, "N"), (17.5, "O"),
            (20.0, "F"), (23.5, "Na"), (25.0, "Mg"), (31.5, "P"), (33.5, "S"),
            (37.0, "Cl"), (40.5, "Ca"), (81.0, "Br"), (130.0, "I"),
        ]
        elems = []
        for atom in universe.atoms:
            m = float(atom.mass)
            el = next((sym for hi, sym in mass_table if m <= hi), None)
            if el is None:
                el = guess_atom_element(atom.name)
            elems.append(el)
        universe.add_TopologyAttr("elements", elems)
    except Exception:
        pass

    ndx_groups = _parse_ndx_groups(ndx_path) if ndx_path is not None and Path(ndx_path).is_file() else {}

    rec = (
        universe.atoms[ndx_groups[receptor_sel]]
        if receptor_sel in ndx_groups
        else universe.select_atoms(receptor_sel)
    )
    lig = (
        universe.atoms[ndx_groups[ligand_sel]]
        if ligand_sel in ndx_groups
        else universe.select_atoms(ligand_sel)
    )
    if rec.n_atoms == 0 or lig.n_atoms == 0:
        raise ValueError(f"Empty ProLIF selection: receptor={rec.n_atoms}, ligand={lig.n_atoms}.")

    fp = plf.Fingerprint()
    ran_with_template = False
    if ligand_sdf is not None and Path(ligand_sdf).is_file():
        try:
            from rdkit import Chem
            from MDAnalysis.converters.RDKitInferring import TemplateInferrer

            template = next(Chem.SDMolSupplier(str(ligand_sdf), removeHs=False), None)
            if template is not None:
                fp.run(
                    universe.trajectory[::step],
                    lig,
                    rec,
                    n_jobs=n_jobs,
                    converter_kwargs=({"inferrer": TemplateInferrer(template), "force": True}, {"force": True}),
                )
                ran_with_template = True
        except Exception:
            ran_with_template = False

    if not ran_with_template:
        fp.run(
            universe.trajectory[::step],
            lig,
            rec,
            n_jobs=n_jobs,
            converter_kwargs=({"force": True}, {"force": True}),
        )

    df = fp.to_dataframe()
    out = Path(out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out)
    return df
