"""PBC cleanup, structural stability metrics, native contacts Q, and 2D PCA/FEL analysis."""

from __future__ import annotations

from collections import OrderedDict
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from peptide_md.config import PipelineConfig
from peptide_md.parsers import (
    parse_gmx_cluster_log,
    parse_gmx_dssp_dat,
    parse_xvg,
)
from peptide_md.prep import kabsch_rmsd
from peptide_md.runner import run_checked
from peptide_md.stats import stationarity_split_check


def write_ndx(path: str | Path, groups: dict[str, list[int]], width: int = 15) -> Path:
    """Write a GROMACS .ndx index file from 1-based atom indices."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for name, atoms in groups.items():
            handle.write(f"[ {name} ]\n")
            for i in range(0, len(atoms), width):
                handle.write(" ".join(map(str, atoms[i : i + width])) + "\n")
    return out


def radius_of_gyration_nm(coords_a: np.ndarray, masses: np.ndarray) -> float:
    """Mass-weighted radius of gyration in nanometers from Angstrom coordinates."""
    xyz = np.asarray(coords_a, dtype=np.float64)
    w = np.asarray(masses, dtype=np.float64)
    total_mass = float(w.sum())
    if total_mass <= 0.0 or len(xyz) != len(w):
        raise ValueError("Masses must be positive and match coordinate row count.")
    com = np.average(xyz, axis=0, weights=w)
    sq_dist = np.sum((xyz - com) ** 2, axis=1)
    return math.sqrt(float(np.dot(w, sq_dist)) / total_mass) / 10.0


def iterative_kabsch_rmsf_nm(coords_a: np.ndarray, n_passes: int = 2) -> np.ndarray:
    """Compute per-atom RMSF (nm) after iterative mean-structure Kabsch superposition."""
    traj = np.asarray(coords_a, dtype=np.float64)
    if traj.ndim != 3 or traj.shape[0] < 2 or traj.shape[1] < 3 or traj.shape[2] != 3:
        raise ValueError("coords_a must have shape (N_frames>=2, N_atoms>=3, 3).")

    ref = traj[0] - traj[0].mean(axis=0)
    aligned = np.empty_like(traj)
    for _ in range(max(1, n_passes)):
        for fi in range(traj.shape[0]):
            mob = traj[fi] - traj[fi].mean(axis=0)
            _, rot, _ = kabsch_rmsd(mob, ref)
            aligned[fi] = mob @ rot.T
        ref = aligned.mean(axis=0)
        ref -= ref.mean(axis=0)

    mean_pos = aligned.mean(axis=0)
    return np.sqrt(np.mean(np.sum((aligned - mean_pos[None, :, :]) ** 2, axis=2), axis=0)) / 10.0


def receptor_fitted_ligand_rmsd_nm(
    rec_coords_a: np.ndarray,
    lig_coords_a: np.ndarray,
    ref_rec_a: np.ndarray,
    ref_lig_a: np.ndarray,
) -> float:
    """Compute ligand RMSD (nm) in the receptor-superposed reference frame (pose drift)."""
    mob_rec = np.asarray(rec_coords_a, dtype=np.float64)
    mob_lig = np.asarray(lig_coords_a, dtype=np.float64)
    ref_rec = np.asarray(ref_rec_a, dtype=np.float64)
    ref_lig = np.asarray(ref_lig_a, dtype=np.float64)

    _, rot, trans = kabsch_rmsd(mob_rec, ref_rec)
    lig_aligned = mob_lig @ rot.T + trans
    return float(np.sqrt(np.mean(np.sum((lig_aligned - ref_lig) ** 2, axis=1)))) / 10.0


def _pairwise_distances_a(pts_a: np.ndarray, pts_b: np.ndarray) -> np.ndarray:
    diff = pts_a[:, None, :] - pts_b[None, :, :]
    return np.sqrt(np.sum(diff * diff, axis=2))


def native_contacts_q(
    coords_rec_a: np.ndarray,
    coords_lig_a: np.ndarray,
    ref_rec_a: np.ndarray,
    ref_lig_a: np.ndarray,
    cutoff_a: float = 4.5,
    beta: float = 5.0,
    lam: float = 1.8,
) -> float:
    """Best-Hummer-Eaton fraction of native heavy-atom interface contacts Q in [0, 1]."""
    ref_d = _pairwise_distances_a(np.asarray(ref_rec_a, float), np.asarray(ref_lig_a, float))
    i_idx, j_idx = np.where(ref_d <= float(cutoff_a))
    if len(i_idx) == 0:
        raise ValueError("Reference structure has zero heavy-atom contacts within cutoff_a.")

    r0 = ref_d[i_idx, j_idx]
    cur_rec = np.asarray(coords_rec_a, dtype=float)
    cur_lig = np.asarray(coords_lig_a, dtype=float)
    r = np.linalg.norm(cur_rec[i_idx] - cur_lig[j_idx], axis=1)
    q_terms = 1.0 / (1.0 + np.exp(float(beta) * (r - float(lam) * r0)))
    return float(np.mean(q_terms))


def compute_pca_fel(
    ca_coords_a: np.ndarray,
    temperature_k: float = 300.0,
    bins: int = 40,
) -> dict[str, Any]:
    """Compute top-2 C-alpha Cartesian PCA coordinates and 2D Boltzmann FEL (kJ/mol)."""
    traj = np.asarray(ca_coords_a, dtype=np.float64)
    if traj.ndim != 3 or traj.shape[0] < 10 or traj.shape[1] < 3 or traj.shape[2] != 3:
        raise ValueError("ca_coords_a must have shape (N_frames>=10, N_ca>=3, 3).")

    # Align trajectory onto frame 0 before PCA
    ref = traj[0] - traj[0].mean(axis=0)
    aligned = np.empty_like(traj)
    for fi in range(traj.shape[0]):
        mob = traj[fi] - traj[fi].mean(axis=0)
        _, rot, _ = kabsch_rmsd(mob, ref)
        aligned[fi] = mob @ rot.T

    flat_nm = aligned.reshape(traj.shape[0], -1) / 10.0
    centered = flat_nm - flat_nm.mean(axis=0, keepdims=True)
    _, s_vals, vt = np.linalg.svd(centered, full_matrices=False)
    projections = centered @ vt[:2].T
    var = (s_vals**2) / max(len(centered) - 1, 1)
    explained = var[:2] / max(float(var.sum()), 1e-12)

    pc1, pc2 = projections[:, 0], projections[:, 1]
    nb = int(bins)
    x_span = max(float(pc1.max() - pc1.min()), 1e-6)
    y_span = max(float(pc2.max() - pc2.min()), 1e-6)
    x_edges = np.linspace(float(pc1.min()) - 0.12 * x_span, float(pc1.max()) + 0.12 * x_span, nb + 1)
    y_edges = np.linspace(float(pc2.min()) - 0.12 * y_span, float(pc2.max()) + 0.12 * y_span, nb + 1)
    x_centers = 0.5 * (x_edges[:-1] + x_edges[1:])
    y_centers = 0.5 * (y_edges[:-1] + y_edges[1:])

    try:
        from scipy.stats import gaussian_kde

        kde = gaussian_kde(np.vstack([pc1, pc2]))
        gx, gy = np.meshgrid(x_centers, y_centers, indexing="ij")
        dens = kde(np.vstack([gx.ravel(), gy.ravel()])).reshape(nb, nb)
        prob = np.where(dens >= 0.015 * float(dens.max()), dens, 0.0)
        total_p = float(prob.sum())
        prob = prob / total_p if total_p > 0.0 else prob
    except Exception:
        hist, x_edges, y_edges = np.histogram2d(pc1, pc2, bins=nb)
        prob = hist / max(float(hist.sum()), 1.0)

    k_b_kj_mol_k = 0.00831446261815324
    kbt = k_b_kj_mol_k * float(temperature_k)

    with np.errstate(divide="ignore"):
        raw_g = np.where(prob > 0.0, -kbt * np.log(prob), np.nan)
    min_g = float(np.nanmin(raw_g))
    fel_kj_mol = raw_g - min_g

    ix, iy = np.unravel_index(int(np.nanargmin(fel_kj_mol)), fel_kj_mol.shape)
    cx = 0.5 * (x_edges[ix] + x_edges[ix + 1])
    cy = 0.5 * (y_edges[iy] + y_edges[iy + 1])
    min_frame_idx = int(np.argmin((pc1 - cx) ** 2 + (pc2 - cy) ** 2))

    return {
        "pc1_nm": pc1,
        "pc2_nm": pc2,
        "explained_variance_ratio": explained,
        "x_edges_nm": x_edges,
        "y_edges_nm": y_edges,
        "fel_kj_mol": fel_kj_mol,
        "min_frame_index": min_frame_idx,
        "min_pc1_nm": float(pc1[min_frame_idx]),
        "min_pc2_nm": float(pc2[min_frame_idx]),
    }


def compute_dccm(ca_coords_a: np.ndarray, n_passes: int = 2) -> np.ndarray:
    """Compute normalized C-alpha Dynamic Cross-Correlation Matrix C_ij in [-1, 1]."""
    traj = np.asarray(ca_coords_a, dtype=np.float64)
    if traj.ndim != 3 or traj.shape[0] < 3 or traj.shape[1] < 3 or traj.shape[2] != 3:
        raise ValueError("ca_coords_a must have shape (N_frames>=3, N_atoms>=3, 3).")

    ref = traj[0] - traj[0].mean(axis=0)
    aligned = np.empty_like(traj)
    for _ in range(max(1, n_passes)):
        for fi in range(traj.shape[0]):
            mob = traj[fi] - traj[fi].mean(axis=0)
            _, rot, _ = kabsch_rmsd(mob, ref)
            aligned[fi] = mob @ rot.T
        ref = aligned.mean(axis=0)
        ref -= ref.mean(axis=0)

    dr = aligned - aligned.mean(axis=0, keepdims=True)
    cov = np.einsum("tik,tjk->ij", dr, dr) / float(traj.shape[0])
    diag = np.diag(cov)
    denom = np.sqrt(np.outer(diag, diag))
    with np.errstate(divide="ignore", invalid="ignore"):
        dccm = np.where(denom > 1e-12, cov / denom, 0.0)
    np.fill_diagonal(dccm, 1.0)
    return np.clip(dccm, -1.0, 1.0)


def run_dssp_analysis(
    tpr_path: str | Path,
    xtc_path: str | Path,
    ndx_path: str | Path,
    group_name: str,
    out_dir: str | Path,
    gmx_bin: str = "gmx",
) -> dict[str, Any]:
    """Run `gmx dssp` secondary-structure timeline analysis and persist summary/matrix."""
    odir = Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)
    dssp_dat = odir / "dssp.dat"
    dssp_num = odir / "dssp_num.xvg"

    run_checked(
        [
            gmx_bin, "dssp",
            "-s", str(tpr_path),
            "-f", str(xtc_path),
            "-n", str(ndx_path),
            "-sel", f'group "{group_name}"',
            "-o", str(dssp_dat),
            "-num", str(dssp_num),
        ],
        log_path=odir / "gmx_dssp.log",
    )
    parsed = parse_gmx_dssp_dat(dssp_dat)
    np.savez(
        odir / "dssp_matrix.npz",
        matrix=parsed["matrix"],
        helix_pct_per_frame=parsed["helix_pct_per_frame"],
        sheet_pct_per_frame=parsed["sheet_pct_per_frame"],
        turn_pct_per_frame=parsed["turn_pct_per_frame"],
        coil_pct_per_frame=parsed["coil_pct_per_frame"],
        per_residue_helix_pct=parsed["per_residue_helix_pct"],
        per_residue_sheet_pct=parsed["per_residue_sheet_pct"],
    )
    summary = {
        "group_name": group_name,
        "n_frames": parsed["n_frames"],
        "n_residues": parsed["n_residues"],
        "mean_helix_pct": parsed["mean_helix_pct"],
        "mean_sheet_pct": parsed["mean_sheet_pct"],
    }
    (odir / "dssp_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return parsed


def run_gromos_clustering(
    tpr_path: str | Path,
    xtc_path: str | Path,
    ndx_path: str | Path,
    out_dir: str | Path,
    fit_group: str = "Backbone_Receptor",
    cluster_group: str = "Ligand",
    cutoff_nm: float = 0.20,
    gmx_bin: str = "gmx",
) -> dict[str, Any]:
    """Run GROMACS GROMOS conformational clustering and extract medoid structures."""
    odir = Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)
    medoids_pdb = odir / "clusters_medoids.pdb"
    cluster_log = odir / "cluster.log"

    run_checked(
        [
            gmx_bin, "cluster",
            "-s", str(tpr_path),
            "-f", str(xtc_path),
            "-n", str(ndx_path),
            "-method", "gromos",
            "-cutoff", f"{cutoff_nm:g}",
            "-cl", str(medoids_pdb),
            "-g", str(cluster_log),
        ],
        stdin_text=f"{fit_group}\n{cluster_group}\n",
        log_path=odir / "gmx_cluster.log",
    )
    clusters = parse_gmx_cluster_log(cluster_log)
    result = {
        "clusters": clusters,
        "medoids_pdb": str(medoids_pdb),
        "n_clusters": len(clusters),
        "top_cluster_occupancy_pct": clusters[0]["occupancy_pct"],
    }
    (odir / "cluster_summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def _resolve_complex_groups(
    tpr_path: Path, cfg: PipelineConfig
) -> tuple[Any, list[dict[str, Any]], list[dict[str, Any]]]:
    """Resolve receptor chains and ligand group(s) for peptide, PPI, or small-molecule runs."""
    import MDAnalysis as mda

    universe = mda.Universe(str(tpr_path))
    protein_mols: list[dict[str, Any]] = []
    for mtype in dict.fromkeys(universe.atoms.moltypes):
        ag = universe.atoms[universe.atoms.moltypes == mtype]
        n_ca = int(np.count_nonzero((ag.names == "CA") & (ag.masses < 20.0)))
        if n_ca < 5:
            continue
        for mnum in np.unique(ag.molnums):
            sub = ag[ag.molnums == mnum]
            protein_mols.append(
                {
                    "moltype": str(mtype),
                    "molnum": int(mnum),
                    "label": f"{mtype}_{mnum}" if len(np.unique(ag.molnums)) > 1 else str(mtype),
                    "n_res": int(sub.n_residues),
                    "n_atoms": int(sub.n_atoms),
                    "indices_0": sub.indices.astype(int),
                }
            )

    if cfg.ligand_type == "small_molecule":
        if not protein_mols:
            raise ValueError(f"Expected >= 1 receptor protein chain in {tpr_path}.")
        resname = (cfg.ligand_resname or "LIG").strip().upper()
        lig_ag = universe.select_atoms(f"resname {resname}")
        if lig_ag.n_atoms == 0:
            lig_ag = universe.atoms[universe.atoms.moltypes == resname]
        if lig_ag.n_atoms == 0:
            raise ValueError(f"Small-molecule ligand {resname!r} not found in {tpr_path}.")
        ligand_groups = [
            {
                "moltype": resname,
                "molnum": int(np.unique(lig_ag.molnums)[0]),
                "label": resname,
                "n_res": int(lig_ag.n_residues),
                "n_atoms": int(lig_ag.n_atoms),
                "indices_0": lig_ag.indices.astype(int),
            }
        ]
        if cfg.receptor_molecules:
            rec_set = set(cfg.receptor_molecules)
            receptors = [m for m in protein_mols if m["moltype"] in rec_set or m["label"] in rec_set]
            if receptors:
                return universe, receptors, ligand_groups
        return universe, protein_mols, ligand_groups

    if len(protein_mols) < 2:
        raise ValueError(f"Expected >= 2 protein chains in {tpr_path}; found {len(protein_mols)}.")

    if cfg.receptor_molecules and cfg.ligand_molecules:
        rec_set = set(cfg.receptor_molecules)
        lig_set = set(cfg.ligand_molecules)
        receptors = [m for m in protein_mols if m["moltype"] in rec_set or m["label"] in rec_set]
        ligands = [m for m in protein_mols if m["moltype"] in lig_set or m["label"] in lig_set]
        if receptors and ligands:
            return universe, receptors, ligands

    by_size = sorted(protein_mols, key=lambda item: item["n_res"])
    ligands = [by_size[0]]
    receptors = [m for m in protein_mols if m is not ligands[0]]
    return universe, receptors, ligands


def analyze_trajectory(
    tpr_path: str | Path,
    xtc_path: str | Path,
    work_dir: str | Path,
    cfg: PipelineConfig,
    gmx_bin: str = "gmx",
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any], dict[str, Any]]:
    """Run PBC unwrapping and full structural stability, contacts Q, and PCA/FEL analysis."""
    import MDAnalysis as mda
    from MDAnalysis.analysis import rms as mda_rms
    from MDAnalysis.analysis.hydrogenbonds.hbond_analysis import HydrogenBondAnalysis
    from MDAnalysis.lib.distances import distance_array

    tpr = Path(tpr_path)
    xtc = Path(xtc_path)
    cdir = Path(work_dir) / cfg.model_name
    logs = cdir / "logs"
    cdir.mkdir(parents=True, exist_ok=True)
    logs.mkdir(exist_ok=True)

    _, receptors, ligands = _resolve_complex_groups(tpr, cfg)
    rec_global_0 = np.sort(np.concatenate([r["indices_0"] for r in receptors]))
    lig_global_0 = np.sort(np.concatenate([l["indices_0"] for l in ligands]))
    com_global_0 = np.sort(np.concatenate([rec_global_0, lig_global_0]))
    is_small_mol = cfg.ligand_type == "small_molecule"

    full_ndx = write_ndx(
        cdir / "full_system.ndx",
        OrderedDict(
            [
                ("Receptor", (rec_global_0 + 1).tolist()),
                ("Ligand", (lig_global_0 + 1).tolist()),
                ("Complex", (com_global_0 + 1).tolist()),
            ]
        ),
    )

    complex_tpr = cdir / "complex.tpr"
    run_checked(
        [gmx_bin, "convert-tpr", "-s", tpr, "-n", full_ndx, "-o", complex_tpr],
        stdin_text="Complex\n",
        log_path=logs / "convert_tpr.log",
    )

    n_com = len(com_global_0)
    u_com_tpr = mda.Universe(str(complex_tpr))
    atom_names = np.asarray([str(a.name).strip() for a in u_com_tpr.atoms])
    masses = np.asarray(u_com_tpr.atoms.masses, dtype=np.float64)
    bb_mask = np.isin(atom_names, ["N", "CA", "C", "O", "OXT"]) & (masses < 20.0)
    ca_mask = (atom_names == "CA") & (masses < 20.0)
    heavy_mask = masses > 2.1

    rec_local_0 = np.searchsorted(com_global_0, rec_global_0)
    lig_local_0 = np.searchsorted(com_global_0, lig_global_0)
    is_rec_local = np.zeros(n_com, dtype=bool)
    is_rec_local[rec_local_0] = True
    is_lig_local = ~is_rec_local

    heavy_rec_0 = np.flatnonzero(heavy_mask & is_rec_local)
    heavy_lig_0 = np.flatnonzero(heavy_mask & is_lig_local)
    bb_rec_0 = np.flatnonzero(bb_mask & is_rec_local)
    bb_lig_0 = np.flatnonzero(bb_mask & is_lig_local)
    lig_rmsd_0 = heavy_lig_0 if is_small_mol else bb_lig_0
    com_rmsd_0 = np.sort(np.concatenate([bb_rec_0, lig_rmsd_0]))

    ca_com_0 = np.flatnonzero(ca_mask)
    ca_rec_0 = np.flatnonzero(ca_mask & is_rec_local)
    ca_lig_0 = np.flatnonzero(ca_mask & is_lig_local)
    lig_rmsf_0 = heavy_lig_0 if is_small_mol else ca_lig_0
    lig_rmsf_labels = (
        [str(u_com_tpr.atoms[idx].name).strip() for idx in lig_rmsf_0]
        if is_small_mol
        else [str(i) for i in range(1, len(lig_rmsf_0) + 1)]
    )
    pca_ca_0 = ca_rec_0 if is_small_mol else ca_com_0
    ca_lig_in_com_mask = is_lig_local[ca_com_0] if not is_small_mol else None

    rec_chain_heavy: list[tuple[str, np.ndarray]] = []
    for rec in receptors:
        local_idx = np.searchsorted(com_global_0, np.sort(rec["indices_0"]))
        rec_chain_heavy.append((rec["label"], local_idx[heavy_mask[local_idx]]))

    local_ndx = write_ndx(
        cdir / "complex_local.ndx",
        OrderedDict(
            [
                ("Complex", (np.arange(n_com) + 1).tolist()),
                ("Receptor", (rec_local_0 + 1).tolist()),
                ("Ligand", (lig_local_0 + 1).tolist()),
                ("Backbone_Complex", (com_rmsd_0 + 1).tolist()),
                ("Backbone_Receptor", (bb_rec_0 + 1).tolist()),
            ]
        ),
    )

    begin_ps = cfg.analysis.analysis_begin_ns * 1000.0
    end_ps = cfg.analysis.analysis_end_ns * 1000.0
    dt_ps = cfg.analysis.interaction_spacing_ns * 1000.0

    xtc_whole = cdir / "complex_whole.xtc"
    xtc_nojump = cdir / "complex_nojump.xtc"
    xtc_center = cdir / "complex_center.xtc"
    xtc_fit = cdir / "complex_fit.xtc"
    ref_gro = cdir / "complex_t0.gro"

    run_checked(
        [gmx_bin, "trjconv", "-s", tpr, "-f", xtc, "-n", full_ndx,
         "-pbc", "whole", "-b", f"{begin_ps:g}", "-e", f"{end_ps:g}", "-o", xtc_whole],
        stdin_text="Complex\n",
        log_path=logs / "trjconv_whole.log",
    )
    run_checked(
        [gmx_bin, "trjconv", "-s", complex_tpr, "-f", xtc_whole, "-n", local_ndx,
         "-pbc", "nojump", "-o", xtc_nojump],
        stdin_text="Complex\n",
        log_path=logs / "trjconv_nojump.log",
    )
    run_checked(
        [gmx_bin, "trjconv", "-s", complex_tpr, "-f", xtc_nojump, "-n", local_ndx,
         "-center", "-pbc", "mol", "-dt", f"{dt_ps:g}", "-o", xtc_center],
        stdin_text="Receptor\nComplex\n",
        log_path=logs / "trjconv_center.log",
    )
    run_checked(
        [gmx_bin, "trjconv", "-s", complex_tpr, "-f", xtc_center, "-n", local_ndx,
         "-dump", f"{begin_ps:g}", "-o", ref_gro],
        stdin_text="Complex\n",
        log_path=logs / "trjconv_t0.log",
    )
    run_checked(
        [gmx_bin, "trjconv", "-s", complex_tpr, "-f", xtc_center, "-n", local_ndx,
         "-fit", "rot+trans", "-o", xtc_fit],
        stdin_text="Backbone_Receptor\nComplex\n",
        log_path=logs / "trjconv_fit.log",
    )
    xtc_whole.unlink(missing_ok=True)
    xtc_nojump.unlink(missing_ok=True)

    u_fit = mda.Universe(str(complex_tpr), str(xtc_fit))
    u_ctr = mda.Universe(str(complex_tpr), str(xtc_center))
    u_ref = mda.Universe(str(complex_tpr), str(ref_gro))
    n_frames = len(u_fit.trajectory)

    ref_pos = u_ref.atoms.positions.astype(np.float64)
    ref_bb_com = ref_pos[com_rmsd_0]
    ref_bb_rec = ref_pos[bb_rec_0]
    ref_bb_lig = ref_pos[lig_rmsd_0]
    ref_heavy_rec = ref_pos[heavy_rec_0]
    ref_heavy_lig = ref_pos[heavy_lig_0]

    times_ns = np.empty(n_frames, dtype=float)
    rmsd_com = np.empty(n_frames, dtype=float)
    rmsd_rec = np.empty(n_frames, dtype=float)
    rmsd_lig_int = np.empty(n_frames, dtype=float)
    rmsd_lig_pose = np.empty(n_frames, dtype=float)
    rg_com = np.empty(n_frames, dtype=float)
    rg_rec = np.empty(n_frames, dtype=float)
    rg_lig = np.empty(n_frames, dtype=float)
    com_dist = np.empty(n_frames, dtype=float)
    min_dist_mic = np.empty(n_frames, dtype=float)
    q_native = np.empty(n_frames, dtype=float)
    chain_touches = {label: np.zeros(n_frames, dtype=bool) for label, _ in rec_chain_heavy}
    pca_ca_coords = np.empty((n_frames, len(pca_ca_0), 3), dtype=np.float64)
    lig_rmsf_coords = np.empty((n_frames, len(lig_rmsf_0), 3), dtype=np.float64)

    for fi, (ts_fit, ts_ctr) in enumerate(zip(u_fit.trajectory, u_ctr.trajectory)):
        times_ns[fi] = float(ts_fit.time) / 1000.0
        pos = u_fit.atoms.positions.astype(np.float64)
        pca_ca_coords[fi] = pos[pca_ca_0]
        lig_rmsf_coords[fi] = pos[lig_rmsf_0]

        rmsd_com[fi] = mda_rms.rmsd(pos[com_rmsd_0], ref_bb_com, center=True, superposition=True) / 10.0
        rmsd_rec[fi] = mda_rms.rmsd(pos[bb_rec_0], ref_bb_rec, center=True, superposition=True) / 10.0
        rmsd_lig_int[fi] = mda_rms.rmsd(pos[lig_rmsd_0], ref_bb_lig, center=True, superposition=True) / 10.0
        rmsd_lig_pose[fi] = receptor_fitted_ligand_rmsd_nm(
            pos[bb_rec_0], pos[lig_rmsd_0], ref_bb_rec, ref_bb_lig
        )

        rg_com[fi] = radius_of_gyration_nm(pos, masses)
        rg_rec[fi] = radius_of_gyration_nm(pos[rec_local_0], masses[rec_local_0])
        rg_lig[fi] = radius_of_gyration_nm(pos[lig_local_0], masses[lig_local_0])

        c_rec = np.average(pos[rec_local_0], axis=0, weights=masses[rec_local_0])
        c_lig = np.average(pos[lig_local_0], axis=0, weights=masses[lig_local_0])
        com_dist[fi] = float(np.linalg.norm(c_rec - c_lig)) / 10.0

        pos_ctr = u_ctr.atoms.positions.astype(np.float64)
        d_mic = distance_array(pos_ctr[heavy_rec_0], pos_ctr[heavy_lig_0], box=ts_ctr.dimensions)
        min_dist_mic[fi] = float(d_mic.min()) / 10.0

        q_native[fi] = native_contacts_q(
            pos[heavy_rec_0],
            pos[heavy_lig_0],
            ref_heavy_rec,
            ref_heavy_lig,
            cutoff_a=cfg.analysis.contact_cutoff_a,
        )

        for label, h_idx in rec_chain_heavy:
            d_chain = distance_array(pos[h_idx], pos[heavy_lig_0])
            chain_touches[label][fi] = float(d_chain.min()) <= cfg.analysis.contact_cutoff_a

    rmsf_lig_self = iterative_kabsch_rmsf_nm(lig_rmsf_coords)
    if is_small_mol or ca_lig_in_com_mask is None:
        # Receptor-aligned heavy-atom RMSF directly on the fitted complex trajectory
        mean_lig = lig_rmsf_coords.mean(axis=0)
        rmsf_lig_from_com = np.sqrt(np.mean(np.sum((lig_rmsf_coords - mean_lig[None, :, :]) ** 2, axis=2), axis=0)) / 10.0
    else:
        rmsf_com_all = iterative_kabsch_rmsf_nm(pca_ca_coords)
        rmsf_lig_from_com = rmsf_com_all[ca_lig_in_com_mask]
    rmsf_df = pd.DataFrame(
        {
            "Residue": np.arange(1, len(lig_rmsf_0) + 1),
            "Label": lig_rmsf_labels,
            "RMSF_ComplexFit_nm": rmsf_lig_from_com,
            "RMSF_LigandSelfFit_nm": rmsf_lig_self,
        }
    )

    sasa_vals: dict[str, np.ndarray] = {}
    for grp in ("Complex", "Receptor", "Ligand"):
        out_xvg = cdir / f"sasa_{grp.lower()}.xvg"
        run_checked(
            [gmx_bin, "sasa", "-s", complex_tpr, "-f", xtc_fit, "-n", local_ndx,
             "-surface", f'group "{grp}"', "-output", f'group "{grp}"',
             "-o", out_xvg, "-probe", "0.14", "-tu", "ns", "-xvg", "none"],
            log_path=logs / f"gmx_sasa_{grp.lower()}.log",
        )
        sasa_vals[grp] = parse_xvg(out_xvg)[:, 1]
    bsa = 0.5 * (sasa_vals["Receptor"] + sasa_vals["Ligand"] - sasa_vals["Complex"])

    hba = HydrogenBondAnalysis(
        universe=u_fit,
        d_h_cutoff=1.2,
        d_a_cutoff=cfg.analysis.hbond_da_cutoff_a,
        d_h_a_angle_cutoff=cfg.analysis.hbond_angle_cutoff_deg,
        update_selections=False,
    )
    hba.run()
    hb_inter = np.zeros(n_frames, dtype=int)
    raw_hb = np.asarray(hba.results.hbonds, dtype=float)
    if raw_hb.size > 0:
        f_col = np.rint(raw_hb[:, 0]).astype(int)
        d_rec = is_rec_local[np.rint(raw_hb[:, 1]).astype(int)]
        a_rec = is_rec_local[np.rint(raw_hb[:, 3]).astype(int)]
        inter_mask = d_rec != a_rec
        np.add.at(hb_inter, f_col[inter_mask], 1)

    ts_dict: dict[str, Any] = {
        "Time_ns": times_ns,
        "RMSD_Complex_Backbone_nm": rmsd_com,
        "RMSD_Receptor_Backbone_nm": rmsd_rec,
        "RMSD_Ligand_Internal_nm": rmsd_lig_int,
        "RMSD_Ligand_Pose_nm": rmsd_lig_pose,
        "Rg_Complex_nm": rg_com,
        "Rg_Receptor_nm": rg_rec,
        "Rg_Ligand_nm": rg_lig,
        "SASA_Complex_nm2": sasa_vals["Complex"],
        "SASA_Receptor_nm2": sasa_vals["Receptor"],
        "SASA_Ligand_nm2": sasa_vals["Ligand"],
        "BSA_nm2": bsa,
        "Hbonds_Inter": hb_inter,
        "COM_Distance_nm": com_dist,
        "Min_Distance_Periodic_nm": min_dist_mic,
        "Native_Contacts_Q": q_native,
    }
    for label, touches in chain_touches.items():
        ts_dict[f"Contacts_{label}"] = touches.astype(int)
    if len(chain_touches) > 1:
        all_touch = np.logical_and.reduce(list(chain_touches.values()))
        ts_dict["Contacts_All_Receptor_Chains"] = all_touch.astype(int)

    ts_df = pd.DataFrame(ts_dict)
    ts_df.to_csv(cdir / f"{cfg.model_name}_stability_timeseries.csv", index=False)
    rmsf_df.to_csv(cdir / f"{cfg.model_name}_ligand_RMSF.csv", index=False)

    fel = compute_pca_fel(pca_ca_coords, temperature_k=cfg.md.temperature_k)
    np.savez(cdir / f"{cfg.model_name}_pca_fel.npz", **fel)

    dccm = compute_dccm(pca_ca_coords)
    dccm_path = cdir / f"{cfg.model_name}_dccm.npy"
    np.save(dccm_path, dccm)

    min_time_ns = float(times_ns[fel["min_frame_index"]])
    min_time_ps = min_time_ns * 1000.0
    fel_min_pdb = cdir / f"{cfg.model_name}_fel_global_min.pdb"
    run_checked(
        [
            gmx_bin, "trjconv",
            "-s", complex_tpr,
            "-f", xtc_fit,
            "-n", local_ndx,
            "-dump", f"{min_time_ps:g}",
            "-o", fel_min_pdb,
        ],
        stdin_text="Complex\n",
        log_path=logs / "trjconv_fel_min.log",
    )

    summary = {
        "model_name": cfg.model_name,
        "n_frames": int(n_frames),
        "mean_complex_rmsd_nm": float(rmsd_com.mean()),
        "sd_complex_rmsd_nm": float(rmsd_com.std(ddof=1)),
        "mean_pose_rmsd_nm": float(rmsd_lig_pose.mean()),
        "mean_rg_nm": float(rg_com.mean()),
        "mean_bsa_nm2": float(bsa.mean()),
        "mean_inter_hbonds": float(hb_inter.mean()),
        "mean_native_contacts_q": float(q_native.mean()),
        "chain_contact_pct": {k: float(100.0 * v.mean()) for k, v in chain_touches.items()},
        "pose_rmsd_stationarity": stationarity_split_check(rmsd_lig_pose),
        "fel_global_min_time_ns": min_time_ns,
        "fel_global_min_pdb": str(fel_min_pdb),
        "dccm_path": str(dccm_path),
    }
    (cdir / f"{cfg.model_name}_stability_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    u_fit.trajectory.close()
    u_ctr.trajectory.close()
    return ts_df, rmsf_df, fel, summary
