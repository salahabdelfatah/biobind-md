"""Synthetic 3D structure, Kabsch superposition, stability math, and runner unit tests."""

from pathlib import Path
import numpy as np
import pytest

from peptide_md.config import load_config
from peptide_md.energetics import resolve_parent_indices, write_mmpbsa_gb_input, write_mmpbsa_pb_input
from peptide_md.prep import (
    clean_and_prepare_pdb,
    compute_ca_rmsd_against_reference,
    inspect_pdb_inventory,
    kabsch_rmsd,
    repair_missing_heavy_atoms,
)
from peptide_md.runner import render_mdp_files
from peptide_md.stability import (
    compute_pca_fel,
    iterative_kabsch_rmsf_nm,
    native_contacts_q,
    radius_of_gyration_nm,
    receptor_fitted_ligand_rmsd_nm,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_pdb_line(
    rec: str,
    serial: int,
    atom_name: str,
    resname: str,
    chain: str,
    resnum: int,
    xyz: tuple[float, float, float],
    altloc: str = " ",
    element: str = "C",
) -> str:
    return (
        f"{rec:<6}{serial:5d} {atom_name:<4}{altloc}{resname:>3} {chain}{resnum:4d}    "
        f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00  0.00          {element:>2}"
    )


def test_clean_pdb_trims_signal_region_and_keeps_selected_cofactors(tmp_path: Path) -> None:
    raw = tmp_path / "raw.pdb"
    lines = [
        _make_pdb_line("ATOM", 1, " CA ", "MET", "A", 1, (0.0, 0.0, 0.0)),
        _make_pdb_line("ATOM", 2, " CA ", "ALA", "A", 5, (1.0, 0.0, 0.0)),
        _make_pdb_line("ATOM", 3, " H  ", "ALA", "A", 5, (1.1, 0.1, 0.0), element="H"),
        _make_pdb_line("ATOM", 4, " CA ", "PHE", "B", 19, (3.0, 0.0, 0.0)),
        _make_pdb_line("ATOM", 5, " CA ", "PHE", "B", 19, (3.5, 0.0, 0.0), altloc="B"),
        _make_pdb_line("HETATM", 6, "CA  ", "CA ", "A", 200, (5.0, 0.0, 0.0), element="CA"),
        _make_pdb_line("HETATM", 7, " O  ", "HOH", "A", 301, (8.0, 0.0, 0.0), element="O"),
        "END",
    ]
    raw.write_text("\n".join(lines) + "\n", encoding="utf-8")

    cleaned = clean_and_prepare_pdb(
        raw,
        tmp_path / "clean.pdb",
        keep_chains=["A", "B"],
        trim_regions={"A": [[1, 3]]},
        keep_heteroatoms=["CA"],
    )
    inv = inspect_pdb_inventory(cleaned)
    assert inv["chains"]["A"]["min_resnum"] == 5
    assert inv["chains"]["B"]["n_atoms"] == 1  # altloc B removed
    assert inv["heteroatoms"] == {"CA": 1}     # HOH removed, CA kept

    # Regression: ATOM and HETATM sharing chain 'A' must still be separated by TER
    same_chain_raw = tmp_path / "same_chain_ion.pdb"
    same_chain_raw.write_text(
        "\n".join(
            [
                _make_pdb_line("ATOM", 1, " CA ", "ASN", "A", 245, (0.0, 0.0, 0.0)),
                _make_pdb_line("HETATM", 2, "CA  ", "CA ", "A", 247, (4.0, 0.0, 0.0), element="CA"),
                "END",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    sc_clean = clean_and_prepare_pdb(
        same_chain_raw, tmp_path / "same_chain_clean.pdb", keep_chains=["A"], keep_heteroatoms=["CA"]
    )
    sc_records = [ln[:6].strip() for ln in sc_clean.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert sc_records == ["ATOM", "TER", "HETATM", "TER", "END"]

    repaired = repair_missing_heavy_atoms(cleaned, tmp_path / "repaired.pdb")
    assert repaired.is_file() and repaired.stat().st_size > 0
    assert inspect_pdb_inventory(repaired)["chains"].keys() == inv["chains"].keys()


def test_kabsch_rmsd_exact_under_rigid_rotation_and_translation(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    ref = rng.normal(0.0, 5.0, size=(25, 3))
    # Construct proper 3D rotation matrix via QR decomposition with det(R) = +1
    q_mat, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q_mat) < 0:
        q_mat[:, 0] *= -1.0
    mob = ref @ q_mat.T + np.array([12.5, -4.0, 7.2])

    rmsd, _, _ = kabsch_rmsd(mob, ref)
    assert rmsd == pytest.approx(0.0, abs=1e-10)

    # Also test compute_ca_rmsd_against_reference via PDB files
    ref_pdb = tmp_path / "ref.pdb"
    mob_pdb = tmp_path / "mob.pdb"
    ref_pdb.write_text(
        "\n".join(_make_pdb_line("ATOM", i + 1, " CA ", "ALA", "A", i + 1, tuple(ref[i])) for i in range(6)) + "\nEND\n",
        encoding="utf-8",
    )
    mob_pdb.write_text(
        "\n".join(_make_pdb_line("ATOM", i + 1, " CA ", "ALA", "A", i + 1, tuple(mob[i])) for i in range(6)) + "\nEND\n",
        encoding="utf-8",
    )
    res = compute_ca_rmsd_against_reference(mob_pdb, ref_pdb)
    assert res["n_matched_ca"] == 6
    assert res["ca_rmsd_angstrom"] == pytest.approx(0.0, abs=1e-3)


def test_stability_core_metrics_synthetic() -> None:
    # Radius of gyration for symmetric octahedron points at radius 10 A = 1.0 nm
    coords = np.array([[10.0, 0, 0], [-10.0, 0, 0], [0, 10.0, 0], [0, -10.0, 0], [0, 0, 10.0], [0, 0, -10.0]])
    masses = np.ones(6)
    assert radius_of_gyration_nm(coords, masses) == pytest.approx(1.0)

    # Native contacts Q: 1.0 at unperturbed native distances -> near 0 when displaced 25 A
    ref_rec = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 3.0, 0.0]])
    ref_lig = np.array([[0.0, 0.0, 3.5], [3.0, 0.0, 3.5], [0.0, 3.0, 3.5]])
    q_bound = native_contacts_q(ref_rec, ref_lig, ref_rec, ref_lig, cutoff_a=4.5)
    q_unbound = native_contacts_q(ref_rec, ref_lig + np.array([0.0, 0.0, 25.0]), ref_rec, ref_lig, cutoff_a=4.5)
    assert q_bound > 0.99
    assert q_unbound < 1e-6

    # Receptor-fitted ligand pose RMSD detects translation when receptor stays fixed
    pose_shift = receptor_fitted_ligand_rmsd_nm(ref_rec, ref_lig + np.array([10.0, 0.0, 0.0]), ref_rec, ref_lig)
    assert pose_shift == pytest.approx(1.0)

    # RMSF and 2D PCA/FEL
    rng = np.random.default_rng(11)
    base = np.array([[0.0, 0.0, 0.0], [3.8, 0.0, 0.0], [7.6, 2.0, 0.0], [11.0, 0.0, 0.0]])
    traj = base[None, :, :] + rng.normal(0.0, 0.25, size=(40, 4, 3))
    rmsf = iterative_kabsch_rmsf_nm(traj)
    assert rmsf.shape == (4,)
    assert np.all(rmsf > 0.0)

    fel = compute_pca_fel(traj, temperature_k=300.0, bins=10)
    assert fel["pc1_nm"].shape == (40,)
    assert np.nanmin(fel["fel_kj_mol"]) == pytest.approx(0.0)


def test_mdp_generation_all_force_fields_and_mmpbsa_inputs(tmp_path: Path) -> None:
    cfg = load_config(REPO_ROOT / "configs" / "benchmark_1ycr_mdm2_p53.yaml")
    for ff in ("charmm36m", "amber99sb-ildn", "oplsaa"):
        cfg.md.force_field = ff
        ff_dir = tmp_path / ff
        files = render_mdp_files(ff_dir, cfg.md)
        assert files["em"].is_file()
        assert files["md_prod"].is_file()
        if ff == "charmm36m":
            assert "Force-switch" in files["md_prod"].read_text(encoding="utf-8")

    # Verify PB radii switch cleanly between AMBER/OPLS (PBRadii=3) and CHARMM36m (PBRadii=7)
    pb_opls = write_mmpbsa_pb_input(tmp_path / "pb_opls.in", cfg, start_frame=1, end_frame=81, interval=4)
    assert "PBRadii=3" in pb_opls.read_text(encoding="utf-8")

    cfg.md.force_field = "charmm36m"
    gb_in = write_mmpbsa_gb_input(tmp_path / "gb.in", cfg, start_frame=1, end_frame=81, interval=2)
    pb_in = write_mmpbsa_pb_input(tmp_path / "pb.in", cfg, start_frame=1, end_frame=81, interval=4)
    assert "igb=5" in gb_in.read_text(encoding="utf-8")
    assert "solvated_trajectory=0" in gb_in.read_text(encoding="utf-8")
    assert "PBRadii=7" in pb_in.read_text(encoding="utf-8")

    assert resolve_parent_indices(np.array([100, 105, 110]), (0, 2)) == (100, 110)
