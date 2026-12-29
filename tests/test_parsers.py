"""Unit tests for GROMACS/gmx_MMPBSA/MDP parsers and terminus menu regression."""

from pathlib import Path
import numpy as np
import pytest

from peptide_md.parsers import (
    normalize_micromamba_packages,
    parse_delta_decomposition_vectors,
    parse_delta_total_energy,
    parse_gmx_dump_checkpoint_step,
    parse_gmx_dump_tpr_settings,
    parse_mmpbsa_summary_dat,
    parse_pdb2gmx_terminus_choices,
    parse_residue_identifier,
    parse_xvg,
    update_mdp_text,
)


def test_parse_pdb2gmx_terminus_choices_regression_met_and_asn() -> None:
    """Prevent blind `1 0 1 0` piping from assigning neutral NH2 to non-MET Chain B."""
    prompt = """
Select start terminus type for MET-1
 0: MET1
 1: NH3+
 2: NH2
Select end terminus type for ALA-90
 0: COO-
 1: COOH
Select start terminus type for ASN-1
 0: NH3+
 1: NH2
Select end terminus type for LEU-26
 0: COO-
 1: COOH
"""
    choices = parse_pdb2gmx_terminus_choices(prompt, target_nter="NH3+", target_cter="COO-")
    assert choices == ["1", "0", "0", "0"]


def test_parse_xvg_skips_comments_and_loads_array(tmp_path: Path) -> None:
    xvg = tmp_path / "test.xvg"
    xvg.write_text("# comment\n@ title \"SASA\"\n0.0 10.5\n1.0 11.2\n", encoding="utf-8")
    arr = parse_xvg(xvg)
    assert arr.shape == (2, 2)
    assert np.allclose(arr[1], [1.0, 11.2])


def test_parse_residue_identifier_formats() -> None:
    r1 = parse_residue_identifier("L:B:TRP:23")
    assert r1["Role"] == "L"
    assert r1["Chain"] == "B"
    assert r1["Canonical_ID"] == "B:TRP:23"
    assert r1["Resnum"] == 23

    r2 = parse_residue_identifier("A:PHE:19")
    assert r2["Chain"] == "A"
    assert r2["Canonical_ID"] == "A:PHE:19"

    r3 = parse_residue_identifier("R::ALA:221:A")
    assert r3["Role"] == "R"
    assert r3["Chain"] is None
    assert r3["Resname"] == "ALA"
    assert r3["Resnum"] == 221
    assert r3["Canonical_ID"] == "ALA:221A"

    r4 = parse_residue_identifier("R:H:SER:100:B")
    assert r4["Chain"] == "H"
    assert r4["Canonical_ID"] == "H:SER:100B"


def test_parse_delta_decomposition_and_total_energy_amber_and_charmm(tmp_path: Path) -> None:
    decomp = tmp_path / "FINAL_DECOMP_MMPBSA.csv"
    decomp.write_text(
        "DELTAS:\n"
        "Total Decomposition Analysis:\n"
        "Frame #,Residue,Internal,van der Waals,Electrostatic,Polar Solvation,Non-Polar Solv.,TOTAL\n"
        "1,L:B:TRP:23,0.0,-4.5,-1.2,2.1,-0.6,-4.2\n"
        "2,L:B:TRP:23,0.0,-4.3,-1.0,1.9,-0.6,-4.0\n",
        encoding="utf-8",
    )
    ddf = parse_delta_decomposition_vectors(decomp)
    assert len(ddf) == 2
    assert list(ddf["Canonical_ID"]) == ["B:TRP:23", "B:TRP:23"]
    assert ddf["TOTAL"].mean() == pytest.approx(-4.1)

    charmm_energy = tmp_path / "FINAL_RESULTS_CHARMM.csv"
    charmm_energy.write_text(
        "DELTA ENERGY TERMS\n"
        "Frame #,BOND,ANGLE,DIHED,UB,IMP,CMAP,VDWAALS,EEL,1-4 VDW,1-4 EEL,EGB,ESURF,TOTAL\n"
        "1,0,0,0,0,0,0,-40.0,-15.0,0,0,22.0,-5.0,-38.0\n"
        "2,0,0,0,0,0,0,-39.0,-14.0,0,0,20.0,-5.0,-38.0\n",
        encoding="utf-8",
    )
    edf = parse_delta_total_energy(
        charmm_energy, expected_frames=[1, 2], frame_to_time={1: 4.0, 2: 8.0}
    )
    assert len(edf) == 2
    assert edf["DELTA_TOTAL"].tolist() == [-38.0, -38.0]
    assert edf["Time_ns"].tolist() == [4.0, 8.0]

    amber_energy = tmp_path / "FINAL_RESULTS_AMBER.csv"
    amber_energy.write_text(
        "DELTA ENERGY TERMS\n"
        "Frame #,BOND,ANGLE,DIHED,VDWAALS,EEL,1-4 VDW,1-4 EEL,EPB,ENPOLAR,TOTAL\n"
        "1,0,0,0,-35.0,-12.0,0,0,24.0,-4.5,-27.5\n",
        encoding="utf-8",
    )
    adf = parse_delta_total_energy(amber_energy)
    assert adf["DELTA_TOTAL"].iloc[0] == pytest.approx(-27.5)


def test_parse_mmpbsa_summary_dat(tmp_path: Path) -> None:
    dat = tmp_path / "FINAL_RESULTS_MMPBSA.dat"
    dat.write_text(
        "| DELTA TOTAL                  -36.42          3.15          0.44\n",
        encoding="utf-8",
    )
    res = parse_mmpbsa_summary_dat(dat)
    assert res["delta_total_mean"] == pytest.approx(-36.42)
    assert res["delta_total_sd"] == pytest.approx(3.15)
    assert res["delta_total_sem"] == pytest.approx(0.44)


def test_normalize_micromamba_packages_handles_both_formats() -> None:
    recs_list = normalize_micromamba_packages([{"name": "ProLIF", "version": "2.2.0"}])
    assert recs_list[0]["name"] == "ProLIF"

    recs_dict = normalize_micromamba_packages(
        {"success": True, "packages": [{"name": "ambertools", "version": "23.6"}]}
    )
    assert recs_dict[0]["version"] == "23.6"


def test_update_mdp_text_and_gmx_dump_parsers() -> None:
    original = "; test mdp\nrcoulomb = 1.0\ncutoff-scheme = Verlet\n"
    updated = update_mdp_text(original, {"rcoulomb": "1.2", "DispCorr": "no"})
    assert "rcoulomb                 = 1.2" in updated
    assert "DispCorr                 = no" in updated

    assert parse_gmx_dump_checkpoint_step("   step = 10000000\n   t = 20000.0") == 10000000
    dt_ps, nsteps = parse_gmx_dump_tpr_settings("   dt = 0.002\n   nsteps = 10000000")
    assert dt_ps == pytest.approx(0.002)
    assert nsteps == 10000000
