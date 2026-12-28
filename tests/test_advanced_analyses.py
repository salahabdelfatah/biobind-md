"""Unit tests for DSSP, GROMOS clustering logs, DCCM, FEL global-min export, and Interaction Entropy."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import numpy as np
import pytest

from peptide_md.config import load_config
from peptide_md.energetics import write_mmpbsa_gb_input
from peptide_md.parsers import (
    parse_gmx_cluster_log,
    parse_gmx_dssp_dat,
    parse_mmpbsa_summary_dat,
)
from peptide_md.plotting import plot_dccm, plot_dssp_heatmap, plot_fel_2d
from peptide_md.stability import compute_dccm, compute_pca_fel


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_compute_dccm_correlation_and_anticorrelation() -> None:
    rng = np.random.default_rng(7)
    n_frames = 80
    # Base 5-atom rigid core + two moving atoms:
    # atom 0 & atom 1 move in phase (+s along z); atom 2 moves out of phase (-s along z)
    base = np.array(
        [
            [0.0, 0.0, 0.0],
            [4.0, 0.0, 0.0],
            [0.0, 4.0, 0.0],
            [12.0, 0.0, 0.0],
            [12.0, 12.0, 0.0],
            [0.0, 12.0, 0.0],
        ]
    )
    signal = np.sin(np.linspace(0.0, 4.0 * np.pi, n_frames))
    traj = np.repeat(base[None, :, :], n_frames, axis=0) + rng.normal(0.0, 0.02, size=(n_frames, 6, 3))
    traj[:, 0, 2] += 1.5 * signal
    traj[:, 1, 2] += 1.5 * signal
    traj[:, 2, 2] -= 1.5 * signal

    dccm = compute_dccm(traj)
    assert dccm.shape == (6, 6)
    assert np.allclose(dccm, dccm.T, atol=1e-10)
    assert np.allclose(np.diag(dccm), 1.0)
    assert np.all((dccm >= -1.0) & (dccm <= 1.0))
    assert dccm[0, 1] > 0.90
    assert dccm[0, 2] < -0.90


def test_compute_pca_fel_returns_valid_global_minimum_frame() -> None:
    rng = np.random.default_rng(21)
    base = np.array([[0.0, 0.0, 0.0], [3.8, 0.0, 0.0], [7.6, 2.0, 0.0], [11.0, 0.0, 0.0]])
    traj = base[None, :, :] + rng.normal(0.0, 0.3, size=(50, 4, 3))
    fel = compute_pca_fel(traj, temperature_k=300.0, bins=12)

    assert 0 <= fel["min_frame_index"] < 50
    assert fel["min_pc1_nm"] == pytest.approx(fel["pc1_nm"][fel["min_frame_index"]])
    assert fel["min_pc2_nm"] == pytest.approx(fel["pc2_nm"][fel["min_frame_index"]])


def test_parse_gmx_dssp_dat_strips_chain_breaks_and_computes_pct(tmp_path: Path) -> None:
    dssp_dat = tmp_path / "dssp.dat"
    dssp_dat.write_text(
        "# comment line\n"
        "HHHH=EE\n"
        "HH~~=EE\n"
        "~~~~=TT\n",
        encoding="utf-8",
    )
    res = parse_gmx_dssp_dat(dssp_dat)
    assert res["n_frames"] == 3
    assert res["n_residues"] == 6
    assert res["matrix"].shape == (3, 6)
    # Helix counts: 4/6, 2/6, 0/6 -> mean 2/6 = 33.333...%
    assert res["mean_helix_pct"] == pytest.approx(100.0 / 3.0)
    # Sheet counts: 2/6, 2/6, 0/6 -> mean 4/18 = 22.222...%
    assert res["mean_sheet_pct"] == pytest.approx(100.0 * 4.0 / 18.0)
    assert res["per_residue_helix_pct"][0] == pytest.approx(200.0 / 3.0)

    # Space-encoded terminal coil residues must not be stripped away
    space_dssp = tmp_path / "dssp_spaces.dat"
    space_dssp.write_text("  HHHH  \n THHHHS \n", encoding="utf-8")
    res_sp = parse_gmx_dssp_dat(space_dssp)
    assert res_sp["n_residues"] == 8
    assert res_sp["n_frames"] == 2


def test_parse_gmx_cluster_log_extracts_occupancies_and_medoids(tmp_path: Path) -> None:
    clog = tmp_path / "cluster.log"
    clog.write_text(
        "cl. | #st  rmsd | middle rmsd | cluster members\n"
        "  1 |  75 .105 |   4200 .088 |    0 100 200\n"
        "  2 |  25 .134 |  14800 .112 | 1200 1300\n",
        encoding="utf-8",
    )
    clusters = parse_gmx_cluster_log(clog)
    assert len(clusters) == 2
    assert clusters[0]["cluster_id"] == 1
    assert clusters[0]["n_structures"] == 75
    assert clusters[0]["middle_time_ps"] == pytest.approx(4200.0)
    assert clusters[0]["occupancy_pct"] == pytest.approx(75.0)
    assert sum(c["occupancy_pct"] for c in clusters) == pytest.approx(100.0)


def test_interaction_entropy_in_mmpbsa_input_and_summary_parser(tmp_path: Path) -> None:
    cfg = load_config(REPO_ROOT / "configs" / "benchmark_1ycr_mdm2_p53.yaml")
    gb_on = write_mmpbsa_gb_input(tmp_path / "gb_ie_on.in", cfg, 1, 100, 5)
    txt_on = gb_on.read_text(encoding="utf-8")
    assert "interaction_entropy=1" in txt_on
    assert "ie_segment=25" in txt_on

    cfg.analysis.interaction_entropy = False
    gb_off = write_mmpbsa_gb_input(tmp_path / "gb_ie_off.in", cfg, 1, 100, 5)
    assert "interaction_entropy" not in gb_off.read_text(encoding="utf-8")

    dat = tmp_path / "FINAL_RESULTS_MMPBSA.dat"
    dat.write_text(
        "DELTA TOTAL                  -41.20          3.40          0.48\n"
        "IE                             8.75          1.90          0.27\n",
        encoding="utf-8",
    )
    parsed = parse_mmpbsa_summary_dat(dat)
    assert parsed["delta_total_mean"] == pytest.approx(-41.20)
    assert parsed["ie_minus_tds_mean"] == pytest.approx(8.75)
    assert parsed["ie_minus_tds_sd"] == pytest.approx(1.90)


def test_plot_dccm_dssp_and_fel_star_export(tmp_path: Path) -> None:
    dccm = np.eye(6)
    dccm_files = plot_dccm(dccm, tmp_path / "plots", "TestModel", chain_breaks=[3], dpi=100)
    assert all(p.is_file() for p in dccm_files)

    dssp_res = {
        "matrix": np.array([[1, 1, 2, 0], [1, 3, 2, 0], [0, 3, 2, 0]], dtype=np.int8),
        "helix_pct_per_frame": np.array([50.0, 25.0, 0.0]),
        "sheet_pct_per_frame": np.array([25.0, 25.0, 25.0]),
    }
    dssp_files = plot_dssp_heatmap(dssp_res, [0.0, 1.0, 2.0], tmp_path / "plots", "TestModel", dpi=100)
    assert all(p.is_file() for p in dssp_files)

    rng = np.random.default_rng(5)
    base = np.array([[0.0, 0.0, 0.0], [3.8, 0.0, 0.0], [7.6, 2.0, 0.0], [11.0, 0.0, 0.0]])
    fel = compute_pca_fel(base[None, :, :] + rng.normal(0.0, 0.2, size=(30, 4, 3)), bins=10)
    fel_files = plot_fel_2d(fel, tmp_path / "plots", "TestModel", dpi=100)
    assert all(p.is_file() for p in fel_files)
