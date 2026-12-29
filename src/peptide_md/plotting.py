"""Publication-grade colorblind-safe visualization suite (PNG/PDF/SVG + source CSVs)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib as mpl
from matplotlib.colors import ListedColormap
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

PALETTE: list[str] = [
    "#0072B2",  # Deep Blue
    "#D55E00",  # Vermilion
    "#009E73",  # Deep Teal
    "#7A3E9D",  # Rich Purple
    "#C47B00",  # Amber Gold
    "#332288",  # Indigo
]

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 10.0,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.0,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "legend.fontsize": 8.8,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.bbox": "tight",
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    }
)


def polish_axis(axis: mpl.axes.Axes, grid_axis: str = "y") -> None:
    """Apply clean publication axis formatting."""
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.grid(axis=grid_axis, color="#DCE3E8", linestyle="--", linewidth=0.7, alpha=0.75)
    axis.set_axisbelow(True)


def draw_interval(
    axis: mpl.axes.Axes,
    positions: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    horizontal: bool = False,
) -> None:
    """Draw exact percentile CI endpoints without symmetric clipping assumptions."""
    pos = np.asarray(positions, dtype=float)
    lo = np.asarray(low, dtype=float)
    hi = np.asarray(high, dtype=float)
    if horizontal:
        axis.hlines(pos, lo, hi, color="#243943", linewidth=1.1, zorder=5)
        axis.vlines(lo, pos - 0.14, pos + 0.14, color="#243943", linewidth=1.1, zorder=5)
        axis.vlines(hi, pos - 0.14, pos + 0.14, color="#243943", linewidth=1.1, zorder=5)
    else:
        axis.vlines(pos, lo, hi, color="#243943", linewidth=1.0, zorder=5)
        axis.hlines(lo, pos - 0.12, pos + 0.12, color="#243943", linewidth=1.0, zorder=5)
        axis.hlines(hi, pos - 0.12, pos + 0.12, color="#243943", linewidth=1.0, zorder=5)


def save_publication_figure(
    figure: mpl.figure.Figure,
    out_dir: str | Path,
    stem: str,
    formats: tuple[str, ...] = ("png", "pdf", "svg"),
    dpi: int = 300,
) -> list[Path]:
    """Export figure in vector and high-DPI raster formats and close cleanly."""
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for ext in formats:
        path = target / f"{stem}.{ext}"
        figure.savefig(
            path,
            dpi=dpi if ext == "png" else 150,
            facecolor="white",
            bbox_inches="tight",
            pad_inches=0.15,
        )
        written.append(path)
    plt.close(figure)
    return written


def plot_stability_dashboard(
    all_ts: dict[str, pd.DataFrame],
    all_rmsf: dict[str, pd.DataFrame],
    out_dir: str | Path,
    stem: str = "stability_dashboard",
    dpi: int = 300,
) -> list[Path]:
    """Plot unified 5-panel MD stability figure: RMSD, RMSF, Rg, SASA, and H-bonds."""
    names = list(all_ts.keys())
    n_models = len(names)
    fig = plt.figure(figsize=(13.2, 13.0))
    gs = gridspec.GridSpec(3, 2, figure=fig, height_ratios=[1.0, 1.0, 1.05], hspace=0.35, wspace=0.22)

    panels = [
        (gs[0, 0], "RMSD_Complex_Backbone_nm", "(a) Complex Backbone RMSD", "RMSD (nm)"),
        (gs[1, 0], "Rg_Complex_nm", "(c) Radius of Gyration (Rg)", "Rg (nm)"),
        (gs[1, 1], "SASA_Complex_nm2", "(d) Solvent-Accessible Surface Area (SASA)", "SASA (nm$^2$)"),
    ]
    for spec, col_name, title, ylabel in panels:
        ax = fig.add_subplot(spec)
        polish_axis(ax)
        for idx, name in enumerate(names):
            df = all_ts[name]
            ax.plot(df["Time_ns"], df[col_name], color=PALETTE[idx % len(PALETTE)], lw=1.2, alpha=0.9, label=name)
        ax.set_title(title, loc="left", pad=8)
        ax.set_xlabel("Time (ns)")
        ax.set_ylabel(ylabel)
        ax.legend(frameon=False, ncol=min(4, n_models), loc="best")

    ax_rmsf = fig.add_subplot(gs[0, 1])
    polish_axis(ax_rmsf)
    is_atom_rmsf = any(
        "Label" in rdf.columns and not rdf["Label"].astype(str).str.isdigit().all()
        for rdf in all_rmsf.values()
    )
    for idx, name in enumerate(names):
        rdf = all_rmsf[name]
        ax_rmsf.plot(rdf["Residue"], rdf["RMSF_LigandSelfFit_nm"], color=PALETTE[idx % len(PALETTE)], lw=1.5, label=name)
    ax_rmsf.set_title("(b) Ligand Heavy-Atom RMSF" if is_atom_rmsf else "(b) Ligand C-alpha RMSF", loc="left", pad=8)
    ax_rmsf.set_xlabel("Ligand heavy-atom index" if is_atom_rmsf else "Ligand residue index")
    ax_rmsf.set_ylabel("RMSF (nm)")
    ax_rmsf.set_ylim(bottom=0.0)
    ax_rmsf.legend(frameon=False, ncol=min(4, n_models), loc="best")

    hb_sub = gs[2, :].subgridspec(1, max(1, n_models), wspace=0.14)
    y_max = max(int(all_ts[n]["Hbonds_Inter"].max()) for n in names) + 2
    for idx, name in enumerate(names):
        ax_h = fig.add_subplot(hb_sub[0, idx])
        polish_axis(ax_h)
        df = all_ts[name]
        color = PALETTE[idx % len(PALETTE)]
        ax_h.plot(df["Time_ns"], df["Hbonds_Inter"], color=color, lw=0.85, alpha=0.8)
        ax_h.set_ylim(0, max(12, y_max))
        ax_h.set_xlabel("Time (ns)")
        ax_h.set_title(f"{name} (mean {df['Hbonds_Inter'].mean():.1f})", color=color, fontsize=10.0)
        if idx == 0:
            ax_h.set_ylabel("Intermolecular H-bonds")
        else:
            ax_h.set_yticklabels([])

    fig.text(0.125, 0.34, "(e) Intermolecular Hydrogen Bonds", fontsize=11.5, weight="bold", ha="left")
    return save_publication_figure(fig, out_dir, stem, dpi=dpi)


def plot_pose_and_contacts(
    all_ts: dict[str, pd.DataFrame],
    out_dir: str | Path,
    stem: str = "pose_and_contacts",
    dpi: int = 300,
) -> list[Path]:
    """Plot receptor-fitted pose RMSD, minimum distance, and native contacts Q."""
    names = list(all_ts.keys())
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4))
    specs = [
        ("RMSD_Ligand_Pose_nm", "(a) Receptor-Fitted Ligand Pose RMSD", "Pose RMSD (nm)"),
        ("Min_Distance_Periodic_nm", "(b) Periodic Min Heavy-Atom Distance", "Distance (nm)"),
        ("Native_Contacts_Q", "(c) Fraction of Native Contacts (Q)", "Native Contacts Q"),
    ]
    for ax, (col_name, title, ylabel) in zip(axes, specs):
        polish_axis(ax)
        for idx, name in enumerate(names):
            df = all_ts[name]
            ax.plot(df["Time_ns"], df[col_name], color=PALETTE[idx % len(PALETTE)], lw=1.2, alpha=0.9, label=name)
        ax.set_title(title, loc="left", pad=8)
        ax.set_xlabel("Time (ns)")
        ax.set_ylabel(ylabel)
        ax.legend(frameon=False, loc="best")
    fig.tight_layout()
    return save_publication_figure(fig, out_dir, stem, dpi=dpi)


def plot_fel_2d(
    fel_result: dict[str, Any],
    out_dir: str | Path,
    model_name: str,
    stem: str | None = None,
    dpi: int = 300,
) -> list[Path]:
    """Plot 2D Boltzmann Free Energy Landscape projected onto C-alpha PC1 and PC2."""
    fig, ax = plt.subplots(figsize=(6.8, 5.6))
    x_edges = fel_result["x_edges_nm"]
    y_edges = fel_result["y_edges_nm"]
    x_centers = 0.5 * (x_edges[:-1] + x_edges[1:])
    y_centers = 0.5 * (y_edges[:-1] + y_edges[1:])
    xx, yy = np.meshgrid(x_centers, y_centers)
    grid = fel_result["fel_kj_mol"].T

    masked = np.ma.masked_invalid(grid)
    cf = ax.contourf(xx, yy, masked, levels=15, cmap="viridis_r")
    ax.contour(xx, yy, masked, levels=10, colors="#1E293B", linewidths=0.45, alpha=0.45)
    cbar = fig.colorbar(cf, ax=ax)
    cbar.set_label("Free Energy $\\Delta G$ (kJ/mol)")

    evr = fel_result["explained_variance_ratio"]
    if "min_pc1_nm" in fel_result and "min_pc2_nm" in fel_result:
        ax.scatter(
            [fel_result["min_pc1_nm"]],
            [fel_result["min_pc2_nm"]],
            marker="*",
            s=170,
            facecolor="white",
            edgecolor="#111111",
            linewidth=1.1,
            zorder=6,
            label="Global Min",
        )
        ax.legend(frameon=True, facecolor="white", framealpha=0.85, loc="best")
    ax.set_title(f"{model_name} | 2D PCA Free-Energy Landscape", loc="left", pad=8)
    ax.set_xlabel(f"PC1 ({100.0 * evr[0]:.1f}% variance, nm)")
    ax.set_ylabel(f"PC2 ({100.0 * evr[1]:.1f}% variance, nm)")
    polish_axis(ax, grid_axis="both")
    return save_publication_figure(fig, out_dir, stem or f"{model_name}_fel_2d", dpi=dpi)


def plot_dccm(
    dccm_matrix: np.ndarray,
    out_dir: str | Path,
    model_name: str,
    chain_breaks: list[int] | None = None,
    stem: str | None = None,
    dpi: int = 300,
) -> list[Path]:
    """Plot C-alpha Dynamic Cross-Correlation Matrix (DCCM) heatmap."""
    mat = np.asarray(dccm_matrix, dtype=float)
    fig, ax = plt.subplots(figsize=(6.8, 5.8))
    im = ax.imshow(mat, origin="lower", cmap="RdBu_r", vmin=-1.0, vmax=1.0, interpolation="nearest")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Cross-Correlation $C_{ij}$")

    if chain_breaks:
        for brk in chain_breaks:
            ax.axhline(brk - 0.5, color="#111111", linestyle="--", linewidth=0.9)
            ax.axvline(brk - 0.5, color="#111111", linestyle="--", linewidth=0.9)

    ax.set_title(f"{model_name} | Dynamic Cross-Correlation Matrix (DCCM)", loc="left", pad=8)
    ax.set_xlabel("Residue Index $i$")
    ax.set_ylabel("Residue Index $j$")
    return save_publication_figure(fig, out_dir, stem or f"{model_name}_dccm", dpi=dpi)


def plot_dssp_heatmap(
    dssp_result: dict[str, Any],
    times_ns: np.ndarray | list[float],
    out_dir: str | Path,
    model_name: str,
    stem: str | None = None,
    dpi: int = 300,
) -> list[Path]:
    """Plot 2-panel DSSP secondary-structure heatmap and % Helix/Sheet evolution."""
    mat = np.asarray(dssp_result["matrix"], dtype=int)  # shape (n_frames, n_residues)
    t_arr = np.asarray(times_ns, dtype=float)
    if len(t_arr) != mat.shape[0]:
        t_arr = np.arange(mat.shape[0], dtype=float)

    cmap = ListedColormap(["#E5E7EB", "#0072B2", "#D55E00", "#009E73"])
    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(10.2, 6.2), sharex=True, gridspec_kw={"height_ratios": [1.5, 1.0], "hspace": 0.16}
    )

    t0, t1 = float(t_arr[0]), float(t_arr[-1])
    ax_top.imshow(
        mat.T,
        aspect="auto",
        origin="lower",
        cmap=cmap,
        vmin=-0.5,
        vmax=3.5,
        extent=[t0, t1, 0.5, mat.shape[1] + 0.5],
        interpolation="nearest",
    )
    ax_top.set_ylabel("Residue Index")
    ax_top.set_title(f"{model_name} | Secondary Structure Evolution (DSSP)", loc="left", pad=8)
    legend_handles = [
        Patch(facecolor="#0072B2", label="Helix (H/G/I/P)"),
        Patch(facecolor="#D55E00", label="Sheet (E/B)"),
        Patch(facecolor="#009E73", label="Turn / Bend (T/S)"),
        Patch(facecolor="#E5E7EB", edgecolor="#9CA3AF", label="Coil (~)"),
    ]
    ax_top.legend(handles=legend_handles, frameon=True, facecolor="white", framealpha=0.9, ncol=4, loc="upper right")

    polish_axis(ax_bot)
    ax_bot.plot(t_arr, dssp_result["helix_pct_per_frame"], color="#0072B2", lw=1.4, label="% Helix")
    ax_bot.plot(t_arr, dssp_result["sheet_pct_per_frame"], color="#D55E00", lw=1.4, label="% Beta-Sheet")
    ax_bot.set_ylim(0.0, 100.0)
    ax_bot.set_xlabel("Time (ns)")
    ax_bot.set_ylabel("Secondary Structure (%)")
    ax_bot.legend(frameon=False, loc="best")
    return save_publication_figure(fig, out_dir, stem or f"{model_name}_dssp", dpi=dpi)


def plot_energy_decomposition(
    decomp_summary_df: pd.DataFrame,
    out_dir: str | Path,
    model_name: str,
    top_n: int = 20,
    stem: str | None = None,
    dpi: int = 300,
) -> list[Path]:
    """Plot top interface residue energy contributions with block-bootstrap 95% CIs."""
    sub = decomp_summary_df.reindex(
        decomp_summary_df["TOTAL"].abs().sort_values(ascending=False).index
    ).head(top_n)
    sub = sub.iloc[::-1].reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(8.4, max(4.5, 0.32 * len(sub) + 1.5)))
    polish_axis(ax, grid_axis="x")
    y_pos = np.arange(len(sub), dtype=float)
    vals = sub["TOTAL"].to_numpy(float)
    colors = ["#0072B2" if v <= 0.0 else "#D55E00" for v in vals]

    ax.barh(y_pos, vals, color=colors, height=0.68, alpha=0.88)
    draw_interval(ax, y_pos, sub["CI95_Low"].to_numpy(float), sub["CI95_High"].to_numpy(float), horizontal=True)
    ax.axvline(0.0, color="#263238", linewidth=1.0)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(sub["Canonical_ID"])
    ax.set_xlabel("Per-Residue $\\Delta G_{\\mathrm{total}}$ Contribution (kcal/mol; 95% Block CI)")
    ax.set_title(f"{model_name} | Top {len(sub)} Per-Residue Energy Contributors", loc="left", pad=8)
    return save_publication_figure(fig, out_dir, stem or f"{model_name}_energy_decomposition", dpi=dpi)
