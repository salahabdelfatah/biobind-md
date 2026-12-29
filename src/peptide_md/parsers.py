"""Strict parsers for GROMACS outputs, gmx_MMPBSA tables, MDP files, and conda JSON."""

from __future__ import annotations

import csv
import math
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd


def finite_float(value: Any, context: str = "numeric field") -> float:
    """Parse float (including Fortran D/d exponents) and reject non-finite values."""
    try:
        number = float(str(value).strip().replace("D", "E").replace("d", "e"))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid {context}: {value!r}") from exc
    if not math.isfinite(number):
        raise ValueError(f"Non-finite {context}: {value!r}")
    return number


def parse_xvg(path: str | Path) -> np.ndarray:
    """Load numeric columns from a GROMACS .xvg file, ignoring '#' and '@' headers."""
    rows: list[list[float]] = []
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith(("#", "@")):
            continue
        rows.append([finite_float(tok, f"xvg token in {path}") for tok in line.split()])
    if not rows:
        raise ValueError(f"No numeric data rows found in {path}.")
    return np.asarray(rows, dtype=float)


def parse_residue_identifier(label: str) -> dict[str, Any]:
    """Parse gmx_MMPBSA residue identifiers including optional chain and PDB insertion codes.

    Handles formats such as 'L:B:TRP:23', 'A:PHE:19', 'R::ASP:189', and
    insertion-code labels like 'R::ALA:221:A' or 'R:H:SER:100:B'.
    """
    raw_parts = [p.strip() for p in str(label).strip().split(":")]
    role: str | None = None
    chain: str | None = None
    icode = ""

    if len(raw_parts) == 5 and raw_parts[0] in {"R", "L"}:
        role, chain_raw, resname, resnum_str, icode = raw_parts
        chain = chain_raw or None
    elif len(raw_parts) == 4:
        if raw_parts[0] in {"R", "L"}:
            role, chain_raw, resname, resnum_str = raw_parts
            chain = chain_raw or None
        else:
            chain_raw, resname, resnum_str, icode = raw_parts
            chain = chain_raw or None
    elif len(raw_parts) == 3:
        if raw_parts[0] in {"R", "L"}:
            role, resname, resnum_str = raw_parts
        else:
            chain_raw, resname, resnum_str = raw_parts
            chain = chain_raw or None
    elif len(raw_parts) == 2:
        resname, resnum_str = raw_parts
    else:
        raise ValueError(f"Unrecognized residue identifier format: {label!r}")

    try:
        resnum = int(re.sub(r"[^0-9-]", "", resnum_str))
    except ValueError as exc:
        raise ValueError(f"Invalid residue number in identifier {label!r}") from exc

    res_tag = f"{resnum}{icode}"
    canonical = f"{chain}:{resname}:{res_tag}" if chain else f"{resname}:{res_tag}"
    return {
        "Role": role,
        "Chain": chain,
        "Resname": resname,
        "Resnum": resnum,
        "Canonical_ID": canonical,
    }


def _csv_cells(row: list[str]) -> list[str]:
    cells = [cell.strip().lstrip("\ufeff") for cell in row]
    while cells and not cells[-1]:
        cells.pop()
    return cells


def parse_delta_decomposition_vectors(path: str | Path) -> pd.DataFrame:
    """Parse per-frame DELTAS residue energy decomposition vectors from gmx_MMPBSA CSV."""
    components = [
        "Internal",
        "van der Waals",
        "Electrostatic",
        "Polar Solvation",
        "Non-Polar Solv.",
        "TOTAL",
    ]
    header: list[str] | None = None
    in_delta = False
    records: list[dict[str, Any]] = []

    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        for line_number, row in enumerate(csv.reader(handle), 1):
            cells = _csv_cells(row)
            if not cells:
                continue
            first = next((c for c in cells if c), "")
            if re.match(r"^DELTAS?\s*:", first, re.I):
                in_delta, header = True, None
                continue
            if re.match(r"^(COMPLEX|RECEPTOR|LIGAND)\s*:", first, re.I):
                in_delta, header = False, None
                continue
            if not in_delta:
                continue
            if cells[0].upper() == "FRAME #":
                if header is not None:
                    raise ValueError(
                        "Multiple decomposition tables found in DELTAS section; expected one total decomposition table."
                    )
                header = cells
                missing = {"Frame #", "Residue", *components} - set(header)
                if missing or len(set(header)) != len(header):
                    raise ValueError(f"Invalid decomposition header; missing={sorted(missing)}")
                continue
            if header is None or not re.fullmatch(r"\d+", cells[0]):
                continue
            if len(cells) != len(header):
                raise ValueError(f"Truncated or malformed decomposition row at line {line_number}.")
            rec = dict(zip(header, cells))
            fields = parse_residue_identifier(rec["Residue"])
            records.append(
                {
                    "Frame": int(rec["Frame #"]),
                    "Residue_ID": rec["Residue"],
                    **fields,
                    **{comp: finite_float(rec[comp], f"{comp} at line {line_number}") for comp in components},
                }
            )

    df = pd.DataFrame(records)
    if df.empty:
        raise ValueError(f"No DELTAS per-frame rows found in {path}.")
    if df.duplicated(["Frame", "Residue_ID"]).any():
        raise ValueError(f"Duplicate Frame/Residue rows detected in {path}.")
    return df


def parse_delta_total_energy(
    path: str | Path,
    expected_frames: np.ndarray | list[int] | None = None,
    frame_to_time: dict[int, float] | None = None,
) -> pd.DataFrame:
    """Parse per-frame DELTA ENERGY TERMS from gmx_MMPBSA CSV (supports GB/PB and CHARMM/AMBER)."""
    base_required = ["BOND", "ANGLE", "DIHED", "VDWAALS", "EEL", "1-4 VDW", "1-4 EEL", "TOTAL"]
    header: list[str] | None = None
    in_delta = False
    records: list[dict[str, Any]] = []

    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        for line_number, row in enumerate(csv.reader(handle), 1):
            cells = _csv_cells(row)
            if not cells:
                continue
            first = next((c for c in cells if c), "")
            if "DELTA ENERGY TERMS" in first.upper():
                in_delta, header = True, None
                continue
            if "ENERGY TERMS" in first.upper():
                in_delta, header = False, None
                continue
            if not in_delta:
                continue
            if cells[0].upper() == "FRAME #":
                header = cells
                if len(set(header)) != len(header):
                    raise ValueError(f"Duplicate column names in energy header at line {line_number}.")
                missing_base = set(["Frame #", *base_required]) - set(header)
                has_solvation = ("EGB" in header or "EPB" in header) and (
                    "ESURF" in header or "ENPOLAR" in header
                )
                if missing_base or not has_solvation:
                    raise ValueError(
                        f"Invalid gmx_MMPBSA energy header at line {line_number}; "
                        f"missing={sorted(missing_base)}, has_solvation={has_solvation}."
                    )
                continue
            if header is None or not re.fullmatch(r"\d+", cells[0]):
                continue
            if len(cells) != len(header):
                raise ValueError(f"Truncated or malformed energy row at line {line_number}.")
            rec = dict(zip(header, cells))
            row_dict: dict[str, Any] = {"Frame": int(rec["Frame #"])}
            for col in header:
                if col == "Frame #":
                    continue
                row_dict[f"DELTA_{col}"] = finite_float(rec[col], f"{col} at line {line_number}")
            records.append(row_dict)

    df = pd.DataFrame(records)
    if df.empty or df["Frame"].duplicated().any():
        raise ValueError(f"Energy CSV {path} contains missing or duplicate Frame identifiers.")
    df = df.sort_values("Frame").reset_index(drop=True)

    if expected_frames is not None:
        exp = np.asarray(expected_frames, dtype=int)
        if not np.array_equal(df["Frame"].to_numpy(dtype=int), exp):
            raise ValueError("Overall-energy and expected frame identifiers differ.")
    if frame_to_time is not None:
        df["Time_ns"] = df["Frame"].map(frame_to_time).astype(float)
        if not np.isfinite(df["Time_ns"]).all():
            raise ValueError("Energy frame-to-time mapping is incomplete.")
    return df


def parse_mmpbsa_summary_dat(path: str | Path) -> dict[str, float]:
    """Extract DELTA TOTAL and optional Interaction Entropy (-TdS) from FINAL_RESULTS_MMPBSA.dat."""
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    result: dict[str, float] = {}

    for line in text.splitlines():
        stripped = line.strip().lstrip("|").strip()
        if stripped.startswith("DELTA TOTAL"):
            tokens = stripped.split()
            if len(tokens) >= 4:
                result["delta_total_mean"] = finite_float(tokens[2], "DELTA TOTAL mean")
                result["delta_total_sd"] = finite_float(tokens[3], "DELTA TOTAL sd")
                result["delta_total_sem"] = (
                    finite_float(tokens[4], "DELTA TOTAL sem") if len(tokens) >= 5 else np.nan
                )
        elif re.match(r"^(?:IE(?:\s*\(\d+\))?|-T[dΔ]S)\b", stripped, re.I):
            tokens = stripped.split()
            nums: list[float] = []
            for tok in tokens[1:]:
                try:
                    nums.append(finite_float(tok, "IE token"))
                except ValueError:
                    continue
            if len(nums) >= 2:
                result["ie_minus_tds_mean"] = nums[0]
                result["ie_minus_tds_sd"] = nums[1]

    if "delta_total_mean" not in result:
        raise ValueError(f"DELTA TOTAL row not found in {path}.")
    return result


def parse_gmx_dssp_dat(path: str | Path) -> dict[str, Any]:
    """Parse GROMACS 2024/2026 `gmx dssp` character timeline into numeric class occupancy.

    Class encoding: 0=Coil (~,C,' ',-), 1=Helix (H,G,I,P), 2=Sheet (E,B), 3=Turn/Bend (T,S).
    Chain-break '=' characters are stripped so each row contains uniform residue columns.
    """
    code_map = {
        "~": 0, "C": 0, " ": 0, "-": 0,
        "H": 1, "G": 1, "I": 1, "P": 1,
        "E": 2, "B": 2,
        "T": 3, "S": 3,
    }
    rows: list[list[int]] = []
    expected_len: int | None = None

    for line_no, raw in enumerate(Path(path).read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        raw_line = raw.rstrip("\r\n")
        if not raw_line.strip() or raw_line.lstrip().startswith(("#", "@")):
            continue
        cleaned = raw_line.replace("=", "")
        if not cleaned:
            continue
        if expected_len is None:
            expected_len = len(cleaned)
        elif len(cleaned) != expected_len:
            raise ValueError(
                f"Inconsistent residue count in DSSP line {line_no}: expected {expected_len}, got {len(cleaned)}."
            )
        mapped: list[int] = []
        for ch in cleaned:
            key = ch.upper()
            if key not in code_map:
                raise ValueError(f"Unrecognized DSSP secondary structure character {ch!r} at line {line_no}.")
            mapped.append(code_map[key])
        rows.append(mapped)

    if not rows:
        raise ValueError(f"No DSSP trajectory frames found in {path}.")

    mat = np.asarray(rows, dtype=np.int8)
    helix_pct = 100.0 * np.mean(mat == 1, axis=1)
    sheet_pct = 100.0 * np.mean(mat == 2, axis=1)
    turn_pct = 100.0 * np.mean(mat == 3, axis=1)
    coil_pct = 100.0 * np.mean(mat == 0, axis=1)

    return {
        "matrix": mat,
        "n_frames": int(mat.shape[0]),
        "n_residues": int(mat.shape[1]),
        "helix_pct_per_frame": helix_pct,
        "sheet_pct_per_frame": sheet_pct,
        "turn_pct_per_frame": turn_pct,
        "coil_pct_per_frame": coil_pct,
        "mean_helix_pct": float(helix_pct.mean()),
        "mean_sheet_pct": float(sheet_pct.mean()),
        "per_residue_helix_pct": 100.0 * np.mean(mat == 1, axis=0),
        "per_residue_sheet_pct": 100.0 * np.mean(mat == 2, axis=0),
    }


def parse_gmx_cluster_log(path: str | Path) -> list[dict[str, Any]]:
    """Parse GROMACS `gmx cluster -g cluster.log` GROMOS cluster populations and medoids."""
    row_re = re.compile(
        r"^\s*(\d+)\s*\|\s*(\d+)\s+(?:[0-9.eE+-]+)\s*\|\s*([0-9.eE+-]+)"
    )
    clusters: list[dict[str, Any]] = []
    for raw in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        m = row_re.match(raw)
        if not m:
            continue
        clusters.append(
            {
                "cluster_id": int(m.group(1)),
                "n_structures": int(m.group(2)),
                "middle_time_ps": finite_float(m.group(3), "cluster middle time"),
            }
        )

    if not clusters:
        raise ValueError(f"No cluster rows found in {path}.")
    total = sum(c["n_structures"] for c in clusters)
    for c in clusters:
        c["occupancy_pct"] = 100.0 * c["n_structures"] / max(total, 1)
    return clusters


def normalize_micromamba_packages(payload: Any) -> list[dict[str, Any]]:
    """Accept micromamba's legacy JSON list or modern {'packages': [...]} object."""
    if isinstance(payload, dict):
        if payload.get("success") is False:
            raise ValueError("Micromamba reported an unsuccessful package query.")
        records = payload.get("packages")
    elif isinstance(payload, list):
        records = payload
    else:
        records = None

    if not isinstance(records, list) or not records:
        structure = sorted(payload) if isinstance(payload, dict) else type(payload).__name__
        raise ValueError(f"Unexpected micromamba package payload structure: {structure!r}")

    seen: set[str] = set()
    for idx, rec in enumerate(records):
        if not isinstance(rec, dict):
            raise ValueError(f"Package record {idx} is not an object.")
        if not all(isinstance(rec.get(k), str) and rec[k].strip() for k in ("name", "version")):
            raise ValueError(f"Package record {idx} lacks valid 'name' and 'version' fields.")
        pkg_name = rec["name"].strip().lower()
        if pkg_name in seen:
            raise ValueError(f"Duplicate installed package entry: {pkg_name}")
        seen.add(pkg_name)
    return records


def update_mdp_text(text: str, settings: dict[str, Any]) -> str:
    """Update or append key=value parameters in a GROMACS .mdp string deterministically."""
    remaining = {k.lower(): (k, str(v)) for k, v in settings.items()}
    output: list[str] = []

    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith(";") or "=" not in line:
            output.append(line)
            continue
        key = line.split("=", 1)[0].strip()
        key_lower = key.lower()
        if key_lower in remaining:
            orig_key, value = remaining.pop(key_lower)
            output.append(f"{orig_key:<24} = {value}")
        else:
            output.append(line)

    if remaining:
        output.append("")
        output.append("; Updated parameters")
        for _, (key, value) in remaining.items():
            output.append(f"{key:<24} = {value}")

    return "\n".join(output) + "\n"


def update_mdp_file(path: str | Path, settings: dict[str, Any]) -> None:
    """Update a GROMACS .mdp file in place."""
    mdp_path = Path(path)
    updated = update_mdp_text(mdp_path.read_text(encoding="utf-8"), settings)
    mdp_path.write_text(updated, encoding="utf-8")


def parse_pdb2gmx_terminus_choices(
    prompt_text: str,
    target_nter: str = "NH3+",
    target_cter: str = "COO-",
) -> list[str]:
    """Parse `gmx pdb2gmx -ter` interactive terminus menus into exact integer selections.

    Fixes the classic blind-pipe bug (`1 0 1 0`) where MET offers `0: MET1, 1: NH3+`
    while standard residues like ASN offer `0: NH3+, 1: NH2`, accidentally selecting
    a neutral N-terminus on later chains.
    """
    selections: list[str] = []
    current_kind: str | None = None
    current_options: dict[str, str] = {}

    def _flush() -> None:
        nonlocal current_kind, current_options
        if current_kind is None:
            return
        target = target_nter if current_kind == "start" else target_cter
        matched = [idx for idx, label in current_options.items() if label.upper() == target.upper()]
        if not matched:
            raise ValueError(
                f"Target terminus {target!r} not found in pdb2gmx {current_kind} options: {current_options}"
            )
        selections.append(matched[0])
        current_kind = None
        current_options = {}

    for line in prompt_text.splitlines():
        start_m = re.search(r"Select\s+(start|end)\s+terminus\s+type\s+for", line, re.I)
        if start_m:
            _flush()
            current_kind = start_m.group(1).lower()
            current_options = {}
            continue
        if current_kind is not None:
            opt_m = re.match(r"^\s*(\d+)\s*:\s*(\S+)", line)
            if opt_m:
                current_options[opt_m.group(1)] = opt_m.group(2).strip()
            elif current_options and line.strip():
                _flush()

    _flush()
    if not selections:
        raise ValueError("No terminus selection prompts detected in pdb2gmx output.")
    return selections


def parse_gmx_dump_checkpoint_step(text: str) -> int:
    """Extract step number from `gmx dump -cp` stdout/stderr."""
    match = re.search(r"^\s*step\s*=\s*(\d+)", text, re.MULTILINE)
    if not match:
        raise ValueError("Could not locate 'step =' in gmx dump checkpoint output.")
    return int(match.group(1))


def parse_gmx_dump_tpr_settings(text: str) -> tuple[float, int]:
    """Extract (dt_ps, nsteps) from `gmx dump -s` output."""
    dt_m = re.search(r"^\s*dt\s*=\s*([0-9.eE+-]+)", text, re.MULTILINE)
    steps_m = re.search(r"^\s*nsteps\s*=\s*(-?\d+)", text, re.MULTILINE)
    if not dt_m or not steps_m:
        raise ValueError("Could not locate 'dt' and 'nsteps' in gmx dump TPR output.")
    return float(dt_m.group(1)), int(steps_m.group(1))
