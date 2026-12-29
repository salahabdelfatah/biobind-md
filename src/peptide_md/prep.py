"""Structure fetching, sanitization, chain trimming, and Kabsch C-alpha RMSD."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
from typing import Any
import urllib.request

import numpy as np


def fetch_rcsb_pdb(pdb_id: str, out_dir: str | Path) -> Path:
    """Download an experimental PDB coordinate file from RCSB."""
    code = pdb_id.strip().upper()
    if len(code) != 4 or not code.isalnum():
        raise ValueError(f"Invalid 4-character RCSB PDB ID: {pdb_id!r}")
    dest_dir = Path(out_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    out_path = dest_dir / f"{code}.pdb"
    if not out_path.is_file():
        url = f"https://files.rcsb.org/download/{code}.pdb"
        urllib.request.urlretrieve(url, out_path)
    return out_path


def kabsch_rmsd(
    mobile_coords: np.ndarray,
    ref_coords: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Compute optimal rigid-body C-alpha RMSD using the Kabsch SVD algorithm.

    Returns (rmsd, rotation_matrix_3x3, translation_vector_3) such that
    `(mobile_coords @ R.T) + t` is superposed onto `ref_coords`.
    """
    mob = np.asarray(mobile_coords, dtype=np.float64)
    ref = np.asarray(ref_coords, dtype=np.float64)
    if mob.shape != ref.shape or mob.ndim != 2 or mob.shape[1] != 3 or len(mob) < 3:
        raise ValueError("mobile_coords and ref_coords must have identical shape (N>=3, 3).")

    mob_ctr = mob.mean(axis=0)
    ref_ctr = ref.mean(axis=0)
    mob_zero = mob - mob_ctr
    ref_zero = ref - ref_ctr

    cov = mob_zero.T @ ref_zero
    u_mat, _, vt_mat = np.linalg.svd(cov)
    d_sign = 1.0 if np.linalg.det(vt_mat.T @ u_mat.T) >= 0.0 else -1.0
    diag = np.diag([1.0, 1.0, d_sign])
    rot = vt_mat.T @ diag @ u_mat.T

    aligned = mob_zero @ rot.T + ref_ctr
    rmsd = float(np.sqrt(np.mean(np.sum((aligned - ref) ** 2, axis=1))))
    translation = ref_ctr - mob_ctr @ rot.T
    return rmsd, rot, translation


def _cif_to_pdb_temp(cif_path: Path, pdb_temp_path: Path) -> Path:
    try:
        from Bio.PDB import MMCIFParser, PDBIO
    except ImportError as exc:
        raise ImportError(
            "Converting .cif files requires Biopython (`pip install 'peptide-md-suite[bio]'`)."
        ) from exc

    parser = MMCIFParser(QUIET=True)
    structure = parser.get_structure(cif_path.stem, str(cif_path))
    io = PDBIO()
    io.set_structure(structure)
    io.save(str(pdb_temp_path))
    return pdb_temp_path


def _is_hydrogen_atom(atom_name: str, element: str) -> bool:
    elem = element.strip().upper()
    if elem in {"H", "D"}:
        return True
    stripped = atom_name.strip().upper()
    return stripped.startswith("H") or (len(stripped) >= 2 and stripped[0].isdigit() and stripped[1] == "H")


def clean_and_prepare_pdb(
    input_path: str | Path,
    output_pdb: str | Path,
    keep_chains: list[str] | set[str] | None = None,
    trim_regions: dict[str, list[list[int] | tuple[int, int]]] | None = None,
    keep_heteroatoms: list[str] | set[str] | None = None,
    remove_waters: bool = True,
    remove_hydrogens: bool = True,
    altloc: str = "A",
) -> Path:
    """Clean a PDB or mmCIF structure into a MD-ready PDB file.

    Filters chains, trims terminal artifacts/signal peptides (`trim_regions`),
    keeps selected structural cofactors/ions (`keep_heteroatoms`), drops
    waters/hydrogens/disordered alternate conformations, and preserves clean
    TER records between chains.
    """
    src = Path(input_path)
    out = Path(output_pdb)
    out.parent.mkdir(parents=True, exist_ok=True)

    if src.suffix.lower() in {".cif", ".mmcif"}:
        tmp_pdb = out.with_suffix(".raw_converted.pdb")
        _cif_to_pdb_temp(src, tmp_pdb)
        lines = tmp_pdb.read_text(encoding="utf-8", errors="replace").splitlines()
        tmp_pdb.unlink(missing_ok=True)
    else:
        lines = src.read_text(encoding="utf-8", errors="replace").splitlines()

    chain_filter = set(keep_chains) if keep_chains is not None else None
    het_filter = {h.strip().upper() for h in keep_heteroatoms} if keep_heteroatoms is not None else set()
    trims = trim_regions or {}
    water_names = {"HOH", "WAT", "TIP3", "TIP3P", "SOL", "DOD"}

    kept_lines: list[str] = []
    seen_atoms: set[tuple[str, int, str, str]] = set()
    last_chain: str | None = None
    last_rec: str | None = None
    last_resnum: int | None = None

    for raw in lines:
        rec = raw[:6].strip()
        if rec == "ENDMDL":
            break
        if rec not in {"ATOM", "HETATM"} or len(raw) < 54:
            continue

        atom_name = raw[12:16]
        alt = raw[16]
        resname = raw[17:20].strip().upper()
        chain_id = raw[21].strip() or "A"
        try:
            resnum = int(raw[22:26].strip())
        except ValueError:
            continue
        icode = raw[26]
        element = raw[76:78] if len(raw) >= 78 else ""

        if chain_filter is not None and chain_id not in chain_filter:
            continue
        if alt not in {" ", altloc}:
            continue
        if remove_waters and resname in water_names:
            continue
        if remove_hydrogens and _is_hydrogen_atom(atom_name, element):
            continue

        if rec == "HETATM" and resname not in het_filter:
            continue

        trimmed = False
        for start_r, end_r in trims.get(chain_id, []):
            if int(start_r) <= resnum <= int(end_r):
                trimmed = True
                break
        if trimmed:
            continue

        atom_key = (chain_id, resnum, icode, atom_name.strip())
        if atom_key in seen_atoms:
            continue
        seen_atoms.add(atom_key)

        if last_chain is not None and (
            chain_id != last_chain
            or rec != last_rec
            or (rec == "HETATM" and resnum != last_resnum)
        ):
            kept_lines.append("TER")
        last_chain = chain_id
        last_rec = rec
        last_resnum = resnum

        # Clear altloc marker in standardized output
        normalized_line = raw[:16] + " " + raw[17:]
        kept_lines.append(normalized_line)

    if not kept_lines:
        raise ValueError(f"No atoms remained after cleaning {src}.")
    kept_lines.append("TER")
    kept_lines.append("END")
    out.write_text("\n".join(kept_lines) + "\n", encoding="utf-8")
    return out


def repair_missing_heavy_atoms(
    pdb_path: str | Path,
    output_pdb: str | Path,
) -> Path:
    """Reconstruct missing heavy sidechain/terminal atoms via PDBFixer when available.

    Sets `missingResidues = {}` so crystallographic terminal tails or unmodeled
    loops are never invented. Tries an in-process import first, then falls back
    to the active `python` executable on `PATH` (for Colab/conda sidecar envs),
    and finally copies the input unchanged if PDBFixer is not installed.
    """
    src = Path(pdb_path)
    out = Path(output_pdb)
    out.parent.mkdir(parents=True, exist_ok=True)

    try:
        from openmm.app import PDBFile
        from pdbfixer import PDBFixer

        fixer = PDBFixer(filename=str(src))
        fixer.missingResidues = {}
        fixer.findMissingAtoms()
        fixer.addMissingAtoms()
        with out.open("w", encoding="utf-8") as handle:
            PDBFile.writeFile(fixer.topology, fixer.positions, handle, keepIds=True)
        if out.is_file() and out.stat().st_size > 0:
            return out
    except ImportError:
        py_bin = shutil.which("python")
        if py_bin is not None:
            script = (
                "import sys; from pdbfixer import PDBFixer; from openmm.app import PDBFile; "
                "f = PDBFixer(filename=sys.argv[1]); f.missingResidues = {}; "
                "f.findMissingAtoms(); f.addMissingAtoms(); "
                "PDBFile.writeFile(f.topology, f.positions, open(sys.argv[2], 'w'), keepIds=True)"
            )
            proc = subprocess.run(
                [py_bin, "-c", script, str(src), str(out)],
                capture_output=True,
                text=True,
            )
            if proc.returncode == 0 and out.is_file() and out.stat().st_size > 0:
                return out

    if src.resolve() != out.resolve():
        shutil.copy2(src, out)
    return out


def _extract_ca_atoms(pdb_path: Path) -> dict[tuple[str, int], np.ndarray]:
    ca_map: dict[tuple[str, int], np.ndarray] = {}
    for raw in pdb_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if raw[:6].strip() != "ATOM" or len(raw) < 54:
            continue
        if raw[12:16].strip() != "CA":
            continue
        alt = raw[16]
        if alt not in {" ", "A"}:
            continue
        chain_id = raw[21].strip() or "A"
        resnum = int(raw[22:26].strip())
        key = (chain_id, resnum)
        if key not in ca_map:
            xyz = np.array(
                [float(raw[30:38]), float(raw[38:46]), float(raw[46:54])],
                dtype=np.float64,
            )
            ca_map[key] = xyz
    return ca_map


def inspect_pdb_inventory(pdb_path: str | Path) -> dict[str, Any]:
    """Summarize residue counts, atom counts, and heteroatoms per chain in a PDB file."""
    path = Path(pdb_path)
    chains: dict[str, set[int]] = {}
    chain_atoms: dict[str, int] = {}
    heteroatoms: dict[str, int] = {}

    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        rec = raw[:6].strip()
        if rec == "ENDMDL":
            break
        if rec not in {"ATOM", "HETATM"} or len(raw) < 54:
            continue
        resname = raw[17:20].strip().upper()
        chain_id = raw[21].strip() or "A"
        resnum = int(raw[22:26].strip())
        if rec == "ATOM":
            chains.setdefault(chain_id, set()).add(resnum)
            chain_atoms[chain_id] = chain_atoms.get(chain_id, 0) + 1
        else:
            heteroatoms[resname] = heteroatoms.get(resname, 0) + 1

    return {
        "chains": {
            ch: {
                "n_residues": len(res_set),
                "min_resnum": min(res_set),
                "max_resnum": max(res_set),
                "n_atoms": chain_atoms[ch],
            }
            for ch, res_set in sorted(chains.items())
        },
        "heteroatoms": dict(sorted(heteroatoms.items())),
    }


def compute_ca_rmsd_against_reference(
    model_pdb: str | Path,
    ref_pdb: str | Path,
    chain_map: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Compute rigid-body C-alpha RMSD (in Angstroms) between a model and reference PDB."""
    mod_ca = _extract_ca_atoms(Path(model_pdb))
    ref_ca = _extract_ca_atoms(Path(ref_pdb))
    mapping = chain_map or {}

    matched_mod: list[np.ndarray] = []
    matched_ref: list[np.ndarray] = []
    for (m_chain, resnum), xyz in sorted(mod_ca.items()):
        target_chain = mapping.get(m_chain, m_chain)
        if (target_chain, resnum) in ref_ca:
            matched_mod.append(xyz)
            matched_ref.append(ref_ca[(target_chain, resnum)])

    if len(matched_mod) < 3:
        raise ValueError(
            f"Too few matched C-alpha atoms ({len(matched_mod)}) between {model_pdb} and {ref_pdb}."
        )
    rmsd_a, _, _ = kabsch_rmsd(np.vstack(matched_mod), np.vstack(matched_ref))
    return {"ca_rmsd_angstrom": rmsd_a, "n_matched_ca": len(matched_mod)}
