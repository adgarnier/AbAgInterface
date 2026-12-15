"""Build a generic chain-pair index from the mmCIF files in structures/raw/cif."""

import argparse
from pathlib import Path

import pandas as pd
from Bio.PDB import MMCIFParser
from Bio.PDB.Polypeptide import is_aa


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CIF_DIR = PROJECT_ROOT / "structures" / "raw" / "full_structure_cif"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "cif_pairs.pickle"


def get_protein_chains(cif_path: Path):
    """Return chain IDs and amino-acid residue counts from the first model."""
    parser = MMCIFParser(QUIET=True, auth_chains=True, auth_residues=True)
    structure = parser.get_structure(cif_path.stem, str(cif_path))
    model = next(structure.get_models(), None)
    if model is None:
        return []

    protein_chains = []
    for chain in model.get_chains():
        residues = [residue for residue in chain.get_residues() if is_aa(residue, standard=False)]
        if residues:
            protein_chains.append((chain.id, len(residues)))
    return protein_chains


def build_pairs(cif_dir: Path) -> pd.DataFrame:
    """Create one row per CIF containing exactly two protein chains."""
    rows = []
    for cif_path in sorted(cif_dir.glob("*.cif")):
        print(f"Reading {cif_path.name}")
        protein_chains = get_protein_chains(cif_path)
        if len(protein_chains) != 2:
            chain_ids = [chain_id for chain_id, _ in protein_chains]
            print(
                f"SKIPPING {cif_path.name}: expected 2 protein chains, "
                f"found {len(protein_chains)} ({chain_ids})"
            )
            continue

        (chain_a, residues_a), (chain_b, residues_b) = protein_chains
        rows.append(
            {
                "idcode": cif_path.stem.split("_", 1)[0],
                "chain_a": chain_a,
                "chain_b": chain_b,
                "cif_path": cif_path.relative_to(PROJECT_ROOT).as_posix(),
                "chain_a_nres": residues_a,
                "chain_b_nres": residues_b,
            }
        )

    return pd.DataFrame(
        rows,
        columns=(
            "idcode",
            "chain_a",
            "chain_b",
            "cif_path",
            "chain_a_nres",
            "chain_b_nres",
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create a pickle index of two-protein-chain CIF structures."
    )
    parser.add_argument(
        "--cif-dir", type=Path, default=DEFAULT_CIF_DIR, help="Folder of CIF files"
    )
    parser.add_argument(
        "--output", type=Path, default=DEFAULT_OUTPUT, help="Output pickle path"
    )
    args = parser.parse_args()

    if not args.cif_dir.is_dir():
        raise FileNotFoundError(f"CIF folder not found: {args.cif_dir}")

    pairs = build_pairs(args.cif_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pairs.to_pickle(args.output)
    print(f"Saved {len(pairs)} chain pairs to {args.output}")


if __name__ == "__main__":
    main()
