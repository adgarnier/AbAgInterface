"""Convert an mmCIF structure to PDB for tools that require PDB input."""

import argparse
from pathlib import Path
from typing import Optional, Union

from Bio.PDB import MMCIFParser, PDBIO
from Bio.PDB.PDBExceptions import PDBIOException


PathLike = Union[str, Path]


def convert_cif_to_pdb(cif_path: PathLike, pdb_path: Optional[PathLike] = None) -> Path:
    """Convert the first model in an mmCIF file to PDB, preserving atom numbers."""
    cif_path = Path(cif_path)
    if pdb_path is None:
        pdb_path = cif_path.parent / "pdb" / f"{cif_path.stem}.pdb"
    pdb_path = Path(pdb_path)

    if pdb_path.is_file():
        print(f"Skipping .cif to .pdb conversion for exisiting file: {pdb_path}")
        return pdb_path
    if not cif_path.is_file():
        raise FileNotFoundError(f"mmCIF file not found: {cif_path}")

    pdb_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Reading mmCIF: {cif_path}")

    parser = MMCIFParser(QUIET=True, auth_chains=True, auth_residues=True)
    structure = parser.get_structure(cif_path.stem, str(cif_path))
    first_model = next(structure.get_models(), None)
    if first_model is None:
        raise ValueError(f"No coordinate model found in mmCIF file: {cif_path}")
    chain_ids = [chain.id for chain in first_model.get_chains()]
    atom_count = sum(1 for _ in first_model.get_atoms())
    print(
        f"Converting model {first_model.id}: {len(chain_ids)} chains, "
        f"{atom_count} atoms"
    )

    writer = PDBIO()
    writer.set_structure(first_model)
    try:
        # Preserve source atom serials so existing CDR atom IDs can still match.
        writer.save(str(pdb_path), preserve_atom_numbering=True)
    except PDBIOException as exc:
        raise ValueError(
            f"Could not represent {cif_path} as PDB. Check chain IDs, residue "
            "numbers, and atom serials for PDB format limits."
        ) from exc

    print(f"Wrote PDB: {pdb_path}")
    return pdb_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert the first model of an mmCIF structure to PDB."
    )
    parser.add_argument("cif_path", help="Input mmCIF file")
    parser.add_argument(
        "pdb_path",
        nargs="?",
        help="Output PDB file (defaults to the input path with a .pdb suffix)",
    )
    args = parser.parse_args()

    convert_cif_to_pdb(args.cif_path, args.pdb_path)


if __name__ == "__main__":
    main()
