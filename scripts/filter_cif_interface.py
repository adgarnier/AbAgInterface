"""Write a CIF containing only residues listed as interface residues in a CSV."""

import argparse
import ast
from pathlib import Path

import pandas as pd
from Bio.PDB import MMCIFIO, MMCIFParser, Select


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV = PROJECT_ROOT / "data" / "interface_buried_pairs.csv"
DEFAULT_CIF = PROJECT_ROOT / "structures" / "raw" / "full_structure_cif" / "1A6Z.cif"
DEFAULT_OUTPUT = (
    PROJECT_ROOT
    / "structures"
    / "raw"
    / "full_structure_cif"
    / "interface_test"
    / "1A6Z_AB_interface_residues.cif"
)


def interface_key(chain, residue_number, residue_name):
    """Normalize a CSV residue tuple to chain, author number, and residue name."""
    return str(chain).strip(), str(residue_number).strip(), str(residue_name).strip().upper()


def cif_residue_key(chain, residue):
    """Build the matching key from a Bio.PDB residue, including insertion codes."""
    number = str(residue.id[1])
    insertion_code = str(residue.id[2]).strip()
    if insertion_code:
        number += insertion_code
    return interface_key(chain.id, number, residue.resname)


class InterfaceResidueSelect(Select):
    def __init__(self, interface_residues, chains):
        self.interface_residues = interface_residues
        self.chains = chains

    def accept_chain(self, chain):
        return chain.id in self.chains

    def accept_residue(self, residue):
        return cif_residue_key(residue.get_parent(), residue) in self.interface_residues


def main():
    parser = argparse.ArgumentParser(
        description="Filter a CIF to residues identified as interface residues in a CSV."
    )
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV, help="Interface CSV")
    parser.add_argument("--cif", type=Path, default=DEFAULT_CIF, help="Source CIF")
    parser.add_argument("--idcode", default="1A6Z", help="Structure ID in the CSV")
    parser.add_argument("--chain-a", default="A", help="First chain ID")
    parser.add_argument("--chain-b", default="B", help="Second chain ID")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Filtered CIF path")
    args = parser.parse_args()

    csv_path = args.csv if args.csv.is_absolute() else PROJECT_ROOT / args.csv
    cif_path = args.cif if args.cif.is_absolute() else PROJECT_ROOT / args.cif
    output_path = args.output if args.output.is_absolute() else PROJECT_ROOT / args.output
    if not csv_path.is_file():
        raise FileNotFoundError(f"Interface CSV not found: {csv_path}")
    if not cif_path.is_file():
        raise FileNotFoundError(f"Source CIF not found: {cif_path}")

    df = pd.read_csv(csv_path)
    idcode = args.idcode.casefold()
    rows = df[
        (df["idcode"].astype(str).str.casefold() == idcode)
        & (df["chain_a"].astype(str).str.strip() == args.chain_a)
        & (df["chain_b"].astype(str).str.strip() == args.chain_b)
    ]
    if len(rows) != 1:
        raise ValueError(
            f"Expected one CSV row for {args.idcode} chains "
            f"{args.chain_a}/{args.chain_b}; found {len(rows)}."
        )

    row = rows.iloc[0]
    interface_residues = {
        interface_key(*residue)
        for column in ("chain_a_interface_residues", "chain_b_interface_residues")
        for residue in ast.literal_eval(row[column])
    }
    chains = {args.chain_a, args.chain_b}

    structure = MMCIFParser(QUIET=True, auth_chains=True, auth_residues=True).get_structure(
        args.idcode, str(cif_path)
    )
    found_residues = {
        cif_residue_key(chain, residue)
        for model in structure
        for chain in model
        for residue in chain
        if chain.id in chains
    }
    selected_residues = interface_residues & found_residues
    if not selected_residues:
        raise ValueError("No CSV interface residues matched residues in the source CIF.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = MMCIFIO()
    writer.set_structure(structure)
    writer.save(str(output_path), select=InterfaceResidueSelect(selected_residues, chains))

    atom_count = sum(
        1
        for model in structure
        for chain in model
        for residue in chain
        if cif_residue_key(chain, residue) in selected_residues
        for _ in residue.get_atoms()
    )
    print(f"CSV interface residues: {len(interface_residues)}")
    print(f"Matched residues in CIF: {len(selected_residues)}")
    print(f"Atoms written: {atom_count}")
    print(f"Filtered CIF: {output_path}")


if __name__ == "__main__":
    main()
