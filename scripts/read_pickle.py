"""Export the interface charge pickle to a separate CSV file."""

import pickle
import argparse
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "interface_pair_charges.pickle"


def main():
    parser = argparse.ArgumentParser(
        description="Convert a pandas pickle file to CSV without overwriting the input."
    )
    parser.add_argument(
        "input",
        nargs="?",
        default=DEFAULT_INPUT,
        type=Path,
        help=f"Input pickle (default: {DEFAULT_INPUT})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="CSV output path (default: same path as input with a .csv extension)",
    )
    args = parser.parse_args()

    input_path = args.input
    if not input_path.is_absolute():
        input_path = Path.cwd() / input_path
    csv_path = args.output or input_path.with_suffix(".csv")
    if not csv_path.is_absolute():
        csv_path = Path.cwd() / csv_path

    if not input_path.is_file():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    try:
        df = pd.read_pickle(input_path)
    except (pickle.UnpicklingError, ValueError, EOFError, UnicodeDecodeError):
        # Recover a CSV accidentally saved under a .pickle filename by an older script.
        try:
            df = pd.read_csv(input_path)
        except Exception as exc:
            raise RuntimeError(
                f"Could not read {input_path} as either a pickle or CSV."
            ) from exc
        print(
            f"WARNING: {input_path.name} contains CSV text, not a valid pickle. "
            "Exporting its contents to a separate CSV file."
        )

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)
    print(f"Exported {len(df)} rows and {len(df.columns)} columns to {csv_path}")


if __name__ == "__main__":
    main()
