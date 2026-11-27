"""Run LEVEL8 for an input file and export FCF or energy-level rows."""

import argparse
import re
import shutil
import subprocess
import tempfile
from pathlib import Path


FLOAT = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][+-]?\d+)?"
FCF_ROW = re.compile(
    rf"^\s*([PQR])\(\s*(\d+)\)\s+(\d+)\s+-\s+(\d+)\s+"
    rf"({FLOAT})\s+({FLOAT})\s+{FLOAT}\s+({FLOAT})\s+{FLOAT}\s*$"
)
FCF_PREFIX = re.compile(r"^\s*[PQR]\(")
ENERGY_ROW = re.compile(rf"^\s*(\d+)\s+(\d+)\s+({FLOAT})\s+{FLOAT}\s*$")

FCF_HEADER = ("Branch", 'J"', "v'", 'v"', "E_lower", "E2-E1", "FCF")
ENERGY_HEADER = ("v", "J", "E")


def _normalize_float(value: str) -> str:
    return value.replace("D", "E").replace("d", "E")


def extract_fcf_rows(level_output: Path) -> list[tuple[str, ...]]:
    """Extract branch, quantum numbers, energies, and FCF from LEVEL8 output."""
    rows = []
    with level_output.open(encoding="utf-8", errors="replace") as output_file:
        for line_number, line in enumerate(output_file, start=1):
            if not FCF_PREFIX.match(line):
                continue
            match = FCF_ROW.match(line)
            if match is None:
                raise ValueError(
                    f"{level_output}:{line_number}: unrecognized FCF transition row"
                )
            branch, j_value, v_prime, v_double_prime, e_lower, energy_delta, fcf = (
                match.groups()
            )
            rows.append(
                (
                    branch,
                    j_value,
                    v_prime,
                    v_double_prime,
                    _normalize_float(e_lower),
                    _normalize_float(energy_delta),
                    _normalize_float(fcf),
                )
            )

    if not rows:
        raise ValueError(f"{level_output}: no FCF transition rows found")
    return rows


def extract_energy_rows(level_output: Path) -> list[tuple[str, ...]]:
    """Extract vibrational and rotational quantum numbers and energies."""
    rows = []
    with level_output.open(encoding="utf-8", errors="replace") as output_file:
        for line in output_file:
            match = ENERGY_ROW.match(line)
            if match is not None:
                rows.append(
                    tuple(_normalize_float(value) for value in match.groups())
                )

    if not rows:
        raise ValueError(f"{level_output}: no energy-level rows found")
    return rows


def run_level8(
    executable: Path, input_file: Path, mode: str
) -> list[tuple[str, ...]]:
    """Run LEVEL8 in a temporary directory and return the selected rows."""
    with tempfile.TemporaryDirectory(prefix="level8_") as temporary_directory:
        run_directory = Path(temporary_directory)
        run_executable = run_directory / executable.name
        shutil.copy2(executable, run_executable)
        shutil.copy2(input_file, run_directory / "6-A.inp")
        shutil.copy2(input_file, run_directory / "7Li-A-X.txt")

        result = subprocess.run(
            [str(run_executable)],
            cwd=run_directory,
            check=False,
        )
        if result.returncode != 0:
            main_output = run_directory / "Levelc6.out"
            details = ""
            if main_output.exists():
                details = "\n" + "\n".join(
                    main_output.read_text(
                        encoding="utf-8", errors="replace"
                    ).splitlines()[-20:]
                )
            raise RuntimeError(
                f"LEVEL8 exited with status {result.returncode}.{details}"
            )

        output_name = "Levelc8.out" if mode == "fcf" else "Levelc7.out"
        level_output = run_directory / output_name
        if not level_output.is_file() or level_output.stat().st_size == 0:
            raise RuntimeError(
                f"LEVEL8 completed without producing a non-empty {output_name}"
            )

        if mode == "fcf":
            return extract_fcf_rows(level_output)
        return extract_energy_rows(level_output)


def main() -> None:
    script_directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Run LEVEL8 and export FCF transitions or energy levels."
    )
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument(
        "-fcf", dest="mode", action="store_const", const="fcf",
        help="extract FCF transitions from Levelc8.out",
    )
    mode_group.add_argument(
        "-energy", dest="mode", action="store_const", const="energy",
        help="extract energy levels from Levelc7.out",
    )
    parser.add_argument("input_file", type=Path, help="LEVEL8 input file")
    parser.add_argument(
        "--exe",
        type=Path,
        default=script_directory / "level8.0.exe",
        help="LEVEL8 executable (default: level8.0.exe beside this script)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="output path (default: <input>_<mode>.out beside the input)",
    )
    args = parser.parse_args()

    input_file = args.input_file.resolve()
    executable = args.exe.resolve()
    output_file = (
        args.output.resolve()
        if args.output is not None
        else input_file.with_name(f"{input_file.stem}_{args.mode}.out")
    )

    if not input_file.is_file():
        parser.error(f"input file not found: {input_file}")
    if not executable.is_file():
        parser.error(f"LEVEL8 executable not found: {executable}")
    if output_file in {input_file, executable}:
        parser.error("output path must not overwrite the input or executable")

    try:
        rows = run_level8(executable, input_file, args.mode)
        header = FCF_HEADER if args.mode == "fcf" else ENERGY_HEADER
        output_file.parent.mkdir(parents=True, exist_ok=True)
        with output_file.open("w", encoding="utf-8", newline="\n") as table:
            table.write("\t".join(header) + "\n")
            for row in rows:
                table.write("\t".join(row) + "\n")
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))

    print(f"Wrote {len(rows)} {args.mode} rows to {output_file}")


if __name__ == "__main__":
    main()
