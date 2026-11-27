"""Run LEVEL8 and export a selected radial wavefunction."""

import argparse
import csv
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path


FLOAT = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][+-]?\d+)?"
LEVEL_HEADER = re.compile(
    r"^\s*Level\s+v=\s*(\d+)\s+J=\s*(\d+).*?"
    r"wave function at\s+(\d+)\s+points",
    re.IGNORECASE,
)
WAVEFUNCTION_PAIR = re.compile(rf"({FLOAT})\s+({FLOAT})")


def require_wavefunction_output(input_file: Path) -> None:
    """Ensure the input requests LEVEL8 radial wavefunctions."""
    for line_number, line in enumerate(
        input_file.read_text(encoding="utf-8", errors="replace").splitlines(),
        start=1,
    ):
        record, _, comment = line.partition("%")
        labels = comment.split()
        if "NLEV1" not in labels or "LPRWF" not in labels:
            continue

        values = record.split()
        if len(values) != len(labels):
            raise ValueError(
                f"{input_file}:{line_number}: unexpected LEVEL8 control record"
            )
        try:
            lprwf = int(values[labels.index("LPRWF")])
        except ValueError as exc:
            raise ValueError(
                f"{input_file}:{line_number}: LPRWF must be an integer"
            ) from exc
        if lprwf >= 0:
            raise ValueError(
                f"{input_file}:{line_number}: LPRWF must be negative to write "
                "wavefunctions (use -1 for every radial mesh point)"
            )
        return

    raise ValueError(f"{input_file}: could not find the LEVEL8 LPRWF control record")


def extract_wavefunction(
    raw_output: Path, vibrational_level: int, rotational_level: int
) -> list[tuple[str, str]]:
    """Extract one v,J block as (R, psi) text pairs."""
    collecting = False
    expected_points = 0
    points: list[tuple[str, str]] = []

    with raw_output.open(encoding="utf-8", errors="replace") as output_file:
        for line in output_file:
            if line.lstrip().startswith("Level"):
                if collecting:
                    break
                header = LEVEL_HEADER.search(line)
                if header is not None:
                    collecting = (
                        int(header.group(1)) == vibrational_level
                        and int(header.group(2)) == rotational_level
                    )
                    if collecting:
                        expected_points = int(header.group(3))
                continue

            if collecting and "R(1-st)" not in line:
                points.extend(WAVEFUNCTION_PAIR.findall(line))

    if not collecting:
        raise ValueError(
            f"{raw_output}: no wavefunction block found for "
            f"v={vibrational_level}, J={rotational_level}"
        )
    if len(points) != expected_points:
        raise ValueError(
            f"{raw_output}: v={vibrational_level}, J={rotational_level} "
            f"contains {len(points)} radial points; expected {expected_points}"
        )
    return points


def _tail(path: Path, line_count: int = 20) -> str:
    if not path.is_file():
        return ""
    return "\n".join(
        path.read_text(encoding="utf-8", errors="replace").splitlines()[-line_count:]
    )


def run_level8(
    executable: Path,
    input_file: Path,
    raw_output: Path,
    data_output: Path,
    vibrational_level: int,
    rotational_level: int,
) -> int:
    """Run LEVEL8, save its full wavefunction output, and export one state."""
    require_wavefunction_output(input_file)

    with tempfile.TemporaryDirectory(prefix="level8_wavefunction_") as run_directory:
        run_path = Path(run_directory)
        run_executable = run_path / executable.name
        shutil.copy2(executable, run_executable)
        shutil.copy2(input_file, run_path / "6-A.inp")
        shutil.copy2(input_file, run_path / "7Li-A-X.txt")

        log_path = run_path / "level8.log"
        with log_path.open("w", encoding="utf-8") as log_file:
            result = subprocess.run(
                [str(run_executable)],
                cwd=run_path,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                check=False,
            )

        level_output = run_path / "Levelc10.out"
        if result.returncode != 0:
            details = _tail(run_path / "Levelc6.out") or _tail(log_path)
            raise RuntimeError(
                f"LEVEL8 exited with status {result.returncode}."
                f"{chr(10) + details if details else ''}"
            )
        if not level_output.is_file() or level_output.stat().st_size == 0:
            raise RuntimeError("LEVEL8 completed without producing Levelc10.out")

        points = extract_wavefunction(
            level_output, vibrational_level, rotational_level
        )
        with tempfile.TemporaryDirectory(
            prefix="calc_wavefunc_output_", dir=input_file.parent
        ) as output_directory:
            output_path = Path(output_directory)
            staged_raw = output_path / raw_output.name
            staged_data = output_path / data_output.name
            shutil.copy2(level_output, staged_raw)
            with staged_data.open(
                "w", encoding="ascii", newline=""
            ) as data_file:
                writer = csv.writer(data_file, delimiter="\t", lineterminator="\n")
                writer.writerow(("R_Angstrom", "psi"))
                writer.writerows(points)
            os.replace(staged_raw, raw_output)
            os.replace(staged_data, data_output)

    return len(points)


def main() -> None:
    script_directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description=(
            "Run LEVEL8 and save the complete wavefunction output plus one "
            "selected v,J wavefunction as a two-column DAT file."
        )
    )
    parser.add_argument("input_file", type=Path, help="LEVEL8 input file")
    parser.add_argument("--v", type=int, required=True, help="vibrational level")
    parser.add_argument(
        "--J", "--j", dest="j", type=int, required=True, help="rotational level"
    )
    parser.add_argument(
        "--exe",
        type=Path,
        default=script_directory / "level8.0.exe",
        help="LEVEL8 executable (default: level8.0.exe beside this script)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="overwrite existing wavefunction output files",
    )
    args = parser.parse_args()

    input_file = args.input_file.resolve()
    executable = args.exe.resolve()
    raw_output = input_file.with_name(f"{input_file.stem}-wf.out")
    data_output = input_file.with_name(
        f"{input_file.stem}-v{args.v}-J{args.j}-wf.dat"
    )

    if args.v < 0 or args.j < 0:
        parser.error("v and J must be non-negative")
    if not input_file.is_file():
        parser.error(f"input file not found: {input_file}")
    if not executable.is_file():
        parser.error(f"LEVEL8 executable not found: {executable}")
    if not args.force:
        existing = [path for path in (raw_output, data_output) if path.exists()]
        if existing:
            parser.error(
                "output already exists; use --force to replace: "
                + ", ".join(str(path) for path in existing)
            )

    try:
        point_count = run_level8(
            executable,
            input_file,
            raw_output,
            data_output,
            args.v,
            args.j,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))

    print(f"Wrote full LEVEL8 wavefunctions to {raw_output}")
    print(f"Wrote {point_count} R, psi points to {data_output}")


if __name__ == "__main__":
    main()
