"""Find near-degenerate A and b(3Pi) vibrational levels at common J."""

import argparse
import math
from pathlib import Path


Level = tuple[int, str, float]
OUTPUT_HEADER = ("J", "v_A", "v_bPi", "E2_A", "E2_bPi", "DeltaE")


def read_energy_levels(path: Path) -> dict[int, list[Level]]:
    """Read v, J, E columns while preserving the original energy text."""
    levels: dict[int, list[Level]] = {}
    seen = set()
    header_found = False

    with path.open(encoding="utf-8-sig") as energy_file:
        for line_number, line in enumerate(energy_file, start=1):
            fields = line.split()
            if not fields:
                continue
            if not header_found:
                if len(fields) < 3 or fields[0].casefold() != "v" or fields[1].casefold() != "j":
                    raise ValueError(
                        f"{path}:{line_number}: expected columns beginning with v, J, E"
                    )
                header_found = True
                continue

            if len(fields) < 3:
                raise ValueError(f"{path}:{line_number}: expected v, J, and energy")
            try:
                vibrational = int(fields[0])
                rotational = int(fields[1])
                energy = float(fields[2].replace("D", "E").replace("d", "E"))
            except ValueError as exc:
                raise ValueError(
                    f"{path}:{line_number}: invalid v, J, or energy value"
                ) from exc

            if not math.isfinite(energy):
                raise ValueError(f"{path}:{line_number}: energy must be finite")
            key = (vibrational, rotational)
            if key in seen:
                raise ValueError(
                    f"{path}:{line_number}: duplicate level v={vibrational}, J={rotational}"
                )
            seen.add(key)
            levels.setdefault(rotational, []).append(
                (vibrational, fields[2], energy)
            )

    if not header_found or not seen:
        raise ValueError(f"{path}: no energy levels found")
    return levels


def find_candidates(
    a_levels: dict[int, list[Level]],
    b_levels: dict[int, list[Level]],
    j_min: int,
    j_max: int,
    max_delta: float,
) -> list[tuple[int, int, int, str, str, float]]:
    """Return all same-J vibrational pairs within the energy-gap limit."""
    candidates = []
    for rotational in sorted(a_levels.keys() & b_levels.keys()):
        if not j_min <= rotational <= j_max:
            continue
        for v_a, energy_a_text, energy_a in a_levels[rotational]:
            for v_b, energy_b_text, energy_b in b_levels[rotational]:
                delta = abs(energy_a - energy_b)
                if delta <= max_delta:
                    candidates.append(
                        (
                            rotational,
                            v_a,
                            v_b,
                            energy_a_text,
                            energy_b_text,
                            delta,
                        )
                    )

    candidates.sort(key=lambda row: (row[0], row[5], row[1], row[2]))
    return candidates


def main() -> None:
    script_directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description=(
            "Find near-degenerate A and b(3Pi) vibrational levels "
            "at equal J."
        )
    )
    parser.add_argument(
        "--a-file",
        type=Path,
        default=script_directory / "LiK-A_energy.out",
        help="A-state energy table (default: LiK-A_energy.out beside this script)",
    )
    parser.add_argument(
        "--b-file",
        type=Path,
        default=script_directory / "LiK-btPi_energy.out",
        help="b(3Pi)-state energy table (default: LiK-btPi_energy.out beside this script)",
    )
    parser.add_argument(
        "--j-min",
        type=int,
        default=19,
        help="minimum common J, inclusive (default: 19)",
    )
    parser.add_argument(
        "--j-max",
        type=int,
        default=50,
        help="maximum common J, inclusive (default: 50)",
    )
    parser.add_argument(
        "--max-delta",
        type=float,
        default=20.0,
        help="maximum absolute energy difference in cm^-1 (default: 20)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=script_directory / "LiK-SOC-candidates.out",
        help="output table path (default: LiK-SOC-candidates.out beside this script)",
    )
    args = parser.parse_args()

    a_file = args.a_file.resolve()
    b_file = args.b_file.resolve()
    output_file = args.output.resolve()
    if args.j_min < 0 or args.j_max < args.j_min:
        parser.error("J limits must be non-negative and --j-max >= --j-min")
    if not math.isfinite(args.max_delta) or args.max_delta < 0:
        parser.error("--max-delta must be a finite, non-negative number")
    for input_file in (a_file, b_file):
        if not input_file.is_file():
            parser.error(f"energy table not found: {input_file}")
    if output_file in {a_file, b_file}:
        parser.error("output path must not overwrite an input energy table")

    try:
        a_levels = read_energy_levels(a_file)
        b_levels = read_energy_levels(b_file)
        candidates = find_candidates(
            a_levels, b_levels, args.j_min, args.j_max, args.max_delta
        )

        output_file.parent.mkdir(parents=True, exist_ok=True)
        with output_file.open("w", encoding="utf-8", newline="\n") as table:
            table.write("\t".join(OUTPUT_HEADER) + "\n")
            for j_value, v_a, v_b, energy_a, energy_b, delta in candidates:
                table.write(
                    f"{j_value}\t{v_a}\t{v_b}\t{energy_a}\t{energy_b}\t{delta:.6f}\n"
                )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    print(
        f"Wrote {len(candidates)} candidate pairs to {output_file} "
        f"(J={args.j_min}..{args.j_max}, |DeltaE|<={args.max_delta} cm^-1)"
    )


if __name__ == "__main__":
    main()