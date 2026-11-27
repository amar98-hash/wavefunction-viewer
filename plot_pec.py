"""Plot a two-column potential energy curve (radius and potential)."""

import argparse
import math
import os
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt


def positive_int(value: str) -> int:
    """Parse a positive integer for the downsampling stride."""
    try:
        stride = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive integer") from exc
    if stride < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return stride


def read_pec(path: Path) -> tuple[list[float], list[float]]:
    """Read and clean radius/potential pairs, ignoring file headers."""
    radii = []
    potentials = []

    with path.open(encoding="utf-8-sig") as pec_file:
        for line_number, line in enumerate(pec_file, start=1):
            content = line
            for marker in ("#", "%", "!"):
                content = content.split(marker, maxsplit=1)[0]
            fields = content.replace(",", " ").split()
            if len(fields) != 2:
                continue

            try:
                radius, potential = (
                    float(field.replace("D", "E").replace("d", "e"))
                    for field in fields
                )
            except ValueError:
                if radii:
                    raise ValueError(
                        f"{path}:{line_number}: expected two numeric columns"
                    )
                continue

            if not math.isfinite(radius) or not math.isfinite(potential):
                raise ValueError(f"{path}:{line_number}: values must be finite")
            radii.append(radius)
            potentials.append(potential)

    if not radii:
        raise ValueError(f"{path}: no two-column numeric PEC data found")

    rows = sorted(zip(radii, potentials), key=lambda row: row[0])
    cleaned_rows = []
    seen = set()
    for row in rows:
        if row not in seen:
            cleaned_rows.append(row)
            seen.add(row)

    cleaned_radii, cleaned_potentials = zip(*cleaned_rows)
    return list(cleaned_radii), list(cleaned_potentials)


def clean_input_file(
    path: Path, radii: list[float], potentials: list[float]
) -> tuple[bool, int]:
    """Rewrite a PEC in sorted, deduplicated two-column form if needed."""
    original = path.read_bytes()
    cleaned = "".join(
        f"{radius!r}\t{potential!r}\n"
        for radius, potential in zip(radii, potentials)
    ).encode("utf-8")
    original_line_count = len(original.splitlines())
    if original == cleaned:
        return False, original_line_count

    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            temporary_file.write(cleaned)
            temporary_file.flush()
            os.fsync(temporary_file.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()

    return True, original_line_count


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot and overlay one or more two-column PEC files."
    )
    parser.add_argument("pec_files", type=Path, nargs="+", help="input PEC file(s)")
    parser.add_argument("--r-min", type=float, help="keep rows with r >= this value")
    parser.add_argument("--r-max", type=float, help="keep rows with r <= this value")
    parser.add_argument(
        "--stride",
        type=positive_int,
        default=1,
        help="keep every Nth point after truncating (default: 1)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="processed two-column data output (default: <input>_processed.txt)",
    )
    parser.add_argument(
        "--save-plot",
        type=Path,
        help="save the plot to this image path instead of opening a window",
    )
    parser.add_argument(
        "--clean-input",
        action="store_true",
        help="rewrite the input as sorted, deduplicated two-column data",
    )
    args = parser.parse_args()

    if args.r_min is not None and args.r_max is not None:
        if args.r_min > args.r_max:
            parser.error("--r-min must not be greater than --r-max")
    if args.output is not None and len(args.pec_files) > 1:
        parser.error("--output can only be used with one input file")

    curves = []
    input_paths = {path.resolve() for path in args.pec_files}
    for pec_file in args.pec_files:
        try:
            radii, potentials = read_pec(pec_file)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        print(f"{pec_file}: loaded {len(radii)} unique points, sorted by radius")
        if args.clean_input:
            try:
                modified, original_line_count = clean_input_file(
                    pec_file, radii, potentials
                )
            except OSError as exc:
                parser.error(f"could not clean input PEC: {exc}")
            if modified:
                print(
                    f"Input modified: {pec_file} "
                    f"({original_line_count} lines rewritten as "
                    f"{len(radii)} unique rows)"
                )
            else:
                print(f"Input unchanged: {pec_file} is already clean")

        selected = [
            (radius, potential)
            for radius, potential in zip(radii, potentials)
            if (args.r_min is None or radius >= args.r_min)
            and (args.r_max is None or radius <= args.r_max)
        ]
        if not selected:
            parser.error(f"{pec_file}: the selected radius range contains no data")

        if args.stride > 1:
            downsampled = selected[:: args.stride]
            if (len(selected) - 1) % args.stride:
                downsampled.append(selected[-1])
            selected = downsampled

        curves.append((pec_file, radii, potentials, selected))

    transformed = args.r_min is not None or args.r_max is not None or args.stride > 1
    if args.output is not None and not transformed:
        parser.error("--output requires --r-min, --r-max, or --stride > 1")

    if transformed:
        planned_outputs = []
        for pec_file, _, _, selected in curves:
            output_path = args.output or pec_file.with_name(
                f"{pec_file.stem}_processed.txt"
            )
            if output_path.resolve() in input_paths:
                parser.error(
                    f"processed output must not overwrite an input PEC file: "
                    f"{output_path}"
                )
            planned_outputs.append((output_path, selected))
        resolved_outputs = [path.resolve() for path, _ in planned_outputs]
        if len(set(resolved_outputs)) != len(resolved_outputs):
            parser.error("multiple inputs resolve to the same processed output path")

        for output_path, selected in planned_outputs:
            try:
                with output_path.open(
                    "w", encoding="utf-8", newline="\n"
                ) as output_file:
                    for radius, potential in selected:
                        output_file.write(f"{radius:.12g} {potential:.12g}\n")
            except OSError as exc:
                parser.error(f"could not write processed data to {output_path}: {exc}")
            print(f"Wrote {len(selected)} processed points to {output_path}")

    if len(curves) == 1 and transformed:
        _, radii, potentials, selected = curves[0]
        plt.plot(radii, potentials, color="0.7", linewidth=1, label="Original")
        processed_radii, processed_potentials = zip(*selected)
        plt.plot(
            processed_radii,
            processed_potentials,
            linewidth=1.5,
            label="Truncated / downsampled",
        )
    else:
        for pec_file, _, _, selected in curves:
            plot_radii, plot_potentials = zip(*selected)
            plt.plot(
                plot_radii,
                plot_potentials,
                linewidth=1.5,
                label=pec_file.stem,
            )
        if len(curves) > 1:
            plt.legend()

    plt.xlabel("r")
    plt.ylabel("V(r)")
    plt.title(
        curves[0][0].name if len(curves) == 1 else "PEC overlay"
    )
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    if args.save_plot:
        try:
            plt.savefig(args.save_plot, dpi=300)
        except OSError as exc:
            parser.error(f"could not save plot: {exc}")
        print(f"Saved plot to {args.save_plot}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
