"""Plot a two-column radial wavefunction data file."""

import argparse
from dataclasses import dataclass
import math
import re
from pathlib import Path

import matplotlib.pyplot as plt


STATE_DATA_FILE = re.compile(
    r"^(?P<input_stem>.+)-v(?P<v>\d+)-J(?P<j>\d+)-wf$"
)
LEVEL_ENERGY = re.compile(
    r"^\s*Level\s+v=\s*(\d+)\s+J=\s*(\d+)\s+E=\s*"
    r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][+-]?\d+)?)"
)
LEVEL_WAVEFUNCTION = re.compile(
    r"^\s*Level\s+v=\s*(\d+)\s+J=\s*(\d+)\s+E=\s*"
    r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][+-]?\d+)?).*?"
    r"wave function at\s+(\d+)\s+points",
    re.IGNORECASE,
)
WAVEFUNCTION_PAIR = re.compile(
    r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][+-]?\d+)?)\s+"
    r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][+-]?\d+)?)"
)


@dataclass(frozen=True)
class Candidate:
    j: int
    v_a: int
    v_bpi: int
    energy_a: float
    energy_bpi: float
    delta_e: float


def positive_float(value: str) -> float:
    """Parse a positive, finite plotting scale."""
    try:
        scale = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive finite number") from exc
    if not math.isfinite(scale) or scale <= 0:
        raise argparse.ArgumentTypeError("must be a positive finite number")
    return scale


def read_wavefunction(path: Path) -> tuple[list[float], list[float]]:
    """Read internuclear distance and signed wavefunction amplitude columns."""
    radii = []
    amplitudes = []

    with path.open(encoding="utf-8-sig") as data_file:
        for line_number, line in enumerate(data_file, start=1):
            fields = line.split()
            if not fields:
                continue
            if (
                not radii
                and len(fields) == 2
                and fields[0].lower() == "r_angstrom"
                and fields[1].lower() == "psi"
            ):
                continue
            if len(fields) != 2:
                raise ValueError(
                    f"{path}:{line_number}: expected two columns (R and psi)"
                )

            try:
                radius, amplitude = (
                    float(field.replace("D", "E").replace("d", "e"))
                    for field in fields
                )
            except ValueError as exc:
                raise ValueError(
                    f"{path}:{line_number}: expected numeric R and psi values"
                ) from exc

            if not math.isfinite(radius) or not math.isfinite(amplitude):
                raise ValueError(f"{path}:{line_number}: values must be finite")
            if radii and radius <= radii[-1]:
                raise ValueError(
                    f"{path}:{line_number}: R values must be strictly increasing"
                )
            radii.append(radius)
            amplitudes.append(amplitude)

    if len(radii) < 2:
        raise ValueError(f"{path}: expected at least two wavefunction points")
    return radii, amplitudes


def read_pec(path: Path) -> tuple[list[float], list[float]]:
    """Read radius and potential-energy columns from a PEC data file."""
    radii = []
    energies = []

    with path.open(encoding="utf-8-sig") as pec_file:
        for line_number, line in enumerate(pec_file, start=1):
            content = line
            for marker in ("#", "%", "!"):
                content = content.split(marker, maxsplit=1)[0]
            fields = content.replace(",", " ").split()
            if not fields:
                continue
            if len(fields) != 2:
                if radii:
                    raise ValueError(
                        f"{path}:{line_number}: expected two PEC columns"
                    )
                continue

            try:
                radius, energy = (
                    float(field.replace("D", "E").replace("d", "e"))
                    for field in fields
                )
            except ValueError as exc:
                if not radii:
                    continue
                raise ValueError(
                    f"{path}:{line_number}: expected numeric PEC values"
                ) from exc

            if not math.isfinite(radius) or not math.isfinite(energy):
                raise ValueError(f"{path}:{line_number}: PEC values must be finite")
            if radii and radius <= radii[-1]:
                raise ValueError(
                    f"{path}:{line_number}: PEC R values must be strictly increasing"
                )
            radii.append(radius)
            energies.append(energy)

    if len(radii) < 2:
        raise ValueError(f"{path}: expected at least two PEC data points")
    return radii, energies


def read_level_input_pec(path: Path) -> tuple[list[float], list[float]]:
    """Read the potential table and unit factors from a LEVEL input file."""
    lines = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    point_count = None
    table_start = None
    radius_factor = 1.0
    energy_factor = 1.0
    energy_shift = 0.0

    for line_index, line in enumerate(lines):
        record, _, comment = line.partition("%")
        labels = comment.split()
        if "NTP" in labels:
            try:
                point_count = int(record.split()[0])
            except (IndexError, ValueError) as exc:
                raise ValueError(f"{path}:{line_index + 1}: invalid NTP record") from exc
        if {"RFACT", "EFACT", "VSHIFT"}.issubset(labels):
            values = record.split()
            if len(values) < 3:
                raise ValueError(
                    f"{path}:{line_index + 1}: invalid RFACT/EFACT/VSHIFT record"
                )
            try:
                radius_factor, energy_factor, energy_shift = (
                    float(value.replace("D", "E").replace("d", "e"))
                    for value in values[:3]
                )
            except ValueError as exc:
                raise ValueError(
                    f"{path}:{line_index + 1}: invalid potential unit factors"
                ) from exc
            table_start = line_index + 1

    if point_count is None or table_start is None:
        raise ValueError(f"{path}: missing NTP or RFACT/EFACT/VSHIFT record")

    radii = []
    energies = []
    for line_index, line in enumerate(lines[table_start:], start=table_start + 1):
        if not line.strip():
            continue
        if len(radii) == point_count:
            break
        fields = line.split()
        if len(fields) != 2:
            raise ValueError(
                f"{path}:{line_index}: expected a two-column potential point"
            )
        try:
            radius, energy = (
                float(value.replace("D", "E").replace("d", "e"))
                for value in fields
            )
        except ValueError as exc:
            raise ValueError(
                f"{path}:{line_index}: expected numeric potential values"
            ) from exc

        radius *= radius_factor
        energy = energy * energy_factor + energy_shift
        if not math.isfinite(radius) or not math.isfinite(energy):
            raise ValueError(f"{path}:{line_index}: potential values must be finite")
        if radii and radius <= radii[-1]:
            raise ValueError(f"{path}:{line_index}: potential R must increase")
        radii.append(radius)
        energies.append(energy)

    if len(radii) != point_count:
        raise ValueError(
            f"{path}: read {len(radii)} potential points; NTP declares {point_count}"
        )
    return radii, energies


def read_candidates(path: Path) -> list[Candidate]:
    """Read J, vibrational assignments, energies, and gaps from the candidate table."""
    required = ("J", "v_A", "v_bPi", "E2_A", "E2_bPi", "DeltaE")
    candidates = []
    header = None

    with path.open(encoding="utf-8-sig") as candidate_file:
        for line_number, line in enumerate(candidate_file, start=1):
            fields = line.split()
            if not fields:
                continue
            if header is None:
                header = fields
                missing = [name for name in required if name not in header]
                if missing:
                    raise ValueError(
                        f"{path}:{line_number}: missing columns {', '.join(missing)}"
                    )
                continue
            if len(fields) != len(header):
                raise ValueError(
                    f"{path}:{line_number}: expected {len(header)} candidate fields"
                )
            values = dict(zip(header, fields))
            try:
                candidate = Candidate(
                    j=int(values["J"]),
                    v_a=int(values["v_A"]),
                    v_bpi=int(values["v_bPi"]),
                    energy_a=float(values["E2_A"]),
                    energy_bpi=float(values["E2_bPi"]),
                    delta_e=float(values["DeltaE"]),
                )
            except ValueError as exc:
                raise ValueError(
                    f"{path}:{line_number}: invalid candidate value"
                ) from exc
            candidates.append(candidate)

    if not candidates:
        raise ValueError(f"{path}: no candidate rows found")
    return candidates


def read_requested_wavefunctions(
    path: Path, requested: set[tuple[int, int]]
) -> dict[tuple[int, int], tuple[float, list[float], list[float]]]:
    """Load only requested (v,J) blocks from a raw LEVEL wavefunction output."""
    states = {}
    current_state = None
    samples = []

    def store_current_state() -> None:
        if current_state is None:
            return
        key, energy, expected_points = current_state
        if len(samples) != expected_points:
            raise ValueError(
                f"{path}: v={key[0]}, J={key[1]} has {len(samples)} points; "
                f"expected {expected_points}"
            )
        states[key] = (
            energy,
            [radius for radius, _ in samples],
            [amplitude for _, amplitude in samples],
        )

    with path.open(encoding="utf-8", errors="replace") as output_file:
        for line in output_file:
            if line.lstrip().startswith("Level"):
                store_current_state()
                current_state = None
                samples = []
                header = LEVEL_WAVEFUNCTION.search(line)
                if header is None:
                    continue
                v_value = int(header.group(1))
                j_value = int(header.group(2))
                key = (v_value, j_value)
                if key in requested:
                    energy = float(
                        header.group(3).replace("D", "E").replace("d", "e")
                    )
                    current_state = (key, energy, int(header.group(4)))
                continue

            if current_state is None or "R(1-st)" in line:
                continue
            for radius, amplitude in WAVEFUNCTION_PAIR.findall(line):
                samples.append(
                    (
                        float(radius.replace("D", "E").replace("d", "e")),
                        float(amplitude.replace("D", "E").replace("d", "e")),
                    )
                )

    store_current_state()
    missing = requested.difference(states)
    if missing:
        missing_labels = ", ".join(
            f"v={v_value}, J={j_value}" for v_value, j_value in sorted(missing)
        )
        raise ValueError(f"{path}: missing requested wavefunctions: {missing_labels}")
    return states


def plot_candidate(
    candidate: Candidate,
    state_a: tuple[float, list[float], list[float]],
    state_bpi: tuple[float, list[float], list[float]],
    pec_a: tuple[list[float], list[float]],
    pec_bpi: tuple[list[float], list[float]],
    output_path: Path,
    wavefunction_scale: float,
) -> None:
    """Write one candidate's paired wavefunctions over their PECs."""
    energy_a, radii_a, amplitudes_a = state_a
    energy_bpi, radii_bpi, amplitudes_bpi = state_bpi
    figure, axis = plt.subplots(figsize=(10, 6))
    axis.plot(*pec_a, color="tab:orange", linewidth=1.5, label="A PEC")
    axis.plot(*pec_bpi, color="tab:green", linewidth=1.5, label="bPi PEC")
    axis.plot(
        radii_a,
        [energy_a + wavefunction_scale * value for value in amplitudes_a],
        color="tab:blue",
        linewidth=1.0,
        label=rf"A $\psi$, $v={candidate.v_a}$",
    )
    axis.plot(
        radii_bpi,
        [energy_bpi + wavefunction_scale * value for value in amplitudes_bpi],
        color="tab:red",
        linewidth=1.0,
        label=rf"bPi $\psi$, $v={candidate.v_bpi}$",
    )
    axis.axhline(energy_a, color="tab:blue", linewidth=0.7, linestyle="--")
    axis.axhline(energy_bpi, color="tab:red", linewidth=0.7, linestyle="--")
    axis.set_xlabel(r"Internuclear distance $R$ ($\mathrm{\AA}$)")
    axis.set_ylabel(r"Energy / shifted $\psi$ (cm$^{-1}$)")
    axis.set_title(
        f"J={candidate.j}, vA={candidate.v_a}, v_bPi={candidate.v_bpi}, "
        f"|Delta E|={candidate.delta_e:.4f} cm-1"
    )
    axis.grid(True, alpha=0.3)
    axis.legend(loc="best")
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def plot_all_candidates(
    candidates: list[Candidate],
    states_a: dict[tuple[int, int], tuple[float, list[float], list[float]]],
    states_bpi: dict[tuple[int, int], tuple[float, list[float], list[float]]],
    pec_a: tuple[list[float], list[float]],
    pec_bpi: tuple[list[float], list[float]],
    output_path: Path,
    wavefunction_scale: float,
) -> None:
    """Write a low-opacity overview containing all candidate wavefunctions."""
    figure, axis = plt.subplots(figsize=(12, 7))
    for index, candidate in enumerate(candidates):
        energy_a, radii_a, amplitudes_a = states_a[(candidate.v_a, candidate.j)]
        energy_bpi, radii_bpi, amplitudes_bpi = states_bpi[
            (candidate.v_bpi, candidate.j)
        ]
        axis.plot(
            radii_a,
            [energy_a + wavefunction_scale * value for value in amplitudes_a],
            color="tab:blue",
            linewidth=0.55,
            alpha=0.12,
            label="A candidate wavefunctions" if index == 0 else None,
        )
        axis.plot(
            radii_bpi,
            [energy_bpi + wavefunction_scale * value for value in amplitudes_bpi],
            color="tab:red",
            linewidth=0.55,
            alpha=0.12,
            label="bPi candidate wavefunctions" if index == 0 else None,
        )

    axis.plot(*pec_a, color="tab:orange", linewidth=1.8, label="A PEC")
    axis.plot(*pec_bpi, color="tab:green", linewidth=1.8, label="bPi PEC")
    axis.set_xlabel(r"Internuclear distance $R$ ($\mathrm{\AA}$)")
    axis.set_ylabel(r"Energy / shifted $\psi$ (cm$^{-1}$)")
    axis.set_title(f"All SOC candidate wavefunctions ({len(candidates)} pairs)")
    axis.grid(True, alpha=0.3)
    axis.legend(loc="best")
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def generate_candidate_plots(
    candidate_file: Path,
    raw_a_file: Path,
    raw_bpi_file: Path,
    pec_a_file: Path,
    pec_bpi_input: Path,
    output_directory: Path,
    wavefunction_scale: float,
    force: bool,
) -> int:
    """Generate per-candidate overlays and one combined overview."""
    for path in (candidate_file, raw_a_file, raw_bpi_file, pec_a_file, pec_bpi_input):
        if not path.is_file():
            raise ValueError(f"required input file not found: {path}")

    candidates = read_candidates(candidate_file)
    requested_a = {(candidate.v_a, candidate.j) for candidate in candidates}
    requested_bpi = {(candidate.v_bpi, candidate.j) for candidate in candidates}
    states_a = read_requested_wavefunctions(raw_a_file, requested_a)
    states_bpi = read_requested_wavefunctions(raw_bpi_file, requested_bpi)
    pec_a = read_pec(pec_a_file)
    pec_bpi = read_level_input_pec(pec_bpi_input)

    for candidate in candidates:
        actual_a = states_a[(candidate.v_a, candidate.j)][0]
        actual_bpi = states_bpi[(candidate.v_bpi, candidate.j)][0]
        if abs(actual_a - candidate.energy_a) > 0.02:
            raise ValueError(
                f"candidate J={candidate.j}, vA={candidate.v_a}: energy in "
                f"{raw_a_file} ({actual_a:.4f}) differs from candidate table "
                f"({candidate.energy_a:.4f})"
            )
        if abs(actual_bpi - candidate.energy_bpi) > 0.02:
            raise ValueError(
                f"candidate J={candidate.j}, v_bPi={candidate.v_bpi}: energy in "
                f"{raw_bpi_file} ({actual_bpi:.4f}) differs from candidate table "
                f"({candidate.energy_bpi:.4f})"
            )

    output_paths = [
        output_directory
        / (
            f"candidate_{index:03d}_J{candidate.j}_"
            f"vA{candidate.v_a}_vbPi{candidate.v_bpi}.png"
        )
        for index, candidate in enumerate(candidates, start=1)
    ]
    combined_path = output_directory / "SOC-candidates-combined.png"
    output_paths.append(combined_path)
    existing = [path for path in output_paths if path.exists()]
    if existing and not force:
        raise ValueError(
            "plots already exist; use --force to replace them: "
            + ", ".join(str(path) for path in existing[:5])
        )

    output_directory.mkdir(parents=True, exist_ok=True)
    for candidate, output_path in zip(candidates, output_paths):
        plot_candidate(
            candidate,
            states_a[(candidate.v_a, candidate.j)],
            states_bpi[(candidate.v_bpi, candidate.j)],
            pec_a,
            pec_bpi,
            output_path,
            wavefunction_scale,
        )
    plot_all_candidates(
        candidates,
        states_a,
        states_bpi,
        pec_a,
        pec_bpi,
        combined_path,
        wavefunction_scale,
    )
    return len(candidates)


def read_level_energy(data_file: Path) -> tuple[float, int, int]:
    """Read the selected state energy from its companion LEVEL wavefunction file."""
    state = STATE_DATA_FILE.match(data_file.stem)
    if state is None:
        raise ValueError(
            "cannot infer v and J from the DAT filename; provide --energy"
        )

    vibrational_level = int(state.group("v"))
    rotational_level = int(state.group("j"))
    raw_output = data_file.with_name(f"{state.group('input_stem')}-wf.out")
    if not raw_output.is_file():
        raise ValueError(
            f"companion LEVEL output not found: {raw_output}; provide --energy"
        )

    with raw_output.open(encoding="utf-8", errors="replace") as output_file:
        for line in output_file:
            header = LEVEL_ENERGY.search(line)
            if header is None:
                continue
            if (
                int(header.group(1)) == vibrational_level
                and int(header.group(2)) == rotational_level
            ):
                energy = float(header.group(3).replace("D", "E").replace("d", "e"))
                return energy, vibrational_level, rotational_level

    raise ValueError(
        f"{raw_output}: no energy found for v={vibrational_level}, "
        f"J={rotational_level}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Plot one wavefunction or generate SOC candidate overlay plots."
        )
    )
    parser.add_argument(
        "data_file",
        type=Path,
        nargs="?",
        help="single-state input R, psi DAT file",
    )
    parser.add_argument(
        "--candidates",
        type=Path,
        help="SOC candidate table; generates one plot per row and a combined plot",
    )
    parser.add_argument(
        "--pec",
        type=Path,
        help="optional two-column R, V(R) potential energy curve",
    )
    parser.add_argument("--raw-a", type=Path, help="raw A-state LEVEL wavefunction file")
    parser.add_argument(
        "--raw-bpi", type=Path, help="raw bPi-state LEVEL wavefunction file"
    )
    parser.add_argument("--pec-a", type=Path, help="A-state two-column PEC file")
    parser.add_argument(
        "--pec-bpi-input",
        type=Path,
        help="bPi LEVEL input file containing its potential table",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="candidate plot directory (default: plots beside the candidate table)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="overwrite candidate plots that already exist",
    )
    parser.add_argument(
        "--energy",
        type=float,
        help="state energy in cm^-1 (default: read from companion *-wf.out)",
    )
    parser.add_argument(
        "--wf-scale",
        type=positive_float,
        default=200.0,
        metavar="CM-1",
        help=(
            "visual scale in cm^-1 per wavefunction unit when using --pec "
            "(default: 200)"
        ),
    )
    parser.add_argument(
        "--save-plot",
        type=Path,
        help="save the plot to this image path instead of opening a window",
    )
    args = parser.parse_args()

    batch_only_options = (
        args.raw_a,
        args.raw_bpi,
        args.pec_a,
        args.pec_bpi_input,
        args.output_dir,
        args.force,
    )
    if args.candidates is not None:
        if args.data_file is not None:
            parser.error("do not provide a positional DAT file with --candidates")
        if args.pec is not None or args.energy is not None or args.save_plot is not None:
            parser.error(
                "--pec, --energy, and --save-plot are for single-state plots"
            )
        candidate_file = args.candidates.resolve()
        base_directory = candidate_file.parent
        raw_a_file = (
            args.raw_a.resolve()
            if args.raw_a is not None
            else base_directory / "LiK-A-wf.out"
        )
        raw_bpi_file = (
            args.raw_bpi.resolve()
            if args.raw_bpi is not None
            else base_directory / "LiK-btPi-wf.out"
        )
        pec_a_file = (
            args.pec_a.resolve()
            if args.pec_a is not None
            else base_directory / "LiK-A-PEC.dat"
        )
        pec_bpi_input = (
            args.pec_bpi_input.resolve()
            if args.pec_bpi_input is not None
            else base_directory / "LiK-btPi.inp"
        )
        output_directory = (
            args.output_dir.resolve()
            if args.output_dir is not None
            else base_directory / "plots"
        )
        try:
            candidate_count = generate_candidate_plots(
                candidate_file,
                raw_a_file,
                raw_bpi_file,
                pec_a_file,
                pec_bpi_input,
                output_directory,
                args.wf_scale,
                args.force,
            )
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        print(
            f"Wrote {candidate_count} individual candidate plots and one "
            f"combined plot to {output_directory}"
        )
        return

    if args.data_file is None:
        parser.error("provide a DAT file or use --candidates")
    if any(option is not None for option in batch_only_options[:-1]) or args.force:
        parser.error("batch options require --candidates")

    data_file = args.data_file.resolve()
    if not data_file.is_file():
        parser.error(f"data file not found: {data_file}")
    pec_file = args.pec.resolve() if args.pec is not None else None
    if pec_file is not None and not pec_file.is_file():
        parser.error(f"PEC file not found: {pec_file}")
    if args.energy is not None and not math.isfinite(args.energy):
        parser.error("--energy must be finite")
    if args.energy is not None and pec_file is None:
        parser.error("--energy requires --pec")
    input_paths = {data_file}
    if pec_file is not None:
        input_paths.add(pec_file)
    if args.save_plot is not None and args.save_plot.resolve() in input_paths:
        parser.error("plot output must not overwrite an input data file")

    try:
        radii, amplitudes = read_wavefunction(data_file)
        if pec_file is not None:
            pec_radii, pec_energies = read_pec(pec_file)
            if args.energy is None:
                energy, vibrational_level, rotational_level = read_level_energy(
                    data_file
                )
            else:
                energy = args.energy
                state = STATE_DATA_FILE.match(data_file.stem)
                vibrational_level = int(state.group("v")) if state else None
                rotational_level = int(state.group("j")) if state else None
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    figure, wavefunction_axis = plt.subplots()
    wavefunction_axis.set_xlabel(r"Internuclear distance $R$ ($\mathrm{\AA}$)")
    wavefunction_axis.grid(True, alpha=0.3)

    if pec_file is not None:
        scaled_amplitudes = [
            energy + args.wf_scale * amplitude for amplitude in amplitudes
        ]
        wavefunction_line, = wavefunction_axis.plot(
            radii,
            scaled_amplitudes,
            color="tab:blue",
            linewidth=1.2,
            label=r"Scaled $\psi(R)$",
        )
        pec_line, = wavefunction_axis.plot(
            pec_radii,
            pec_energies,
            color="tab:orange",
            linewidth=1.2,
            label=pec_file.stem,
        )
        energy_line = wavefunction_axis.axhline(
            energy,
            color="0.35",
            linewidth=0.9,
            linestyle="--",
            label=f"LEVEL E = {energy:.4f} cm$^{{-1}}$",
        )
        wavefunction_axis.set_ylabel(r"Energy / shifted $\psi$ (cm$^{-1}$)")
        wavefunction_axis.legend(
            (pec_line, wavefunction_line, energy_line),
            (
                pec_file.stem,
                (
                    rf"Scaled $\psi(R)$, $v={vibrational_level}$, "
                    rf"$J={rotational_level}$"
                    if vibrational_level is not None
                    else r"Scaled $\psi(R)$"
                ),
                f"LEVEL E = {energy:.4f} cm$^{{-1}}$",
            ),
            loc="best",
        )
        title = f"{data_file.stem} on {pec_file.stem}"
    else:
        wavefunction_line, = wavefunction_axis.plot(
            radii,
            amplitudes,
            color="tab:blue",
            linewidth=1.2,
            label=r"$\psi(R)$",
        )
        wavefunction_axis.axhline(
            0, color="0.4", linewidth=0.8, linestyle="--"
        )
        wavefunction_axis.set_ylabel(r"Radial wavefunction $\psi(R)$")
        title = data_file.stem

    wavefunction_axis.set_title(title)
    figure.tight_layout()
    print(f"Loaded {len(radii)} wavefunction points from {data_file}")
    if pec_file is not None:
        print(f"Loaded {len(pec_radii)} PEC points from {pec_file}")

    if args.save_plot is not None:
        try:
            figure.savefig(args.save_plot, dpi=300)
        except OSError as exc:
            parser.error(f"could not save plot to {args.save_plot}: {exc}")
        print(f"Saved plot to {args.save_plot}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
