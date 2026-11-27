"""Interactive viewer for LEVEL wavefunctions, energies, and PEC data."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import re
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import matplotlib

matplotlib.use("TkAgg")

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from plot_wavefunc import (
    LEVEL_WAVEFUNCTION,
    STATE_DATA_FILE,
    WAVEFUNCTION_PAIR,
    read_pec,
    read_wavefunction,
)


@dataclass(frozen=True)
class RawWavefunctionBlock:
    offset: int
    energy: float
    point_count: int


@dataclass
class StateSelector:
    frame: ttk.Frame
    v_var: tk.StringVar
    j_var: tk.StringVar
    v_box: ttk.Combobox
    j_box: ttk.Combobox


def _float(value: str) -> float:
    return float(value.replace("D", "E").replace("d", "e"))


def read_energy_table(path: Path) -> dict[tuple[int, int], float]:
    """Read v, J, E rows from a LEVEL energy export."""
    energies = {}
    found_data = False

    with path.open(encoding="utf-8-sig", errors="replace") as energy_file:
        for line_number, line in enumerate(energy_file, start=1):
            fields = line.split()
            if not fields:
                continue
            if len(fields) >= 3 and fields[0].lower() == "v":
                continue
            if len(fields) < 3:
                if found_data:
                    raise ValueError(
                        f"{path}:{line_number}: expected v, J, and energy columns"
                    )
                continue
            try:
                key = (int(fields[0]), int(fields[1]))
                energy = _float(fields[2])
            except ValueError as exc:
                if not found_data:
                    continue
                raise ValueError(
                    f"{path}:{line_number}: invalid energy row"
                ) from exc
            if not math.isfinite(energy):
                raise ValueError(f"{path}:{line_number}: energy must be finite")
            if key in energies:
                raise ValueError(f"{path}:{line_number}: duplicate v,J state {key}")
            energies[key] = energy
            found_data = True

    if not energies:
        raise ValueError(f"{path}: no energy rows found")
    return energies


def index_raw_wavefunctions(path: Path) -> dict[tuple[int, int], RawWavefunctionBlock]:
    """Index the byte offsets of state blocks without loading all samples."""
    index = {}
    with path.open("rb") as raw_file:
        while True:
            offset = raw_file.tell()
            line = raw_file.readline()
            if not line:
                break
            if not line.lstrip().startswith(b"Level"):
                continue
            header = LEVEL_WAVEFUNCTION.search(line.decode("utf-8", errors="replace"))
            if header is None:
                continue
            key = (int(header.group(1)), int(header.group(2)))
            block = RawWavefunctionBlock(
                offset=offset,
                energy=_float(header.group(3)),
                point_count=int(header.group(4)),
            )
            if key in index:
                previous = index[key]
                if (
                    previous.energy != block.energy
                    or previous.point_count != block.point_count
                ):
                    raise ValueError(
                        f"{path}: conflicting wavefunction blocks for {key}"
                    )
                continue
            index[key] = block

    if not index:
        raise ValueError(f"{path}: no raw LEVEL wavefunction blocks found")
    return index


def read_raw_wavefunction(
    path: Path, block: RawWavefunctionBlock
) -> tuple[list[float], list[float]]:
    """Read one indexed block of R, psi samples from a LEVEL output."""
    radii = []
    amplitudes = []

    with path.open("rb") as raw_file:
        raw_file.seek(block.offset)
        raw_file.readline()
        while len(radii) < block.point_count:
            line = raw_file.readline()
            if not line:
                raise ValueError(f"{path}: unexpected end of wavefunction block")
            decoded = line.decode("utf-8", errors="replace")
            if "R(1-st)" in decoded:
                continue
            for radius, amplitude in WAVEFUNCTION_PAIR.findall(decoded):
                radii.append(_float(radius))
                amplitudes.append(_float(amplitude))
                if len(radii) > block.point_count:
                    raise ValueError(f"{path}: too many samples in wavefunction block")

    if len(radii) < 2:
        raise ValueError(f"{path}: wavefunction block has fewer than two samples")
    return radii, amplitudes


class WavefunctionViewer:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("LEVEL Wavefunction Viewer")
        self.root.geometry("1100x780")

        self.pec_path: Path | None = None
        self.pec_data: tuple[list[float], list[float]] | None = None
        self.energy_path: Path | None = None
        self.energies: dict[tuple[int, int], float] = {}
        self.wavefunction_path: Path | None = None
        self.wavefunction_keys: set[tuple[int, int]] = set()
        self.raw_index: dict[tuple[int, int], RawWavefunctionBlock] = {}
        self.wavefunction_cache: dict[
            tuple[int, int], tuple[list[float], list[float]]
        ] = {}
        self.single_state: tuple[int, int] | None = None
        self.selectors: list[StateSelector] = []

        self.path_vars = {
            "pec": tk.StringVar(),
            "wavefunction": tk.StringVar(),
            "energy": tk.StringVar(),
        }
        self.status_var = tk.StringVar(value="Load a PEC, wavefunction, and energy file.")
        self.scale_var = tk.DoubleVar(value=200.0)
        self.scale_label_var = tk.StringVar(value="200 cm⁻¹ per ψ unit")

        self._build_ui()
        self.add_selector()
        self._draw_plot()

    def _build_ui(self) -> None:
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(2, weight=1)

        inputs = ttk.LabelFrame(self.root, text="Input files", padding=8)
        inputs.grid(row=0, column=0, sticky="ew", padx=8, pady=(8, 4))
        inputs.columnconfigure(1, weight=1)

        rows = (
            ("pec", "PEC data (.dat)"),
            ("wavefunction", "Wavefunction (.out or .dat)"),
            ("energy", "Energy table (_energy.out)"),
        )
        for row_number, (kind, label) in enumerate(rows):
            ttk.Label(inputs, text=label).grid(
                row=row_number, column=0, sticky="w", padx=(0, 8), pady=2
            )
            ttk.Entry(
                inputs, textvariable=self.path_vars[kind], state="readonly"
            ).grid(row=row_number, column=1, sticky="ew", pady=2)
            ttk.Button(
                inputs,
                text="Browse...",
                command=lambda selected_kind=kind: self._browse(selected_kind),
            ).grid(row=row_number, column=2, padx=(8, 0), pady=2)

        selection_frame = ttk.LabelFrame(
            self.root, text="Displayed states", padding=8
        )
        selection_frame.grid(row=1, column=0, sticky="ew", padx=8, pady=4)
        selection_frame.columnconfigure(0, weight=1)
        self.selection_rows = ttk.Frame(selection_frame)
        self.selection_rows.grid(row=0, column=0, sticky="ew")
        controls = ttk.Frame(selection_frame)
        controls.grid(row=1, column=0, sticky="ew", pady=(6, 0))
        ttk.Button(controls, text="+ Add state", command=self.add_selector).pack(
            side="left"
        )
        ttk.Label(controls, text="Wavefunction display scale:").pack(
            side="left", padx=(16, 5)
        )
        ttk.Scale(
            controls,
            from_=20,
            to=600,
            variable=self.scale_var,
            command=self._scale_changed,
            length=220,
        ).pack(side="left")
        ttk.Label(controls, textvariable=self.scale_label_var, width=24).pack(
            side="left", padx=6
        )

        plot_frame = ttk.Frame(self.root)
        plot_frame.grid(row=2, column=0, sticky="nsew", padx=8, pady=4)
        plot_frame.rowconfigure(0, weight=1)
        plot_frame.columnconfigure(0, weight=1)
        self.figure = Figure(figsize=(9, 5.5), dpi=100)
        self.axis = self.figure.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.figure, master=plot_frame)
        self.canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")
        toolbar_frame = ttk.Frame(plot_frame)
        toolbar_frame.grid(row=1, column=0, sticky="ew")
        self.toolbar = NavigationToolbar2Tk(self.canvas, toolbar_frame)
        self.toolbar.update()

        footer = ttk.Frame(self.root, padding=(8, 4, 8, 8))
        footer.grid(row=3, column=0, sticky="ew")
        footer.columnconfigure(0, weight=1)
        ttk.Label(footer, textvariable=self.status_var).grid(
            row=0, column=0, sticky="w"
        )
        ttk.Button(footer, text="Save plot...", command=self._save_plot).grid(
            row=0, column=1, sticky="e"
        )

    def _browse(self, kind: str) -> None:
        if kind == "pec":
            filetypes = (
                ("PEC data", "*.dat *.txt"),
                ("All files", "*.*"),
            )
            title = "Choose PEC data"
        elif kind == "wavefunction":
            filetypes = (
                ("Wavefunction files", "*-wf.out *-wf.dat *.out *.dat"),
                ("All files", "*.*"),
            )
            title = "Choose LEVEL wavefunction file"
        else:
            filetypes = (
                ("Energy tables", "*_energy.out *.out"),
                ("All files", "*.*"),
            )
            title = "Choose LEVEL energy table"

        filename = filedialog.askopenfilename(
            title=title,
            initialdir=Path(__file__).resolve().parent,
            filetypes=filetypes,
        )
        if filename:
            self._load_file(kind, Path(filename))

    def _load_file(self, kind: str, path: Path) -> None:
        try:
            if kind == "pec":
                data = read_pec(path)
                self.pec_path = path
                self.pec_data = data
            elif kind == "energy":
                self.energies = read_energy_table(path)
                self.energy_path = path
            else:
                self._load_wavefunction(path)
            self.path_vars[kind].set(str(path))
            self._refresh_selectors()
            self._draw_plot()
        except (OSError, ValueError) as exc:
            self.status_var.set(f"Could not load {path.name}: {exc}")
            messagebox.showerror("Could not load file", str(exc), parent=self.root)

    def _load_wavefunction(self, path: Path) -> None:
        if path.suffix.lower() == ".dat":
            state = STATE_DATA_FILE.match(path.stem)
            if state is None:
                raise ValueError(
                    "single-state DAT filenames must include -vN-JM-wf, "
                    "for example LiK-A-v15-J39-wf.dat"
                )
            key = (int(state.group("v")), int(state.group("j")))
            radii, amplitudes = read_wavefunction(path)
            self.single_state = key
            self.wavefunction_cache = {key: (radii, amplitudes)}
            self.wavefunction_keys = {key}
            self.raw_index = {}
        else:
            self.status_var.set(f"Indexing LEVEL wavefunctions in {path.name}...")
            self.root.update_idletasks()
            index = index_raw_wavefunctions(path)
            self.single_state = None
            self.wavefunction_cache = {}
            self.wavefunction_keys = set(index)
            self.raw_index = index
        self.wavefunction_path = path

    def _available_states(self) -> list[tuple[int, int]]:
        if self.energy_path is None or self.wavefunction_path is None:
            return []
        return sorted(
            self.wavefunction_keys.intersection(self.energies),
            key=lambda state: (state[0], state[1]),
        )

    def _refresh_selectors(self) -> None:
        available = self._available_states()
        for selector in self.selectors:
            if not available:
                selector.v_box.configure(values=())
                selector.j_box.configure(values=())
                selector.v_var.set("")
                selector.j_var.set("")
                continue

            v_values = sorted({v_value for v_value, _ in available})
            try:
                v_value = int(selector.v_var.get())
            except ValueError:
                v_value = v_values[0]
            if v_value not in v_values:
                v_value = v_values[0]
            j_values = sorted(
                j_value for v_candidate, j_value in available if v_candidate == v_value
            )
            try:
                j_value = int(selector.j_var.get())
            except ValueError:
                j_value = j_values[0]
            if j_value not in j_values:
                j_value = j_values[0]

            selector.v_box.configure(values=tuple(map(str, v_values)))
            selector.j_box.configure(values=tuple(map(str, j_values)))
            selector.v_var.set(str(v_value))
            selector.j_var.set(str(j_value))

    def add_selector(self) -> None:
        available = self._available_states()
        selected = {
            (int(row.v_var.get()), int(row.j_var.get()))
            for row in self.selectors
            if row.v_var.get().isdigit() and row.j_var.get().isdigit()
        }
        next_state = next(
            (state for state in available if state not in selected),
            available[0] if available else None,
        )
        if available and all(state in selected for state in available):
            messagebox.showinfo(
                "No unused states",
                "All available states are already displayed.",
                parent=self.root,
            )
            return

        row_frame = ttk.Frame(self.selection_rows)
        row_frame.pack(fill="x", pady=2)
        ttk.Label(row_frame, text="v").pack(side="left")
        v_var = tk.StringVar(
            value=str(next_state[0]) if next_state is not None else ""
        )
        v_box = ttk.Combobox(row_frame, textvariable=v_var, state="readonly", width=7)
        v_box.pack(side="left", padx=(4, 12))
        ttk.Label(row_frame, text="J").pack(side="left")
        j_var = tk.StringVar(
            value=str(next_state[1]) if next_state is not None else ""
        )
        j_box = ttk.Combobox(row_frame, textvariable=j_var, state="readonly", width=7)
        j_box.pack(side="left", padx=(4, 12))
        selector = StateSelector(row_frame, v_var, j_var, v_box, j_box)
        self.selectors.append(selector)
        v_box.bind(
            "<<ComboboxSelected>>",
            lambda _event, row=selector: self._v_selected(row),
        )
        j_box.bind(
            "<<ComboboxSelected>>",
            lambda _event, row=selector: self._j_selected(row),
        )
        ttk.Button(
            row_frame,
            text="− Remove",
            command=lambda row=selector: self._remove_selector(row),
        ).pack(side="left")
        self._refresh_selectors()
        self._draw_plot()

    def _v_selected(self, selector: StateSelector) -> None:
        v_value = selector.v_var.get()
        j_values = [
            str(j_value)
            for v_candidate, j_value in self._available_states()
            if str(v_candidate) == v_value
        ]
        selector.j_box.configure(values=tuple(j_values))
        if selector.j_var.get() not in j_values and j_values:
            selector.j_var.set(j_values[0])
        self._draw_plot()

    def _j_selected(self, selector: StateSelector) -> None:
        j_value = selector.j_var.get()
        v_values = [
            str(v_candidate)
            for v_candidate, j_candidate in self._available_states()
            if str(j_candidate) == j_value
        ]
        selector.v_box.configure(values=tuple(v_values))
        if selector.v_var.get() not in v_values and v_values:
            selector.v_var.set(v_values[0])
        self._draw_plot()

    def _remove_selector(self, selector: StateSelector) -> None:
        selector.frame.destroy()
        self.selectors.remove(selector)
        self._draw_plot()

    def _scale_changed(self, value: str) -> None:
        scale = float(value)
        self.scale_label_var.set(f"{scale:.0f} cm⁻¹ per ψ unit")
        self._draw_plot()

    def _get_wavefunction(
        self, key: tuple[int, int]
    ) -> tuple[list[float], list[float], float | None]:
        if key in self.wavefunction_cache:
            radii, amplitudes = self.wavefunction_cache[key]
            block = self.raw_index.get(key)
            return radii, amplitudes, block.energy if block else None
        block = self.raw_index.get(key)
        if self.wavefunction_path is None or block is None:
            raise ValueError(f"wavefunction unavailable for v={key[0]}, J={key[1]}")
        radii, amplitudes = read_raw_wavefunction(self.wavefunction_path, block)
        self.wavefunction_cache[key] = (radii, amplitudes)
        return radii, amplitudes, block.energy

    def _draw_plot(self) -> None:
        self.axis.clear()
        self.axis.set_xlabel(r"Internuclear distance $R$ ($\mathrm{\AA}$)")
        self.axis.set_ylabel(r"Energy / shifted $\psi$ (cm$^{-1}$)")
        self.axis.grid(True, alpha=0.3)

        if self.pec_data is not None:
            self.axis.plot(
                self.pec_data[0],
                self.pec_data[1],
                color="tab:orange",
                linewidth=1.6,
                label="PEC",
            )

        plotted = 0
        errors = []
        if self.pec_data is not None and self.energy_path is not None:
            for selector in self.selectors:
                try:
                    key = (int(selector.v_var.get()), int(selector.j_var.get()))
                    energy = self.energies[key]
                    radii, amplitudes, raw_energy = self._get_wavefunction(key)
                    if raw_energy is not None and abs(raw_energy - energy) > 0.02:
                        raise ValueError(
                            f"energy mismatch for v={key[0]}, J={key[1]} "
                            f"between WF and energy files"
                        )
                except (KeyError, ValueError, OSError) as exc:
                    if selector.v_var.get() and selector.j_var.get():
                        errors.append(str(exc))
                    continue

                shifted = [
                    energy + self.scale_var.get() * amplitude
                    for amplitude in amplitudes
                ]
                self.axis.plot(
                    radii,
                    shifted,
                    linewidth=1.0,
                    label=f"v={key[0]}, J={key[1]}",
                )
                self.axis.axhline(energy, color="0.35", linewidth=0.5, alpha=0.25)
                plotted += 1

        if not self.pec_path or not self.wavefunction_path or not self.energy_path:
            self.axis.text(
                0.5,
                0.5,
                "Load a PEC, wavefunction, and energy file",
                transform=self.axis.transAxes,
                ha="center",
                va="center",
            )
        elif plotted == 0:
            self.axis.text(
                0.5,
                0.5,
                "Add a valid v,J state to display its wavefunction",
                transform=self.axis.transAxes,
                ha="center",
                va="center",
            )
        if plotted or self.pec_data is not None:
            self.axis.legend(loc="best")
        self.figure.tight_layout()
        self.canvas.draw_idle()

        if errors:
            self.status_var.set(errors[0])
        elif self._available_states():
            self.status_var.set(
                f"{len(self._available_states())} states available; "
                f"showing {plotted} wavefunction(s)."
            )
        else:
            self.status_var.set("Load matching PEC, wavefunction, and energy files.")

    def _save_plot(self) -> None:
        filename = filedialog.asksaveasfilename(
            title="Save plot",
            defaultextension=".png",
            filetypes=(("PNG image", "*.png"), ("PDF document", "*.pdf")),
        )
        if not filename:
            return
        try:
            self.figure.savefig(filename, dpi=300)
        except OSError as exc:
            messagebox.showerror("Could not save plot", str(exc), parent=self.root)
            return
        self.status_var.set(f"Saved plot to {filename}")


def main() -> None:
    root = tk.Tk()
    WavefunctionViewer(root)
    root.mainloop()


if __name__ == "__main__":
    main()
