# LEVEL calculations and visualization

Run commands from this folder. Scripts that run LEVEL need `level8.0.exe` here.
Replace the example input names and quantum numbers with yours.

## Requirements

- Python with Tkinter, plus `matplotlib`: install Python packages with
  `python -m pip install -r requirements.txt`.
- `level8.0.exe` is needed for scripts that run LEVEL and is included here.
- MiKTeX with `pdflatex` is only needed to compile the LaTeX progress note in
  `docs/`. No Python LaTeX package is used.

## 1. Calculate energy levels or FCF

```powershell
python run_fcf.py -energy LiK-A.inp
python run_fcf.py -fcf LiK-A.inp
```

Each command runs LEVEL and writes a table beside the input:

- `LiK-A_energy.out`: `v`, `J`, and energy `E` in cm⁻¹.
- `LiK-A_fcf.out`: `Branch`, `J"`, `v'`, `v"`, `E_lower`, `E2-E1`, and
  `FCF`. The primes label upper/lower vibrational levels; `E_lower` and
  `E2-E1` are in cm⁻¹, and FCF is dimensionless.

Run only the calculation you need.

## 2. Calculate wavefunctions

Set `LPRWF` negative in the LEVEL input (`-1` writes every radial mesh point),
then run:

```powershell
python calc_wavefunc.py LiK-A.inp --v 15 --J 39
```

This writes two files beside the input:

- `LiK-A-wf.out`: full LEVEL output containing wavefunctions for many states.
- `LiK-A-v15-J39-wf.dat`: selected state's internuclear distance `R` and
  wavefunction amplitude `ψ`.

Use `--force` to replace existing outputs.

## 3. Find near-degenerate states (optional)

After generating energy tables for both states, run:

```powershell
python detect_SOC.py
```

By default, this compares `LiK-A_energy.out` and `LiK-btPi_energy.out` for
common `J` values from 19 to 50, keeping pairs within 20 cm⁻¹. It writes
`LiK-SOC-candidates.out`, with `J`, each state's `v` and energy, and the
absolute energy difference `DeltaE`.
This is an energy-nearness screen, not an SOC coupling calculation.

## 4. Plot wavefunctions and PECs

Plot one extracted state over a two-column PEC:

```powershell
python plot_wavefunc.py LiK-A-v15-J39-wf.dat --pec LiK-A-PEC.dat
```

The script reads the state's energy from the companion `LiK-A-wf.out`. Add
`--save-plot plots/A-v15-J39.png` to save instead of opening a window. Without
`--pec`, it plots `ψ(R)` by itself.

For candidate tables, generate one overlay per row plus a combined overview:

```powershell
python plot_wavefunc.py --candidates LiK-SOC-candidates.out --force
```

This uses the default A and bΠ files beside the candidate table and writes the
plots into `plots/`. The wavefunctions are shifted as `E + scale × ψ`; the
scale is visual only, not a physical quantity.

To inspect PEC data on its own, run `python plot_pec.py LiK-A-PEC.dat`.

## 5. Browse states in the GUI

```powershell
python wavefunction_viewer.py
```

Choose a PEC, a wavefunction file (`*-wf.out` for multiple states or
`*-vN-JM-wf.dat` for one state), and an energy table. Add or remove `v`, `J`
rows to update the plot. **Save plot...** exports a PNG or PDF.

![GUI preview](plots/GUI.svg)
