# Reproducing the finite checks

Run the commands below from `certificate/` unless another directory is specified. The [addendum](addendum.pdf) builds on the [base paper](proof.pdf). A single command from the repository root, `python -B check.py`, checks the manifest and runs both of the standard-library programs below. The code checks the finite numerical inequalities used in that argument.

To detect missing or changed files after extraction, run `python -I verify_integrity.py` from the top-level directory. This checks the included SHA-256 manifest.

## 1. Check the supplied witness data

Python 3.10 or later suffices. The reference runs used Python 3.12.10. Keep assertions enabled.

```sh
python -B verify.py
python -B tables.py
```

The first command does the following.

1. Recomputes the integer Chebyshev coefficient lists and compares them with all 11 input files.
2. Checks the 110 magnetization blocks, including dimensions and orbit counts. For each of four twists, reads the batch rows in order. It requires contiguous coverage of the representatives, the correct total number of physical columns including spin reversal, and properly sized integer fields.
3. Encloses the 44 shifted traces and checks the three polynomial support inequalities and four moment bounds.
4. Checks each shorter length, the initial radius bracket, two cases for the ground weight, every endpoint and all finite intervals. It checks the starting inequalities for the induction to infinitely many lengths.
5. Repeats the appropriate steps with the new energy and variance bounds, the eight vertices for the excess Gibbs weights and the extra intermediate temperature.
6. Checks the two endpoint interpolations, the pressure bound at 2625/64 and 26 additional inequalities for arbitrary closing rotations at lengths 150 through 175. The extension to every rotation uses the analytic argument in Section 8.
7. Recomputes the initial 37/100 pressures using the 112-, 192- and 328-site trials. Carries out all 29 fractional steps, seven finite intervals and the induction inputs at 9400.

The base markers are `PASS: finite inequalities for the 1/3 bound.`, `PASS: finite inequalities for the 7/20 bound.` and `PASS: additional inequalities for all closing-bond rotations from L=150.`. A failing assertion stops the program. The default run also prints two PASS messages for 37/100. Use `--basic-only` to check 1/3 separately or `--base-only` for the original through 7/20.

The second command recreates the numerical tables printed in the paper, checks their agreement with `paper/data.tex`, and proves containment of each thermal interval in the displayed interval of radius 10⁻⁷. It then rechecks the inequalities with those wider input intervals. The polynomial and pressure parameters are fixed proposed witnesses. Each required inequality must be derived from its inputs and pass a comparison.

These commands assume that the recorded column sums, positive-vector run and trial bounds were computed correctly. The next sections reconstruct those inputs.

## 2. Rebuild the thermal inputs

The integer generator supports a portable C++17 implementation and a CUDA implementation. Both use the same recurrence. A CPU-only computation is possible and can be slow at the two longest lengths. The reference run used Clang for the CPU and NVIDIA CUDA for the larger blocks. The build needs signed right shift with floor semantics. The generator checks this convention.

### Linux or a compatible shell

```sh
c++ -O3 -std=c++17 floor.cpp -o floorcheck
c++ -O3 -std=c++17 -DCOLS=4 -x c++ trace.cu -o scalar
./floorcheck
```

For a CPU run use

```sh
python -B generate.py --cpu ./scalar --raw fresh
```

For a CUDA run choose the architecture appropriate to the GPU. The reference device used `sm_89`.

```sh
nvcc -O3 -std=c++17 -arch=sm_89 -DCOLS=16 trace.cu -o gpu16
python -B generate.py --cpu ./scalar --gpu ./gpu16 --raw fresh
```

### Windows PowerShell

Use a developer shell with a working C++ standard library and the CUDA toolkit if applicable. The following build uses Clang for the portable path and the CUDA toolchain for the optional GPU path.

```powershell
clang++ -O3 -std=c++17 floor.cpp -o floorcheck.exe
clang++ -O3 -std=c++17 -DCOLS=4 -x c++ trace.cu -o scalar.exe
.\floorcheck.exe
nvcc -O3 -std=c++17 -arch=sm_89 -DCOLS=16 trace.cu -o gpu16.exe
python -B generate.py --cpu scalar.exe --gpu gpu16.exe --raw fresh
```

For a CPU-only run omit the CUDA compile and the `--gpu` option. On Windows append `.exe` to the executable names in the remaining examples.

### Output and restart behavior

Use an empty output directory to recompute everything. The generator defaults to `fresh/` and refuses to write into the supplied `raw/`. Reusing a partially populated output directory resumes at its last complete batch. If a power failure leaves an incomplete text row, review that file before resuming. The input files are compared against the generated coefficients. To run a limited range first, add for example `--min 4 --max 9`. Each length, nonnegative magnetization and twist has its own file.

Each row stores 10 space-separated integers in the order

```text
length magnetization twist dimension orbit_count first_index batch_size mass high low
```

The twist index runs over the identity, half-turn, third-turn and quarter-turn in that order. The integer batch sum equals `high * 2**64 + low`. It is the orbit-weighted sum of twice the squared final vector norms in Appendix A. The sign-reversed magnetization is included in the mass whenever the magnetization is positive.

Check a newly generated directory and compare the complete integer subtotals with the supplied data.

```sh
python -B replay.py --other fresh
python -B verify.py --raw fresh --floors ./floorcheck
```

The first command compares per-sector integers, so different column batch sizes are fine. The second consumes the new files directly and runs the full-word comparison-vector check again. To compare a partial run, add the same `--min` and `--max` options to the first command.

A smaller diagnostic is available when a full second run would be expensive.

```sh
python -B replay.py --sample ./scalar --where middle
```

It re-evaluates a middle batch in each of the 440 sectors and compares exact integers. Add `first last` after `middle` to test more batches. This diagnostic does not regenerate every column.

## 3. Reconstruct the ground and momentum trials

The input matrices contain signed integers in units of 2⁻²⁸. Their entries specify exact trial vectors. No optimization software is required. The interval calculation uses real balls in FLINT via python-flint.

```sh
python -m pip install python-flint==0.9.0
python -B verify.py --trials --floors ./floorcheck --raw fresh
```

This runs the long trial contractions before checking the pressure estimates, including the variance calculation. To combine reconstructed trials with the supplied thermal totals, omit `--raw fresh`. The default precision is 144 bits. A trial check may take tens of minutes or longer and uses substantially more memory than the rational step. The implementation works one charge sector at a time. It prints progress. Do not run many copies at once on a low-memory machine.

The primary trial files are listed below.

| File | Content | Where checked |
| --- | --- | --- |
| `tensors70.json` | Ground tensor of dimension 70 and a separate pair of dimension 26 | `trials.py`, `batch_trials.py` |
| `rings.json` | 185 ground bounds and 1,826 momentum bounds at lengths 8 through 192 | `verify.variational` |
| `magnon328.json` | 20 shifted energy upper bounds | `trials.check_magnons` |
| `tensors30.json` | Dimension-30 trial pair for the variance step | `variance.py` |
| `moments112.json` | Each row gives an upper mean, lower mean and upper variance, in units of 10⁻⁹ | `refinement.check_variance` |

The ground entry for each length in `rings.json` is a lower bound on the magnitude of the negative unshifted trial energy per bond, in units of 10⁻¹². Its second entry is a list of upper shifted energies in units of 10⁻⁹. The dimension-70 test at length 112 compares its energy with a negative threshold stored in `initial.py`. It is not inferred from the dimension-26 data.

## 4. Optional diagnostics

The tests below are supplemental. The first three require NumPy. The third and all following tests use python-flint.

```sh
python -B dense.py
python -B check_small.py tensors70.json rings.json
python -B diagnose_variance.py
python -B ../diagnostics/pressure_from_tex.py
python -B ../diagnostics/thermal_from_bessel.py
python -B ../diagnostics/finite_from_tex.py
python -B ../diagnostics/threefold.py
```

The dense test diagonalizes the physical magnetization matrices at lengths 4 through 8. The second test directly constructs the wave functions on all spin words at lengths 8 through 12. The third applies the Hamiltonian to small trial states and compares the squared residual to the interval contraction. These small-ring diagnostics use floating-point operations. They do not decide the theorem.

The fourth script is a separately written numerical check of the long-length part using 2,304-bit Arb balls, direct logarithms, square roots and fractional powers. It reads the pressure and trial tables in the manuscript. It assumes the initial bounds and trial inequalities, including the separate upper bound on the length-48 partition function. It imports no code from the rational checker.

The fifth script checks the integer trace enclosures using Bessel functions. The sixth uses a direct Hermite system for the signed moment estimates, reconstructs the short-length tests and checks the length-48 input bound.

The seventh script re-evaluates the 37/100 pressure sequence and interval tests with 3072-bit Arb, using the base tables, the recorded trial energies and the excess caps as inputs. See the addendum for the multiplicity and interpolation lemmas.

Two further diagnostics independently implement the small-length integer recurrence and a larger-length momentum decomposition. The latter uses NumPy and SciPy and is a floating-point cross-check only. The [review record](diagnostics/README.md) describes how to interpret each result.

```sh
python -B ../diagnostics/unbounded_columns.py
python -B ../diagnostics/low_spectrum.py
```

## 5. Read or rebuild the two manuscripts

The source is under `paper/`. Run `tectonic proof.tex` and `tectonic addendum.tex` there, or use a LaTeX installation with the listed packages and run the engine twice to resolve the references. The small range diagram is already supplied as a vector PDF. The numerical data are self-contained. Verification makes no network requests.


## What remains outside the check

The files are intended for expert review. The program does not formalize the threefold multiplicity argument, the representation theory, transfer-operator construction, variational arguments or the analytic tail induction. As in any such computation the compiler, hardware, Python interpreter, arithmetic libraries and implementations must work as specified. The exact comparison values in the two base pressure tables are upper bounds to prove. The inequalities in the proof and their verification are the mathematical content.
