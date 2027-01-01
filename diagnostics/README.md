# Review record

The latest 37/100 calculation is described in the [addendum](../addendum.pdf). The underlying thermal and trial data are unchanged.

The supplied checks separate the numerical claims from the analytic argument. These are internal replications performed during the same research session. No external expert review or formal verification is claimed.

The 44 trace evaluations cover 547,776 representative columns in 35,216 batches, with a total multiplicity of 28,697,652 across lengths and twists. For lengths 4 through 8 the separate unbounded-integer implementation matched all 520 batches. For lengths 9 through 14 the largest absolute discrepancy between the low-energy diagnostic and the full-column estimates was approximately 4.09 × 10⁻¹² across 24 traces. This last observation is a numerical comparison, not an error bound.

## How to interpret the files

| Material | Role |
| --- | --- |
| `certificate/raw/` | Original signed-integer recurrence output grouped by length, magnetization and boundary rotation. Each subtotal is stored as two unsigned words. |
| `certificate/floors.log` | Comparison-vector run for all nonnegative magnetization blocks. The final inequalities are checked on every word in the generator. |
| `quick.log` | Rational check of the supplied inputs, including the base pressure sequences, 29 fractional steps, the finite covers and the induction starts. |
| `tables.log` | Comparison with the manuscript tables and all downstream inequalities on the wider decimal intervals. |
| `replay_floors.log` | New run from the included C++ sources. |
| `cpu-comparison.log` | Complete independently rerun CPU subtotals on lengths 4 through 12 compared by sector. |
| `batch-samples.log` | One CPU sample from every combination of length, magnetization and twist. This includes combinations that were small enough for the original generator to use the CPU as well. |
| `trials192.log` | Repeat of the dimension-70 and dimension-26 trial checks at 192-bit working precision. The final acceptance checks the stored inequalities. |
| `variance-original.log`, `variance-replay.log` | Original dimension-30 second moments at 144 bits and repeat at 160 bits for the additional 7/20 argument. |
| `dense.log` | Small physical Hamiltonians from direct construction and floating-point diagonalization. |
| `unbounded-columns.log` | Independently written, arbitrary-precision Python replay of all integer batches for lengths 4 through 8. |
| `low-spectrum.log` | Partial low-energy numerical sums for lengths 9 through 14, using a distributed twist and momentum blocks, compared to the full-column integer calculation. |
| `mps_small.log` | Direct wave functions on every spin word for lengths 8 through 12. Energy differences are measured against outward rounding of the recorded upper endpoints. |
| `variance-small.log` | Direct applications of the physical Hamiltonian on small rings with truncated trial tensors. Tests the independent implementation of the second energy moment. |
| `variance-full-tensor.log` | The same comparison on all 6,561 physical words of the 8-site ring, using the full dimension-30 tensor. The three variance discrepancies were below 5 × 10⁻¹⁶. |
| `tensor-search.log` | Optional approximate reconstruction of the trial tensors from the floating-point checkpoints. The exact integer tensors alone enter the proof. |

The alternative computations below use the same mathematical reasoning and inputs but no imports from `certificate/`. They are useful for checking signs, normalizations, table transcription and exponentiation. They do not replace the thermal column evaluation or validation of the stored trial matrices.

### Integer and spectral diagnostics

```sh
python -B diagnostics/unbounded_columns.py
python -B diagnostics/low_spectrum.py
```

The first script uses only the standard library. It enumerates spin tuples in lexicographic order and constructs the orbits as explicit sets. It uses ordinary integer sparse matrices, with a doubled real vector for the two nonreal twists. It re-evaluates every small-ring batch using unbounded Python integers and the supplied polynomial coefficients.

The second script uses NumPy and SciPy. A diagonal spin rotation moves a boundary twist of angle θ into a uniform phase of θ/n or its negative on every bond. Translation projections then give much smaller Hamiltonian blocks. For each momentum and each magnetization between zero and three, the script includes the eight lowest approximate energies or the complete spectrum for a small block. Spin reflection and conjugation account for the opposite magnetization. This calculation is a diagnostic for the larger thermal traces. No rigorous estimate of the omitted states or eigensolver errors is assumed in it. The proof uses the complete column sums.

### Thermal check via modified Bessel functions

```sh
python -B diagnostics/thermal_from_bessel.py
```

This computation independently aggregates the batch files and checks a bound for the error of the Chebyshev coefficients with the unconditioned Fourier expansion of exp(t cos θ). Its coefficients are modified Bessel functions. It uses Arb instead of the integer random-walk coefficient generator. The file `thermal-bessel.log` records the results.

### Finite lengths via the printed numbers

```sh
python -B diagnostics/finite_from_tex.py
```

This script solves the four-by-four character system and directly constructs the Hermite interpolants by imposing value and derivative conditions in Arb. It checks the three polynomial rays, four moment caps, the upper bound 1.030959 at length 48, and the short-ring inequalities. It uses 120 iterations on the four smallest computational rings. The main checker uses 110. See `finite-tex.log`.

### Pressure bounds via the printed numbers

```sh
python -B diagnostics/pressure_from_tex.py
```

The script extracts both pressure tables and the four trial columns from the LaTeX manuscript. It uses direct logarithms and fractional powers at 2,304-bit working precision. It independently checks the two endpoints, the variance argument, the intermediate inverse temperature, the intervals, and the numerical hypotheses of the tail lemma. It takes the initial support and variational bounds as premises. See `pressure-tex.log`.

### Negative controls

Run `python -B ../diagnostics/negative_controls.py` from the certificate directory. This regression test expects rejection of an enlarged thermal uncertainty, a loss of trial information, two overly tight pressure caps, missing 192-site variational information and a 0.38 target. It changes only in-memory copies. See `negative-controls.log`.

### Cross-check for 37/100

Run `python -B diagnostics/threefold.py` from the root. It imports the earlier Arb table reader and recomputes the additional pressure bounds, the seven intervals and the tail using separate formulas at 3072 bits. Its output is in [threefold.log](threefold.log). [finite-tex.log](finite-tex.log) includes the short even cases. These numerical tests assume the triplet and spatial arguments in the manuscripts.

## Limits

The primary trace table was generated with the portable integer and CUDA paths described in the paper, with batches of four and sixteen columns respectively. Sampling a middle batch at every magnetization and twist is not a second complete run for lengths 13 and 14. Rebuilding the entire table from zero is possible using the documented commands. A successful result still calls for review of the underlying mathematics and implementation.


## Revision 2

The raw thermal, trial and variance inputs and their original diagnostics have been retained. The pressure diagnostics now include a separate 2,304-bit calculation of the all-rotation extension. The quick and printed-table checks now include the new rational tests. The earlier benchmark comparison is withdrawn in light of [CertifiedGaps PR 200](https://github.com/LionSR/CertifiedGaps/pull/200). Its all-rotation statement starts at 328. The proposed extension starts at 150. Neither submission is described here as an established world record.
