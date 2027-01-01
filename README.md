# Spin-one Haldane gap greater than 0.37

**Big O Speedrun claim.** For the periodic antiferromagnetic spin-1 Heisenberg chain at unit exchange, the proposed uniform lower bound is **$\gamma_L > 37/100 = 0.37$ for every even $L\ge2304$**. This is the original comparison domain of the [spin-one Haldane gap race](https://bigospeedrun.com/other/haldane-gap).

**Requested level of evidence is Claimed.** This is an unreviewed computer-assisted proof proposal. No independent human verification, Lean verification or leaderboard acceptance is claimed. OpenAI Codex was used for research, derivations, programming, testing and writing.

[0.37 addendum](addendum.pdf) · [Base proof](proof.pdf) · [Reproduce the computations](REPRODUCE.md) · [Diagnostics](diagnostics/README.md)

## Exact problem and scope

The local Hilbert space is $\mathbb C^3$, with the standard spin-one generators normalized by $\sum_\alpha (S^\alpha)^2=2I$. The ordinary ring has no field or anisotropy. Its Hamiltonian and gap are

$$
H_L=\sum_{j=0}^{L-1}\mathbf{S}_j\cdot\mathbf{S}_{(j+1)\bmod L},
\qquad J=1,\qquad
\gamma_L=E_1(L)-E_0(L).
$$

Energies are ordered with multiplicities. Each claim includes a unique ground state. At length two the periodic sum counts the bond twice.

| Boundary condition | Lengths | Proposed strict lower bound | Argument |
| --- | --- | ---: | --- |
| Ordinary periodic, race domain | Even $L\ge2304$ | **0.37** | [Addendum, Theorem 1](addendum.pdf) |
| Ordinary periodic | All even $L\ge2$ | 0.37 | Same theorem |
| Ordinary periodic | All integers $L\ge2$ | 0.35 | [Base, Theorem 1](proof.pdf) |
| Any proper rotation on the closing bond | All integers $L\ge2304$ | 0.37 | Addendum, Theorem 1 |
| Any proper rotation on the closing bond | All integers $L\ge150$ | 0.35 | Base, Theorem 2 |

The race entry concerns the first row only. For a rotation $g\in\mathrm{SO}(3)$ the last interaction becomes $\mathbf S_{L-1}\cdot(g\mathbf S_0)$. The finite-length bounds give corresponding non-strict lower bounds on the liminf. They do not identify the exact thermodynamic gap.

## Reproduce the finite checks

From a clean checkout, run this one command with Python 3.10 or newer and the standard library. It works offline, with no GPU and no package installation.

```sh
python -B check.py
```

Success requires exit code zero. The last check prints `PASS: saved evidence and finite tests for gamma_L > 37/100.` The command verifies the file manifest, aggregates the saved integer batches, tests the base and extended inequalities, then replays them with the wider trace enclosures printed in the paper.

**Scope of a passing run.** This quick path trusts the stored integer column sums, comparison-vector results and finite-ring trial enclosures. The [full reproduction guide](REPRODUCE.md) explains how to regenerate those inputs with C++17 and python-flint. CUDA is optional. The analytic steps, including the multiplicity argument and infinite induction, require mathematical review.

## What changes the bound

1. The [base manuscript](paper/proof.tex) uses 44 thermal traces on rings of 4 to 14 sites, finite variational estimates at distinct momenta, and three variance constraints at 112 sites. These yield spatial estimates that apply across a range of temperatures.
2. On an ordinary even ring, the first excited energy occurs at least three times. The [addendum](paper/addendum.tex) gives the argument and uses it to distribute the remaining excited weight. This step is restricted to unrotated even rings.
3. We compute pressure bounds at inverse temperatures $25$, $175/4$ and $175/2$ using lengths 112, 192 and 328. We then use 29 factors of $9/8$ and upward rounding. Two intervals cover lengths 2304 through 9400. A length-doubling induction starts at 9400. The rotation result uses absolute spatial remainders.

| Review target | Code and data |
| --- | --- |
| Main entry point and submitted bound | [verify.py](certificate/verify.py) and [even_gap.py](certificate/even_gap.py) |
| Integer traces and enclosures | [raw batches](certificate/raw/), [trace.cu](certificate/trace.cu), [thermal_check.py](certificate/thermal_check.py) |
| Variational constraints | [trials.py](certificate/trials.py), [batch_trials.py](certificate/batch_trials.py), [variance.py](certificate/variance.py) |
| Original pressure and interpolation tests | [ladder.py](certificate/ladder.py), [refinement.py](certificate/refinement.py), [rotations.py](certificate/rotations.py) |
| Internal cross-checks | [3,072-bit Arb calculation](diagnostics/threefold.py), [results](diagnostics/threefold.log), [six rejection tests](diagnostics/negative-controls.log) |

The initial full trace calculation covered all 440 length, magnetization and twist combinations. A second CPU run reproduced all sector totals at lengths 4 through 12. At lengths 13 and 14 the CPU replay sampled one batch per sector. The large-ring pressure calculation uses analytic inequalities, without diagonalizing the large rings.

## Relation to prior results

The [OpenAI periodic spin-one preprint](https://github.com/openai/math/tree/adc7f1241b42e322a6451854ab7e4b4c146bf78a/preprints/The-periodic-spin-one-Haldane-gap-September-24-2026) supplies the spatial-transfer starting point. The [four-rotation refinement](https://github.com/amachino/haldane-gap-refinement/tree/15909bdc15e947795b6fba946008dd8530bb3477) and [Awasthi's 0.1543337 certificate](https://github.com/priyam-awasthi/haldane-gap-01543337/tree/dc681fd1bd01a0c51fee8a2404c35871949365a4) are earlier steps.

**Priority correction.** An earlier draft missed [Maximilian Lutz's public PR 200](https://github.com/LionSR/CertifiedGaps/pull/200), posted on 31 December 2026 before this work. It already reported 0.35 on all ordinary rings, more than 0.3502176 on even rings from length 8200, and 0.35 under arbitrary rotations from length 328. The earlier periodic record claim for 0.35 is withdrawn.

The 0.37 addendum uses the triplet argument in [the spin-two project](https://github.com/yuand17/Computer-Assisted-Proof-of-Spin-2-Haldane-Conjecture/blob/060ed850fb1cf0687dbc50a6eb8571140ea6b46d/paper/spin2-en.tex), [the general-spin note](https://github.com/lm1909/CertifiedGaps/blob/08935cd3bd39d3cc4d74002d900c43e3477cee7e/supplementary/general-spin/general-spin-gap.tex), and [Section 6 of Lutz's method](https://github.com/lm1909/CertifiedGaps/blob/08935cd3bd39d3cc4d74002d900c43e3477cee7e/code/models/spin1_all_lengths/METHOD.md). The base manuscript and data remain available for review separately. No absolute priority is asserted.

## Independent review

The [review record](diagnostics/README.md) distinguishes exact arithmetic from floating-point diagnostics. Please identify the commit, the relevant equation or file and any reproduction steps when reporting a discrepancy. The complete package can be checked locally without sending results anywhere.
