# How the trial tensors were found

This folder is optional research material. Verification uses only the dyadic tensors in `certificate/`. Changing a search parameter cannot affect the verifier.

## Reconstructing the candidates

From this folder run the following command with NumPy and SciPy. The reference environment used NumPy 2.2.6 and SciPy 1.15.3.

```sh
python -B candidates.py
```

The three parameter files are floating-point checkpoints from the variational search. The program constructs the trial candidates and reports their maximum discrepancy from the saved integers, in units of 2⁻²⁸. Local runs reproduced the ground tensors exactly. The dimension-30 defect showed a maximum discrepancy of zero or one unit across runs. See `diagnostics/tensor-search.log`. Floating-point eigensolver choices can change the last few bits. All rigorous tests begin with the fixed integer data. The program never writes into the certificate directory.

## Choice of ground tensors

The search began with the spin multiplets and trial parametrization in the [OpenAI periodic-gap manuscript](https://github.com/openai/math/tree/adc7f1241b42e322a6451854ab7e4b4c146bf78a/preprints/The-periodic-spin-one-Haldane-gap-September-24-2026). Each virtual multiplet has twice-spin label ℓ and magnetic labels d from −ℓ to ℓ in steps of two. The numerical parametrization uses a diagonal change of basis inside these multiplets, with squared gauge factors proportional to

```text
2^(r-(ℓ-1)/2) / (r! (ℓ-r)!)    where r = (ℓ+d)/2.
```

In this gauge the transfer matrix is real symmetric. The parameters include one diagonal parameter per multiplet and a parameter per pair whose twice-spin labels differ by two. The files give the ordered labels and complete coefficient vectors. The corresponding tensor construction is `tensor` in `ansatz.py`.

I optimized the energy per bond in the large-ring approximation by L-BFGS, differentiating the dominant charge-zero transfer eigenvalue and eigenvector. If the unit eigenvector is v and the top eigenvalue is λ, the objective is vᵀOv / λ². For a perturbation of the transfer T, the eigenvector response uses the inverse of λI−T on the orthogonal complement of v. This is the calculation in `Energy`. Successive searches added multiplets and used the previous fitted parameters as a starting point. The optional command `python -B candidates.py --steps 20` tries more local steps and prints the objective without replacing the checkpoint.

| Dimension | Role in the proof | Search objective, approximately |
| --- | --- | --- |
| 26 | Ground and momentum trials on many lengths | −1.40148269569 |
| 30 | Smaller variances at length 112 | −1.40148353918 |
| 70 | Ground state trial at length 112 | −1.40148401659 |

## Choice of the defect tensor

The construction follows the [momentum ansatz of Haegeman and collaborators](https://arxiv.org/abs/1103.2286). I varied the entries of one replacement tensor B on the support required for total magnetization one. The class `Vari` builds approximate norm and energy matrices for a plane wave of this defect inserted into the uniform tensor A. It sums the homogeneous propagation between insertions with a geometric resolvent. A reduced generalized eigenvalue problem on the numerically positive part of the norm matrix chooses a direction at momentum π.

I used that one real tensor B at every momentum required for the corresponding trial family. This permits an exact finite-ring sum over separations, followed by a Fourier transform at each discrete momentum. No thermodynamic approximation or numerical residual from the search supplies an inequality to the final proof. The finite contractions, the positivity of each norm, and the directions of the rounding in the certificate must be verified afresh.

The gain in the argument comes from reserving distinct Gibbs weights and, in the second calculation, using a variance to exclude excessive weight in three sectors. The quality of a trial matters through these independently recomputed inequalities.
