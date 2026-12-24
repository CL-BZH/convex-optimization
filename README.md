# Convex Optimization

*Convex analysis, duality and algorithms, with machine learning in view.*

A course in convex optimization in finite dimension, with proofs: convex
sets and functions, duality, first-order, interior-point and splitting
methods with their rates and matching lower bounds, and their use in
machine learning (stochastic gradients, sparse and margin models, optimal
transport). It is book 11 of the
[maths book series](https://github.com/CL-BZH/math-series), at the upper
undergraduate / lower graduate level.

The book follows several textbooks, listed below; each chapter ends with
a box giving the matching sections. Nothing is copied from them: the
statements, proofs, examples and exercises are written for this book.

- **The book** (`book/`) explains each topic once, with step-by-step
  proofs, small examples with numbers, and counterexamples that show why
  the hypotheses are needed. The algorithms are run on small problems and
  their errors are compared with the proved bounds. Each chapter ends
  with exercises; the solutions are in a separate volume.
- **The Essentials** (`book/essentials.tex`), a revision volume: for each
  chapter of the book, the definitions, statements, methods, proofs worth
  knowing, classic examples, pitfalls and typical exercises, ranked by
  stars (0 to 3), without the full proofs. Every box can be read on its
  own; its corner gives the number and page of the result in the book.

**Prerequisites.** [*Linear and Multilinear
Algebra*](https://github.com/CL-BZH/linear-algebra) (symmetric matrices),
[*Real Analysis*](https://github.com/CL-BZH/real-analysis),
[*Topology*](https://github.com/CL-BZH/topology) (compactness,
continuity) and [*Advanced Calculus for Machine
Learning*](https://github.com/CL-BZH/advanced-calculus-for-ml)
(differential calculus, projection on a convex set, KKT conditions). For
Chapter 14 also [*Measure
Theory*](https://github.com/CL-BZH/measure-theory) (conditional
expectation), and for the end of Chapter 15 [*Functional
Analysis*](https://github.com/CL-BZH/functional-analysis) (reproducing
kernels). A few remarks and examples point to [*Probability for Machine
Learning*](https://github.com/CL-BZH/probability). Results of these books
are cited by number and not proved again; Appendix A states them.

**Status: drafted.** The sixteen chapters and the appendix are written,
with exercises, solutions and figures. Each chapter has been reviewed
independently and then read again as a first-time reader, and every box
of the Essentials has been compared with the book. [`PLAN.md`](PLAN.md)
records the plan of the book and the state of the work.

The PDFs are rebuilt by GitHub Actions on every push to `main`:

- [the book](https://github.com/CL-BZH/convex-optimization/releases/download/latest/Convex_Optimization.pdf)
- [solutions to the exercises](https://github.com/CL-BZH/convex-optimization/releases/download/latest/Convex_Optimization_Solutions.pdf)
- [the Essentials](https://github.com/CL-BZH/convex-optimization/releases/download/latest/Convex_Optimization_Essentials.pdf) (revision volume)

## Contents and main sources

| | Chapter | Main sources |
|---|---|---|
| | **I. Convex Sets and Functions** | |
| 1 | Convex Sets | Boyd–Vandenberghe 2.1–2.3, Moklyachuk 2.1–2.3, Rockafellar 6 |
| 2 | Separation and Polyhedra | Boyd–Vandenberghe 2.5–2.6, Moklyachuk 2.4–2.6, Gallier–Quaintance 8.3, 11.1 |
| 3 | Convex Functions | Boyd–Vandenberghe 3.1–3.2, Beck 2, 5, Nesterov 2.1, 3.1 |
| 4 | Subgradients | Beck 3, Nesterov 3.1 |
| 5 | Conjugate Functions | Beck 4, 5.3, Boyd–Vandenberghe 3.3 |
| | **II. Duality** | |
| 6 | Linear Programs | Boyd–Vandenberghe 4.3, Gallier–Quaintance 9–11 |
| 7 | Lagrangian Duality | Boyd–Vandenberghe 5 |
| 8 | Fenchel Duality and Conic Programs | Boyd–Vandenberghe 4.3–4.6, 5.9 |
| | **III. Algorithms** | |
| 9 | Gradient Descent, Lower Bounds, Acceleration | Nesterov 1.2, 2.1–2.2, Beck 10, Bubeck 3.2–3.7 |
| 10 | Subgradient Methods and Mirror Descent | Beck 8–9, Bubeck 3–4 |
| 11 | Proximal Methods | Beck 6, 10 |
| 12 | Newton's Method and Interior Points | Boyd–Vandenberghe 9, 11, Nesterov 5 |
| 13 | Splitting Methods | Beck 12, 15, Gallier–Quaintance 16 |
| | **IV. Machine Learning** | |
| 14 | Stochastic Gradient Methods | Bubeck 6, Beck 8.3, Shalev-Shwartz–Ben-David 14 |
| 15 | Sparse and Margin Models | Gallier–Quaintance 14, 16–19, Boyd–Vandenberghe 6.3, 7.1, 8.6 |
| 16 | Optimal Transport | Peyré–Cuturi 2–4 |
| A | Results Quoted from the Series | |

The textbooks are listed with full references in [`STYLE.md`](STYLE.md);
the further sources used for single topics are in
[`references/README.md`](references/README.md).

## Building

```sh
cd book
make             # the book: main.pdf
make solutions   # the solutions volume (builds the book first)
make essentials  # the Essentials (builds the book first)
make chapter CH=chapters/01-convex-sets   # a single chapter
```

The figure data are produced by `python3 tools/<name>_data.py` (NumPy),
run from the repository root. The conventions of the sources are in
[`STYLE.md`](STYLE.md).

## License

MIT, see [`LICENSE`](LICENSE).
