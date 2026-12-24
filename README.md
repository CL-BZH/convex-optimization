# Convex Optimization

*Convex analysis, duality and algorithms, with machine learning in view.*

A book of the [maths book series](https://github.com/CL-BZH/math-series),
for the upper undergraduate and lower graduate level: convex sets and
functions, duality, first-order, interior-point and splitting methods, and
their use in machine learning (stochastic gradients, sparse and margin
models, optimal transport).

**Status:** the sixteen chapters, their solutions and the appendix are written
and reviewed; the Essentials are being written. [`PLAN.md`](PLAN.md) gives the
contents.

PDFs of the latest push:
[book](https://github.com/CL-BZH/convex-optimization/releases/download/latest/Convex_Optimization.pdf),
[solutions](https://github.com/CL-BZH/convex-optimization/releases/download/latest/Convex_Optimization_Solutions.pdf),
[Essentials](https://github.com/CL-BZH/convex-optimization/releases/download/latest/Convex_Optimization_Essentials.pdf).

**Prerequisites**, all in the series: *Linear and Multilinear Algebra*,
*Real Analysis*, *Topology* and *Advanced Calculus for Machine Learning*
(differential calculus, projection on a convex set, KKT); *Measure Theory*
and *Probability for Machine Learning* for Chapter 14, *Functional Analysis*
(reproducing kernels) for the end of Chapter 15.

Build: `cd book && make`, `make solutions`, `make essentials`. Conventions
are in [`STYLE.md`](STYLE.md). Scripts in `tools/` generate the numerical
data of the figures.
