# Convex Optimization: plan of the book

Status: plan approved by the author on 24 December 2026. The state of each
chapter is in the table at the end; update it with every commit that
changes it.
Repository: `CL-BZH/convex-optimization`. Book 11 of the series.

## Scope

Convex optimization in finite dimension, for a reader who has the other
books of the series and wants to understand, with proofs, the methods used
in machine learning. Level: upper undergraduate / lower graduate. Four
parts, 16 chapters and an appendix.

What the book adds to the series: non-smooth convex functions
(subgradients, conjugates), duality beyond KKT, convergence rates with
matching lower bounds, and the algorithms built on them.

## What the series already proves (cited, not repeated)

| Result | Where |
|---|---|
| Convexity through first and second derivatives | Advanced Calculus, Theorem 8.19 |
| Gradient descent, strongly convex case | Advanced Calculus, Theorems 8.26 and 9.11 |
| Newton step and Newton's method for minimization | Advanced Calculus, Prop. 8.28, Cor. 9.16 |
| Lagrange multipliers; KKT for a regular point; the convex case | Advanced Calculus, Theorems 11.3, 11.9, 11.10 |
| Projection on a closed convex set; projected gradient descent | Advanced Calculus, Prop. 11.11, Theorem 11.15 |
| Separation theorems in normed spaces (Hahn-Banach) | Functional Analysis, Theorem 5.2 |
| Minimization over a convex set in a Hilbert space | Functional Analysis, Prop. 15.3 |
| Jensen's inequality | Measure Theory, Theorem 14.8 |
| Log-partition function; Wasserstein distance W1 | Probability, Prop. 9.4, Def. 16.14 |

Separation is proved again in Chapter 2, because in R^n it follows from
the projection theorem in a few lines, without Hahn-Banach, and gives
finer statements (relative interiors).

## Part I. Convex sets and functions

**1. Convex sets.** Affine and convex hulls, Carathéodory's theorem,
relative interior, operations that keep convexity, cones, the positive
semidefinite cone.
*Figures:* hulls, the relative interior of a segment in the plane, the
2x2 positive semidefinite cone.

**2. Separation and polyhedra.** Separation and supporting hyperplanes from
the projection theorem, normal and polar cones, Farkas' lemma, extreme
points and Minkowski's theorem, polyhedra.
*Counterexample:* two disjoint closed convex sets that cannot be strictly
separated.

**3. Convex functions.** Values in R and +infinity, epigraph, closed
functions, continuity on the relative interior, operations, existence of
minimizers (coercive functions), strong convexity and smoothness.
*Counterexamples:* a convex function that is not closed; a bounded-below
convex function with no minimizer.

**4. Subgradients.** Directional derivatives, subdifferential, sum rule
(with its hypothesis and an example where it fails), maximum rule and
Danskin's theorem, optimality conditions.
*Examples:* absolute value, norms, hinge loss, ReLU.

**5. Conjugate functions.** Fenchel-Young inequality, biconjugate theorem,
support functions, conjugates of norms, entropy and log-sum-exp, strong
convexity of f against smoothness of the conjugate.

## Part II. Duality

**6. Linear programs.** Standard forms, vertices, the idea of the simplex
method, strong duality from Farkas' lemma, complementary slackness.
*Example:* a small production problem solved completely by hand, primal
and dual.

**7. Lagrangian duality.** Dual function, weak duality, the value function
picture, Slater's condition and strong duality, KKT without
differentiability, multipliers as sensitivities, saddle points and a
minimax theorem.
*Counterexamples:* a convex problem with a duality gap; strong duality
without a multiplier.

**8. Fenchel duality and conic programs.** Fenchel-Rockafellar theorem,
quadratic, second-order cone and semidefinite programs, conic duality,
modelling by epigraphs.
*Counterexample:* a semidefinite program with a duality gap.

## Part III. Algorithms

**9. Gradient descent, lower bounds, acceleration.** The O(1/k) rate for
smooth convex functions, the strongly convex rate, lower bounds for
first-order methods, Nesterov's accelerated method, conjugate gradient for
quadratics.

**10. Subgradient methods and mirror descent.** The O(1/sqrt(k)) rate, why
it cannot be improved, Bregman divergences, mirror descent, exponentiated
gradient on the simplex. Mirror descent is defined in Advanced Calculus,
Chapter 15; here its rate is proved.

**11. Proximal methods.** Proximal operator, Moreau decomposition and
envelope, a table of proximal operators with proofs, proximal gradient and
its accelerated form (FISTA).

**12. Newton and interior points.** Damped Newton, self-concordance,
logarithmic barriers, central path, complexity of the barrier method.

**13. Splitting methods.** Dual ascent, augmented Lagrangian, ADMM with a
convergence proof, primal-dual (Chambolle-Pock) method.

## Part IV. Machine learning

**14. Stochastic gradient methods.** Unbiased gradients, rates in the
convex and strongly convex cases, averaging, mini-batches, variance
reduction (SVRG).

**15. Sparse and margin models.** Lasso (optimality, screening of zero
coefficients, solution path in one dimension), logistic regression,
support vector machines and their dual, kernel form.

**16. Optimal transport.** The Kantorovich problem as a linear program, its
dual, Wasserstein distances between discrete measures, entropic
regularization, Sinkhorn's algorithm and its linear convergence.

**Appendix A.** Results quoted from the other books, with exact numbers.

## Sources

See `references/README.md`.

Statements, proofs, examples and exercises are our own.

## Decisions

- **Setting:** R^n, or a Euclidean space E; infinite dimension stays in
  Functional Analysis.
- **Notation:** L for the smoothness constant and m for strong convexity,
  as in Advanced Calculus; lambda and nu for multipliers; k for the
  iteration; x with a star subscript for a minimizer, so that the
  superscript star is kept for the conjugate.
- **Style from the start:** the rules settled during the reader's pass
  (steps written out, a counterexample for each important hypothesis,
  unnumbered boxes for contrasts, every figure on the page of its text,
  citations by number or by title and page).
- **Numbers and figures** come from scripts in `tools/`, checked by CI.
  Every algorithm is run on a small problem and its error is plotted
  against the proved bound.
- **Volumes:** book, solutions, Essentials (added to the all-in-one).

## Order of work

1. Repository set-up from the series layout.
2. Parts I to IV in order; each part reviewed before the next begins.
3. Solutions with each chapter.
4. Independent review, then a reader's pass.
5. Essentials, star calibration, all-in-one, roadmap and board.

## State of the chapters

| Ch. | Book | Solutions | Reviewed | Essentials |
|---|---|---|---|---|
| Convex Sets | written | written | done | done |
| Separation and Polyhedra | written | written | done | done |
| Convex Functions | written | written | done | done |
| Subgradients | written | written | done | done |
| Conjugate Functions | written | written | done | done |
| Linear Programs | written | written | done | done |
| Lagrangian Duality | written | written | done | done |
| Fenchel Duality and Conic Programs | written | written | done | done |
| Gradient Descent, Lower Bounds, Acceleration | written | written | done | done |
| Subgradient Methods and Mirror Descent | written | written | done | done |
| Proximal Methods | written | written | done | done |
| Newton's Method and Interior Points | written | written | done | done |
| Splitting Methods | written | written | done | done |
| Stochastic Gradient Methods | written | written | done | done |
| Sparse and Margin Models | written | written | done | done |
| Optimal Transport | written | written | done | done |
