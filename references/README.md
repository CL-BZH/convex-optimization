# References

| Source | Used for |
|---|---|
| S. Boyd, L. Vandenberghe, *Convex Optimization*, Cambridge, 2004 (free on the authors' page) | Parts I, II, Ch. 12 |
| A. Beck, *First-Order Methods in Optimization*, SIAM, 2017 | Ch. 4-5, 9-11, 13 |
| J. Gallier, J. Quaintance, *Linear Algebra and Optimization with Applications to Machine Learning*, vol. II | Farkas, linear programs, duality, ADMM, SVM |
| Y. Nesterov, *Lectures on Convex Optimization*, 2nd ed., Springer, 2018 | acceleration, lower bounds, self-concordance |
| S. Bubeck, *Convex Optimization: Algorithms and Complexity*, 2015 (arXiv 1405.4980) | lower bounds, mirror descent, Ch. 14 |
| G. Peyré, M. Cuturi, *Computational Optimal Transport*, 2019 (arXiv 1803.00567) | Ch. 16 |
| S. G. Krantz, *Convex Analysis*, CRC Press, 2015 (first edition; in the second, 2026, the sections of Chapter 1 are shifted by one) | Part I |
| R. T. Rockafellar, *Convex Analysis*, Princeton University Press, 1970 | Ch. 1: relative interiors (Section 6, Theorems 6.1 to 6.7); Ch. 4: subgradients (Sections 23 to 25, Theorem 27.4); Ch. 7: Lagrange multipliers and minimax (Sections 28 and 29, Corollary 37.6.2); Ch. 8: Fenchel duality (Section 31) |
| M. Moklyachuk, *Convex Optimization: Introductory Course*, Wiley | Parts I, II |
| S. Shalev-Shwartz, S. Ben-David, *Understanding Machine Learning* | Ch. 14-15 |
| M. Mohri, A. Rostamizadeh, A. Talwalkar, *Foundations of Machine Learning*, 2nd ed. | Ch. 14-15 |
| S. Boyd, N. Parikh, E. Chu, B. Peleato, J. Eckstein, *Distributed optimization and statistical learning via the alternating direction method of multipliers*, Found. Trends Mach. Learn. 3 (1), 2011, 1-122 (free on the first author's page) | Ch. 13: origin of the convergence proof of ADMM (cited through Gallier-Quaintance) |
| A. Chambolle, T. Pock, *A first-order primal-dual algorithm for convex problems with applications to imaging*, J. Math. Imaging Vision 40 (1), 2011, 120-145, doi 10.1007/s10851-010-0251-1 | Ch. 13: the primal-dual method (attribution; the proofs are written for the book) |
| C. Chen, B. He, Y. Ye, X. Yuan, *The direct extension of ADMM for multi-block convex minimization problems is not necessarily convergent*, Math. Program. 155 (2016), 57-79, doi 10.1007/s10107-014-0826-5 | Ch. 13: the example of a divergent ADMM with three blocks |
| R. Johnson, T. Zhang, *Accelerating stochastic gradient descent using predictive variance reduction*, Advances in Neural Information Processing Systems 26 (NIPS 2013) (free on the proceedings site, papers.nips.cc) | Ch. 14: origin of SVRG (attribution; the proof follows Bubeck, Section 6.3, and is written for the book) |
| G. Birkhoff, *Extensions of Jentzsch's theorem*, Trans. Amer. Math. Soc. 85 (1), 1957, 219-227 | Ch. 16: origin of the contraction of Hilbert's metric by a positive matrix (cited through Peyré-Cuturi, Theorem 4.1; the proof of the chapter is written for the book) |
| J. Franklin, J. Lorenz, *On the scaling of multidimensional matrices*, Linear Algebra Appl. 114, 1989, 717-735 | Ch. 16: origin of the convergence proof of Sinkhorn's algorithm with Hilbert's metric (cited through Peyré-Cuturi, Theorem 4.2) |
| J. Altschuler, J. Weed, P. Rigollet, *Near-linear time approximation algorithms for optimal transport via Sinkhorn iteration*, Advances in Neural Information Processing Systems 30, 2017 (arXiv 1705.09634) | Ch. 16: the rounding of an iterate to a transport plan (cited through Peyré-Cuturi, Remark 4.6) |
| R. Cominetti, J. San Martín, *Asymptotic analysis of the exponential penalty trajectory in linear programming*, Math. Program. 67, 1994, 169-187, doi 10.1007/BF01582220 | Ch. 16: pointer for the speed of convergence as the regularization vanishes (cited through Peyré-Cuturi, §4.1; no statement of the article is used) |
| J. Weed, *An explicit analysis of the entropic penalty in linear programming*, Proc. Conference on Learning Theory (COLT), PMLR 75, 2018 (arXiv 1806.01879) | Ch. 16: pointer for explicit bounds on the same convergence and for the result of Cominetti and San Martín (no statement of the article is used) |
| R. J. Tibshirani, *The lasso problem and uniqueness*, Electron. J. Stat. 7, 2013, 1456-1490, doi 10.1214/13-EJS815 | Ch. 15: pointer for the uniqueness of the solutions of the lasso (no statement of the article is used) |
| O. Fercoq, A. Gramfort, J. Salmon, *Mind the duality gap: safer rules for the Lasso*, Proc. 32nd International Conference on Machine Learning (ICML), PMLR 37, 2015 (arXiv 1505.03410) | Ch. 15: pointer for safe screening rules built on the duality gap (the statement and the proof of the chapter are written for the book) |
| L. El Ghaoui, V. Viallon, T. Rabbani, *Safe feature elimination for the LASSO and sparse supervised learning problems*, arXiv 1009.4219, 2010 | Ch. 15: pointer for the safe elimination of features (no statement of the article is used) |

Local copies, if any, go in `references/pdf/`, which git ignores.
