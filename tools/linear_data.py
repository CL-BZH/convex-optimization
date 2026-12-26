#!/usr/bin/env python3
"""Data of Chapter 6 (Linear Programs).

Writes, in book/figures:
  linear-data.tex          macros for the numbers quoted in the chapter
  linear-sensitivity.dat   best profit of the production problem as a
                           function of the number of machine hours

Every worked example of the chapter and every numerical answer of its
exercises is recomputed here and checked by an assertion, so that a number
typed in the text cannot drift from the mathematics.  NumPy only; the
random generator is seeded.
"""
import itertools
import pathlib
from fractions import Fraction

import numpy as np

OUT = pathlib.Path(__file__).resolve().parent.parent / "book" / "figures"
macros = []
rng = np.random.default_rng(6)
TOL = 1e-9


def macro(name, value):
    macros.append("\\newcommand{\\lin%s}{%s}" % (name, value))


def frac(x, den=1000):
    """A float as an exact fraction with a small denominator."""
    f = Fraction(float(x)).limit_denominator(den)
    assert abs(float(f) - x) < 1e-9
    return f


# ---------------------------------------------------------------------
# Tools: linear programs solved by enumeration, and the simplex method
# ---------------------------------------------------------------------
def vertices(G, h):
    """Extreme points of {x : Gx <= h}: n independent active rows."""
    p, n = G.shape
    out = []
    for rows in itertools.combinations(range(p), n):
        Gr = G[list(rows)]
        if abs(np.linalg.det(Gr)) < 1e-12:
            continue
        x = np.linalg.solve(Gr, h[list(rows)])
        if (G @ x <= h + TOL).all() and not any(
                np.allclose(x, v) for v in out):
            out.append(x)
    return np.array(out)


def lp_bounded(c, G, h):
    """min <c,x> over the BOUNDED non-empty polyhedron {Gx <= h}."""
    V = vertices(G, h)
    vals = V @ c
    k = vals.argmin()
    return vals[k], V[k]


def simplex(c, A, b, basis):
    """Simplex method in standard form, most negative reduced cost.

    Returns (status, list of iterations); each iteration is a dict with
    the basis, the point, the cost, nu, the reduced costs and, when a
    step is made, the entering index, alpha, the ratios, the leaving
    index and the step length.
    """
    q, n = A.shape
    basis = list(basis)
    log = []
    for _ in range(100):
        AB = A[:, basis]
        xB = np.linalg.solve(AB, b)
        assert (xB >= -TOL).all()
        x = np.zeros(n)
        x[basis] = xB
        nu = -np.linalg.solve(AB.T, c[basis])
        r = c + A.T @ nu
        assert np.allclose(r[basis], 0)
        assert np.isclose(c @ x, -b @ nu)
        it = dict(basis=list(basis), x=x, cost=c @ x, nu=nu, r=r)
        log.append(it)
        if (r >= -TOL).all():
            return "optimal", log
        k = int(r.argmin())
        alpha = np.linalg.solve(AB, A[:, k])
        it.update(k=k, alpha=alpha)
        if (alpha <= TOL).all():
            return "unbounded", log
        ratios = [xB[i] / alpha[i] if alpha[i] > TOL else np.inf
                  for i in range(q)]
        i = int(np.argmin(ratios))
        it.update(ratios=ratios, leave=basis[i], t=ratios[i])
        basis[i] = k
    raise RuntimeError("no termination")


# ---------------------------------------------------------------------
# 1. The production problem
#    minimize -5 x1 - 4 x2
#    2 x1 + x2 <= 8, x1 + 2 x2 <= 7, x2 <= 3, x >= 0
# ---------------------------------------------------------------------
c = np.array([-5.0, -4.0])
G = np.array([[2.0, 1], [1, 2], [0, 1], [-1, 0], [0, -1]])
h = np.array([8.0, 7, 3, 0, 0])

V = vertices(G, h)
Vset = {tuple(np.round(v, 9)) for v in V}
assert Vset == {(0, 0), (4, 0), (3, 2), (1, 3), (0, 3)}
profit = {tuple(np.round(v, 9)): -c @ v for v in V}
assert profit == {(0, 0): 0, (4, 0): 20, (3, 2): 23, (1, 3): 17, (0, 3): 12}
pstar, xbar = lp_bounded(c, G, h)
assert np.isclose(pstar, -23) and np.allclose(xbar, [3, 2])
# two feasible points quoted in the text
for pt, val in (((1, 1), 9), ((2, 2), 18)):
    assert (G @ np.array(pt, float) <= h).all()
    assert -c @ np.array(pt, float) == val
# the bounds on the profit obtained by combining the constraints
#   5/2 * (first) + 4 * (third):  5 x1 + 6.5 x2 <= 32
assert np.allclose(2.5 * G[0] + 4 * G[2], [5, 6.5]) and 2.5 * 8 + 4 * 3 == 32
#   3 * (first) + 1 * (second):   7 x1 + 5 x2 <= 31
assert np.allclose(3 * G[0] + 1 * G[1], [7, 5]) and 3 * 8 + 7 == 31
#   2 * (first) + 1 * (second):   5 x1 + 4 x2 <= 23
assert np.allclose(2 * G[0] + 1 * G[1], [5, 4]) and 2 * 8 + 7 == 23

# dual solution: G^T lam + c = 0, lam >= 0
lam = np.array([2.0, 1, 0, 0, 0])
assert np.allclose(G.T @ lam + c, 0) and np.isclose(-h @ lam, pstar)
# slackness
assert np.allclose(lam * (h - G @ xbar), 0)
assert np.allclose(h - G @ xbar, [0, 0, 1, 3, 2])
# the gap formula on the pair x = (2,2), lam = (3,1,0,2,1)
xg, lg = np.array([2.0, 2]), np.array([3.0, 1, 0, 2, 1])
assert np.allclose(G.T @ lg + c, 0) and (G @ xg <= h).all()
assert np.isclose(c @ xg, -18) and np.isclose(-h @ lg, -31)
assert np.allclose(h - G @ xg, [2, 1, 1, 2, 2])
assert np.isclose(lg @ (h - G @ xg), 13) and np.isclose(c @ xg + h @ lg, 13)
# testing the corner (4,0): slacks and the forced multipliers
assert np.allclose(h - G @ np.array([4.0, 0]), [0, 3, 3, 4, 0])
lt = np.array([2.5, 0, 0, 0, -1.5])
assert np.allclose(G.T @ lt + c, 0)
# strip, case (b): minimize x1 - x2 on the strip has value -2
for t in (-3.0, 0.0, 5.0):
    pt = np.array([t, t + 2])
    assert pt[0] - pt[1] <= 1 and -pt[0] + pt[1] <= 2 and pt[0] - pt[1] == -2
# the dual solution is unique: the dual in the variables (l1, l2, l3),
#   minimize 8 l1 + 7 l2 + 3 l3,  2 l1 + l2 >= 5,  l1 + 2 l2 + l3 >= 4,  l >= 0
Gd = np.array([[-2.0, -1, 0], [-1, -2, -1], [-1, 0, 0], [0, -1, 0],
               [0, 0, -1]])
hd = np.array([-5.0, -4, 0, 0, 0])
cd = np.array([8.0, 7, 3])
Vd = vertices(Gd, hd)
vals = Vd @ cd
assert np.isclose(vals.min(), 23) and (np.isclose(vals, 23)).sum() == 1
assert np.allclose(Vd[vals.argmin()], [2, 1, 0])
# the extreme points of the dual feasible set and their costs
dual_vertices = sorted((tuple(float(frac(t)) for t in v), float(cd @ v))
                       for v in Vd)
assert dual_vertices == [((0.0, 5.0, 0.0), 35.0), ((2.0, 1.0, 0.0), 23.0),
                         ((2.5, 0.0, 1.5), 24.5), ((4.0, 0.0, 0.0), 32.0)]
# the dual objective is bounded below by 23 on the whole dual feasible set
for _ in range(2000):
    l = rng.uniform(0, 6, size=3)
    if (Gd @ l <= hd).all():
        assert cd @ l >= 23 - TOL
# the slice lambda_3 = 0 of the dual feasible set: corners (4,0), (2,1), (0,5)
for pt in ((4, 0, 0), (2, 1, 0), (0, 5, 0)):
    assert (Gd @ np.array(pt, float) <= hd + TOL).all()
assert 8 * 4 == 32 and 8 * 2 + 7 * 1 == 23 and 7 * 5 == 35

# ---------------------------------------------------------------------
# 2. The production problem in standard form: the ten sets of 3 columns
# ---------------------------------------------------------------------
A = np.array([[2.0, 1, 1, 0, 0], [1, 2, 0, 1, 0], [0, 1, 0, 0, 1]])
b = np.array([8.0, 7, 3])
cs = np.array([-5.0, -4, 0, 0, 0])
assert np.linalg.matrix_rank(A) == 3
table = {}
for B in itertools.combinations(range(5), 3):
    AB = A[:, list(B)]
    if abs(np.linalg.det(AB)) < 1e-12:
        table[B] = None
        continue
    x = np.zeros(5)
    x[list(B)] = np.linalg.solve(AB, b)
    table[B] = x
# indices: 0,1 = x1,x2 ; 2,3,4 = s1,s2,s3
expected = {
    (0, 1, 2): (1, 3, 3, 0, 0),
    (0, 1, 3): (2.5, 3, 0, -1.5, 0),
    (0, 1, 4): (3, 2, 0, 0, 1),
    (0, 2, 3): None,
    (0, 2, 4): (7, 0, -6, 0, 3),
    (0, 3, 4): (4, 0, 0, 3, 3),
    (1, 2, 3): (0, 3, 5, 1, 0),
    (1, 2, 4): (0, 3.5, 4.5, 0, -0.5),
    (1, 3, 4): (0, 8, 0, -9, -5),
    (2, 3, 4): (0, 0, 8, 7, 3),
}
for B, x in expected.items():
    if x is None:
        assert table[B] is None
    else:
        assert np.allclose(table[B], x), (B, table[B])
feasible = [B for B, x in table.items() if x is not None and (x >= -TOL).all()]
assert len(feasible) == 5
assert {tuple(table[B][:2]) for B in feasible} == Vset
# all basic feasible solutions are non-degenerate
for B in feasible:
    assert (table[B][list(B)] > TOL).all()

# ---------------------------------------------------------------------
# 3. The simplex method on the production problem
# ---------------------------------------------------------------------
status, log = simplex(cs, A, b, [2, 3, 4])
assert status == "optimal" and len(log) == 3
it0, it1, it2 = log
assert it0["basis"] == [2, 3, 4] and np.allclose(it0["x"], [0, 0, 8, 7, 3])
assert np.allclose(it0["nu"], 0) and np.allclose(it0["r"], [-5, -4, 0, 0, 0])
assert it0["k"] == 0 and np.allclose(it0["alpha"], [2, 1, 0])
assert it0["ratios"][:2] == [4, 7] and it0["leave"] == 2 and it0["t"] == 4
assert it1["basis"] == [0, 3, 4] and np.allclose(it1["x"], [4, 0, 0, 3, 3])
assert np.isclose(it1["cost"], -20)
assert np.allclose(it1["nu"], [2.5, 0, 0])
assert np.allclose(it1["r"], [0, -1.5, 2.5, 0, 0])
assert it1["k"] == 1 and np.allclose(it1["alpha"], [0.5, 1.5, 1])
assert np.allclose(it1["ratios"], [8, 2, 3]) and it1["leave"] == 3
assert np.isclose(it1["t"], 2)
assert it2["basis"] == [0, 1, 4] and np.allclose(it2["x"], [3, 2, 0, 0, 1])
assert np.isclose(it2["cost"], -23)
assert np.allclose(it2["nu"], [2, 1, 0])
assert np.allclose(it2["r"], [0, 0, 2, 1, 0])
# inverse of the last basis matrix, quoted in the text
AB2 = A[:, [0, 1, 4]]
assert np.allclose(np.linalg.inv(AB2) * 3,
                   [[2, -1, 0], [-1, 2, 0], [1, -2, 3]])
# the other choice of entering variable at the start (x2) also ends at (3,2)
#   basis {s1,s2,s3} -> x2 enters: ratios 8/1, 7/2, 3/1 -> s3 leaves
alpha = A[:, 1]
assert np.allclose(b / alpha, [8, 3.5, 3])
status, logalt = simplex(cs, A, b, [2, 3, 1])
assert status == "optimal"
assert [tuple(it["x"][:2]) for it in logalt] == [(0, 3), (1, 3), (3, 2)]
# the moving point of the second step: x(t) = (4 - t/2, t)
for t, (name, row) in zip((8, 2, 3), (("x1", 3), ("s2", 1), ("s3", 2))):
    pt = np.array([4 - t / 2, t])
    assert np.isclose(G[row] @ pt, h[row])

# an unbounded problem detected by the ratio test:
#   minimize -x1 - x2,  x1 - x2 + s1 = 1,  -x1 + x2 + s2 = 2
Au = np.array([[1.0, -1, 1, 0], [-1, 1, 0, 1]])
bu = np.array([1.0, 2])
cu = np.array([-1.0, -1, 0, 0])
status, logu = simplex(cu, Au, bu, [2, 3])
assert status == "unbounded" and len(logu) == 2
assert logu[0]["k"] == 0 and logu[0]["leave"] == 2
assert np.allclose(logu[1]["x"], [1, 0, 0, 3])
assert np.allclose(logu[1]["r"], [0, -2, 1, 0])
assert logu[1]["k"] == 1 and np.allclose(logu[1]["alpha"], [-1, 0])

# ---------------------------------------------------------------------
# 4. A degenerate vertex: the production problem with x1 + x2 <= 5
# ---------------------------------------------------------------------
Adg = np.array([[2.0, 1, 1, 0, 0, 0], [1, 2, 0, 1, 0, 0],
                [0, 1, 0, 0, 1, 0], [1, 1, 0, 0, 0, 1]])
bdg = np.array([8.0, 7, 3, 5])
cdg = np.array([-5.0, -4, 0, 0, 0, 0])
xdg = np.array([3.0, 2, 0, 0, 1, 0])
assert np.allclose(Adg @ xdg, bdg)
bases_dg = []
for B in itertools.combinations(range(6), 4):
    AB = Adg[:, list(B)]
    if abs(np.linalg.det(AB)) < 1e-12:
        continue
    x = np.zeros(6)
    x[list(B)] = np.linalg.solve(AB, bdg)
    if np.allclose(x, xdg):
        bases_dg.append(B)
assert bases_dg == [(0, 1, 2, 4), (0, 1, 3, 4), (0, 1, 4, 5)]
# a step of length zero: from the basis {x1, s2, s3, s4} at (4,0), x2
# enters, s2 or s4 leaves (tie at t = 2); take s4, reach (3,2) with basis
# {x1, x2, s2, s3}, s2 = 0.
B = [0, 3, 4, 5]
AB = Adg[:, B]
xB = np.linalg.solve(AB, bdg)
assert np.allclose(xB, [4, 3, 3, 1])
al = np.linalg.solve(AB, Adg[:, 1])
assert np.allclose(al, [0.5, 1.5, 1, 0.5])
assert np.allclose(xB / al, [8, 2, 3, 2])
B = [0, 1, 3, 4]                         # after x2 enters and s4 leaves
AB = Adg[:, B]
xB = np.linalg.solve(AB, bdg)
assert np.allclose(xB, [3, 2, 0, 1])
nu = -np.linalg.solve(AB.T, cdg[B])
r = cdg + Adg.T @ nu
assert np.allclose(nu, [1, 0, 0, 3]) and np.allclose(r, [0, 0, 1, 0, 0, 3])
# so this basis is optimal.  The basis {x1, x2, s1, s3} of the same point
# is not recognised as optimal:
B = [0, 1, 2, 4]
AB = Adg[:, B]
assert np.allclose(np.linalg.solve(AB, bdg), [3, 2, 0, 1])
nu = -np.linalg.solve(AB.T, cdg[B])
r = cdg + Adg.T @ nu
assert np.allclose(nu, [0, -1, 0, 6]) and np.allclose(r, [0, 0, 0, -1, 0, 6])
al = np.linalg.solve(AB, Adg[:, 3])      # s2 enters
assert np.allclose(al, [-1, 1, 1, -1])
# ratios: x2: 2/1, s1: 0/1  -> t = 0, s1 leaves, the point does not move
assert min(2 / 1, 0 / 1) == 0
# several dual solutions at the degenerate vertex: (2,1,0,0) and (1,0,0,3)
Gdg = np.array([[2.0, 1], [1, 2], [0, 1], [1, 1], [-1, 0], [0, -1]])
hdg = np.array([8.0, 7, 3, 5, 0, 0])
for l in ((2, 1, 0, 0, 0, 0), (1, 0, 0, 3, 0, 0), (1.5, 0.5, 0, 1.5, 0, 0)):
    l = np.array(l, float)
    assert np.allclose(Gdg.T @ l + c, 0) and np.isclose(-hdg @ l, -23)

# cycling (Beale): most negative reduced cost enters, and among the indices
# that attain the smallest ratio the smallest leaves; exact fractions
def solve_exact(M, v):
    """Solution of the square system M x = v (Gauss-Jordan, Fractions)."""
    m = len(M)
    T = [[Fraction(t) for t in row] + [Fraction(w)] for row, w in zip(M, v)]
    for j in range(m):
        i = next(i for i in range(j, m) if T[i][j] != 0)
        T[j], T[i] = T[i], T[j]
        T[j] = [t / T[j][j] for t in T[j]]
        for i in range(m):
            if i != j:
                T[i] = [s - T[i][j] * t for s, t in zip(T[i], T[j])]
    return [row[-1] for row in T]


F = Fraction
Abe = [[F(1, 4), -60, F(-1, 25), 9, 1, 0, 0],
       [F(1, 2), -90, F(-1, 50), 3, 0, 1, 0],
       [0, 0, 1, 0, 0, 0, 1]]
bbe = [0, 0, 1]
cbe = [F(-3, 4), 150, F(-1, 50), 6, 0, 0, 0]
B, path = [4, 5, 6], [(4, 5, 6)]
for _ in range(6):
    AB = [[row[j] for j in B] for row in Abe]
    xB = solve_exact(AB, bbe)
    nu = solve_exact([list(col) for col in zip(*AB)], [-cbe[j] for j in B])
    r = [cbe[j] + sum(Abe[i][j] * nu[i] for i in range(3)) for j in range(7)]
    k = r.index(min(r))
    assert r[k] < 0
    al = solve_exact(AB, [row[k] for row in Abe])
    t, leave = min((xB[i] / al[i], B[i]) for i in range(3) if al[i] > 0)
    assert t == 0
    if len(path) == 1:                   # the first step, x1 for s1
        assert (k, leave, al) == (0, 4, [F(1, 4), F(1, 2), 0])
    B = sorted([j for j in B if j != leave] + [k])
    path.append(tuple(B))
assert path == [(4, 5, 6), (0, 5, 6), (0, 1, 6), (1, 2, 6), (2, 3, 6),
                (3, 4, 6), (4, 5, 6)]
# its optimal solution (1/25, 0, 1, 0), slack s1 = 3/100, and the certificate
xbe = [F(1, 25), 0, 1, 0, F(3, 100), 0, 0]
nube = [0, F(3, 2), F(1, 20)]
assert [sum(a * x for a, x in zip(row, xbe)) for row in Abe] == bbe
assert sum(a * x for a, x in zip(cbe, xbe)) == F(-1, 20) == -nube[2]
assert [cbe[j] + sum(Abe[i][j] * nube[i] for i in range(3))
        for j in range(7)] == [0, 15, 0, F(21, 2), 0, F(3, 2), F(1, 20)]
# with 1/4 in the place of 1/2: the points (240 t, t, 0, 0), cost -30 t
assert F(1, 4) * 240 - 60 == 0 and F(1, 4) * 240 - 90 == -30
assert F(-3, 4) * 240 + 150 == -30

# the dual on the triangle: 3x1 + x2 + 2x3 on the simplex, nu = -1
assert np.array([3, 1, 2]) @ [0, 1, 0] == 1 == -max(-3, -1, -2)
# the fair coin against M = (3 -1; -2 1)
assert ([0.5, 0.5] @ np.array([[3, -1], [-2, 1]]) == [0.5, 0]).all()

# ---------------------------------------------------------------------
# 5. The four possible states of a primal-dual pair
# ---------------------------------------------------------------------
# (b) primal unbounded: minimize -x1 - x2, x1 - x2 <= 1, -x1 + x2 <= 2
Gb = np.array([[1.0, -1], [-1, 1]])
cb = np.array([-1.0, -1])
d = np.array([1.0, 1])
assert (Gb @ d <= 0).all() and cb @ d == -2
#     dual: G^T lam = (1, 1): l1 - l2 = 1 and -l1 + l2 = 1, impossible
assert np.linalg.matrix_rank(Gb.T) == 1
assert np.linalg.matrix_rank(np.c_[Gb.T, -cb]) == 2
# (c) primal infeasible, dual unbounded: minimize x, x <= -1, -x <= 0
Gc = np.array([[1.0], [-1]])
hc = np.array([-1.0, 0])
y = np.array([1.0, 1])
assert np.allclose(Gc.T @ y, 0) and hc @ y == -1
#     dual feasible points lam = (t, 1 + t): G^T lam + c = t - (1+t) + 1 = 0
for t in (0.0, 1.0, 10.0):
    l = np.array([t, 1 + t])
    assert np.allclose(Gc.T @ l + 1, 0) and np.isclose(-hc @ l, t)
# (d) both infeasible: minimize x2, x1 <= -1, -x1 <= 0
Gdd = np.array([[1.0, 0], [-1, 0]])
assert np.allclose((Gdd.T @ np.array([3.0, 7]))[1], 0)   # second row is 0

# ---------------------------------------------------------------------
# 6. Sensitivity of the production problem to the machine hours h1
# ---------------------------------------------------------------------
def best_profit(h1, h2=7.0, h3=3.0):
    hh = np.array([h1, h2, h3, 0, 0])
    val, x = lp_bounded(c, G, hh)
    return -val, x


hs = np.linspace(0, 18, 181)
prof = np.array([best_profit(t)[0] for t in hs])
# the graph is the lower envelope of the four lines of the dual corners
assert np.allclose(prof, np.min([4 * hs, 2.5 * hs + 4.5, 2 * hs + 7,
                                 0 * hs + 35], axis=0))
np.savetxt(OUT / "linear-sensitivity.dat", np.c_[hs, np.abs(prof)],
           fmt="%.1f %.3f", header="h1 profit", comments="")
# the four linear pieces: slopes 4, 5/2, 2, 0, kinks at 3, 5, 14
for lo, hi, slope in ((0, 3, 4), (3, 5, 2.5), (5, 14, 2), (14, 18, 0)):
    a, bb = best_profit(lo)[0], best_profit(hi)[0]
    assert np.isclose((bb - a) / (hi - lo), slope)
    mid = best_profit((lo + hi) / 2)[0]
    assert np.isclose(mid, (a + bb) / 2)
for t, val in ((0, 0), (3, 12), (5, 17), (8, 23), (9, 25), (14, 35),
               (16, 35)):
    assert np.isclose(best_profit(t)[0], val)
val9, x9 = best_profit(9)
assert np.allclose(x9, [11 / 3, 5 / 3])
# the basic solution of {x1, x2, s3} when h1 = 8 + w1, and its range
for w1 in (-3.0, -1.0, 0.0, 1.0, 6.0):
    xb = np.linalg.solve(A[:, [0, 1, 4]], np.array([8 + w1, 7, 3]))
    assert np.allclose(xb, [3 + 2 * w1 / 3, 2 - w1 / 3, 1 + w1 / 3])
    assert (xb >= -TOL).all()
    assert np.isclose(best_profit(8 + w1)[0], 23 + 2 * w1)
# at h1 = 14: plan (7, 0), dual solutions (l1, 5 - 2 l1, 0), 0 <= l1 <= 2
assert np.allclose(best_profit(14)[1], [7, 0])
for l1 in (0.0, 1.0, 2.0):
    assert np.isclose(14 * l1 + 7 * (5 - 2 * l1), 35) and 6 - 3 * l1 >= 0
# the global bound: profit(h1) <= 23 + 2 (h1 - 8) everywhere
assert (prof <= 23 + 2 * (hs - 8) + TOL).all()
# labour hours: profit(h2) = 23 + (h2 - 7) for 4 <= h2 <= 8.5
for t in (4, 6, 7, 8, 8.5):
    assert np.isclose(best_profit(8, h2=t)[0], 23 + (t - 7))
assert best_profit(8, h2=9.5)[0] < 23 + 2.5 - 1e-6
assert best_profit(8, h2=3)[0] < 23 - 4 - 1e-6
# material: no effect near h3 = 3 (for h3 >= 2), and loss below 2
assert np.isclose(best_profit(8, h3=4)[0], 23)
assert np.isclose(best_profit(8, h3=2)[0], 23)
assert best_profit(8, h3=1)[0] < 23
macro("SensNine", "25")

# ---------------------------------------------------------------------
# 7. A matrix game
# ---------------------------------------------------------------------
M = np.array([[3.0, -1], [-2, 1]])
x = np.array([3 / 7, 4 / 7])
y = np.array([2 / 7, 5 / 7])
assert np.allclose(M.T @ x, [1 / 7, 1 / 7]) and np.allclose(M @ y, 1 / 7)
# brute force over the two simplices
ts = np.linspace(0, 1, 7001)
upper = np.maximum(5 * ts - 2, 1 - 2 * ts)       # max_j (M^T x)_j
lower = np.minimum(4 * ts - 1, 1 - 3 * ts)       # min_i (M y)_i
for t in (0.0, 0.3, 1.0):
    xx = np.array([t, 1 - t])
    assert np.allclose(M.T @ xx, [5 * t - 2, 1 - 2 * t])
    assert np.allclose(M @ xx, [4 * t - 1, 1 - 3 * t])
assert abs(upper.min() - 1 / 7) < 1e-3 and abs(lower.max() - 1 / 7) < 1e-3
assert abs(ts[upper.argmin()] - 3 / 7) < 1e-3
assert abs(ts[lower.argmax()] - 2 / 7) < 1e-3
# pure strategies: min_i max_j = 1, max_j min_i = -1
assert M.max(axis=1).min() == 1 and M.min(axis=0).max() == -1

# ---------------------------------------------------------------------
# 8. The exercises
# ---------------------------------------------------------------------
# (graphical) maximize 2 x1 + 3 x2, x1 + x2 <= 4, x1 + 3 x2 <= 6, x >= 0
Ge = np.array([[1.0, 1], [1, 3], [-1, 0], [0, -1]])
he = np.array([4.0, 6, 0, 0])
ce = np.array([-2.0, -3])
Ve = vertices(Ge, he)
assert {tuple(np.round(v, 9)) for v in Ve} == {(0, 0), (4, 0), (3, 1), (0, 2)}
val, xe = lp_bounded(ce, Ge, he)
assert np.isclose(val, -9) and np.allclose(xe, [3, 1])
le = np.array([1.5, 0.5, 0, 0])
assert np.allclose(Ge.T @ le + ce, 0) and np.isclose(-he @ le, -9)

# (simplex by hand) minimize -2 x1 - 3 x2 in standard form with slacks
Ae = np.array([[1.0, 1, 1, 0], [1, 3, 0, 1]])
be = np.array([4.0, 6])
cse = np.array([-2.0, -3, 0, 0])
status, loge = simplex(cse, Ae, be, [2, 3])
assert status == "optimal" and len(loge) == 3
assert loge[0]["k"] == 1 and loge[0]["leave"] == 3
assert np.allclose(loge[0]["ratios"], [4, 2])
assert np.allclose(loge[1]["x"], [0, 2, 2, 0])
assert np.allclose(loge[1]["nu"], [0, 1]) and np.allclose(
    loge[1]["r"], [-1, 0, 0, 1])
assert loge[1]["k"] == 0 and np.allclose(loge[1]["alpha"], [2 / 3, 1 / 3])
assert np.allclose(loge[1]["ratios"], [3, 6]) and loge[1]["leave"] == 2
assert np.allclose(loge[2]["x"], [3, 1, 0, 0])
assert np.allclose(loge[2]["nu"], [1.5, 0.5])
assert np.allclose(loge[2]["r"], [0, 0, 1.5, 0.5])
assert np.isclose(loge[2]["cost"], -9) and np.isclose(loge[1]["cost"], -6)

# (slackness test) minimize 2 x1 + 3 x2 + x3 subject to
#   x1 + x2 + x3 = 4,  x1 - x2 = 1,  x >= 0 ; candidate (5/2, 3/2, 0)
At = np.array([[1.0, 1, 1], [1, -1, 0]])
bt = np.array([4.0, 1])
ct = np.array([2.0, 3, 1])
xt = np.array([2.5, 1.5, 0])
assert np.allclose(At @ xt, bt)
nut = np.linalg.solve(At[:, :2].T, -ct[:2])
assert np.allclose(nut, [-2.5, 0.5])
assert np.isclose((At.T @ nut + ct)[2], -1.5)       # dual infeasible
xopt = np.array([1.0, 0, 3])
assert np.allclose(At @ xopt, bt) and ct @ xopt == 5 and ct @ xt == 9.5
nuo = np.linalg.solve(At[:, [0, 2]].T, -ct[[0, 2]])
assert np.allclose(nuo, [-1, -1])
assert np.allclose(At.T @ nuo + ct, [0, 3, 0]) and np.isclose(-bt @ nuo, 5)

# (rock, paper, scissors)
R = np.array([[0.0, 1, -1], [-1, 0, 1], [1, -1, 0]])
uu = np.ones(3) / 3
assert np.allclose(R.T @ uu, 0) and np.allclose(R @ uu, 0)
assert R.max(axis=1).min() == 1 and R.min(axis=0).max() == -1

# (Chebyshev line) points (0,0), (1,2), (2,1): best constant in the
# maximum norm is 1 with error 1; certificate y = (1/2, -1/2, 0)
tt = np.array([0.0, 2, 1])
Ac = np.ones((3, 1))
yc = np.array([0.5, -0.5, 0])
assert np.isclose(Ac.T @ yc, 0) and np.abs(yc).sum() == 1
assert np.isclose(-tt @ yc, 1)
assert np.isclose(np.abs(Ac @ np.array([1.0]) - tt).max(), 1)

# (sparse solutions) x = (1,1,1,1) solves x1+x2+x3+x4 = 4, x1+2x2+3x3+4x4 = 10
As = np.array([[1.0, 1, 1, 1], [1, 2, 3, 4]])
bs = np.array([4.0, 10])
x0 = np.ones(4)
assert np.allclose(As @ x0, bs)
d1 = np.array([1.0, -2, 1, 0])
assert np.allclose(As @ d1, 0)
eps1 = min(x0[j] / abs(d1[j]) for j in range(4) if d1[j] != 0)
assert eps1 == 0.5
y1 = x0 + eps1 * d1                              # sigma = +1 (delta_2 < 0)
assert np.allclose(y1, [1.5, 0, 1.5, 1]) and np.allclose(As @ y1, bs)
d2 = np.array([-1.0, 0, 3, -2])
assert np.allclose(As @ d2, 0)
eps2 = min(y1[j] / abs(d2[j]) for j in range(4) if d2[j] != 0)
assert eps2 == 0.5
y2 = y1 - eps2 * d2                              # sigma = -1 (delta_3 > 0)
assert np.allclose(y2, [2, 0, 0, 2]) and np.allclose(As @ y2, bs)
assert np.linalg.matrix_rank(As[:, [0, 3]]) == 2

# (writing a program and its dual) maximize x1 + x2,
#   x1 + 2 x2 <= 4, x1 - x2 = 1, x1 >= 0
Gf = np.array([[1.0, 2], [-1, 0]])
hf = np.array([4.0, 0])
Af = np.array([[1.0, -1]])
bf = np.array([1.0])
cf = np.array([-1.0, -1])
xf = np.array([2.0, 1])
lf, nf = np.array([2 / 3, 0]), np.array([1 / 3])
assert (Gf @ xf <= hf).all() and np.allclose(Af @ xf, bf)
assert np.allclose(Gf.T @ lf + Af.T @ nf + cf, 0)
assert np.isclose(cf @ xf, -3) and np.isclose(-hf @ lf - bf @ nf, -3)
assert np.allclose(hf - Gf @ xf, [0, 2])
# brute force along the line x1 = 1 + x2
t2 = np.linspace(-1, 1, 2001)
assert np.isclose((1 + 2 * t2).max(), 3)

# (graphical) the right-hand side 4 becomes 4.3
he2 = np.array([4.3, 6, 0, 0])
val, xe2 = lp_bounded(ce, Ge, he2)
assert np.isclose(val, -9.45) and np.allclose(xe2, [3.45, 0.85])

# (a program without corner, in standard form)
Ast = np.array([[1.0, -1, -1, 1, 1, 0], [-1, 1, 1, -1, 0, 1]])
bst = np.array([1.0, 2])
cst = np.array([1.0, -1, -1, 1, 0, 0])
bfs = {}
nbases = 0
for B in itertools.combinations(range(6), 2):
    AB = Ast[:, list(B)]
    if abs(np.linalg.det(AB)) < 1e-12:
        continue
    nbases += 1
    x = np.zeros(6)
    x[list(B)] = np.linalg.solve(AB, bst)
    if (x >= -TOL).all():
        bfs[B] = (tuple(x), cst @ x)
assert nbases == 9 and len(bfs) == 5
assert bfs == {(0, 5): ((1, 0, 0, 0, 0, 3), 1),
               (1, 4): ((0, 2, 0, 0, 3, 0), -2),
               (2, 4): ((0, 0, 2, 0, 3, 0), -2),
               (3, 5): ((0, 0, 0, 1, 0, 3), 1),
               (4, 5): ((0, 0, 0, 0, 1, 2), 0)}

# (the price of labour) best profit as a function of h2
for t in np.linspace(0, 12, 49):
    if t <= 4:
        expect = 5 * t
    elif t <= 8.5:
        expect = 16 + t
    else:
        expect = 24.5
    assert np.isclose(best_profit(8, h2=t)[0], expect)
# dual solutions at h2 = 4: (t, 5 - 2t, 0), 0 <= t <= 2
for t in (0.0, 1.0, 2.0):
    l = np.array([t, 5 - 2 * t, 0])
    assert 2 * l[0] + l[1] >= 5 - TOL and l[0] + 2 * l[1] + l[2] >= 4 - TOL
    assert np.isclose(8 * l[0] + 4 * l[1] + 3 * l[2], 20)

(OUT / "linear-data.tex").write_text(
    "% written by tools/linear_data.py -- do not edit\n"
    + "\n".join(macros) + "\n")
print("\n".join(macros))
