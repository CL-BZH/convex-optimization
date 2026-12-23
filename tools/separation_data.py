#!/usr/bin/env python3
"""Data of Chapter 2 (Separation and Polyhedra).

Writes, in book/figures:
  separation-data.tex        macros for the numbers quoted in the chapter
  separation-classes-a.dat   points of the first class (figure of the hulls)
  separation-classes-b.dat   points of the second class
  separation-hull-a.dat      vertices of the hull of the first class (closed)
  separation-hull-b.dat      vertices of the hull of the second class (closed)

Every worked example of the chapter is recomputed here and checked by an
assertion, so that a number typed in the text cannot drift from the
mathematics.  NumPy only; the random generator is seeded.
"""
import itertools
import pathlib

import numpy as np

OUT = pathlib.Path(__file__).resolve().parent.parent / "book" / "figures"
macros = []


def macro(name, value):
    macros.append("\\newcommand{\\sep%s}{%s}" % (name, value))


def fmt(x, digits=2):
    s = "%.*f" % (digits, x)
    return "0.%s" % ("0" * digits) if float(s) == 0 else s


# ---------------------------------------------------------------------
# 1. A point and a box (theorem on the separation of a point)
# ---------------------------------------------------------------------
lo, hi = np.array([0.0, 0.0]), np.array([2.0, 1.0])
z = np.array([4.0, 3.0])
p = np.clip(z, lo, hi)                       # projection on the box
a = z - p
corners = np.array(list(itertools.product(*zip(lo, hi))))
assert np.allclose(p, [2, 1]) and np.allclose(a, [2, 2])
assert np.isclose((corners @ a).max(), a @ p) and np.isclose(a @ p, 6)
assert np.isclose(a @ z, 14) and np.isclose(a @ a, 8)

# ---------------------------------------------------------------------
# 2. The unit disc and the half-plane x1 + x2 >= 4 (strict separation)
# ---------------------------------------------------------------------
cstar = np.array([1.0, 1.0]) / np.sqrt(2)
dstar = np.array([2.0, 2.0])
gap = np.linalg.norm(dstar - cstar)
assert np.isclose(gap, 2 * np.sqrt(2) - 1)
# brute-force check that no pair of points is closer
th = np.linspace(0, 2 * np.pi, 2001)
circle = np.c_[np.cos(th), np.sin(th)]
s = np.linspace(-6, 10, 3201)
line = np.c_[s, 4 - s]
dmin = np.sqrt(((circle[:, None, :] - line[None, :, :]) ** 2).sum(-1)).min()
assert dmin >= gap - 1e-9 and dmin <= gap + 1e-3
mid = (cstar + dstar) / 2
macro("DiscPoint", fmt(cstar[0]))
macro("DiscGap", fmt(gap))
macro("DiscMid", fmt(mid[0]))
macro("DiscLevel", fmt(2 * mid[0]))          # the line x1 + x2 = level

# ---------------------------------------------------------------------
# 3. Two classes of points, their hulls and the closest points
# ---------------------------------------------------------------------
rng = np.random.default_rng(20261224)
A = np.round(rng.normal([1.6, 3.2], 0.75, size=(14, 2)), 1)
B = np.round(rng.normal([4.6, 1.3], 0.75, size=(14, 2)), 1)


def hull(points):
    """Vertices of the convex hull, counter-clockwise (monotone chain)."""
    pts = sorted(set(map(tuple, points)))

    def half(seq):
        h = []
        for q in seq:
            while len(h) >= 2 and (
                (h[-1][0] - h[-2][0]) * (q[1] - h[-2][1])
                - (h[-1][1] - h[-2][1]) * (q[0] - h[-2][0])
            ) <= 0:
                h.pop()
            h.append(q)
        return h

    lower, upper = half(pts), half(pts[::-1])
    return np.array(lower[:-1] + upper[:-1])


def closest_on_segment(q, u, v):
    w = v - u
    t = np.clip(((q - u) @ w) / (w @ w), 0.0, 1.0)
    return u + t * w


def closest_points(HA, HB):
    """Closest points of two disjoint convex polygons: the minimum is
    attained with a vertex of one polygon and a point of an edge of the
    other one."""
    best = (np.inf, None, None)
    for P, Q, swap in ((HA, HB, False), (HB, HA, True)):
        for q in P:
            for i in range(len(Q)):
                r = closest_on_segment(q, Q[i], Q[(i + 1) % len(Q)])
                d = np.linalg.norm(q - r)
                if d < best[0] - 1e-12:
                    best = (d, r, q) if swap else (d, q, r)
    return best


HA, HB = hull(A), hull(B)
margin, ca, cb = closest_points(HA, HB)
w = cb - ca                                   # normal of the separating line
beta = w @ (ca + cb) / 2
assert margin > 0.5
assert (A @ w).max() <= w @ ca + 1e-9 and (B @ w).min() >= w @ cb - 1e-9
assert np.isclose(w @ cb - w @ ca, margin ** 2)

np.savetxt(OUT / "separation-classes-a.dat", A, fmt="%.1f")
np.savetxt(OUT / "separation-classes-b.dat", B, fmt="%.1f")
np.savetxt(OUT / "separation-hull-a.dat", np.r_[HA, HA[:1]], fmt="%.1f")
np.savetxt(OUT / "separation-hull-b.dat", np.r_[HB, HB[:1]], fmt="%.1f")
macro("ClassCount", "%d" % len(A))
macro("ClassAx", fmt(ca[0], 3))
macro("ClassAy", fmt(ca[1], 3))
macro("ClassBx", fmt(cb[0], 3))
macro("ClassBy", fmt(cb[1], 3))
macro("ClassDist", fmt(margin))
macro("ClassHalf", fmt(margin / 2))
# the separating line through the middle, as two points far apart
t = np.array([-w[1], w[0]]) / np.linalg.norm(w)
m = (ca + cb) / 2
for name, q in (("LineP", m - 6 * t), ("LineQ", m + 6 * t)):
    macro(name, "(%.3f,%.3f)" % (q[0], q[1]))

# ---------------------------------------------------------------------
# 4. Farkas' lemma: the cone generated by (1,0) and (1,1)
# ---------------------------------------------------------------------
G = np.array([[1.0, 1.0], [0.0, 1.0]])        # columns (1,0) and (1,1)
x = np.linalg.solve(G, [3.0, 1.0])
assert np.allclose(x, [2, 1]) and (x >= 0).all()
x = np.linalg.solve(G, [1.0, 2.0])
assert np.allclose(x, [-1, 2])                # no non-negative solution
y = np.array([1.0, -1.0])
assert (G.T @ y >= 0).all() and y @ np.array([1.0, 2.0]) == -1
# Gale's form: x <= 1 and -x <= -2 has no solution
Ag, bg, yg = np.array([[1.0], [-1.0]]), np.array([1.0, -2.0]), np.ones(2)
assert np.allclose(Ag.T @ yg, 0) and bg @ yg == -1

# ---------------------------------------------------------------------
# 5. The polygon x1 >= 0, x2 >= 0, x1 + x2 <= 4, x1 + 3 x2 <= 6
# ---------------------------------------------------------------------
Ap = np.array([[-1.0, 0], [0, -1], [1, 1], [1, 3]])
bp = np.array([0.0, 0, 4, 6])
basic, vertices = [], []
for i, j in itertools.combinations(range(4), 2):
    M = Ap[[i, j]]
    if abs(np.linalg.det(M)) < 1e-12:
        continue
    q = np.linalg.solve(M, bp[[i, j]])
    basic.append(q)
    if (Ap @ q <= bp + 1e-9).all():
        vertices.append(q)
basic, vertices = np.round(basic, 9), np.round(vertices, 9)
assert len(basic) == 6 and len(vertices) == 4
assert {tuple(v) for v in vertices} == {(0, 0), (4, 0), (3, 1), (0, 2)}
assert {tuple(v) for v in basic} - {tuple(v) for v in vertices} == {
    (0, 4), (6, 0)}
# the linear function <c,x> with c = (1,2) is largest at (3,1)
c = np.array([1.0, 2.0])
assert np.allclose(0.5 * Ap[2] + 0.5 * Ap[3], c)
assert np.allclose(sorted(vertices @ c), [0, 4, 4, 5])
# projection on the first axis (Fourier-Motzkin): the interval [0,4]
assert vertices[:, 0].min() == 0 and vertices[:, 0].max() == 4

# ---------------------------------------------------------------------
# 6. Minkowski's theorem in the triangle (0,0), (4,0), (0,4)
# ---------------------------------------------------------------------
T = np.array([[0.0, 0], [4, 0], [0, 4]])
lam = np.array([0.5, 0.25, 0.25])
assert np.allclose(lam @ T, [1, 1]) and np.isclose(lam.sum(), 1)

# ---------------------------------------------------------------------
# 7. The unbounded polyhedron x1 >= 0, x2 >= 0, x2 - x1 <= 1
# ---------------------------------------------------------------------
Au = np.array([[-1.0, 0], [0, -1], [-1, 1]])
bu = np.array([0.0, 0, 1])
V = np.array([[0.0, 0], [0, 1]])
Rr = np.array([[1.0, 0], [1, 1]])
pts = rng.uniform(-1, 6, size=(4000, 2))
for q in pts:
    inside = (Au @ q <= bu + 1e-12).all()
    if q[1] <= 1:
        lam1, mu = q[1], np.array([q[0], 0.0])
    else:
        lam1, mu = 1.0, np.array([q[0] - q[1] + 1, q[1] - 1])
    rep = (1 - lam1) * V[0] + lam1 * V[1] + mu @ Rr
    assert np.allclose(rep, q)
    assert inside == (0 <= lam1 <= 1 and (mu >= -1e-12).all())
# the point (3, 2.5) of the figure
q = np.array([3.0, 2.5])
assert np.allclose(V[1] + 1.5 * Rr[0] + 1.5 * Rr[1], q)

# ---------------------------------------------------------------------
# 8. The image of the positive semidefinite cone that is not closed
# ---------------------------------------------------------------------
for e in (1.0, 0.1, 0.01):
    X = np.array([[e, 1.0], [1.0, 1.0 / e]])
    assert np.linalg.eigvalsh(X).min() >= -1e-9

(OUT / "separation-data.tex").write_text(
    "% written by tools/separation_data.py -- do not edit\n"
    + "\n".join(macros) + "\n")
print("\n".join(macros))
