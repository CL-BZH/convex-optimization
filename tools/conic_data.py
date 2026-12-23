#!/usr/bin/env python3
"""Numbers of Chapter 8 (Fenchel Duality and Conic Programs).

Writes book/figures/conic-data.tex (macros for the decimal numbers quoted
in the text) after checking, by independent computations, every worked
example of the chapter and of its exercises.  NumPy only; the only random
numbers come from a seeded generator.
"""
import itertools
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "..", "book", "figures")
macros = []
rng = np.random.default_rng(8)


def macro(name, value, digits=3):
    """Record \\conic<name> as a number rounded to `digits` decimals."""
    text = f"{value:.{digits}f}"
    if float(text) == 0.0:          # no "-0.000"
        text = f"{0.0:.{digits}f}"
    macros.append(f"\\newcommand{{\\conic{name}}}{{{text}}}")


def is_psd(a, tol=1e-10):
    return bool(np.min(np.linalg.eigvalsh(a)) >= -tol)


# --- a first Fenchel pair: f = x^2/2, h = (z-2)^2/2, M = 1 -----------------
xs = np.linspace(-6, 8, 1_400_001)
phi = 0.5 * xs**2 + 0.5 * (xs - 2) ** 2
psi = 2 * xs - xs**2
assert abs(phi.min() - 1.0) < 1e-9 and abs(xs[phi.argmin()] - 1.0) < 1e-4
assert abs(psi.max() - 1.0) < 1e-9 and abs(xs[psi.argmax()] - 1.0) < 1e-4
# conjugates on a grid: f*(0.4) = 0.08, h*(-0.4) = -0.72, psi(0.4) = 0.64
assert abs(np.max(0.4 * xs - 0.5 * xs**2) - 0.08) < 1e-9
assert abs(np.max(-0.4 * xs - 0.5 * (xs - 2) ** 2) + 0.72) < 1e-9
assert abs((2 * 0.4 - 0.4**2) - 0.64) < 1e-12

# --- the pitfall: f = -sqrt(x) on x >= 0, h = indicator of (-inf, 0] --------
xp = np.linspace(0, 50, 5_000_001)
for y in (-0.5, -1.0, -10.0):
    assert abs(np.max(y * xp + np.sqrt(xp)) - (-1 / (4 * y))) < 1e-6
for y, val in ((-10, -0.025), (-100, -0.0025), (-1000, -0.00025)):
    assert abs(1 / (4 * y) - val) < 1e-15

# --- norm minimisation: M = (2,1)^T, b = (1,3), Euclidean norm --------------
M = np.array([[2.0], [1.0]])
b = np.array([1.0, 3.0])
xn = np.linalg.lstsq(M, b, rcond=None)[0]
assert np.allclose(xn, [1.0])
res = M @ xn - b
dist = np.linalg.norm(res)
yn = -res / dist
assert np.allclose(M.T @ yn, 0) and abs(np.linalg.norm(yn) - 1) < 1e-12
assert abs(b @ yn - dist) < 1e-12 and abs(dist - np.sqrt(5)) < 1e-12
macro("NormDist", dist)
macro("NormYone", yn[0])
macro("NormYtwo", yn[1])

# --- ridge regression: a = (1,2), b = (1,3), lambda = 1 ---------------------
Mr = np.array([[1.0], [2.0]])
br = np.array([1.0, 3.0])
xr = np.linalg.solve(Mr.T @ Mr + np.eye(1), Mr.T @ br)
assert np.allclose(xr, [7 / 6])
yr = br - Mr @ xr
assert np.allclose(yr, [-1 / 6, 2 / 3]) and np.allclose(Mr.T @ yr, xr)
prim = 0.5 * np.sum((Mr @ xr - br) ** 2) + 0.5 * np.sum(xr**2)
dual = -0.5 * yr @ yr + br @ yr - 0.5 * np.sum((Mr.T @ yr) ** 2)
assert abs(prim - 11 / 12) < 1e-12 and abs(dual - 11 / 12) < 1e-12

# --- the wedge and its dual --------------------------------------------------
gens = np.array([[1.0, 0.0], [1.0, 1.0]])
for _ in range(2000):
    y = rng.normal(size=2)
    in_dual = (y[0] >= 0) and (y[0] + y[1] >= 0)
    assert in_dual == bool(np.all(gens @ y >= 0))

# --- self-duality of the second-order cone (random test) ---------------------
for _ in range(2000):
    k = int(rng.integers(1, 5))
    v = rng.normal(size=k)
    tau = rng.normal()
    in_cone = np.linalg.norm(v) <= tau
    if in_cone:
        u = rng.normal(size=k)
        t = np.linalg.norm(u) + abs(rng.normal())
        assert v @ u + tau * t >= -1e-12
    else:
        test = (-v, np.linalg.norm(v)) if np.any(v) else (v, 1.0)
        witness = min(v @ test[0] + tau * test[1], tau)
        assert witness < 0

# --- a conic program on Q_3: min 3u1 + 4u2, t = 1 ----------------------------
th = np.linspace(0, 2 * np.pi, 2_000_001)
assert abs(np.min(3 * np.cos(th) + 4 * np.sin(th)) + 5) < 1e-9
xq = np.array([-0.6, -0.8, 1.0])
sq = np.array([3.0, 4.0, 5.0])
assert abs(sq @ xq) < 1e-12

# --- value not attained: min t - u1, u2 = 1 ----------------------------------
macro("UnattTen", np.sqrt(101.0) - 10.0, 4)
macro("UnattHundred", np.sqrt(10001.0) - 100.0, 4)
macro("UnattThree", np.sqrt(10.0) - 3.0, 2)
assert abs(np.sqrt(10.0) - 3.162) < 1e-3
for delta in (1.0, 0.4):
    u1 = (1 - delta**2) / (2 * delta)
    assert abs(np.sqrt(u1**2 + 1) - u1 - delta) < 1e-12
assert abs((1 - 0.4**2) / 0.8 - 1.05) < 1e-12

# --- the quadratic program in the plane --------------------------------------
Q = np.array([[2.0, 1.0], [1.0, 2.0]])
c = np.array([-8.0, -4.0])
G = np.array([[1.0, 1.0], [0.0, -1.0], [-1.0, 0.0]])
e = np.array([2.0, 0.0, 0.0])
assert np.allclose(np.linalg.eigvalsh(Q), [1.0, 3.0])
assert np.allclose(-np.linalg.solve(Q, c), [4.0, 0.0])
lam = np.array([4.0, 2.0, 0.0])
w = c + G.T @ lam
xqp = -np.linalg.solve(Q, w)
assert np.allclose(xqp, [2.0, 0.0])
Dval = -0.5 * w @ np.linalg.solve(Q, w) - e @ lam
fval = 0.5 * xqp @ Q @ xqp + c @ xqp
assert abs(Dval + 12) < 1e-12 and abs(fval + 12) < 1e-12
g1, g2 = np.meshgrid(np.linspace(0, 2, 801), np.linspace(0, 2, 801))
inside = g1 + g2 <= 2 + 1e-12
vals = 0.5 * (2 * g1**2 + 2 * g1 * g2 + 2 * g2**2) - 8 * g1 - 4 * g2
assert abs(np.min(vals[inside]) + 12) < 1e-9
# the level curves of the figure: f0 = -16 + d'Qd/2 around (4,0)
for level, radii in ((-15, (0.816, 1.414)), (-12, (1.633, 2.828)),
                     (-7, (2.449, 4.243))):
    dqd = 2 * (level + 16)
    assert abs(np.sqrt(dqd / 3) - radii[0]) < 1e-3
    assert abs(np.sqrt(dqd / 1) - radii[1]) < 1e-3

# --- the robust linear program -----------------------------------------------
xrob = np.array([6 / 11, 8 / 11])
assert abs(xrob[0] + 0.5 * np.linalg.norm(xrob) - 1) < 1e-12
assert abs(13 * xrob[0] + 4 * xrob[1] - 10) < 1e-12
v1, tau1 = np.array([-6.0, -8.0]), 10.0
assert np.allclose(0.5 * v1 + tau1 * np.array([-1.0, 0.0]), [-13, -4])
assert abs(np.linalg.norm(v1) - tau1) < 1e-12
g1, g2 = np.meshgrid(np.linspace(0, 1, 2001), np.linspace(0, 1, 2001))
feas = g1 + 0.5 * np.sqrt(g1**2 + g2**2) <= 1
best = np.max((13 * g1 + 4 * g2)[feas])
assert 9.98 < best <= 10 + 1e-9
macro("RobustXone", xrob[0])
macro("RobustXtwo", xrob[1])
macro("RobustViolation", 1 + 0.5 * np.sqrt(2))
aw = np.array([1.0, 0.0]) + 0.5 * np.array([1.0, 1.0]) / np.sqrt(2)
assert abs(aw @ np.ones(2) - (1 + 0.5 * np.sqrt(2))) < 1e-12
macro("RobustAone", aw[0])
macro("RobustAtwo", aw[1])
# end of the robust curve on x2 = 1 (used to draw the figure)
x1end = (8 - np.sqrt(28)) / 6
assert abs(x1end + 0.5 * np.hypot(x1end, 1) - 1) < 1e-12
assert abs(np.degrees(np.arctan2(1, x1end)) - 65.71) < 0.01

# --- a semidefinite program on a disc ----------------------------------------
A1 = np.array([[-1.0, 0.0], [0.0, 1.0]])
A2 = np.array([[0.0, -1.0], [-1.0, 0.0]])
ys = np.array([0.6, 0.8])
S = np.eye(2) - ys[0] * A1 - ys[1] * A2
X = np.array([[1.0, -2.0], [-2.0, 4.0]])
assert np.allclose(S, [[1.6, 0.8], [0.8, 0.4]]) and is_psd(S) and is_psd(X)
assert abs(np.sum(A1 * X) - 3) < 1e-12 and abs(np.sum(A2 * X) - 4) < 1e-12
assert abs(np.trace(X) - 5) < 1e-12 and np.allclose(X @ S, 0)
for _ in range(2000):
    y = rng.uniform(-1.5, 1.5, size=2)
    Sy = np.eye(2) - y[0] * A1 - y[1] * A2
    assert is_psd(Sy, 0.0) == (np.linalg.eigvalsh(Sy)[0] >= 0)
    assert (np.linalg.eigvalsh(Sy)[0] >= 0) == (np.linalg.norm(y) <= 1)
Xt = np.array([[2.0, -2.0], [-2.0, 5.0]])
assert np.min(np.linalg.eigvalsh(Xt)) > 0 and abs(np.sum(A1 * Xt) - 3) < 1e-12

# --- the largest eigenvalue ---------------------------------------------------
Sig = np.array([[2.0, 1.0], [1.0, 2.0]])
u1 = np.array([1.0, 1.0]) / np.sqrt(2)
Xe = np.outer(u1, u1)
assert abs(np.sum(Sig * Xe) - 3) < 1e-12
assert np.allclose((3 * np.eye(2) - Sig) @ Xe, 0)
assert abs(np.sum(Sig * np.eye(2) / 2) - 2) < 1e-12

# --- a duality gap -----------------------------------------------------------
for eps in (1.0, 0.1, 1e-3):
    Xg = np.array([[1 / (4 * eps), 0.5, 0.0], [0.5, eps, 0.0],
                   [0.0, 0.0, 0.0]])
    assert is_psd(Xg, 1e-9) and abs(2 * Xg[0, 1] + Xg[2, 2] - 1) < 1e-12
# with X22 = 0, feasibility forces X12 = 0 (random search for a violation)
for _ in range(2000):
    B = rng.normal(size=(3, 3))
    Xg = B @ B.T
    Xg[1, :] = 0.0
    Xg[:, 1] = 0.0
    assert is_psd(Xg, 1e-9)
    Xg[0, 1] = Xg[1, 0] = rng.normal()
    assert not is_psd(Xg, 1e-12) or abs(Xg[0, 1]) < 1e-9

# --- maximum cut --------------------------------------------------------------


def maxcut(W):
    n = len(W)
    best_cut = 0.0
    for signs in itertools.product((-1.0, 1.0), repeat=n):
        x = np.array(signs)
        best_cut = max(best_cut, 0.25 * W.sum() - 0.25 * x @ W @ x)
    return best_cut


J3 = np.ones((3, 3))
W3 = J3 - np.eye(3)
assert abs(maxcut(W3) - 2) < 1e-12
X3 = 1.5 * np.eye(3) - 0.5 * J3
assert is_psd(X3) and np.allclose(np.diag(X3), 1)
assert abs(np.sum(0.25 * W3 * X3) + 0.75) < 1e-12
y3 = -0.25 * np.ones(3)
assert is_psd(0.25 * W3 - np.diag(y3)) and abs(y3.sum() + 0.75) < 1e-12
assert np.allclose(X3 @ (0.25 * W3 - np.diag(y3)), 0)
z = np.array([[np.cos(a), np.sin(a)] for a in np.radians([90, 210, 330])])
assert np.allclose(z @ z.T, X3)
macro("CutRatio", 2 / 2.25)
# the complete graphs of the exercise
for n in range(2, 9):
    Wn = np.ones((n, n)) - np.eye(n)
    assert abs(np.linalg.eigvalsh(Wn)[0] + 1) < 1e-9
    bound = 0.25 * Wn.sum() + n / 4
    assert abs(bound - n * n / 4) < 1e-9
    assert abs(maxcut(Wn) - (n * n // 4)) < 1e-9
    Xn = (n / (n - 1)) * np.eye(n) - np.ones((n, n)) / (n - 1)
    assert is_psd(Xn) and np.allclose(np.diag(Xn), 1)
    assert abs(0.25 * Wn.sum() - np.sum(0.25 * Wn * Xn) - n * n / 4) < 1e-9

# --- Schur complement and the modelling rules (random tests) ------------------
for _ in range(3000):
    k, l = int(rng.integers(1, 4)), int(rng.integers(1, 4))
    B = rng.normal(size=(k, k))
    T = B @ B.T + 0.1 * np.eye(k)
    N = rng.normal(size=(k, l))
    B2 = rng.normal(size=(l, l))
    Z = B2 + B2.T
    Y = np.block([[T, N], [N.T, Z]])
    Th = Z - N.T @ np.linalg.solve(T, N)
    ev_y, ev_t = np.linalg.eigvalsh(Y)[0], np.linalg.eigvalsh(Th)[0]
    if min(abs(ev_y), abs(ev_t)) > 1e-8:
        assert (ev_y > 0) == (ev_t > 0)
    u, v = rng.normal(size=k), rng.normal(size=l)
    ut = u + np.linalg.solve(T, N @ v)
    lhs = np.concatenate([u, v]) @ Y @ np.concatenate([u, v])
    assert abs(lhs - (ut @ T @ ut + v @ Th @ v)) < 1e-7 * (1 + abs(lhs))
for _ in range(5000):
    k = int(rng.integers(1, 4))
    x = rng.normal(size=k)
    s, t = rng.normal(size=2) * 2
    left = (x @ x <= s * t) and s >= 0 and t >= 0
    right = np.linalg.norm(np.append(2 * x, s - t)) <= s + t
    if abs(x @ x - s * t) > 1e-9:
        assert left == right
    arrow = np.block([[t * np.eye(k), x[:, None]], [x[None, :], np.array([[t]])]])
    if abs(np.linalg.norm(x) - t) > 1e-9:
        assert (np.linalg.norm(x) <= t) == (np.linalg.eigvalsh(arrow)[0] >= 0)
    xi, ti = rng.normal(size=2) * 2
    m2 = np.array([[xi, 1.0], [1.0, ti]])
    if abs(xi * ti - 1) > 1e-9 and abs(xi) > 1e-9:
        assert (xi > 0 and 1 / xi <= ti) == (np.linalg.eigvalsh(m2)[0] >= 0)
# a convex quadratic as a second-order cone constraint
for _ in range(3000):
    n = int(rng.integers(1, 4))
    B = rng.normal(size=(n, n))
    Qr = B @ B.T if rng.random() < 0.7 else np.outer(B[0], B[0])
    lamq, U = np.linalg.eigh(Qr)
    R = (U * np.sqrt(np.clip(lamq, 0, None))) @ U.T
    assert np.allclose(R.T @ R, Qr, atol=1e-9)
    x, cq, t = rng.normal(size=n), rng.normal(size=n), rng.normal() * 3
    tq = 2 * (t - cq @ x)
    left = 0.5 * x @ Qr @ x + cq @ x <= t
    right = np.linalg.norm(np.append(2 * R @ x, 1 - tq)) <= 1 + tq
    if abs(0.5 * x @ Qr @ x + cq @ x - t) > 1e-8:
        assert left == right

# --- a sum of absolute values ---------------------------------------------------
bl = np.array([1.0, 2.0, 6.0])
grid = np.linspace(-5, 10, 150_001)
F = np.abs(grid[:, None] - bl[None, :]).sum(axis=1)
assert abs(F.min() - 5) < 1e-9 and abs(grid[F.argmin()] - 2) < 1e-3
yl = np.array([-1.0, 0.0, 1.0])
assert abs(yl.sum()) < 1e-12 and abs(bl @ yl - 5) < 1e-12

# --- exercises -------------------------------------------------------------------
# hinge: f = x^2/2, h = max(0, 1 - z), M = 2
ph = 0.5 * xs**2 + np.maximum(0, 1 - 2 * xs)
assert abs(ph.min() - 0.125) < 1e-9 and abs(xs[ph.argmin()] - 0.5) < 1e-4
yy = np.linspace(0, 1, 1_000_001)
ps = -2 * yy**2 + yy
assert abs(ps.max() - 0.125) < 1e-12 and abs(yy[ps.argmax()] - 0.25) < 1e-5
# Lasso: random instance, proximal gradient, then the dual relations
Ml = rng.normal(size=(6, 4))
bb = rng.normal(size=6)
lam_l = 0.8
xl = np.zeros(4)
step = 1 / np.linalg.norm(Ml, 2) ** 2
for _ in range(20000):
    zz = xl - step * Ml.T @ (Ml @ xl - bb)
    xl = np.sign(zz) * np.maximum(np.abs(zz) - step * lam_l, 0)
yl2 = bb - Ml @ xl
assert np.max(np.abs(Ml.T @ yl2)) <= lam_l + 1e-8
pl = 0.5 * np.sum((Ml @ xl - bb) ** 2) + lam_l * np.sum(np.abs(xl))
dl = bb @ yl2 - 0.5 * yl2 @ yl2
assert abs(pl - dl) < 1e-8
for j in range(4):
    if abs(xl[j]) > 1e-9:
        assert abs(Ml[:, j] @ yl2 - lam_l * np.sign(xl[j])) < 1e-7
# projection on a half-space: a = (3,1), g = (1,1), e = 2
a_, g_, e_ = np.array([3.0, 1.0]), np.array([1.0, 1.0]), 2.0
lam_s = max(0.0, (g_ @ a_ - e_) / (g_ @ g_))
xp_ = a_ - lam_s * g_
assert lam_s == 1.0 and np.allclose(xp_, [2.0, 0.0])
Dp = -0.5 * np.sum((lam_s * g_ - a_) ** 2) - e_ * lam_s
assert abs(Dp + 4) < 1e-12 and abs(0.5 * xp_ @ xp_ - a_ @ xp_ + 4) < 1e-12
assert abs(0.5 * np.sum((xp_ - a_) ** 2) - 1) < 1e-12
# the semidefinite program solved by hand
Xh, Sh = np.ones((2, 2)), np.array([[1.0, -1.0], [-1.0, 1.0]])
assert is_psd(Xh) and is_psd(Sh) and np.allclose(Xh @ Sh, 0)
# spectral norm as a matrix inequality
for _ in range(2000):
    k, l = int(rng.integers(1, 4)), int(rng.integers(1, 4))
    N = rng.normal(size=(k, l))
    t = abs(rng.normal()) * 2 + 1e-3
    big = np.block([[t * np.eye(k), N], [N.T, t * np.eye(l)]])
    if abs(np.linalg.norm(N, 2) - t) > 1e-8:
        assert (np.linalg.norm(N, 2) <= t) == (np.linalg.eigvalsh(big)[0] >= 0)

with open(os.path.join(FIG, "conic-data.tex"), "w") as out:
    out.write("% generated by tools/conic_data.py -- do not edit\n")
    out.write("\n".join(macros) + "\n")
print("\n".join(macros))
