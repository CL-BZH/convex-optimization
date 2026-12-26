#!/usr/bin/env python3
"""Numbers quoted in Chapter 3 (Convex Functions) and its solutions.

Writes book/figures/functions-data.tex (macros \\functions...).  Every
inequality that the chapter states about these numbers is asserted here,
and the main theorems are tested on random data (seeded).  NumPy only.
"""
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "book", "figures", "functions-data.tex")
rng = np.random.default_rng(3)
macros = []


def put(name, value, digits=4):
    macros.append("\\newcommand{\\functions%s}{%.*f}" % (name, digits, value))


# --- Jensen: arithmetic and geometric means of 1, 4, 16 --------------------
pts = np.array([1.0, 4.0, 16.0])
wts = np.array([0.5, 0.25, 0.25])
arith = float(wts @ pts)
geo = float(np.exp(wts @ np.log(pts)))
assert abs(arith - 5.5) < 1e-12 and abs(geo - 2 * np.sqrt(2)) < 1e-12
assert geo <= arith
put("Geo", geo, 3)
put("LogArith", np.log(arith), 4)
put("MeanLog", float(wts @ np.log(pts)), 4)

# --- continuity theorem on f(x) = 1/x at x0 = 1 ----------------------------
M = max(1.0, 1 / 0.5, 1 / 1.5)
low = 2 * 1.0 - M
K = 2 * (M - low) / 0.5
true_K = 1 / 0.75 ** 2
assert M == 2.0 and low == 0.0 and K == 8.0 and true_K <= K
put("InvTrueLip", true_K, 3)

# --- logistic loss l(z) = log(1 + e^z) --------------------------------------


def ell(z):
    return np.log1p(np.exp(z))


def sig(z):
    return 1 / (1 + np.exp(-z))


put("LogTwo", np.log(2.0))
put("EllTwo", ell(2.0))
put("EllTangent", np.log(2.0) + 0.5 * 2)
put("SigTwo", sig(2.0))
put("EllMonotone", (sig(2.0) - 0.5) * 2)
put("EllUpper", np.log(2.0) + 1 + 0.125 * 4)
put("EllGradGap", sig(2.0) - 0.5)
put("EllGradGapSq", (sig(2.0) - 0.5) ** 2)
put("EllCoco", 4 * (sig(2.0) - 0.5) ** 2)
# three digits: 1.6931 + 2 * 0.3808^2, with the rounded numbers of the text,
# is 1.98312, and the exact value is 1.98316
put("EllLower", np.log(2.0) + 1 + 2 * (sig(2.0) - 0.5) ** 2, 3)
assert ell(2.0) >= np.log(2.0) + 1
assert ell(2.0) <= np.log(2.0) + 1 + 0.125 * 4
assert ell(2.0) >= np.log(2.0) + 1 + 2 * (sig(2.0) - 0.5) ** 2
assert (sig(2.0) - 0.5) * 2 >= 4 * (sig(2.0) - 0.5) ** 2
assert sig(2.0) - 0.5 <= 0.25 * 2

# --- Kullback-Leibler divergence --------------------------------------------


def kl(p, q):
    return float(np.sum(p * np.log(p / q)))


p1, q1 = np.array([0.5, 0.5]), np.array([0.25, 0.75])
p2, q2 = np.array([0.9, 0.1]), np.array([0.5, 0.5])
pm, qm = (p1 + p2) / 2, (q1 + q2) / 2
put("KLone", kl(p1, q1))
put("KLtwo", kl(p2, q2))
put("KLmid", kl(pm, qm))
put("KLavg", (kl(p1, q1) + kl(p2, q2)) / 2)
assert kl(pm, qm) <= (kl(p1, q1) + kl(p2, q2)) / 2
assert np.allclose(pm, [0.7, 0.3]) and np.allclose(qm, [0.375, 0.625])

# --- perspective of the square ----------------------------------------------
put("PerspMid", 4 / 1.5, 3)
assert 4 / 1.5 <= (1 / 1 + 9 / 2) / 2

# --- log-sum-exp in R^3 at x = (0, log 2, log 3) ------------------------------
x = np.array([0.0, np.log(2.0), np.log(3.0)])
p = np.exp(x) / np.exp(x).sum()
assert np.allclose(p, [1 / 6, 1 / 3, 1 / 2])
H = np.diag(p) - np.outer(p, p)
h = np.array([1.0, 0.0, -1.0])
assert abs(h @ H @ h - 5 / 9) < 1e-12
assert np.linalg.eigvalsh(H).min() > -1e-12

# --- the partial minimum of x^2 + xy + y^2 -----------------------------------
for xx in np.linspace(-3, 3, 13):
    yy = np.linspace(-4, 4, 80001)
    assert abs(np.min(xx ** 2 + xx * yy + yy ** 2) - 0.75 * xx ** 2) < 1e-7

# --- the quadratic with Q = [[2, 1], [1, 2]] ---------------------------------
Q = np.array([[2.0, 1.0], [1.0, 2.0]])
assert np.allclose(np.linalg.eigvalsh(Q), [1, 3])
# figure of the level curves: one gradient step with the step size 1/L
x0 = np.array([1.0, 0.0])
x1 = x0 - Q @ x0 / 3
assert np.allclose(-Q @ x0, [-2, -1]) and np.allclose(x1, [1 / 3, -1 / 3])
assert abs(0.5 * x0 @ Q @ x0 - 1) < 1e-12
assert abs(0.5 * x1 @ Q @ x1 - 1 / 9) < 1e-12
for lev in (1 / 9, 4 / 9, 1, 16 / 9):
    for axis, lam in (([1.0, -1.0], 1.0), ([1.0, 1.0], 3.0)):
        e = np.array(axis) / np.sqrt(2) * np.sqrt(2 * lev / lam)
        assert abs(0.5 * e @ Q @ e - lev) < 1e-12

# --- ridge exercise -----------------------------------------------------------
A = np.array([[1.0, 1.0], [1.0, -1.0], [0.0, 1.0]])
b = np.array([1.0, 1.0, 3.0])
assert np.allclose(A.T @ A, np.diag([2.0, 3.0]))
xs = np.linalg.solve(A.T @ A + np.eye(2), A.T @ b)
assert np.allclose(xs, [2 / 3, 3 / 4])


def ridge(v):
    return 0.5 * np.sum((A @ v - b) ** 2) + 0.5 * np.sum(v ** 2)


fs = ridge(xs)
assert abs(fs - 89 / 24) < 1e-12
assert abs(ridge(np.zeros(2)) - 5.5) < 1e-12
put("RidgeMin", fs, 4)
put("RidgeGap", 5.5 - fs, 4)
put("RidgeLow", 1.5 * float(xs @ xs), 4)
put("RidgeUp", 2.0 * float(xs @ xs), 4)
assert 1.5 * xs @ xs <= 5.5 - fs <= 2.0 * xs @ xs

# --- random tests of the theorems of the chapter ------------------------------
for _ in range(2000):
    n = 3
    B = rng.normal(size=(n, n))
    Qr = B.T @ B + 0.1 * np.eye(n)
    ev = np.linalg.eigvalsh(Qr)
    m, L = ev[0], ev[-1]
    u, v = rng.normal(size=n), rng.normal(size=n)
    t = rng.uniform()
    f = lambda w: 0.5 * w @ Qr @ w
    g = lambda w: Qr @ w
    z = (1 - t) * u + t * v
    d2 = np.sum((u - v) ** 2)
    tol = 1e-9
    # strong convexity (definition) and smoothness (three forms)
    assert f(z) <= (1 - t) * f(u) + t * f(v) - 0.5 * m * t * (1 - t) * d2 + tol
    gap = f(v) - f(u) - g(u) @ (v - u)
    dg = g(v) - g(u)
    assert 0.5 * m * d2 - tol <= gap <= 0.5 * L * d2 + tol
    assert gap >= dg @ dg / (2 * L) - tol
    assert dg @ (v - u) >= dg @ dg / L - tol
    # the inequality of the last exercise
    assert dg @ (v - u) >= m * L / (m + L) * d2 + dg @ dg / (m + L) - tol
    # log-sum-exp: convexity, and smoothness with L = 1
    lse = lambda w: np.log(np.sum(np.exp(w)))
    sm = lambda w: np.exp(w) / np.sum(np.exp(w))
    assert lse(z) <= (1 - t) * lse(u) + t * lse(v) + tol
    assert lse(v) >= lse(u) + sm(u) @ (v - u) - tol
    # perspective of the square and of -log; joint convexity of KL
    a1, a2 = rng.uniform(0.1, 3, size=2)
    y1, y2 = rng.normal(size=2)
    am, ym = (1 - t) * a1 + t * a2, (1 - t) * y1 + t * y2
    assert ym ** 2 / am <= (1 - t) * y1 ** 2 / a1 + t * y2 ** 2 / a2 + tol
    P1, P2 = rng.dirichlet(np.ones(4)), rng.dirichlet(np.ones(4))
    Q1, Q2 = rng.dirichlet(np.ones(4)), rng.dirichlet(np.ones(4))
    assert kl((1 - t) * P1 + t * P2, (1 - t) * Q1 + t * Q2) <= (
        (1 - t) * kl(P1, Q1) + t * kl(P2, Q2) + tol)

# Huber function as a partial minimum (exercise)
for xx in np.linspace(-4, 4, 81):
    yy = np.linspace(-6, 6, 240001)
    val = np.min(np.abs(yy) + 0.5 * (xx - yy) ** 2)
    hub = 0.5 * xx ** 2 if abs(xx) <= 1 else abs(xx) - 0.5
    assert abs(val - hub) < 1e-6

with open(OUT, "w") as fh:
    fh.write("% generated by tools/functions_data.py -- do not edit\n")
    fh.write("\n".join(macros) + "\n")
print("\n".join(macros))
