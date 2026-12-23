#!/usr/bin/env python3
"""Numbers and figure data of Chapter 5 (Conjugate Functions).

Writes book/figures/conjugates-data.tex (macros for the numbers quoted in
the text and in the captions) and book/figures/conjugates-biconjugate.dat
(a biconjugate computed on a grid).  NumPy only; the only random numbers
come from a seeded generator.
"""
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "..", "book", "figures")
macros = []


def macro(name, value, digits=3):
    """Record \\conj<name> as a number rounded to `digits` decimals."""
    text = f"{value:.{digits}f}"
    if float(text) == 0.0:          # no "-0.000"
        text = f"{0.0:.{digits}f}"
    macros.append(f"\\newcommand{{\\conj{name}}}{{{text}}}")


def lse(x):
    """log(sum(exp(x))), computed without overflow."""
    top = np.max(x)
    return top + np.log(np.sum(np.exp(x - top)))


def softmax(x):
    w = np.exp(x - np.max(x))
    return w / np.sum(w)


def negent(p):
    """sum p_i log p_i with 0 log 0 = 0."""
    q = p[p > 0]
    return float(np.sum(q * np.log(q)))


# --- the exponential: f(x) = e^x, slope g = 2 ---------------------------
g = 2.0
macro("ExpPoint", np.log(g))
macro("ExpValue", g * np.log(g) - g)
macro("ExpIntercept", -(g * np.log(g) - g))
xs = np.linspace(-20, 5, 2_000_001)
assert abs(np.max(g * xs - np.exp(xs)) - (g * np.log(g) - g)) < 1e-9

# --- the quadratic example ----------------------------------------------
Q = np.array([[2.0, 1.0], [1.0, 2.0]])
b = np.array([1.0, 0.0])
gq = np.array([3.0, 1.0])
xq = np.linalg.solve(Q, gq - b)
assert np.allclose(xq, [1.0, 0.0])
fq = 0.5 * xq @ Q @ xq + b @ xq
assert abs((gq @ xq - fq) - 1.0) < 1e-12
assert abs(0.5 * (gq - b) @ np.linalg.solve(Q, gq - b) - 1.0) < 1e-12
eig = np.linalg.eigvalsh(Q)
assert np.allclose(eig, [1.0, 3.0])

# --- Young's inequality: alpha = 3, beta = 3/2 --------------------------
al, be = 3.0, 1.5
x, gy = 2.0, 1.5
# four decimals: the rounded terms then add up to the rounded sum
macro("YoungA", abs(x) ** al / al, 4)
macro("YoungB", abs(gy) ** be / be, 4)
macro("YoungSum", abs(x) ** al / al + abs(gy) ** be / be, 4)
assert abs(round(abs(x) ** al / al, 4) + round(abs(gy) ** be / be, 4)
           - round(abs(x) ** al / al + abs(gy) ** be / be, 4)) < 1e-9
assert x * gy <= abs(x) ** al / al + abs(gy) ** be / be
ge = x ** (al - 1)                      # the slope of equality, 4
macro("YoungEqB", ge ** be / be, 4)
assert abs(x * ge - (x ** al / al + ge ** be / be)) < 1e-12

# --- the shifted, scaled square -----------------------------------------
t = 2.0
bs = np.array([1.0, 1.0])
gs = np.array([1.0, 0.0])
xsq = bs + t * gs
assert abs((gs @ xsq - np.sum((xsq - bs) ** 2) / (2 * t))
           - (t / 2 * gs @ gs + gs @ bs)) < 1e-12

# --- the double well: a biconjugate on a grid ---------------------------
xg = np.linspace(-3.0, 3.0, 6001)
fg = (xg ** 2 - 1.0) ** 2
slopes = np.linspace(-60.0, 60.0, 12001)
fstar = np.array([np.max(s * xg - fg) for s in slopes])
xout = np.linspace(-1.6, 1.6, 33)
fss = np.array([np.max(slopes * x0 - fstar) for x0 in xout])
claim = np.where(np.abs(xout) <= 1.0, 0.0, (xout ** 2 - 1.0) ** 2)
err = float(np.max(np.abs(fss - claim)))
assert err < 1e-3            # the caption quotes this tolerance
with open(os.path.join(FIG, "conjugates-biconjugate.dat"), "w") as out:
    out.write("x fss\n")
    for x0, v in zip(xout, fss):
        out.write(f"{x0:.4f} {max(v, 0.0):.4f}\n")
macro("WellStarOne", float(np.max(1.0 * xg - fg)))   # f*(1)

# --- support function of an ellipse -------------------------------------
qd = np.array([4.0, 1.0])
ge2 = np.array([1.0, 1.0])
sig = float(np.sqrt(np.sum(qd * ge2 ** 2)))
xe = qd * ge2 / sig
macro("EllSupport", sig)
macro("EllXone", xe[0])
macro("EllXtwo", xe[1])
assert abs(np.sum(xe ** 2 / qd) - 1.0) < 1e-12 and abs(ge2 @ xe - sig) < 1e-12
ang = np.linspace(0, 2 * np.pi, 200001)
assert np.max(2 * np.cos(ang) + np.sin(ang)) <= sig + 1e-12

# --- squared l1 norm ------------------------------------------------------
gn = np.array([3.0, -1.0])
xn = np.array([3.0, 0.0])
assert abs((gn @ xn - 0.5 * np.sum(np.abs(xn)) ** 2)
           - 0.5 * np.max(np.abs(gn)) ** 2) < 1e-12

# --- entropy and log-sum-exp ----------------------------------------------
xe3 = np.array([1.0, 2.0, 3.0])
p = softmax(xe3)
macro("Lse", lse(xe3))
macro("SoftA", p[0])
macro("SoftB", p[1])
macro("SoftC", p[2])
# four decimals: the rounded terms then add up to the rounded sum
macro("LseFour", lse(xe3), 4)
macro("NegentSoft", negent(p), 4)
macro("InnerSoft", xe3 @ p, 4)
assert abs(round(float(xe3 @ p), 4) - round(negent(p), 4)
           - round(float(lse(xe3)), 4)) < 1e-9
assert abs(xe3 @ p - negent(p) - lse(xe3)) < 1e-12
u = np.ones(3) / 3
macro("UnifValue", xe3 @ u - negent(u))
macro("LogThree", np.log(3.0))
macro("MaxPlusLog", 3.0 + np.log(3.0))
assert 3.0 <= lse(xe3) <= 3.0 + np.log(3.0)
tau = 0.5
macro("LseCold", tau * lse(xe3 / tau))
macro("ColdBound", 3.0 + tau * np.log(3.0))

# --- softplus and the binary entropy --------------------------------------
x1 = 1.0
s1 = 1.0 / (1.0 + np.exp(-x1))
macro("Sigmoid", s1)
macro("Softplus", np.log1p(np.exp(x1)))
macro("BinEnt", s1 * np.log(s1) + (1 - s1) * np.log(1 - s1))
macro("SoftplusLower", 0.5 + np.log(2.0))   # g x - f*(g) at g = 1/2
assert np.log1p(np.exp(x1)) >= 0.5 + np.log(2.0)
assert abs(s1 * x1 - np.log1p(np.exp(x1))
           - (s1 * np.log(s1) + (1 - s1) * np.log(1 - s1))) < 1e-12

# --- Huber: |.| box (1/2)(.)^2 at x = 3 -----------------------------------
ys = np.linspace(-10, 10, 2_000_001)
assert abs(np.min(np.abs(ys) + 0.5 * (3.0 - ys) ** 2) - 2.5) < 1e-9
assert abs(np.min(np.abs(ys) + 0.5 * (0.5 - ys) ** 2) - 0.125) < 1e-9

# --- conjugate of x^2/2 + |x| at g = 3 ------------------------------------
assert abs(np.max(3.0 * ys - 0.5 * ys ** 2 - np.abs(ys)) - 2.0) < 1e-9

# --- the infimum that is not attained: 1 / (4 (u - g)), g = 0 --------------
for name, uu in (("GapOne", 1.0), ("GapTen", 10.0), ("GapHundred", 100.0)):
    w = 0.0 - uu
    xr = np.linspace(0.0, 4.0 / w ** 2, 400001)
    val = float(np.max(w * xr + np.sqrt(xr)))        # h*(g - u)
    assert abs(val - 1.0 / (4.0 * uu)) < 1e-9
    macro(name, val, 4)

# --- softmax is 1-Lipschitz from the max norm to the l1 norm ---------------
rng = np.random.default_rng(5)
worst = 0.0
for _ in range(20000):
    n = int(rng.integers(2, 7))
    a = rng.normal(scale=3.0, size=n)
    c = a + rng.normal(scale=rng.choice([0.01, 0.3, 3.0]), size=n)
    ratio = np.sum(np.abs(softmax(a) - softmax(c))) / np.max(np.abs(a - c))
    worst = max(worst, float(ratio))
assert worst <= 1.0
macro("SoftmaxRatio", worst)
# two coordinates, x = (s, -s): the ratio tends to 1 as s -> 0
sm = 1e-3
ratio0 = np.sum(np.abs(softmax(np.array([sm, -sm])) - 0.5)) / sm
macro("SoftmaxSmall", float(ratio0), 4)

# --- Pinsker ---------------------------------------------------------------
pp = np.array([0.5, 0.3, 0.2])
qq = np.array([0.2, 0.3, 0.5])
kl = float(np.sum(pp * np.log(pp / qq)))
macro("PinskerKL", kl)
macro("PinskerLone", float(np.sum(np.abs(pp - qq))), 1)
macro("PinskerBound", 0.5 * float(np.sum(np.abs(pp - qq))) ** 2, 2)
assert kl >= 0.5 * np.sum(np.abs(pp - qq)) ** 2

# --- x^4/4: the derivative of the conjugate is not Lipschitz ---------------
gsm = 1e-3
macro("QuarticRatio", abs(gsm) ** (1 / 3) / gsm, 0)

with open(os.path.join(FIG, "conjugates-data.tex"), "w") as out:
    out.write("% generated by tools/conjugates_data.py -- do not edit\n")
    out.write("\n".join(macros) + "\n")
print("\n".join(macros))
