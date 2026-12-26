"""Data of the figures and examples of Chapter 9 (Gradient Descent, Lower
Bounds, Acceleration).

Writes, in book/figures/:
  descent-data.tex        the numbers quoted in the chapter;
  descent-paths-*.dat     iterates on the quadratic x1^2/2 + 9 x2^2/2
                          (gradient method with three steps, accelerated
                          method);
  descent-nonconvex.dat   gradient method on x1^2/4 - cos(x2);
  descent-logistic.dat    logistic regression without ridge: gradient
                          method, backtracking, accelerated method, and
                          the proved bounds;
  descent-ridge.dat       logistic regression with ridge: gradient method,
                          accelerated method, and the proved bounds;
  descent-worst.dat       Nesterov's quadratic in dimension 101: gradient
                          method, accelerated method, conjugate gradient,
                          and the lower bound;
  descent-chain.dat       the strongly convex chain in dimension 100;
  descent-cg.dat          conjugate gradient on two quadratics in
                          dimension 60, and the Chebyshev bound;
  descent-monotone.dat    values along the accelerated method (not
                          monotone) and the gradient method.

Every bound proved in the chapter is asserted here on the run that is
plotted against it, and every run on a quadratic is compared with an
independent computation (closed form, or a linear solve).

Run from the repository root:  python3 tools/descent_data.py
"""
import math
from fractions import Fraction

import numpy as np

OUT = "book/figures/"
SCRIPT = "descent_data.py"
mac = {}
TOL = 1 + 1e-9


def group(n):
    """An integer in digits, with a thin space before each group of three
    when it has five digits or more."""
    return "%d" % n if n < 10000 else f"{n:,}".replace(",", "\\,")


def sci(v, d):
    """v as mantissa \\cdot 10^{exponent}, for use in math mode."""
    mant, ex = ("%%.%de" % d % v).split("e")
    return "%s\\cdot10^{%d}" % (mant, int(ex))


def cut(v, floor=1e-10):
    """Values below the floor are at the level of rounding errors, which
    depends on the machine: they are replaced by nan (not plotted)."""
    v = np.array(v, dtype=float)
    return np.where(v < floor, np.nan, v)


def write(name, header, cols):
    lines = [header]
    for row in zip(*cols):
        lines.append(" ".join("%.4e" % v for v in row))
    open(OUT + name, "w").write("\n".join(lines) + "\n")


def gradient_method(grad, x0, eta, K):
    """x_{k+1} = x_k - eta grad(x_k); returns [x_0, ..., x_K]."""
    xs = [np.array(x0, dtype=float)]
    for _ in range(K):
        xs.append(xs[-1] - eta * grad(xs[-1]))
    return xs


def backtracking(f, grad, x0, s, c, beta, K):
    """Armijo backtracking; returns the iterates and the steps."""
    xs, etas = [np.array(x0, dtype=float)], []
    for _ in range(K):
        x = xs[-1]
        g = grad(x)
        eta = s
        while f(x - eta * g) > f(x) - c * eta * (g @ g):
            eta *= beta
        etas.append(eta)
        xs.append(x - eta * g)
    return xs, etas


def accelerated(grad, x0, L, K, rule="root"):
    """Accelerated gradient method of the chapter; returns [x_0..x_K]."""
    x0 = np.array(x0, dtype=float)
    xs = [x0]
    y = x0.copy()
    t = 1.0
    for k in range(1, K + 1):
        x = y - grad(y) / L
        if rule == "root":
            tn = (1 + np.sqrt(1 + 4 * t * t)) / 2
        else:
            tn = (k + 2) / 2
        y = x + (t - 1) / tn * (x - xs[-1])
        xs.append(x)
        t = tn
    return xs


def accelerated_strong(grad, x0, L, m, K):
    """Constant momentum (1 - theta)/(1 + theta), theta = sqrt(m/L)."""
    th = np.sqrt(m / L)
    mom = (1 - th) / (1 + th)
    x0 = np.array(x0, dtype=float)
    xs = [x0]
    y = x0.copy()
    for _ in range(K):
        x = y - grad(y) / L
        y = x + mom * (x - xs[-1])
        xs.append(x)
    return xs


def dot(u, v):
    """Inner product with an exactly rounded sum: the result does not
    depend on the machine (the order of a BLAS summation does)."""
    return math.fsum(u * v)


def chain_matvec(diag, off):
    """v -> T v for the tridiagonal matrix with diagonal diag (a vector)
    and the constant off on the two neighbouring diagonals; elementwise
    operations only, so that the result is the same on every machine."""
    def mv(v):
        out = diag * v
        out[:-1] += off * v[1:]
        out[1:] += off * v[:-1]
        return out
    return mv


def conjugate_gradient(Q, b, x0, K):
    """Conjugate gradient for x'Qx/2 - b'x; returns [x_0..x_K].  Q is a
    matrix or a function v -> Qv.  The method amplifies rounding errors
    (it loses the orthogonality of the gradients), so every inner product
    is an exactly rounded sum: the run is then the same on every machine
    when v -> Qv is."""
    mv = Q if callable(Q) else (lambda v: Q @ v)
    x = np.array(x0, dtype=float)
    xs = [x.copy()]
    g = mv(x) - b
    d = -g
    for _ in range(K):
        gg = dot(g, g)
        if gg == 0:
            xs.append(x.copy())
            continue
        Qd = mv(d)
        tau = gg / dot(d, Qd)
        x = x + tau * d
        gn = g + tau * Qd
        om = dot(gn, gn) / gg
        d = -gn + om * d
        g = gn
        xs.append(x.copy())
    return xs


# ---- 1. the quadratic x1^2/2 + 9 x2^2/2 -------------------------------------
Qe = np.diag([1.0, 9.0])
me, Le = 1.0, 9.0
x0e = np.array([9.0, 1.0])
fe = lambda x: 0.5 * x @ Qe @ x
ge = lambda x: Qe @ x
Re = np.linalg.norm(x0e)
steps = {"a": 1 / Le, "b": 2 / (me + Le), "c": 0.23}
for key, eta in steps.items():
    K = 12 if key != "c" else 9
    xs = gradient_method(ge, x0e, eta, K)
    # independent computation: x_k = (I - eta Q)^k x_0
    for k, x in enumerate(xs):
        ref = np.array([(1 - eta * 1.0) ** k * 9.0, (1 - eta * 9.0) ** k])
        assert np.allclose(x, ref, rtol=1e-12, atol=1e-13)
    r = max(abs(1 - eta * me), abs(1 - eta * Le))
    if eta < 2 / Le:
        for k, x in enumerate(xs):
            assert np.linalg.norm(x) <= r ** k * Re * TOL
    write("descent-paths-%s.dat" % key, "k x1 x2 f",
          [range(len(xs)), [x[0] for x in xs], [x[1] for x in xs],
           [fe(x) for x in xs]])
mac["descentQuadR"] = "%.3f" % Re
mac["descentQuadFzero"] = "%.0f" % fe(x0e)
xa = gradient_method(ge, x0e, 1 / Le, 30)
xb = gradient_method(ge, x0e, 0.2, 30)
xc = gradient_method(ge, x0e, 0.23, 30)
# eta = 1/L: x_k = ((8/9)^k 9, 0) for k >= 1
mac["descentQuadAone"] = "%.0f" % xa[1][0]
assert abs(xa[1][0] - 8) < 1e-12 and abs(xa[1][1]) < 1e-15
mac["descentQuadAten"] = "%.3f" % xa[10][0]
mac["descentQuadAtenF"] = "%.3f" % fe(xa[10])
mac["descentQuadAtenBound"] = "%.3f" % (Le * Re ** 2 / (2 * 10))
assert fe(xa[10]) <= Le * Re ** 2 / 20
# eta = 2/(m+L) = 0.2: factors 0.8 and -0.8
mac["descentQuadBtenNorm"] = "%.3f" % np.linalg.norm(xb[10])
assert abs(np.linalg.norm(xb[10]) - 0.8 ** 10 * Re) < 1e-12
mac["descentQuadAtenNorm"] = "%.3f" % np.linalg.norm(xa[10])
mac["descentQuadFactA"] = "%.4f" % (1 - me / Le)
# eta = 0.23 > 2/L: second coordinate multiplied by 1 - 0.23*9 = -1.07
mac["descentQuadCfact"] = "%.2f" % (1 - 0.23 * 9)
mac["descentQuadCthirty"] = "%.2f" % xc[30][1]
mac["descentQuadCthirtyF"] = "%.1f" % fe(xc[30])
assert abs(xc[30][1] - (-1.07) ** 30) < 1e-9
mac["descentQuadTwoOverL"] = "%.4f" % (2 / Le)
# numbers of steps to divide the distance by 1000
kA = int(np.ceil(np.log(1000) / -np.log(1 - me / Le)))
kB = int(np.ceil(np.log(1000) / -np.log(0.8)))
mac["descentQuadStepsA"] = "%d" % kA
mac["descentQuadStepsB"] = "%d" % kB
assert (8 / 9) ** kA <= 1e-3 < (8 / 9) ** (kA - 1)
assert 0.8 ** kB <= 1e-3 < 0.8 ** (kB - 1)

# accelerated method on the same quadratic: path, and values not monotone
K = 40
xacc = accelerated(ge, x0e, Le, K)
xgd = gradient_method(ge, x0e, 1 / Le, K)
facc = np.array([fe(x) for x in xacc])
fgd = np.array([fe(x) for x in xgd])
for k in range(1, K + 1):
    assert facc[k] <= 2 * Le * Re ** 2 / (k + 1) ** 2 * TOL
    assert fgd[k] <= Le * Re ** 2 / (2 * k) * TOL
write("descent-paths-acc.dat", "k x1 x2 f",
      [range(K + 1), [x[0] for x in xacc], [x[1] for x in xacc], facc])
up = [k for k in range(K) if facc[k + 1] > facc[k]]
assert len(up) > 0
kup = up[0]
mac["descentMonoK"] = "%d" % kup
mac["descentMonoKnext"] = "%d" % (kup + 1)
mac["descentMonoF"] = "%.4f" % facc[kup]
mac["descentMonoFnext"] = "%.4f" % facc[kup + 1]
mac["descentMonoXone"] = "%.3f" % xacc[kup][0]
mac["descentMonoXoneNext"] = "%.3f" % xacc[kup + 1][0]
write("descent-monotone.dat", "k facc fgd bacc bgd",
      [range(1, K + 1), facc[1:], fgd[1:],
       [2 * Le * Re ** 2 / (k + 1) ** 2 for k in range(1, K + 1)],
       [Le * Re ** 2 / (2 * k) for k in range(1, K + 1)]])
kcross = min(k for k in range(1, K + 1) if facc[k] < fgd[k])
mac["descentMonoCross"] = "%d" % kcross
mac["descentMonoAccForty"] = sci(facc[40], 1)
mac["descentMonoGdForty"] = "%.3f" % fgd[40]

# the sequence t_k and the momentum coefficients
ts = [None, 1.0]
for k in range(1, 1001):
    ts.append((1 + np.sqrt(1 + 4 * ts[-1] ** 2)) / 2)
for k in range(1, 1000):
    assert abs(ts[k + 1] ** 2 - ts[k + 1] - ts[k] ** 2) < 1e-6
    assert ts[k] >= (k + 1) / 2
# the ratio of the bounds 2LR^2/(k+1)^2 and LR^2/(2 t_k^2) is largest at k = 4
ratio_t = [4 * ts[k] ** 2 / (k + 1) ** 2 for k in range(1, 1001)]
assert ratio_t.index(max(ratio_t)) == 3 and round(ratio_t[3], 2) == 1.21
mac["descentTtwo"] = "%.3f" % ts[2]
mac["descentTthree"] = "%.3f" % ts[3]
mac["descentTfour"] = "%.3f" % ts[4]
mac["descentTten"] = "%.3f" % ts[10]
mac["descentMomTwo"] = "%.3f" % ((ts[2] - 1) / ts[3])
mac["descentMomThree"] = "%.3f" % ((ts[3] - 1) / ts[4])
mac["descentMomTen"] = "%.3f" % ((ts[10] - 1) / ts[11])
mac["descentMomHundred"] = "%.3f" % ((ts[100] - 1) / ts[101])
mac["descentMonoBoundTen"] = "%.2f" % (2 * Le * Re ** 2 / 11 ** 2)
mac["descentMonoGdTen"] = "%.3f" % fgd[10]
mac["descentMonoAccTwenty"] = sci(facc[20], 1)
mac["descentMonoGdTwenty"] = "%.3f" % fgd[20]

# ---- 2. a worked example with numbers: Q = [[2,1],[1,2]] --------------------
# f(x) = x'Qx/2 - x1, minimizer (2/3, -1/3), f_star = -1/3, L = 3, m = 1
Qh = np.array([[2.0, 1.0], [1.0, 2.0]])
bh = np.array([1.0, 0.0])
xsh = np.linalg.solve(Qh, bh)
assert np.allclose(xsh, [2 / 3, -1 / 3])
fh = lambda x: 0.5 * x @ Qh @ x - bh @ x
fsh = fh(xsh)
assert abs(fsh + 1 / 3) < 1e-14
# exact gradient steps with eta = 1/3 from x_0 = 0
Qf = [[Fraction(2), Fraction(1)], [Fraction(1), Fraction(2)]]
xf = [Fraction(0), Fraction(0)]
exact = [tuple(xf)]
for _ in range(3):
    gf = [Qf[0][0] * xf[0] + Qf[0][1] * xf[1] - 1,
          Qf[1][0] * xf[0] + Qf[1][1] * xf[1]]
    xf = [xf[0] - gf[0] / 3, xf[1] - gf[1] / 3]
    exact.append(tuple(xf))
assert exact[1] == (Fraction(1, 3), Fraction(0))
assert exact[2] == (Fraction(4, 9), Fraction(-1, 9))
assert exact[3] == (Fraction(14, 27), Fraction(-5, 27))


def fh_exact(x):
    return (x[0] * x[0] + x[0] * x[1] + x[1] * x[1]) - x[0]


gaps = [fh_exact(x) + Fraction(1, 3) for x in exact]
mac["descentHandGapOne"] = "%s" % gaps[1]
mac["descentHandGapTwo"] = "%s" % gaps[2]
mac["descentHandGapThree"] = "%s" % gaps[3]
Rh2 = Fraction(4, 9) + Fraction(1, 9)
assert Rh2 == Fraction(5, 9)
for k in (1, 2, 3):
    assert gaps[k] <= 3 * Rh2 / (2 * k)
dist2 = [(x[0] - Fraction(2, 3)) ** 2 + (x[1] + Fraction(1, 3)) ** 2
         for x in exact]
for k in (1, 2, 3):
    assert dist2[k] <= Fraction(2, 3) ** (2 * k) * Rh2
    assert gaps[k] <= Fraction(2, 3) ** k * gaps[0]
mac["descentHandDistOne"] = "%s" % dist2[1]
mac["descentHandDistTwo"] = "%s" % dist2[2]
HAND = {"gaps": gaps, "dist2": dist2, "x": exact}

# the accelerated method on the same function: first three iterates
gh = lambda x: Qh @ x - bh
xah = accelerated(gh, np.zeros(2), 3.0, 3)
assert np.allclose(xah[1], [1 / 3, 0]) and np.allclose(xah[2], [4 / 9, -1 / 9])
coef = (ts[2] - 1) / ts[3]
y3 = xah[2] + coef * (xah[2] - xah[1])
assert np.allclose(xah[3], y3 - gh(y3) / 3)
mac["descentHandAccYa"] = "%.4f" % y3[0]
mac["descentHandAccYb"] = "%.4f" % y3[1]
mac["descentHandAccXa"] = "%.4f" % xah[3][0]
mac["descentHandAccXb"] = "%.4f" % xah[3][1]
mac["descentHandAccGap"] = "%.4f" % (fh(xah[3]) - fsh)
mac["descentHandAccBound"] = "%.4f" % (2 * 3 * (5 / 9) / 16)
mac["descentHandGdGap"] = "%.4f" % (16 / 729)
assert fh(xah[3]) - fsh <= 3 * (5 / 9) / (2 * ts[3] ** 2)
# constant momentum on x1^2/2 + 9 x2^2/2 from (9,1): theta = 1/3
xsq = accelerated_strong(ge, x0e, Le, me, 12)
assert np.allclose(xsq[1], [8, 0]) and np.allclose(xsq[2], [20 / 3, 0])
assert np.allclose(xsq[3], [16 / 3, 0])
V0 = fe(x0e) + me / 2 * Re ** 2
for k in range(13):
    assert fe(xsq[k]) <= (2 / 3) ** k * V0 * TOL
mac["descentStrongAccFthree"] = "%.2f" % fe(xsq[3])
mac["descentStrongAccBoundThree"] = "%.2f" % ((2 / 3) ** 3 * V0)
mac["descentStrongAccFten"] = "%.3f" % fe(xsq[10])
mac["descentStrongAccBoundTen"] = "%.3f" % ((2 / 3) ** 10 * V0)
mac["descentStrongGdFten"] = "%.3f" % fe(xa[10])
assert abs(fe(xsq[3]) - 128 / 9) < 1e-12 and abs(V0 - 86) < 1e-12

# conjugate gradient on the same function, exactly
xcg = conjugate_gradient(Qh, bh, np.zeros(2), 2)
assert np.allclose(xcg[1], [0.5, 0.0]) and np.allclose(xcg[2], xsh)

# ---- 3. a function that is not convex: x1^2/4 - cos(x2) ----------------------
# Hessian diag(1/2, cos x2): eigenvalues in [-1, 1], so L = 1; inf = -1
fn = lambda x: x[0] ** 2 / 4 - np.cos(x[1])
gn = lambda x: np.array([x[0] / 2, np.sin(x[1])])
Ln = 1.0
x0n = np.array([2.0, np.pi - 0.01])
K = 16
xsn = gradient_method(gn, x0n, 1 / Ln, K)
g2 = np.array([gn(x) @ gn(x) for x in xsn])
best = np.minimum.accumulate(g2)
gap0 = fn(x0n) + 1.0
bound = np.array([2 * Ln * gap0 / k for k in range(1, K + 1)])
for k in range(1, K + 1):
    assert best[k - 1] <= bound[k - 1] * TOL
# the values decrease, and the sum of the squared gradients is bounded
assert np.all(np.diff([fn(x) for x in xsn]) <= 1e-15)
assert g2.sum() <= 2 * Ln * gap0
write("descent-nonconvex.dat", "k x1 x2 g2 best bound",
      [range(1, K + 1), [x[0] for x in xsn[:K]], [x[1] for x in xsn[:K]],
       np.maximum(g2[:K], 1e-18), np.maximum(best[:K], 1e-18), bound])
mac["descentNcGap"] = "%.3f" % gap0
mac["descentNcGzero"] = "%.3f" % g2[0]
kmin = int(np.argmin(g2[:6]))
mac["descentNcKsaddle"] = "%d" % kmin
mac["descentNcGsaddle"] = "%.3f" % g2[kmin]
mac["descentNcXsaddle"] = "%.4f" % xsn[kmin][0]
mac["descentNcYsaddle"] = "%.3f" % xsn[kmin][1]
mac["descentNcFsaddle"] = "%.3f" % fn(xsn[kmin])
kmax = kmin + int(np.argmax(g2[kmin:]))
assert kmin == 3 and kmax == 7
mac["descentNcKmax"] = "%d" % kmax
mac["descentNcGmax"] = "%.2f" % g2[kmax]
mac["descentNcBoundSaddle"] = "%.2f" % bound[kmin]
mac["descentNcGfifteen"] = sci(g2[15], 1)
mac["descentNcBoundSixteen"] = "%.3f" % bound[15]
mac["descentNcSum"] = "%.2f" % g2.sum()
mac["descentNcSumBound"] = "%.2f" % (2 * Ln * gap0)
# the logistic function log(1+e^{-x}): no minimizer, gradient tends to 0
x = 0.0
for _ in range(1000):
    x = x + 4.0 / (1 + np.exp(x))   # eta = 1/L = 4, gradient -1/(1+e^x)
mac["descentNoMinX"] = "%.2f" % x
mac["descentNoMinG"] = sci((1 / (1 + np.exp(x))), 1)

# ---- pitfall: the distance to the minimizer --------------------------------
# f(x) = (lam/2) x^2 on R, L = 1, lam = 0.001, k = 100, x_0 = 1
lam_p, k_p = 0.001, 100
xk = (1 - lam_p) ** k_p
mac["descentSlowX"] = "%.4f" % xk
mac["descentSlowGap"] = sci(lam_p / 2 * xk ** 2, 2)
mac["descentSlowBound"] = "%.3f" % (1 / (2 * k_p))
assert lam_p / 2 * xk ** 2 <= 1 / (2 * k_p)

# ---- the Armijo test on a function of one variable ---------------------------
# f(y) = log(1+e^y) + y^2/10, L = 9/20, at x = 2.5, with s = 6, c = beta = 1/2
fa = lambda y: np.logaddexp(0, y) + y * y / 10
xa_ = 2.5
ga_ = 1 / (1 + np.exp(-xa_)) + xa_ / 5
mac["descentArmF"] = "%.4f" % fa(xa_)
mac["descentArmG"] = "%.5f" % ga_
mac["descentArmGsq"] = "%.4f" % ga_ ** 2
accepted = None
for eta_, name in ((6.0, "A"), (3.0, "B"), (1.5, "C")):
    lhs = fa(xa_ - eta_ * ga_)
    rhs = fa(xa_) - 0.5 * eta_ * ga_ ** 2
    mac["descentArmPhi" + name] = "%.3f" % lhs
    mac["descentArmLine" + name] = "%.3f" % rhs
    if accepted is None and lhs <= rhs:
        accepted = eta_
assert accepted == 1.5
mac["descentArmSafe"] = "%.3f" % (2 * 0.5 / 0.45)
mac["descentArmFloor"] = "%.3f" % (2 * 0.5 * 0.5 / 0.45)

# ---- no linear rate without strong convexity ---------------------------------
# f(x) = x^4 on [-1,1], 4|x| - 3 outside: convex, 12-smooth; eta = 1/12
x = 1.0
quart = [x]
for _ in range(1000):
    x = x - (4 * x ** 3 if abs(x) <= 1 else 4 * np.sign(x)) / 12
    quart.append(x)
mac["descentQuartXten"] = "%.3f" % quart[10]
mac["descentQuartXhundred"] = "%.4f" % quart[100]
mac["descentQuartXthousand"] = "%.4f" % quart[1000]
mac["descentQuartRatio"] = "%.5f" % (quart[1000] / quart[999])
mac["descentQuartGapThousand"] = sci(quart[1000] ** 4, 2)
mac["descentQuartBoundThousand"] = sci(12 * 1.0 / 2000, 2)
assert quart[1000] ** 4 <= 12 / 2000
assert abs(quart[1000] / quart[999] - (1 - quart[999] ** 2 / 3)) < 1e-15

# ---- 4. logistic regression ---------------------------------------------------
rng = np.random.default_rng(9)
N, n = 60, 8
A = rng.standard_normal((N, n)) * np.array([3, 2, 1.5, 1, 1, 0.7, 0.5, 0.3])
wtrue = rng.standard_normal(n)
ylab = np.sign(A @ wtrue + 2.0 * rng.standard_normal(N))
ylab[ylab == 0] = 1.0
B = A * ylab[:, None]


def make_logistic(lam):
    f = lambda w: np.mean(np.logaddexp(0, -B @ w)) + lam / 2 * (w @ w)
    g = lambda w: -(B.T @ (1 / (1 + np.exp(B @ w)))) / N + lam * w

    def hess(w):
        s = 1 / (1 + np.exp(B @ w))
        return (B.T * (s * (1 - s))) @ B / N + lam * np.eye(n)
    L = np.linalg.eigvalsh(A.T @ A)[-1] / (4 * N) + lam
    # minimizer by Newton's method (independent of the gradient methods)
    w = np.zeros(n)
    for _ in range(100):
        w = w - np.linalg.solve(hess(w), g(w))
    assert np.linalg.norm(g(w)) < 1e-13
    return f, g, hess, L, w


f0, g0, h0, L0, ws0 = make_logistic(0.0)
# a minimizer exists: the Hessian at the stationary point is positive
# definite, and a stationary point of a convex function is a minimizer
assert np.linalg.eigvalsh(h0(ws0))[0] > 1e-4
fs0 = f0(ws0)
w0 = np.zeros(n)
R0 = np.linalg.norm(w0 - ws0)
K = 300
xg = gradient_method(g0, w0, 1 / L0, K)
c_bt, beta_bt = 0.5, 0.5
s_bt = 8 / L0
xbt, etas = backtracking(f0, g0, w0, s_bt, c_bt, beta_bt, K)
etamin = min(s_bt, 2 * beta_bt * (1 - c_bt) / L0)
assert min(etas) >= etamin * (1 - 1e-12)
xac = accelerated(g0, w0, L0, K)
xac2 = accelerated(g0, w0, L0, K, rule="linear")
ks = np.arange(1, K + 1)
gg = np.array([f0(x) - fs0 for x in xg])[1:]
gb = np.array([f0(x) - fs0 for x in xbt])[1:]
ga = np.array([f0(x) - fs0 for x in xac])[1:]
ga2 = np.array([f0(x) - fs0 for x in xac2])[1:]
bg = L0 * R0 ** 2 / (2 * ks)
bb = R0 ** 2 / (2 * etamin * ks)
ba = 2 * L0 * R0 ** 2 / (ks + 1) ** 2
assert np.all(gg <= bg * TOL) and np.all(gb <= bb * TOL)
assert np.all(ga <= ba * TOL) and np.all(ga2 <= ba * TOL)
assert np.all(np.diff(gg) <= 0)
dgd = np.array([np.linalg.norm(x - ws0) for x in xg])[1:]
assert np.all(np.diff(dgd) <= 0) and dgd[0] <= R0
write("descent-logistic.dat", "k gd bt acc bgd bbt bacc dgd",
      [ks, cut(gg), cut(gb), cut(ga), bg, bb, ba, dgd / R0])
mac["descentLogDistTen"] = "%.3f" % (dgd[9] / R0)
mac["descentLogDistHundred"] = "%.3f" % (dgd[99] / R0)
mac["descentLogDistThreeHundred"] = "%.3f" % (dgd[299] / R0)
mac["descentLogGdThreeHundred"] = sci(gg[299], 2)
mac["descentLogN"] = "%d" % N
mac["descentLogDim"] = "%d" % n
mac["descentLogL"] = "%.3f" % L0
mac["descentLogR"] = "%.3f" % R0
mac["descentLogFzero"] = "%.4f" % f0(w0)
assert abs(f0(w0) - np.log(2)) < 1e-14
mac["descentLogFstar"] = "%.4f" % fs0
for k, name in ((10, "Ten"), (100, "Hundred")):
    mac["descentLogGd" + name] = sci(gg[k - 1], 2)
    mac["descentLogBt" + name] = sci(gb[k - 1], 2)
    mac["descentLogAcc" + name] = sci(ga[k - 1], 2)
    mac["descentLogBoundGd" + name] = "%.3f" % bg[k - 1]
    mac["descentLogBoundAcc" + name] = "%.4f" % ba[k - 1]
cnt = {}
KBT = 200     # statistics while the gap is far above the rounding errors
assert gb[KBT - 1] > 1e-9
for e in etas[:KBT]:
    key = int(round(e * L0))
    cnt[key] = cnt.get(key, 0) + 1
assert set(cnt) <= {1, 2, 4, 8}
for key, name in ((1, "One"), (2, "Two"), (4, "Four"), (8, "Eight")):
    mac["descentLogCount" + name] = "%d" % cnt.get(key, 0)
mac["descentLogBoundBtTen"] = "%.3f" % bb[9]
mac["descentLogBoundBtHundred"] = "%.3f" % bb[99]
mac["descentLogStepFloor"] = "%.2f" % (etamin * L0)
evals = np.sum([1 + int(round(np.log(e / s_bt) / np.log(beta_bt)))
                for e in etas[:KBT]])
mac["descentLogBtEvals"] = "%.2f" % (evals / KBT)
mac["descentLogBtIter"] = "%d" % KBT
mac["descentLogHessMin"] = "%.4f" % np.linalg.eigvalsh(h0(ws0))[0]

# with a ridge term
lam = 0.01
f1, g1, h1, L1, ws1 = make_logistic(lam)
m1 = lam
fs1 = f1(ws1)
R1 = np.linalg.norm(w0 - ws1)
K = 400
xg1 = gradient_method(g1, w0, 1 / L1, K)
xa1 = accelerated_strong(g1, w0, L1, m1, K)
ks = np.arange(0, K + 1)
dg = np.array([np.linalg.norm(x - ws1) ** 2 for x in xg1])
vg = np.array([f1(x) - fs1 for x in xg1])
va = np.array([f1(x) - fs1 for x in xa1])
bdg = (1 - m1 / L1) ** (2 * ks) * R1 ** 2
bvg = (1 - m1 / L1) ** ks * vg[0]
th1 = np.sqrt(m1 / L1)
bva = (1 - th1) ** ks * (vg[0] + m1 / 2 * R1 ** 2)
assert np.all(dg <= bdg * TOL + 1e-26) and np.all(vg <= bvg * TOL + 1e-15)
assert np.all(va <= bva * TOL + 1e-15)
write("descent-ridge.dat", "k vgd vacc bvgd bvacc",
      [ks, cut(vg), cut(va), bvg, bva])
klast = int(np.max(np.where(va >= 1e-10)[0]))
mac["descentRidgeLast"] = "%d" % klast
# the accelerated gap is not monotone: it dips below the floor of the
# picture once before leaving it for good
dip = np.where(va[:klast] < 1e-10)[0]
assert len(dip) >= 1 and np.all(np.diff(dip) == 1)
mac["descentRidgeDipFirst"] = "%d" % dip[0]
mac["descentRidgeDipLast"] = "%d" % dip[-1]
mac["descentRidgeLam"] = "%.2f" % lam
mac["descentRidgeL"] = "%.3f" % L1
mac["descentRidgeKappa"] = "%.1f" % (L1 / m1)
mac["descentRidgeSqrtKappa"] = "%.2f" % np.sqrt(L1 / m1)
mac["descentRidgeFactGd"] = "%.4f" % (1 - m1 / L1)
mac["descentRidgeFactAcc"] = "%.4f" % (1 - th1)
mac["descentRidgeGdHundred"] = sci(vg[100], 1)
mac["descentRidgeAccHundred"] = sci(va[100], 1)
mac["descentRidgeBoundGdHundred"] = "%.3f" % bvg[100]
mac["descentRidgeBoundAccHundred"] = sci(bva[100], 1)
ev = np.linalg.eigvalsh(h1(ws1))
mac["descentRidgeLocalKappa"] = "%.1f" % (ev[-1] / ev[0])

# the example "For c < 1/2 the term with f(x_0) - f_star is needed":
# f(x) = x^2/2, x_0 = 1, c = 1/10, beta = 9/10, s = 9/5, in exact fractions
from fractions import Fraction as Fr
c_e, beta_e, s_e, x_e = Fr(1, 10), Fr(9, 10), Fr(9, 5), Fr(1)
f_e = lambda x: x * x / 2
vals_e = [f_e(x_e)]
for _ in range(2):
    eta_e = s_e
    while f_e(x_e - eta_e * x_e) > f_e(x_e) - c_e * eta_e * x_e * x_e:
        eta_e *= beta_e
    assert eta_e == s_e                 # the first trial step is accepted
    x_e = x_e - eta_e * x_e
    vals_e.append(f_e(x_e))
etamin_e = min(s_e, 2 * beta_e * (1 - c_e))
assert etamin_e == Fr(81, 50) and vals_e[2] == Fr(128, 625)
assert 1 / (2 * etamin_e * 2) == Fr(25, 162) < vals_e[2]
bound_e = (1 + s_e * (1 - 2 * c_e) / c_e * vals_e[0]) / (2 * etamin_e * 2)
assert bound_e == Fr(205, 162) and vals_e[2] <= bound_e

# the example "The order 1/k is attained": Huber function with the change of
# formula at alpha = 1/(2k+1), x_0 = 1, eta = 1/L = 1, in exact fractions
for k_h in (1, 2, 7, 50):
    al = Fr(1, 2 * k_h + 1)
    f_h = lambda x: x * x / 2 if abs(x) <= al else al * abs(x) - al * al / 2
    x_h = Fr(1)
    for _ in range(k_h):
        x_h = x_h - max(-al, min(x_h, al))
    assert x_h == 1 - k_h * al and f_h(x_h) == Fr(1, 4 * k_h + 2)

# the limit is not the nearest minimizer: f = (x1)_+^2/2 + (x1+x2)_+^2/2,
# x_0 = (1, 0), eta = 1/3, x_k = ((2/3)^(k-1)/3, -1/3)
p_, q_ = Fr(1), Fr(0)
for k_h in range(1, 20):
    s_, t_ = max(p_, Fr(0)), max(p_ + q_, Fr(0))
    p_, q_ = p_ - (s_ + t_) / 3, q_ - t_ / 3
    assert (p_, q_) == (Fr(1, 3) * Fr(2, 3) ** (k_h - 1), Fr(-1, 3))

# ---- 5. Nesterov's quadratic ---------------------------------------------------


def chain_matrix(j, n):
    """Tridiagonal (2, -1) on the first j coordinates, zero elsewhere."""
    Aj = np.zeros((n, n))
    for i in range(j):
        Aj[i, i] = 2.0
        if i + 1 < j:
            Aj[i, i + 1] = Aj[i + 1, i] = -1.0
    return Aj


Lw = 1.0
nw = 101
Aw = chain_matrix(nw, nw)
assert np.linalg.eigvalsh(Aw)[0] > 0 and np.linalg.eigvalsh(Aw)[-1] < 4
e1 = np.zeros(nw)
e1[0] = 1.0
fw = lambda x: Lw / 4 * (0.5 * x @ Aw @ x - x[0])
mvw = chain_matvec(np.full(nw, Lw / 2), -Lw / 4)   # (L/4) A_n
assert np.allclose(mvw(xsw_probe := np.arange(1.0, nw + 1)),
                   Lw / 4 * Aw @ xsw_probe)
gw = lambda x: mvw(x) - Lw / 4 * e1
xsw = np.linalg.solve(Aw, e1)
# the closed forms of the chapter
assert np.allclose(xsw, 1 - np.arange(1, nw + 1) / (nw + 1))
fsw = fw(xsw)
assert abs(fsw - Lw / 8 * (-1 + 1 / (nw + 1))) < 1e-14
Rw2 = xsw @ xsw
assert abs(Rw2 - nw * (2 * nw + 1) / (6 * (nw + 1))) < 1e-10
assert Rw2 <= (nw + 1) / 3
for j in (1, 2, 5, 50):
    Aj = chain_matrix(j, nw)
    xj = np.linalg.lstsq(Aj, e1, rcond=None)[0]
    vj = Lw / 4 * (0.5 * xj @ Aj @ xj - xj[0])
    assert abs(vj - Lw / 8 * (-1 + 1 / (j + 1))) < 1e-12
K = 100
x0w = np.zeros(nw)
runs = {"gd": gradient_method(gw, x0w, 1 / Lw, K),
        "acc": accelerated(gw, x0w, Lw, K),
        "cg": conjugate_gradient(mvw, Lw / 4 * e1, x0w, K)}
kk = np.arange(1, K + 1)
low = Lw / 8 * (1 / (kk + 1) - 1 / (nw + 1))
vals = {}
for key, xs in runs.items():
    # the iterate k has its coordinates k+1, ..., n equal to zero
    for k in range(0, 60):
        assert np.all(np.abs(xs[k][k:]) < 1e-13), (key, k)
    vals[key] = np.array([fw(x) - fsw for x in xs])[1:]
    assert np.all(vals[key] >= low * (1 - 1e-7) - 1e-13), key
# conjugate gradient attains the lower bound
assert np.allclose(vals["cg"][:60], low[:60], rtol=1e-7, atol=1e-13)
kth = (nw - 1) // 2
thm = 3 * Lw * Rw2 / (32 * (kth + 1) ** 2)
assert low[kth - 1] >= thm
# distance: at k = (n-1)/2 at least R^2/8
for key, xs in runs.items():
    assert np.linalg.norm(xs[kth] - xsw) ** 2 >= Rw2 / 8
tail = np.sum(xsw[kth:] ** 2)
assert abs(tail - (kth + 2) * (2 * kth + 3) / (24 * (kth + 1))) < 1e-10
assert vals["gd"][-1] <= Lw * Rw2 / (2 * K) and \
    np.all(vals["acc"] <= 2 * Lw * Rw2 / (kk + 1) ** 2 * TOL)
write("descent-worst.dat", "k gd acc cg low bgd bacc",
      [kk, vals["gd"], vals["acc"], np.maximum(vals["cg"], 1e-16), low,
       Lw * Rw2 / (2 * kk), 2 * Lw * Rw2 / (kk + 1) ** 2])
mac["descentWorstN"] = "%d" % nw
mac["descentWorstK"] = "%d" % kth
mac["descentWorstRsq"] = "%.3f" % Rw2
mac["descentWorstThm"] = sci(thm, 2)
mac["descentWorstLow"] = sci(low[kth - 1], 2)
mac["descentWorstGd"] = sci(vals["gd"][kth - 1], 2)
mac["descentWorstAcc"] = sci(vals["acc"][kth - 1], 2)
mac["descentWorstCg"] = sci(vals["cg"][kth - 1], 2)
mac["descentWorstBoundAcc"] = sci((2 * Lw * Rw2 / (kth + 1) ** 2), 2)
mac["descentWorstBoundGd"] = sci((Lw * Rw2 / (2 * kth)), 2)
mac["descentWorstDistGd"] = "%.2f" % (
    np.linalg.norm(runs["gd"][kth] - xsw) ** 2 / Rw2)
mac["descentWorstDistAcc"] = "%.2f" % (
    np.linalg.norm(runs["acc"][kth] - xsw) ** 2 / Rw2)
mac["descentWorstDistCg"] = "%.3f" % (
    np.linalg.norm(runs["cg"][kth] - xsw) ** 2 / Rw2)
# the small case written out in the chapter: k = 1, n = 3
A3 = chain_matrix(3, 3)
x3 = np.linalg.solve(A3, np.array([1.0, 0, 0]))
assert np.allclose(x3, [0.75, 0.5, 0.25])
assert abs(0.25 * (0.5 * x3 @ A3 @ x3 - x3[0]) + 3 / 32) < 1e-15
assert abs(x3 @ x3 - 7 / 8) < 1e-15

# ---- 6. the strongly convex chain ----------------------------------------------
mc, Lc = 1.0, 100.0
kap = Lc / mc
rho = (np.sqrt(kap) - 1) / (np.sqrt(kap) + 1)
nc = 100
Ac = chain_matrix(nc, nc)
Ac[nc - 1, nc - 1] = 2 - rho
ev = np.linalg.eigvalsh(Ac)
assert ev[0] >= -1e-12 and ev[-1] <= 4
Qc = (Lc - mc) / 4 * Ac + mc * np.eye(nc)
e1c = np.zeros(nc)
e1c[0] = 1.0
bc = (Lc - mc) / 4 * e1c
evQ = np.linalg.eigvalsh(Qc)
assert evQ[0] >= mc - 1e-9 and evQ[-1] <= Lc + 1e-9
xsc = np.linalg.solve(Qc, bc)
assert np.allclose(xsc, rho ** np.arange(1, nc + 1), rtol=1e-9, atol=1e-14)
dc = np.full(nc, (Lc - mc) / 2 + mc)
dc[-1] = (Lc - mc) / 4 * (2 - rho) + mc
mvc = chain_matvec(dc, -(Lc - mc) / 4)
assert np.allclose(mvc(np.arange(1.0, nc + 1)),
                   Qc @ np.arange(1.0, nc + 1))
gc = lambda x: mvc(x) - bc
fc = lambda x: 0.5 * x @ Qc @ x - bc @ x
Rc2 = xsc @ xsc
K = 60
x0c = np.zeros(nc)
runs = {"gd": gradient_method(gc, x0c, 2 / (mc + Lc), K),
        "acc": accelerated_strong(gc, x0c, Lc, mc, K),
        "cg": conjugate_gradient(mvc, bc, x0c, K)}
kk = np.arange(0, K + 1)
tails = np.array([np.sum(xsc[k:] ** 2) for k in kk])
dist = {}
for key, xs in runs.items():
    for k in range(0, K + 1):
        assert np.all(np.abs(xs[k][k:]) < 1e-12), (key, k)
    dist[key] = np.array([np.linalg.norm(x - xsc) ** 2 for x in xs])
    assert np.all(dist[key] >= tails * (1 - 1e-7) - 1e-20), key
    half = kk <= nc // 2
    assert np.all(dist[key][half] >= 0.5 * rho ** (2 * kk[half]) * Rc2
                  * (1 - 1e-7))
assert np.all(tails[kk <= nc // 2] >=
              0.5 * rho ** (2 * kk[kk <= nc // 2]) * Rc2)
# upper bounds
bgd = ((kap - 1) / (kap + 1)) ** (2 * kk) * Rc2
assert np.all(dist["gd"] <= bgd * TOL)
thc = np.sqrt(mc / Lc)
bacc = 2 / mc * (1 - thc) ** kk * (fc(x0c) - fc(xsc) + mc / 2 * Rc2)
assert np.all(dist["acc"] <= bacc * TOL)
write("descent-chain.dat", "k gd acc cg low bgd bacc",
      [kk, dist["gd"] / Rc2, dist["acc"] / Rc2, dist["cg"] / Rc2,
       0.5 * rho ** (2 * kk), bgd / Rc2, bacc / Rc2])
mac["descentChainN"] = "%d" % nc
mac["descentChainKappa"] = "%.0f" % kap
mac["descentChainRho"] = "%.4f" % rho
mac["descentChainRhoGd"] = "%.4f" % ((kap - 1) / (kap + 1))
for k, name in ((25, "A"), (50, "B")):
    mac["descentChainLow" + name] = sci((0.5 * rho ** (2 * k)), 1)
    mac["descentChainGd" + name] = sci((dist["gd"][k] / Rc2), 1)
    mac["descentChainAcc" + name] = sci((dist["acc"][k] / Rc2), 1)
    mac["descentChainCg" + name] = sci((dist["cg"][k] / Rc2), 1)
# the small case of the chapter: kappa = 9, rho = 1/2, n = 4
A4 = chain_matrix(4, 4)
A4[3, 3] = 1.5
Q4 = 2 * A4 + np.eye(4)
x4 = np.linalg.solve(Q4, np.array([2.0, 0, 0, 0]))
assert np.allclose(x4, [1 / 2, 1 / 4, 1 / 8, 1 / 16])
assert np.linalg.eigvalsh(Q4)[0] >= 1 and np.linalg.eigvalsh(Q4)[-1] <= 9
mac["descentChainSmallEigMin"] = "%.3f" % np.linalg.eigvalsh(Q4)[0]
mac["descentChainSmallEigMax"] = "%.3f" % np.linalg.eigvalsh(Q4)[-1]
# numbers of steps: kappa log against sqrt(kappa) log
for kp, name in ((100, "Hundred"), (10000, "TenThousand")):
    eps = 1e-6
    k_gd = int(np.ceil(np.log(1 / eps) / -np.log(1 - 1 / kp)))
    k_ac = int(np.ceil(np.log(1 / eps) / -np.log(1 - 1 / np.sqrt(kp))))
    mac["descentStepsGd" + name] = group(k_gd)
    mac["descentStepsAcc" + name] = "%d" % k_ac
    # conjugate gradient, bound 4 rho^(2k) on the gap: smallest k by search
    rho_k = (np.sqrt(kp) - 1) / (np.sqrt(kp) + 1)
    k_cg = next(k for k in range(1, 10 ** 6)
                if 4 * rho_k ** (2 * k) <= eps)
    assert 4 * rho_k ** (2 * (k_cg - 1)) > eps * (1 + 1e-6)
    assert 4 * rho_k ** (2 * k_cg) < eps * (1 - 1e-6)
    mac["descentStepsCg" + name] = "%d" % k_cg

# ---- 7. conjugate gradient -------------------------------------------------------
# Two diagonal matrices (a positive definite matrix written in a basis of
# eigenvectors) and b = (1, ..., 1).  Everything is computed with
# elementwise operations and exactly rounded sums: see conjugate_gradient.
ncg = 60
spec = 1.0 + 99.0 * (np.arange(ncg) / (ncg - 1.0)) ** 2
assert spec[0] == 1.0 and spec[-1] == 100.0 and len(set(spec)) == ncg
spec3 = np.repeat([1.0, 10.0, 100.0], ncg // 3)
bcg = np.ones(ncg)
K = 40
kk = np.arange(0, K + 1)
rho_cg = (np.sqrt(100) - 1) / (np.sqrt(100) + 1)
cols = [kk]
for sp, name in ((spec, "one"), (spec3, "three")):
    xs_ = bcg / sp
    mv = lambda v, sp=sp: sp * v
    xs = conjugate_gradient(mv, bcg, np.zeros(ncg), K)
    qn = lambda e, sp=sp: math.sqrt(math.fsum(sp * e * e))
    err = np.array([qn(x - xs_) for x in xs])
    # independent computation: minimize over x_0 + Krylov subspace
    Qm = np.diag(sp)
    basis = [-bcg]
    for k in range(1, 4):
        Vk = np.linalg.qr(np.array(basis).T)[0]
        coef = np.linalg.solve(Vk.T @ Qm @ Vk, Vk.T @ bcg)
        assert np.allclose(Vk @ coef, xs[k], rtol=1e-7, atol=1e-9), (name, k)
        basis.append(Qm @ basis[-1])
    assert np.all(err <= 2 * rho_cg ** kk * err[0] * TOL + 1e-12)
    assert np.all(np.diff(err) <= 1e-12)
    cols.append(cut(err / err[0]))
    if name == "three":
        assert err[3] / err[0] < 1e-10 and err[2] / err[0] > 1e-4
        mac["descentCgThreeTwo"] = sci((err[2] / err[0]), 1)
    else:
        mac["descentCgOneTwenty"] = sci((err[20] / err[0]), 1)
        mac["descentCgOneForty"] = sci((err[40] / err[0]), 1)
        xg_ = gradient_method(lambda x: mv(x) - bcg, np.zeros(ncg),
                              2 / 101, K)
        eg = np.array([qn(x - xs_) for x in xg_])
        assert np.all(eg <= (99 / 101) ** kk * eg[0] * TOL)
        cols.append(eg / eg[0])
        mac["descentCgGdForty"] = "%.2f" % (eg[40] / eg[0])
cols.append(np.minimum(2 * rho_cg ** kk, 2.0))
write("descent-cg.dat", "k one gd three bound", cols)
mac["descentCgN"] = "%d" % ncg
mac["descentCgRho"] = "%.4f" % rho_cg
mac["descentCgBoundTwenty"] = sci((2 * rho_cg ** 20), 1)
mac["descentCgBoundForty"] = sci((2 * rho_cg ** 40), 1)
# Chebyshev polynomials: the values quoted in the chapter
T = [lambda u: 1.0 + 0 * u, lambda u: u]
for k in range(2, 6):
    T.append(lambda u, a=T[-1], b=T[-2]: 2 * u * a(u) - b(u))
u = np.linspace(-1, 1, 2001)
for k in range(6):
    assert np.allclose(T[k](u), np.cos(k * np.arccos(u)), atol=1e-12)
assert abs(T[3](1.25) - (4 * 1.25 ** 3 - 3 * 1.25)) < 1e-12
# kappa = 9: u0 = 5/4, z = 2, T_k(5/4) = (2^k + 2^-k)/2
for k in range(6):
    assert abs(T[k](1.25) - (2.0 ** k + 2.0 ** (-k)) / 2) < 1e-12
mac["descentChebThree"] = "%.4f" % T[3](1.25)

# ---- output -------------------------------------------------------------------
out = ["%% Generated by tools/%s -- do not edit." % SCRIPT]
for key in sorted(mac):
    out.append("\\newcommand{\\%s}{%s}" % (key, mac[key]))
open(OUT + "descent-data.tex", "w").write("\n".join(out) + "\n")
print("written %d macros" % len(mac))
