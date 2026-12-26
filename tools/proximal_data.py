#!/usr/bin/env python3
"""Numbers and figure data of Chapter 11 (Proximal Methods).

Writes, in book/figures/:
  proximal-data.tex        macros \\prx<Name> for the numbers quoted in the
                           text, in the tables and in the captions;
  proximal-plane-ista.dat  iterates of the proximal gradient method on the
                           two-variable lasso of the chapter;
  proximal-plane-box.dat   iterates of the projected gradient method on the
                           same quadratic function over the square [0,1]^2;
  proximal-level-<i>.dat   level curves (ellipses) of that quadratic
                           function, i = a, b, c, d, e;
  proximal-lasso.dat       errors F(x_k) - F_star of ISTA and FISTA on a
                           lasso with 40 observations and 100 unknowns,
                           with the two proved bounds;
  proximal-zoom.dat        the same errors on a window of iterations where
                           FISTA is not monotone;
  proximal-coef.dat        the extrapolation coefficients of FISTA;
  proximal-fista-dist.dat  squared distances to the minimizer in the same
                           two runs;
  proximal-strong.dat      squared distances to the minimizer for a lasso
                           with a strongly convex smooth part, with the
                           proved bound.

Every closed form of the chapter (the table of proximal operators, the
Moreau decomposition, the envelope) is checked here against a direct
minimization that does not use the formula; the minimizers of the lasso
problems are computed by coordinate descent, a method different from the
ones that are plotted, and certified by the optimality conditions.  The
script stops if a check fails.  NumPy only; seeded generators.

Run from the repository root:  python3 tools/proximal_data.py
"""
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "..", "book", "figures")
macros = []


def macro(name, value, digits=3):
    """Record \\prx<name> as a number rounded to `digits` decimals."""
    text = f"{value:.{digits}f}"
    if float(text) == 0.0:          # no "-0.000"
        text = f"{0.0:.{digits}f}"
    macros.append(f"\\newcommand{{\\prx{name}}}{{{text}}}")


def group(n):
    """An integer in digits, with a thin space before each group of three
    when it has five digits or more."""
    return "%d" % n if n < 10000 else f"{n:,}".replace(",", "\\,")


def macro_int(name, value):
    macros.append(f"\\newcommand{{\\prx{name}}}{{{group(int(value))}}}")


def macro_sci(name, value, digits=1):
    """Record \\prx<name> with two significant digits (math mode): a plain
    decimal between 0.01 and 1000, and  a \\cdot 10^{b}  otherwise."""
    mant, expo = f"{value:.{digits}e}".split("e")
    expo = int(expo)
    if -2 <= expo <= 2:
        text = f"{float(mant) * 10.0 ** expo:.{max(digits - expo, 0)}f}"
    else:
        text = f"{mant}\\cdot10^{{{expo}}}"
    macros.append(f"\\newcommand{{\\prx{name}}}{{{text}}}")


def soft(z, c):
    """Soft thresholding at level c >= 0, coordinate by coordinate."""
    return np.sign(z) * np.maximum(np.abs(z) - c, 0.0)


def proj_simplex(z, radius=1.0):
    """Projection on {x >= 0, sum x = radius} (Chapter 7's algorithm)."""
    s = np.sort(z)[::-1]
    t = (np.cumsum(s) - radius) / np.arange(1, len(z) + 1)
    rho = np.nonzero(s > t)[0][-1]
    return np.maximum(z - t[rho], 0.0)


def proj_l1_ball(z, radius):
    """Projection on {x : ||x||_1 <= radius}; returns (projection, level)."""
    if np.sum(np.abs(z)) <= radius:
        return z.copy(), 0.0
    s = np.sort(np.abs(z))[::-1]
    t = (np.cumsum(s) - radius) / np.arange(1, len(z) + 1)
    rho = np.nonzero(s > t)[0][-1]
    return soft(z, t[rho]), float(t[rho])


def check_prox(fun, x, z, gamma, rng, trials=4000, scale=1.0):
    """x must give  fun(x) + |x - z|^2 / (2 gamma)  a value not larger than
    the value at `trials` random points near x and far from x."""
    def obj(y):
        return fun(y) + np.sum((y - z) ** 2) / (2.0 * gamma)
    best = obj(x)
    assert np.isfinite(best)
    for i in range(trials):
        radius = scale * 10.0 ** rng.uniform(-6, 0.5)
        y = x + radius * rng.normal(size=np.shape(x))
        assert obj(y) >= best - 1e-12, (obj(y), best)
    return best


rng = np.random.default_rng(11)

# ---------------------------------------------------------------------
# 1. The absolute value (first example, Moreau decomposition, envelope)
# ---------------------------------------------------------------------
for z, g, expected in ((2.5, 1.0, 1.5), (0.6, 1.0, 0.0), (-3.0, 1.0, -2.0),
                       (2.5, 2.0, 0.5), (5.0, 2.0, 3.0), (1.0, 2.0, 0.0)):
    p = soft(np.array([z]), g)
    assert abs(p[0] - expected) < 1e-12
    check_prox(lambda y: float(np.sum(np.abs(y))), p, np.array([z]), g, rng)
# Moreau decomposition with gamma = 2: z = prox_{2|.|}(z) + 2 P_[-1,1](z/2)
for z in (5.0, 1.0, -0.7):
    assert abs(soft(np.array([z]), 2.0)[0]
               + 2.0 * np.clip(z / 2.0, -1.0, 1.0) - z) < 1e-12
# the function minimized in the first figure, z = 2.5, gamma = 1
macro("AbsValue", abs(1.5) + 0.5 * (1.5 - 2.5) ** 2, 0)        # 2


def huber(z, g):
    """Moreau envelope of |.| with parameter g."""
    return np.where(np.abs(z) <= g, z ** 2 / (2 * g), np.abs(z) - g / 2)


grid = np.linspace(-12.0, 12.0, 2_400_001)
for z, g in ((3.0, 1.0), (3.0, 2.0), (1.0, 2.0), (0.4, 0.5), (-2.0, 0.5)):
    direct = float(np.min(np.abs(grid) + (grid - z) ** 2 / (2 * g)))
    assert abs(direct - huber(z, g)) < 1e-9
macro("EnvThreeOne", float(huber(3.0, 1.0)), 1)                  # 2.5
macro("EnvThreeTwo", float(huber(3.0, 2.0)), 0)                  # 2
macro("EnvOneTwo", float(huber(1.0, 2.0)), 2)                    # 0.25
# f - gamma G^2 / 2 <= envelope <= f, with G = 1
for g in (0.5, 1.0, 2.0):
    gap = np.abs(grid) - huber(grid, g)
    assert gap.min() >= -1e-12 and abs(gap.max() - g / 2) < 1e-9

# envelope of the indicator of {-1, 1} (not convex): kink at 0
gz = 1.0
left = (np.minimum((-0.1 - 1) ** 2, (-0.1 + 1) ** 2)
        - np.minimum(1.0, 1.0)) / (2 * gz) / (-0.1)
right = (np.minimum((0.1 - 1) ** 2, (0.1 + 1) ** 2)
         - np.minimum(1.0, 1.0)) / (2 * gz) / 0.1
assert left > 0.9 and right < -0.9       # slopes near +1 and -1

# ---------------------------------------------------------------------
# 2. Firm non-expansiveness: the plane example and a random search
# ---------------------------------------------------------------------
zz, ww = np.array([3.0, 0.5]), np.array([1.0, 2.0])
pz, pw = soft(zz, 1.0), soft(ww, 1.0)
assert np.allclose(pz, [2.0, 0.0]) and np.allclose(pw, [0.0, 1.0])
macro("FirmInner", float((pz - pw) @ (zz - ww)), 1)              # 5.5
macro("FirmSquare", float(np.sum((pz - pw) ** 2)), 0)            # 5
macro("FirmDist", float(np.sum((zz - ww) ** 2)), 2)              # 6.25
macro("FirmNormP", float(np.linalg.norm(pz - pw)), 3)
macro("FirmNormZ", float(np.linalg.norm(zz - ww)), 1)            # 2.5

# ---------------------------------------------------------------------
# 3. The table of proximal operators: each line against a direct search
# ---------------------------------------------------------------------
# l1 norm
z1 = np.array([3.0, -0.5, 1.2])
p1 = soft(z1, 1.0)
assert np.allclose(p1, [2.0, 0.0, 0.2])
check_prox(lambda y: float(np.sum(np.abs(y))), p1, z1, 1.0, rng)

# Euclidean norm, gamma = 2
z2 = np.array([3.0, 4.0])
p2 = max(0.0, 1.0 - 2.0 / np.linalg.norm(z2)) * z2
assert np.allclose(p2, [1.8, 2.4])
check_prox(lambda y: float(np.linalg.norm(y)), p2, z2, 2.0, rng)
# the point of the figure: z = (1.4, 4.8), of norm 5, gamma = 2, for |.|
# and for |.|_1; in both cases prox = z - projection on the dual ball
z2c = np.array([1.4, 4.8])
assert abs(np.linalg.norm(z2c) - 5.0) < 1e-12
p2c = (1.0 - 2.0 / np.linalg.norm(z2c)) * z2c
check_prox(lambda y: float(np.linalg.norm(y)), p2c, z2c, 2.0, rng)
q2c = z2c - p2c                    # projection of z on the disc of radius 2
assert abs(np.linalg.norm(q2c) - 2.0) < 1e-12
assert np.allclose(p2c, [0.84, 2.88]) and np.allclose(q2c, [0.56, 1.92])
macro("BlockA", p2c[0], 2)
macro("BlockB", p2c[1], 2)
macro("BlockPa", q2c[0], 2)
macro("BlockPb", q2c[1], 2)
s2c = soft(z2c, 2.0)
assert np.allclose(s2c, [0.0, 2.8])
assert np.allclose(z2c - s2c, np.clip(z2c, -2.0, 2.0))   # = (1.4, 2)
check_prox(lambda y: float(np.sum(np.abs(y))), s2c, z2c, 2.0, rng)
z2b = np.array([0.6, 0.8])
check_prox(lambda y: float(np.linalg.norm(y)), np.zeros(2), z2b, 2.0, rng)

# squared norm (c/2)|x|^2, c = 3, gamma = 1
z3 = np.array([4.0, -2.0])
p3 = z3 / (1.0 + 3.0)
assert np.allclose(p3, [1.0, -0.5])
check_prox(lambda y: 1.5 * float(y @ y), p3, z3, 1.0, rng)

# l-infinity norm, gamma = 2:  z - P_{2 B_1}(z)
z4 = np.array([3.0, 1.0, -2.0])
q4, level4 = proj_l1_ball(z4, 2.0)
p4 = z4 - q4
assert abs(level4 - 1.5) < 1e-12
assert np.allclose(q4, [1.5, 0.0, -0.5]) and np.allclose(p4, [1.5, 1.0, -1.5])
check_prox(lambda y: float(np.max(np.abs(y))), p4, z4, 2.0, rng)
macro("LinfLevel", level4, 1)
# the table of the algorithm for the l1 ball: sorted |z| = 3, 2, 1
s4 = np.sort(np.abs(z4))[::-1]
t4 = (np.cumsum(s4) - 2.0) / np.arange(1, 4)
macro("LinfTa", t4[0], 1)
macro("LinfTb", t4[1], 1)
macro("LinfTc", t4[2], 3)
assert s4[0] > t4[0] and s4[1] > t4[1] and not s4[2] > t4[2]
# the projection on the l1 ball against a random search in the ball
for _ in range(20000):
    y = rng.normal(size=3)
    y *= 2.0 * rng.uniform() ** (1 / 3) / np.sum(np.abs(y))
    assert np.sum((y - z4) ** 2) >= np.sum((q4 - z4) ** 2) - 1e-12

# minus logarithm, gamma = 2, z = 1
p5 = (1.0 + np.sqrt(1.0 + 4 * 2.0)) / 2.0
assert abs(p5 - 2.0) < 1e-12
xs5 = np.linspace(1e-6, 30.0, 3_000_001)
v5 = -np.log(xs5) + (xs5 - 1.0) ** 2 / 4.0
assert abs(xs5[np.argmin(v5)] - p5) < 1e-4
p5b = (-3.0 + np.sqrt(9.0 + 4 * 2.0)) / 2.0          # z = -3
v5b = -np.log(xs5) + (xs5 + 3.0) ** 2 / 4.0
assert abs(xs5[np.argmin(v5b)] - p5b) < 1e-4
macro("LogNeg", p5b, 3)

# quadratic function, Q = [[2,1],[1,2]], b = (1,0), gamma = 1, z = (3,1)
Q = np.array([[2.0, 1.0], [1.0, 2.0]])
bq = np.array([1.0, 0.0])
z6 = np.array([3.0, 1.0])
p6 = np.linalg.solve(np.eye(2) + Q, z6 - bq)
assert np.allclose(p6, [5 / 8, 1 / 8])
check_prox(lambda y: 0.5 * float(y @ Q @ y) + float(bq @ y), p6, z6, 1.0, rng)

# largest entry, gamma = 1:  z - P_simplex(z)   (z of Chapter 7's example)
z7 = np.array([0.8, 0.5, 0.1, -0.2])
p7 = z7 - proj_simplex(z7)
assert np.allclose(p7, [0.15, 0.15, 0.1, -0.2])
check_prox(lambda y: float(np.max(y)), p7, z7, 1.0, rng)

# nuclear norm, gamma = 1, Z = [[2,1],[1,2]]
Z8 = np.array([[2.0, 1.0], [1.0, 2.0]])
U8, s8, Vt8 = np.linalg.svd(Z8)
assert np.allclose(s8, [3.0, 1.0])
P8 = U8 @ np.diag(np.maximum(s8 - 1.0, 0.0)) @ Vt8
assert np.allclose(P8, [[1.0, 1.0], [1.0, 1.0]])


def nuclear(y):
    return float(np.sum(np.linalg.svd(y.reshape(2, 2), compute_uv=False)))


check_prox(nuclear, P8.ravel(), Z8.ravel(), 1.0, rng, trials=2000)
macro("NucValue", nuclear(P8.ravel())
      + 0.5 * float(np.sum((P8 - Z8) ** 2)), 0)                  # 3
# a rectangular random matrix as well
Z9 = rng.normal(size=(3, 5))
U9, s9, Vt9 = np.linalg.svd(Z9, full_matrices=False)
P9 = U9 @ np.diag(np.maximum(s9 - 0.7, 0.0)) @ Vt9
check_prox(lambda y: float(np.sum(np.linalg.svd(y.reshape(3, 5),
                                                compute_uv=False))),
           P9.ravel(), Z9.ravel(), 0.7, rng, trials=2000)

# the cone example: K generated by (1,0) and (1,1), z = (1,3)
zk = np.array([1.0, 3.0])
pk = np.array([2.0, 2.0])
qk = zk - pk
assert abs(pk @ qk) < 1e-12
for _ in range(20000):                       # random points of K
    t, s = rng.exponential(size=2) * 3.0
    y = t * np.array([1.0, 0.0]) + s * np.array([1.0, 1.0])
    assert np.sum((y - zk) ** 2) >= np.sum((pk - zk) ** 2) - 1e-12
    assert qk @ y <= 1e-12                   # qk is in the polar cone

# calculus rules against direct searches (one variable, f = |.|)
#   h(x) = f(a x + b):   prox_{g h}(z) = (prox_{a^2 g f}(a z + b) - b) / a
a_, b_, g_, z_ = -2.0, 1.0, 0.3, 0.9
pr = (soft(np.array([a_ * z_ + b_]), a_ ** 2 * g_) - b_) / a_
check_prox(lambda y: abs(a_ * y[0] + b_), pr, np.array([z_]), g_, rng)
#   h = f + (c/2) x^2:   prox_{g h}(z) = prox_{g/(1+gc) f}(z/(1+gc))
c_ = 3.0
pr = soft(np.array([z_ / (1 + g_ * c_)]), g_ / (1 + g_ * c_))
check_prox(lambda y: abs(y[0]) + 0.5 * c_ * y[0] ** 2, pr, np.array([z_]),
           g_, rng)
#   h = f + a x:   prox_{g h}(z) = prox_{g f}(z - g a)
pr = soft(np.array([z_ - g_ * 0.5]), g_)
check_prox(lambda y: abs(y[0]) + 0.5 * y[0], pr, np.array([z_]), g_, rng)
# elastic net numbers of the calculus example: gamma = 1, c = 1, z = 3
macro("ElasticValue", float(soft(np.array([3.0 / 2.0]), 0.5)[0]), 0)   # 1
check_prox(lambda y: abs(y[0]) + 0.5 * y[0] ** 2, np.array([1.0]),
           np.array([3.0]), 1.0, rng)

# the prox of a sum is not the composition: f = |x|, h = |x - 1|, z = 1.5
zsum = 1.5
comp1 = soft(np.array([soft(np.array([zsum]), 1.0)[0] - 1.0]), 1.0)[0] + 1.0
comp2 = soft(np.array([soft(np.array([zsum - 1.0]), 1.0)[0] + 1.0]), 1.0)[0]
gs = np.linspace(-5, 5, 1_000_001)
true_sum = gs[np.argmin(np.abs(gs) + np.abs(gs - 1) + 0.5 * (gs - zsum) ** 2)]
macro("SumCompA", comp1, 0)        # prox_h(prox_f(z))
macro("SumCompB", comp2, 0)        # prox_f(prox_h(z))
macro("SumTrue", float(true_sum), 0)
assert abs(true_sum - 1.0) < 1e-5
assert abs(comp1 - 1.0) < 1e-12 and abs(comp2 - 0.0) < 1e-12

# at z = 0.5 both orders are wrong: 1 and 0, against 0.5
zsum = 0.5
comp1 = soft(np.array([soft(np.array([zsum]), 1.0)[0] - 1.0]), 1.0)[0] + 1.0
comp2 = soft(np.array([soft(np.array([zsum - 1.0]), 1.0)[0] + 1.0]), 1.0)[0]
true_sum = gs[np.argmin(np.abs(gs) + np.abs(gs - 1) + 0.5 * (gs - zsum) ** 2)]
assert abs(comp1 - 1.0) < 1e-12 and abs(comp2) < 1e-12
assert abs(true_sum - 0.5) < 1e-5

# random checks: firm non-expansiveness and the Moreau decomposition
worst_firm = 0.0
for _ in range(5000):
    n = int(rng.integers(1, 6))
    g = float(rng.uniform(0.1, 3.0))
    z = rng.normal(scale=3.0, size=n)
    w = z + rng.normal(scale=rng.choice([0.01, 1.0, 5.0]), size=n)
    for prox in (lambda v: soft(v, g),
                 lambda v: v - proj_l1_ball(v, g)[0],
                 lambda v: v - g * proj_simplex(v / g),
                 lambda v: max(0.0, 1 - g / max(np.linalg.norm(v), 1e-300))
                 * v,
                 lambda v: np.clip(v, -1.0, 2.0)):
        pa, pb = prox(z), prox(w)
        lhs = float(np.sum((pa - pb) ** 2))
        rhs = float((pa - pb) @ (z - w))
        assert lhs <= rhs + 1e-10
        if rhs > 1e-12:
            worst_firm = max(worst_firm, lhs / rhs)
    # Moreau: prox_{g |.|_inf}(z) + g P_{B_1}(z/g) = z, and the direct check
    if n <= 3:
        pinf = z - proj_l1_ball(z, g)[0]
        check_prox(lambda y: float(np.max(np.abs(y))), pinf, z, g, rng,
                   trials=40)
        pmax = z - g * proj_simplex(z / g)
        check_prox(lambda y: float(np.max(y)), pmax, z, g, rng, trials=40)
assert worst_firm <= 1.0 + 1e-9

# ---------------------------------------------------------------------
# 4. Proximal point method on |x| and on x^2/2
# ---------------------------------------------------------------------
x, gpp = 5.0, 2.0
orbit = [x]
for k in range(4):
    x = float(soft(np.array([x]), gpp)[0])
    orbit.append(x)
assert orbit == [5.0, 3.0, 1.0, 0.0, 0.0]
for k in (1, 2, 3):
    assert orbit[k] <= 25.0 / (2 * gpp * k)
macro("PpmBoundA", 25.0 / (2 * gpp * 1), 2)       # 6.25
macro("PpmBoundB", 25.0 / (2 * gpp * 2), 3)       # 3.125
macro("PpmBoundC", 25.0 / (2 * gpp * 3), 3)       # 2.083
# x^2/2 with gamma = 2 from 5: x_k = 5 / 3^k
xq = 5.0
for k in range(1, 4):
    xq = xq / (1 + gpp)
    assert 0.5 * xq ** 2 <= 25.0 / (2 * gpp * k)
macro("PpmQuadA", 5.0 / 3.0, 3)
macro("PpmQuadB", 5.0 / 9.0, 3)
macro("PpmQuadC", 5.0 / 27.0, 3)
macro("PpmQuadValC", 0.5 * (5.0 / 27.0) ** 2, 3)

# ---------------------------------------------------------------------
# 5. The lasso in the plane:  f(x) = <x,Qx>/2 - <c,x>,  h = |x|_1
# ---------------------------------------------------------------------
cq = np.array([5.0, 2.0])
ev = np.linalg.eigvalsh(Q)
assert np.allclose(ev, [1.0, 3.0])
Lp, mp = 3.0, 1.0


def fplane(x):
    return 0.5 * float(x @ Q @ x) - float(cq @ x)


def Fplane(x):
    return fplane(x) + float(np.sum(np.abs(x)))


xstar = np.array([2.0, 0.0])
gstar = Q @ xstar - cq                       # (-1, 0)
assert abs(gstar[0] + 1.0) < 1e-12 and abs(gstar[1]) <= 1.0
Fstar = Fplane(xstar)
macro("PlaneFstar", Fstar, 0)                # -4
gsx, gsy = np.meshgrid(np.linspace(-1, 5, 1201), np.linspace(-3, 3, 1201))
vals = (gsx ** 2 + gsx * gsy + gsy ** 2 - 5 * gsx - 2 * gsy
        + np.abs(gsx) + np.abs(gsy))
assert vals.min() >= Fstar - 1e-12           # grid search agrees
x = np.array([0.0, 2.0])
R2p = float(np.sum((x - xstar) ** 2))        # 8
macro("PlaneRsq", R2p, 0)
path = [x.copy()]
half = [x.copy()]                            # the points after the gradient
first_zero = None
for k in range(1, 41):
    y = x - (Q @ x - cq) / Lp
    half.append(y.copy())
    x = soft(y, 1.0 / Lp)
    path.append(x.copy())
    if first_zero is None and x[1] == 0.0:
        first_zero = k
    err = Fplane(x) - Fstar
    d2 = float(np.sum((x - xstar) ** 2))
    assert err <= Lp * R2p / (2 * k) + 1e-12
    assert d2 <= (1 - mp / Lp) ** k * R2p + 1e-12
    # f is quadratic: the forward step contracts by 1 - m/L (distance)
    assert d2 <= (1 - mp / Lp) ** (2 * k) * R2p + 1e-12
    assert err <= 0.5 * Lp * (1 - mp / Lp) ** k * R2p + 1e-12
assert np.allclose(half[1], [1.0, 4.0 / 3.0])
assert np.allclose(path[1], [2.0 / 3.0, 1.0])
macro_int("PlaneZeroStep", first_zero)
macro("PlaneFzero", Fplane(path[0]), 0)       # 2
macro("PlaneFone", Fplane(path[1]), 3)
macro("PlaneXtwoA", path[2][0], 3)
macro("PlaneXtwoB", path[2][1], 3)
for k, tag in ((1, "One"), (2, "Two"), (5, "Five"), (10, "Ten")):
    macro_sci("PlaneErr" + tag, Fplane(path[k]) - Fstar)
    macro_sci("PlaneDist" + tag, float(np.sum((path[k] - xstar) ** 2)))
    macro("PlaneBoundSub" + tag, Lp * R2p / (2 * k), 1)
    macro_sci("PlaneBoundLin" + tag, (1 - mp / Lp) ** k * R2p)
    macro("PlaneXa" + tag, path[k][0], 4)
    macro("PlaneXb" + tag, path[k][1], 4)
# once x_2 = 0 the first coordinate follows x -> x/3 + 4/3
for k in range(first_zero, 30):
    assert path[k][1] == 0.0
    assert abs(path[k + 1][0] - (path[k][0] / 3 + 4 / 3)) < 1e-12
with open(os.path.join(FIG, "proximal-plane-ista.dat"), "w") as out:
    out.write("k x y hx hy\n")
    for k in range(0, 13):
        out.write(f"{k} {path[k][0]:.5f} {path[k][1]:.5f} "
                  f"{half[k][0]:.5f} {half[k][1]:.5f}\n")

# projected gradient on the square [0,1]^2, same f, same start
xbox = np.array([1.0, 0.5])
gb = Q @ xbox - cq                       # (-2.5, 0): normal cone condition
assert gb[0] < 0 and abs(gb[1]) < 1e-12
x = np.array([0.0, 1.0])
pbox = [x.copy()]
hbox = [x.copy()]
for k in range(1, 13):
    y = x - (Q @ x - cq) / Lp
    hbox.append(y.copy())
    x = np.clip(y, 0.0, 1.0)
    pbox.append(x.copy())
    assert fplane(x) - fplane(xbox) <= Lp * 1.25 / (2 * k) + 1e-12
assert np.allclose(hbox[1], [4.0 / 3.0, 1.0])
assert np.allclose(pbox[1], [1.0, 1.0])
assert np.allclose(pbox[2], [1.0, 2.0 / 3.0])
macro("BoxFstar", fplane(xbox), 2)
with open(os.path.join(FIG, "proximal-plane-box.dat"), "w") as out:
    out.write("k x y hx hy\n")
    for k in range(0, 13):
        out.write(f"{k} {pbox[k][0]:.5f} {pbox[k][1]:.5f} "
                  f"{hbox[k][0]:.5f} {hbox[k][1]:.5f}\n")

# level curves of f: ellipses around the minimizer Q^{-1} c = (8/3, -1/3)
centre = np.linalg.solve(Q, cq)
fmin = fplane(centre)
macro("PlaneFreeA", centre[0], 3)
macro("PlaneFreeB", centre[1], 3)
w, V = np.linalg.eigh(Q)
ang = np.linspace(0.0, 2 * np.pi, 181)
for tag, lev in zip("abcde", (0.25, 1.0, 2.5, 5.0, 8.5)):
    pts = centre[:, None] + V @ (np.sqrt(2 * lev / w)[:, None]
                                 * np.vstack([np.cos(ang), np.sin(ang)]))
    for j in range(pts.shape[1]):
        assert abs(fplane(pts[:, j]) - fmin - lev) < 1e-9
    with open(os.path.join(FIG, f"proximal-level-{tag}.dat"), "w") as out:
        out.write("x y\n")
        for j in range(pts.shape[1]):
            out.write(f"{pts[0, j]:.4f} {pts[1, j]:.4f}\n")

# ---------------------------------------------------------------------
# 6. ISTA against FISTA on a lasso with correlated columns
# ---------------------------------------------------------------------


def lasso_cd(A, b, lam, sweeps=400000, tol=1e-15):
    """Cyclic coordinate descent for |Ax-b|^2/2 + lam |x|_1."""
    n = A.shape[1]
    x = np.zeros(n)
    r = b.copy()
    cs = np.sum(A ** 2, axis=0)
    for _ in range(sweeps):
        dmax = 0.0
        for j in range(n):
            old = x[j]
            rho = float(A[:, j] @ r) + cs[j] * old
            new = np.sign(rho) * max(abs(rho) - lam, 0.0) / cs[j]
            if new != old:
                r -= A[:, j] * (new - old)
                x[j] = new
                dmax = max(dmax, abs(new - old))
        if dmax < tol:
            break
    return x


def kkt_residual(A, b, lam, x):
    """Largest violation of  A^T(Ax-b) + lam s = 0,  s in subd |.|_1(x)."""
    g = A.T @ (A @ x - b)
    on = x != 0
    res = 0.0
    if np.any(on):
        res = max(res, float(np.max(np.abs(g[on] + lam * np.sign(x[on])))))
    if np.any(~on):
        res = max(res, float(np.max(np.abs(g[~on])) - lam))
    return res


rs = np.random.default_rng(1)
mo, nu_ = 40, 100
corr = 0.95
G = rs.normal(size=(mo, nu_))
A = np.empty((mo, nu_))
A[:, 0] = G[:, 0]
for j in range(1, nu_):
    A[:, j] = corr * A[:, j - 1] + np.sqrt(1 - corr ** 2) * G[:, j]
A /= np.sqrt(mo)
xt = np.zeros(nu_)
xt[rs.choice(nu_, 8, replace=False)] = 2.0 * rs.normal(size=8)
b = A @ xt + 0.05 * rs.normal(size=mo)
lam = 0.02 * float(np.max(np.abs(A.T @ b)))
L = float(np.linalg.eigvalsh(A.T @ A)[-1])


def Flasso(x):
    return 0.5 * float(np.sum((A @ x - b) ** 2)) + lam * float(
        np.sum(np.abs(x)))


def Tlasso(y):
    return soft(y - A.T @ (A @ y - b) / L, lam / L)


xs = lasso_cd(A, b, lam)
res = kkt_residual(A, b, lam, xs)
assert res < 1e-12
Fs = Flasso(xs)
R2 = float(np.sum(xs ** 2))                  # x_0 = 0
K = 1000
x = np.zeros(nu_)
ista = [Flasso(x) - Fs]
for k in range(1, K + 1):
    x = Tlasso(x)
    ista.append(Flasso(x) - Fs)
    assert ista[k] <= L * R2 / (2 * k) + 1e-12
    assert ista[k] <= ista[k - 1] + 1e-13       # monotone
# after the slow phase: ISTA continued to K_LONG iterations
K_LONG = 10000
long_err, long_wrong = None, 0
for k in range(K + 1, K_LONG + 1):
    x = Tlasso(x)
    assert Flasso(x) - Fs <= L * R2 / (2 * k) + 1e-12
    if not np.array_equal(np.sign(x), np.sign(xs)):
        long_wrong = k
long_err = Flasso(x) - Fs
assert K < long_wrong < K_LONG // 2
macro_int("IstaLong", K_LONG)
macro_int("IstaSignStep", long_wrong + 1)     # signs of the solution from here
macro_sci("IstaErrLong", long_err)
macro_sci("IstaBoundLong", L * R2 / (2 * K_LONG))
ratio = [L * R2 / (2 * k) / ista[k] for k in range(100, K + 1)]
macro("IstaRatioLo", min(ratio), 1)
macro("IstaRatioHi", max(ratio), 1)
# geometric decrease there: A restricted to the support is injective
sup1 = xs != 0
mJ1 = float(np.linalg.eigvalsh(A[:, sup1].T @ A[:, sup1])[0])
assert mJ1 > 0.01
rateJ1 = (1.0 - mJ1 / L) ** 2         # factor on the squared distance
macro("LassoMJ", mJ1, 3)
macro("LassoRateJ", rateJ1, 5)
assert np.array_equal(np.sign(x), np.sign(xs))
for k in range(1000):                 # the factor holds at each step
    d2_old = float(np.sum((x - xs) ** 2))
    x = Tlasso(x)
    assert np.array_equal(np.sign(x), np.sign(xs))
    assert float(np.sum((x - xs) ** 2)) <= rateJ1 * d2_old + 1e-18
# the lasso in the plane written with a matrix A: A^T A = Q, J = {1}
Apl = np.array([[np.sqrt(2.0), 1 / np.sqrt(2.0)], [0.0, np.sqrt(1.5)]])
assert np.allclose(Apl.T @ Apl, Q) and abs(1 - Q[0, 0] / 3.0 - 1 / 3) < 1e-12
# the solution is unique: |A^T(Ax-b)| < lam strictly off the support
assert np.max(np.abs(A.T @ (A @ xs - b))[~sup1]) < 0.995 * lam
dist_ista = [R2]
x = np.zeros(nu_)
for k in range(1, K + 1):
    x = Tlasso(x)
    dist_ista.append(float(np.sum((x - xs) ** 2)))
    assert dist_ista[k] <= dist_ista[k - 1] + 1e-12      # non-increasing
x_prev = np.zeros(nu_)
y = np.zeros(nu_)
t = 1.0
fista = [Flasso(x_prev) - Fs]
dist_fista = [float(np.sum((x_prev - xs) ** 2))]
for k in range(1, K + 1):
    x_new = Tlasso(y)
    t_new = (1.0 + np.sqrt(1.0 + 4.0 * t * t)) / 2.0
    assert t >= (k + 1) / 2.0 - 1e-12
    y = x_new + (t - 1.0) / t_new * (x_new - x_prev)
    x_prev, t = x_new, t_new
    fista.append(Flasso(x_new) - Fs)
    dist_fista.append(float(np.sum((x_new - xs) ** 2)))
    assert fista[k] <= 2 * L * R2 / (k + 1) ** 2 + 1e-12
ista, fista = np.array(ista), np.array(fista)
assert ista.min() > -1e-13 and fista.min() > -1e-13
up = np.nonzero(np.diff(fista) > 1e-9)[0]        # F(x_{k+1}) > F(x_k)
first_up = int(up[0])
macro_int("LassoRows", mo)
macro_int("LassoCols", nu_)
macro("LassoLam", lam, 4)
macro("LassoL", L, 2)
macro("LassoRsq", R2, 2)
macro("LassoFs", Fs, 4)
macro("LassoFzero", Flasso(np.zeros(nu_)), 3)
macro_int("LassoNonzero", int(np.sum(xs != 0)))
for k, tag in ((10, "Ten"), (100, "Hundred"), (1000, "Thousand")):
    macro_sci("IstaErr" + tag, ista[k])
    macro_sci("FistaErr" + tag, fista[k])
    macro_sci("IstaBound" + tag, L * R2 / (2 * k))
    macro_sci("FistaBound" + tag, 2 * L * R2 / (k + 1) ** 2)
macro_int("FistaUpStep", first_up)
macro("FistaUpBefore", fista[first_up], 5)
macro("FistaUpAfter", fista[first_up + 1], 5)
assert fista[first_up + 1] > fista[first_up]
# FISTA reaches the error 10^-2 while ISTA has not after K iterations
assert ista[K] > 1e-2
macro_int("FistaToTol", int(np.nonzero(fista <= 1e-2)[0][0]))
macro_int("LassoIters", K)
ks = sorted(set(list(range(1, 60))
                + [int(round(v)) for v in np.geomspace(60, K, 110)]))
with open(os.path.join(FIG, "proximal-lasso.dat"), "w") as out:
    out.write("k ista fista bista bfista\n")
    for k in ks:
        out.write(f"{k} {ista[k]:.3e} {fista[k]:.3e} "
                  f"{L * R2 / (2 * k):.3e} {2 * L * R2 / (k + 1) ** 2:.3e}\n")
lo, hi = max(first_up - 12, 1), first_up + 28
macro_int("ZoomLo", lo)
macro_int("ZoomHi", hi)
with open(os.path.join(FIG, "proximal-zoom.dat"), "w") as out:
    out.write("k ista fista\n")
    for k in range(lo, hi + 1):
        out.write(f"{k} {ista[k]:.5f} {fista[k]:.5f}\n")
# the distance of the FISTA iterates to the minimizer is not monotone
dist_fista = np.array(dist_fista)
dup = np.nonzero(np.diff(dist_fista) > 1e-9)[0]
first_dup = int(dup[0])
macro_int("FistaDistUpStep", first_dup)
macro("FistaDistBefore", dist_fista[first_dup], 4)
macro("FistaDistAfter", dist_fista[first_dup + 1], 4)
with open(os.path.join(FIG, "proximal-fista-dist.dat"), "w") as out:
    out.write("k ista fista\n")
    for k in range(1, 401):
        out.write(f"{k} {dist_ista[k]:.3e} {dist_fista[k]:.3e}\n")
# the first values of t_k and of the extrapolation coefficient
tt = [1.0]
for k in range(1, 6):
    tt.append((1.0 + np.sqrt(1.0 + 4.0 * tt[-1] ** 2)) / 2.0)
with open(os.path.join(FIG, "proximal-coef.dat"), "w") as out:
    out.write("k coef simple t half\n")
    tk = 1.0
    last = 0.0
    for k in range(1, 41):
        tn = (1.0 + np.sqrt(1.0 + 4.0 * tk * tk)) / 2.0
        out.write(f"{k} {(tk - 1.0) / tn:.5f} {(k - 1.0) / (k + 2.0):.5f} "
                  f"{tk:.5f} {(k + 1.0) / 2.0:.1f}\n")
        assert tk >= (k + 1.0) / 2.0
        assert last <= (tk - 1.0) / tn < 1.0       # increasing, below 1
        last = (tk - 1.0) / tn
        tk = tn
tk = 1.0
for k in range(1, 40):
    tk = (1.0 + np.sqrt(1.0 + 4.0 * tk * tk)) / 2.0
macro("Tforty", tk, 2)                       # t_40, against 41/2
macro("Ttwo", tt[1], 3)
macro("Tthree", tt[2], 3)
macro("Tfour", tt[3], 3)
macro("CoefTwo", (tt[1] - 1) / tt[2], 3)
macro("CoefThree", (tt[2] - 1) / tt[3], 3)

# ---------------------------------------------------------------------
# 7. A strongly convex smooth part: linear convergence
# ---------------------------------------------------------------------
rs = np.random.default_rng(4)
ms_, ns_ = 60, 20
As = rs.normal(size=(ms_, ns_)) / np.sqrt(ms_)
xts = np.zeros(ns_)
xts[rs.choice(ns_, 5, replace=False)] = 2.0 * rs.normal(size=5)
bs = As @ xts + 0.05 * rs.normal(size=ms_)
lams = 0.1 * float(np.max(np.abs(As.T @ bs)))
evs = np.linalg.eigvalsh(As.T @ As)
Ls, mst = float(evs[-1]), float(evs[0])
assert mst > 0
xss = lasso_cd(As, bs, lams)
assert kkt_residual(As, bs, lams, xss) < 1e-12
x = np.zeros(ns_)
R2s = float(np.sum(xss ** 2))
rate = 1.0 - mst / Ls
Ks = 60
rows = [(0, R2s, R2s)]
Fss = 0.5 * float(np.sum((As @ xss - bs) ** 2)) + lams * float(
    np.sum(np.abs(xss)))
# the support of the solution, and the constant of strong convexity of
# the smooth part restricted to the coordinates of the support
supp = np.nonzero(xss)[0]
mS = float(np.linalg.eigvalsh(As[:, supp].T @ As[:, supp])[0])
rateS = (1.0 - mS / Ls) ** 2          # factor on the squared distance
last_wrong = 0                        # last k where x_k has another pattern
d2_prev = R2s
for k in range(1, Ks + 1):
    x = soft(x - As.T @ (As @ x - bs) / Ls, lams / Ls)
    d2 = float(np.sum((x - xss) ** 2))
    if not np.array_equal(np.sign(x), np.sign(xss)):
        last_wrong = k
    elif last_wrong < k - 1 and d2 > 1e-24:
        # x_{k-1} and x_k have the signs of the solution: the step was
        # the same affine map for x_{k-1} and for the solution
        assert d2 <= rateS * d2_prev * (1 + 1e-9)
    d2_prev = d2
    assert d2 <= rate ** k * R2s + 1e-13
    Fk = 0.5 * float(np.sum((As @ x - bs) ** 2)) + lams * float(
        np.sum(np.abs(x)))
    assert Fk - Fss <= 0.5 * Ls * rate ** k * R2s + 1e-13
    rows.append((k, d2, rate ** k * R2s))
macro_int("StrongRows", ms_)
macro_int("StrongCols", ns_)
macro("StrongL", Ls, 3)
macro("StrongM", mst, 3)
macro("StrongRate", rate, 3)
assert 0 < last_wrong < 20
macro_int("StrongSupport", len(supp))
macro_int("StrongSignStep", last_wrong + 1)  # signs of the solution from here
macro("StrongMS", mS, 3)
macro("StrongRateS", rateS, 3)
macro("StrongRsq", R2s, 2)
with open(os.path.join(FIG, "proximal-strong.dat"), "w") as out:
    out.write("k dist bound\n")
    for k, d2, bd in rows:
        if d2 > 1e-13:
            out.write(f"{k} {d2:.3e} {bd:.3e}\n")

# ---------------------------------------------------------------------
# 8. Numbers typed in the exercises and their solutions
# ---------------------------------------------------------------------
# prox of the hinge  max(0, 1 - x), gamma = 2: z = -3, 0, 4
for z, expected in ((-3.0, -1.0), (0.0, 1.0), (4.0, 4.0), (-0.5, 1.0)):
    xs_ = np.linspace(-10, 10, 2_000_001)
    v = np.maximum(0, 1 - xs_) + (xs_ - z) ** 2 / 4.0
    assert abs(xs_[np.argmin(v)] - expected) < 1e-4
# prox of the ReLU max(0, x), gamma = 1: z = 3, 0.4, -2
for z, expected in ((3.0, 2.0), (0.4, 0.0), (-2.0, -2.0)):
    xs_ = np.linspace(-10, 10, 2_000_001)
    v = np.maximum(0, xs_) + (xs_ - z) ** 2 / 2.0
    assert abs(xs_[np.argmin(v)] - expected) < 1e-4
# projection on the l1 ball of radius 1 of z = (2, -1, 0.5)
ze = np.array([2.0, -1.0, 0.5])
qe, le = proj_l1_ball(ze, 1.0)
assert np.allclose(qe, [1.0, 0.0, 0.0]) and abs(le - 1.0) < 1e-12
# ... and the prox of |.|_inf with gamma = 1 at the same point
assert np.allclose(ze - qe, [1.0, -1.0, 0.5])
# support function of the box [0,1]^2, gamma = 2, z = (3, -1)
zb = np.array([3.0, -1.0])
pb = zb - 2.0 * np.clip(zb / 2.0, 0.0, 1.0)
assert np.allclose(pb, [1.0, -1.0])
check_prox(lambda y: float(np.sum(np.maximum(y, 0.0))), pb, zb, 2.0, rng)
# one FISTA step and two ISTA steps of the exercise in the plane:
#   f(x) = (x1 - 1)^2/2 + 2 (x2 + 1)^2,  h = |x|_1,  L = 4, start (3, 1)
Le = 4.0


def Te(y):
    return soft(y - np.array([y[0] - 1.0, 4.0 * (y[1] + 1.0)]) / Le,
                1.0 / Le)


e0 = np.array([3.0, 1.0])
e1 = Te(e0)
e2 = Te(e1)
assert np.allclose(e1, [2.25, -0.75])
assert np.allclose(e2, [1.6875, -0.75])
# its minimizer: x1 - 1 + 1 = 0 -> x1 = 0;  4 (x2 + 1) - 1 = 0 -> x2 = -3/4
ee = np.array([0.0, -0.75])
assert np.allclose(Te(ee), ee)
t2 = (1 + np.sqrt(5.0)) / 2
t3 = (1 + np.sqrt(1 + 4 * t2 ** 2)) / 2
y3 = e2 + (t2 - 1) / t3 * (e2 - e1)
macro("ExrCoef", (t2 - 1) / t3, 4)
macro("ExrYa", y3[0], 4)
macro("ExrXa", Te(y3)[0], 4)
macro("ExrIstaXa", Te(e2)[0], 4)
# non-expansiveness of the forward-backward map for eta <= 2/L, and its
# failure beyond: f(x) = x^2/2 (L = 1), h = 0, eta = 2.5
assert abs((1 - 2.5) * 1.0) > 1.0

# a step between 1/L and 2/L (f = x^2/2, L = 1, h = 0, eta = 1.9, x_0 = 1):
# the bound R^2/(2 eta k) of the theorem fails at k = 1
assert abs(0.5 * (1 - 1.9) ** 2 - 0.405) < 1e-12 and 0.405 > 1 / 3.8
# a zero reached only in the limit: f = (x - 1)^2/2, h = |x|, eta = 1/2
xl = 3.0
for k in range(1, 30):
    xl = float(soft(np.array([xl - 0.5 * (xl - 1.0)]), 0.5)[0])
    assert abs(xl - 3.0 * 0.5 ** k) < 1e-12 and xl > 0

# ---------------------------------------------------------------------
# 9. Small runs: FISTA on the line, the l1 ball of the plane
# ---------------------------------------------------------------------
# f(x) = (x - 3)^2/2, h = |x|, with L = 4 (f' is 1-Lipschitz), x_0 = 0


def line_step(y):
    return float(soft(np.array([y - (y - 3.0) / 4.0]), 0.25)[0])


def line_err(x):
    return 0.5 * (x - 3.0) ** 2 + abs(x) - 2.5


xo, y, t = 0.0, 0.0, 1.0
ys, xsl, ws = [], [], []
for k in range(1, 9):
    xn = line_step(y)
    v = t * xn - (t - 1.0) * xo - 2.0
    ys.append(y)
    xsl.append(xn)
    ws.append(t * t * line_err(xn) + 2.0 * v * v)      # W_k, L/2 = 2
    assert line_err(xn) <= 32.0 / (k + 1) ** 2
    tn = (1.0 + np.sqrt(1.0 + 4.0 * t * t)) / 2.0
    y = xn + (t - 1.0) / tn * (xn - xo)
    xo, t = xn, tn
assert ws[0] <= 8.0 and all(q <= p for p, q in zip(ws, ws[1:]))
pgl = [0.0]
for k in range(4):
    pgl.append(line_step(pgl[-1]))
assert pgl[1] == xsl[0] == 0.5 and pgl[2] == xsl[1] == 0.875
macro("LineYthree", ys[2], 4)
macro("LineXthree", xsl[2], 4)
macro("LineYfour", ys[3], 4)
macro("LineXfour", xsl[3], 4)
macro("LinePgThree", pgl[3], 4)
macro("LinePgFour", pgl[4], 4)
for w, tag in zip(ws, ("one", "two", "three", "four")):
    macro("LineW" + tag, w, 3)
macro("LineErrFour", line_err(xsl[3]), 3)
# projections on the l1 ball of radius 2: on an edge, on a corner
for z, level, p in (((3.0, 2.0), 1.5, (1.5, 0.5)),
                    ((3.0, 0.5), 1.0, (2.0, 0.0))):
    q, lev = proj_l1_ball(np.array(z), 2.0)
    assert np.allclose(q, p) and abs(lev - level) < 1e-12

with open(os.path.join(FIG, "proximal-data.tex"), "w") as out:
    out.write("% generated by tools/proximal_data.py -- do not edit\n")
    out.write("\n".join(macros) + "\n")
print("\n".join(macros))
