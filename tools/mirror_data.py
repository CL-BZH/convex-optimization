"""Data of the figures and examples of Chapter 10 (Subgradient Methods and
Mirror Descent).

Writes, in book/figures/:
  mirror-planar.dat    f(y) = |y1| + 3|y2| from x0 = (3, 1): the iterates of
                       the subgradient method with the constant step
                       1/sqrt(k) for the horizon k = PLANAR_K, with f(x_i)
                       and the best value so far;
  mirror-rates.dat     a consistent least-absolute-deviations problem
                       f(x) = (1/M) ||Ax - b||_1 (minimum 0 at a known point):
                       errors of the constant step of a fixed horizon, of the
                       decreasing step and of Polyak's step, each with the
                       bound proved in the chapter;
  mirror-strong.dat    f(x) = (m/2)||x||^2 + ||x - a||_1 on a ball: errors of
                       the weighted average and squared distance of the
                       iterates, with the two proved bounds;
  mirror-lower.dat     the hard function gamma * max(x_1..x_{k+1}) on the ball
                       of radius R: error of the subgradient method after k
                       steps, the lower bound R G / sqrt(k+1) and the upper
                       bound R G / sqrt(k);
  mirror-kl-*.dat, mirror-eu-*.dat   level curves, in the triangle that
                       represents the simplex of R^3, of p -> KL(p || y) and
                       of p -> (1/2)||p - y||^2;
  mirror-step-eg.dat, mirror-step-ps.dat   the point reached by one step
                       from the same point with the same subgradient, as a
                       function of the step size: exponentiated gradient and
                       projected subgradient;
  mirror-simplex.dat   a matrix game on the simplex of R^n: errors of the
                       averaged iterate for the entropy and for the Euclidean
                       method, with the two proved bounds;
  mirror-data.tex      the numbers quoted in the chapter.

Each algorithm is checked against an independent computation (see the
asserts): the projection on the simplex against a bisection on the
threshold, the exponentiated-gradient step against a direct minimization of
the function that defines the step, and every bound of the chapter against
the run.

Run from the repository root:  python3 tools/mirror_data.py
"""
import numpy as np

OUT = "book/figures/"
SCRIPT = "mirror_data.py"
mac = {}


def write_dat(name, header, rows, fmt="%.6g"):
    lines = [header] if header else []   # no header for "plot file"
    for row in rows:
        lines.append(" ".join(fmt % v for v in row))
    open(OUT + name, "w").write("\n".join(lines) + "\n")


# =====================================================================
# 1. The planar example f(y) = |y1| + 3|y2|, x0 = (3, 1)
# =====================================================================
def f_planar(y):
    return abs(y[0]) + 3 * abs(y[1])


def g_planar(y):
    # a subgradient: np.sign(0) = 0 is an element of [-1, 1]
    return np.array([np.sign(y[0]), 3 * np.sign(y[1])])


X0P = np.array([3.0, 1.0])
RP = np.linalg.norm(X0P)            # distance to the minimizer (0, 0)
GP = np.sqrt(10.0)                  # largest norm of a subgradient
PLANAR_K = 30


def planar_run(k):
    eta = RP / (GP * np.sqrt(k))
    xs = [X0P.copy()]
    for _ in range(k):
        xs.append(xs[-1] - eta * g_planar(xs[-1]))
    return eta, np.array(xs)


# the example done by hand in the chapter: k = 4, step 1/2
eta4, xs4 = planar_run(4)
assert abs(eta4 - 0.5) < 1e-12
assert np.allclose(xs4, [[3, 1], [2.5, -0.5], [2, 1], [1.5, -0.5], [1, 1]])
assert [f_planar(x) for x in xs4] == [6.0, 4.0, 5.0, 3.0, 4.0]
avg4 = xs4[:4].mean(axis=0)
assert np.allclose(avg4, [2.25, 0.25]) and f_planar(avg4) == 3.0

etaP, xsP = planar_run(PLANAR_K)
valsP = np.array([f_planar(x) for x in xsP])
bestP = np.minimum.accumulate(valsP)
write_dat("mirror-planar.dat", "i x y f best",
          [(i, xsP[i, 0], xsP[i, 1], valsP[i], bestP[i])
           for i in range(PLANAR_K + 1)])
boundP = RP * GP / np.sqrt(PLANAR_K)
avgP = xsP[:PLANAR_K].mean(axis=0)
assert bestP[PLANAR_K - 1] <= boundP and f_planar(avgP) <= boundP
ups = int(np.sum(np.diff(valsP[:PLANAR_K]) > 1e-12))
mac["mirPlanarK"] = "%d" % PLANAR_K
mac["mirPlanarBound"] = "%.3f" % boundP
mac["mirPlanarBest"] = "%.3f" % bestP[PLANAR_K - 1]
mac["mirPlanarAvg"] = "%.3f" % f_planar(avgP)
mac["mirPlanarUps"] = "%d" % ups

# Polyak's step on the same function: the values are multiplied by 0.8
xp = X0P.copy()
for i in range(6):
    g = g_planar(xp)
    xn = xp - f_planar(xp) / (g @ g) * g
    assert abs(f_planar(xn) - 0.8 * f_planar(xp)) < 1e-12
    xp = xn

# the bound (R^2 + G^2 sum eta^2) / (2 sum eta) for R = 3, G = 1 and the
# steps 1/(i+1), which tend to 0 and have a divergent sum
for kk, name in [(10, "Ten"), (100, "Hundred"), (1000, "Thousand")]:
    jj = np.arange(1, kk + 1)
    mac["mirHarm" + name] = "%.3f" % ((9 + np.sum(1.0 / jj ** 2))
                                      / (2 * np.sum(1.0 / jj)))
# |y| from x0 = 3 with the steps 1/(i+1) (sum divergent) and 2^-i (sum 2)
xa, xb = 3.0, 3.0
seqa = [xa]
for i in range(12):
    xa = xa - np.sign(xa) / (i + 1)
    xb = xb - np.sign(xb) * 2.0 ** (-i)
    seqa.append(xa)
    assert abs(xb - (1 + 2.0 ** (-i))) < 1e-12
for i, name in [(10, "Ten"), (11, "Eleven"), (12, "Twelve")]:
    mac["mirAbsHarm" + name] = "%.3f" % seqa[i]
assert seqa[10] > 0 > seqa[11] and seqa[12] > 0
# a step of the entropy on the simplex of R^2 (example of the lemma)
zq = np.exp(-1.0) / (1 + np.exp(-1.0))
hval = lambda z: z + z * np.log(2 * z) + (1 - z) * np.log(2 * (1 - z))
assert all(hval(zq) <= hval(t) + 1e-12 for t in np.linspace(1e-6, 1 - 1e-6,
                                                             20001))
mac["mirProxQ"] = "%.4f" % zq
mac["mirProxQc"] = "%.4f" % (1 - zq)
mac["mirProxVal"] = "%.4f" % hval(zq)
mac["mirProxValE"] = "%.4f" % np.log(2.0)
assert abs(hval(zq) + np.log(0.5 * np.exp(-1.0) + 0.5)) < 1e-12

# =====================================================================
# 2. Rates of the three step rules on a least-absolute-deviations problem
# =====================================================================
rng = np.random.default_rng(10)
N2, M2, K2 = 10, 30, 3000
A2 = rng.standard_normal((M2, N2))
xtrue = rng.standard_normal(N2)
b2 = A2 @ xtrue
assert np.linalg.matrix_rank(A2) == N2      # the minimizer is unique


def f2(x):
    return np.abs(A2 @ x - b2).sum() / M2


def g2(x):
    return A2.T @ np.sign(A2 @ x - b2) / M2


G2 = np.linalg.norm(A2, axis=1).sum() / M2   # bound on every subgradient
x0 = np.zeros(N2)
R2 = np.linalg.norm(x0 - xtrue)

# (a) constant step of the horizon K2
eta = R2 / (G2 * np.sqrt(K2))
x = x0.copy()
fa = []
suma = np.zeros(N2)
avga = []
for i in range(K2):
    fa.append(f2(x))
    suma += x
    avga.append(f2(suma / (i + 1)))
    gg = g2(x)
    assert np.linalg.norm(gg) <= G2 + 1e-12
    x = x - eta * gg
fa = np.array(fa)
besta = np.minimum.accumulate(fa)
js = np.arange(1, K2 + 1)
bounda = (R2 ** 2 + js * eta ** 2 * G2 ** 2) / (2 * js * eta)
assert np.all(besta <= bounda) and np.all(np.array(avga) <= bounda)
assert abs(bounda[-1] - R2 * G2 / np.sqrt(K2)) < 1e-12

# (b) decreasing step R / (G sqrt(i+1)), weighted average
x = x0.copy()
fb = []
sw = 0.0
sx = np.zeros(N2)
avgb = []
for i in range(K2):
    e = R2 / (G2 * np.sqrt(i + 1))
    fb.append(f2(x))
    sw += e
    sx += e * x
    avgb.append(f2(sx / sw))
    x = x - e * g2(x)
fb = np.array(fb)
bestb = np.minimum.accumulate(fb)
boundb = R2 * G2 * (2 + np.log(js)) / (4 * (np.sqrt(js + 1) - 1))
assert np.all(bestb <= boundb) and np.all(np.array(avgb) <= boundb)

# (c) Polyak's step (the minimum 0 is known)
x = x0.copy()
fc = []
dist = [np.linalg.norm(x - xtrue)]
for i in range(K2):
    v = f2(x)
    fc.append(v)
    gg = g2(x)
    if v > 0:
        x = x - v / (gg @ gg) * gg
    dist.append(np.linalg.norm(x - xtrue))
fc = np.array(fc)
bestc = np.minimum.accumulate(fc)
boundc = R2 * G2 / np.sqrt(js)
assert np.all(bestc <= boundc)
assert np.all(np.diff(dist) <= 1e-12)       # distances do not increase

idx = np.unique(np.round(np.logspace(0, np.log10(K2), 70)).astype(int))
# Polyak's values are written with the floor 1e-6, far below the frame of
# the figure: nearer to machine precision they depend on the platform
write_dat("mirror-rates.dat",
          "k besta avga bounda bestb avgb boundb bestc boundc",
          [(j, besta[j - 1], avga[j - 1], bounda[j - 1], bestb[j - 1],
            avgb[j - 1], boundb[j - 1], max(bestc[j - 1], 1e-6),
            boundc[j - 1]) for j in idx], fmt="%.5e")
mac["mirRatesN"] = "%d" % N2
mac["mirRatesM"] = "%d" % M2
mac["mirRatesK"] = "%d" % K2
mac["mirRatesR"] = "%.3f" % R2
mac["mirRatesG"] = "%.3f" % G2
mac["mirRatesBoundA"] = "%.4f" % bounda[-1]
mac["mirRatesBestA"] = "%.4f" % besta[-1]
mac["mirRatesAvgA"] = "%.4f" % avga[-1]
mac["mirRatesBoundB"] = "%.4f" % boundb[-1]
mac["mirRatesBestB"] = "%.4f" % bestb[-1]
mac["mirRatesAvgB"] = "%.4f" % avgb[-1]
kc = int(np.argmax(bestc < 1e-8)) + 1
assert bestc[kc - 1] < 1e-8
mac["mirRatesPolyakK"] = "%d" % kc
# first step at which Polyak's best value is below the frame of the figure
mac["mirRatesPolyakOut"] = "%d" % (int(np.argmax(bestc < 1e-4)) + 1)

# =====================================================================
# 3. The strongly convex case: (m/2)||x||^2 + ||x - a||_1 on a ball
# =====================================================================
N3, K3, MS = 10, 2000, 1.0
a3 = rng.uniform(-2.0, 2.0, N3)
RHO = np.linalg.norm(a3)                      # radius of the ball X
# minimizer, coordinate by coordinate: a_i if |m a_i| <= 1, sign(a_i)/m else
xs3 = np.where(np.abs(MS * a3) <= 1, a3, np.sign(a3) / MS)
assert np.linalg.norm(xs3) <= RHO


def f3(x):
    return MS / 2 * x @ x + np.abs(x - a3).sum()


def g3(x):
    return MS * x + np.sign(x - a3)


def proj_ball(x, rad):
    nx = np.linalg.norm(x)
    return x if nx <= rad else x * (rad / nx)


# the closed form is a minimizer: 0 is in the subdifferential at xs3
for i in range(N3):
    lo, hi = MS * xs3[i] - 1, MS * xs3[i] + 1
    if xs3[i] != a3[i]:
        lo = hi = MS * xs3[i] + np.sign(xs3[i] - a3[i])
    assert lo - 1e-12 <= 0 <= hi + 1e-12
fs3 = f3(xs3)
G3 = MS * RHO + np.sqrt(N3)
x = proj_ball(np.full(N3, RHO / np.sqrt(N3)), RHO)
rows = []
sw, sx = 0.0, np.zeros(N3)
best = np.inf
for i in range(K3 + 1):
    best = min(best, f3(x))
    sw += i
    sx += i * x
    gg = g3(x)
    assert np.linalg.norm(gg) <= G3 + 1e-12
    xn = proj_ball(x - 2 / (MS * (i + 1)) * gg, RHO)
    if i >= 1:                 # k = i: average of x_1..x_k, distance of x_{k+1}
        err = f3(sx / sw) - fs3
        d2 = np.sum((xn - xs3) ** 2)
        bv = 2 * G3 ** 2 / (MS * (i + 1))
        bd = 4 * G3 ** 2 / (MS ** 2 * (i + 1))
        assert -1e-12 <= err <= bv and d2 <= bd and best - fs3 <= bv
        rows.append((i, err, best - fs3, bv, d2, bd))
    x = xn
rows = np.array(rows)
idx3 = np.unique(np.round(np.logspace(0, np.log10(K3), 60)).astype(int))
write_dat("mirror-strong.dat", "k avg best boundv dist boundd",
          [tuple(rows[j - 1]) for j in idx3], fmt="%.5e")
mac["mirStrongN"] = "%d" % N3
mac["mirStrongK"] = "%d" % K3
mac["mirStrongG"] = "%.3f" % G3
mac["mirStrongRho"] = "%.3f" % RHO
mac["mirStrongErr"] = "%.5f" % rows[-1, 1]
mac["mirStrongBound"] = "%.5f" % rows[-1, 3]

# =====================================================================
# 4. The hard function of the lower bound
# =====================================================================
GAM, RL = 1.0, 1.0


def hard_oracle(x):
    # the subgradient gamma * e_j, j the FIRST index of a largest entry
    g = np.zeros(len(x))
    g[int(np.argmax(x))] = GAM
    return g


rows = []
for k in range(1, 101):
    n = k + 1
    eta = RL / (GAM * np.sqrt(k))
    x = np.zeros(n)
    pts = [x.copy()]
    for i in range(k):
        x = proj_ball(x - eta * hard_oracle(x), RL)
        pts.append(x.copy())
    pts = np.array(pts)
    fstar = -GAM * RL / np.sqrt(n)
    errs = GAM * pts.max(axis=1) - fstar
    avg_err = GAM * pts[:k].mean(axis=0).max() - fstar
    lower = RL * GAM / np.sqrt(k + 1)
    upper = RL * GAM / np.sqrt(k)
    assert np.all(errs >= lower - 1e-12) and avg_err >= lower - 1e-12
    assert errs[:k].min() <= upper + 1e-12 and avg_err <= upper + 1e-12
    # other points of the span of the subgradients received
    for _ in range(20):
        z = np.zeros(n)
        z[:k] = rng.standard_normal(k)
        z = proj_ball(z, RL * rng.uniform())
        assert GAM * z.max() - fstar >= lower - 1e-12
    rows.append((k, errs[:k].min(), lower, upper))
write_dat("mirror-lower.dat", "k err lower upper", rows)

# =====================================================================
# 5. Bregman divergences
# =====================================================================
def kl(p, q):
    s = p > 0
    return float(np.sum(p[s] * np.log(p[s] / q[s])))


def dent(x, y):
    # Bregman divergence of sum x_i log x_i on the positive orthant
    s = x > 0
    return float(np.sum(x[s] * np.log(x[s] / y[s])) - x.sum() + y.sum())


def gent(x):
    return 1 + np.log(x)


# the example with numbers: three points of the simplex of R^2
xa, ya, za = np.array([0.5, 0.5]), np.array([0.8, 0.2]), np.array([0.2, 0.8])
lhs = dent(xa, ya) + dent(ya, za) - dent(xa, za)
rhs = (gent(za) - gent(ya)) @ (xa - ya)
assert abs(lhs - rhs) < 1e-12
mac["mirTpXY"] = "%.4f" % dent(xa, ya)
mac["mirTpYZ"] = "%.4f" % dent(ya, za)
mac["mirTpXZ"] = "%.4f" % dent(xa, za)
mac["mirTpLhs"] = "%.4f" % lhs
mac["mirTpYX"] = "%.4f" % dent(ya, xa)
assert abs(float(mac["mirTpXY"]) + float(mac["mirTpYZ"])
           - float(mac["mirTpXZ"]) - float(mac["mirTpLhs"])) < 1.01e-4
# asymmetry and failure of the triangle inequality, in one variable
t1 = lambda x, y: x * np.log(x / y) - x + y
mac["mirAsymA"] = "%.4f" % t1(1.0, 2.0)
mac["mirAsymB"] = "%.4f" % t1(2.0, 1.0)
mac["mirTriA"] = "%.4f" % t1(4.0, 1.0)
mac["mirTriB"] = "%.4f" % t1(4.0, 2.0)
mac["mirTriC"] = "%.4f" % t1(2.0, 1.0)
assert t1(4.0, 1.0) > t1(4.0, 2.0) + t1(2.0, 1.0)
mac["mirTriSum"] = "%.4f" % (float(mac["mirTriB"]) + float(mac["mirTriC"]))
# Pinsker on random pairs (the strong convexity used on the simplex)
worst = np.inf
for _ in range(20000):
    n = int(rng.integers(2, 7))
    p, q = rng.dirichlet(np.ones(n)), rng.dirichlet(np.ones(n))
    worst = min(worst, kl(p, q) - 0.5 * np.abs(p - q).sum() ** 2)
assert worst >= -1e-12
# on the orthant the entropy is not strongly convex for the l1 norm
mac["mirOrthD"] = "%.4f" % t1(11.0, 10.0)
mac["mirOrthHalf"] = "0.5"
assert t1(11.0, 10.0) < 0.5

# level curves in the triangle (simplex of R^3)
S3 = np.sqrt(3.0) / 2


def tri(p):
    return p[1] + p[2] / 2, p[2] * S3


def level_curve(dfun, y, c, num=181):
    def ray(th):
        # the last point of the set {dfun <= c} on the ray from y with the
        # angle th, and the edge of the triangle it is on (-1: none)
        d = np.cos(th) * np.array([-1.0, 1.0, 0.0]) / np.sqrt(2) \
            + np.sin(th) * np.array([-1.0, -1.0, 2.0]) / np.sqrt(6)
        ts = [-y[i] / d[i] if d[i] < 0 else np.inf for i in range(3)]
        edge = int(np.argmin(ts))
        lo, hi = 0.0, ts[edge]
        if dfun(y + hi * d) > c:
            for _ in range(60):
                mid = (lo + hi) / 2
                if dfun(y + mid * d) > c:
                    hi = mid
                else:
                    lo = mid
            edge = -1
        else:
            lo = hi
        p = np.maximum(y + lo * d, 0)
        p[p < 1e-12] = 0.0
        return tri(p), edge

    pts = []
    ths = np.linspace(0, 2 * np.pi, num)
    for i, th in enumerate(ths):
        p, edge = ray(th)
        if i > 0 and edge != last:
            # the curve reaches, leaves or changes an edge between the two
            # angles: the corner is added, found by bisection on the angle
            lo, hi = ths[i - 1], th
            for _ in range(50):
                mid = (lo + hi) / 2
                if ray(mid)[1] == last:
                    lo = mid
                else:
                    hi = mid
            pts.append(ray(lo)[0])
        pts.append(p)
        last = edge
    return pts


YC = np.array([0.7, 0.2, 0.1])
LEVELS = [0.02, 0.08, 0.2]
for j, c in enumerate(LEVELS):
    write_dat("mirror-kl-%d.dat" % j, None,
              level_curve(lambda p: kl(np.maximum(p, 0), YC), YC, c))
    write_dat("mirror-eu-%d.dat" % j, None,
              level_curve(lambda p: 0.5 * np.sum((p - YC) ** 2), YC, c))
mac["mirLevelA"], mac["mirLevelB"], mac["mirLevelC"] = \
    ["%.2f" % c for c in LEVELS]
mac["mirCentreX"] = "%.4f" % tri(YC)[0]
mac["mirCentreY"] = "%.4f" % tri(YC)[1]
# the mass 0.1 given to the first coordinate of YC, taken from the second or
# from the third one
mac["mirMoveSecond"] = "%.3f" % kl(np.array([0.8, 0.1, 0.1]), YC)
mac["mirMoveThird"] = "%.3f" % kl(np.array([0.8, 0.2, 0.0]), YC)


# =====================================================================
# 6. One step on the simplex, as a function of the step size
# =====================================================================
def proj_simplex(z):
    # the algorithm of Chapter 7: sort, find the threshold, clip
    u = np.sort(z)[::-1]
    css = np.cumsum(u)
    r = np.arange(1, len(z) + 1)
    rho = np.nonzero(u - (css - 1) / r > 0)[0][-1]
    return np.maximum(z - (css[rho] - 1) / (rho + 1), 0)


def proj_simplex_bisect(z):
    # independent computation: bisection on the threshold tau, with
    # sum_i max(z_i - tau, 0) = 1
    lo, hi = z.min() - 1.0, z.max()
    for _ in range(200):
        mid = (lo + hi) / 2
        if np.maximum(z - mid, 0).sum() > 1:
            lo = mid
        else:
            hi = mid
    return np.maximum(z - (lo + hi) / 2, 0)


def eg_step(x, g, eta):
    w = x * np.exp(-eta * (g - g.min()))
    return w / w.sum()


for _ in range(500):
    n = int(rng.integers(2, 9))
    z = 2 * rng.standard_normal(n)
    assert np.allclose(proj_simplex(z), proj_simplex_bisect(z), atol=1e-10)
    # the step of exponentiated gradient minimizes eta<g,x> + KL(x || y)
    # over the simplex: no random point of the simplex does better
    y = rng.dirichlet(np.ones(n))
    g = rng.standard_normal(n)
    e = rng.uniform(0.1, 3.0)
    xplus = eg_step(y, g, e)
    val = e * g @ xplus + kl(xplus, y)
    assert abs(val + np.log(np.sum(y * np.exp(-e * g)))) < 1e-10
    for _ in range(40):
        t = rng.dirichlet(np.ones(n))
        assert e * g @ t + kl(t, y) >= val - 1e-12
        t = 0.98 * xplus + 0.02 * t
        assert e * g @ t + kl(t, y) >= val - 1e-12
    # the Euclidean step minimizes eta<g,x> + (1/2)||x - y||^2
    xe = proj_simplex(y - e * g)
    vale = e * g @ xe + 0.5 * np.sum((xe - y) ** 2)
    for _ in range(40):
        t = 0.9 * xe + 0.1 * rng.dirichlet(np.ones(n))
        assert e * g @ t + 0.5 * np.sum((t - y) ** 2) >= vale - 1e-12

XS = np.array([0.5, 0.3, 0.2])
GS = np.array([1.0, 0.0, -1.0])
etas = np.linspace(0, 4, 81)
write_dat("mirror-step-eg.dat", None,
          [tri(eg_step(XS, GS, e)) for e in etas])
write_dat("mirror-step-ps.dat", None,
          [tri(proj_simplex(XS - e * GS)) for e in etas])
e1 = eg_step(XS, GS, 1.0)
p1 = proj_simplex(XS - 1.0 * GS)
mac["mirStepEgA"], mac["mirStepEgB"], mac["mirStepEgC"] = \
    ["%.4f" % v for v in e1]
mac["mirStepPsA"], mac["mirStepPsB"], mac["mirStepPsC"] = \
    ["%.4f" % v for v in p1]
mac["mirStepEgTx"], mac["mirStepEgTy"] = ["%.4f" % v for v in tri(e1)]
mac["mirStepPsTx"], mac["mirStepPsTy"] = ["%.4f" % v for v in tri(p1)]
mac["mirStepXx"], mac["mirStepXy"] = ["%.4f" % v for v in tri(XS)]
wts = XS * np.exp(-GS)
mac["mirStepWA"], mac["mirStepWB"], mac["mirStepWC"] = \
    ["%.4f" % v for v in wts]
mac["mirStepWsum"] = "%.4f" % wts.sum()
# the unprojected Euclidean point x - g, drawn outside the triangle
mac["mirStepRawTx"], mac["mirStepRawTy"] = \
    ["%.4f" % v for v in tri(XS - GS)]

# =====================================================================
# 7. Entropy against Euclidean on the simplex: a matrix game
# =====================================================================
N7, K7 = 500, 3000
S = np.triu(rng.choice([-1.0, 1.0], size=(N7, N7)), 1)
A7 = S - S.T                                # skew-symmetric, entries 0, +-1
assert np.all(A7 == -A7.T)


def f7(x):
    return float(np.max(A7 @ x))            # the minimum over the simplex is 0


def g7(x):
    return A7[int(np.argmax(A7 @ x))]       # a row of an active index


G7 = 1.0                                    # bound in the l-infinity norm
G7E = np.sqrt(N7) * G7                      # Euclidean bound sqrt(n) G
ROWNORM = np.linalg.norm(A7, axis=1)
assert np.allclose(ROWNORM, np.sqrt(N7 - 1.0)) and np.all(ROWNORM <= G7E)
R7 = np.sqrt(1 - 1.0 / N7)
u7 = np.ones(N7) / N7
js7 = np.arange(1, K7 + 1)

# entropy: exponentiated gradient, step sqrt(2 log n / k) / G
eta = np.sqrt(2 * np.log(N7) / K7) / G7
x = u7.copy()
sx = np.zeros(N7)
ent_avg, ent_best = [], []
best = np.inf
for i in range(K7):
    v = f7(x)
    assert v >= -1e-12
    best = min(best, v)
    sx += x
    ent_avg.append(f7(sx / (i + 1)))
    ent_best.append(best)
    x = eg_step(x, g7(x), eta)
ent_bound = (np.log(N7) + js7 * eta ** 2 * G7 ** 2 / 2) / (js7 * eta)
assert np.all(np.array(ent_avg) <= ent_bound)
assert np.all(np.array(ent_best) <= ent_bound)
assert abs(ent_bound[-1] - G7 * np.sqrt(2 * np.log(N7) / K7)) < 1e-12

# Euclidean: projected subgradient, step R / (G_2 sqrt(k))
eta = R7 / (G7E * np.sqrt(K7))
x = u7.copy()
sx = np.zeros(N7)
eu_avg, eu_best = [], []
best = np.inf
for i in range(K7):
    v = f7(x)
    assert v >= -1e-12
    best = min(best, v)
    sx += x
    eu_avg.append(f7(sx / (i + 1)))
    eu_best.append(best)
    x = proj_simplex(x - eta * g7(x))
    assert abs(x.sum() - 1) < 1e-9 and x.min() >= 0
eu_bound = (R7 ** 2 + js7 * eta ** 2 * G7E ** 2) / (2 * js7 * eta)
assert np.all(np.array(eu_avg) <= eu_bound)
assert np.all(np.array(eu_best) <= eu_bound)
assert abs(eu_bound[-1] - G7 * np.sqrt((N7 - 1.0) / K7)) < 1e-12

idx7 = np.unique(np.round(np.logspace(0, np.log10(K7), 70)).astype(int))
write_dat("mirror-simplex.dat", "k entavg entbound euavg eubound",
          [(j, ent_avg[j - 1], ent_bound[j - 1], eu_avg[j - 1],
            eu_bound[j - 1]) for j in idx7], fmt="%.5e")
mac["mirSimplexN"] = "%d" % N7
mac["mirSimplexK"] = "%d" % K7
mac["mirSimplexLog"] = "%.3f" % np.log(N7)
mac["mirSimplexEntBound"] = "%.4f" % ent_bound[-1]
mac["mirSimplexEuBound"] = "%.4f" % eu_bound[-1]
mac["mirSimplexEntAvg"] = "%.4f" % ent_avg[-1]
mac["mirSimplexEuAvg"] = "%.4f" % eu_avg[-1]
mac["mirSimplexEntBest"] = "%.4f" % ent_best[-1]
mac["mirSimplexEuBest"] = "%.4f" % eu_best[-1]
mac["mirSimplexRatioBounds"] = "%.1f" % (eu_bound[-1] / ent_bound[-1])
mac["mirSimplexRatioRuns"] = "%.1f" % (eu_avg[-1] / ent_avg[-1])
# the two bounds as functions of n (constants of the corollary)
for n, name in [(2, "Two"), (3, "Three"), (4, "Four"), (100, "Hundred"),
                (10000, "Myriad")]:
    mac["mirCmpEnt" + name] = "%.3f" % np.sqrt(2 * np.log(n))
    mac["mirCmpEu" + name] = "%.3f" % np.sqrt(n - 1.0)

# the bound (R^2 + G^2 sum eta_i^2) / (2 sum eta_i) with R = G = 1 and the
# steps 1/(i+1)^a, for k = 10000
for pname, expo in (("Quarter", 0.25), ("Half", 0.5), ("ThreeQ", 0.75),
                    ("One", 1.0)):
    powst = np.arange(1, 10001.0) ** (-expo)
    mac["mirPow" + pname] = "%.3f" % (
        (1 + np.sum(powst ** 2)) / (2 * np.sum(powst)))
mac["mirCmpEntThousand"] = "%.1f" % np.sqrt(2 * np.log(1000))
mac["mirCmpEuThousand"] = "%.1f" % np.sqrt(999.0)
mac["mirTwoLogThree"] = "%.3f" % (2 * np.log(3))
mac["mirTwoLogFour"] = "%.3f" % (2 * np.log(4))
# the entropy bound is the smaller one exactly from n = 4 on
for n in list(range(2, 2001)) + [10 ** 4, 10 ** 5, 10 ** 6]:
    assert (2 * np.log(n) < n - 1.0) == (n >= 4)

# a linear function on the simplex of R^4 (pitfall "Both statements are
# upper bounds"): f(x) = x_2 + x_3 + x_4, minimum 0 at e_1, G = 1, k = 16.
# The projected subgradient method reaches e_1 exactly; the exponentiated
# gradient method, whose bound is the smaller one, never does.
NP, KP = 4, 16
cP = np.array([0.0, 1.0, 1.0, 1.0])
etaE = np.sqrt(2 * np.log(NP) / KP)             # entropy step, G = 1
etaU = np.sqrt((NP - 1.0) / KP) / NP            # Euclidean step, G = 1
xe = np.ones(NP) / NP
xu = np.ones(NP) / NP
valsE, valsU = [], []
for i in range(KP):
    valsE.append(cP @ xe)
    valsU.append(cP @ xu)
    xe = eg_step(xe, cP, etaE)
    xu = proj_simplex(xu - etaU * cP)
firstU = int(np.argmax(np.array(valsU) < 1e-14))
assert valsU[firstU] < 1e-14 < 1e-3 < valsU[firstU - 1]
assert min(valsE) > 1e-3 and etaE < np.sqrt((NP - 1.0) / KP)
# before the vertex: coordinate 1 grows by 3 eta / 4 per step, the others
# decrease by eta / 4, and 0.25 - i eta / 4 > 0 exactly for i < 1 / eta
assert firstU == int(np.ceil(1 / etaU))
assert abs(valsU[3] - 3 * (0.25 - 3 * etaU / 4)) < 1e-12
mac["mirPitK"] = "%d" % KP
mac["mirPitEntBound"] = "%.3f" % etaE
mac["mirPitEuBound"] = "%.3f" % np.sqrt((NP - 1.0) / KP)
mac["mirPitEuStep"] = "%.4f" % etaU
mac["mirPitEuDrop"] = "%.4f" % (etaU / 4)
mac["mirPitInvStep"] = "%.2f" % (1 / etaU)
mac["mirPitFirst"] = "%d" % firstU
mac["mirPitEntBest"] = "%.4f" % min(valsE)

# numbers of the solution of the exercise on Bregman projections:
# w = (1, 3), p = w / 4, z = (1/2, 1/2), entropy on the simplex of R^2
r5 = lambda v: float("%.5f" % v)
t_half, t_sixth, t_two, t_23 = (0.5 * np.log(0.5), 0.5 * np.log(1 / 6),
                                0.5 * np.log(2.0), 0.5 * np.log(2 / 3))
mac["mirPyLogHalf"] = "%.5f" % -t_half
mac["mirPyLogSixth"] = "%.5f" % -t_sixth
mac["mirPyLogTwoThirds"] = "%.5f" % -t_23
mac["mirPyLogFour"] = "%.5f" % np.log(4.0)
mac["mirPyZW"] = "%.5f" % (t_half + t_sixth + 3)
mac["mirPyZP"] = "%.5f" % (t_two + t_23)
mac["mirPyPW"] = "%.5f" % (3 - np.log(4.0))
assert abs(dent(np.array([0.5, 0.5]), np.array([1.0, 3.0]))
           - (t_half + t_sixth + 3)) < 1e-12
assert abs(r5(t_two + t_23) + r5(3 - np.log(4.0))
           - r5(t_half + t_sixth + 3)) < 1e-9
assert abs(r5(-t_half) - r5(-t_23) - r5(t_two + t_23)) < 1e-9
assert abs(3 - r5(-t_half) - r5(-t_sixth) - r5(t_half + t_sixth + 3)) < 1e-9
assert abs(3 - r5(np.log(4.0)) - r5(3 - np.log(4.0))) < 1e-9
mac["mirBisect"] = "%.2f" % (2.0 ** -20 * 1e7)
mac["mirBisectLower"] = "%.3f" % (1 / np.sqrt(21.0))

# ---------------------------------------------------------------------
lines = ["%% Generated by tools/%s -- do not edit by hand." % SCRIPT]
for key in sorted(mac):
    lines.append("\\newcommand{\\%s}{%s}" % (key, mac[key]))
open(OUT + "mirror-data.tex", "w").write("\n".join(lines) + "\n")
print("wrote", len(mac), "macros")
