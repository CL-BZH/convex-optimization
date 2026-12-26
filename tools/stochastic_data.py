"""Data of the figures and examples of Chapter 14 (Stochastic Gradient
Methods).

Every random run is repeated for the seeds 1, 2, ..., S (S = 50, written in
the chapter as \\stoSeeds): run number s draws its indices, or its data
stream, from numpy.random.default_rng(s).  For each plotted quantity the
files give the mean over the S runs and the 10% and 90% quantiles of the S
values (columns "mean", "lo", "hi").  The data sets themselves are drawn
once, from the seeds DATA_SEED_* below.

Writes, in book/figures/:
  stochastic-mean-cloud.dat   the N points of the mean-estimation example;
  stochastic-mean-path-c.dat, stochastic-mean-path-d.dat   one run (seed 1)
                       with the constant step and with the steps 1/(i+1);
  stochastic-mean-err.dat     squared distance to the mean: S runs for each
                       of the two step rules, with the exact expectations;
  stochastic-median.dat       f(x) = (1/N) sum_j ||x - a_j||_1 on a ball:
                       error of the weighted average for the decreasing
                       step, with the bound of the convex theorem;
  stochastic-median-const.dat the constant step of three horizons;
  stochastic-strong.dat       the same function plus (m/2)||x||^2: error of
                       the weighted average and squared distance, with the
                       two bounds of the strongly convex theorem;
  stochastic-ls.dat           least squares, constant steps of three sizes:
                       squared distance to the minimizer and the bounds;
  stochastic-batch-var.dat    variance of a mini-batch gradient, with and
                       without replacement: formulas and simulation;
  stochastic-batch-run.dat    least squares with batches of 1 and 10,
                       against the number of gradients computed;
  stochastic-risk.dat         one pass over a stream of samples against
                       many passes over 20 samples: expected risk;
  stochastic-svrg.dat         ridge logistic regression: gradient descent,
                       stochastic gradient and SVRG against the number of
                       gradients computed;
  stochastic-data.tex         the numbers quoted in the chapter.

Each run is compared with an independent computation (see the asserts):
minimizers come from closed forms, from numpy.linalg.lstsq or from Newton's
method, never from the stochastic runs; the exact expectations of the
mean-estimation example are compared with the simulation, and on a problem
with three data points every expectation is computed exactly by enumerating
all the index sequences and compared with the bounds of the chapter.

Run from the repository root:  python3 tools/stochastic_data.py
"""
import itertools

import numpy as np

OUT = "book/figures/"
SCRIPT = "stochastic_data.py"
mac = {}


def group(n):
    """An integer in digits, with a thin space before each group of three
    when it has five digits or more."""
    return "%d" % n if n < 10000 else f"{n:,}".replace(",", "\\,")


S = 50                                  # number of seeds
SEEDS = list(range(1, S + 1))
DATA_SEED_MEAN = 14
DATA_SEED_MEDIAN = 15
DATA_SEED_LS = 16
DATA_SEED_LOGISTIC = 17
mac["stoSeeds"] = "%d" % S


def write_dat(name, header, rows, fmt="%.5g"):
    lines = [header] if header else []
    for row in rows:
        lines.append(" ".join(fmt % v for v in row))
    open(OUT + name, "w").write("\n".join(lines) + "\n")


def sci(v):
    """LaTeX for a small number: mantissa with one decimal times 10^e."""
    m, e = ("%.1e" % v).split("e")
    return "\\ensuremath{%s\\cdot10^{%d}}" % (m, int(e))


def grid(K, per_decade=12):
    """Integers from 1 to K, about per_decade of them per factor 10."""
    g = np.unique(np.round(10 ** np.arange(0, np.log10(K) + 1e-9,
                                           1.0 / per_decade)).astype(int))
    return [int(v) for v in g if v <= K] + ([K] if g[-1] < K else [])


def stats(v):
    """Mean, 10% quantile and 90% quantile of the S values in v."""
    return float(np.mean(v)), float(np.quantile(v, 0.1)), \
        float(np.quantile(v, 0.9))


def indices(N, K):
    """Row s: the K indices of the run with seed s + 1, uniform on 0..N-1."""
    return np.array([np.random.default_rng(s).integers(N, size=K)
                     for s in SEEDS])


def proj_ball(X, rho):
    """Projection of each row of X on the closed ball of radius rho."""
    nx = np.linalg.norm(X, axis=1, keepdims=True)
    return X * np.minimum(1.0, rho / np.maximum(nx, 1e-300))


# =====================================================================
# 0. Three data points on the line: a = (0, 3, 6), f_j(x) = (x - a_j)^2 / 2
#    Exact expectations by enumeration of all the index sequences.
# =====================================================================
TOY = np.array([0.0, 3.0, 6.0])
toy_mean = TOY.mean()
toy_var = np.mean((TOY - toy_mean) ** 2)
assert toy_mean == 3.0 and toy_var == 6.0


def toy_f(x):
    return np.mean((x - TOY) ** 2) / 2


assert toy_f(3.0) == 3.0 and toy_f(0.0) == 7.5
# two steps from x0 = 0 with the step 1/2: the nine equally likely paths
toy_paths = {}
for j0, j1 in itertools.product(range(3), repeat=2):
    x1 = 0.0 - 0.5 * (0.0 - TOY[j0])
    x2 = x1 - 0.5 * (x1 - TOY[j1])
    toy_paths[(j0, j1)] = (x1, x2)
x1s = sorted({v[0] for v in toy_paths.values()})
assert x1s == [0.0, 1.5, 3.0]
E_x1 = np.mean([v[0] for v in toy_paths.values()])
E_d1 = np.mean([(v[0] - 3) ** 2 for v in toy_paths.values()])
E_d2 = np.mean([(v[1] - 3) ** 2 for v in toy_paths.values()])
assert E_x1 == 1.5 and E_d1 == 3.75 and abs(E_d2 - 2.4375) < 1e-12
# recursion E a_{i+1} = (1 - eta)^2 a_i + eta^2 sigma^2
assert E_d1 == 0.25 * 9 + 0.25 * 6 and E_d2 == 0.25 * 3.75 + 0.25 * 6
# one-step inequality at i = 0, y = 3: the right side
toy_Eg2 = np.mean((0.0 - TOY) ** 2)                       # = 15
toy_rhs = 9 - 2 * 0.5 * (toy_f(0.0) - toy_f(3.0)) + 0.25 * toy_Eg2
assert toy_Eg2 == 15 and toy_rhs == 8.25 and E_d1 <= toy_rhs
# conditional expectation of the squared distance after the second step,
# given the first index
for j0, x1 in enumerate([0.0, 1.5, 3.0]):
    ce = np.mean([(toy_paths[(j0, j1)][1] - 3) ** 2 for j1 in range(3)])
    assert abs(ce - (0.25 * (x1 - 3) ** 2 + 1.5)) < 1e-12
# values of f after one step from the minimizer x = 3 with the step 1/2
toy_after = [toy_f(3 - 0.5 * (3 - a)) for a in TOY]
assert toy_after == [4.125, 3.0, 4.125]
# biased sampling with the probabilities (1/2, 1/4, 1/4)
P_BIAS = np.array([0.5, 0.25, 0.25])
assert P_BIAS @ TOY == 2.25
# mini-batches of size 2: with replacement 6 / 2, without 6 / 2 * (1 / 2)
pairs = [np.mean([TOY[j], TOY[l]]) for j in range(3) for l in range(3)]
assert abs(np.mean((np.array(pairs) - 3) ** 2) - 3.0) < 1e-12
subsets = [np.mean([TOY[j], TOY[l]]) for j, l in
           itertools.combinations(range(3), 2)]
assert abs(np.mean((np.array(subsets) - 3) ** 2) - 1.5) < 1e-12

# exact expectations on the toy problem, k = 6 steps, against the bounds
def toy_enumerate(k, step, x0, proj=None):
    """E|x_k - 3|^2 and E f(average of x_0..x_{k-1}) over the 3^k paths."""
    Ed, Ef = 0.0, 0.0
    for seq in itertools.product(range(3), repeat=k):
        x, pts = x0, [x0]
        for i, j in enumerate(seq):
            x = x - step(i) * (x - TOY[j])
            if proj is not None:
                x = proj(x)
            pts.append(x)
        Ed += (x - 3) ** 2 / 3 ** k
        Ef += toy_f(np.mean(pts[:k])) / 3 ** k
    return Ed, Ef


for eta in (0.1, 0.5, 1.0):
    Ed, Ef = toy_enumerate(6, lambda i: eta, 0.0)
    exact = (1 - eta) ** 12 * 9 + eta * 6 * (1 - (1 - eta) ** 12) / (2 - eta)
    assert abs(Ed - exact) < 1e-12
    # smooth theorem: L = m = 1, sigma^2 = 6, R = 3
    assert Ed <= (1 - eta) ** 6 * 9 + eta * 6 + 1e-12
    assert Ef - 3 <= 9 / (2 * eta * 6) + eta * 6 / 2 + 1e-12
Ed, _ = toy_enumerate(6, lambda i: 1.0 / (i + 1), 0.0)
assert abs(Ed - 6.0 / 6) < 1e-12        # the sample mean: sigma^2 / k
assert 0.5 * 6 / (2 - 0.5) == 2.0
# the convex theorem on X = [0, 6] with k = 2: R = 3, G^2 = 15
toy_eta = 3 / np.sqrt(30.0)
assert 6 * toy_eta < 6                  # no projection is needed
toy_avg = np.mean([0.5 * (3 - 0.5 * toy_eta * a) ** 2 for a in TOY])
toy_bound = 3 * np.sqrt(15.0) / np.sqrt(2.0)
assert toy_avg <= toy_bound
mac["stoToyEta"] = "%.4f" % toy_eta
mac["stoToyAvgErr"] = "%.3f" % toy_avg
mac["stoToyBound"] = "%.3f" % toy_bound
# the strongly convex theorem on X = [0, 6], k = 1: x1 = P(2 a_I), x2 = a_I
x1v = np.clip(2 * TOY, 0, 6)
assert np.mean(0.5 * (x1v - 3) ** 2) == 4.5 and np.mean((TOY - 3) ** 2) == 6
# two components f1 = x^2 / 2, f2 = (x - 3)^2 (the SVRG example)
d1 = lambda x: x
d2 = lambda x: 2 * (x - 3)
df = lambda x: 0.5 * (d1(x) + d2(x))
fx = lambda x: 0.5 * (0.5 * x * x + (x - 3) ** 2)
assert df(2.0) == 0 and fx(2.0) == 1.5
sv = [d1(2.5) - d1(3.0) + df(3.0), d2(2.5) - d2(3.0) + df(3.0)]
assert sv == [1.0, 0.5] and np.mean(sv) == df(2.5) == 0.75
assert np.var([d1(2.5), d2(2.5)]) == 3.0625 and np.var(sv) == 0.0625
assert np.mean(np.square(sv)) == 0.625
assert 8 * (fx(2.5) - 1.5) + 8 * (fx(3.0) - 1.5) == 7.5

# =====================================================================
# 1. Mean estimation in the plane: f_j(x) = ||x - a_j||^2 / 2
# =====================================================================
rng = np.random.default_rng(DATA_SEED_MEAN)
NM = 40
AM = np.round(rng.normal(size=(NM, 2)) * [1.2, 0.8] + [1.0, 0.5], 3)
abar = AM.mean(0)
sig2M = float(np.mean(np.sum((AM - abar) ** 2, axis=1)))
X0M = np.array([-2.5, 3.0])
a0M = float(np.sum((X0M - abar) ** 2))
ETAM = 0.2
KM = 1000
write_dat("stochastic-mean-cloud.dat", "x y", AM)
idxM = indices(NM, KM)


def mean_runs(const):
    X = np.tile(X0M, (S, 1))
    d = np.empty((S, KM + 1))
    path = [X[0].copy()]
    for i in range(KM):
        d[:, i] = np.sum((X - abar) ** 2, axis=1)
        eta = ETAM if const else 1.0 / (i + 1)
        X = X - eta * (X - AM[idxM[:, i]])
        path.append(X[0].copy())
    d[:, KM] = np.sum((X - abar) ** 2, axis=1)
    return d, np.array(path)


dC, pathC = mean_runs(True)
dD, pathD = mean_runs(False)
KPATH = 60
write_dat("stochastic-mean-path-c.dat", "x y", pathC[:KPATH + 1])
write_dat("stochastic-mean-path-d.dat", "x y", pathD[:KPATH + 1])
rows = []
for k in grid(KM):
    exC = (1 - ETAM) ** (2 * k) * a0M + ETAM * sig2M * (
        1 - (1 - ETAM) ** (2 * k)) / (2 - ETAM)
    exD = sig2M / k
    bC = (1 - ETAM) ** k * a0M + ETAM * sig2M       # smooth theorem (ii)
    rows.append((k,) + stats(dC[:, k]) + (exC, bC) + stats(dD[:, k])
                + (exD,))
    # the simulation agrees with the exact expectations
    assert abs(np.mean(dC[:, k]) - exC) < 5 * np.std(dC[:, k]) / np.sqrt(S)
    assert abs(np.mean(dD[:, k]) - exD) < 5 * np.std(dD[:, k]) / np.sqrt(S)
    assert exC <= bC
write_dat("stochastic-mean-err.dat",
          "k cmean clo chi cexact cbound dmean dlo dhi dexact", rows)
floorM = ETAM * sig2M / (2 - ETAM)
mac["stoMeanN"] = "%d" % NM
mac["stoMeanEta"] = "%.1f" % ETAM
mac["stoMeanSigma"] = "%.3f" % sig2M
mac["stoMeanAzero"] = "%.2f" % a0M
mac["stoMeanFloor"] = "%.3f" % floorM
mac["stoMeanFloorBound"] = "%.3f" % (ETAM * sig2M)
mac["stoMeanK"] = "%d" % KM
mac["stoMeanPathK"] = "%d" % KPATH
mac["stoMeanSimC"] = "%.3f" % np.mean(dC[:, KM])
mac["stoMeanSimD"] = "%.5f" % np.mean(dD[:, KM])
mac["stoMeanExactD"] = "%.5f" % (sig2M / KM)
mac["stoMeanBarX"] = "%.3f" % abar[0]
mac["stoMeanBarY"] = "%.3f" % abar[1]

# =====================================================================
# 2. The median: f(x) = (1/N) sum_j ||x - a_j||_1 on a ball
# =====================================================================
rng = np.random.default_rng(DATA_SEED_MEDIAN)
ND, nD = 101, 10
AD = rng.normal(size=(ND, nD)) + rng.uniform(-1, 1, size=nD)
RHO = 4.0


def f_med(X, m=0.0):
    """Values of f at the rows of X."""
    return np.mean(np.sum(np.abs(X[:, None, :] - AD[None, :, :]), axis=2),
                   axis=1) + 0.5 * m * np.sum(X ** 2, axis=1)


xsD = np.median(AD, axis=0)             # N odd: the middle value
assert np.linalg.norm(xsD) < RHO
fsD = float(f_med(xsD[None, :])[0])
# independent check that xsD minimizes: one-sided slopes in each coordinate
for l in range(nD):
    below = np.sum(AD[:, l] < xsD[l])
    above = np.sum(AD[:, l] > xsD[l])
    assert below == above == (ND - 1) // 2
GD_ = np.sqrt(nD)                       # ||sign vector|| <= sqrt(n)
RD = float(np.linalg.norm(xsD))         # x0 = 0
KD = 10000
idxD = indices(ND, KD + 1)
gridD = grid(KD)


def median_decreasing():
    X = np.zeros((S, nD))
    num = np.zeros((S, nD))
    den = 0.0
    out = {}
    for i in range(KD):
        eta = RD / (GD_ * np.sqrt(i + 1))
        num += eta * X
        den += eta
        if i + 1 in gridD:
            out[i + 1] = f_med(num / den) - fsD
        X = proj_ball(X - eta * np.sign(X - AD[idxD[:, i]]), RHO)
    return out


errD = median_decreasing()
rows = []
for k in gridD:
    bound = RD * GD_ * (2 + np.log(k)) / (4 * (np.sqrt(k + 1) - 1))
    st = stats(errD[k])
    assert st[0] <= bound and np.min(errD[k]) >= -1e-12
    rows.append((k,) + st + (bound, RD * GD_ / np.sqrt(k)))
write_dat("stochastic-median.dat", "k mean lo hi bound bconst", rows)
rows = []
for K in (100, 1000, 10000):
    eta = RD / (GD_ * np.sqrt(K))
    X = np.zeros((S, nD))
    avg = np.zeros((S, nD))
    for i in range(K):
        avg += X / K
        X = proj_ball(X - eta * np.sign(X - AD[idxD[:, i]]), RHO)
    st = stats(f_med(avg) - fsD)
    assert st[0] <= RD * GD_ / np.sqrt(K)
    rows.append((K,) + st + (RD * GD_ / np.sqrt(K),))
    mac["stoMedConst" + {100: "A", 1000: "B", 10000: "C"}[K]] = \
        "%.4f" % st[0]
    mac["stoMedConstBound" + {100: "A", 1000: "B", 10000: "C"}[K]] = \
        "%.4f" % (RD * GD_ / np.sqrt(K))
write_dat("stochastic-median-const.dat", "k mean lo hi bound", rows)
mac["stoMedN"] = "%d" % ND
mac["stoMedDim"] = "%d" % nD
mac["stoMedRho"] = "%g" % RHO
mac["stoMedR"] = "%.3f" % RD
mac["stoMedG"] = "%.3f" % GD_
mac["stoMedFstar"] = "%.3f" % fsD
mac["stoMedK"] = group(KD)
mac["stoMedErr"] = "%.4f" % np.mean(errD[KD])
mac["stoMedLo"] = "%.4f" % np.quantile(errD[KD], 0.1)
mac["stoMedHi"] = "%.4f" % np.quantile(errD[KD], 0.9)
mac["stoMedBound"] = "%.4f" % (RD * GD_ * (2 + np.log(KD))
                               / (4 * (np.sqrt(KD + 1) - 1)))

# ---- the same function plus (m/2)||x||^2: strongly convex -------------
MS = 0.5


def strong_min_1d(a, m):
    """Minimizer of t -> (m/2) t^2 + mean |t - a_j| (a sorted, distinct).

    The derivative m t + (2 c - N) / N, where c is the number of a_j below
    t, increases with t; the minimizer is the zero of the derivative on a
    piece between two data points, or the data point where the
    subdifferential contains 0."""
    N = len(a)
    for c in range(N + 1):               # c points below t
        t = -(2 * c - N) / (N * m)
        lo = -np.inf if c == 0 else a[c - 1]
        hi = np.inf if c == N else a[c]
        if lo < t < hi:
            return t
    for c in range(N):                   # at the data point a[c]
        left = m * a[c] + (2 * c - N) / N
        right = m * a[c] + (2 * (c + 1) - N) / N
        if left <= 0 <= right:
            return a[c]
    raise AssertionError


xsS = np.array([strong_min_1d(np.sort(AD[:, l]), MS) for l in range(nD)])
assert np.linalg.norm(xsS) < RHO
fsS = float(f_med(xsS[None, :], MS)[0])
# independent check: no coordinate move improves the value
for l in range(nD):
    for h in (1e-4, -1e-4, 1e-2, -1e-2):
        y = xsS.copy()
        y[l] += h
        assert f_med(y[None, :], MS)[0] > fsS
GS = MS * RHO + np.sqrt(nD)
KS = 10000
gridS = grid(KS)
X = np.zeros((S, nD))
wsum = np.zeros((S, nD))
errS, distS = {}, {}
for i in range(KS + 1):
    if i >= 1:
        wsum += i * X
        if i in gridS:
            errS[i] = f_med(wsum * (2.0 / (i * (i + 1))), MS) - fsS
    eta = 2.0 / (MS * (i + 1))
    X = proj_ball(X - eta * (np.sign(X - AD[idxD[:, i]]) + MS * X), RHO)
    if i in gridS:                        # X is now x_{i+1}
        distS[i] = np.sum((X - xsS) ** 2, axis=1)
rows = []
for k in gridS:
    b1 = 2 * GS ** 2 / (MS * (k + 1))
    b2 = 4 * GS ** 2 / (MS ** 2 * (k + 1))
    s1, s2 = stats(errS[k]), stats(distS[k])
    assert s1[0] <= b1 and s2[0] <= b2 and np.min(errS[k]) >= -1e-12
    rows.append((k,) + s1 + (b1,) + s2 + (b2,))
write_dat("stochastic-strong.dat",
          "k fmean flo fhi fbound dmean dlo dhi dbound", rows)
mac["stoStrongM"] = "%g" % MS
mac["stoStrongG"] = "%.3f" % GS
mac["stoStrongErr"] = "%.5f" % np.mean(errS[KS])
mac["stoStrongBound"] = "%.4f" % (2 * GS ** 2 / (MS * (KS + 1)))
mac["stoStrongDist"] = "%.5f" % np.mean(distS[KS])
mac["stoStrongDistBound"] = "%.4f" % (4 * GS ** 2 / (MS ** 2 * (KS + 1)))
# the bound divided by the mean at k = KS, and the slopes of the straight
# lines fitted to the plotted means (logarithms, least squares) for k >= KFIT
mac["stoStrongFactor"] = "%.0f" % (
    2 * GS ** 2 / (MS * (KS + 1)) / np.mean(errS[KS]))
mac["stoStrongDistFactor"] = "%.0f" % (
    4 * GS ** 2 / (MS ** 2 * (KS + 1)) / np.mean(distS[KS]))
KFIT = 100
fit = [k for k in gridS if k >= KFIT]
for name, d in (("stoStrongSlope", errS), ("stoStrongDistSlope", distS)):
    mac[name] = "%.2f" % np.polyfit(
        np.log(fit), [np.log(np.mean(d[k])) for k in fit], 1)[0]
mac["stoStrongFitFrom"] = "%d" % KFIT

# =====================================================================
# 3. Least squares: f_j(x) = (<a_j, x> - b_j)^2 / 2
# =====================================================================
rng = np.random.default_rng(DATA_SEED_LS)
NL, nL = 200, 5
AL = rng.normal(size=(NL, nL))
bL = AL @ rng.normal(size=nL) + 0.5 * rng.normal(size=NL)
xsL = np.linalg.lstsq(AL, bL, rcond=None)[0]
assert np.linalg.norm(AL.T @ (AL @ xsL - bL)) < 1e-9     # normal equations
HL = AL.T @ AL / NL
LL = float(np.max(np.sum(AL ** 2, axis=1)))       # each f_j is L-smooth
mL = float(np.linalg.eigvalsh(HL)[0])
LfL = float(np.linalg.eigvalsh(HL)[-1])
resL = AL @ xsL - bL
sigsL = float(np.mean(resL ** 2 * np.sum(AL ** 2, axis=1)))   # at x_star
a0L = float(np.sum(xsL ** 2))                      # x0 = 0
KL = 20000
idxL = indices(NL, KL)
gridL = grid(KL)
cols = {}
for tag, div in (("a", 1), ("b", 4), ("c", 16)):
    eta = 1.0 / (2 * LL * div)
    X = np.zeros((S, nL))
    d = {}
    for i in range(KL + 1):
        if i in gridL:
            d[i] = np.sum((X - xsL) ** 2, axis=1)
        if i < KL:
            J = idxL[:, i]
            r = np.sum(AL[J] * X, axis=1) - bL[J]
            X = X - eta * r[:, None] * AL[J]
    cols[tag] = (eta, d)
    mac["stoLsEta" + tag.upper()] = "%.4f" % eta
    mac["stoLsFloor" + tag.upper()] = "%.3g" % np.mean(d[KL])
    mac["stoLsFloorBound" + tag.upper()] = "%.3g" % (2 * eta * sigsL / mL)
rows = []
for k in gridL:
    row = [k]
    for tag in "abc":
        eta, d = cols[tag]
        bound = (1 - eta * mL) ** k * a0L + 2 * eta * sigsL / mL
        st = stats(d[k])
        assert st[0] <= bound
        row += list(st) + [bound]
    rows.append(row)
write_dat("stochastic-ls.dat", "k amean alo ahi abound bmean blo bhi bbound "
          "cmean clo chi cbound", rows)
mac["stoLsN"] = "%d" % NL
mac["stoLsDim"] = "%d" % nL
mac["stoLsL"] = "%.2f" % LL
mac["stoLsLf"] = "%.2f" % LfL
mac["stoLsM"] = "%.3f" % mL
mac["stoLsSigma"] = "%.3f" % sigsL
mac["stoLsAzero"] = "%.2f" % a0L
mac["stoLsK"] = group(KL)
# ratio of the plateaus of two successive steps (the step is divided by 4)
mac["stoLsRatioAB"] = "%.2f" % (np.mean(cols["a"][1][KL])
                                / np.mean(cols["b"][1][KL]))
mac["stoLsRatioBC"] = "%.2f" % (np.mean(cols["b"][1][KL])
                                / np.mean(cols["c"][1][KL]))

# The expectations themselves, without random draws.  With d = x - x_star
# and the residual r_j at x_star, a step is d <- d - eta (<a_j, d> + r_j) a_j,
# so E d and E d d^T satisfy a linear recursion.  First k at which
# E||x_k - x_star||^2 is at most 1.2 times its limit:


def ls_exact(eta, K):
    mu = -xsL
    M = np.outer(mu, mu)
    tr = [np.trace(M)]
    for _ in range(K):
        # q_j = E (<a_j, d> + r_j)^2
        q = np.sum((AL @ M) * AL, axis=1) + 2 * resL * (AL @ mu) \
            + resL ** 2
        M = M - eta * (HL @ M + M @ HL) \
            + eta ** 2 * (AL * q[:, None]).T @ AL / NL
        mu = mu - eta * HL @ mu
        tr.append(np.trace(M))
    return np.array(tr)


near = []
for tag, KE in (("a", 2000), ("b", 8000), ("c", 32000)):
    eta, d = cols[tag]
    ex = ls_exact(eta, KE)
    assert abs(ex[-1] / ex[KE // 2] - 1) < 1e-6          # the limit
    for k in gridL:                      # the simulation agrees with it
        if k <= KE:
            assert abs(np.mean(d[k]) - ex[k]) \
                < 5 * np.std(d[k]) / np.sqrt(S) + 1e-12
    near.append(int(np.argmax(ex <= 1.2 * ex[-1])))
    mac["stoLsNear" + tag.upper()] = "%d" % near[-1]
assert 4 < near[1] / near[0] < 5 and 4 < near[2] / near[1] < 5

# =====================================================================
# 4. Mini-batches
# =====================================================================
# variance of the mini-batch gradient of the mean-estimation example at any
# point: formulas and a simulation with 20000 draws (seed 1)
rngB = np.random.default_rng(1)
DRAWS = 20000
rows = []
for B in (1, 2, 4, 5, 8, 10, 16, 20, 30, 40):
    vw = sig2M / B
    vo = sig2M / B * (NM - B) / (NM - 1)
    Jw = rngB.integers(NM, size=(DRAWS, B))
    sw = np.mean(np.sum((AM[Jw].mean(1) - abar) ** 2, axis=1))
    Jo = np.array([rngB.permutation(NM)[:B] for _ in range(DRAWS)])
    so = np.mean(np.sum((AM[Jo].mean(1) - abar) ** 2, axis=1))
    assert abs(sw - vw) < 0.05 * vw + 1e-12
    assert abs(so - vo) < 0.05 * vo + 1e-12
    rows.append((B, vw, vo, sw, so))
write_dat("stochastic-batch-var.dat", "B with without simwith simwithout",
          rows)
mac["stoBatchDraws"] = group(DRAWS)
# exact check of the two formulas on the three points 0, 3, 6 (above), and
# on the plane data for B = 2 by enumeration
enum_w = np.mean([np.sum(((AM[j] + AM[l]) / 2 - abar) ** 2)
                  for j in range(NM) for l in range(NM)])
enum_o = np.mean([np.sum(((AM[j] + AM[l]) / 2 - abar) ** 2)
                  for j, l in itertools.combinations(range(NM), 2)])
assert abs(enum_w - sig2M / 2) < 1e-12
assert abs(enum_o - sig2M / 2 * (NM - 2) / (NM - 1)) < 1e-12

# least squares with batches of size 1 and 10 (with replacement), the same
# step, against the number of gradients of the f_j computed
ETAB = 1.0 / (2 * LL)
EVALS = 20000
gridB = [10 * g for g in grid(EVALS // 10)]
colsB = {}
for B in (1, 10):
    X = np.zeros((S, nL))
    d = {}
    steps = EVALS // B
    Jall = idxL[:, :steps * B].reshape(S, steps, B)
    for i in range(steps + 1):
        if i * B in gridB:
            d[i * B] = np.sum((X - xsL) ** 2, axis=1)
        if i < steps:
            J = Jall[:, i, :]                          # (S, B)
            r = np.einsum("sbn,sn->sb", AL[J], X) - bL[J]
            X = X - ETAB * np.einsum("sb,sbn->sn", r, AL[J]) / B
    colsB[B] = d
rows = [(e,) + stats(colsB[1][e]) + stats(colsB[10][e]) for e in gridB]
write_dat("stochastic-batch-run.dat", "evals omean olo ohi tmean tlo thi",
          rows)
mac["stoBatchFloorOne"] = "%.3g" % np.mean(colsB[1][EVALS])
mac["stoBatchFloorTen"] = "%.3g" % np.mean(colsB[10][EVALS])
mac["stoBatchRatio"] = "%.1f" % (np.mean(colsB[1][EVALS])
                                 / np.mean(colsB[10][EVALS]))
mac["stoBatchEvals"] = group(EVALS)

# =====================================================================
# 5. One pass over a stream: Z = c + U, U uniform on [-1, 1]^n,
#    loss ||x - z||_1, risk F(x) = sum_l E|x_l - Z_l|
# =====================================================================
nR = 5
CR = np.array([0.6, -0.4, 0.3, 0.5, -0.2])
RHOR = 2.0


def risk(X):
    """F at the rows of X: E|t - (c + U)| = (1 + (t - c)^2) / 2 if
    |t - c| <= 1, and |t - c| otherwise."""
    D = np.abs(X - CR)
    return np.sum(np.where(D <= 1, (1 + D ** 2) / 2, D), axis=1)


FsR = nR / 2.0                           # at x = c
assert abs(risk(CR[None, :])[0] - FsR) < 1e-15
# the formula against a Monte Carlo estimate at a random point
rngT = np.random.default_rng(2)
xt = rngT.uniform(-2, 2, size=nR)
Zt = CR + rngT.uniform(-1, 1, size=(400000, nR))
assert abs(np.mean(np.sum(np.abs(xt - Zt), axis=1))
           - risk(xt[None, :])[0]) < 0.01
RR = float(np.linalg.norm(CR))           # x0 = 0
GR = np.sqrt(nR)
KR = 10000
NREUSE = 20
gridR = sorted(set(grid(KR)) | {NREUSE})
streams = np.array([CR + np.random.default_rng(s).uniform(-1, 1,
                                                          size=(KR, nR))
                    for s in SEEDS])                    # (S, KR, n)
# the indices of the second run are drawn from the seeds 101, ..., 100 + S
reuse_idx = np.array([np.random.default_rng(100 + s).integers(
    NREUSE, size=KR) for s in SEEDS])
outR = {}
for mode in ("stream", "reuse"):
    X = np.zeros((S, nR))
    num = np.zeros((S, nR))
    den = 0.0
    d = {}
    for i in range(KR):
        eta = RR / (GR * np.sqrt(i + 1))
        num += eta * X
        den += eta
        if i + 1 in gridR:
            d[i + 1] = risk(num / den) - FsR
        if mode == "stream":
            Z = streams[:, i, :]
        else:
            Z = streams[np.arange(S), reuse_idx[:, i], :]
        X = proj_ball(X - eta * np.sign(X - Z), RHOR)
    outR[mode] = d
rows = []
for k in gridR:
    bound = RR * GR * (2 + np.log(k)) / (4 * (np.sqrt(k + 1) - 1))
    st = stats(outR["stream"][k])
    assert st[0] <= bound and np.min(outR["stream"][k]) >= 0
    rows.append((k,) + st + (bound,) + stats(outR["reuse"][k]))
write_dat("stochastic-risk.dat", "k mean lo hi bound rmean rlo rhi", rows)
# risk of the coordinatewise median of the first 20 samples
med20 = np.median(streams[:, :NREUSE, :], axis=1)
mac["stoRiskDim"] = "%d" % nR
mac["stoRiskK"] = group(KR)
mac["stoRiskReuse"] = "%d" % NREUSE
mac["stoRiskR"] = "%.3f" % RR
mac["stoRiskG"] = "%.3f" % GR
mac["stoRiskStream"] = "%.5f" % np.mean(outR["stream"][KR])
mac["stoRiskBound"] = "%.4f" % (RR * GR * (2 + np.log(KR))
                                / (4 * (np.sqrt(KR + 1) - 1)))
mac["stoRiskReused"] = "%.4f" % np.mean(outR["reuse"][KR])
# the smallest of the plotted means of the second experiment
kmin = min(gridR, key=lambda k: np.mean(outR["reuse"][k]))
mac["stoRiskReusedMin"] = "%.4f" % np.mean(outR["reuse"][kmin])
mac["stoRiskReusedMinK"] = "%d" % kmin
mac["stoRiskMedian"] = "%.4f" % np.mean(risk(med20) - FsR)
mac["stoRiskStreamTwenty"] = "%.4f" % np.mean(outR["stream"][NREUSE])

# =====================================================================
# 6. Ridge logistic regression: gradient descent, SGD and SVRG
#    f_j(x) = log(1 + exp(-b_j <a_j, x>)) + (lam/2) ||x||^2, ||a_j|| = 1
# =====================================================================
rng = np.random.default_rng(DATA_SEED_LOGISTIC)
NG, nG = 2000, 20
u = np.ones(nG) / np.sqrt(nG)
AG = 2.0 * u + rng.normal(size=(NG, nG))
AG /= np.linalg.norm(AG, axis=1, keepdims=True)
wtrue = rng.normal(size=nG)
bG = np.where(AG @ wtrue + 0.5 * rng.normal(size=NG) > np.median(
    AG @ wtrue), 1.0, -1.0)
LAM = 0.0025
CG = AG * bG[:, None]                    # rows b_j a_j


def f_log(x):
    return float(np.mean(np.logaddexp(0.0, -CG @ x)) + LAM / 2 * x @ x)


def grad_log(x):
    return -CG.T @ (1.0 / (1.0 + np.exp(CG @ x))) / NG + LAM * x


def hess_log(x):
    s = 1.0 / (1.0 + np.exp(CG @ x))
    return (CG * (s * (1 - s))[:, None]).T @ CG / NG + LAM * np.eye(nG)


xsG = np.zeros(nG)
for _ in range(50):                      # Newton's method
    xsG = xsG - np.linalg.solve(hess_log(xsG), grad_log(xsG))
assert np.linalg.norm(grad_log(xsG)) < 1e-14
fsG = f_log(xsG)
LG = 0.25 + LAM                          # each f_j: ||a_j||^2 / 4 + lam
LfG = float(np.linalg.eigvalsh(AG.T @ AG)[-1] / (4 * NG) + LAM)
kappaG = LG / LAM
TG = int(np.ceil(20 * kappaG))
ETAG = 1.0 / (10 * LG)
EPOCHS = 5
PASSES = EPOCHS * (NG + 2 * TG) / NG     # gradients computed / N
x0G = np.zeros(nG)
gap0 = f_log(x0G) - fsG


def batch_f(X):
    return np.mean(np.logaddexp(0.0, -X @ CG.T), axis=1) \
        + LAM / 2 * np.sum(X ** 2, axis=1)


def comp_grad(X, J):
    """Gradients of f_J at the rows of X (one index per row)."""
    C = CG[J]
    return -C / (1.0 + np.exp(np.sum(C * X, axis=1)))[:, None] + LAM * X


idxG = indices(NG, EPOCHS * TG)
# SVRG, S runs at once; the gap is recorded at the start of each epoch
W = np.tile(x0G, (S, 1))
svrg = [batch_f(W) - fsG]
for s in range(EPOCHS):
    V = np.array([grad_log(w) for w in W])
    X = W.copy()
    acc = np.zeros_like(X)
    for t in range(TG):
        acc += X
        J = idxG[:, s * TG + t]
        X = X - ETAG * (comp_grad(X, J) - comp_grad(W, J) + V)
    W = acc / TG
    svrg.append(batch_f(W) - fsG)
svrg = np.array(svrg)                    # (EPOCHS + 1, S)
rhoG = (1 / (LAM * ETAG * TG) + 2 * LG * ETAG) / (1 - 2 * LG * ETAG)
assert rhoG <= 7 / 8 + 1e-12
for s in range(1, EPOCHS + 1):
    assert np.mean(svrg[s]) <= rhoG ** s * gap0
    assert np.min(svrg[s]) > 0
# SGD with the same constant step, the same number of gradients
KSGD = int(EPOCHS * (NG + 2 * TG))
idxS_ = np.array([np.random.default_rng(100 + s).integers(NG, size=KSGD)
                  for s in SEEDS])
X = np.tile(x0G, (S, 1))
rec_every = (NG + 2 * TG)
sgd = [batch_f(X) - fsG]
for i in range(KSGD):
    X = X - ETAG * comp_grad(X, idxS_[:, i])
    if (i + 1) % rec_every == 0:
        sgd.append(batch_f(X) - fsG)
sgd = np.array(sgd)
# gradient descent with the step 1 / L_f: N gradients per step
x = x0G.copy()
gd = {0.0: f_log(x) - fsG}
steps_gd = int(np.floor(PASSES))
for i in range(steps_gd):
    x = x - grad_log(x) / LfG
    gd[i + 1.0] = f_log(x) - fsG
rows = []
for s in range(EPOCHS + 1):
    p = s * (NG + 2 * TG) / NG
    rows.append((p,) + stats(svrg[s]) + stats(sgd[s]) + (rhoG ** s * gap0,))
write_dat("stochastic-svrg.dat",
          "passes vmean vlo vhi smean slo shi vbound", rows, fmt="%.4g")
write_dat("stochastic-svrg-gd.dat", "passes gap",
          sorted(gd.items()), fmt="%.4g")
mac["stoLogN"] = "%d" % NG
mac["stoLogDim"] = "%d" % nG
mac["stoLogLam"] = "%g" % LAM
mac["stoLogL"] = "%.4f" % LG
mac["stoLogLf"] = "%.4f" % LfG
mac["stoLogKappa"] = "%.0f" % kappaG
mac["stoLogKappaF"] = "%.1f" % (LfG / LAM)
mac["stoLogT"] = "%d" % TG
mac["stoLogEta"] = "%.3f" % ETAG
mac["stoLogEpochs"] = "%d" % EPOCHS
mac["stoLogEpochCost"] = "%d" % (NG + 2 * TG)
mac["stoLogPasses"] = "%.1f" % PASSES
mac["stoLogGapZero"] = "%.4f" % gap0
mac["stoLogRho"] = "%.3f" % rhoG
mac["stoLogSvrgEnd"] = sci(np.mean(svrg[-1]))
mac["stoLogSgdEnd"] = "%.2g" % np.mean(sgd[-1])
mac["stoLogGdEnd"] = "%.2g" % gd[float(steps_gd)]
mac["stoLogGdSteps"] = "%d" % steps_gd
mac["stoLogSvrgFactor"] = "%.3f" % (
    (np.mean(svrg[-1]) / np.mean(svrg[0])) ** (1.0 / EPOCHS))
mac["stoLogBoundEnd"] = "%.2f" % (rhoG ** EPOCHS * gap0)

# the factor theta of the SVRG theorem on the two components of the example
# "The corrected directions for two components": f_1 = x^2/2, f_2 = (x-3)^2
# on the line; L = 2 (largest second derivative), m = 3/2 (f'' = 3/2)
LT, MT = 2.0, 1.5
ETAT = 1.0 / (10 * LT)
theta_toy = lambda T: ((1 / (MT * ETAT * T) + 2 * LT * ETAT)
                       / (1 - 2 * LT * ETAT))
TT = int(np.ceil(20 * LT / MT))
assert TT == 27 and theta_toy(TT) <= 7 / 8
toy2_grad = (lambda x: x, lambda x: 2 * (x - 3.0))
toy2_f = lambda x: 0.5 * (0.5 * x ** 2 + (x - 3.0) ** 2)
toy2_fs = toy2_f(2.0)
assert abs(toy2_fs - 1.5) < 1e-15
# one epoch of length 5 from w = 3: the exact expectation of f(w_1) - f*
# over the 2^5 equally likely index sequences
TSHORT, wT = 5, 3.0
vT = 0.5 * (toy2_grad[0](wT) + toy2_grad[1](wT))
assert vT == 1.5
tot = 0.0
for seq in itertools.product(range(2), repeat=TSHORT):
    x, acc = wT, 0.0
    for j in seq:
        acc += x
        x = x - ETAT * (toy2_grad[j](x) - toy2_grad[j](wT) + vT)
    tot += toy2_f(acc / TSHORT) - toy2_fs
ratio_short = tot / 2 ** TSHORT / (toy2_f(wT) - toy2_fs)
assert theta_toy(TSHORT) > 1 and ratio_short < 1
mac["stoSvrgToyT"] = "%d" % TT
mac["stoSvrgToyTheta"] = "%.3f" % theta_toy(TT)
mac["stoSvrgToyShortT"] = "%d" % TSHORT
mac["stoSvrgToyShortTheta"] = "%.2f" % theta_toy(TSHORT)
mac["stoSvrgToyShortRatio"] = "%.3f" % ratio_short

# cost comparison quoted in the chapter: N = 10^5, kappa = 10^3
NC, KC = 1e5, 1e3
per_eps_svrg = (NC + 2 * 20 * KC) / np.log(8 / 7)
per_eps_gd = NC * KC
mac["stoCostEpochs"] = "%.2f" % (1 / np.log(8 / 7))
mac["stoCostSvrg"] = "%.2f" % (per_eps_svrg / 1e6)
mac["stoCostRatio"] = "%.0f" % (per_eps_gd / per_eps_svrg)

# numbers of the solutions
mac["stoExDecr"] = "%.4f" % (20 / 1020)
mac["stoExLogA"] = "%.5f" % np.log(1.5)
mac["stoExLogB"] = "%.5f" % np.log(8 / 7)
costA, costB = 104 / np.log(1.5), 80 / np.log(8 / 7)
mac["stoExCostA"] = "%.1f" % costA
mac["stoExCostB"] = "%.1f" % costB
mac["stoExCostRatio"] = "%.1f" % (costB / costA)
assert "%.1f" % (104 / float("%.5f" % np.log(1.5))) == "%.1f" % costA
assert "%.1f" % (80 / float("%.5f" % np.log(8 / 7))) == "%.1f" % costB
# theta for eta = 1/(8L), T = 32 kappa, and for eta = 1/(10L), T = 20 kappa
# theta for eta = 1 / (c L) and T = q kappa
theta = lambda c, q: (c / q + 2.0 / c) / (1 - 2.0 / c)
assert abs(theta(8, 32) - 2 / 3) < 1e-15 and abs(theta(10, 20) - 7 / 8) < 1e-15
Gsvm = 1 + np.sqrt(0.02)
ksvm = 2 * Gsvm ** 2 / (0.01 * 0.1)                  # k + 1 >= ksvm
mac["stoExSvmG"] = "%.4f" % Gsvm
mac["stoExSvmGG"] = "%.5f" % Gsvm ** 2
mac["stoExSvmKreal"] = "%.1f" % ksvm
mac["stoExSvmK"] = "%d" % (int(np.ceil(ksvm)) - 1)
assert 2 * Gsvm ** 2 / (0.01 * (int(mac["stoExSvmK"]) + 1)) <= 0.1
assert 2 * Gsvm ** 2 / (0.01 * int(mac["stoExSvmK"])) > 0.1
assert "%.1f" % (2000 * float(mac["stoExSvmGG"])) == mac["stoExSvmKreal"]
# exercises with exact numbers: two points 0, 4 from x0 = 4, step 1/2
ex = {}
for j0, j1 in itertools.product((0.0, 4.0), repeat=2):
    x1 = 0.5 * 4 + 0.5 * j0
    ex[(j0, j1)] = (x1, 0.5 * x1 + 0.5 * j1)
assert sorted(v[1] for v in ex.values()) == [1.0, 2.0, 3.0, 4.0]
assert np.mean([(v[0] - 2) ** 2 for v in ex.values()]) == 2.0
assert np.mean([(v[1] - 2) ** 2 for v in ex.values()]) == 1.5
# importance sampling at y = 0 for a = (1, 3, 6)
cc = np.array([1.0, 3.0, 6.0])
assert abs(np.sum(cc ** 2 / (1 / 3)) / 9 - 46 / 3) < 1e-12
assert abs(np.sum(cc ** 2 / (cc / 10)) / 9 - 100 / 9) < 1e-12
# batches of two among a = (0, 2, 4, 10)
dd = 4 - np.array([0.0, 2.0, 4.0, 10.0])
assert np.mean(dd ** 2) == 14
sub = [(dd[j] + dd[l]) / 2 for j, l in itertools.combinations(range(4), 2)]
assert sub == [3.0, 2.0, -1.0, 1.0, -2.0, -3.0]
assert abs(np.mean(np.square(sub)) - 14 / 3) < 1e-12

# ---------------------------------------------------------------------
lines = ["%% Generated by tools/%s -- do not edit by hand." % SCRIPT]
for key in sorted(mac):
    lines.append("\\newcommand{\\%s}{%s}" % (key, mac[key]))
open(OUT + "stochastic-data.tex", "w").write("\n".join(lines) + "\n")
print("wrote", len(mac), "macros")
