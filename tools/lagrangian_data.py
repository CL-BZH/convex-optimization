"""Data of the figures and examples of Chapter 7 (Lagrangian Duality).

Writes, in book/figures/:
  lagrangian-data.tex   the numbers quoted in the chapter:
    - running example (minimise x1^2 + x2^2 subject to 2 - x1 - x2 <= 0):
      the minimum of the objective over a fine grid of the feasible set,
      and the maximum of the dual function 2 lam - lam^2 / 2 on a grid;
    - the problem with a duality gap (minimise exp(-x1) subject to
      ||x|| - x2 <= 0): the values of the objective and of the constraint
      at the points (t, t^3), t = 2, 5, 10, 20 (objective written as
      mantissa x 10^exponent);
    - the problem without a multiplier (minimise x subject to x^2 <= 0):
      the values -1/(4 lam) of the dual function for lam = 1, 10, 100;
    - the non-smooth example (minimise |x1| + 2 x2 on the unit disc): the
      minimum over a grid of the Lagrangian with multiplier 1;
    - projection on the simplex of z = (0.8, 0.5, 0.1, -0.2): the table of
      the algorithm (sorted values, thresholds), the threshold, the
      projection, the multipliers, and a check against a seeded random
      search over the simplex;
    - water-filling with floors (1, 2, 5) and budget 3: level, allocation,
      multipliers, the optimal value and the value of the uniform
      allocation, and a check against a seeded random search;
    - entropy maximisation for a die of mean 4.5: the multiplier, the
      probabilities, their mean, the entropy, the dual value, and a check
      against seeded random feasible points;
    - the two minimax examples: min max and max min on a grid.
  The numbers typed in the solutions of the exercises (quadratic problem,
  least norm, entropy with three outcomes, saddle point) are checked by
  assertions.
  lagrangian-entropy-dual.dat   the dual function of the die example on a
                                grid of the multiplier.

Every quantity that the chapter derives by hand is recomputed here and the
script stops if the two disagree.

Run from the repository root:  python3 tools/lagrangian_data.py
"""
import numpy as np

OUT = "book/figures/"
SCRIPT = "lagrangian_data.py"
mac = {}


def group(n):
    """An integer in digits, with a thin space before each group of three
    when it has five digits or more."""
    return "%d" % n if n < 10000 else f"{n:,}".replace(",", "\\,")


# ---- running example ------------------------------------------------------
g = np.linspace(-1.0, 3.0, 801)
X1, X2 = np.meshgrid(g, g)
F0 = X1 ** 2 + X2 ** 2
feas = 2 - X1 - X2 <= 1e-12
k = np.unravel_index(np.argmin(np.where(feas, F0, np.inf)), F0.shape)
assert abs(F0[k] - 2.0) < 1e-9 and abs(X1[k] - 1) < 1e-9
lam = np.linspace(0.0, 4.0, 4001)
phi = 2 * lam - lam ** 2 / 2
# the dual function computed from its definition, on the grid of x
for lm in (0.0, 1.0, 2.0, 3.0):
    val = np.min(F0 + lm * (2 - X1 - X2))
    assert abs(val - (2 * lm - lm ** 2 / 2)) < 1e-9, (lm, val)
mac["lagrunprimal"] = "%.3f" % F0[k]
mac["lagrundual"] = "%.3f" % phi.max()
mac["lagrundualarg"] = "%.3f" % lam[np.argmax(phi)]


# value function of the running example: v(u) = (2 - u)^2 / 2 for u <= 2
def v_run(u):
    ok = 2 - X1 - X2 <= u + 1e-12
    return np.min(np.where(ok, F0, np.inf))


for u in (-0.5, 0.0, 0.1, 1.0):
    assert abs(v_run(u) - (2 - u) ** 2 / 2) < 1e-9, u
mac["lagrunvtenth"] = "%.3f" % ((2 - 0.1) ** 2 / 2)

# ---- a duality gap ----------------------------------------------------------
for name, t in (("two", 2.0), ("five", 5.0), ("ten", 10.0),
                ("twenty", 20.0)):
    x = np.array([t, t ** 3])
    f0 = np.exp(-x[0])
    f1 = np.hypot(x[0], x[1]) - x[1]
    assert 0 <= f1 <= 1 / (2 * t)
    mant, expo = ("%.2e" % f0).split("e")
    mac["laggapf" + name] = "%s\\times10^{%d}" % (mant, int(expo))
    mac["laggapc" + name] = "%.4f" % f1
    mac["laggapl" + name] = "%.4f" % (f0 + f1)

# ---- no multiplier ----------------------------------------------------------
xs = np.linspace(-2.0, 2.0, 400001)
for name, lm in (("one", 1.0), ("ten", 10.0), ("hundred", 100.0)):
    val = np.min(xs + lm * xs ** 2)
    assert abs(val + 1 / (4 * lm)) < 1e-8
    mac["lagnomult" + name] = "%.4f" % (-1 / (4 * lm))

# ---- non-smooth example on the disc ----------------------------------------
g = np.linspace(-2.0, 2.0, 801)
X1, X2 = np.meshgrid(g, g)
LAG = np.abs(X1) + 2 * X2 + (X1 ** 2 + X2 ** 2 - 1)
k = np.unravel_index(np.argmin(LAG), LAG.shape)
assert abs(LAG[k] + 2) < 1e-9 and abs(X1[k]) < 1e-9 and abs(X2[k] + 1) < 1e-9
mac["lagdiscdual"] = "%.3f" % LAG[k]

# ---- projection on the simplex ----------------------------------------------
z = np.array([0.8, 0.5, 0.1, -0.2])
zs = np.sort(z)[::-1]
cum = np.cumsum(zs)
thr = (cum - 1) / np.arange(1, len(z) + 1)
keep = zs > thr
rho = int(np.max(np.nonzero(keep)[0])) + 1
nu = thr[rho - 1]
x = np.maximum(z - nu, 0.0)
lm = np.maximum(nu - z, 0.0)
assert abs(x.sum() - 1) < 1e-12 and np.allclose(x - z - lm + nu, 0)
assert np.allclose(lm * x, 0)
rng = np.random.default_rng(7)
P = rng.dirichlet(np.ones(4), size=200000)
d2 = ((P - z) ** 2).sum(axis=1)
assert d2.min() >= ((x - z) ** 2).sum() - 1e-12
for i in range(4):
    mac["lagsimthr" + "abcd"[i]] = "%.4f" % thr[i]
    mac["lagsimgap" + "abcd"[i]] = "%.4f" % (zs[i] - thr[i])
mac["lagsimrho"] = "%d" % rho
mac["lagsimnu"] = "%.2f" % nu
mac["lagsimx"] = ",\\,".join("%.2f" % t for t in x)
mac["lagsimlam"] = ",\\,".join("%.2f" % t for t in lm)
mac["lagsimdist"] = "%.4f" % (0.5 * ((x - z) ** 2).sum())
mac["lagsimsearch"] = "%.4f" % (0.5 * d2.min())
mac["lagsimtrials"] = group(len(P))

# ---- water-filling --------------------------------------------------------
alpha = np.array([1.0, 2.0, 5.0])
B = 3.0
lo, hi = alpha.min(), alpha.max() + B
for _ in range(200):
    mid = (lo + hi) / 2
    if np.maximum(mid - alpha, 0).sum() > B:
        hi = mid
    else:
        lo = mid
level = (lo + hi) / 2
xw = np.maximum(level - alpha, 0)
assert abs(level - 3) < 1e-9 and np.allclose(xw, [2, 1, 0])
nuw = 1 / level
lamw = nuw - 1 / (alpha + xw)
assert np.all(lamw > -1e-12) and np.allclose(lamw * xw, 0)
best = np.log(alpha + xw).sum()
P = B * rng.dirichlet(np.ones(3), size=200000)
vals = np.log(alpha + P).sum(axis=1)
assert vals.max() <= best + 1e-12
mac["lagwaterbest"] = "%.4f" % best
mac["lagwateruniform"] = "%.4f" % np.log(alpha + 1).sum()
mac["lagwatersearch"] = "%.4f" % vals.max()
mac["lagwatertrials"] = group(len(P))

# ---- entropy maximisation: a die of mean 4.5 ---------------------------------
a = np.arange(1.0, 7.0)
m = 4.5


def softmax(s):
    e = np.exp(s - s.max())
    return e / e.sum()


def lse(s):
    return s.max() + np.log(np.exp(s - s.max()).sum())


def dual(nu):
    return -lse(-nu * a) - nu * m


lo, hi = -5.0, 5.0     # the mean of softmax(-nu a) decreases with nu
for _ in range(200):
    mid = (lo + hi) / 2
    if softmax(-mid * a) @ a > m:
        lo = mid
    else:
        hi = mid
nus = (lo + hi) / 2
p = softmax(-nus * a)
negent = (p * np.log(p)).sum()
assert abs(p @ a - m) < 1e-12 and abs(dual(nus) - negent) < 1e-12
# random feasible points: mix p with random probability vectors of mean 4.5
worst = np.inf
count = 0
while count < 20000:
    r = rng.dirichlet(np.ones(6))
    s = rng.dirichlet(np.ones(6))
    mr, ms = r @ a, s @ a
    if (mr - m) * (ms - m) >= 0:
        continue
    t = (m - ms) / (mr - ms)
    w = t * r + (1 - t) * s
    w = w[w > 0]
    worst = min(worst, (w * np.log(w)).sum())
    count += 1
assert worst >= negent - 1e-12
mac["lagdienu"] = "%.4f" % nus
for i in range(6):
    mac["lagdiep" + "abcdef"[i]] = "%.4f" % p[i]
mac["lagdiemean"] = "%.4f" % (p @ a)
mac["lagdieentropy"] = "%.4f" % (-negent)
mac["lagdiedual"] = "%.4f" % dual(nus)
mac["lagdieuniform"] = "%.4f" % np.log(6)
mac["lagdieneguniform"] = "%.4f" % (-np.log(6))
mac["lagdieratio"] = "%.3f" % np.exp(-nus)
mac["lagdiesearch"] = "%.4f" % (-worst)
mac["lagdietrials"] = group(count)
nug = np.linspace(-1.2, 0.6, 181)
lines = ["nu dual"]
for t in nug:
    lines.append("%.4f %.5f" % (t, dual(t)))
open(OUT + "lagrangian-entropy-dual.dat", "w").write("\n".join(lines) + "\n")

# ---- minimax --------------------------------------------------------------
g = np.linspace(-1.0, 1.0, 2001)
X, Y = np.meshgrid(g, g, indexing="ij")
K = X ** 2 - 2 * X * Y - Y ** 2
minmax = K.max(axis=1).min()
maxmin = K.min(axis=0).max()
assert abs(minmax) < 1e-9 and abs(maxmin) < 1e-9
g = np.linspace(0.0, 1.0, 2001)
X, Y = np.meshgrid(g, g, indexing="ij")
K = (X - Y) ** 2
mac["lagmmminmax"] = "%.3f" % K.max(axis=1).min()
mac["lagmmmaxmin"] = "%.3f" % K.min(axis=0).max()
assert abs(K.max(axis=1).min() - 0.25) < 1e-9
assert abs(K.min(axis=0).max()) < 1e-12

# ---- numbers quoted in the solutions of the exercises ---------------------
# quadratic problem: minimise (x1-1)^2 + (x2-2)^2 subject to x1 + 2 x2 <= 2
g = np.linspace(-1.0, 3.0, 801)
X1, X2 = np.meshgrid(g, g)
F0 = (X1 - 1) ** 2 + (X2 - 2) ** 2
for u in (-1.0, 0.0, 0.5, 3.5):
    ok = X1 + 2 * X2 <= 2 + u + 1e-12
    val = np.min(np.where(ok, F0, np.inf))
    assert abs(val - max(3 - u, 0) ** 2 / 5) < 1e-4, (u, val)
lam = np.linspace(0.0, 3.0, 3001)
phi = 3 * lam - 1.25 * lam ** 2
assert abs(phi.max() - 1.8) < 1e-9 and abs(lam[np.argmax(phi)] - 1.2) < 1e-9
for lm in (0.5, 1.2, 2.0):
    val = np.min(F0 + lm * (X1 + 2 * X2 - 2))
    assert abs(val - (3 * lm - 1.25 * lm ** 2)) < 1e-4
# least norm with A = (3 4), b = 10
xs_ = np.array([3.0, 4.0]) * 10 / 25
assert abs(np.linalg.norm(xs_) - 2) < 1e-12 and abs(xs_ @ [3, 4] - 10) < 1e-12
# entropy with three outcomes and mean 3/2
r = (1 + np.sqrt(13)) / 2
x3 = np.array([1.0, r, r * r]) / (1 + r + r * r)
assert abs(x3 @ [0, 1, 2] - 1.5) < 1e-12
assert np.allclose(np.round(x3, 4), [0.1162, 0.2676, 0.6162])
assert abs(-np.log(r) + 0.8341) < 5e-5 and abs(r - 2.3028) < 5e-5
# saddle point of (x-1)^2 + x y - y^2 on [0,2] x [-1,1]
gx = np.linspace(0.0, 2.0, 2001)
gy = np.linspace(-1.0, 1.0, 2001)
X, Y = np.meshgrid(gx, gy, indexing="ij")
K = (X - 1) ** 2 + X * Y - Y ** 2
assert abs(K.max(axis=1).min() - 0.2) < 1e-6
assert abs(K.min(axis=0).max() - 0.2) < 1e-6
# sum of the two functions of the last exercise
xx = np.linspace(-10, 10, 20001)
assert np.min(xx ** 2 - 1 + (xx - 3) ** 2 - 1) >= 2.5 - 1e-9

# ---- other numbers of the examples, checked by assertion --------------------
# least norm: A = [[1,1,0],[0,1,1]], b = (3,3)
A = np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 1.0]])
bb = np.array([3.0, 3.0])
y = np.linalg.solve(A @ A.T, bb)
assert np.allclose(y, [1, 1]) and np.allclose(A.T @ y, [1, 2, 1])
assert np.allclose(np.linalg.lstsq(A, bb, rcond=None)[0], [1, 2, 1])
assert abs(0.5 * (A.T @ y) @ (A.T @ y) - 3) < 1e-12
# lens: the vector (0,1) is normal at (0,1), which maximises x2 over C
g = np.linspace(-1.5, 1.5, 1201)
X1, X2 = np.meshgrid(g, g)
inC = ((X1 - 1) ** 2 + X2 ** 2 <= 2 + 1e-12) & ((X1 + 1) ** 2 + X2 ** 2
                                               <= 2 + 1e-12)
k = np.unravel_index(np.argmax(np.where(inC, X2, -np.inf)), X2.shape)
assert abs(X2[k] - 1) < 1e-9 and abs(X1[k]) < 1e-9
assert np.allclose(0.25 * np.array([-2, 2]) + 0.25 * np.array([2, 2]), [0, 1])
for w in ([0.0, 1.0], [1.0, 1.0], [-1.0, 1.0], [0.3, 2.0]):
    assert np.all(np.where(inC, w[0] * X1 + w[1] * (X2 - 1), -1) <= 1e-9)
assert np.any(np.where(inC, 1.0 * X1 + 0.9 * (X2 - 1), -1) > 1e-6)
# kink of the value function: multipliers are the numbers of [1, 2]
xs = np.linspace(-50.0, 50.0, 100001)
for lm, fin in ((0.9, False), (1.0, True), (1.5, True), (2.0, True),
                (2.1, False)):
    val = np.min(np.maximum(-xs, -2 * xs) + lm * xs)
    assert (abs(val) < 1e-9) == fin, (lm, val)
# sensitivity of the running example
assert abs((2 + 1) ** 2 / 2 - 4.5) < 1e-12 and abs(2 - 1.805 - 0.195) < 1e-12
# a die with mean 6: the dual function is negative and tends to 0
for nu_ in (-1.0, -5.0, -20.0):
    val = -lse(-nu_ * a) - 6 * nu_
    assert val < 0
assert abs(-lse(20.0 * a) + 120) < 1e-8

out = ["%% Generated by tools/%s -- do not edit by hand." % SCRIPT]
for name, val in mac.items():
    out.append("\\newcommand{\\%s}{%s}" % (name, val))
open(OUT + "lagrangian-data.tex", "w").write("\n".join(out) + "\n")
print("wrote lagrangian-data.tex and lagrangian-entropy-dual.dat")
