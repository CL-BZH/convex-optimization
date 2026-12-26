"""Data of the figures and examples of Chapter 16 (Optimal Transport).

Writes, in book/figures/:
  transport-seg-*.dat     the 2 x 2 problem: the plans form a segment
                          P(t); cost and entropic objective along it for
                          several eps, and the minimizers;
  transport-gap.dat       bakeries: <C, P_eps> - OT and OT_eps - OT as
                          functions of eps, with the bound eps log 3;
  transport-heat-*.tex    bakeries: the plans P_eps as grids of shaded
                          cells (TikZ commands);
  transport-birkhoff.dat  test of Birkhoff's contraction constant: for
                          random positive matrices K, the largest ratio
                          d_H(Kx,Ky)/d_H(x,y) found, against lambda(K);
  transport-sink-*.dat    Sinkhorn on the bakeries: Hilbert distances to
                          the solution, marginal errors and the proved
                          bounds, for three values of eps;
  transport-iters.dat     number of iterations against eps;
  transport-hist-*.dat/.tex  two histograms on a grid of the line, the
                          monotone (optimal) plan and entropic plans;
  transport-cloud-*.dat   two clouds of points in the plane, the optimal
                          assignment and an entropic plan;
  transport-kr.dat        a 1-Lipschitz potential built from prices;
  transport-data.tex      the numbers quoted in the chapter.

Independent computations (see the asserts): the linear programs are solved
by enumeration of the basic feasible solutions (or of the permutations,
with a certificate of prices), not by Sinkhorn; the entropic solution is
computed by Sinkhorn in the log domain and compared with Newton's method
on the dual problem and, for 2 x 2 problems, with a bisection on the
segment of plans; every inequality proved in the chapter is tested on
random problems.

Run from the repository root:  python3 tools/transport_data.py
"""
import itertools

import numpy as np

OUT = "book/figures/"
SCRIPT = "transport_data.py"
mac = {}


WORDS = dict(zip("0123456789", ["zero", "one", "two", "three", "four",
                                "five", "six", "seven", "eight", "nine"]))


def group(n):
    """An integer in digits, with a thin space before each group of three
    when it has five digits or more."""
    return "%d" % n if n < 10000 else f"{n:,}".replace(",", "\\,")


def macro(name, value, digits=None):
    """A TeX macro \\tr<name>; digits in the name are spelled out, since
    TeX macro names contain letters only."""
    name = "".join(WORDS.get(ch, ch) for ch in name)
    if digits is None:
        mac["tr" + name] = str(value)
    else:
        mac["tr" + name] = "%.*f" % (digits, value)


def sci(v):
    """A number as m \\cdot 10^{e} for TeX, two significant digits."""
    e = int(np.floor(np.log10(abs(v))))
    m = v / 10.0 ** e
    if round(m, 1) >= 10:
        m, e = m / 10, e + 1
    return "%.1f\\cdot10^{%d}" % (m, e)


def write_dat(name, header, rows, fmt="%.6g"):
    lines = [header] if header else []
    for row in rows:
        lines.append(" ".join(fmt % v for v in row))
    open(OUT + name, "w").write("\n".join(lines) + "\n")


# =====================================================================
# 0. Tools
# =====================================================================
def transport_matrix(m, n):
    """Matrix of the m + n marginal equations on vec(P) (rows first)."""
    A = np.zeros((m + n, m * n))
    for i in range(m):
        for j in range(n):
            A[i, i * n + j] = 1.0
            A[m + j, i * n + j] = 1.0
    return A


def basic_plans(a, b):
    """All basic feasible solutions (vertices) of the transport polytope,
    by enumeration of the bases after deleting the last equation."""
    m, n = len(a), len(b)
    A = transport_matrix(m, n)[:-1]
    rhs = np.concatenate([a, b])[:-1]
    out = []
    for B in itertools.combinations(range(m * n), m + n - 1):
        AB = A[:, B]
        if abs(np.linalg.det(AB)) < 1e-9:
            continue
        xB = np.linalg.solve(AB, rhs)
        if (xB > -1e-12).all():
            P = np.zeros(m * n)
            P[list(B)] = np.maximum(xB, 0.0)
            P = P.reshape(m, n)
            if not any(np.allclose(P, Q, atol=1e-10) for Q in out):
                out.append(P)
    return out


def solve_lp(a, b, C):
    """Optimal value and optimal vertices by enumeration (small problems)."""
    V = basic_plans(a, b)
    vals = np.array([np.sum(C * P) for P in V])
    order = np.argsort(vals)
    return [V[i] for i in order], vals[order]


def lse(Z, axis):
    """log-sum-exp along an axis, computed after subtracting the maximum."""
    M = np.max(Z, axis=axis, keepdims=True)
    return (M + np.log(np.sum(np.exp(Z - M), axis=axis, keepdims=True))
            ).squeeze(axis)


def sinkhorn_log(a, b, C, eps, iters=None, tol=1e-14, maxit=400000):
    """Sinkhorn in the log domain, on the prices (alpha, beta).
    Start beta_j = -eps log b_j, which is v = 1.  Stops after `iters`
    iterations or, if iters is None, when the l1 error of the row sums is
    below tol (or the prices no longer move).  Returns alpha, beta, the
    plan and the number of iterations."""
    la, lb = np.log(a), np.log(b)
    beta = -eps * lb
    alpha = np.zeros(len(a))
    k = 0
    while True:
        old = alpha
        alpha = -eps * lse(lb[None, :] + (beta[None, :] - C) / eps, 1)
        beta = -eps * lse(la[:, None] + (alpha[:, None] - C) / eps, 0)
        k += 1
        P = np.exp(la[:, None] + lb[None, :]
                   + (alpha[:, None] + beta[None, :] - C) / eps)
        if iters is not None:
            if k >= iters:
                break
        elif (np.abs(P.sum(1) - a).sum() < tol or k >= maxit
              or np.abs(alpha - old).max() == 0.0):
            break
    return alpha, beta, P, k


def sinkhorn(a, b, C, eps, iters):
    """Sinkhorn on the scalings (u, v), v^(0) = 1; history of (u, v)."""
    K = np.exp(-C / eps)
    v = np.ones(len(b))
    hist = [(None, v.copy())]
    for _ in range(iters):
        u = a / (K @ v)
        v = b / (K.T @ u)
        hist.append((u.copy(), v.copy()))
    return K, hist


def hilbert(x, y):
    r = np.log(x) - np.log(y)
    return r.max() - r.min()


def eta_of(K):
    """max over i, j, k, l of K_ik K_jl / (K_jk K_il)."""
    L = np.log(K)
    best = 0.0
    m = K.shape[0]
    for i in range(m):
        for j in range(m):
            d = L[i] - L[j]
            best = max(best, d.max() - d.min())
    return np.exp(best)


def lam_of(K):
    e = np.sqrt(eta_of(K))
    return (e - 1) / (e + 1)


def kl(P, Q):
    """sum P log(P/Q) - P + Q, with 0 log 0 = 0 (Q > 0)."""
    mask = P > 0
    return (np.sum(P[mask] * np.log(P[mask] / Q[mask])) - P.sum() + Q.sum())


def entropic_value(P, a, b, C, eps):
    return np.sum(C * P) + eps * kl(P, np.outer(a, b))


def dual_value(alpha, beta, a, b, C, eps):
    E = np.outer(a, b) * np.exp((alpha[:, None] + beta[None, :] - C) / eps)
    return a @ alpha + b @ beta - eps * E.sum() + eps


def newton_dual(a, b, C, eps, steps=200):
    """Newton's method (with halving of the step) on the concave dual
    function, with beta_n fixed to 0: an independent solver."""
    m, n = len(a), len(b)
    z = np.zeros(m + n - 1)

    def parts(z):
        alpha = z[:m]
        beta = np.concatenate([z[m:], [0.0]])
        with np.errstate(over="ignore"):
            E = np.outer(a, b) * np.exp(
                (alpha[:, None] + beta[None, :] - C) / eps)
        return alpha, beta, E

    for _ in range(steps):
        alpha, beta, E = parts(z)
        g = np.concatenate([a - E.sum(1), (b - E.sum(0))[:-1]])
        H = np.zeros((m + n - 1, m + n - 1))
        H[:m, :m] = np.diag(E.sum(1))
        H[m:, m:] = np.diag(E.sum(0)[:-1])
        H[:m, m:] = E[:, :-1]
        H[m:, :m] = E[:, :-1].T
        d = np.linalg.solve(H / eps, g)
        t = 1.0
        q0 = dual_value(alpha, beta, a, b, C, eps)
        while True:
            al, be, _ = parts(z + t * d)
            with np.errstate(over="ignore", invalid="ignore"):
                qt = dual_value(al, be, a, b, C, eps)
            if np.isfinite(qt) and qt >= q0 + 1e-4 * t * (g @ d):
                break
            t /= 2
            if t < 1e-12:
                break
        z = z + t * d
        if np.abs(g).max() < 1e-14:
            break
    alpha, beta, E = parts(z)
    return alpha, beta, E


def random_plan(a, b, rng):
    """A random point of the transport polytope: a random convex
    combination of the independent plan and of plans built by the
    north-west corner rule on shuffled rows and columns."""
    m, n = len(a), len(b)
    plans = [np.outer(a, b)]
    for _ in range(4):
        pr, pc = rng.permutation(m), rng.permutation(n)
        Q = northwest(a[pr], b[pc])
        P = np.zeros((m, n))
        P[np.ix_(pr, pc)] = Q
        plans.append(P)
    w = rng.dirichlet(np.ones(len(plans)))
    return sum(wi * Pi for wi, Pi in zip(w, plans))


def northwest(a, b):
    """The monotone plan (north-west corner rule)."""
    m, n = len(a), len(b)
    P = np.zeros((m, n))
    ra, rb = a.astype(float).copy(), b.astype(float).copy()
    i = j = 0
    while i < m and j < n:
        t = min(ra[i], rb[j])
        P[i, j] = t
        ra[i] -= t
        rb[j] -= t
        if ra[i] <= 1e-15 and i < m - 1:
            i += 1
        elif rb[j] <= 1e-15 and j < n - 1:
            j += 1
        elif ra[i] <= 1e-15 and rb[j] <= 1e-15:
            break
        elif ra[i] <= 1e-15:
            i += 1
        else:
            j += 1
    return P


# =====================================================================
# 1. Three bakeries and three cafes
# =====================================================================
a3 = np.array([0.5, 0.3, 0.2])
b3 = np.array([0.2, 0.4, 0.4])
C3 = np.array([[2.0, 4.0, 5.0], [3.0, 1.0, 4.0], [5.0, 3.0, 2.0]])
A33 = transport_matrix(3, 3)
assert np.linalg.matrix_rank(A33) == 5
assert np.linalg.matrix_rank(A33[:-1]) == 5
for (mm, nn) in [(2, 2), (2, 5), (4, 3), (6, 6)]:
    assert np.linalg.matrix_rank(transport_matrix(mm, nn)) == mm + nn - 1
    assert np.linalg.matrix_rank(transport_matrix(mm, nn)[:-1]) == mm + nn - 1

V3, vals3 = solve_lp(a3, b3, C3)
Pstar = np.array([[0.2, 0.1, 0.2], [0.0, 0.3, 0.0], [0.0, 0.0, 0.2]])
assert np.allclose(V3[0], Pstar) and abs(vals3[0] - 2.5) < 1e-12
assert vals3[1] > vals3[0] + 0.19            # the optimal vertex is unique
assert all((P > 1e-12).sum() <= 5 for P in V3)
OT3 = 2.5
macro("BakVertices", len(V3))
macro("BakSecond", vals3[1], 1)
macro("BakWorst", vals3[-1], 1)
indep3 = np.sum(C3 * np.outer(a3, b3))
macro("BakIndep", indep3, 2)
# the north-west corner plan of the bakeries, and its cost
NW3 = northwest(a3, b3)
assert np.allclose(NW3, [[0.2, 0.3, 0.0], [0.0, 0.1, 0.2], [0.0, 0.0, 0.2]])
macro("BakNW", np.sum(C3 * NW3), 1)
# prices: alpha_1 = 0 and equality on the five routes used
alpha3 = np.array([0.0, -3.0, -3.0])
beta3 = np.array([2.0, 4.0, 5.0])
S3 = C3 - alpha3[:, None] - beta3[None, :]
assert (S3 >= 0).all() and np.allclose(S3[Pstar > 0], 0)
assert (S3[Pstar == 0] > 0.5).all()          # strict on the unused routes
assert abs(a3 @ alpha3 + b3 @ beta3 - OT3) < 1e-12
# sensitivity: moving 0.05 of the production from bakery 1 to bakery 2
a3s = a3 + np.array([-0.05, 0.05, 0.0])
_, vs = solve_lp(a3s, b3, C3)
assert abs(vs[0] - (OT3 + 0.05 * (alpha3[1] - alpha3[0]))) < 1e-12
macro("BakSens", vs[0], 2)
# moving the mass s: the bound 2.5 - 3 s is attained for s <= 0.1 only
for s in (0.02, 0.1):
    _, vs = solve_lp(a3 + np.array([-s, s, 0.0]), b3, C3)
    assert abs(vs[0] - (OT3 - 3 * s)) < 1e-12
_, vs = solve_lp(a3 + np.array([-0.2, 0.2, 0.0]), b3, C3)
assert vs[0] > OT3 - 3 * 0.2 + 0.1
macro("BakSensFar", vs[0], 1)


def is_monge(C):
    """C_il + C_kj <= C_ij + C_kl for all i < k, l < j."""
    m, n = C.shape
    return all(C[i, l] + C[k, j] <= C[i, j] + C[k, l] + 1e-12
               for i in range(m) for k in range(i + 1, m)
               for l in range(n) for j in range(l + 1, n))


# the bakeries are on a line for no numbering of the rows and columns
assert not any(is_monge(C3[np.ix_(pr, pc)])
               for pr in itertools.permutations(range(3))
               for pc in itertools.permutations(range(3)))

# weak duality and slackness on random problems (vertex enumeration)
rng = np.random.default_rng(1601)
for trial in range(40):
    m, n = rng.integers(2, 4), rng.integers(2, 5)
    a = rng.dirichlet(np.ones(m))
    b = rng.dirichlet(np.ones(n))
    C = rng.uniform(0, 5, (m, n))
    V, vals = solve_lp(a, b, C)
    P = V[0]
    # prices from an entropic problem with small eps, made feasible by
    # the best response alpha_i = min_j (C_ij - beta_j)
    al, be, _, _ = sinkhorn_log(a, b, C, 0.02, iters=4000)
    al = np.min(C - be[None, :], axis=1)
    assert (C - al[:, None] - be[None, :] >= -1e-12).all()
    dualv = a @ al + b @ be
    assert dualv <= vals[0] + 1e-10
    assert vals[0] - dualv < 0.02 * np.log(min(m, n)) + 1e-9
    assert (P > 1e-12).sum() <= m + n - 1

# =====================================================================
# 2. The 2 x 2 problem: a segment of plans
# =====================================================================
a2 = np.array([0.6, 0.4])
b2 = np.array([0.5, 0.5])
C2 = np.array([[0.0, 1.0], [1.0, 0.0]])
TLO, THI = 0.1, 0.5


def plan2(t):
    return np.array([[t, a2[0] - t], [b2[0] - t, t - 0.1]])


def obj2(t, eps):
    return entropic_value(plan2(t), a2, b2, C2, eps)


def argmin2(eps):
    """Minimizer on the segment by bisection on the derivative, which is
    -2 + eps log( t (t - 0.1) / ((0.6 - t) (0.5 - t)) )."""
    lo, hi = TLO, THI
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        d = -2 + eps * np.log(mid * (mid - 0.1) / ((0.6 - mid) * (0.5 - mid)))
        if d < 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


seg_eps = [0.25, 1.0, 4.0]
ts = np.linspace(TLO, THI, 161)
rows = []
for t in ts:
    rows.append([t, 1.1 - 2 * t] + [obj2(t, e) for e in seg_eps])
write_dat("transport-seg-curves.dat", "t cost ea eb ec", rows)
rows = []
for idx, e in enumerate(seg_eps):
    t_e = argmin2(e)
    _, _, Pe, _ = sinkhorn_log(a2, b2, C2, e)
    assert abs(Pe[0, 0] - t_e) < 1e-10        # Sinkhorn against bisection
    rows.append([e, t_e, obj2(t_e, e)])
    macro("SegT" + "ABC"[idx], t_e, 4)
write_dat("transport-seg-min.dat", "eps t val", rows)
macro("SegIndep", a2[0] * b2[0], 2)
# the symmetric 2 x 2 example of the text: a = b = (1/2, 1/2)
h2 = np.array([0.5, 0.5])
for e, tag in [(1.0, "One"), (0.2, "Fifth")]:
    _, _, Pe, _ = sinkhorn_log(h2, h2, C2, e)
    s = 1 / (1 + np.exp(-1 / e))
    assert np.allclose(Pe, 0.5 * np.array([[s, 1 - s], [1 - s, s]]), atol=1e-12)
    macro("SymS" + tag, s, 4)
    macro("SymCost" + tag, 1 - s, 4)
    macro("SymDiag" + tag, s / 2, 4)
    macro("SymOff" + tag, (1 - s) / 2, 4)
# two Sinkhorn iterations by hand on the symmetric example, eps = 1
K2 = np.exp(-C2)
macro("SymK", K2[0, 1], 4)
# with a = b = (1/2, 1/2) the first step already gives the solution; the
# worked example of the text uses a = (0.6, 0.4), b = (0.5, 0.5)
Kh, hist = sinkhorn(a2, b2, C2, 1.0, 3)
for k in (1, 2):
    u, v = hist[k]
    P = u[:, None] * Kh * v[None, :]
    for i in range(2):
        macro("HandU%s%d" % ("AB"[k - 1], i + 1), u[i], 4)
        macro("HandV%s%d" % ("AB"[k - 1], i + 1), v[i], 4)
        macro("HandR%s%d" % ("AB"[k - 1], i + 1), P.sum(1)[i], 4)
    assert np.allclose(P.sum(0), b2)
Kv0 = Kh @ np.ones(2)
macro("HandKv", Kv0[0], 4)
u1 = hist[1][0]
KTu = Kh.T @ u1
macro("HandKTuA", KTu[0], 4)
macro("HandKTuB", KTu[1], 4)
_, _, P2one, _ = sinkhorn_log(a2, b2, C2, 1.0)
macro("HandSol", P2one[0, 0], 4)
P2k = hist[2][0][:, None] * Kh * hist[2][1][None, :]
macro("HandPB", P2k[0, 0], 4)
P1k = hist[1][0][:, None] * Kh * hist[1][1][None, :]
macro("HandPA", P1k[0, 0], 4)
# the first iteration read on the tables: K, then diag(u) K (exact rows),
# then P^(1) (exact columns)
H1k = hist[1][0][:, None] * Kh
assert np.allclose(H1k.sum(1), a2) and np.allclose(H1k.sum(0), KTu)
for i in range(2):
    for j in range(2):
        macro("HandH%d%d" % (i + 1, j + 1), H1k[i, j], 4)
        macro("HandP%d%d" % (i + 1, j + 1), P1k[i, j], 4)
# an offer of prices of income 0, 0.05 and 0.1 on this problem
for s_, inc in [(0.0, 0.0), (0.5, 0.05), (1.0, 0.1)]:
    al, be = np.array([0.0, -s_]), np.array([0.0, s_])
    assert (al[:, None] + be[None, :] <= C2).all()
    assert abs(a2 @ al + b2 @ be - inc) < 1e-12
assert abs(P2one[0, 0] - argmin2(1.0)) < 1e-12

# =====================================================================
# 3. Entropic transport on the bakeries
# =====================================================================
def solve_eps(a, b, C, eps):
    al, be, P, k = sinkhorn_log(a, b, C, eps)
    return al, be, P


# (a) Sinkhorn against Newton on the dual; the identity
#     E(Q) = <a,alpha> + <b,beta> + eps KL(Q | P_eps) on random plans
rng = np.random.default_rng(1602)
for eps in (2.0, 0.5, 0.1):
    al, be, P = solve_eps(a3, b3, C3, eps)
    aN, bN, PN = newton_dual(a3, b3, C3, eps)
    assert np.abs(P - PN).max() < 1e-10
    assert np.abs(P.sum(1) - a3).max() < 1e-12
    assert np.abs(P.sum(0) - b3).max() < 1e-12
    val = entropic_value(P, a3, b3, C3, eps)
    assert abs(val - (a3 @ al + b3 @ be)) < 1e-10
    assert abs(val - dual_value(al, be, a3, b3, C3, eps)) < 1e-10
    for _ in range(50):
        Q = random_plan(a3, b3, rng)
        assert abs(Q.sum(1) - a3).max() < 1e-12
        lhs = entropic_value(Q, a3, b3, C3, eps)
        assert abs(lhs - (a3 @ al + b3 @ be) - eps * kl(Q, P)) < 1e-10
        # weak duality at arbitrary prices
        al2, be2 = rng.normal(0, 0.5, 3), rng.normal(0, 0.5, 3)
        Pab = np.outer(a3, b3) * np.exp(
            (al2[:, None] + be2[None, :] - C3) / eps)
        gap = lhs - dual_value(al2, be2, a3, b3, C3, eps)
        assert abs(gap - eps * kl(Q, Pab)) < 1e-9 * (1 + abs(gap))
        assert gap >= -1e-12
    for Q in V3:
        assert entropic_value(Q, a3, b3, C3, eps) >= val - 1e-12

# (b) plans for the heat maps and the table of the text
heat_eps = [2.0, 0.5, 0.1]


def heat_tex(P, name, scale=None, cell=1.0, numbers=False):
    """TikZ commands: one shaded square per entry (row 1 at the top);
    with numbers=True the entry, to three decimals, is written in it."""
    m, n = P.shape
    top = P.max() if scale is None else scale
    lines = ["%% Generated by tools/%s -- do not edit by hand." % SCRIPT]
    for i in range(m):
        for j in range(n):
            s = int(round(100 * min(P[i, j] / top, 1.0)))
            if s > 0:
                lines.append(
                    "\\fill[bookaccent!%d] (%.4g,%.4g) rectangle (%.4g,%.4g);"
                    % (s, j * cell, (m - 1 - i) * cell, (j + 1) * cell,
                       (m - i) * cell))
            if numbers:
                lines.append(
                    "\\node[font=\\scriptsize] at (%.4g,%.4g) {$%.3f$};"
                    % ((j + 0.5) * cell, (m - 0.5 - i) * cell, P[i, j]))
    open(OUT + name, "w").write("\n".join(lines) + "\n")


for idx, eps in enumerate(heat_eps):
    _, _, P = solve_eps(a3, b3, C3, eps)
    tag = "ABC"[idx]
    for i in range(3):
        for j in range(3):
            macro("BakP%s%d%d" % (tag, i + 1, j + 1), P[i, j], 3)
    heat_tex(P, "transport-heat-bak-%s.tex" % "abc"[idx], scale=0.75,
             numbers=True)
    macro("BakCost" + tag, np.sum(C3 * P), 4)
    macro("BakKL" + tag, kl(P, np.outer(a3, b3)), 4)
    macro("BakVal" + tag, entropic_value(P, a3, b3, C3, eps), 4)
    # the printed entries, rounded to 3 decimals, keep the marginals
    R = np.round(P, 3)
    macro("BakRound" + tag, "%.3f" % np.abs(R.sum(1) - a3).max())
    # mass on the four routes that the optimal plan does not use
    macro("BakOff" + tag, P[Pstar == 0].sum(), 3)
    # the two bounds of the proposition on the limits, part (iv)
    lone = np.abs(P - np.outer(a3, b3)).sum()
    far = (np.sum(C3 * np.outer(a3, b3)) - OT3) / eps
    assert 0.5 * lone ** 2 <= kl(P, np.outer(a3, b3)) <= far
    macro("BakLone" + tag, lone, 4)
    macro("BakPinsker" + tag, 0.5 * lone ** 2, 4)
    macro("BakFar" + tag, far, 2)
# the Gibbs kernel of the bakeries for eps = 1, and the mass of the
# matrix a_i b_j K_ij (prices zero), which is not a plan
for kk in (2, 3, 4, 5):
    macro("ExpM%d" % kk, np.exp(-kk), 4)
G0 = np.outer(a3, b3) * np.exp(-C3)
macro("GibbsEntry", G0[0, 0], 4)
macro("GibbsMass", G0.sum(), 4)
macro("ExpTen", group(round(np.exp(10.0))))
KLstar = kl(Pstar, np.outer(a3, b3))
macro("BakKLstar", KLstar, 4)
Ha = -np.sum(a3 * np.log(a3))
Hb = -np.sum(b3 * np.log(b3))
HP = -np.sum(Pstar[Pstar > 0] * np.log(Pstar[Pstar > 0]))
assert abs(KLstar - (Ha + Hb - HP)) < 1e-12
macro("BakHa", Ha, 4)
macro("BakHb", Hb, 4)
macro("BakHP", HP, 4)
macro("LogThree", np.log(3.0), 4)

# (c) the gap as a function of eps
rows = []
for eps in np.geomspace(0.03, 30, 61):
    _, _, P = solve_eps(a3, b3, C3, eps)
    cost = np.sum(C3 * P)
    val = entropic_value(P, a3, b3, C3, eps)
    klp = kl(P, np.outer(a3, b3))
    assert -1e-10 <= cost - OT3 <= eps * (KLstar - klp) + 1e-10
    assert -1e-10 <= val - OT3 <= eps * KLstar + 1e-10
    assert KLstar <= min(Ha, Hb) + 1e-12 <= np.log(3) + 1e-12
    # below 1e-10 the excess cost is of the size of the rounding errors
    rows.append([eps, max(cost - OT3, 1e-10), val - OT3, eps * np.log(3)])
write_dat("transport-gap.dat", "eps gapcost gapval bound", rows, fmt="%.3g")
for eps, tag in [(0.5, "Half"), (0.1, "Tenth")]:
    _, _, P = solve_eps(a3, b3, C3, eps)
    macro("GapCost" + tag, np.sum(C3 * P) - OT3, 5)
    macro("GapBound" + tag, eps * np.log(3), 4)
    macro("GapSharp" + tag, eps * KLstar, 4)
    quo = (entropic_value(P, a3, b3, C3, eps) - OT3) / eps
    assert kl(P, np.outer(a3, b3)) <= quo <= KLstar
    macro("GapQuot" + tag, quo, 4)
# the value of the symmetric 2 x 2 problem in closed form
for eps in (0.1, 0.5, 1.0, 3.0):
    _, _, P, _ = sinkhorn_log(h2, h2, C2, eps)
    assert abs(entropic_value(P, h2, h2, C2, eps)
               - eps * np.log(2 / (1 + np.exp(-1 / eps)))) < 1e-10
_, _, P = solve_eps(a3, b3, C3, 0.1)
macro("GapPlanTenth", sci(np.abs(P - Pstar).max()))
macro("GapCostTenthSci", sci(np.sum(C3 * P) - OT3))
assert (P > 0).all()

# (d) the proposition on eps -> 0 on random problems: bounds, monotone
#     cost, and convergence of the plans to the optimal vertex
rng = np.random.default_rng(1603)
for trial in range(30):
    m, n = rng.integers(2, 4), rng.integers(2, 5)
    a = rng.dirichlet(np.ones(m) * 2)
    b = rng.dirichlet(np.ones(n) * 2)
    C = rng.uniform(0, 3, (m, n))
    V, vals = solve_lp(a, b, C)
    ot = vals[0]
    klv = kl(V[0], np.outer(a, b))
    prev = None
    for eps in (1.0, 0.3, 0.1, 0.03):
        _, _, P, _ = sinkhorn_log(a, b, C, eps, tol=1e-13, maxit=200000)
        cost = np.sum(C * P)
        assert -1e-9 <= cost - ot <= eps * np.log(min(m, n)) + 1e-9
        assert cost - ot <= eps * (klv - kl(P, np.outer(a, b))) + 1e-9
        if prev is not None:
            assert cost <= prev + 1e-9
        prev = cost
    if vals[1] > vals[0] + 0.05:
        assert np.abs(P - V[0]).max() < 0.05

# (e) a problem with several optimal plans: C_ij = r_i + s_j (every plan
#     is optimal), P_eps is the independent plan for every eps
Csep = np.array([1.0, 2.0, 4.0])[:, None] + np.array([0.0, 3.0, 1.0])[None, :]
for eps in (0.1, 1.0):
    _, _, P = solve_eps(a3, b3, Csep, eps)
    assert np.abs(P - np.outer(a3, b3)).max() < 1e-12
# a 2 x 2 problem with a segment of optimal plans: C = 0 on the diagonal
# and on one off-diagonal entry is treated in the text by hand.

# =====================================================================
# 4. Birkhoff's contraction constant
# =====================================================================
def worst_pair(K, delta=1e-3, tiny=1e-9):
    """A pair (x, y) for which the ratio d_H(Kx,Ky)/d_H(x,y) is close to
    lambda(K), following the equality case of the proof."""
    m, n = K.shape
    L = np.log(K)
    best, arg = -1.0, None
    for i in range(m):
        for j in range(m):
            d = L[i] - L[j]
            if d.max() - d.min() > best:
                best = d.max() - d.min()
                arg = (i, j, int(d.argmax()), int(d.argmin()))
    i, j, k, l = arg
    eta = np.exp(best)
    Lam = np.exp(delta)
    # p = c e_k, q = e_l, with (Kp)_j / (Kq)_j = 1 / sqrt(eta Lam)
    c = K[j, l] / K[j, k] / np.sqrt(eta * Lam)
    p = np.full(n, tiny)
    q = np.full(n, tiny)
    p[k] = c
    q[l] = 1.0
    y = p + q
    x = Lam * p + q
    return x, y


rng = np.random.default_rng(1604)
rows = []
viol = 0
ntests = 0
for trial in range(120):
    m, n = [(2, 2), (3, 3), (3, 5), (6, 4), (10, 10)][trial % 5]
    spread = rng.uniform(0.2, 4.0)
    K = np.exp(rng.normal(0, spread, (m, n)))
    lam = lam_of(K)
    best = 0.0
    for _ in range(300):
        kind = rng.integers(0, 3)
        x = np.exp(rng.normal(0, rng.uniform(0.1, 6.0), n))
        if kind == 0:
            y = np.exp(rng.normal(0, rng.uniform(0.1, 6.0), n))
        elif kind == 1:                       # y close to x
            y = x * np.exp(rng.normal(0, 1e-3, n))
        else:                                 # two coordinates dominate
            y = x.copy()
            idx = rng.choice(n, 2, replace=False)
            y[idx[0]] *= np.exp(rng.uniform(0, 8))
        d = hilbert(x, y)
        if d < 1e-12:
            continue
        ratio = hilbert(K @ x, K @ y) / d
        ntests += 1
        if ratio > lam * (1 + 1e-9) + 1e-12:
            viol += 1
        best = max(best, ratio)
    x, y = worst_pair(K)
    r = hilbert(K @ x, K @ y) / hilbert(x, y)
    ntests += 1
    if r > lam * (1 + 1e-6):
        viol += 1
    rows.append([lam, best, r, m * n])
    assert r > lam * (1 - 5e-3)               # the constant is approached
assert viol == 0
write_dat("transport-birkhoff.dat", "lam random worst size", rows)
macro("BirkTests", group(ntests))
macro("BirkMatrices", len(rows))
macro("BirkWorstMin", np.floor(1e4 * min(r[2] / r[0] for r in rows)) / 1e4,
      4)
macro("BirkTauMin", min(r[0] for r in rows), 3)
macro("BirkRandomMean", np.mean([r[1] / r[0] for r in rows]), 2)
# the worked example of the lemma: K = [[2, 1], [1, 3]]
Kex = np.array([[2.0, 1.0], [1.0, 3.0]])
assert abs(eta_of(Kex) - 6.0) < 1e-12
lamex = (np.sqrt(6) - 1) / (np.sqrt(6) + 1)
macro("BirkExLam", lamex, 4)
xex, yex = np.array([1.0, 4.0]), np.array([2.0, 1.0])
dxy = hilbert(xex, yex)
dK = hilbert(Kex @ xex, Kex @ yex)
assert abs(dxy - np.log(8)) < 1e-12
assert np.allclose(Kex @ xex, [6, 13]) and np.allclose(Kex @ yex, [5, 5])
macro("BirkExD", dxy, 4)
macro("BirkExDK", dK, 4)
macro("BirkExRatio", dK / dxy, 4)
macro("BirkExBound", lamex * dxy, 4)
assert dK <= lamex * dxy
# the function G of the proof: G(delta) <= lambda delta
for eta in (1.0, 1.5, 6.0, 1e3, 1e8):
    cc = np.sqrt(eta)
    lam = (cc - 1) / (cc + 1)
    for delta in np.geomspace(1e-6, 50, 200):
        w = np.exp(delta / 2)
        G = 2 * np.log((cc * w + 1) / (cc + w))
        assert G <= lam * delta * (1 + 1e-9) + 1e-15
        for s in np.geomspace(1e-8, 1e8, 60):
            Lam = np.exp(delta)
            R = (Lam * eta * s + 1) * (s + 1) / ((eta * s + 1) * (Lam * s + 1))
            assert np.log(R) <= G + 1e-9
# the example of a matrix with a zero entry: no contraction
Kz = np.array([[1.0, 0.0], [0.0, 1.0]])
assert abs(hilbert(Kz @ xex, Kz @ yex) - dxy) < 1e-12

# =====================================================================
# 5. Sinkhorn on the bakeries: the bounds of the theorem
# =====================================================================
def sinkhorn_report(a, b, C, eps, iters):
    """Rows: k, d_H(u_k,u*) , d_H(v_k,v*), bound, l1 marginal error,
    d_H(P1, a), log-plan error; and lambda."""
    K, hist = sinkhorn(a, b, C, eps, iters)
    al, be, Ps, _ = sinkhorn_log(a, b, C, eps)
    us = a * np.exp(al / eps)
    vs = b * np.exp(be / eps)
    assert np.allclose(us[:, None] * K * vs[None, :], Ps, rtol=1e-9, atol=0)
    lam = lam_of(K)
    assert abs(lam_of(K.T) - lam) < 1e-12
    d0 = hilbert(hist[0][1], vs)
    rows = []
    for k in range(1, iters + 1):
        u, v = hist[k]
        du, dv = hilbert(u, us), hilbert(v, vs)
        P = u[:, None] * K * v[None, :]
        r = P.sum(1)
        dm = hilbert(r, a)
        l1 = np.abs(r - a).sum()
        logerr = np.abs(np.log(P) - np.log(Ps)).max()
        floor = 3e-13
        # (i) contraction
        assert du <= lam ** (2 * k - 1) * d0 * (1 + 1e-9) + floor
        assert dv <= lam ** (2 * k) * d0 * (1 + 1e-9) + floor
        assert dv <= lam * du * (1 + 1e-9) + floor
        # (ii) plans
        assert logerr <= du + dv + floor
        # (iii) marginals
        assert du <= dm / (1 - lam ** 2) * (1 + 1e-9) + floor
        assert dm <= (1 + lam ** 2) * du * (1 + 1e-9) + floor
        assert l1 <= np.exp(dm) - 1 + floor
        assert np.abs(P.sum(0) - b).max() < 1e-12
        rows.append([k, du, dv, lam ** (2 * k - 1) * d0, max(l1, 1e-17), dm,
                     logerr])
    return rows, lam, d0


sink_eps = [2.0, 1.0, 0.5]
for idx, eps in enumerate(sink_eps):
    iters = [10, 16, 30][idx]
    rows, lam, d0 = sinkhorn_report(a3, b3, C3, eps, iters)
    # rows whose distance is far above the rounding errors (so that the
    # printed digits do not depend on the machine)
    rows = [r for r in rows if r[1] > 1e-9]
    write_dat("transport-sink-%s.dat" % "abc"[idx],
              "k du bound", [[r[0], r[1], r[3]] for r in rows], fmt="%.4g")
    tag = "ABC"[idx]
    macro("SinkLam" + tag, lam, 4)
    macro("SinkLamSq" + tag, lam ** 2, 4)
    macro("SinkEta" + tag, eta_of(np.exp(-C3 / eps)), 1)
    # observed rate: geometric mean of the ratios du_{k+1}/du_k
    obs = (rows[-1][1] / rows[2][1]) ** (1.0 / (len(rows) - 3))
    macro("SinkLast" + tag, rows[-1][0])
    macro("SinkObs" + tag, obs, 4)
    # the first and the last of the ratios of which obs is the mean
    quot = [rows[q + 1][1] / rows[q][1] for q in range(2, len(rows) - 1)]
    macro("SinkFirst" + tag, quot[0], 4)
    macro("SinkFinal" + tag, quot[-1], 4)
    if tag == "B":
        assert all(p < q for p, q in zip(quot, quot[1:]))
    macro("SinkDzero" + tag, d0, 4)
    assert obs <= lam ** 2
# eta for the bakeries: exp of the largest C_ik + C_jl - C_jk - C_il
cross = max(C3[i, k] + C3[j, l] - C3[j, k] - C3[i, l]
            for i in range(3) for j in range(3)
            for k in range(3) for l in range(3))
macro("BakCross", "%d" % round(cross))
assert abs(eta_of(np.exp(-C3)) - np.exp(cross)) < 1e-9
assert cross <= 2 * (C3.max() - C3.min())
# the three numbers of the worked example (eps = 1): first iterations
rowsA, lamA, d0A = sinkhorn_report(a3, b3, C3, 1.0, 14)
for k in (1, 2, 3):
    macro("SinkDu%d" % k, rowsA[k - 1][1], 5)
    macro("SinkBd%d" % k, rowsA[k - 1][3], 5)
    macro("SinkLone%d" % k, rowsA[k - 1][4], 5)
# the stopping test: the computable bound and the true distance
for k in (3, 6):
    macro("SinkStop%d" % k, rowsA[k - 1][5] / (1 - lamA ** 2), 4)
    macro("SinkTrue%d" % k, rowsA[k - 1][1], 4)

# number of iterations to reach an l1 marginal error 1e-8
rows = []
for eps in [2.0, 1.0, 0.5, 0.25, 0.125, 0.0625]:
    al, be, P, k = sinkhorn_log(a3, b3, C3, eps, tol=1e-8)
    lam = lam_of(np.exp(-C3 / eps))
    se = np.sqrt(eta_of(np.exp(-C3 / eps)))
    rows.append([eps, k, 4 * se / (se + 1) ** 2])     # 1 - lambda^2
write_dat("transport-iters.dat", "eps iters gap", rows, fmt="%.8g")
macro("ItersOne", rows[1][1])
macro("ItersQuarter", rows[3][1])
macro("ItersSixteenth", rows[5][1])
macro("GapSixteenth", sci(rows[5][2]))
macro("GapOne", rows[1][2], 3)

# the theorem on random problems
rng = np.random.default_rng(1605)
for trial in range(40):
    m, n = rng.integers(2, 7), rng.integers(2, 7)
    a = rng.dirichlet(np.ones(m) * 2)
    b = rng.dirichlet(np.ones(n) * 2)
    C = rng.uniform(0, 1, (m, n)) * rng.uniform(0.5, 4)
    eps = rng.uniform(0.2, 2.0)
    sinkhorn_report(a, b, C, eps, 25)

# rounding: from a plan with exact columns to a plan of the polytope
def round_rows(P, a):
    r = P.sum(1)
    x = np.minimum(a / r, 1.0)
    F = x[:, None] * P
    er = a - F.sum(1)
    ec = P.sum(0) - F.sum(0)
    tau = er.sum()
    if tau <= 0:
        return F
    return F + np.outer(er, ec) / tau


for trial in range(200):
    m, n = rng.integers(2, 7), rng.integers(2, 7)
    a = rng.dirichlet(np.ones(m))
    b = rng.dirichlet(np.ones(n))
    C = rng.uniform(0, 3, (m, n))
    K, hist = sinkhorn(a, b, C, rng.uniform(0.05, 1.0), rng.integers(1, 4))
    u, v = hist[-1]
    P = u[:, None] * K * v[None, :]
    G = round_rows(P, a)
    assert (G >= 0).all()
    assert np.abs(G.sum(1) - a).max() < 1e-12
    assert np.abs(G.sum(0) - b).max() < 1e-12
    err = np.abs(P.sum(1) - a).sum()
    assert np.abs(G - P).sum() <= err + 1e-12
    assert abs(np.sum(C * (G - P))) <= np.abs(C).max() * err + 1e-12
# the worked example of the rounding: bakeries, eps = 1, one iteration
K, hist = sinkhorn(a3, b3, C3, 1.0, 1)
u, v = hist[1]
Pone = u[:, None] * K * v[None, :]
Gone = round_rows(Pone, a3)
for i in range(3):
    macro("RoundR%d" % (i + 1), Pone.sum(1)[i], 5)
macro("RoundErr", np.abs(Pone.sum(1) - a3).sum(), 5)
macro("RoundMove", np.abs(Gone - Pone).sum(), 5)
macro("RoundCostBefore", np.sum(C3 * Pone), 4)
macro("RoundCostAfter", np.sum(C3 * Gone), 4)
macro("RoundCostBound", 5 * np.abs(Pone.sum(1) - a3).sum(), 4)

# the 2 x 2 example of the rounding, done by hand in the text
P2r = np.array([[0.4, 0.1], [0.1, 0.4]])
G2r = round_rows(P2r, a2)
assert np.allclose(G2r, [[0.42, 0.18], [0.08, 0.32]])
assert abs(np.abs(G2r - P2r).sum() - 0.2) < 1e-12
assert abs(np.sum(C2 * P2r) - 0.2) + abs(np.sum(C2 * G2r) - 0.26) < 1e-12

# =====================================================================
# 6. Two histograms on the line: exact plan, entropic plans, underflow
# =====================================================================
NH = 40
xh = (np.arange(NH) + 0.5) / NH


def bump(c, s):
    return np.exp(-0.5 * ((xh - c) / s) ** 2)


ah = 0.6 * bump(0.22, 0.06) + 0.4 * bump(0.5, 0.05) + 0.004
bh = bump(0.68, 0.11) + 0.004
ah /= ah.sum()
bh /= bh.sum()
Ch = (xh[:, None] - xh[None, :]) ** 2
Pmono = northwest(ah, bh)
assert np.abs(Pmono.sum(1) - ah).max() < 1e-12
assert np.abs(Pmono.sum(0) - bh).max() < 1e-12
assert (Pmono > 0).sum() <= 2 * NH - 1
W22 = np.sum(Ch * Pmono)
# the monotone plan is optimal: certificate by prices.  On its support
# the equalities alpha_i + beta_j = C_ij determine the prices (the
# support is a staircase); feasibility is checked on all pairs.
alh = np.zeros(NH)
beh = np.zeros(NH)
i = j = 0
beh[0] = Ch[0, 0] - alh[0]
path = [(0, 0)]
while (i, j) != (NH - 1, NH - 1):
    if j + 1 < NH and Pmono[i, j + 1] > 0:
        j += 1
        beh[j] = Ch[i, j] - alh[i]
    elif i + 1 < NH and Pmono[i + 1, j] > 0:
        i += 1
        alh[i] = Ch[i, j] - beh[j]
    else:                                     # degenerate corner
        i += 1
        j += 1
        alh[i] = Ch[i, j - 1] - beh[j - 1]
        beh[j] = Ch[i, j] - alh[i]
    path.append((i, j))
slack = Ch - alh[:, None] - beh[None, :]
assert slack.min() > -1e-12
assert np.abs(slack[Pmono > 0]).max() < 1e-12
assert abs(ah @ alh + bh @ beh - W22) < 1e-12
macro("HistN", NH)
macro("HistW", W22, 5)
macro("HistWroot", np.sqrt(W22), 4)
# W_1 by the two formulas (cumulative sums; monotone plan)
W1mono = np.sum(np.abs(xh[:, None] - xh[None, :]) * Pmono)
W1cdf = np.sum(np.abs(np.cumsum(ah) - np.cumsum(bh))[:-1] * np.diff(xh))
assert abs(W1mono - W1cdf) < 1e-12
macro("HistWone", W1mono, 4)
macro("HistMeanShift", abs(xh @ ah - xh @ bh), 4)
assert np.sqrt(W22) >= W1mono >= abs(xh @ ah - xh @ bh) - 1e-12
write_dat("transport-hist-marg.dat", "x a b",
          [[xh[k], ah[k], bh[k]] for k in range(NH)])

hist_eps = [0.05, 0.005, 0.0002]
heat_tex(Pmono, "transport-heat-hist-lp.tex", cell=0.1)
for idx, eps in enumerate(hist_eps):
    tag = "ABC"[idx]
    al, be, P, k = sinkhorn_log(ah, bh, Ch, eps, tol=1e-10, maxit=400000)
    assert np.abs(P.sum(1) - ah).sum() < 1e-9
    assert np.abs(P.sum(0) - bh).max() < 1e-12
    cost = np.sum(Ch * P)
    assert W22 - 1e-12 <= cost <= W22 + eps * np.log(NH)
    heat_tex(P, "transport-heat-hist-%s.tex" % "abc"[idx], cell=0.1)
    macro("HistCost" + tag, cost, 5)
    macro("HistIters" + tag, k)
    macro("HistBound" + tag, eps * np.log(NH), 5)
    macro("HistUpper" + tag, W22 + eps * np.log(NH), 5)
    hist_iters = locals().get("hist_iters", []) + [k]
    # the kernel: smallest entry, and what the plain iteration does
    with np.errstate(all="ignore"):
        Kh_ = np.exp(-Ch / eps)
        v = np.ones(NH)
        ok = True
        for it in range(2000):
            u = ah / (Kh_ @ v)
            v = bh / (Kh_.T @ u)
            if not (np.isfinite(u).all() and np.isfinite(v).all()):
                ok = False
                macro("HistFailIter", it + 1)
                break
    macro("HistKmin" + tag, "%.0f" % (-Ch.max() / eps / np.log(10)))
    macro("HistZeros" + tag, int((Kh_ == 0).sum()))
    macro("HistPlain" + tag, "runs" if ok else "fails")
    if idx == 2:
        assert not ok and (Kh_ == 0).sum() > 0
    else:
        assert ok
macro("HistCmaxOverEps", "%.0f" % (Ch.max() / hist_eps[2]))
macro("HistItersRatio", hist_iters[1] / hist_iters[0], 1)
# the monotone plan moves mass to the right only (so W_1 = shift of means)
ii, jj = np.nonzero(Pmono)
assert (jj >= ii).all()
macro("HistCmax", Ch.max(), 4)
macro("ExpUnder", "745")
assert np.exp(-745.0) > 0 and np.exp(-745.2) == 0.0

# =====================================================================
# 7. Two clouds of points in the plane
# =====================================================================
rng = np.random.default_rng(1607)
NC = 8
X = np.column_stack([rng.uniform(0.2, 5.8, NC), rng.uniform(0.2, 3.6, NC)])
Y = np.column_stack([rng.uniform(0.2, 5.8, NC), rng.uniform(0.2, 3.6, NC)])
Cc = ((X[:, None, :] - Y[None, :, :]) ** 2).sum(2)
best, sig = np.inf, None
second = np.inf
for perm in itertools.permutations(range(NC)):
    val = Cc[np.arange(NC), perm].sum()
    if val < best:
        second = best
        best, sig = val, perm
    elif val < second:
        second = val
sig = np.array(sig)
uc = np.full(NC, 1.0 / NC)
# certificate: prices with equality on the routes (i, sigma(i)), found by
# the Bellman-Ford iteration on the differences alpha_i - alpha_k <=
# C[i, sigma(k)] - C[k, sigma(k)]
alc = np.zeros(NC)
for _ in range(NC + 1):
    for i in range(NC):
        for k in range(NC):
            alc[i] = min(alc[i], alc[k] + Cc[i, sig[k]] - Cc[k, sig[k]])
bec = np.zeros(NC)
bec[sig] = Cc[np.arange(NC), sig] - alc
slackc = Cc - alc[:, None] - bec[None, :]
assert slackc.min() > -1e-10
assert np.abs(slackc[np.arange(NC), sig]).max() < 1e-10
assert abs((alc.sum() + bec.sum()) / NC - best / NC) < 1e-10
macro("CloudN", NC)
macro("CloudPerms", group(40320))
macro("CloudCost", best / NC, 4)
macro("CloudSecond", second / NC, 4)
macro("CloudWtwo", np.sqrt(best / NC), 4)
lines = ["%% Generated by tools/%s -- do not edit by hand." % SCRIPT]
for i in range(NC):
    lines.append("\\draw[bookpitfall, thick] (%.4f,%.4f) -- (%.4f,%.4f);"
                 % (X[i, 0], X[i, 1], Y[sig[i], 0], Y[sig[i], 1]))
open(OUT + "transport-cloud-match.tex", "w").write("\n".join(lines) + "\n")
lines = ["%% Generated by tools/%s -- do not edit by hand." % SCRIPT]
for i in range(NC):
    lines.append("\\fill[bookaccent] (%.4f,%.4f) circle (2.2pt);"
                 % (X[i, 0], X[i, 1]))
for j in range(NC):
    lines.append("\\fill[bookexample] (%.4f,%.4f) rectangle (%.4f,%.4f);"
                 % (Y[j, 0] - 0.065, Y[j, 1] - 0.065, Y[j, 0] + 0.065,
                    Y[j, 1] + 0.065))
open(OUT + "transport-cloud-points.tex", "w").write("\n".join(lines) + "\n")
eps_c = 0.3
al, be, Pc, kc = sinkhorn_log(uc, uc, Cc, eps_c, tol=1e-10)
macro("CloudEps", eps_c, 1)
macro("CloudIters", kc)
macro("CloudEntCost", np.sum(Cc * Pc), 4)
lines = ["%% Generated by tools/%s -- do not edit by hand." % SCRIPT]
nlines = 0
for i in range(NC):
    for j in range(NC):
        s = int(round(100 * Pc[i, j] * NC))
        if s >= 5:
            nlines += 1
            lines.append("\\draw[bookaccent!%d, line width=0.9pt] "
                         "(%.4f,%.4f) -- (%.4f,%.4f);"
                         % (s, X[i, 0], X[i, 1], Y[j, 0], Y[j, 1]))
open(OUT + "transport-cloud-ent.tex", "w").write("\n".join(lines) + "\n")
macro("CloudLines", nlines)
assert (Pc.argmax(1) == sig).all()            # the largest entry of each row
nn = Cc.argmin(1)
macro("CloudNNdistinct", len(set(nn.tolist())))
macro("CloudNNagree", int((nn == sig).sum()))
macro("CloudMaxShare", (Pc[np.arange(NC), sig] * NC).min(), 2)
al, be, Pc2, kc2 = sinkhorn_log(uc, uc, Cc, 0.1, tol=1e-10)
macro("CloudSmallShare", (Pc2[np.arange(NC), sig] * NC).min(), 2)
macro("CloudSmallIters", kc2)
macro("CloudSmallCost", np.sum(Cc * Pc2), 4)

# =====================================================================
# 8. Wasserstein distances: small examples of the text
# =====================================================================
# (a) Kantorovich-Rubinstein on the line: mu on {0, 1, 5}, nu on {2, 4}
xk = np.array([0.0, 1.0, 5.0])
yk = np.array([2.0, 4.0])
ak = np.array([0.5, 0.25, 0.25])
bk = np.array([0.5, 0.5])
Ck = np.abs(xk[:, None] - yk[None, :])
Vk, valsk = solve_lp(ak, bk, Ck)
assert abs(valsk[0] - 2.0) < 1e-12
Pk = northwest(ak, bk)
assert np.allclose(Pk, [[0.5, 0.0], [0.0, 0.25], [0.0, 0.25]])
assert abs(np.sum(Ck * Pk) - 2.0) < 1e-12
# a second optimal plan
Pk2 = np.array([[0.25, 0.25], [0.25, 0.0], [0.0, 0.25]])
assert np.allclose(Pk2.sum(1), ak) and np.allclose(Pk2.sum(0), bk)
assert abs(np.sum(Ck * Pk2) - 2.0) < 1e-12
# the potential of the proof for the optimal prices beta = (0, 2):
# g(z) = min_j (|z - y_j| - beta_j)
bek = np.array([0.0, 2.0])
alk = np.min(Ck - bek[None, :], axis=1)
assert np.allclose(alk, [2.0, 1.0, -1.0])
assert abs(ak @ alk + bk @ bek - 2.0) < 1e-12
zs = np.linspace(-1.0, 7.0, 321)
gz = np.min(np.abs(zs[:, None] - yk[None, :]) - bek[None, :], axis=1)
assert np.allclose(gz, np.where(zs <= 4, 2 - zs, zs - 6))
assert np.abs(np.diff(gz)).max() <= (zs[1] - zs[0]) * (1 + 1e-9)
gx = np.where(xk <= 4, 2 - xk, xk - 6)
gy = np.where(yk <= 4, 2 - yk, yk - 6)
assert abs(ak @ gx - bk @ gy - 2.0) < 1e-12
write_dat("transport-kr.dat", "z g", np.column_stack([zs, gz]))
# a 1-Lipschitz function that is not optimal: g(z) = -z gives less
assert abs(ak @ (-xk) - bk @ (-yk) - 1.5) < 1e-12
# cumulative formula on the common grid 0, 1, 2, 4, 5
grid = np.array([0.0, 1.0, 2.0, 4.0, 5.0])
wa = np.array([0.5, 0.25, 0.0, 0.0, 0.25])
wb = np.array([0.0, 0.0, 0.5, 0.5, 0.0])
assert abs(np.sum(np.abs(np.cumsum(wa) - np.cumsum(wb))[:-1] * np.diff(grid))
           - 2.0) < 1e-12

# (b) the triangle inequality and its failures
def wp(xs, a, ys, b, p):
    """W_p between two measures on the line (enumeration of vertices)."""
    C = np.abs(np.asarray(xs)[:, None] - np.asarray(ys)[None, :]) ** p
    _, vals = solve_lp(np.asarray(a, float), np.asarray(b, float), C)
    return vals[0] ** (1.0 / p)


half = wp([0.0], [1.0], [0.0, 1.0], [0.5, 0.5], 0.5)
assert abs(half - 0.25) < 1e-12
assert abs(wp([0.0], [1.0], [1.0], [1.0], 0.5) - 1.0) < 1e-12
rng = np.random.default_rng(1607)
for trial in range(60):
    p = [1.0, 2.0, 3.0][trial % 3]
    pts = [np.sort(rng.uniform(0, 4, 3)) for _ in range(3)]
    ws = [rng.dirichlet(np.ones(3)) for _ in range(3)]
    d01 = wp(pts[0], ws[0], pts[1], ws[1], p)
    d12 = wp(pts[1], ws[1], pts[2], ws[2], p)
    d02 = wp(pts[0], ws[0], pts[2], ws[2], p)
    assert d02 <= d01 + d12 + 1e-10
    # sorted points: the monotone plan is optimal
    Cm = np.abs(pts[0][:, None] - pts[1][None, :]) ** p
    assert abs(np.sum(Cm * northwest(ws[0], ws[1])) - d01 ** p) < 1e-10
# W_p for the example of the definition: mu = (1/2)(delta_0 + delta_2),
# nu = (1/2)(delta_1 + delta_5)
for p, tag in [(1.0, "One"), (2.0, "Two")]:
    val = wp([0.0, 2.0], [0.5, 0.5], [1.0, 5.0], [0.5, 0.5], p)
    macro("DefW" + tag, val, 4)
assert abs(wp([0.0, 2.0], [0.5, 0.5], [1.0, 5.0], [0.5, 0.5], 1.0) - 2) < 1e-12
assert abs(wp([0.0, 2.0], [0.5, 0.5], [1.0, 5.0], [0.5, 0.5], 2.0) ** 2
           - 5) < 1e-12
# concave cost: the crossing plan is better
conc = lambda t: np.sqrt(abs(t))
macro("ConcCross", 0.5 * (conc(0 - 2) + conc(1 - 1)), 4)
assert 0.5 * (conc(0 - 1) + conc(1 - 2)) == 1.0
# the monotone plan of the text: points 0, 1, 3 and 1, 2, 4, h(t) = t^2
xl, yl = np.array([0.0, 1.0, 3.0]), np.array([1.0, 2.0, 4.0])
Cl = (xl[:, None] - yl[None, :]) ** 2
Vl, valsl = solve_lp(a3, b3, Cl)
assert np.allclose(Vl[0], NW3) and abs(valsl[0] - 3.5) < 1e-12
macro("LineVal", valsl[0], 1)
macro("LineRoot", np.sqrt(valsl[0]), 4)
macro("LineSecond", valsl[1], 1)
macro("LineVertices", len(Vl))

# =====================================================================
# 9. Numbers of the solutions of the exercises
# =====================================================================
# Exercise "two sources and three destinations"
aE = np.array([0.4, 0.6])
bE = np.array([0.3, 0.3, 0.4])
CE = np.array([[1.0, 2.0, 4.0], [3.0, 1.0, 2.0]])
VE, valsE = solve_lp(aE, bE, CE)
PE = northwest(aE, bE)
assert np.allclose(PE, [[0.3, 0.1, 0.0], [0.0, 0.2, 0.4]])
assert np.allclose(VE[0], PE) and abs(valsE[0] - 1.5) < 1e-12
# the costs are h(x_i - y_j), x = (0, 1), y = (0, 1, 2), h convex and
# piecewise affine with h(-2) = 4, h(-1) = 2, h(0) = 1, h(1) = 3
hE = {-2: 4.0, -1: 2.0, 0: 1.0, 1: 3.0}
assert all(CE[i, j] == hE[i - j] for i in range(2) for j in range(3))
assert valsE[1] > 1.5 + 0.05                       # unique optimal vertex
macro("ExAIndep", np.sum(CE * np.outer(aE, bE)), 2)
alE, beE = np.array([0.0, -1.0]), np.array([1.0, 2.0, 3.0])
SE = CE - alE[:, None] - beE[None, :]
assert (SE >= 0).all() and np.allclose(SE[PE > 0], 0)
assert abs(aE @ alE + bE @ beE - 1.5) < 1e-12
# Exercise "best response on both sides", bakeries
be0 = np.ones(3)
alh0 = np.min(C3 - be0[None, :], axis=1)
beh0 = np.min(C3 - alh0[:, None], axis=0)
assert np.allclose(alh0, [1, 0, 1]) and np.allclose(beh0, [1, 1, 1])
assert abs(a3 @ alh0 + b3 @ beh0 - 1.7) < 1e-12
assert np.allclose(np.min(C3 - beh0[None, :], axis=1), alh0)
# Exercise "extreme plans of equal weights are matchings": n = 3
V33 = basic_plans(np.full(3, 1 / 3), np.full(3, 1 / 3))
assert len(V33) == 6
for P in V33:
    assert np.allclose(np.sort(P.ravel())[-3:], 1 / 3)
    assert (P > 1e-12).sum() == 3
# Exercise "cost that only asks whether mass moves"
_, valsTV = solve_lp(a3, b3, 1.0 - np.eye(3))
assert abs(valsTV[0] - 0.3) < 1e-12
assert abs(1 - np.minimum(a3, b3).sum() - 0.3) < 1e-12
rngE = np.random.default_rng(1609)
for _ in range(20):
    aa, bb = rngE.dirichlet(np.ones(3)), rngE.dirichlet(np.ones(3))
    _, vv = solve_lp(aa, bb, 1.0 - np.eye(3))
    assert abs(vv[0] - 0.5 * np.abs(aa - bb).sum()) < 1e-10
# Exercise "soft minimum"
for eps, tag in [(1.0, "One"), (0.1, "Tenth")]:
    val = -eps * np.log(0.5 * (1 + np.exp(-1 / eps)))
    assert 0 <= val <= eps * np.log(2)
    macro("ExSoft" + tag, val, 5)
    macro("ExSoftBound" + tag, eps * np.log(2), 5)
# Exercise "alternate maximization": the dual values do not decrease and
# stay below the entropic value (bakeries, eps = 1)
la3, lb3 = np.log(a3), np.log(b3)
beta = -1.0 * lb3
prev = -np.inf
_, _, Pe1 = solve_eps(a3, b3, C3, 1.0)
ote1 = entropic_value(Pe1, a3, b3, C3, 1.0)
alpha = np.zeros(3)
for k in range(12):
    alpha = -lse(lb3[None, :] + (beta[None, :] - C3), 1)
    beta = -lse(la3[:, None] + (alpha[:, None] - C3), 0)
    val = dual_value(alpha, beta, a3, b3, C3, 1.0)
    assert abs(val - (a3 @ alpha + b3 @ beta)) < 1e-12
    assert prev - 1e-12 <= val <= ote1 + 1e-12
    prev = val
# Exercise "kernel of rank one"
Kr = np.exp(-Csep)
assert abs(eta_of(Kr) - 1) < 1e-12
_, hr = sinkhorn(a3, b3, Csep, 1.0, 1)
assert np.allclose(hr[1][0][:, None] * Kr * hr[1][1][None, :],
                   np.outer(a3, b3))
# Exercise "the contraction constant cannot be improved", c = 1/2
Kc = np.array([[1.0, 0.5], [0.5, 1.0]])
assert abs(lam_of(Kc) - 1 / 3) < 1e-12
for t, tag in [(1.0, "A"), (0.1, "B"), (0.01, "C")]:
    xt = np.array([np.exp(t), 1.0])
    ratio = hilbert(Kc @ xt, Kc @ np.ones(2)) / hilbert(xt, np.ones(2))
    assert abs(hilbert(xt, np.ones(2)) - t) < 1e-12
    assert abs(ratio - np.log((np.exp(t) + 0.5) / (0.5 * np.exp(t) + 1)) / t
               ) < 1e-12
    assert ratio < 1 / 3
    macro("ExSharp" + tag, ratio, 5)
# Exercise "means": W_1 <= W_p, the mean bound and translations
rngE = np.random.default_rng(1610)
for _ in range(20):
    xs_, ys_ = np.sort(rngE.uniform(0, 3, 3)), np.sort(rngE.uniform(0, 3, 3))
    wa_, wb_ = rngE.dirichlet(np.ones(3)), rngE.dirichlet(np.ones(3))
    w1 = wp(xs_, wa_, ys_, wb_, 1.0)
    w2 = wp(xs_, wa_, ys_, wb_, 2.0)
    assert abs(xs_ @ wa_ - ys_ @ wb_) <= w1 + 1e-10 <= w2 + 2e-10
    assert abs(wp(xs_, wa_, xs_ + 0.7, wa_, 2.0) - 0.7) < 1e-10
    # cumulative formula
    grid_ = np.concatenate([xs_, ys_])
    order = np.argsort(grid_)
    wa2 = np.concatenate([wa_, np.zeros(3)])[order]
    wb2 = np.concatenate([np.zeros(3), wb_])[order]
    cdf = np.sum(np.abs(np.cumsum(wa2) - np.cumsum(wb2))[:-1]
                 * np.diff(grid_[order]))
    assert abs(cdf - w1) < 1e-10

# ---------------------------------------------------------------------
lines = ["%% Generated by tools/%s -- do not edit by hand." % SCRIPT]
for key in sorted(mac):
    lines.append("\\newcommand{\\%s}{%s}" % (key, mac[key]))
open(OUT + "transport-data.tex", "w").write("\n".join(lines) + "\n")
print("wrote", len(mac), "macros")
