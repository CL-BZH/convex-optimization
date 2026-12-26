#!/usr/bin/env python3
"""Numbers and figure data of Chapter 13 (Splitting Methods).

Writes book/figures/splitting-data.tex (macros for the decimal numbers
quoted in the text) and book/figures/splitting-*.dat (curves), after
checking every worked example of the chapter and of its exercises, and
after testing each proved bound on random problems.  Every reference
solution is computed by a method different from the one that is tested.
NumPy only; the only random numbers come from seeded generators.
"""
import os
from fractions import Fraction

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "..", "book", "figures")
macros = []


def macro(name, value, digits=3):
    """Record \\split<name> as a number rounded to `digits` decimals."""
    text = f"{value:.{digits}f}"
    if float(text) == 0.0:          # no "-0.000"
        text = f"{0.0:.{digits}f}"
    macros.append(f"\\newcommand{{\\split{name}}}{{{text}}}")


def macro_text(name, text):
    macros.append(f"\\newcommand{{\\split{name}}}{{{text}}}")


def sci(value, digits=1):
    """A number in the form a.b x 10^{e}, as LaTeX (math mode)."""
    mant, exp = f"{value:.{digits}e}".split("e")
    return f"{mant}\\times10^{{{int(exp)}}}"


FLOOR = 1e-9


def write_dat(name, header, rows, col=None):
    """Write a table with 4 significant digits.

    If `col` is given, the table stops before the first row whose entry
    `col` is below FLOOR: such small numbers are differences of rounded
    quantities, and their digits depend on the machine.
    """
    with open(os.path.join(FIG, name), "w") as out:
        out.write(header + "\n")
        for row in rows:
            if col is not None and row[col] < FLOOR:
                break
            out.write(" ".join(f"{v:.4g}" for v in row) + "\n")


def soft(v, kappa):
    """Soft-thresholding: the proximal operator of kappa * |.|_1."""
    return np.sign(v) * np.maximum(np.abs(v) - kappa, 0.0)


# =====================================================================
# 1. Dual ascent
# =====================================================================
# --- the worked example: f(x) = |x - t|^2/2 on the box [0,1]^3, ---------
# --- one constraint x1 + x2 + x3 = 1 ------------------------------------
t3 = np.array([1.2, 0.6, 0.3])
b3 = 1.0


def da_x(nu, t=t3):
    return np.clip(t - nu, 0.0, 1.0)


def da_phi(nu, t=t3, b=b3):
    x = da_x(nu, t)
    return 0.5 * np.sum((x - t) ** 2) + nu * (np.sum(x) - b)


# the dual function is the infimum of the Lagrangian (grid check)
grid = np.linspace(0.0, 1.0, 2001)
for nu in (-0.5, 0.0, 0.3, 0.4, 0.9, 1.5):
    val = sum(np.min(0.5 * (grid - ti) ** 2 + nu * grid) for ti in t3) - nu * b3
    assert abs(val - da_phi(nu)) < 1e-6
# gradient of the dual function = residual, by finite differences
for nu in (-0.3, 0.1, 0.35, 0.8):
    fd = (da_phi(nu + 1e-6) - da_phi(nu - 1e-6)) / 2e-6
    assert abs(fd - (np.sum(da_x(nu)) - b3)) < 1e-5
# the solution: nu = 0.4, x = (0.8, 0.2, 0), p = d = 0.205
assert np.allclose(da_x(0.4), [0.8, 0.2, 0.0])
assert abs(np.sum(da_x(0.4)) - 1) < 1e-12
assert abs(da_phi(0.4) - 0.205) < 1e-12
assert abs(0.5 * np.sum((da_x(0.4) - t3) ** 2) - 0.205) < 1e-12
# brute force on the feasible set (x3 = 1 - x1 - x2)
g1, g2 = np.meshgrid(np.linspace(0, 1, 1001), np.linspace(0, 1, 1001))
g3 = 1 - g1 - g2
vals = 0.5 * ((g1 - 1.2) ** 2 + (g2 - 0.6) ** 2 + (g3 - 0.3) ** 2)
vals[(g3 < -1e-12) | (g3 > 1 + 1e-12)] = np.inf
assert abs(vals.min() - 0.205) < 1e-6
# three steps with eta = m/|A|^2 = 1/3
eta3 = 1.0 / 3.0
nu = 0.0
da_rows = []
for k in range(8):
    x = da_x(nu)
    da_rows.append((k, nu, da_phi(nu), *x, np.sum(x) - b3))
    nu = nu + eta3 * (np.sum(x) - b3)
assert np.allclose(da_rows[0][3:6], [1.0, 0.6, 0.3]) and abs(da_rows[0][6] - 0.9) < 1e-12
assert abs(da_rows[1][1] - 0.3) < 1e-12
assert np.allclose(da_rows[1][3:6], [0.9, 0.3, 0.0]) and abs(da_rows[1][6] - 0.2) < 1e-12
assert abs(da_rows[2][1] - 0.3 - 0.2 / 3) < 1e-12
assert abs(da_rows[0][2] - 0.02) < 1e-12          # phi(0)
assert abs(da_rows[1][2] - 0.195) < 1e-12         # phi(0.3)
macro("DaNuTwo", da_rows[2][1], 4)
macro("DaNuThree", da_rows[3][1], 4)
macro("DaPhiTwo", da_rows[2][2], 4)
macro("DaXTwoA", da_rows[2][3], 4)
macro("DaXTwoB", da_rows[2][4], 4)
macro("DaResTwo", da_rows[2][6], 4)
# bound of the theorem at k = 1, 2: |A|^2 R^2 / (2 m k) = 3 * 0.16 / (2k)
assert 0.205 - da_rows[1][2] <= 3 * 0.16 / 2 + 1e-12
assert 0.205 - da_rows[2][2] <= 3 * 0.16 / 4 + 1e-12
write_dat("splitting-da-phi.dat", "nu phi",
          [(v, da_phi(v)) for v in np.linspace(-0.25, 0.95, 121)])
write_dat("splitting-da-iter.dat", "nu phi",
          [(r[1], r[2]) for r in da_rows[:4]])

# --- a larger problem for the rates: 60 variables, weights a_i -----------
rng = np.random.default_rng(13)
nL = 60
aL = rng.uniform(0.2, 3.0, nL)
tL = rng.normal(0.5, 1.0, nL)
bL = 0.35 * np.sum(aL)


def daL_x(nu):
    return np.clip(tL - nu * aL, 0.0, 1.0)


def daL_phi(nu):
    x = daL_x(nu)
    return 0.5 * np.sum((x - tL) ** 2) + nu * (aL @ x - bL)


# reference dual solution by bisection on the residual (non-increasing)
lo, hi = -100.0, 100.0
assert aL @ daL_x(lo) - bL > 0 > aL @ daL_x(hi) - bL
for _ in range(200):
    mid = 0.5 * (lo + hi)
    if aL @ daL_x(mid) - bL > 0:
        lo = mid
    else:
        hi = mid
nuL = 0.5 * (lo + hi)
xL = daL_x(nuL)
assert abs(aL @ xL - bL) < 1e-10
dL = daL_phi(nuL)
assert abs(dL - 0.5 * np.sum((xL - tL) ** 2)) < 1e-9     # no gap
normA2 = aL @ aL
etaL = 1.0 / normA2
nu = 0.0
R2 = (nu - nuL) ** 2
rows = []
for k in range(1, 201):
    x = daL_x(nu)                       # x_k = minimizer for nu_{k-1}
    gap_prev = dL - daL_phi(nu)
    assert np.sum((x - xL) ** 2) <= 2 * gap_prev + 1e-12
    nu = nu + etaL * (aL @ x - bL)      # nu_k
    gap = dL - daL_phi(nu)
    bound = normA2 * R2 / (2 * k)
    assert -1e-12 <= gap <= bound + 1e-12
    rows.append((k, gap, bound))
write_dat("splitting-da-rate.dat", "k gap bound", rows[:60], col=1)
macro("DaLargeNormSq", normA2, 1)
macro("DaLargeNu", nuL, 3)
macro("DaLargeR", abs(nuL), 3)


# random tests of the two bounds of the dual ascent theorem, q = 3
def test_dual_ascent(seed):
    r = np.random.default_rng(seed)
    n, q = 12, 3
    A = r.normal(size=(q, n))
    t = r.normal(size=n)
    xin = r.uniform(0.2, 0.8, n)
    b = A @ xin                        # a point of the open box is feasible
    nA2 = np.linalg.norm(A, 2) ** 2

    def xof(nu):
        return np.clip(t - A.T @ nu, 0.0, 1.0)

    def phi(nu):
        x = xof(nu)
        return 0.5 * np.sum((x - t) ** 2) + nu @ (A @ x - b)

    # reference: many accelerated steps on the dual (a different method)
    nu = np.zeros(q)
    w, tk = nu.copy(), 1.0
    for _ in range(40000):
        new = w + (A @ xof(w) - b) / nA2
        tk1 = 0.5 * (1 + np.sqrt(1 + 4 * tk * tk))
        w = new + (tk - 1) / tk1 * (new - nu)
        nu, tk = new, tk1
    nus, xs = nu, xof(nu)
    if np.linalg.norm(A @ xs - b) > 1e-9:
        return
    d = phi(nus)
    nu = r.normal(size=q)
    R2 = np.sum((nu - nus) ** 2)
    for k in range(1, 300):
        x = xof(nu)
        assert np.sum((x - xs) ** 2) <= 2 * (d - phi(nu)) + 1e-8
        nu = nu + (A @ x - b) / nA2
        assert d - phi(nu) <= nA2 * R2 / (2 * k) + 1e-8


for s in range(30):
    test_dual_ascent(s)

# --- without strong convexity: f = |x|, constraint x = 1 ------------------
xg = np.linspace(-50, 50, 1_000_001)
for nu, val in ((-1.0, 1.0), (-0.5, 0.5), (0.0, 0.0), (0.7, -0.7), (1.0, -1.0)):
    assert abs(np.min(np.abs(xg) + nu * (xg - 1)) - val) < 1e-9
assert np.min(np.abs(xg) + 1.1 * (xg - 1)) < -5.9     # -> -infinity
assert np.min(np.abs(xg) - 1.1 * (xg - 1)) < -3.8

# =====================================================================
# 2. Method of multipliers
# =====================================================================
# --- f = |x|, x = 1, rho = 1/2, nu_0 = 0 ---------------------------------
xg = np.linspace(-4, 4, 800001)
nu, rho = 0.0, 0.5
mm = []
for k in range(4):
    x = xg[np.argmin(np.abs(xg) + nu * (xg - 1) + 0.5 * rho * (xg - 1) ** 2)]
    # the dual form of the step: nu_{k+1} = max(nu_k - rho, -1)
    assert abs((nu + rho * (x - 1)) - max(nu - rho, -1.0)) < 1e-4
    nu = nu + rho * (x - 1)
    mm.append((round(float(x), 4), round(float(nu), 4)))
assert mm == [(0.0, -0.5), (0.0, -1.0), (1.0, -1.0), (1.0, -1.0)]
# the proximal step on the dual, by a grid over nu in [-1, 1]
ng = np.linspace(-1, 1, 200001)
for nuk in (0.0, -0.5, -1.0, 0.8):
    arg = ng[np.argmax(-ng - (ng - nuk) ** 2 / (2 * rho))]
    assert abs(arg - max(nuk - rho, -1.0)) < 1e-4
write_dat("splitting-mm-lag.dat", "x lag aug",
          [(v, abs(v) - 0.5 * (v - 1), abs(v) - 0.5 * (v - 1) + 0.25 * (v - 1) ** 2)
           for v in np.linspace(-1.5, 2.5, 161)])


# --- random tests of the theorem on the method of multipliers -------------
# f(x) = |P x - d|^2 / 2 with P of rank < n (f is not strongly convex)
def test_multipliers(seed):
    r = np.random.default_rng(seed)
    n, q, rp = 6, 2, 4
    P, d = r.normal(size=(rp, n)), r.normal(size=rp)
    A, b = r.normal(size=(q, n)), r.normal(size=q)
    rho = float(r.uniform(0.2, 3.0))
    # reference: the KKT system, solved in the least-squares sense
    Kmat = np.block([[P.T @ P, A.T], [A, np.zeros((q, q))]])
    sol = np.linalg.lstsq(Kmat, np.concatenate([P.T @ d, b]), rcond=None)[0]
    xs, nus = sol[:n], sol[n:]
    assert np.allclose(Kmat @ sol, np.concatenate([P.T @ d, b]), atol=1e-9)
    pstar = 0.5 * np.sum((P @ xs - d) ** 2)
    # the dual solutions form an affine set: take the one closest to nu_0
    nu = r.normal(size=q)
    null = np.eye(q) - np.linalg.pinv(A.T) @ A.T      # projector on ker A^T
    nus = nus + null @ (nu - nus)
    R2 = np.sum((nu - nus) ** 2)
    H = P.T @ P + rho * A.T @ A
    assert np.linalg.eigvalsh(H)[0] > 1e-8
    prev_res = np.inf
    for k in range(1, 200):
        x = np.linalg.solve(H, P.T @ d - A.T @ nu + rho * A.T @ b)
        res = A @ x - b
        nu = nu + rho * res
        # x minimizes the ordinary Lagrangian at the new multiplier
        assert np.linalg.norm(P.T @ (P @ x - d) + A.T @ nu) < 1e-7
        phi = 0.5 * np.sum((P @ x - d) ** 2) + nu @ res
        assert -1e-8 <= pstar - phi <= R2 / (2 * rho * k) + 1e-8
        assert res @ res <= R2 / (rho * rho * k) + 1e-8
        assert np.linalg.norm(res) <= prev_res + 1e-9
        prev_res = np.linalg.norm(res)
        fval = 0.5 * np.sum((P @ x - d) ** 2)
        assert fval - pstar <= np.linalg.norm(nu) * np.linalg.norm(res) + 1e-8
        assert fval - pstar >= -np.linalg.norm(nus) * np.linalg.norm(res) - 1e-8


for s in range(40):
    test_multipliers(s)

# =====================================================================
# 3. ADMM
# =====================================================================
# --- alternating minimization picture: (x-3)^2/2 + (z+1)^2/2, x = z -------
# augmented Lagrangian at nu = 0, rho = 1; joint minimizer and one sweep
rho = 1.0
Hq = np.array([[1 + rho, -rho], [-rho, 1 + rho]])
joint = np.linalg.solve(Hq, np.array([3.0, -1.0]))
assert np.allclose(joint, [5 / 3, 1 / 3])
z0 = -1.0
x1 = (3 + rho * z0) / (1 + rho)
z1 = (-1 + rho * x1) / (1 + rho)
assert (x1, z1) == (1.0, 0.0)

# --- the scalar lasso by hand: (x-3)^2/2 + |z|, x = z, rho = 1 ------------
x, z, nu = 0.0, 0.0, 0.0
hand = []
for k in range(40):
    x = (3 + z - nu) / 2
    z = float(soft(np.array([x + nu]), 1.0)[0])
    nu = nu + (x - z)
    hand.append((x, z, nu))
assert hand[0] == (1.5, 0.5, 1.0) and hand[1] == (1.25, 1.25, 1.0)
assert hand[2] == (1.625, 1.625, 1.0) and hand[3] == (1.8125, 1.8125, 1.0)
assert abs(hand[-1][0] - 2) < 1e-9 and abs(hand[-1][2] - 1) < 1e-12
# the solution of the scalar problem by a grid
xg = np.linspace(-2, 6, 800001)
assert abs(xg[np.argmin(0.5 * (xg - 3) ** 2 + np.abs(xg))] - 2) < 1e-4

# --- lasso: 30 observations, 60 unknowns ----------------------------------
rng = np.random.default_rng(1313)
Nl, nl = 30, 60
Ml = rng.normal(size=(Nl, nl)) / np.sqrt(Nl)
xtrue = np.zeros(nl)
xtrue[rng.choice(nl, 5, replace=False)] = rng.normal(size=5) * 2
al = Ml @ xtrue + 0.05 * rng.normal(size=Nl)
lam = 0.1


def lasso_obj(x):
    return 0.5 * np.sum((Ml @ x - al) ** 2) + lam * np.sum(np.abs(x))


# reference by the accelerated proximal gradient method (another method)
Ll = np.linalg.norm(Ml, 2) ** 2
xr = np.zeros(nl)
w, tk = xr.copy(), 1.0
for _ in range(200000):
    new = soft(w - Ml.T @ (Ml @ w - al) / Ll, lam / Ll)
    tk1 = 0.5 * (1 + np.sqrt(1 + 4 * tk * tk))
    w = new + (tk - 1) / tk1 * (new - xr)
    if np.linalg.norm(new - xr) < 1e-15:
        xr = new
        break
    xr, tk = new, tk1
grad = Ml.T @ (Ml @ xr - al)
# optimality: -grad in lam * subdifferential of |.|_1
assert np.all(np.abs(grad) <= lam + 1e-9)
assert np.allclose(grad[xr != 0], -lam * np.sign(xr[xr != 0]), atol=1e-9)
p_lasso = lasso_obj(xr)
nu_s = -grad                       # multiplier of x - z = 0
macro("LassoValue", p_lasso, 4)
macro_text("LassoNonzero", str(int(np.sum(xr != 0))))


def admm_lasso(rho, iters, check=False):
    """ADMM for the lasso; returns the history of the run."""
    Hinv = np.linalg.inv(Ml.T @ Ml + rho * np.eye(nl))
    z, nu = np.zeros(nl), np.zeros(nl)
    V0 = np.sum((nu - nu_s) ** 2) / rho + rho * np.sum((z - xr) ** 2)
    V, total, hist = V0, 0.0, []
    best = np.inf
    for k in range(iters):
        x = Hinv @ (Ml.T @ al + rho * z - nu)
        znew = soft(x + nu / rho, lam / rho)
        r = x - znew
        nunew = nu + rho * r
        dz = -(znew - z)                       # B (z_{k+1} - z_k), B = -I
        Vnew = np.sum((nunew - nu_s) ** 2) / rho + rho * np.sum((znew - xr) ** 2)
        val = 0.5 * np.sum((Ml @ x - al) ** 2) + lam * np.sum(np.abs(znew))
        s = rho * dz                           # dual residual rho A^T B dz
        if check:
            # inequalities of the proof
            assert Vnew <= V - rho * np.sum((r - dz) ** 2) + 1e-9
            if k >= 1:
                assert r @ dz <= 1e-10
                assert Vnew <= V - rho * (r @ r + dz @ dz) + 1e-9
                total += r @ r + dz @ dz
                assert rho * total <= V0 + 1e-9
                best = min(best, r @ r + dz @ dz)
                assert best <= V0 / (rho * k) + 1e-12
            # the two bounds on the values
            assert val - p_lasso >= -np.linalg.norm(nu_s) * np.linalg.norm(r) - 1e-9
            up = (np.linalg.norm(nunew) * np.linalg.norm(r) + rho
                  * np.linalg.norm(dz) * (np.linalg.norm(r)
                                          + np.linalg.norm(znew - xr)))
            assert val - p_lasso <= up + 1e-9
            # stopping criterion with the true distance to the solution
            assert val - p_lasso <= (np.linalg.norm(nunew) * np.linalg.norm(r)
                                     + np.linalg.norm(s) * np.linalg.norm(x - xr)) + 1e-9
            # optimality conditions of the two steps
            assert np.linalg.norm(Ml.T @ (Ml @ x - al) + nunew - s) < 1e-9
            gz = nunew                         # must be in lam * subd |z|_1
            assert np.all(np.abs(gz) <= lam + 1e-9)
            assert np.allclose(gz[znew != 0], lam * np.sign(znew[znew != 0]), atol=1e-9)
        hist.append((k + 1, np.linalg.norm(r), np.linalg.norm(s),
                     r @ r + dz @ dz, abs(val - p_lasso),
                     lasso_obj(znew) - p_lasso, np.linalg.norm(x - xr)))
        z, nu, V = znew, nunew, Vnew
    return V0, hist, x, z, nu


rho_l = 1.0
V0l, hist, xa, za, nua = admm_lasso(rho_l, 3000, check=True)
assert np.linalg.norm(xa - xr) < 1e-7 and np.linalg.norm(nua - nu_s) < 1e-7
rows = []
best = np.inf
for (k, rn, sn, q2, gap, gapz, dx) in hist[:300]:
    if k >= 2:
        best = min(best, q2)
        rows.append((k - 1, best, V0l / (rho_l * (k - 1))))
write_dat("splitting-lasso-admm.dat", "k best bound", rows[:200], col=1)
macro("LassoVzero", V0l, 3)
for rho_try, tag in ((0.1, "Small"), (1.0, "Mid"), (10.0, "Large")):
    _, h, _, _, _ = admm_lasso(rho_try, 400, check=True)
    write_dat(f"splitting-lasso-rho-{tag.lower()}.dat", "k gapz",
              [(r[0], r[5]) for r in h[:150]], col=1)
    macro_text("LassoGap" + tag, sci(h[19][5]))
    macro_text("LassoRes" + tag, sci(h[19][1]))

# --- consensus by hand: f_i(x) = (x - t_i)^2 / 2, t = (1, 2, 6), rho = 1 ---
tc = np.array([1.0, 2.0, 6.0])
zc, uc = 0.0, np.zeros(3)                 # u = nu / rho
cons = []
for k in range(40):
    xc = (tc + (zc - uc)) / 2
    zc = float(np.mean(xc + uc))
    uc = uc + xc - zc
    cons.append((k + 1, *xc, zc, *uc))
assert np.allclose(cons[0][1:], [0.5, 1, 3, 1.5, -1, -0.5, 1.5])
assert np.allclose(cons[1][1:], [1.75, 2, 3, 2.25, -1.5, -0.75, 2.25])
assert abs(cons[-1][4] - 3) < 1e-9 and np.allclose(cons[-1][5:], [-2, -1, 3], atol=1e-8)
for row in cons:                           # after one step the u_i sum to 0
    assert abs(sum(row[5:])) < 1e-12
write_dat("splitting-consensus.dat", "k x1 x2 x3 z",
          [(0, np.nan, np.nan, np.nan, 0.0)] + [r[:5] for r in cons[:12]])
macro("ConsZThree", cons[2][4], 3)
macro("ConsZFour", cons[3][4], 4)

# --- a subproblem without minimizer: f(x) = |x| - x_2 on R^2 --------------
for w_ in (1.0, 0.3):
    vals = [np.hypot(w_, s_) - s_ for s_ in (1.0, 10.0, 100.0, 1e4)]
    assert all(v > 0 for v in vals) and vals[-1] < 1e-4
    assert all(vals[i] > vals[i + 1] for i in range(3))


# --- random tests of the ADMM theorem with general A, B -------------------
def test_admm(seed):
    r = np.random.default_rng(seed)
    n, d, q = 4, 3, 5
    A, B, c = r.normal(size=(q, n)), r.normal(size=(q, d)), r.normal(size=q)
    P, pd = r.normal(size=(2, n)), r.normal(size=2)        # f = |Px - pd|^2/2
    lamz = float(r.uniform(0.1, 1.0))                      # h = lamz |z|_1
    c = A @ r.normal(size=n) + B @ r.normal(size=d)        # feasible
    rho = float(r.uniform(0.3, 3.0))
    HA = np.linalg.inv(P.T @ P + rho * A.T @ A)
    LB = rho * np.linalg.norm(B, 2) ** 2

    def zstep(x, nu, z):
        # minimize lamz|z|_1 + <nu, Bz> + rho/2 |Ax + Bz - c|^2 (prox-gradient)
        w, tk, zz = z.copy(), 1.0, z.copy()
        for _ in range(4000):
            g = B.T @ (nu + rho * (A @ x + B @ w - c))
            new = soft(w - g / LB, lamz / LB)
            tk1 = 0.5 * (1 + np.sqrt(1 + 4 * tk * tk))
            w = new + (tk - 1) / tk1 * (new - zz)
            if np.linalg.norm(new - zz) < 1e-14:
                zz = new
                break
            zz, tk = new, tk1
        return zz

    def run(iters, z, nu, ref=None):
        V = None
        if ref is not None:
            xs, zs, nus, ps = ref
            V = np.sum((nu - nus) ** 2) / rho + rho * np.sum((B @ (z - zs)) ** 2)
            V0, tot = V, 0.0
        for k in range(iters):
            x = HA @ (P.T @ pd - A.T @ nu - rho * A.T @ (B @ z - c))
            zn = zstep(x, nu, z)
            rr = A @ x + B @ zn - c
            nun = nu + rho * rr
            if ref is not None:
                dz = B @ (zn - z)
                Vn = np.sum((nun - nus) ** 2) / rho + rho * np.sum((B @ (zn - zs)) ** 2)
                assert Vn <= V - rho * np.sum((rr - dz) ** 2) + 1e-6
                if k >= 1:
                    assert Vn <= V - rho * (rr @ rr + dz @ dz) + 1e-6
                    tot += rr @ rr + dz @ dz
                    assert rho * tot <= V0 + 1e-6
                val = 0.5 * np.sum((P @ x - pd) ** 2) + lamz * np.sum(np.abs(zn))
                assert val - ps >= -np.linalg.norm(nus) * np.linalg.norm(rr) - 1e-6
                assert val - ps <= (np.linalg.norm(nun) * np.linalg.norm(rr) + rho * np.linalg.norm(dz) * (np.linalg.norm(rr) + np.linalg.norm(B @ (zn - zs)))) + 1e-6
                V = Vn
            z, nu = zn, nun
        return x, z, nu

    xs, zs, nus = run(6000, np.zeros(d), np.zeros(q))
    if np.linalg.norm(A @ xs + B @ zs - c) > 1e-8:
        return
    ps = 0.5 * np.sum((P @ xs - pd) ** 2) + lamz * np.sum(np.abs(zs))
    run(60, r.normal(size=d), r.normal(size=q), ref=(xs, zs, nus, ps))


for s in range(12):
    test_admm(s)

# --- three blocks: the example of Chen, He, Ye and Yuan -------------------
A3 = [[Fraction(1), Fraction(1), Fraction(1)],
      [Fraction(1), Fraction(1), Fraction(2)],
      [Fraction(1), Fraction(2), Fraction(2)]]
cols = [[A3[i][j] for i in range(3)] for j in range(3)]


def dot(u, v):
    return sum(a * b for a, b in zip(u, v))


def three_step(state):
    """One sweep of the three-block iteration on (x2, x3, u), u = nu/rho."""
    x2, x3, u = state[0], state[1], list(state[2:])
    rest = [cols[1][i] * x2 + cols[2][i] * x3 + u[i] for i in range(3)]
    x1 = -dot(cols[0], rest) / dot(cols[0], cols[0])
    rest = [cols[0][i] * x1 + cols[2][i] * x3 + u[i] for i in range(3)]
    x2 = -dot(cols[1], rest) / dot(cols[1], cols[1])
    rest = [cols[0][i] * x1 + cols[1][i] * x2 + u[i] for i in range(3)]
    x3 = -dot(cols[2], rest) / dot(cols[2], cols[2])
    u = [u[i] + cols[0][i] * x1 + cols[1][i] * x2 + cols[2][i] * x3 for i in range(3)]
    return [x2, x3] + u, x1


Tcols = []
for j in range(5):
    e = [Fraction(int(i == j)) for i in range(5)]
    Tcols.append(three_step(e)[0])
T3 = [[Tcols[j][i] for j in range(5)] for i in range(5)]      # exact matrix


def matmul(X, Y):
    return [[sum(X[i][k] * Y[k][j] for k in range(5)) for j in range(5)]
            for i in range(5)]


T3f = np.array([[float(v) for v in row] for row in T3])
eig3 = np.linalg.eigvals(T3f)
rad3 = float(np.max(np.abs(eig3)))
assert 1.02 < rad3 < 1.03
macro("ThreeRadius", rad3, 4)
# exact certificate: |trace(T^K)| > 5 for some K forces an eigenvalue of
# modulus > 1 (the trace of T^K is the sum of the K-th powers of the five
# eigenvalues)
Pw = [row[:] for row in T3]
certK = None
for K in range(2, 400):
    Pw = matmul(Pw, T3)
    tr = sum(Pw[i][i] for i in range(5))
    if abs(tr) > 5:
        certK, certTr = K, tr
        break
assert certK is not None
macro_text("ThreeCertK", str(certK))
macro("ThreeCertTrace", float(certTr), 2)
# the run of the figure: x = (0, 1, 1), nu = 0, rho = 1
state = [Fraction(1), Fraction(1), Fraction(0), Fraction(0), Fraction(0)]
rows3 = []
for k in range(1, 401):
    state, x1v = three_step(state)
    resid = [cols[0][i] * x1v + cols[1][i] * state[0] + cols[2][i] * state[1]
             for i in range(3)]
    rn = float(sum(v * v for v in resid)) ** 0.5
    if k % 4 == 0:
        rows3.append((k, rn))
    state = [Fraction(float(v)) for v in state] if k % 25 == 0 else state
write_dat("splitting-three.dat", "k r", rows3)
macro_text("ThreeResLast", sci(rows3[-1][1]))
# the two-block version of the same problem (blocks x1 and (x2, x3)) converges
Acol1 = np.array([[1.0], [1.0], [1.0]])
Brest = np.array([[1.0, 1.0], [1.0, 2.0], [2.0, 2.0]])
zz, uu = np.array([1.0, 1.0]), np.zeros(3)
rows2 = []
for k in range(1, 401):
    x1v = np.linalg.lstsq(Acol1, -(Brest @ zz + uu), rcond=None)[0]
    zz = np.linalg.lstsq(Brest, -(Acol1 @ x1v + uu), rcond=None)[0]
    res = Acol1 @ x1v + Brest @ zz
    uu = uu + res
    if k % 4 == 0:
        rows2.append((k, np.linalg.norm(res)))
assert rows2[-1][1] < 1e-5
write_dat("splitting-three-two.dat", "k r", rows2)

# =====================================================================
# 4. The primal-dual method
# =====================================================================
# --- the bilinear game K(x, y) = x y --------------------------------------
x, y = 1.0, 0.0
cyc = [(x, y)]
for _ in range(6):                       # without extrapolation, tau = sigma = 1
    y = y + x
    x = x - y
    cyc.append((x, y))
assert cyc == [(1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1), (1, 0)]
x, y, xb = 1.0, 0.0, 1.0
pd_ = [(x, y)]
for _ in range(3):                       # with extrapolation
    y = y + xb
    xn = x - y
    xb, x = 2 * xn - x, xn
    pd_.append((x, y))
assert pd_ == [(1, 0), (0, 1), (0, 0), (0, 0)]
# tau = sigma = 1/2 for the figure
tau = sig = 0.5
x, y = 1.0, 0.0
ah = [(x, y)]
for _ in range(40):
    y = y + sig * x
    x = x - tau * y
    ah.append((x, y))
# the quantity x^2 + x y / 2 + y^2 is kept by the iteration without
# extrapolation for tau = sigma = 1/2: the points stay on an ellipse
for (u, v) in ah:
    assert abs(u * u + 0.5 * u * v + v * v - 1.0) < 1e-12
write_dat("splitting-ah.dat", "x y", ah[:27])
x, y, xb = 1.0, 0.0, 1.0
cp = [(x, y)]
for _ in range(40):
    y = y + sig * xb
    xn = x - tau * y
    xb, x = 2 * xn - x, xn
    cp.append((x, y))
assert np.hypot(*cp[-1]) < 1e-2
assert cp[1] == (0.75, 0.5) and cp[2] == (0.375, 0.75)
write_dat("splitting-cp-game.dat", "x y", cp[:27])
macro_text("GameCpLast", sci(float(np.hypot(*cp[26]))))

# --- total-variation denoising in dimension 1 -----------------------------
# The seed and lambda are chosen so that the solution has exactly the three
# jumps of the signal without noise (this is asserted below).  For most
# draws of the noise a few small jumps remain next to the true ones.
rng = np.random.default_rng(109)
nt = 100
clean = np.concatenate([np.full(25, 1.0), np.full(30, 3.0), np.full(20, 2.0),
                        np.full(25, 0.5)])
at = clean + 0.4 * rng.normal(size=nt)
lam_t = 4.0
Dt = np.zeros((nt - 1, nt))
for i in range(nt - 1):
    Dt[i, i], Dt[i, i + 1] = -1.0, 1.0
normD2 = np.linalg.norm(Dt, 2) ** 2
assert normD2 < 4.0
macro("TvNormSq", normD2, 4)


def tv_obj(x, lam=lam_t):
    return 0.5 * np.sum((x - at) ** 2) + lam * np.sum(np.abs(Dt @ x))


def tv_reference(lam):
    """Accelerated projected gradient on the dual problem

        maximize |a|^2/2 - |a - D^T y|^2/2  over |y|_inf <= lam ,

    with the step 1/4 <= 1/|D|^2; returns x = a - D^T y and y, after
    checking that the primal and dual values agree to 1e-8.
    """
    yv = np.zeros(nt - 1)
    w, tk = yv.copy(), 1.0
    for _ in range(400000):
        new = np.clip(w + Dt @ (at - Dt.T @ w) / 4.0, -lam, lam)
        tk1 = 0.5 * (1 + np.sqrt(1 + 4 * tk * tk))
        w = new + (tk - 1) / tk1 * (new - yv)
        if np.linalg.norm(new - yv) < 1e-15:
            yv = new
            break
        yv, tk = new, tk1
    xv = at - Dt.T @ yv
    dual = 0.5 * at @ at - 0.5 * np.sum((at - Dt.T @ yv) ** 2)
    assert abs(tv_obj(xv, lam) - dual) < 1e-8     # zero gap certifies both
    return xv, yv


def tv_jumps(xv):
    """Indices i (from 1) with [x]_{i+1} != [x]_i; the differences are
    either below 1e-9 or above 1e-3, so the count does not depend on the
    machine."""
    dv = np.abs(Dt @ xv)
    assert np.all((dv < 1e-9) | (dv > 1e-3))
    return [int(i) + 1 for i in np.nonzero(dv > 1e-3)[0]]


xt, yr = tv_reference(lam_t)
p_tv = tv_obj(xt)
# the solution jumps exactly where the signal without noise does
assert tv_jumps(xt) == [25, 55, 75]
assert [int(i) + 1 for i in np.nonzero(np.abs(Dt @ clean) > 0)[0]] == [25, 55, 75]
macro("TvValue", p_tv, 3)
macro_text("TvJumps", str(len(tv_jumps(xt))))
macro("TvNoisyValue", tv_obj(at), 3)
# the four levels of the solution (the levels without noise are 1, 3, 2, 0.5)
for name, idx in (("A", 0), ("B", 30), ("C", 60), ("D", 90)):
    macro("TvLevel" + name, xt[idx], 4)
# each level is the mean of the noisy samples of its piece, moved by
# (y_before - y_after) / length, where y = +lam at a jump up, -lam at a
# jump down and 0 at the two ends
assert abs(yr[24] - lam_t) < 1e-9 and abs(yr[54] + lam_t) < 1e-9 and abs(yr[74] + lam_t) < 1e-9
pieces = ((0, 25, 0.0, lam_t), (25, 55, lam_t, -lam_t), (55, 75, -lam_t, -lam_t),
          (75, 100, -lam_t, 0.0))
for name, (lo, hi, ybefore, yafter) in zip("ABCD", pieces):
    mean = float(np.mean(at[lo:hi]))
    assert np.max(np.abs(xt[lo:hi] - xt[lo])) < 1e-9
    assert abs(xt[lo] - (mean - (ybefore - yafter) / (hi - lo))) < 1e-9
    macro("TvMean" + name, mean, 4)
# a smaller lambda keeps more of the noise
lam_small = 0.5
xt_small, _ = tv_reference(lam_small)
assert len(tv_jumps(xt_small)) > 3 * len(tv_jumps(xt))
macro_text("TvJumpsSmall", str(len(tv_jumps(xt_small))))
write_dat("splitting-tv-signal.dat", "i a x clean",
          [(i + 1, at[i], xt[i], clean[i]) for i in range(nt)])

# primal-dual method, tau = sigma = 1/2 (tau sigma |D|^2 < 1)
tau = sig = 0.5
assert tau * sig * normD2 <= 1.0


def Ksaddle(x, y):
    return (Dt @ x) @ y + 0.5 * np.sum((x - at) ** 2)


x, y = np.zeros(nt), np.zeros(nt - 1)
xbar = x.copy()
x0, y0 = x.copy(), y.copy()
sx, sy = np.zeros(nt), np.zeros(nt - 1)
tests = [(rng.normal(size=nt) * 3, rng.uniform(-lam_t, lam_t, nt - 1))
         for _ in range(20)] + [(xt, yr), (xt, lam_t * np.sign(rng.normal(size=nt - 1)))]
Dy2 = (nt - 1) * lam_t ** 2                     # sup |y - 0|^2 on the box
rows = []
for k in range(1, 3001):
    y = np.clip(y + sig * (Dt @ xbar), -lam_t, lam_t)
    xn = (x - tau * (Dt.T @ y) + tau * at) / (1 + tau)
    xbar, x = 2 * xn - x, xn
    sx += x
    sy += y
    X, Y = sx / k, sy / k
    if k <= 300 or k % 100 == 0:
        for (xx, yy) in tests:
            lhs = Ksaddle(X, yy) - Ksaddle(xx, Y)
            rhs = (np.sum((xx - x0) ** 2) / (2 * tau) + np.sum((yy - y0) ** 2) / (2 * sig)) / k
            assert lhs <= rhs + 1e-9
        gap = tv_obj(X) - p_tv
        bound = (np.sum((xt - x0) ** 2) / (2 * tau) + Dy2 / (2 * sig)) / k
        assert -1e-9 <= gap <= bound + 1e-9
        if k <= 300:
            rows.append((k, gap, bound, tv_obj(x) - p_tv))
assert np.linalg.norm(x - xt) < 1e-6 and np.linalg.norm(y - yr) < 1e-5
write_dat("splitting-tv-pd.dat", "k erg bound last", rows)
# from the iteration 35 to the iteration 300, the last iterate has a smaller
# error than the average
assert all(row[3] < row[1] for row in rows if row[0] >= 35)
macro("TvErgEnd", rows[-1][1], 2)
macro("TvLastEnd", rows[-1][3], 2)
macro("TvBoundConst", np.sum((xt - x0) ** 2) / (2 * tau) + Dy2 / (2 * sig), 1)
macro("TvDistSq", np.sum((xt - x0) ** 2), 1)

# ADMM on the same problem (z = D x), rho = 1: a third computation
rho = 1.0
Hinv = np.linalg.inv(np.eye(nt) + rho * Dt.T @ Dt)
z, nu = np.zeros(nt - 1), np.zeros(nt - 1)
rows = []
for k in range(1, 3001):
    x = Hinv @ (at + Dt.T @ (rho * z - nu))
    z = soft(Dt @ x + nu / rho, lam_t / rho)
    nu = nu + rho * (Dt @ x - z)
    if k <= 300:
        assert tv_obj(x) >= p_tv            # every x is feasible
        rows.append((k, tv_obj(x) - p_tv))
assert np.linalg.norm(x - xt) < 1e-7
write_dat("splitting-tv-admm.dat", "k gap", rows)


# --- random tests of the primal-dual theorems -----------------------------
def test_primal_dual(seed, equal):
    r = np.random.default_rng(seed)
    n, mrow = 5, 4
    M = r.normal(size=(mrow, n))
    a = r.normal(size=n)
    lamh = float(r.uniform(0.2, 2.0))
    nM = np.linalg.norm(M, 2)
    tau = float(r.uniform(0.2, 2.0))
    sig = (1.0 if equal else 0.9) / (tau * nM * nM)
    # f = lam1 |x|_1 + |x - a|^2/2 (prox known), h = lamh |.|_1
    lam1 = float(r.uniform(0.0, 0.5))

    def K(x, y):
        return (M @ x) @ y + lam1 * np.sum(np.abs(x)) + 0.5 * np.sum((x - a) ** 2)

    x, y = r.normal(size=n), np.clip(r.normal(size=mrow), -lamh, lamh)
    x0, y0, xbar = x.copy(), y.copy(), x.copy()
    sx, sy = np.zeros(n), np.zeros(mrow)
    pts = [(r.normal(size=n) * 2, r.uniform(-lamh, lamh, mrow)) for _ in range(10)]
    xprev = x.copy()
    hist = []
    for k in range(1, 4001):
        y = np.clip(y + sig * (M @ xbar), -lamh, lamh)
        xn = soft((x - tau * (M.T @ y) + tau * a) / (1 + tau), tau * lam1 / (1 + tau))
        xbar, xprev, x = 2 * xn - x, x, xn
        sx += x
        sy += y
        if k <= 200:
            for (xx, yy) in pts:
                lhs = K(sx / k, yy) - K(xx, sy / k)
                rhs = (np.sum((xx - x0) ** 2) / (2 * tau) + np.sum((yy - y0) ** 2) / (2 * sig)) / k
                assert lhs <= rhs + 1e-9
        hist.append((x.copy(), y.copy()))
    # the limit is a saddle point: -M^T y in subd f(x), M x in subd h*(y)
    g = -M.T @ y - (x - a)
    assert np.all(np.abs(g) <= lam1 + 1e-6)
    assert np.allclose(g[np.abs(x) > 1e-9], lam1 * np.sign(x[np.abs(x) > 1e-9]), atol=1e-6)
    Mx = M @ x
    for i in range(mrow):
        if abs(y[i]) < lamh - 1e-7:
            assert abs(Mx[i]) < 1e-6
        else:
            assert Mx[i] * np.sign(y[i]) >= -1e-6
    if not equal:
        # the Lyapunov quantity of the convergence proof is non-increasing
        th = np.sqrt(tau * sig) * nM
        xs_, ys_ = x, y
        prev = None
        xo = x0
        for j, (xj, yj) in enumerate(hist[:300]):
            dx = xj - xo
            val = (np.sum((xs_ - xj) ** 2) / (2 * tau) + np.sum((ys_ - yj) ** 2) / (2 * sig)
                   - (M @ dx) @ (ys_ - yj) + th * np.sum(dx ** 2) / (2 * tau))
            if prev is not None:
                assert val <= prev + 1e-7
            prev, xo = val, xj


for s in range(25):
    test_primal_dual(s, equal=False)
    test_primal_dual(100 + s, equal=True)

# --- the small examples placed after the statements -------------------------
# dual function of [x]_1^2 + [x]_2^2/2 subject to [x]_1 + 2[x]_2 = 3
g1, g2 = np.meshgrid(np.linspace(-3, 3, 1201), np.linspace(-4, 4, 1601))
for nu_ in (-1.0, -0.6, 0.0, 0.5):
    lagv = g1**2 + 0.5 * g2**2 + nu_ * (g1 + 2 * g2 - 3)
    assert abs(lagv.min() - (-2.25 * nu_**2 - 3 * nu_)) < 1e-4
xq = lambda v: np.array([-v / 2, -2 * v])
nu_ = 0.0
for want in (-0.6, -0.66):
    nu_ = nu_ + (xq(nu_) @ [1, 2] - 3) / 5
    assert abs(nu_ - want) < 1e-12
assert np.allclose(xq(-0.6), [0.3, 1.2]) and np.allclose(xq(-0.66), [0.33, 1.32])
xs_ = xq(-2 / 3)
assert abs(xs_ @ [1, 2] - 3) < 1e-12 and abs(xs_[0]**2 + 0.5 * xs_[1]**2 - 1) < 1e-12
phi1 = -2.25 * 0.36 + 1.8
assert abs(phi1 - 0.99) < 1e-12 and 1 - phi1 <= 5 * (4 / 9) / 2
d2 = np.sum((xq(-0.6) - xs_) ** 2)
assert abs(d2 - 17 / 900) < 1e-12 and d2 <= 2 * (1 - phi1) + 1e-12
assert abs(np.sqrt(0.25 + 4) - 2.062) < 5e-4 and abs(np.sqrt(5) - 2.236) < 5e-4
# ADMM with two real variables: (x-3)^2/2 + (z+1)^2/2, x = z, rho = 1
zz_, nn_ = Fraction(-1), Fraction(0)
Vq = [(nn_ - 2) ** 2 + (zz_ - 1) ** 2]
for k in range(1, 8):
    xx_ = (3 + zz_ - nn_) / 2
    zn_ = (-1 + nn_ + xx_) / 2
    nn_ = nn_ + xx_ - zn_
    assert xx_ == 1 and zn_ == 1 - Fraction(1, 2 ** (k - 1))
    assert nn_ == 2 - Fraction(1, 2 ** (k - 1))
    Vq.append((nn_ - 2) ** 2 + (zn_ - 1) ** 2)
    if k == 2:
        F2 = Fraction(1, 2) * (xx_ - 3) ** 2 + Fraction(1, 2) * (zn_ + 1) ** 2
        assert F2 == Fraction(25, 8)
    zz_ = zn_
assert Vq[:3] == [8, 2, Fraction(1, 2)]
# the soft-thresholding example of the lemma on one step: S_1(2) = 1
xg = np.linspace(-4, 6, 1000001)
assert abs(xg[np.argmin(np.abs(xg) + xg + 0.5 * (xg - 3) ** 2)] - 1) < 1e-4
# scalar primal-dual example: f = (x-3)^2/2, h = |.|, tau = sigma = 1/2
Phi_ = lambda u, v: Fraction(1, 2) * (u - 3) ** 2 + u * v
xk, yk, xb_ = Fraction(0), Fraction(0), Fraction(0)
hist_ = []
for k in range(1, 6):
    yn_ = max(min(yk + Fraction(1, 2) * xb_, 1), -1)
    xn_ = Fraction(2, 3) * (xk - Fraction(1, 2) * yn_ + Fraction(3, 2))
    xb_, xk, yk = 2 * xn_ - xk, xn_, yn_
    hist_.append((xk, yk))
assert hist_[:3] == [(1, 0), (Fraction(4, 3), 1), (Fraction(14, 9), 1)]
assert Phi_(1, 1) - Phi_(2, 0) == Fraction(5, 2)
X2, Y2 = Fraction(7, 6), Fraction(1, 2)
assert Phi_(X2, 1) - Phi_(2, Y2) == Fraction(97, 72)
assert Fraction(1, 2) * (X2 - 3) ** 2 + X2 - Fraction(5, 2) == Fraction(25, 72)
# the scalar lasso from z_0 = 2, nu_0 = 3: the second inequality of the ADMM
# theorem fails at k = 0, the first one holds
z0_, nu0_ = Fraction(2), Fraction(3)
x1_ = (3 + z0_ - nu0_) / 2
v1_ = x1_ + nu0_
z1_ = v1_ - 1 if v1_ > 1 else (v1_ + 1 if v1_ < -1 else Fraction(0))
nu1_ = nu0_ + x1_ - z1_
assert (x1_, z1_, nu1_) == (1, 3, 1)
V0_ = (nu0_ - 1) ** 2 + (z0_ - 2) ** 2
V1_ = (nu1_ - 1) ** 2 + (z1_ - 2) ** 2
assert (V0_, V1_) == (4, 1)
assert V1_ <= V0_ - (x1_ - z0_) ** 2 == 3
assert V0_ - (x1_ - z1_) ** 2 - (z1_ - z0_) ** 2 == -1 < V1_
assert (x1_ - z1_) * (-(z1_ - z0_)) == 2          # <r_1, B(z_1 - z_0)> > 0
# the bilinear game with the steps tau = sigma = 2 (tau sigma |M|^2 = 4)
xk, yk, xb_ = Fraction(1), Fraction(0), Fraction(1)
big_ = []
for k in range(3):
    yk = yk + 2 * xb_
    xn_ = xk - 2 * yk
    xb_, xk = 2 * xn_ - xk, xn_
    big_.append((xk, yk))
assert big_ == [(-3, 2), (21, -12), (-135, 78)]

# --- the exercises ----------------------------------------------------------
# a dual function without maximizer: f = x^2/2 - sqrt(x), constraint x = 0
xg = np.linspace(0, 20, 4_000_001)
for nu_ in (0.3, 0.6, 1.0, 1.875, 3.0, 10.0):
    val = np.min(0.5 * xg**2 - np.sqrt(xg) + nu_ * xg)
    assert -1 / (4 * nu_) - 1e-9 <= val <= -1 / (4 * nu_) + 1 / (32 * nu_**4) + 1e-9
    assert val < 0
for nu_ in (-2.0, 0.0):
    assert np.min(0.5 * xg**2 - np.sqrt(xg) + nu_ * xg) < 0
# the method of multipliers for |x|, x = 1, with rho = 2
xg = np.linspace(-3, 3, 600001)
nu_, seq = 0.0, []
for _ in range(2):
    x_ = xg[np.argmin(np.abs(xg) + nu_ * (xg - 1) + (xg - 1) ** 2)]
    nu_ = nu_ + 2 * (x_ - 1)
    seq.append((round(float(x_), 4), round(float(nu_), 4)))
assert seq == [(0.5, -1.0), (1.0, -1.0)]
# two sets: C = {[x]_2 = 0}, D = {[x]_1 + [x]_2 = 2}
PC = lambda v: np.array([v[0], 0.0])
PD = lambda v: v + (2 - v.sum()) / 2 * np.ones(2)
z_, u_ = np.array([0.0, 2.0]), np.zeros(2)
tab = []
for k in range(60):
    x_ = PC(z_ - u_)
    zn_ = PD(x_ + u_)
    u_ = u_ + x_ - zn_
    tab.append((x_, zn_, u_.copy(), x_ - zn_, -(zn_ - z_)))
    z_ = zn_
want = [((0, 0), (1, 1), (-1, -1), (-1, -1), (-1, 1)),
        ((2, 0), (2, 0), (-1, -1), (0, 0), (-1, 1)),
        ((3, 0), (2.5, -0.5), (-0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)),
        ((3, 0), (2.5, -0.5), (0, 0), (0.5, 0.5), (0, 0))]
for got, exp in zip(tab, want):
    for a_, b_ in zip(got, exp):
        assert np.allclose(a_, b_)
assert np.allclose(tab[-1][0], [2, 0], atol=1e-6) and np.allclose(tab[-1][2], 0, atol=1e-6)
# the bilinear game: the invariant, and three iterations with extrapolation
for s_ in (0.3, 0.5, 1.0, 1.7):
    x_, y_ = 0.7, -1.3
    q0 = x_ * x_ + s_ * x_ * y_ + y_ * y_
    for _ in range(50):
        y_ = y_ + s_ * x_
        x_ = x_ - s_ * y_
    assert abs(x_ * x_ + s_ * x_ * y_ + y_ * y_ - q0) < 1e-9
for (al, be) in ((1.0, 0.0), (0.4, -2.0), (-3.0, 1.5)):
    x_, y_, xb2 = al, be, al
    for _ in range(3):
        y_ = y_ + xb2
        xn_ = x_ - y_
        xb2, x_ = 2 * xn_ - x_, xn_
    assert abs(x_) < 1e-12 and abs(y_) < 1e-12 and abs(xb2) < 1e-12
# total variation with two samples: a = (0, 4), lambda = 1
x_, y_, xb2 = np.zeros(2), 0.0, np.zeros(2)
a2 = np.array([0.0, 4.0])
out2 = []
for k in range(40):
    y_ = min(max(y_ + 0.5 * (xb2[1] - xb2[0]), -1.0), 1.0)
    xn_ = (x_ + 0.5 * np.array([y_, -y_]) + 0.5 * a2) / 1.5
    xb2, x_ = 2 * xn_ - x_, xn_
    out2.append((y_, x_.copy()))
assert out2[0][0] == 0 and np.allclose(out2[0][1], [0, 4 / 3])
assert out2[1][0] == 1 and np.allclose(out2[1][1], [1 / 3, 17 / 9])
assert all(o[0] == 1 for o in out2[1:])
for k in range(1, 20):
    assert np.allclose(out2[k + 1][1] - [1, 3], (out2[k][1] - [1, 3]) * 2 / 3)
gx, gy = np.meshgrid(np.linspace(-1, 5, 1201), np.linspace(-1, 5, 1201))
cost2 = 0.5 * (gx**2 + (gy - 4) ** 2) + np.abs(gy - gx)
assert abs(cost2.min() - 3) < 1e-9

with open(os.path.join(FIG, "splitting-data.tex"), "w") as out:
    out.write("% generated by tools/splitting_data.py -- do not edit\n")
    out.write("\n".join(macros) + "\n")
print("\n".join(macros))
