#!/usr/bin/env python3
"""Numbers and figure data of Chapter 15 (Sparse and Margin Models).

Writes book/figures/models-data.tex (macros for the decimal numbers
quoted in the text) and book/figures/models-*.dat (curves and point
sets), after checking every worked example of the chapter and of its
exercises, and after testing each proved statement on random problems.
The algorithms that are run are those of Chapters 9, 11 and 13 (gradient
method, FISTA, ADMM); every reference solution is certified by its
optimality conditions, which do not depend on the method that produced
it.  NumPy only; the only random numbers come from seeded generators.
"""
import itertools
import math
import os
from fractions import Fraction

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "..", "book", "figures")
macros = []


def macro(name, value, digits=3):
    """Record \\models<name> as a number rounded to `digits` decimals."""
    text = f"{value:.{digits}f}"
    if float(text) == 0.0:          # no "-0.000"
        text = f"{0.0:.{digits}f}"
    macros.append(f"\\newcommand{{\\models{name}}}{{{text}}}")


def macro_text(name, text):
    macros.append(f"\\newcommand{{\\models{name}}}{{{text}}}")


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


def close(u, v, tol=1e-9):
    return np.allclose(u, v, rtol=0.0, atol=tol)


# =====================================================================
#  1. The lasso
# =====================================================================
def soft(v, kappa):
    """Soft-thresholding, coordinate by coordinate."""
    return np.sign(v) * np.maximum(np.abs(v) - kappa, 0.0)


def lasso_value(A, b, lam, x):
    return 0.5 * np.sum((A @ x - b) ** 2) + lam * np.sum(np.abs(x))


def dual_value(b, y):
    return b @ y - 0.5 * y @ y


def dual_point(A, b, lam, x):
    """The dual feasible point of Theorem models:thm:screening(iv)."""
    r = b - A @ x
    t = np.max(np.abs(A.T @ r))
    theta = 1.0 if t <= lam else lam / t
    return theta * r


def kkt_lasso(A, b, lam, x, tol=1e-9):
    """Optimality conditions of Theorem models:thm:lasso-optimality."""
    c = A.T @ (b - A @ x)
    for j in range(len(x)):
        if x[j] != 0.0:
            if abs(c[j] - lam * np.sign(x[j])) > tol:
                return False
        elif abs(c[j]) > lam + tol:
            return False
    return True


def fista(A, b, lam, iters, x0=None, record=None):
    """FISTA (Definition proximal:def:fista) for the lasso."""
    L = np.linalg.eigvalsh(A.T @ A)[-1]
    x_old = np.zeros(A.shape[1]) if x0 is None else x0.copy()
    y, t = x_old.copy(), 1.0
    for k in range(1, iters + 1):
        x = soft(y - A.T @ (A @ y - b) / L, lam / L)
        t_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        y = x + (t - 1.0) / t_new * (x - x_old)
        x_old, t = x, t_new
        if record is not None:
            record(k, x)
    return x_old


def polish(A, b, lam, x):
    """Exact solution on the support and signs of an approximate one."""
    E = np.flatnonzero(x)
    out = np.zeros_like(x)
    if len(E):
        s = np.sign(x[E])
        out[E] = np.linalg.solve(A[:, E].T @ A[:, E],
                                 A[:, E].T @ b - lam * s)
    return out


def lasso_solve(A, b, lam, iters=20000):
    """A solution certified by the optimality conditions."""
    x = polish(A, b, lam, fista(A, b, lam, iters))
    assert kkt_lasso(A, b, lam, x), "lasso reference not certified"
    return x


def admm_lasso(A, b, lam, rho, iters):
    """ADMM of Example splitting:ex:lasso; returns the points z_k."""
    n = A.shape[1]
    Minv = np.linalg.inv(A.T @ A + rho * np.eye(n))
    z, nu, Atb = np.zeros(n), np.zeros(n), A.T @ b
    for _ in range(iters):
        x = Minv @ (Atb + rho * z - nu)
        z = soft(x + nu / rho, lam / rho)
        nu = nu + rho * (x - z)
    return z


def enumerate_lasso(A, b, lam):
    """All solutions with linearly independent active columns (small n)."""
    n = A.shape[1]
    sols = []
    for size in range(n + 1):
        for E in itertools.combinations(range(n), size):
            E = list(E)
            for s in itertools.product([-1.0, 1.0], repeat=size):
                x = np.zeros(n)
                if size:
                    G = A[:, E].T @ A[:, E]
                    if abs(np.linalg.det(G)) < 1e-12:
                        continue
                    x[E] = np.linalg.solve(G, A[:, E].T @ b
                                           - lam * np.array(s))
                    if np.any(np.array(s) * x[E] <= 1e-12):
                        continue
                if kkt_lasso(A, b, lam, x):
                    sols.append(x)
    return sols


# ---- the running example: two observations, two features -------------
A2 = np.array([[1.0, 1.0], [0.0, 1.0]])
b2 = np.array([2.0, 1.0])
assert close(np.linalg.solve(A2, b2), [1.0, 1.0])         # least squares
assert close(A2.T @ b2, [2.0, 3.0])                       # lambda_max = 3
for lam, sol in [(0.5, [0.5, 1.0]), (1.0, [0.0, 1.0]), (2.0, [0.0, 0.5]),
                 (2.5, [0.0, 0.25]), (3.0, [0.0, 0.0]), (4.0, [0.0, 0.0])]:
    S = enumerate_lasso(A2, b2, lam)
    assert len(S) == 1 and close(S[0], sol), (lam, S)
    assert close(lasso_solve(A2, b2, lam), sol, 1e-8)
# lambda = 2: residual, dual value, equal values
x2 = np.array([0.0, 0.5])
y2 = b2 - A2 @ x2
assert close(y2, [1.5, 0.5]) and close(A2.T @ y2, [1.5, 2.0])
assert close(lasso_value(A2, b2, 2.0, x2), 2.25)
assert close(dual_value(b2, y2), 2.25)
# the path of Example models:ex:path-two on a grid of values of lambda
for lam in np.linspace(0.01, 4.0, 400):
    if lam <= 1.0:
        sol = [1.0 - lam, 1.0]
    elif lam <= 3.0:
        sol = [0.0, (3.0 - lam) / 2.0]
    else:
        sol = [0.0, 0.0]
    assert kkt_lasso(A2, b2, lam, np.array(sol))
# screening by hand (Example models:ex:screening-hand), lambda = 2
lam = 2.0
x = np.zeros(2)
y = dual_point(A2, b2, lam, x)
assert close(y, [4.0 / 3.0, 2.0 / 3.0])
gap = lasso_value(A2, b2, lam, x) - dual_value(b2, y)
assert close(gap, 5.0 / 18.0)
assert abs(A2[:, 0] @ y) + np.sqrt(2 * gap) > lam            # no decision
macro("ScreenZeroRadius", np.sqrt(2 * gap), 4)
macro("ScreenZeroTest", abs(A2[:, 0] @ y) + np.sqrt(2 * gap), 4)
x = np.array([0.0, 0.4])
y = dual_point(A2, b2, lam, x)
assert close(y, [16.0 / 11.0, 6.0 / 11.0])
gap = lasso_value(A2, b2, lam, x) - dual_value(b2, y)
assert close(gap, 73.0 / 6050.0)
assert abs(A2[:, 0] @ y) + np.sqrt(2 * gap) < lam            # eliminated
assert close(A2[:, 1] @ y, 2.0)
assert np.linalg.norm(y - y2) <= np.sqrt(2 * gap)
macro("ScreenGap", gap, 5)
macro("ScreenRadius", np.sqrt(2 * gap), 4)
macro("ScreenTest", abs(A2[:, 0] @ y) + np.sqrt(2 * gap), 4)
macro("ScreenTestTwo",
      abs(A2[:, 1] @ y) + np.sqrt(2.0) * np.sqrt(2 * gap), 4)
macro("ScreenDist", np.linalg.norm(y - y2), 4)
# the pitfall "Two rules that are not safe": b = (0, 3), lambda = 1/2
bp = np.array([0.0, 3.0])
S = enumerate_lasso(A2, bp, 0.5)
assert len(S) == 1 and close(S[0], [-1.5, 2.0])
assert close(A2.T @ bp, [0.0, 3.0])
yp = dual_point(A2, bp, 0.5, np.zeros(2))
assert close(yp, [0.0, 0.5])
gap_p = lasso_value(A2, bp, 0.5, np.zeros(2)) - dual_value(bp, yp)
assert close(gap_p, 3.125) and close(np.sqrt(2 * gap_p), 2.5)
assert close(lasso_value(A2, bp, 0.5, np.zeros(2)) - dual_value(bp, bp),
             0.0)
# duplicated feature (non-uniqueness): A = (1 1), b = 2, lambda = 1
A1 = np.array([[1.0, 1.0]])
for s in [0.0, 0.3, 1.0]:
    assert kkt_lasso(A1, np.array([2.0]), 1.0, np.array([s, 1.0 - s]))
assert not kkt_lasso(A1, np.array([2.0]), 1.0, np.array([1.5, -0.5]))
# the corner picture: A = I, b = (2, 1/2), lambda = 1
assert close(soft(np.array([2.0, 0.5]), 1.0), [1.0, 0.0])
macro("CornerRadius", np.sqrt(1.25), 3)
macro("CornerRidgeA", 2.0 / np.sqrt(4.25), 3)
macro("CornerRidgeB", 0.5 / np.sqrt(4.25), 3)


# ---- random tests of the statements on the lasso ----------------------
def test_lasso(seed):
    rng = np.random.default_rng(seed)
    N, n = int(rng.integers(3, 9)), int(rng.integers(2, 13))
    A = rng.standard_normal((N, n))
    b = rng.standard_normal(N)
    lam_max = np.max(np.abs(A.T @ b))
    # lambda_max: zero is the solution exactly from lambda_max on
    assert kkt_lasso(A, b, lam_max * 1.0001, np.zeros(n))
    assert not kkt_lasso(A, b, lam_max * 0.9999, np.zeros(n))
    lam = lam_max * rng.uniform(0.05, 0.9)
    xs = lasso_solve(A, b, lam)
    ys = b - A @ xs
    Fs = lasso_value(A, b, lam, xs)
    # strong duality and feasibility of the residual
    assert np.max(np.abs(A.T @ ys)) <= lam + 1e-9
    assert abs(Fs - dual_value(b, ys)) < 1e-9
    # at most min(N, n) non-zero coordinates, independent active columns
    E = np.flatnonzero(np.abs(np.abs(A.T @ ys) - lam) < 1e-8)
    assert set(np.flatnonzero(xs)) <= set(E)
    assert np.linalg.matrix_rank(A[:, E]) == len(E) <= min(N, n)
    # fixed point of the proximal gradient map, for any step
    eta = rng.uniform(0.01, 3.0)
    assert close(soft(xs - eta * A.T @ (A @ xs - b), eta * lam), xs, 1e-8)
    for _ in range(20):
        x = xs + rng.standard_normal(n) * rng.uniform(0.0, 1.0)
        y = dual_point(A, b, lam, x)
        assert np.max(np.abs(A.T @ y)) <= lam + 1e-12
        gap = lasso_value(A, b, lam, x) - dual_value(b, y)
        # the identity of Proposition models:prop:lasso-dual(i)
        ident = 0.5 * np.sum((A @ x - b + y) ** 2) \
            + lam * np.sum(np.abs(x)) - x @ (A.T @ y)
        assert abs(gap - ident) < 1e-9 and gap >= -1e-12
        # Theorem models:thm:screening(i) and (ii)
        assert np.linalg.norm(y - ys) <= np.sqrt(2 * max(gap, 0)) + 1e-9
        test = np.abs(A.T @ y) \
            + np.linalg.norm(A, axis=0) * np.sqrt(2 * max(gap, 0))
        assert np.all(xs[test < lam] == 0.0)
    # the pitfall models:pit:rounding: at the solution and very close to
    # it the computed gap is rounding noise; with the gap replaced by
    # gap + EPS_GAP (|F(x)| + |D(y)|) the rule stays safe
    for e in [None, -16, -14, -12, -10, -9, -8, -7]:
        x = xs if e is None else xs + 10.0 ** e * rng.standard_normal(n)
        y = dual_point(A, b, lam, x)
        Fx, Dy = lasso_value(A, b, lam, x), dual_value(b, y)
        gap = max(Fx - Dy, 0.0) + EPS_GAP * (abs(Fx) + abs(Dy))
        test = np.abs(A.T @ y) + np.linalg.norm(A, axis=0) * np.sqrt(2 * gap)
        assert np.all(xs[test < lam] == 0.0)


EPS_GAP = 1e-12
N_ROUND = 300
for seed in range(N_ROUND):
    test_lasso(seed)

# orthonormal design (Proposition models:prop:path(i))
rng = np.random.default_rng(1501)
for _ in range(50):
    Q, _ = np.linalg.qr(rng.standard_normal((7, 4)))
    b = rng.standard_normal(7)
    lam = rng.uniform(0.05, 1.0)
    assert kkt_lasso(Q, b, lam, soft(Q.T @ b, lam))


# ---- the path of a problem with eight features, kink by kink ---------
def lasso_path(A, b):
    """Kinks of the path, from lambda_max down to 0.

    Follows Proposition models:prop:path(iii): on each piece the active
    set E and the signs s are constant and x_E = u - lambda v.
    """
    n = A.shape[1]
    c = A.T @ b
    lam = np.max(np.abs(c))
    j0 = int(np.argmax(np.abs(c)))
    E, s = [j0], [float(np.sign(c[j0]))]
    kinks = [(lam, np.zeros(n))]
    lasso_path.left = 0               # indices that left the set E
    while True:
        AE = A[:, E]
        G = AE.T @ AE
        u = np.linalg.solve(G, AE.T @ b)
        v = np.linalg.solve(G, np.array(s))
        cand = []
        for idx, j in enumerate(E):          # a coefficient reaches 0
            if abs(v[idx]) > 1e-14:
                t = u[idx] / v[idx]
                if 1e-12 < t < lam - 1e-10:
                    cand.append((t, "out", j, 0.0))
        p = A.T @ (b - AE @ u)
        q = A.T @ (AE @ v)
        for j in range(n):                   # a correlation reaches lambda
            if j in E:
                continue
            for sign in (1.0, -1.0):
                den = sign - q[j]
                if abs(den) > 1e-14:
                    t = p[j] / den
                    if 1e-12 < t < lam - 1e-10:
                        cand.append((t, "in", j, sign))
        if not cand:
            x = np.zeros(n)
            x[E] = u
            kinks.append((0.0, x))
            return kinks
        t, kind, j, sign = max(cand)
        x = np.zeros(n)
        x[E] = u - t * v
        kinks.append((t, x))
        if kind == "out":
            lasso_path.left += 1
            idx = E.index(j)
            E.pop(idx)
            s.pop(idx)
        else:
            E.append(j)
            s.append(sign)
        lam = t


rng = np.random.default_rng(1502)
Np, npth = 30, 8
Ap = rng.standard_normal((Np, npth))
xtrue = np.zeros(npth)
xtrue[[0, 3, 5]] = [2.0, -1.5, 1.0]
bpth = Ap @ xtrue + 1.0 * rng.standard_normal(Np)
kinks = lasso_path(Ap, bpth)
assert lasso_path.left == 0          # in this run no index leaves E
lam_max_p = kinks[0][0]
assert close(lam_max_p, np.max(np.abs(Ap.T @ bpth)))
# every kink, and every midpoint of a piece, is a certified solution
for (l0, x0), (l1, x1) in zip(kinks[:-1], kinks[1:]):
    assert l1 < l0
    if l1 > 0:
        assert kkt_lasso(Ap, bpth, l1, np.where(np.abs(x1) < 1e-12, 0, x1),
                         1e-8)
    lm = 0.5 * (l0 + l1)
    xm = 0.5 * (x0 + x1)
    xm = np.where(np.abs(xm) < 1e-12, 0.0, xm)
    assert kkt_lasso(Ap, bpth, lm, xm, 1e-8)
    assert close(lasso_solve(Ap, bpth, lm), xm, 1e-7)
assert close(kinks[-1][1], np.linalg.lstsq(Ap, bpth, rcond=None)[0], 1e-8)
write_dat("models-path.dat", "lam " + " ".join(f"x{j + 1}"
                                               for j in range(npth)),
          [[l] + list(x) for l, x in kinks])
macro("PathLamMax", lam_max_p, 2)
macro_text("PathKinks", str(len(kinks) - 2))
macro_text("PathN", str(Np))
macro_text("PathDim", str(npth))
order = [int(np.flatnonzero(x1)[np.isin(np.flatnonzero(x1),
                                        np.flatnonzero(x0),
                                        invert=True)][0])
         for (l0, x0), (l1, x1) in zip(kinks[:3], kinks[1:4])]
assert sorted(order) == [0, 3, 5], order
macro("PathSecond", kinks[1][0], 2)
macro("PathThird", kinks[2][0], 2)
macro("PathFourth", kinks[3][0], 2)
macro_text("PathOrder", ", ".join(str(j + 1) for j in order))
ls = kinks[-1][1]
macro("PathLsOne", ls[0], 2)
macro("PathLsFour", ls[3], 2)
macro("PathLsSix", ls[5], 2)

# ---- a run: FISTA, the duality gap and the safe rule ------------------
rng = np.random.default_rng(1503)
Nr, nr = 50, 200
Ar = rng.standard_normal((Nr, nr))
xtrue = np.zeros(nr)
xtrue[rng.choice(nr, 5, replace=False)] = [3.0, -2.0, 2.0, -1.5, 1.0]
br = Ar @ xtrue + 0.1 * rng.standard_normal(Nr)
lam_max_r = np.max(np.abs(Ar.T @ br))
lam_r = 0.2 * lam_max_r
xs_r = lasso_solve(Ar, br, lam_r, iters=40000)
ys_r = br - Ar @ xs_r
Fs_r = lasso_value(Ar, br, lam_r, xs_r)
assert abs(Fs_r - dual_value(br, ys_r)) < 1e-9
L_r = np.linalg.eigvalsh(Ar.T @ Ar)[-1]
R2_r = float(xs_r @ xs_r)
support_r = int(np.sum(xs_r != 0))
equi_r = int(np.sum(np.abs(np.abs(Ar.T @ ys_r) - lam_r) < 1e-8))
assert equi_r == support_r
assert np.linalg.matrix_rank(Ar[:, xs_r != 0]) == support_r   # unique
norms_r = np.linalg.norm(Ar, axis=0)
rows_r = []


def record_run(k, x):
    y = dual_point(Ar, br, lam_r, x)
    F = lasso_value(Ar, br, lam_r, x)
    gap = F - dual_value(br, y)
    test = np.abs(Ar.T @ y) + norms_r * np.sqrt(2 * max(gap, 0.0))
    out = test < lam_r
    assert np.all(xs_r[out] == 0.0)                    # the rule is safe
    assert F - Fs_r <= 2 * L_r * R2_r / (k + 1) ** 2 + 1e-9  # Thm fista
    assert F - Fs_r <= gap + 1e-9
    rows_r.append([k, F - Fs_r, gap, 2 * L_r * R2_r / (k + 1) ** 2,
                   nr - int(np.sum(out))])


ITER_R = 400
fista(Ar, br, lam_r, ITER_R, record=record_run)
write_dat("models-screen.dat", "k err gap bound kept", rows_r, col=1)
kept = [r[4] for r in rows_r]
first_all = next(k for k, v in enumerate(kept, start=1) if v == support_r)
last_more = max(k for k, v in enumerate(kept, start=1) if v != support_r)
assert last_more < 200 and min(kept) == support_r
gap_min_r = min(r[2] for r in rows_r)
assert gap_min_r > 1e-9          # far above the rounding level of F
macro_text("RunGapMin", sci(gap_min_r))
macro_text("RunN", str(Nr))
macro_text("RunDim", str(nr))
macro("RunLamMax", lam_max_r, 2)
macro("RunLam", lam_r, 2)
macro("RunL", L_r, 1)
macro("RunRsq", R2_r, 2)
macro("RunValue", Fs_r, 3)
macro_text("RunSupport", str(support_r))
macro_text("RunKeptTen", str(kept[9]))
macro_text("RunKeptThirty", str(kept[29]))
macro_text("RunKeptHundred", str(kept[99]))
macro_text("RunFirstAll", str(first_all))
macro_text("RunAllFrom", str(last_more + 1))
macro_text("RunGapTen", sci(rows_r[9][2]))
macro_text("RunGapHundred", sci(rows_r[99][2]))
macro_text("RunErrTen", sci(rows_r[9][1]))
macro_text("RunErrHundred", sci(rows_r[99][1]))
macro_text("RunBoundHundred", sci(rows_r[99][3]))
# the same solution by ADMM (Chapter 13) on the full problem, and FISTA
# on the problem reduced to the features kept at iteration 100
z_admm = admm_lasso(Ar, br, lam_r, 30.0, 3000)
assert np.max(np.abs(z_admm - xs_r)) < 1e-7
macro_text("RunAdmmErr", sci(float(np.max(np.abs(
    admm_lasso(Ar, br, lam_r, 30.0, 300) - xs_r)))))
y100 = dual_point(Ar, br, lam_r, fista(Ar, br, lam_r, 100))
g100 = lasso_value(Ar, br, lam_r, fista(Ar, br, lam_r, 100)) \
    - dual_value(br, y100)
keep = np.abs(Ar.T @ y100) + norms_r * np.sqrt(2 * g100) >= lam_r
assert int(np.sum(keep)) == kept[99]
x_red = lasso_solve(Ar[:, keep], br, lam_r, iters=40000)
assert close(x_red, xs_r[keep], 1e-8)
macro("RunLReduced", np.linalg.eigvalsh(Ar[:, keep].T @ Ar[:, keep])[-1],
      1)


# ---- rounding errors and the safe rule (pitfall models:pit:rounding) --
# N = n = 1, A = (1), b = 2, lambda = 0.9, x = 1.1, in double precision.
# Only Python floats are used: the four operations and the square root
# are correctly rounded, so the result does not depend on the machine.
b_1, lam_1, x_1 = 2.0, 0.9, 1.1
r_1 = b_1 - x_1
assert repr(r_1) == "0.8999999999999999" and r_1 < lam_1
y_1 = r_1                                  # theta = 1, because |r| <= lambda
F_1 = 0.5 * r_1 * r_1 + lam_1 * abs(x_1)
D_1 = b_1 * y_1 - 0.5 * y_1 * y_1
assert repr(F_1) == "1.395" and F_1 == D_1            # computed gap: 0
assert abs(y_1) + math.sqrt(2 * (F_1 - D_1)) < lam_1  # wrongly eliminated
# the same pair in exact arithmetic, on the stored numbers
fb, fl, fx = Fraction(b_1), Fraction(lam_1), Fraction(x_1)
fr = fb - fx
assert fr == Fraction(r_1)                 # the subtraction was exact
gap_exact = (fr * fr / 2 + fl * fx) - (fb * fr - fr * fr / 2)
assert gap_exact == (fl - fr) * fx > 0     # identity (i): the bracket
assert 2 * gap_exact > (fl - fr) ** 2      # r + sqrt(2G) > lambda: kept
gap_safe = (F_1 - D_1) + EPS_GAP * (abs(F_1) + abs(D_1))
assert abs(y_1) + math.sqrt(2 * gap_safe) > lam_1     # kept
macro_text("RoundResidual", repr(r_1))
macro_text("RoundSlack", sci(float(fl - fr)))
macro_text("RoundGapExact", sci(float(gap_exact)))
macro_text("RoundRadiusExact", sci(math.sqrt(2 * float(gap_exact))))
macro_text("RoundRadiusSafe", sci(math.sqrt(2 * gap_safe)))
macro_text("RoundTests", str(N_ROUND))


# =====================================================================
#  2. Logistic regression
# =====================================================================
def logistic(Z, x):
    """F(x) = mean of log(1 + exp(-<z_i, x>)), computed stably."""
    return float(np.mean(np.logaddexp(0.0, -(Z @ x))))


def logistic_grad(Z, x):
    t = Z @ x
    return -(Z.T @ (1.0 / (1.0 + np.exp(t)))) / Z.shape[0]


# three data sets on the line (Example models:ex:logistic-line)
u = 1.0
for _ in range(100):                 # Newton for 2u^3 + u^2 - 1 = 0
    u -= (2 * u ** 3 + u ** 2 - 1) / (6 * u ** 2 + 2 * u)
assert abs(2 * u ** 3 + u ** 2 - 1) < 1e-14
xs1 = np.log(u)
Z1 = np.array([[1.0], [-2.0]])
assert abs(logistic_grad(Z1, np.array([xs1]))[0]) < 1e-14
macro("LineRoot", u, 4)
macro("LineMin", xs1, 4)
macro("LineValue", logistic(Z1, np.array([xs1])), 4)
macro("LineLogTwo", np.log(2.0), 4)
macro("LineHalfLogTwo", 0.5 * np.log(2.0), 4)
for t in [1.0, 5.0, 20.0]:           # the two data sets without minimizer
    assert logistic(np.array([[1.0], [2.0]]), np.array([t + 1.0])) \
        < logistic(np.array([[1.0], [2.0]]), np.array([t]))
    assert logistic(np.array([[1.0], [0.0]]), np.array([t + 1.0])) \
        < logistic(np.array([[1.0], [0.0]]), np.array([t]))
    assert logistic(np.array([[1.0], [0.0]]), np.array([t])) \
        > 0.5 * np.log(2.0)
macro("LineSepTen", logistic(np.array([[1.0], [2.0]]), np.array([10.0])),
      6)


# smoothness constant: the Hessian is below L (random tests)
def test_logistic(seed):
    rng = np.random.default_rng(seed)
    N, n = int(rng.integers(2, 9)), int(rng.integers(1, 5))
    A = rng.standard_normal((N, n))
    lab = rng.choice([-1.0, 1.0], N)
    Z = lab[:, None] * A
    L = np.linalg.eigvalsh(A.T @ A)[-1] / (4 * N)
    for _ in range(10):
        x, w = rng.standard_normal(n) * 3, rng.standard_normal(n) * 3
        g = logistic_grad(Z, x) - logistic_grad(Z, w)
        assert np.linalg.norm(g) <= L * np.linalg.norm(x - w) + 1e-12
        h = 1e-6 * rng.standard_normal(n)       # gradient formula
        num = logistic(Z, x + h) - logistic(Z, x - h)
        assert abs(num - 2 * logistic_grad(Z, x) @ h) < 1e-12


for seed in range(200):
    test_logistic(seed)

# the gradient method on separable and on non-separable data
rng = np.random.default_rng(1504)
Nl = 40
Al = rng.standard_normal((Nl, 2)) + 0.0
dirl = np.array([1.0, 0.5]) / np.linalg.norm([1.0, 0.5])
keep_l = np.abs(Al @ dirl) > 0.15
Al = Al[keep_l][:30]
Nl = Al.shape[0]
assert Nl == 30
lab_sep = np.sign(Al @ dirl)
lab_mix = lab_sep.copy()
flip = np.argsort(np.abs(Al @ dirl))[[3, 9, 15]]
lab_mix[flip] *= -1.0
Zs, Zm = lab_sep[:, None] * Al, lab_mix[:, None] * Al
assert np.all(Zs @ dirl > 0)


def weakly_separable_plane(Z):
    """Is there d with Z d >= 0 and Z d != 0?  (rows in the plane)

    If such a d exists, one exists on the boundary of the cone
    {d : Z d >= 0} or the cone is a half-plane or the plane: it is
    enough to try the directions orthogonal to the rows, and the rows.
    """
    cands = []
    for z in Z:
        cands += [np.array([-z[1], z[0]]), np.array([z[1], -z[0]]), z, -z]
    for d in cands:
        t = Z @ d
        if np.all(t >= -1e-12) and np.any(t > 1e-12):
            return True
    return False


assert weakly_separable_plane(Zs) and not weakly_separable_plane(Zm)
L_l = np.linalg.eigvalsh(Al.T @ Al)[-1] / (4 * Nl)
rows_l = []
xa, xb = np.zeros(2), np.zeros(2)
ITER_L = 100000
marks = sorted(set(int(round(10 ** e)) for e in np.linspace(0, 5, 61)))
for k in range(1, ITER_L + 1):
    xa = xa - logistic_grad(Zs, xa) / L_l
    xb = xb - logistic_grad(Zm, xb) / L_l
    if k in marks:
        rows_l.append([k, np.linalg.norm(xa), logistic(Zs, xa),
                       np.linalg.norm(xb), logistic(Zm, xb)])
write_dat("models-logistic.dat", "k nsep fsep nmix fmix", rows_l)
assert np.linalg.norm(logistic_grad(Zm, xb)) < 1e-10      # a minimizer
by_k = {int(r[0]): r for r in rows_l}
macro_text("LogN", str(Nl))
macro("LogL", L_l, 4)
macro("LogSepNormHundred", by_k[100][1], 2)
macro("LogSepNormTenK", by_k[10000][1], 2)
macro("LogSepNormLast", by_k[100000][1], 2)
macro("LogSepValHundred", by_k[100][2], 4)
macro_text("LogSepValLast", sci(by_k[100000][2]))
macro("LogMixNorm", by_k[100000][3], 3)
macro("LogMixNormHundred", by_k[100][3], 3)
macro("LogMixVal", by_k[100000][4], 4)
macro_text("LogFlipped", str(len(flip)))


# =====================================================================
#  3. Support vector machines
# =====================================================================
def svm_admm(K, lab, C, rho, iters, record=None):
    """ADMM (Definition splitting:def:admm) on the dual of the SVM.

    First block: alpha, with the cost (1/2) a'Qa - sum(a) on the
    hyperplane <lab, a> = 0; second block: a copy u in the box [0, C]^N;
    constraint alpha - u = 0.
    """
    N = len(lab)
    Q = (lab[:, None] * lab[None, :]) * K
    Minv = np.linalg.inv(Q + rho * np.eye(N))
    Mb = Minv @ lab
    u, nu = np.zeros(N), np.zeros(N)
    for k in range(1, iters + 1):
        rhs = np.ones(N) - nu + rho * u
        tau = (lab @ (Minv @ rhs)) / (lab @ Mb)
        alpha = Minv @ rhs - tau * Mb
        u = np.clip(alpha + nu / rho, 0.0, C)
        nu = nu + rho * (alpha - u)
        if record is not None:
            record(k, alpha, u)
    return u


def svm_offset(K, lab, alpha, C, tol=1e-7):
    """Offsets compatible with the optimality conditions: an interval."""
    m = K @ (alpha * lab)
    lo, hi = -np.inf, np.inf
    for i in range(len(lab)):
        t = lab[i] - m[i]             # value of beta if the margin is 1
        if alpha[i] <= tol:           # margin >= 1
            lo, hi = (max(lo, t), hi) if lab[i] > 0 else (lo, min(hi, t))
        elif alpha[i] >= C - tol:     # margin <= 1
            lo, hi = (lo, min(hi, t)) if lab[i] > 0 else (max(lo, t), hi)
        else:                         # margin = 1
            lo, hi = max(lo, t), min(hi, t)
    return lo, hi


def svm_certify(K, lab, alpha, C, tol=1e-6):
    """Optimality conditions of Theorem models:thm:support-vectors."""
    assert np.all(alpha >= -1e-12) and np.all(alpha <= C + 1e-12)
    assert abs(lab @ alpha) < tol
    lo, hi = svm_offset(K, lab, alpha, C)
    assert lo <= hi + tol, (lo, hi)
    return 0.5 * (lo + hi) if hi - lo < 10 * tol else (lo, hi)


def svm_primal_value(K, lab, alpha, beta, C):
    m = lab * (K @ (alpha * lab) + beta)
    Q = (lab[:, None] * lab[None, :]) * K
    return 0.5 * alpha @ Q @ alpha + C * np.sum(np.maximum(0.0, 1.0 - m))


def svm_dual_value(K, lab, alpha):
    Q = (lab[:, None] * lab[None, :]) * K
    return float(np.sum(alpha) - 0.5 * alpha @ Q @ alpha)


# ---- hard margin by hand (Example models:ex:hard-hand) ---------------
P4 = np.array([[2.0, 0.0], [0.0, 2.0], [3.0, 2.0], [0.0, 0.0]])
l4 = np.array([1.0, 1.0, 1.0, -1.0])
al4 = np.array([0.5, 0.5, 0.0, 1.0])
x4 = (al4 * l4) @ P4
assert close(x4, [1.0, 1.0]) and abs(l4 @ al4) < 1e-15
assert close(l4 * (P4 @ x4 - 1.0), [1.0, 1.0, 4.0, 1.0])
assert close(svm_dual_value(P4 @ P4.T, l4, al4), 1.0)
assert close(0.5 * x4 @ x4, 1.0)
macro("HardMargin", 1.0 / np.sqrt(2.0), 3)
# with a large box the soft-margin problem gives the same point
u4 = svm_admm(P4 @ P4.T, l4, 100.0, 1.0, 20000)
assert close((u4 * l4) @ P4, [1.0, 1.0], 1e-7)
assert close(svm_certify(P4 @ P4.T, l4, u4, 100.0), -1.0, 1e-5)
# two dual solutions when a third positive point lies on the margin
P4b = np.array([[2.0, 0.0], [0.0, 2.0], [1.0, 1.0], [0.0, 0.0]])
for al in ([0.5, 0.5, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0],
           [0.25, 0.25, 0.5, 1.0]):
    al = np.array(al)
    assert close((al * l4) @ P4b, [1.0, 1.0]) and abs(l4 @ al) < 1e-15
    assert close(svm_dual_value(P4b @ P4b.T, l4, al), 1.0)
# ---- soft margin by hand (Example models:ex:soft-hand) ---------------
P5 = np.vstack([P4, [1.0, 1.0]])
l5 = np.array([1.0, 1.0, 1.0, -1.0, -1.0])
K5 = P5 @ P5.T
al5 = np.array([1.5, 1.5, 0.0, 1.0, 2.0])
x5 = (al5 * l5) @ P5
assert close(x5, [1.0, 1.0]) and abs(l5 @ al5) < 1e-15
assert close(l5 * (P5 @ x5 - 1.0), [1.0, 1.0, 4.0, 1.0, -1.0])
assert close(svm_certify(K5, l5, al5, 2.0), -1.0)
assert close(svm_primal_value(K5, l5, al5, -1.0, 2.0), 5.0)
assert close(svm_dual_value(K5, l5, al5), 5.0)
u5 = svm_admm(K5, l5, 2.0, 1.0, 20000)
assert close((u5 * l5) @ P5, [1.0, 1.0], 1e-7)
# C = 1/2: the offset is not unique
al5b = np.array([0.5, 0.5, 0.0, 0.5, 0.5])
x5b = (al5b * l5) @ P5
assert close(x5b, [0.5, 0.5])
lo, hi = svm_certify(K5, l5, al5b, 0.5)
assert close([lo, hi], [-1.0, 0.0])
for beta in [-1.0, -0.6, 0.0]:
    assert close(svm_primal_value(K5, l5, al5b, beta, 0.5), 1.75)
assert svm_primal_value(K5, l5, al5b, 0.1, 0.5) > 1.75
assert svm_primal_value(K5, l5, al5b, -1.1, 0.5) > 1.75
assert close(svm_dual_value(K5, l5, al5b), 1.75)
u5b = svm_admm(K5, l5, 0.5, 1.0, 20000)
assert close((u5b * l5) @ P5, [0.5, 0.5], 1e-7)
# two points on the line (Exercise models:exr:two-points), C = 1/4
K1 = np.array([[1.0, -1.0], [-1.0, 1.0]])
l1 = np.array([-1.0, 1.0])
al1 = np.array([0.25, 0.25])
lo, hi = svm_certify(K1, l1, al1, 0.25)
assert close([lo, hi], [-0.5, 0.5])
# ---- exclusive or with the kernel (1 + <s, t>)^2 ----------------------
PX = np.array([[1.0, 1.0], [-1.0, -1.0], [1.0, -1.0], [-1.0, 1.0]])
lX = np.array([1.0, 1.0, -1.0, -1.0])
KX = (1.0 + PX @ PX.T) ** 2
assert close(KX, [[9, 1, 1, 1], [1, 9, 1, 1], [1, 1, 9, 1], [1, 1, 1, 9]])
alX = np.full(4, 0.125)
assert close(svm_dual_value(KX, lX, alX), 0.25)
assert close(lX * (KX @ (alX * lX)), np.ones(4))
for s, t in itertools.product(np.linspace(-2, 2, 9), repeat=2):
    f = ((1.0 + PX @ np.array([s, t])) ** 2) @ (alX * lX)
    assert abs(f - s * t) < 1e-12
uX = svm_admm(KX, lX, 1.0, 1.0, 5000)
assert close(uX, alX, 1e-8)
# linear kernel on the same points: the weight vector is zero
uL = svm_admm(PX @ PX.T, lX, 1.0, 1.0, 5000)
assert close((uL * lX) @ PX, [0.0, 0.0], 1e-8)


# ---- random tests of the statements on support vector machines -------
def hull_distance(X, Y, iters=200000):
    """Closest points of two convex hulls, by Gilbert's method.

    Minimizes |w|^2 over the hull of the differences x - y with exact
    line searches towards vertices (a method that shares nothing with
    ADMM); stops when the Frank-Wolfe gap is below 1e-13.
    """
    D = (X[:, None, :] - Y[None, :, :]).reshape(-1, X.shape[1])
    w = D[0].copy()
    for _ in range(iters):
        v = D[np.argmin(D @ w)]
        if w @ (w - v) < 1e-13:
            break
        d = v - w
        t = min(1.0, max(0.0, -(w @ d) / (d @ d)))
        w = w + t * d
    return w


def test_svm(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 4))
    Np_, Nm_ = int(rng.integers(2, 7)), int(rng.integers(2, 7))
    shift = rng.standard_normal(n)
    shift *= rng.uniform(2.5, 5.0) / np.linalg.norm(shift)
    X = rng.standard_normal((Np_, n)) + shift
    Y = rng.standard_normal((Nm_, n)) - shift
    P = np.vstack([X, Y])
    lab = np.concatenate([np.ones(Np_), -np.ones(Nm_)])
    K = P @ P.T
    w = hull_distance(X, Y)
    dist = np.linalg.norm(w)
    if dist < 0.3:
        return
    # hard margin = soft margin with a box that is not reached
    C = 1e4
    alpha = svm_admm(K, lab, C, 1.0, 60000)
    assert np.max(alpha) < C / 2
    beta = svm_certify(K, lab, alpha, C, 1e-5)
    x = (alpha * lab) @ P
    # Proposition models:prop:hulls: margin = half the distance
    assert abs(1.0 / np.linalg.norm(x) - dist / 2.0) < 1e-5
    assert close(x, 2.0 * w / dist ** 2, 1e-4)
    assert abs(np.sum(alpha) - 4.0 / dist ** 2) < 1e-4
    # Theorem models:thm:support-vectors(iii): drop the other points
    sv = alpha > 1e-6
    if 2 <= np.sum(sv) < len(lab) and len(set(lab[sv])) == 2:
        a2 = svm_admm(K[np.ix_(sv, sv)], lab[sv], C, 1.0, 60000)
        assert close((a2 * lab[sv]) @ P[sv], x, 1e-4)
        assert abs(svm_certify(K[np.ix_(sv, sv)], lab[sv], a2, C, 1e-5)
                   - beta) < 1e-4
    # soft margin with a small box: equal primal and dual values
    C = float(rng.uniform(0.05, 2.0))
    alpha = svm_admm(K, lab, C, 1.0, 60000)
    beta = svm_certify(K, lab, alpha, C, 1e-5)
    if isinstance(beta, tuple):
        beta = 0.5 * (beta[0] + beta[1])
    assert abs(svm_primal_value(K, lab, alpha, beta, C)
               - svm_dual_value(K, lab, alpha)) < 1e-5


for seed in range(60):
    test_svm(seed)

# ---- a run: soft margin on two overlapping clouds, by ADMM ------------
rng = np.random.default_rng(1505)
Ns = 40
Ps = np.vstack([rng.standard_normal((Ns // 2, 2)) * 0.9 + [0.9, 0.6],
                rng.standard_normal((Ns // 2, 2)) * 0.9 - [0.9, 0.6]])
ls = np.concatenate([np.ones(Ns // 2), -np.ones(Ns // 2)])
Ks = Ps @ Ps.T
C_s, RHO_S = 1.0, 5.0
al_ref = svm_admm(Ks, ls, C_s, RHO_S, 200000)
beta_s = svm_certify(Ks, ls, al_ref, C_s)
assert not isinstance(beta_s, tuple)
x_s = (al_ref * ls) @ Ps
p_s = svm_primal_value(Ks, ls, al_ref, beta_s, C_s)
assert abs(p_s - svm_dual_value(Ks, ls, al_ref)) < 1e-8
margins_s = ls * (Ps @ x_s + beta_s)
kind_s = np.where(al_ref < 1e-7, 0, np.where(al_ref > C_s - 1e-7, 2, 1))
assert np.all(margins_s[kind_s == 0] > 1 + 1e-6)
assert np.all(np.abs(margins_s[kind_s == 1] - 1) < 1e-6)
assert np.all(margins_s[kind_s == 2] < 1 - 1e-6)
write_dat("models-svm-points.dat", "a1 a2 lab kind",
          [[Ps[i, 0], Ps[i, 1], ls[i], kind_s[i]] for i in range(Ns)])
rows_s = []


def record_svm(k, alpha, u):
    rows_s.append([k, np.linalg.norm(alpha - u),
                   np.linalg.norm((u * ls) @ Ps - x_s)])


svm_admm(Ks, ls, C_s, RHO_S, 1500, record=record_svm)
write_dat("models-svm-admm.dat", "k res err", rows_s, col=2)
macro_text("SvmN", str(Ns))
macro("SvmXa", x_s[0], 3)
macro("SvmXb", x_s[1], 3)
macro("SvmBeta", beta_s, 3)
macro("SvmWidth", 1.0 / np.linalg.norm(x_s), 3)
macro("SvmValue", p_s, 3)
macro_text("SvmFree", str(int(np.sum(kind_s == 1))))
macro_text("SvmBound", str(int(np.sum(kind_s == 2))))
macro_text("SvmZero", str(int(np.sum(kind_s == 0))))
macro_text("SvmSupport", str(int(np.sum(kind_s > 0))))
macro_text("SvmErrors", str(int(np.sum(margins_s < 0))))
macro_text("SvmErrHundred", sci(rows_s[99][2]))
macro_text("SvmErrThreeHundred", sci(rows_s[299][2]))
macro_text("SvmResThreeHundred", sci(rows_s[299][1]))
# the three lines <x, a> + beta = 0, 1, -1 in the window of the figure
XMIN, XMAX = -3.6, 3.6
for tag, level in [("Mid", 0.0), ("Plus", 1.0), ("Minus", -1.0)]:
    for end, a1 in [("A", XMIN), ("B", XMAX)]:
        macro(f"SvmLine{tag}{end}",
              (level - beta_s - x_s[0] * a1) / x_s[1], 3)
# dropping the points that are not support vectors changes nothing
sv = kind_s > 0
a_sv = svm_admm(Ks[np.ix_(sv, sv)], ls[sv], C_s, RHO_S, 200000)
assert close((a_sv * ls[sv]) @ Ps[sv], x_s, 1e-7)
assert abs(svm_certify(Ks[np.ix_(sv, sv)], ls[sv], a_sv, C_s) - beta_s) \
    < 1e-6

# ---- a run with the Gaussian kernel -----------------------------------
rng = np.random.default_rng(1506)
Ng = 40
rad = np.concatenate([rng.uniform(0.0, 1.0, Ng // 2),
                      rng.uniform(1.6, 2.6, Ng // 2)])
ang = rng.uniform(0.0, 2 * np.pi, Ng)
Pg = np.column_stack([rad * np.cos(ang), rad * np.sin(ang)])
lg = np.concatenate([np.ones(Ng // 2), -np.ones(Ng // 2)])


def gauss(S, T):
    d2 = np.sum(S ** 2, 1)[:, None] - 2 * S @ T.T + np.sum(T ** 2, 1)[None]
    return np.exp(-d2 / 2.0)


Kg = gauss(Pg, Pg)
assert np.linalg.eigvalsh(Kg)[0] > -1e-10
C_g = 10.0
al_g = svm_admm(Kg, lg, C_g, 1.0, 400000)
beta_g = svm_certify(Kg, lg, al_g, C_g)
assert not isinstance(beta_g, tuple)
assert abs(svm_primal_value(Kg, lg, al_g, beta_g, C_g)
           - svm_dual_value(Kg, lg, al_g)) < 1e-7
kind_g = np.where(al_g < 1e-7, 0, np.where(al_g > C_g - 1e-7, 2, 1))


def decision(points):
    return gauss(points, Pg) @ (al_g * lg) + beta_g


assert np.all(lg * decision(Pg) > 0)             # no training error
write_dat("models-kernel-points.dat", "a1 a2 lab kind",
          [[Pg[i, 0], Pg[i, 1], lg[i], kind_g[i]] for i in range(Ng)])
# the curve f = 0, the curve f = 1 and the curve f = -1, ray by ray
centre = np.array([0.0, 0.0])
assert decision(centre[None])[0] > 1.0
radii = np.linspace(0.0, 3.4, 1701)
for level, name in [(0.0, "zero"), (1.0, "plus"), (-1.0, "minus")]:
    curve = []
    for theta in np.linspace(0.0, 2 * np.pi, 181):
        d = np.array([np.cos(theta), np.sin(theta)])
        vals = decision(centre + radii[:, None] * d) - level
        changes = np.flatnonzero(vals[:-1] * vals[1:] < 0)
        assert len(changes) == 1 and vals[0] > 0, (name, theta)
        lo, hi = radii[changes[0]], radii[changes[0] + 1]
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if decision((centre + mid * d)[None])[0] - level > 0:
                lo = mid
            else:
                hi = mid
        curve.append(list(centre + 0.5 * (lo + hi) * d))
    write_dat(f"models-kernel-{name}.dat", "a1 a2", curve)
# far away f tends to 0 and f + beta to beta > -1: the level -1 is met
# once more on every ray, outside the frame of the figure
assert -1.0 < beta_g < 0.0
far = np.linspace(3.4, 12.0, 4301)
frame = 3.1
for theta in np.linspace(0.0, 2 * np.pi, 181):
    d = np.array([np.cos(theta), np.sin(theta)])
    vals = decision(centre + far[:, None] * d)
    changes = np.flatnonzero((vals[:-1] + 1) * (vals[1:] + 1) < 0)
    assert len(changes) == 1 and np.all(vals < 0)
    assert 4.0 < far[changes[0]] < 5.0
    assert np.max(np.abs(far[changes[0]] * d)) > frame
macro_text("KerN", str(Ng))
macro_text("KerFree", str(int(np.sum(kind_g == 1))))
macro_text("KerBound", str(int(np.sum(kind_g == 2))))
macro_text("KerZero", str(int(np.sum(kind_g == 0))))
macro("KerBeta", beta_g, 3)
macro("KerNorm", np.sqrt(al_g @ ((lg[:, None] * lg[None, :]) * Kg) @ al_g),
      3)
# the linear machine on the same points
al_lin = svm_admm(Pg @ Pg.T, lg, C_g, 1.0, 400000)
x_lin = (al_lin * lg) @ Pg
beta_lin = svm_certify(Pg @ Pg.T, lg, al_lin, C_g, 1e-5)
if isinstance(beta_lin, tuple):
    beta_lin = 0.5 * (beta_lin[0] + beta_lin[1])
macro_text("KerLinErrors",
           str(int(np.sum(lg * (Pg @ x_lin + beta_lin) < 0))))
macro("KerLinNorm", np.linalg.norm(x_lin), 3)

# the representer theorem in coordinates: projecting on the span keeps
# the values at the data points and does not increase the norm
rng = np.random.default_rng(1507)
for _ in range(50):
    pts = rng.standard_normal((5, 2))
    more = rng.standard_normal((4, 2))
    allp = np.vstack([pts, more])
    G = gauss(allp, allp)
    c = rng.standard_normal(9)                # f = sum_i c_i k(p_i, .)
    Kpp = G[:5, :5]
    cM = np.linalg.solve(Kpp, G[:5] @ c)      # projection on the span
    assert close(Kpp @ cM, G[:5] @ c, 1e-7)   # same values at the data
    assert cM @ Kpp @ cM <= c @ G @ c + 1e-9  # smaller norm

# the example "A projection that keeps two values": points 0, 1 and k_2
q = np.exp(-0.5)
Krep = np.array([[1.0, q], [q, 1.0]])
vrep = np.array([np.exp(-2.0), q])
crep = np.linalg.solve(Krep, vrep)
assert close(Krep @ crep, vrep) and crep @ Krep @ crep < 1.0
macro("RepQ", q, 4)
macro("RepVa", np.exp(-2.0), 4)
macro("RepCa", crep[0], 4)
macro("RepCb", crep[1], 4)
macro("RepNorm", crep @ Krep @ crep, 4)

# =====================================================================
#  4. Exercises
# =====================================================================
# Exercise models:exr:lasso-hand: A = [[1, 0], [1, 1]], b = (3, 1)
AE = np.array([[1.0, 0.0], [1.0, 1.0]])
bE = np.array([3.0, 1.0])
assert close(AE.T @ bE, [4.0, 1.0])
for lam, sol in [(4.0, [0, 0]), (2.0, [1.0, 0.0]), (1.0, [1.5, 0.0]),
                 (0.5, [2.0, -0.5]), (0.25, [2.5, -1.25])]:
    S = enumerate_lasso(AE, bE, lam)
    assert len(S) == 1 and close(S[0], sol), (lam, S)
# the first piece: both coefficients non-zero, signs (+, -)
G = AE.T @ AE
for lam in [0.1, 0.3, 0.6]:
    x = np.linalg.solve(G, AE.T @ bE - lam * np.array([1.0, -1.0]))
    assert kkt_lasso(AE, bE, lam, x)
    assert close(x, [3.0 - 2.0 * lam, -2.0 + 3.0 * lam])
for lam in [0.7, 1.0, 3.9]:
    assert kkt_lasso(AE, bE, lam, np.array([(4.0 - lam) / 2.0, 0.0]))
assert close(-2.0 + 3.0 * (2.0 / 3.0), 0.0)
# Exercise models:exr:monotone on the path of the running example
xa_, xb_ = np.array([0.5, 1.0]), np.array([0.0, 0.5])
assert np.sum(np.abs(xb_)) <= np.sum(np.abs(xa_))
assert np.linalg.norm(A2 @ xb_ - b2) >= np.linalg.norm(A2 @ xa_ - b2)
assert close(np.linalg.norm(A2 @ xa_ - b2) ** 2, 0.25)
assert close(np.linalg.norm(A2 @ xb_ - b2) ** 2, 2.5)
# Exercise models:exr:static: the rule from x = 0 in closed form
for lam in [1.0, 2.0, 2.5, 2.9]:
    y = dual_point(A2, b2, lam, np.zeros(2))
    gap = lasso_value(A2, b2, lam, np.zeros(2)) - dual_value(b2, y)
    theta = lam / 3.0
    assert close(gap, 0.5 * (1 - theta) ** 2 * 5.0)
    rule = abs(A2[:, 0] @ y) + np.sqrt(2 * gap) < lam
    closed = 2.0 < 3.0 - np.sqrt(5.0) * (3.0 - lam) / lam
    assert rule == closed == (lam > 3 * np.sqrt(5.0) / (1 + np.sqrt(5.0)))
macro("StaticLam", 3 * np.sqrt(5.0) / (1 + np.sqrt(5.0)), 3)
# Exercise models:exr:elastic: orthonormal case and duplicated feature
rng = np.random.default_rng(1508)
for _ in range(20):
    Q, _ = np.linalg.qr(rng.standard_normal((6, 3)))
    b = rng.standard_normal(6)
    lam, c = rng.uniform(0.05, 1.0), rng.uniform(0.1, 2.0)
    x = soft(Q.T @ b, lam) / (1 + c)
    g = Q.T @ (b - Q @ x) - c * x
    assert all(abs(g[j] - lam * np.sign(x[j])) < 1e-12 if x[j] != 0
               else abs(g[j]) <= lam + 1e-12 for j in range(3))
for c in [0.1, 1.0, 3.0]:
    x = np.full(2, 1.0 / (2.0 + c))
    g = A1.T @ (np.array([2.0]) - A1 @ x) - c * x
    assert close(g, [1.0, 1.0])
# Exercise models:exr:logistic-hand: z = (1, -1): minimizer 0
ZE = np.array([[1.0], [-1.0]])
assert abs(logistic_grad(ZE, np.array([0.0]))[0]) < 1e-15
# Exercise models:exr:svm-hand: points on the line
PE = np.array([[-1.0], [1.0], [3.0]])
lE = np.array([-1.0, 1.0, 1.0])
aE = svm_admm(PE @ PE.T, lE, 100.0, 1.0, 20000)
assert close(aE, [0.5, 0.5, 0.0], 1e-6)
assert close(svm_certify(PE @ PE.T, lE, aE, 100.0), 0.0, 1e-5)
# the same three points, soft margin with C < 1/2
for C in [0.125, 0.25, 0.4]:
    lo, hi = svm_certify(PE @ PE.T, lE, np.array([C, C, 0.0]), C)
    assert close([lo, hi], [max(1 - 6 * C, 2 * C - 1), 1 - 2 * C])
    aC = svm_admm(PE @ PE.T, lE, C, 1.0, 20000)
    assert close((aC * lE) @ PE, [2 * C], 1e-6)
aC = svm_admm(PE @ PE.T, lE, 0.8, 1.0, 20000)
assert close(aC, [0.5, 0.5, 0.0], 1e-6)
# the example "Deleting a support vector changes the solution": the four
# points of the hard-margin example without a_1 = (2, 0)
PD = np.array([[0.0, 2.0], [3.0, 2.0], [0.0, 0.0]])
lD = np.array([1.0, 1.0, -1.0])
aD = svm_admm(PD @ PD.T, lD, 100.0, 1.0, 50000)
assert close(aD, [0.5, 0.0, 0.5], 1e-6)
assert close((aD * lD) @ PD, [0.0, 1.0], 1e-6)
assert close(lD * (PD @ np.array([0.0, 1.0]) - 1.0), [1.0, 1.0, 1.0])
assert close(svm_dual_value(PD @ PD.T, lD, np.array([0.5, 0.0, 0.5])), 0.5)
# Exercise models:exr:logistic-hand(iii)
for lam in [np.exp(-1.0), 0.1, 1e-3]:
    t = 1.0
    for _ in range(200):          # Newton on lam * t * (1 + e^t) = 1
        fval = lam * t * (1 + np.exp(t)) - 1
        t -= fval / (lam * (1 + np.exp(t) + t * np.exp(t)))
    assert abs(lam * t * (1 + np.exp(t)) - 1) < 1e-10
    assert 0 < t <= np.log(1 / lam)
# Exercise models:exr:kernel-line: k(s, t) = (1 + st)^2, points -1, 0, 1
PK = np.array([-1.0, 0.0, 1.0])
lK = np.array([1.0, -1.0, 1.0])
KK = (1.0 + np.outer(PK, PK)) ** 2
aK = svm_admm(KK, lK, 100.0, 1.0, 100000)
assert close(aK, [1.0, 2.0, 1.0], 1e-5)
bK = svm_certify(KK, lK, aK, 100.0, 1e-5)
assert close(bK, -1.0, 1e-4)
for t in np.linspace(-2, 2, 9):
    f = ((1.0 + PK * t) ** 2) @ (aK * lK) + bK
    assert abs(f - (2 * t * t - 1)) < 1e-4

with open(os.path.join(FIG, "models-data.tex"), "w") as out:
    out.write("% generated by tools/models_data.py -- do not edit\n")
    out.write("\n".join(macros) + "\n")
print("models_data.py: all checks passed,", len(macros), "macros")
