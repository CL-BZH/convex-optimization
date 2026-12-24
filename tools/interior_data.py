"""Data of the figures and examples of Chapter 12 (Newton's Method and
Interior Points).

Writes, in book/figures/:
  interior-data.tex        the numbers quoted in the chapter (macros \\int...)
  interior-inv-*.dat       level curves and iterates of the figure on affine
                           invariance (gradient descent and Newton's method
                           in two systems of coordinates)
  interior-damped.dat      a run of Newton's method with backtracking on a
                           regularized logistic regression, with the proved
                           bound of the quadratic phase
  interior-dikin-*.dat     Dikin ellipses in the production polygon
  interior-centre.dat      Newton's method for the analytic centre of the
                           production polygon (decrement, values, bounds)
  interior-path.dat        the central path of the production problem
  interior-short.dat       the short-step barrier method on that problem
  interior-long.dat        the long-step barrier method on that problem
  interior-onestep.dat     the regions of small decrement before and after
                           one increase of t, for the figure of one step

Every quantity that the chapter derives by hand is recomputed here, every
proved inequality is tested on the runs and on seeded random problems, and
the script stops if one fails.  The optimum of the production problem is
compared with the vertex (3, 2) found by hand in Chapter 6; minimizers
found by Newton's method are compared with a second method (bisection or
gradient descent).

Run from the repository root:  python3 tools/interior_data.py
"""
import numpy as np

OUT = "book/figures/"
SCRIPT = "interior_data.py"
mac = {}


def omega(t):
    return t - np.log(1 + t)


def omega_star(t):
    return -t - np.log(1 - t)


def write_dat(name, header, rows, fmt="%.6g"):
    with open(OUT + name, "w") as fh:
        fh.write(" ".join(header) + "\n")
        for r in rows:
            fh.write(" ".join(fmt % v for v in r) + "\n")


def sci(v):
    """a number as mantissa \\cdot 10^{exponent}, for the text"""
    e = int(np.floor(np.log10(abs(v))))
    return "%.1f\\cdot10^{%d}" % (v / 10.0 ** e, e)


ALPHA, BETA = 0.25, 0.5          # backtracking parameters of the chapter

# ---------------------------------------------------------------------------
# 1. Pure Newton on sqrt(1 + x^2): the iteration is x -> -x^3
# ---------------------------------------------------------------------------
for x0, tag in ((0.5, "a"), (1.1, "b")):
    x = x0
    for k in range(1, 4):
        d = -(x / np.sqrt(1 + x * x)) / (1 + x * x) ** -1.5
        xn = x + d
        assert abs(xn + x ** 3) < 1e-9 * max(1, abs(x) ** 3)
        x = xn
        mac["intsqrt%s%s" % (tag, "abc"[k - 1])] = "%.4f" % x
# with backtracking, from 1.1
x, steps = 1.1, []
fs = lambda z: np.sqrt(1 + z * z)
for k in range(6):
    g = x / np.sqrt(1 + x * x)
    d = -g * (1 + x * x) ** 1.5
    dec2 = -g * d
    eta = 1.0
    while fs(x + eta * d) > fs(x) - ALPHA * eta * dec2:
        eta *= BETA
    steps.append((eta, x + eta * d))
    x = x + eta * d
assert abs(x) < 1e-12
gq = 1.1 / np.sqrt(2.21)
dq = -gq * 2.21 ** 1.5
mac["intsqrtdec"] = "%.4f" % (-gq * dq)
mac["intsqrtfzero"] = "%.4f" % fs(1.1)
mac["intsqrtfone"] = "%.4f" % fs(1.1 + dq)
mac["intsqrtrhsone"] = "%.4f" % (fs(1.1) - ALPHA * (-gq * dq))
mac["intsqrtfhalf"] = "%.4f" % fs(1.1 + 0.5 * dq)
mac["intsqrtrhshalf"] = "%.4f" % (fs(1.1) - ALPHA * 0.5 * (-gq * dq))
assert fs(1.1 + dq) > fs(1.1) - ALPHA * (-gq * dq)
assert fs(1.1 + 0.5 * dq) <= fs(1.1) - ALPHA * 0.5 * (-gq * dq)
mac["intsqrtbtstep"] = "%g" % steps[0][0]
mac["intsqrtbta"] = "%.4f" % steps[0][1]
mac["intsqrtbtb"] = "%.4f" % steps[1][1]
mac["intsqrtbtsteptwo"] = "%g" % steps[1][0]

# order 3/2 without a Lipschitz Hessian: f(x) = x^2/2 + |x|^(5/2)
x = 0.1
rat = []
for k in range(5):
    g = x + 2.5 * np.sign(x) * abs(x) ** 1.5
    hss = 1 + 3.75 * abs(x) ** 0.5
    xn = x - g / hss
    assert abs(xn - 1.25 * x * abs(x) ** 0.5 / hss) < 1e-15
    rat.append((x, xn, abs(xn) / abs(x) ** 1.5, abs(xn) / x ** 2))
    x = xn
for k in range(5):
    mac["intthreehalf" + "abcde"[k]] = sci(rat[k][1])
    mac["intthreehalfq" + "abcde"[k]] = "%.1f" % rat[k][3]
    mac["intthreehalfr" + "abcde"[k]] = "%.3f" % rat[k][2]
assert rat[4][3] > 1000 and abs(rat[4][2] - 1.25) < 0.01
assert all(rat[k + 1][3] > rat[k][3] for k in range(4))

# ---------------------------------------------------------------------------
# 2. Affine invariance: f(x) = exp(x1+2x2) + exp(x1-2x2) + exp(-x1),
#    g(y) = f(Ty)
# ---------------------------------------------------------------------------
E = np.array([[1.0, 2.0], [1.0, -2.0], [-1.0, 0.0]])


def f_inv(x):
    return np.exp(E @ x).sum()


def gr_inv(x):
    return E.T @ np.exp(E @ x)


def he_inv(x):
    return E.T @ (E * np.exp(E @ x)[:, None])


xs_inv = np.array([-0.5 * np.log(2.0), 0.0])
assert np.allclose(gr_inv(xs_inv), 0)
assert abs(f_inv(xs_inv) - 2 * np.sqrt(2)) < 1e-12
T = np.array([[1.0, 0.0], [0.0, 0.25]])
Tinv = np.linalg.inv(T)
g_inv = lambda y: f_inv(T @ y)
grg_inv = lambda y: T.T @ gr_inv(T @ y)
heg_inv = lambda y: T.T @ he_inv(T @ y) @ T


def run(fun, grad, hess, x0, newton, nit):
    xs = [np.array(x0, float)]
    etas = []
    for k in range(nit):
        x = xs[-1]
        g = grad(x)
        if np.linalg.norm(g) < 1e-13:          # converged: stay there
            etas.append(1.0)
            xs.append(x)
            continue
        d = -np.linalg.solve(hess(x), g) if newton else -g
        slope = g @ d
        eta = 1.0
        while (fun(x + eta * d) > fun(x) + ALPHA * eta * slope
               and eta > 1e-12):
            eta *= BETA
        etas.append(eta)
        xs.append(x + eta * d)
    return np.array(xs), etas


x0_inv = np.array([1.0, 0.75])
y0_inv = Tinv @ x0_inv
NIT = 8
nf, etanf = run(f_inv, gr_inv, he_inv, x0_inv, True, NIT)
ng, _ = run(g_inv, grg_inv, heg_inv, y0_inv, True, NIT)
gf, _ = run(f_inv, gr_inv, he_inv, x0_inv, False, 60)
gg, _ = run(g_inv, grg_inv, heg_inv, y0_inv, False, 60)
assert np.allclose(ng @ T.T, nf, atol=1e-10)           # Newton: same points
assert np.linalg.norm(gg[1] @ T.T - gf[1]) > 0.1        # gradient: not
assert np.linalg.norm(nf[-1] - xs_inv) < 1e-12
# decrements agree
for k in range(4):
    a = gr_inv(nf[k]) @ np.linalg.solve(he_inv(nf[k]), gr_inv(nf[k]))
    b = grg_inv(ng[k]) @ np.linalg.solve(heg_inv(ng[k]), grg_inv(ng[k]))
    assert abs(a - b) < 1e-10 * max(1, a)
write_dat("interior-inv-newton.dat", ["k", "x1", "x2", "y1", "y2"],
          [(k, nf[k, 0], nf[k, 1], ng[k, 0], ng[k, 1]) for k in range(6)])
NG = 13
write_dat("interior-inv-gd.dat",
          ["k", "x1", "x2", "y1", "y2", "tx1", "tx2"],
          [(k, gf[k, 0], gf[k, 1], gg[k, 0], gg[k, 1],
            (Tinv @ gf[k])[0], (Tinv @ gf[k])[1]) for k in range(NG)])
# level curves by bisection along rays from the minimizer
LEV = [0.05, 0.4, 1.2, 2.8, 5.5]
ang = np.linspace(0, 2 * np.pi, 181)
for j, lev in enumerate(LEV):
    rows = []
    for a in ang:
        u = np.array([np.cos(a), np.sin(a)])
        lo, hi = 0.0, 1.0
        while f_inv(xs_inv + hi * u) < 2 * np.sqrt(2) + lev:
            hi *= 2
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if f_inv(xs_inv + mid * u) < 2 * np.sqrt(2) + lev:
                lo = mid
            else:
                hi = mid
        p = xs_inv + lo * u
        q = Tinv @ p
        rows.append((p[0], p[1], q[0], q[1]))
    write_dat("interior-inv-level%d.dat" % j, ["x1", "x2", "y1", "y2"], rows)
mac["intinvfone"] = "%.3f" % (f_inv(nf[1]) - 2 * np.sqrt(2))
mac["intinvgdtwelvef"] = sci(f_inv(gf[12]) - 2 * np.sqrt(2))
mac["intinvgdtwelveg"] = sci(g_inv(gg[12]) - 2 * np.sqrt(2))
mac["intinvnewtoneta"] = ",\\ ".join("%g" % e for e in etanf[:5])
assert f_inv(gf[12]) - 2 * np.sqrt(2) > 1e-12
mac["intinvnewtonfive"] = sci(max(f_inv(nf[5]) - 2 * np.sqrt(2), 1e-17))
mac["intinvnxone"] = "(%.3f,%.3f)" % tuple(nf[1])
mac["intinvnyone"] = "(%.3f,%.3f)" % tuple(ng[1])
mac["intinvgxone"] = "(%.3f,%.3f)" % tuple(gf[1])
mac["intinvgyone"] = "(%.3f,%.3f)" % tuple(gg[1])
mac["intinvgtyone"] = "(%.3f,%.3f)" % tuple(T @ gg[1])
mac["intinvdecx"] = "%.4f" % np.sqrt(
    gr_inv(x0_inv) @ np.linalg.solve(he_inv(x0_inv), gr_inv(x0_inv)))
# worked example: a quadratic and its Newton step, by hand in the text
Qq = np.array([[1.0, 0.0], [0.0, 100.0]])
xq = np.array([10.0, 1.0])
assert np.allclose(xq - np.linalg.solve(Qq, Qq @ xq), 0)
xg = xq - (1 / 100.0) * (Qq @ xq)
assert np.allclose(xg, [9.9, 0.0])
assert abs(np.sqrt((Qq @ xq) @ np.linalg.solve(Qq, Qq @ xq))
           - np.sqrt(200.0)) < 1e-12

# ---------------------------------------------------------------------------
# 3. Newton with backtracking on a regularized logistic regression
# ---------------------------------------------------------------------------
rng = np.random.default_rng(12)
NPT = 8
Adat = np.round(rng.normal(size=(NPT, 2)) * 1.5, 1)
ylab = np.where(Adat @ np.array([1.0, -0.6]) + 0.4 * rng.normal(size=NPT)
                > 0, 1.0, -1.0)
Bm = Adat * ylab[:, None]          # rows y_i a_i
MREG = 0.1


def f_log(x):
    return 0.5 * MREG * x @ x + np.logaddexp(0, -Bm @ x).sum()


def gr_log(x):
    s = 1 / (1 + np.exp(Bm @ x))           # sigma(-u)
    return MREG * x - Bm.T @ s


def he_log(x):
    s = 1 / (1 + np.exp(Bm @ x))
    return MREG * np.eye(2) + Bm.T @ (Bm * (s * (1 - s))[:, None])


m_log = MREG
L_log = MREG + 0.25 * np.linalg.eigvalsh(Bm.T @ Bm).max()
H_log = (np.linalg.norm(Bm, axis=1) ** 3).sum() / (6 * np.sqrt(3))
# the constant 1/(6 sqrt 3) is the maximum of |s(1-s)(1-2s)| on [0,1]
sg = np.linspace(0, 1, 200001)
assert abs(np.abs(sg * (1 - sg) * (1 - 2 * sg)).max()
           - 1 / (6 * np.sqrt(3))) < 1e-9
# Hessian bounds and Lipschitz constant tested on random points
for _ in range(400):
    xa, xb = rng.normal(size=2) * 4, rng.normal(size=2) * 4
    ev = np.linalg.eigvalsh(he_log(xa))
    assert ev.min() >= m_log - 1e-12 and ev.max() <= L_log + 1e-12
    assert (np.linalg.norm(he_log(xa) - he_log(xb), 2)
            <= H_log * np.linalg.norm(xa - xb) + 1e-12)
rho_log = min(1.0, 3 * (1 - 2 * ALPHA)) * m_log ** 2 / H_log
sig_log = ALPHA * BETA * rho_log ** 2 * m_log / L_log ** 2
x0_log = np.array([6.0, 5.0])
xl, etal = run(f_log, gr_log, he_log, x0_log, True, 12)
xs_log = xl[-1]
assert np.linalg.norm(gr_log(xs_log)) < 1e-13
# independent check of the minimizer: gradient descent with step 1/L
z = x0_log.copy()
for _ in range(200000):
    z = z - gr_log(z) / L_log
assert np.linalg.norm(z - xs_log) < 1e-9
fs_log = f_log(xs_log)
gn = np.array([np.linalg.norm(gr_log(x)) for x in xl])
a_log = H_log / (2 * m_log ** 2)
kq = int(np.argmax(gn < rho_log))          # first index of the quadratic phase
assert gn[kq] < rho_log and (kq == 0 or gn[kq - 1] >= rho_log)
rows = []
for k in range(len(xl) - 2):
    # the theorem, step by step
    if gn[k] >= rho_log:
        assert f_log(xl[k + 1]) - f_log(xl[k]) <= -sig_log
        bound = np.nan
    else:
        assert etal[k] == 1.0
        assert a_log * gn[k + 1] <= (a_log * gn[k]) ** 2 + 1e-13
        bound = 0.5 ** (2 ** (k - kq)) / a_log
        assert gn[k] <= bound + 1e-15
    gap = f_log(xl[k]) - fs_log
    if gn[k] > 1e-14:
        rows.append((k, gn[k], max(gap, 1e-17), etal[k],
                     bound if bound == bound else 1e-30))
write_dat("interior-damped.dat", ["k", "grad", "gap", "eta", "bound"], rows)
mac["intlogm"] = "%g" % m_log
mac["intlogL"] = "%.3f" % L_log
mac["intlogH"] = "%.3f" % H_log
mac["intlogrho"] = sci(rho_log)
mac["intlogrhoplain"] = "%.6f" % rho_log
mac["intlogsigma"] = sci(sig_log)
mac["intloggap"] = "%.3f" % (f_log(x0_log) - fs_log)
mac["intlogdampedbound"] = sci(np.ceil((f_log(x0_log) - fs_log) / sig_log))
mac["intlogkq"] = "%d" % kq
mac["intlognsteps"] = "%d" % (len(rows) - 1)
mac["intlogfirstfull"] = "%d" % int(np.argmax(np.array(etal) == 1.0))
mac["intlogeta"] = ",\\ ".join("%g" % e for e in etal[:4])
for k in range(len(rows)):
    mac["intloggrad" + "abcdefghijkl"[k]] = (
        "%.3f" % gn[k] if gn[k] >= 0.01 else sci(gn[k]))
for k in (2, 3, 4):
    mac["intlograt" + "abcde"[k]] = "%.2f" % (gn[k + 1] / gn[k] ** 2)
assert gn[3] > 5 * rho_log
# gradient descent with the step 1/L down to the last gradient of the table
z, ngd = x0_log.copy(), 0
while np.linalg.norm(gr_log(z)) > gn[len(rows) - 1]:
    z = z - gr_log(z) / L_log
    ngd += 1
mac["intloggdsteps"] = "%d" % ngd
mac["intlogdata"] = " \\\\ ".join(
    "%.1f & %.1f & %+d" % (Adat[i, 0] + 0.0, Adat[i, 1] + 0.0, ylab[i])
    for i in range(NPT))
mac["intlogxs"] = "(%.4f,%.4f)" % tuple(xs_log)
# a Newton step is a weighted least-squares problem: weights w_i = l''(b_i.x),
# targets z_i = -l'(b_i.x)/w_i, penalty (m/2)|x+u|^2; checked along the run
sgm = lambda r: 1 / (1 + np.exp(-r))
rng_ls = np.random.default_rng(5)
for kk_, xk in enumerate(xl[:5]):
    rr = Bm @ xk
    w_ = sgm(rr) * (1 - sgm(rr))
    lp_ = -sgm(-rr)
    z_ = -lp_ / w_
    assert np.allclose(gr_log(xk), MREG * xk - Bm.T @ (w_ * z_))
    u_ = np.linalg.solve(MREG * np.eye(2) + Bm.T @ (Bm * w_[:, None]),
                         Bm.T @ (w_ * z_) - MREG * xk)
    d_ = -np.linalg.solve(he_log(xk), gr_log(xk))
    assert np.allclose(u_, d_, rtol=1e-9, atol=1e-12)
    # the two quadratic functions differ by a constant
    qm = lambda u: (gr_log(xk) @ u + 0.5 * u @ he_log(xk) @ u)
    ls = lambda u: (0.5 * (w_ * (Bm @ u - z_) ** 2).sum()
                    + 0.5 * MREG * (xk + u) @ (xk + u))
    us = rng_ls.normal(size=(5, 2))
    cst = [ls(u) - qm(u) for u in us]
    assert max(cst) - min(cst) < 1e-7 * max(1, abs(cst[0]))
    if kk_ == 0:
        assert abs(rr[0] + 8) < 1e-12
        mac["intirlssig"] = sci(sgm(rr[0]))
        mac["intirlsw"] = sci(w_[0])
        mac["intirlslp"] = "%.5f" % lp_[0]
        mac["intirlsz"] = "%.1f" % z_[0]
        mac["intirlsu"] = "(%.3f,\\ %.3f)" % (d_[0], d_[1])

# ---------------------------------------------------------------------------
# 4. The production polygon of Chapter 6 and its logarithmic barrier
# ---------------------------------------------------------------------------
G = np.array([[2.0, 1.0], [1.0, 2.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])
h = np.array([8.0, 7.0, 3.0, 0.0, 0.0])
c = np.array([-5.0, -4.0])
PSTAR = -23.0
XOPT = np.array([3.0, 2.0])
THETA = 5.0
assert np.all(G @ XOPT <= h + 1e-12) and c @ XOPT == PSTAR
# optimality of (3,2): the multipliers of Chapter 6
assert np.allclose(G.T @ np.array([2.0, 1.0, 0, 0, 0]) + c, 0)


def slack(x):
    return h - G @ x


def Fb(x):
    s = slack(x)
    return -np.log(s).sum() if s.min() > 0 else np.inf


def gFb(x):
    return G.T @ (1 / slack(x))


def HFb(x):
    return G.T @ (G / slack(x)[:, None] ** 2)


def dec(x, t):
    g = t * c + gFb(x)
    return np.sqrt(g @ np.linalg.solve(HFb(x), g))


def centre(x, t, record=None, tol=1e-9):
    """Newton's method of the chapter: damped while the decrement is at
    least 1/4, full steps afterwards.  Returns the point and the number of
    steps."""
    n = 0
    while True:
        g = t * c + gFb(x)
        d = -np.linalg.solve(HFb(x), g)
        dl = np.sqrt(-g @ d)
        if record is not None:
            record.append((x.copy(), dl))
        if dl < tol:
            return x, n
        assert n < 200
        x = x + d / (1 + dl) if dl >= 0.25 else x + d
        assert slack(x).min() > 0
        n += 1


# Dikin ellipses at three points
DIK = [np.array([1.5, 1.2]), np.array([0.4, 2.6]), np.array([3.3, 0.5])]
ang = np.linspace(0, 2 * np.pi, 121)
for j, xc in enumerate(DIK):
    Q = HFb(xc)
    S = np.linalg.cholesky(np.linalg.inv(Q))      # S S^T = Q^{-1}
    rows = []
    for a in ang:
        p = xc + S @ np.array([np.cos(a), np.sin(a)])
        assert abs((p - xc) @ Q @ (p - xc) - 1) < 1e-9
        assert slack(p).min() > -1e-9             # closure inside the polygon
        ph = xc + 0.5 * S @ np.array([np.cos(a), np.sin(a)])
        # Hessian comparison at radius 1/2: between 1/4 and 4
        ev = np.linalg.eigvals(np.linalg.solve(Q, HFb(ph))).real
        assert ev.min() >= 0.25 - 1e-9 and ev.max() <= 4 + 1e-9
        rows.append((p[0], p[1], ph[0], ph[1]))
    write_dat("interior-dikin-%d.dat" % j, ["x1", "x2", "h1", "h2"], rows)
    mac["intdik" + "abc"[j]] = "(%g,%g)" % tuple(xc)
# worked numbers at the first point
xc = DIK[0]
s0 = slack(xc)
Q0 = HFb(xc)
mac["intdikslack"] = ",\\ ".join("%g" % v for v in s0)
mac["intdikhess"] = ("\\begin{pmatrix}%.4f&%.4f\\\\%.4f&%.4f\\end{pmatrix}"
                     % (Q0[0, 0], Q0[0, 1], Q0[1, 0], Q0[1, 1]))
vv = np.array([1.0, 0.0])
mac["intdiknormone"] = "%.4f" % np.sqrt(vv @ Q0 @ vv)
mac["intdikreach"] = "%.4f" % (1 / np.sqrt(vv @ Q0 @ vv))
assert xc[0] + 1 / np.sqrt(vv @ Q0 @ vv) < 3.4     # boundary 2x1+x2=8 at 3.4
yd = xc + np.array([0.5, 0.0])
rd = np.sqrt((yd - xc) @ Q0 @ (yd - xc))
Qy = HFb(yd)
mac["intdikr"] = "%.4f" % rd
mac["intdikyy"] = "%.4f" % Qy[0, 0]
mac["intdiklow"] = "%.4f" % ((1 - rd) ** 2 * Q0[0, 0])
mac["intdikhigh"] = "%.4f" % (Q0[0, 0] / (1 - rd) ** 2)
mac["intdikxx"] = "%.4f" % Q0[0, 0]
assert (1 - rd) ** 2 * Q0[0, 0] <= Qy[0, 0] <= Q0[0, 0] / (1 - rd) ** 2
# the trilinear example: T[u,v,w] = u1 v2 w2 + u2 v1 w2 + u2 v2 w1
aa = np.linspace(0, 2 * np.pi, 2001)
U1, U2 = np.cos(aa), np.sin(aa)
Mtri = np.abs(3 * U1 * U2 ** 2).max()
assert abs(Mtri - 2 / np.sqrt(3)) < 1e-6
best = max(np.abs(u1 * U2 ** 2 + 2 * u2 * U1 * U2).max()
           for u1, u2 in zip(U1[::10], U2[::10]))
assert best <= Mtri + 1e-9 and best > Mtri - 1e-3

# Newton's method for the analytic centre, from a point near a corner
x0c = np.array([0.02, 2.98])
rec = []
xcen, ncen = centre(x0c, 0.0, rec, tol=1e-11)
Fstar = Fb(xcen)
# independent check: the centre maximizes the product of the slacks; compare
# with a fine grid search around the point found
gx = xcen[0] + np.linspace(-0.01, 0.01, 201)
gy = xcen[1] + np.linspace(-0.01, 0.01, 201)
best = min((Fb(np.array([a, b])), a, b) for a in gx for b in gy)
assert abs(best[1] - xcen[0]) < 2e-4 and abs(best[2] - xcen[1]) < 2e-4
assert best[0] >= Fstar - 1e-12
dl_c = np.array([r[1] for r in rec])
Fv_c = np.array([Fb(r[0]) for r in rec])
kfull = int(np.argmax(dl_c < 0.25))
rows = []
for k in range(len(rec)):
    if k + 1 < len(rec):
        if dl_c[k] >= 0.25:
            assert Fv_c[k + 1] <= Fv_c[k] - omega(dl_c[k]) + 1e-12
        else:
            assert dl_c[k + 1] <= (dl_c[k] / (1 - dl_c[k])) ** 2 + 1e-13
    if dl_c[k] < 1:
        assert Fv_c[k] - Fstar <= omega_star(dl_c[k]) + 1e-12
    damped_line = Fv_c[0] - Fstar - k * omega(0.25)
    qb = (9 / 16.0) * (4 / 9.0) ** (2 ** (k - kfull)) if k >= kfull else 1e-30
    if k >= kfull:
        assert dl_c[k] <= qb + 1e-15
    rows.append((k, max(dl_c[k], 1e-17), max(Fv_c[k] - Fstar, 1e-17),
                 damped_line if damped_line > 0 else 1e-30, max(qb, 1e-30)))
write_dat("interior-centre.dat", ["k", "dec", "gap", "line", "qbound"], rows)
mac["intcenx"] = "(%.4f,%.4f)" % tuple(xcen)
mac["intcenxa"] = "%.4f" % xcen[0]
mac["intcenxb"] = "%.4f" % xcen[1]
mac["intcengap"] = "%.3f" % (Fv_c[0] - Fstar)
mac["intcenkfull"] = "%d" % kfull
mac["intcendampedbound"] = "%d" % np.ceil((Fv_c[0] - Fstar) / omega(0.25))
mac["intcensteps"] = "%d" % ncen
mac["intomegaquarter"] = "%.4f" % omega(0.25)
assert kfull <= np.ceil((Fv_c[0] - Fstar) / omega(0.25))
for k in range(min(len(rec), 18)):
    mac["intcendec" + "abcdefghijklmnopqr"[k]] = (
        "%.4f" % dl_c[k] if dl_c[k] >= 1e-3 else sci(max(dl_c[k], 1e-17)))
mac["intcenslack"] = ",\\ ".join("%.4f" % v for v in slack(xcen))

# central path
ts = np.concatenate([[0.0], np.logspace(-2, 3.5, 221)])
rows = []
x = xcen.copy()
path = {}
for t in ts:
    x, _ = centre(x, t)
    lam = 1 / (t * slack(x)) if t > 0 else np.zeros(5)
    if t > 0:
        assert np.allclose(G.T @ lam + c, 0, atol=1e-6)       # dual feasible
        gapt = c @ x + h @ lam
        assert abs(gapt - THETA / t) < 1e-6 * max(1, THETA / t)
        assert c @ x - PSTAR <= THETA / t + 1e-9
    rows.append((t, x[0], x[1], c @ x - PSTAR))
    path[t] = x.copy()
write_dat("interior-path.dat", ["t", "x1", "x2", "gap"], rows)
cost = np.array([r[3] for r in rows])
assert np.all(np.diff(cost) <= 1e-10)         # the cost decreases along it
tab = []
for t in (0.1, 1.0, 10.0, 100.0):
    xt, _ = centre(xcen.copy(), t)
    lam = 1 / (t * slack(xt))
    tab.append("$%g$ & $(%.4f,\\ %.4f)$ & $%.4f$ & $%.4f$ & $%g$ & "
               "$(%.3f,\\ %.3f,\\ %.3f,\\ %.3f,\\ %.3f)$"
               % (t, xt[0], xt[1], c @ xt, c @ xt - PSTAR, THETA / t,
                  *lam))
    mac["intpathpt" + {0.1: "a", 1.0: "b", 10.0: "c", 100.0: "d"}[t]] = (
        "(%.4f,%.4f)" % tuple(xt))
mac["intpathtable"] = " \\\\\n".join(tab)

# short-step barrier method
cn0 = np.sqrt(c @ np.linalg.solve(HFb(xcen), c))
t0 = 1 / (18 * cn0)
assert dec(xcen, t0) <= 1 / 9
EPS = 1e-6
x, t, k = xcen.copy(), t0, 0
rows = [(0, t, x[0], x[1], c @ x - PSTAR, (41 / 36.0) * THETA / t)]
while (41 / 36.0) * THETA / t > EPS:
    t *= 1 + 1 / (8 * np.sqrt(THETA))
    x = x - np.linalg.solve(HFb(x), t * c + gFb(x))
    k += 1
    assert slack(x).min() > 0
    dk = dec(x, t)
    assert dk <= 1 / 9 + 1e-10
    gap = c @ x - PSTAR
    assert gap <= (THETA + (1 / 9 + np.sqrt(THETA)) / 8) / t + 1e-12
    assert gap <= (41 / 36.0) * THETA / t
    # dual certificate built from the Newton step at (x, t)
    dn = -np.linalg.solve(HFb(x), t * c + gFb(x))
    lam = (1 + (G @ dn) / slack(x)) / (t * slack(x))
    assert lam.min() > 0 and np.allclose(G.T @ lam + c, 0, atol=1e-7)
    cert = c @ x + h @ lam
    assert gap <= cert + 1e-10 <= (THETA + np.sqrt(THETA) * dk) / t + 1e-9
    rows.append((k, t, x[0], x[1], gap, (41 / 36.0) * THETA / t))
    if k == 100:
        mac["intcertt"] = "%.3f" % t
        mac["intcertx"] = "(%.4f,\\ %.4f)" % (x[0], x[1])
        mac["intcertlam"] = ",\\ ".join("%.3f" % v for v in lam)
        mac["intcertgap"] = "%.4f" % cert
        mac["intcerttrue"] = "%.4f" % gap
        mac["intcertbound"] = "%.4f" % ((THETA + np.sqrt(THETA) * dk) / t)
        mac["intcertdec"] = "%.4f" % dk
write_dat("interior-short.dat", ["k", "t", "x1", "x2", "gap", "bound"], rows,
          fmt="%.8g")
# one step of the short-step method, drawn from the worst allowed start: a
# point x with decrement exactly 1/9 for t = 1, behind the central point
def level(xc, t, r, m=360):
    """points x(t) + s u with decrement r for t, over m + 1 directions u"""
    pts = []
    for a in np.linspace(0, 2 * np.pi, m + 1):
        u = np.array([np.cos(a), np.sin(a)])
        lo, hi = 0.0, 1.0
        while slack(xc + hi * u).min() <= 0 or dec(xc + hi * u, t) > r:
            hi *= 0.9
        hi /= 0.9                 # the level r is crossed between 0 and hi
        for _ in range(60):
            mid = (lo + hi) / 2
            out_ = (slack(xc + mid * u).min() <= 0
                    or dec(xc + mid * u, t) > r)
            lo, hi = (lo, mid) if out_ else (mid, hi)
        pts.append(xc + lo * u)
    return np.array(pts)


t1 = 1.0
t2 = (1 + 1 / (8 * np.sqrt(THETA))) * t1
xt1, _ = centre(xcen.copy(), t1)
xt2, _ = centre(xcen.copy(), t2)
lev1 = level(xt1, t1, 1 / 9.0)
lev2 = level(xt2, t2, 1 / 4.0)
lev3 = level(xt2, t2, 1 / 9.0)
write_dat("interior-onestep.dat", ["a1", "a2", "b1", "b2", "c1", "c2"],
          np.hstack([lev1, lev2, lev3]))
assert all(dec(z, t2) <= 0.25 + 1e-9 for z in lev1)   # first region inside
xw = max(lev1, key=lambda z: dec(z, t2))   # the start that suffers most
xn = xw - np.linalg.solve(HFb(xw), t2 * c + gFb(xw))
assert abs(dec(xw, t1) - 1 / 9.0) < 1e-9 and dec(xn, t2) <= 1 / 9.0
for tag, z in (("a", xt1), ("b", xt2), ("c", xw), ("d", xn)):
    mac["intonept" + tag] = "(%.4f,%.4f)" % tuple(z)
    mac["intonexy" + tag] = "%.4f,%.4f" % tuple(z)
mac["intonedecb"] = "%.3f" % dec(xw, t2)
mac["intonedecc"] = "%.4f" % dec(xn, t2)

# a factor that is too large: one full Newton step per multiplication by 3
xb, tb, kb = xcen.copy(), t0, 0
while True:
    tb *= 3.0
    dbefore = dec(xb, tb)
    xb = xb - np.linalg.solve(HFb(xb), tb * c + gFb(xb))
    kb += 1
    if slack(xb).min() <= 0:
        break
    assert kb < 50
mac["intbigfactork"] = "%d" % kb
mac["intbigfactordec"] = "%.2f" % dbefore
mac["intbigfactorx"] = "(%.3f,\\ %.3f)" % (xb[0], xb[1])
mac["intbigfactorslack"] = "%.3f" % slack(xb).min()
assert dbefore >= 1
Nbound = int(np.ceil((8 * np.sqrt(THETA) + 1)
                     * np.log(41 * THETA / (36 * t0 * EPS))))
assert k <= Nbound
mac["intshortsteps"] = "%d" % k
mac["intshortbound"] = "%d" % Nbound
mac["intshortt"] = "%.5f" % t0
mac["intshortcnorm"] = "%.4f" % cn0
mac["intshortfactor"] = "%.4f" % (1 + 1 / (8 * np.sqrt(THETA)))
mac["intshortfinalgap"] = sci(rows[-1][4])
mac["intshortfinalx"] = "(%.7f,\\ %.7f)" % (x[0], x[1])
mac["intshortdecz"] = "%.4f" % dec(xcen, t0)
# the starting pair: the dual local norm of c is at most c.x0 - p_star
gap0 = c @ xcen - PSTAR
assert cn0 <= gap0
Nstart = int(np.ceil((8 * np.sqrt(THETA) + 1)
                     * np.log(41 * THETA * gap0 / (2 * EPS))))
assert Nbound <= Nstart
mac["intstartcost"] = "%.4f" % (c @ xcen)
mac["intstartgap"] = "%.4f" % gap0
mac["intstartlow"] = "%.5f" % (1 / (18 * gap0))
mac["intstartbound"] = "%d" % Nstart
assert 1 / (18 * gap0) <= t0

# long-step barrier method (factor 10, centring by the Newton method above)
KAPPA = 10.0
x, t, tot = xcen.copy(), t0, 0
rows = [(0, t, c @ x - PSTAR, THETA / t)]
x, n1 = centre(x, t, tol=1e-6)
tot += n1
mac["intlongfirst"] = "%d" % n1          # steps of the first centring, at t_0
rows.append((tot, t, c @ x - PSTAR, THETA / t))
outer = 0
worst = 0
while THETA / t > EPS:
    # value gap of the new centring problem at the old centre (exercise)
    xo = x.copy()
    t *= KAPPA
    x, n1 = centre(x, t, tol=1e-6)
    lhs = (t * c @ xo + Fb(xo)) - (t * c @ x + Fb(x))
    assert lhs <= THETA * (KAPPA - 1 - np.log(KAPPA)) + 1e-5
    worst = max(worst, n1)
    tot += n1
    outer += 1
    rows.append((tot, t, c @ x - PSTAR, THETA / t))
write_dat("interior-long.dat", ["n", "t", "gap", "bound"], rows, fmt="%.8g")
mac["intlongouter"] = "%d" % outer
mac["intlongtotal"] = "%d" % tot
mac["intlongworst"] = "%d" % worst
assert worst == 6          # quoted in the solution of the last exercise
mac["intlongvalue"] = "%.2f" % (THETA * (KAPPA - 1 - np.log(KAPPA)))
mac["intlongdamped"] = "%d" % np.ceil(
    THETA * (KAPPA - 1 - np.log(KAPPA)) / omega(0.25))

# ---------------------------------------------------------------------------
# 5. One-dimensional examples
# ---------------------------------------------------------------------------
# minimize x on [0,1] with the barrier -log x - log(1-x)
for t, tag in ((2.0, "a"), (8.0, "b"), (40.0, "c")):
    xt = ((t + 2) - np.sqrt(t * t + 4)) / (2 * t)
    assert abs(t - 1 / xt + 1 / (1 - xt)) < 1e-9
    assert xt < 2 / t
    mac["intsegx" + tag] = "%.4f" % xt
    mac["intsegb" + tag] = "%g" % (2 / t)
# the disc: minimize <c,x> on the unit disc, barrier -log(1 - |x|^2)
cd = np.array([3.0, 4.0])
nc = 5.0
for t, tag in ((0.2, "a"), (1.0, "b"), (5.0, "c")):
    r = (np.sqrt(1 + (t * nc) ** 2) - 1) / (t * nc)
    xt = -r * cd / nc
    assert np.allclose(t * cd + 2 * xt / (1 - xt @ xt), 0)
    gapd = cd @ xt + nc
    assert gapd <= 1 / t + 1e-12
    mac["intdiscr" + tag] = "%.4f" % r
    mac["intdiscgap" + tag] = "%.4f" % gapd
    mac["intdiscx" + tag] = "(%.4f,%.4f)" % tuple(xt)
# parameter of -log(1-|x|^2) on the disc: 2r^2/(1+r^2) < 1
for _ in range(300):
    xr = rng.uniform(-1, 1, size=2)
    if xr @ xr >= 1:
        continue
    r2 = xr @ xr
    gq = 2 * xr / (1 - r2)
    Hq = 2 * np.eye(2) / (1 - r2) + 4 * np.outer(xr, xr) / (1 - r2) ** 2
    assert abs(gq @ np.linalg.solve(Hq, gq) - 2 * r2 / (1 + r2)) < 1e-9
# f(x) = x - log x: full and damped Newton steps (example and exercise)
for xv in (0.5, 0.8, 1.6, 3.0):
    d = xv - xv * xv
    dl = abs(xv - 1)
    assert abs(np.sqrt((1 - 1 / xv) ** 2 * xv ** 2) - dl) < 1e-12
    xd = xv + d / (1 + dl)
    fx = lambda z: z - np.log(z)
    assert fx(xd) <= fx(xv) - omega(dl) + 1e-12
    if xv > 1:
        assert abs(xd - 1) < 1e-12
mac["intxlogdamped"] = "%.4f" % (0.5 + 0.25 / 1.5)
mac["intxlogdecrease"] = "%.4f" % ((0.5 - np.log(0.5))
                                   - ((0.5 + 0.25 / 1.5)
                                      - np.log(0.5 + 0.25 / 1.5)))
mac["intomegahalf"] = "%.4f" % omega(0.5)

# ---------------------------------------------------------------------------
# 6. The inequalities of the chapter on seeded random problems
# ---------------------------------------------------------------------------
# three barriers along random lines: phi(s) = phi(0) - sum log(1 + c_i s)
for _ in range(200):
    # second-order cone
    kdim = int(rng.integers(1, 5))
    z = rng.normal(size=kdim)
    tau = np.linalg.norm(z) + rng.uniform(0.05, 2)
    w = rng.normal(size=kdim)
    sg_ = rng.normal()
    q = tau * tau - z @ z
    b = (tau * sg_ - z @ w) / q
    cc = (sg_ * sg_ - w @ w) / q
    assert b * b - cc >= -1e-12                       # real roots
    c1 = b + np.sqrt(max(b * b - cc, 0))
    c2 = b - np.sqrt(max(b * b - cc, 0))
    s_ = 1e-3
    val = -np.log((tau + s_ * sg_) ** 2 - (z + s_ * w) @ (z + s_ * w))
    assert abs(val - (-np.log(q) - np.log(1 + c1 * s_)
                      - np.log(1 + c2 * s_))) < 1e-10
    assert (c1 + c2) ** 2 <= 2 * (c1 ** 2 + c2 ** 2) + 1e-12
    # positive semidefinite cone
    nn = int(rng.integers(1, 5))
    M = rng.normal(size=(nn, nn))
    X = M @ M.T + 0.1 * np.eye(nn)
    V = rng.normal(size=(nn, nn))
    V = V + V.T
    ev, U = np.linalg.eigh(X)
    Xmh = U @ np.diag(ev ** -0.5) @ U.T
    cs = np.linalg.eigvalsh(Xmh @ V @ Xmh)
    val = -np.log(np.linalg.det(X + s_ * V))
    assert abs(val - (-np.log(np.linalg.det(X))
                      - np.log(1 + cs * s_).sum())) < 1e-9
    assert cs.sum() ** 2 <= nn * (cs ** 2).sum() + 1e-9
    assert 2 * np.abs(cs ** 3).sum() <= 2 * (cs ** 2).sum() ** 1.5 + 1e-9
# short-step method on random bounded polytopes (centring kept, gap bound)
for trial in range(6):
    n = int(rng.integers(2, 6))
    p0 = int(rng.integers(0, 30))
    Gr = np.vstack([rng.normal(size=(p0, n)), np.eye(n), -np.eye(n)])
    hr = np.concatenate([rng.uniform(0.2, 2, size=p0), np.ones(2 * n)])
    cr = rng.normal(size=n)
    th = float(len(hr))
    gr_ = lambda x: Gr.T @ (1 / (hr - Gr @ x))
    hs_ = lambda x: Gr.T @ (Gr / (hr - Gr @ x)[:, None] ** 2)
    x = np.zeros(n)
    for _ in range(200):
        g = gr_(x)
        d = -np.linalg.solve(hs_(x), g)
        dl = np.sqrt(-g @ d)
        if dl < 1e-12:
            break
        x = x + d / (1 + dl) if dl >= 0.25 else x + d
    t = 1 / (18 * np.sqrt(cr @ np.linalg.solve(hs_(x), cr)))
    cnr = np.sqrt(cr @ np.linalg.solve(hs_(x), cr))
    vals = []
    for k in range(int(40 * np.sqrt(th))):
        t *= 1 + 1 / (8 * np.sqrt(th))
        g = t * cr + gr_(x)
        x = x - np.linalg.solve(hs_(x), g)
        assert (hr - Gr @ x).min() > 0
        g = t * cr + gr_(x)
        assert np.sqrt(g @ np.linalg.solve(hs_(x), g)) <= 1 / 9 + 1e-9
        vals.append((cr @ x, t))
    lowest = vals[-1][0] - (41 / 36.0) * th / vals[-1][1]   # <= p_star
    # Proposition "A starting pair"(iii): the dual local norm of the cost
    # at any interior point is at most max - min of the cost on the set
    # (here min >= lowest, and max >= the cost at the first point)
    sample = rng.uniform(-1, 1, size=(4000, n))
    sample = sample[(hr - sample @ Gr.T).min(axis=1) > 0]
    for zz in sample[:50]:
        cz = np.sqrt(cr @ np.linalg.solve(hs_(zz), cr))
        assert cz <= np.abs(cr).sum() * 2 + 1e-9      # range on [-1,1]^n
        assert cz <= (cr @ zz) - lowest + 1e-9        # <= c.z - min
    for v, tt in vals:
        assert v - (41 / 36.0) * th / tt <= vals[-1][0] + 1e-9
        assert v >= lowest - 1e-9

# deformed cubes of Klee-Minty type: maximize x_N subject to
# 0 <= x_1 <= 1,  0.3 x_{j-1} <= x_j <= 1 - 0.3 x_{j-1}
tabkm = []
for N in (2, 4, 6, 8, 10, 12):
    Gk, hk = [], []
    for j in range(N):
        lo = np.zeros(N)
        lo[j] = -1.0
        up = np.zeros(N)
        up[j] = 1.0
        if j > 0:
            lo[j - 1] = 0.3
            up[j - 1] = 0.3
        Gk += [lo, up]
        hk += [0.0, 1.0]
    Gk, hk = np.array(Gk), np.array(hk)
    ck = np.zeros(N)
    ck[-1] = -1.0
    # optimal value: x = (0, ..., 0, 1) is feasible and x_N <= 1
    xo = np.zeros(N)
    xo[-1] = 1.0
    assert np.all(Gk @ xo <= hk + 1e-12)
    pk = -1.0
    th = float(2 * N)
    gr_ = lambda x: Gk.T @ (1 / (hk - Gk @ x))
    hs_ = lambda x: Gk.T @ (Gk / (hk - Gk @ x)[:, None] ** 2)
    x = np.full(N, 0.5)
    assert (hk - Gk @ x).min() > 0
    # on the cube every slack is at most 1, so the barrier is >= 0, and at
    # the start it equals 2 log 2 + 2 (N - 1) log(1 / 0.35)
    Fk = lambda z: -np.log(hk - Gk @ z).sum()
    Fstart = Fk(x)
    assert abs(Fstart - (2 * np.log(2) + 2 * (N - 1) * np.log(1 / 0.35))) < 1e-12
    for _ in range(2000):
        z = rng.uniform(0, 1, size=N)
        if (hk - Gk @ z).min() > 0:
            assert (hk - Gk @ z).max() <= 1 and Fk(z) >= 0
    nc_ = 0
    while True:
        g = gr_(x)
        d = -np.linalg.solve(hs_(x), g)
        dl = np.sqrt(-g @ d)
        if dl < 1e-10:
            break
        x = x + d / (1 + dl) if dl >= 0.25 else x + d
        nc_ += 1
        assert nc_ < 500
    # proved bound on the steps to a decrement <= 1/18 (starting pair)
    cbound = int(np.ceil((Fstart - Fk(x)) / omega(0.25))) + 2
    assert nc_ <= cbound + 4          # the run goes on to 1e-10
    assert cbound <= 79 * N
    # the dual local norm of c at the centre is at most max - min of the
    # cost on the cube, which is 1 (x_N ranges over [0, 1])
    assert np.sqrt(ck @ np.linalg.solve(hs_(x), ck)) <= 1.0
    tk0 = 1 / (18 * np.sqrt(ck @ np.linalg.solve(hs_(x), ck)))
    t, k = tk0, 0
    while (41 / 36.0) * th / t > EPS:
        t *= 1 + 1 / (8 * np.sqrt(th))
        x = x - np.linalg.solve(hs_(x), t * ck + gr_(x))
        k += 1
        assert (hk - Gk @ x).min() > 0
        g = t * ck + gr_(x)
        assert np.sqrt(g @ np.linalg.solve(hs_(x), g)) <= 1 / 9 + 1e-9
        assert 0 <= ck @ x - pk + 1e-12 <= (41 / 36.0) * th / t + 1e-12
    Nb = int(np.ceil((8 * np.sqrt(th) + 1)
                     * np.log(41 * th / (36 * tk0 * EPS))))
    assert k <= Nb
    # bound that uses t_0 >= 1/18 only (no quantity computed in the run)
    Nu = int(np.ceil((8 * np.sqrt(th) + 1) * np.log(41 * th / (2 * EPS))))
    assert Nb <= Nu
    tabkm.append("$%d$ & $%d$ & $%d$ & $%d$ & $%d$ & $%d$ & $%d$"
                 % (N, 2 * N, nc_, cbound, k, Nb, 2 ** N - 1))
mac["intkmtable"] = " \\\\\n".join(tabkm)

out = ["%% Generated by tools/%s -- do not edit by hand." % SCRIPT]
for name, val in mac.items():
    out.append("\\newcommand{\\%s}{%s}" % (name, val))
open(OUT + "interior-data.tex", "w").write("\n".join(out) + "\n")
print("wrote interior-data.tex and the interior-*.dat files")
