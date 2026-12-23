#!/usr/bin/env -S uv run --with numpy --with scipy python3
"""
Runnable 1D Transonic Shock-Boundary-Layer Interaction (SBLI) CFD Lab
Demonstrating J. P. Singh (2001) Acta Mechanica 151, 245-253.

Solves a coupled 3-field finite-volume PDE on a stretched 1D grid x in [0, 1]:
  u(x,t): transonic velocity (M - 1) forming a sharp normal shock captured with
          Jameson-Schmidt-Turkel (JST) 2nd/4th-order scalar dissipation.
  b(x,t): boundary-layer separation driven by the shock adverse pressure gradient (-du/dx),
          convected downstream toward the trailing edge.
  q(x,t): upstream-propagating acoustic feedback wave (Lee 1990) altering shock position.

This script computes the linear-stability tables shown in docs/buffet-hopf-lab.html. For the steady
state W* at each alpha it asks when a small disturbance starts to grow under:
  - the true dynamics                dW/dt = R(W)            (eigenvalues of J)
  - local time stepping (LTS)        dW/dtau = P R(W)        (eigenvalues of P J)
  - the full accelerated cycle       RK5 + LTS + IRS + 2-level FAS multigrid (spectral radius)
  - a fully coupled implicit step    (I - dt P J)^-1         (spectral radius, by CFL)
The time-marching comparison, including the decoupled implicit solver, runs in the browser lab.

What the tables show, for this 1D model only:
  - With uniform cells between the shock and the trailing edge, LTS moves onset by only +0.034 deg.
    P is constant there by construction, so this is a baseline and not evidence about other grids.
  - Stretching the cells inside that region moves the LTS onset by a degree or more, in either
    direction, while the true onset stays near 4.8 deg.
  - A coupled implicit solver at large CFL damps the growing mode and converges to the steady
    state past onset, so it does not see buffet at all.
"""

import json
import os
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # one thread per worker process

import numpy as np
from scipy.linalg import eigvals, solve_banded


ALPHAS = np.round(np.arange(3.4, 6.41, 0.1), 1)
# Cell size at the trailing-edge end of the core divided by cell size at the shock end.
RATIOS = (1 / 3, 1 / 2.5, 1 / 2, 1 / 1.5, 1 / 1.25, 1 / 1.1, 1.0, 1.1, 1.25, 1.5, 2.0, 2.5, 3.0)
IMPLICIT_CFLS = (1.3, 2.0, 3.0, 4.0, 6.0, 10.0, 20.0, 50.0)


def make_grid(n=64, mode="airfoil", ratio=1.0):
    """mode="airfoil": far-field stretching is fixed; `ratio` grades the core x in [0.30, 0.70].
    mode="bad_stretch": sinh clustering at x = 0.5 over the whole domain (`ratio` unused)."""
    if mode == "airfoil":
        n_ff = n // 4
        n_mid = n - 2 * n_ff
        x_mid = np.linspace(0.0, 1.0, n_mid + 1)
        if abs(ratio - 1.0) > 1e-9:
            x_mid = (ratio ** x_mid - 1.0) / (ratio - 1.0)
        x_mid = 0.30 + 0.40 * x_mid
        t = np.linspace(0.0, 1.0, n_ff + 1)
        s_ff = 0.30 * (0.28 * t + 0.72 * (t ** 2.6))
        x_left = 0.30 - s_ff[::-1]
        x_right = 0.70 + s_ff
        xf = np.concatenate([x_left[:-1], x_mid, x_right[1:]])
    else:
        xi = np.linspace(-1.0, 1.0, n + 1)
        s = np.sinh(2.6 * xi) / np.sinh(2.6)
        xf = 0.5 * (s + 1.0)
    dx = np.diff(xf)
    xc = 0.5 * (xf[:-1] + xf[1:])
    return xc, dx, xf


def make_model(n=64, mode="airfoil", ratio=1.0):
    xc, dx, xf = make_grid(n=n, mode=mode, ratio=ratio)
    return {
        "n": n,
        "mode": mode,
        "xc": xc,
        "dx": dx,
        "xf": xf,
        "k2": 0.45,
        "k4": 0.015,
        "nu_u": 0.0080,
        "nu_b": 0.0028,
        "nu_q": 0.0028,
        "c_A": 0.65,
        "c_b": 0.42,
        "c_a": 0.52,
    }


def smooth_abs(x, eps=1e-4):
    return np.sqrt(x * x + eps * eps)


def softplus(z, beta=1.0):
    bz = beta * z
    return (np.maximum(bz, 0.0) + np.log1p(np.exp(-np.abs(bz)))) / beta


def compute_residual(W, alpha, m):
    n = m["n"]
    dx = m["dx"]
    xc = m["xc"]
    u = W[0:n]
    b = W[n:2 * n]
    q = W[2 * n:3 * n]

    u_L = 0.96 + 0.055 * (alpha - 4.0)
    u_R = -0.58

    u_p = np.empty(n + 2)
    u_p[1:-1] = u
    u_p[0] = 2.0 * u_L - u[0]
    u_p[-1] = 2.0 * u_R - u[-1]

    b_p = np.empty(n + 2)
    b_p[1:-1] = b
    b_p[0] = 0.0
    b_p[-1] = b[-1]

    q_p = np.empty(n + 2)
    q_p[1:-1] = q
    q_p[0] = q[0]
    q_p[-1] = 0.0

    # 1. Transonic shock equation with JST 2nd/4th-order scalar dissipation
    f_avg = 0.25 * (u_p[:-1] ** 2 + u_p[1:] ** 2)
    u_pp = np.pad(u_p, 1, mode="edge")
    d2 = u_pp[2:] - 2.0 * u_pp[1:-1] + u_pp[:-2]
    sensor = smooth_abs(d2, 1e-3) / (
        smooth_abs(u_pp[2:], 1e-3) + 2.0 * smooth_abs(u_pp[1:-1], 1e-3) + smooth_abs(u_pp[:-2], 1e-3) + 0.18
    )
    lam_f = 0.5 * (smooth_abs(u_p[:-1], 1e-3) + smooth_abs(u_p[1:], 1e-3)) + 0.28
    eps2 = m["k2"] * 0.5 * (sensor[:-1] + sensor[1:])
    eps4 = 0.5 * (m["k4"] - 0.5 * eps2 + smooth_abs(m["k4"] - 0.5 * eps2, 1e-4))

    du1 = u_p[1:] - u_p[:-1]
    du3 = u_pp[3:] - 3.0 * u_pp[2:-1] + 3.0 * u_pp[1:-2] - u_pp[:-3]
    d_jst = lam_f * (eps2 * du1 - eps4 * du3)

    flux_u = f_avg - d_jst
    conv_u = -(flux_u[1:] - flux_u[:-1]) / dx

    dx_p = np.pad(dx, 1, mode="edge")
    dx_L = 0.5 * (dx_p[:-2] + dx_p[1:-1])
    dx_R = 0.5 * (dx_p[1:-1] + dx_p[2:])
    visc_u = m["nu_u"] * ((u_p[2:] - u) / dx_R - (u - u_p[:-2]) / dx_L) / dx

    ru = conv_u + visc_u - m["c_A"] * u - 1.32 * q

    # 2. Boundary-layer separation bubble b(x, t)
    neg_du = -(u_p[2:] - u_p[:-2]) / (dx_L + dx_R)
    apg = np.tanh(0.18 * softplus(neg_du - 1.8, beta=1.0)) * 4.5
    aft_suscept = np.exp(6.5 * (xc - 0.45)) * np.exp(-((xc - 0.50) / 0.24) ** 2)
    gain_a = 0.24 * (1.0 + 1.25 * softplus(alpha - 3.6, beta=2.5))

    adv_b = -m["c_b"] * (b - b_p[:-2]) / dx_L
    visc_b = m["nu_b"] * ((b_p[2:] - b) / dx_R - (b - b_p[:-2]) / dx_L) / dx
    rb = adv_b + visc_b + gain_a * aft_suscept * apg - 0.16 * b - 0.35 * b * b * b

    # 3. Upstream acoustic feedback wave q(x, t) (Lee 1990)
    adv_q = +m["c_a"] * (q_p[2:] - q) / dx_R
    visc_q = m["nu_q"] * ((q_p[2:] - q) / dx_R - (q - q_p[:-2]) / dx_L) / dx
    w_te = np.exp(-((xc - 0.62) / 0.07) ** 2)
    rq = adv_q + visc_q + 6.4 * w_te * b - 0.18 * q

    return np.concatenate([ru, rb, rq])


def compute_jacobian(W, alpha, m, eps=1e-6):
    n3 = len(W)
    r0 = compute_residual(W, alpha, m)
    J = np.zeros((n3, n3))
    for k in range(n3):
        Wp = W.copy()
        Wp[k] += eps
        J[:, k] = (compute_residual(Wp, alpha, m) - r0) / eps
    return J


def local_dt(W, m, cfl=1.3):
    n = m["n"]
    dx = m["dx"]
    u = W[:n]
    lam = np.maximum(np.abs(u) + 0.65, 0.85)
    dt_conv = dx / lam
    dt_diff = 0.26 * dx * dx / m["nu_u"]
    dt_cell = cfl * np.minimum(dt_conv, dt_diff)
    return np.concatenate([dt_cell, dt_cell, dt_cell])


def apply_irs(res, n, eps_irs=0.5):
    if eps_irs <= 0:
        return res
    ab = np.zeros((3, n))
    ab[0, 1:] = -eps_irs
    ab[1, :] = 1.0 + 2.0 * eps_irs
    ab[2, :-1] = -eps_irs
    out = np.empty_like(res)
    for k in range(3):
        out[k * n:(k + 1) * n] = solve_banded((1, 1), ab, res[k * n:(k + 1) * n])
    return out


def rk5_step(W, alpha, m, dt_vec, eps_irs=0.0):
    rk_a = (0.25, 1.0 / 6.0, 0.375, 0.5, 1.0)
    W0 = W.copy()
    Wm = W.copy()
    for a_m in rk_a:
        r = compute_residual(Wm, alpha, m)
        if eps_irs > 0.0:
            r = apply_irs(r, m["n"], eps_irs)
        Wm = W0 + a_m * dt_vec * r
    return Wm


def fas_mg_cycle(W, alpha, m, mc, dt_vec, eps_irs=0.5):
    n = m["n"]
    nc = mc["n"]
    dx = m["dx"]
    w = rk5_step(W, alpha, m, dt_vec, eps_irs=eps_irs)
    r_fine = compute_residual(w, alpha, m)

    def restrict_f(arr):
        return (arr[0::2] * dx[0::2] + arr[1::2] * dx[1::2]) / (dx[0::2] + dx[1::2])

    wc0 = np.concatenate([restrict_f(w[:n]), restrict_f(w[n:2 * n]), restrict_f(w[2 * n:])])
    rc_f = np.concatenate([restrict_f(r_fine[:n]), restrict_f(r_fine[n:2 * n]), restrict_f(r_fine[2 * n:])])
    forcing = rc_f - compute_residual(wc0, alpha, mc)

    wc = wc0.copy()
    dt_c = local_dt(wc, mc, cfl=1.4)
    rk_a = (0.25, 1.0 / 6.0, 0.375, 0.5, 1.0)
    for _ in range(2):
        w_st = wc.copy()
        for a_m in rk_a:
            rc = compute_residual(wc, alpha, mc) + forcing
            rc = apply_irs(rc, nc, eps_irs=0.4)
            wc = w_st + a_m * dt_c * rc

    corr_c = wc - wc0

    def prolong_f(arr_c):
        out = np.empty(n)
        out[0::2] = arr_c
        out[1::2] = arr_c
        sm = out.copy()
        sm[1:-1] = 0.25 * out[:-2] + 0.5 * out[1:-1] + 0.25 * out[2:]
        return sm

    corr_f = np.concatenate([prolong_f(corr_c[:nc]), prolong_f(corr_c[nc:2 * nc]), prolong_f(corr_c[2 * nc:])])
    w = w + 0.65 * corr_f
    w = rk5_step(w, alpha, m, dt_vec, eps_irs=eps_irs)
    return w


def find_steady_newton(W0, alpha, m, max_iter=35):
    W = W0.copy()
    for _ in range(max_iter):
        r = compute_residual(W, alpha, m)
        nrm = np.linalg.norm(r, np.inf)
        if nrm < 1e-9:
            return W, True
        J = compute_jacobian(W, alpha, m)
        dW = np.linalg.solve(J, -r)
        step = 1.0
        for _ls in range(10):
            W_try = W + step * dW
            if np.linalg.norm(compute_residual(W_try, alpha, m), np.inf) < nrm:
                W = W_try
                break
            step *= 0.5
        else:
            W = W + 0.1 * dW
    return W, np.linalg.norm(compute_residual(W, alpha, m), np.inf) < 1e-7


def lift_proxy(W, m):
    n = m["n"]
    return 0.58 + 0.55 * np.sum(W[:n] * m["dx"])


def shock_pos(u, xc):
    idx = np.where((u[:-1] >= 0) & (u[1:] < 0))[0]
    if len(idx) == 0:
        return float("nan")
    i = idx[0]
    return float(xc[i] + (u[i] / (u[i] - u[i + 1] + 1e-12)) * (xc[i + 1] - xc[i]))


def steady_branch(m, alphas):
    """Steady states W*(alpha) by Newton continuation; valid whether or not W* is stable."""
    n = m["n"]
    W = np.concatenate([0.75 * np.tanh((0.46 - m["xc"]) / 0.05), np.zeros(n), np.zeros(n)])
    for _ in range(700):
        W = rk5_step(W, alphas[0], m, local_dt(W, m, cfl=1.2), eps_irs=0.4)
    states = []
    for a in alphas:
        W, ok = find_steady_newton(W, a, m)
        if not ok:
            raise RuntimeError(f"Newton failed at alpha={a} on grid {m['mode']}")
        states.append(W)
    return states


def onset(alphas, growth):
    """First upward zero crossing, linearly interpolated. None if outside the range."""
    for k in range(len(alphas) - 1):
        if growth[k] < 0.0 <= growth[k + 1]:
            f = growth[k] / (growth[k] - growth[k + 1])
            return round(float(alphas[k] + f * (alphas[k + 1] - alphas[k])), 3)
    return None


def cycle_growth(W, a, m, mc, eps=1e-6):
    """Spectral radius minus 1 of one full multigrid cycle linearized about W."""
    def cycle(X):
        return fas_mg_cycle(X, a, m, mc, local_dt(X, m, cfl=1.6))

    base = cycle(W)
    G = np.empty((len(W), len(W)))
    for k in range(len(W)):
        Wp = W.copy()
        Wp[k] += eps
        G[:, k] = (cycle(Wp) - base) / eps
    return float(np.abs(eigvals(G)).max() - 1.0)


def full_cycle_onset(states, m, mc):
    """Bisect the alpha table for the full-cycle onset (each evaluation is expensive)."""
    lo, hi = 0, len(ALPHAS) - 1
    g_lo, g_hi = (cycle_growth(states[k], ALPHAS[k], m, mc) for k in (lo, hi))
    if g_lo >= 0.0 or g_hi < 0.0:
        return None
    while hi - lo > 1:
        mid = (lo + hi) // 2
        g = cycle_growth(states[mid], ALPHAS[mid], m, mc)
        if g < 0.0:
            lo, g_lo = mid, g
        else:
            hi, g_hi = mid, g
    return onset(ALPHAS[[lo, hi]], [g_lo, g_hi])


def grid_table(spec):
    mode, ratio = spec
    m = make_model(64, mode, ratio)
    mc = make_model(32, mode, ratio)
    n = m["n"]
    core = (m["xc"] > 0.30) & (m["xc"] < 0.70)
    states = steady_branch(m, ALPHAS)
    re_true, re_lts = [], []
    for a, W in zip(ALPHAS, states):
        J = compute_jacobian(W, a, m)
        dt_vec = local_dt(W, m, cfl=1.3)
        re_true.append(round(float(eigvals(J).real.max()), 4))
        re_lts.append(round(float(eigvals((dt_vec / np.median(dt_vec))[:, None] * J).real.max()), 4))
    dt = local_dt(states[int(np.argmin(np.abs(ALPHAS - 4.8)))], m)[:n]
    return {
        "mode": mode,
        "ratio": round(ratio, 4),
        "dt_all": round(float(dt.max() / dt.min()), 1),
        "dt_core": round(float(dt[core].max() / dt[core].min()), 2),
        "onset_true": onset(ALPHAS, re_true),
        "onset_lts": onset(ALPHAS, re_lts),
        "onset_cycle": full_cycle_onset(states, m, mc),
        "re_true": re_true,
        "re_lts": re_lts,
    }


def implicit_table(alphas=(5.0, 5.4, 6.0)):
    """Growth per step of the fully coupled implicit solver on the uniform-core grid."""
    m = make_model(64)
    states = steady_branch(m, ALPHAS)
    out = {}
    for a in alphas:
        W = states[int(np.argmin(np.abs(ALPHAS - a)))]
        J = compute_jacobian(W, a, m)
        dt = local_dt(W, m, cfl=1.0)
        out[str(a)] = {
            str(c): round(float(np.abs(eigvals(np.linalg.inv(np.eye(len(W)) - (c * dt)[:, None] * J))).max() - 1.0), 4)
            for c in IMPLICIT_CFLS
        }
    return out


if __name__ == "__main__":
    specs = [("airfoil", r) for r in RATIOS] + [("bad_stretch", 1.0)]
    with ProcessPoolExecutor() as pool:
        implicit = pool.submit(implicit_table)
        grids = list(pool.map(grid_table, specs))
    print("EIG_DATA =", json.dumps({"alphas": ALPHAS.tolist(), "grids": grids}))
    print("IMPLICIT_GROWTH =", json.dumps(implicit.result()))
