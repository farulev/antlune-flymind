"""
Numba-accelerated drop-in kernels for celegans-sim hot loops (exact same math, zero physics shortcuts).
"""
import math
import numpy as np
from numba import njit


@njit(cache=True, nogil=True)
def fast_drag_matrix(u, nvec, rho, mask_rho, mask_sqrt, rho_max_off, l, C_T, C_N):
    n = u.shape[0]
    P = nvec @ u.T
    Q = nvec @ nvec.T
    A = P * mask_rho
    B = Q * mask_rho
    A_s = P * mask_sqrt
    B_s = Q * mask_sqrt

    D = np.zeros((n + 2, n + 2), dtype=np.float64)

    # translation / translation
    ur = np.empty_like(u)
    nr = np.empty_like(nvec)
    for i in range(n):
        ri = rho[i]
        ur[i, 0] = u[i, 0] * ri
        ur[i, 1] = u[i, 1] * ri
        nr[i, 0] = nvec[i, 0] * ri
        nr[i, 1] = nvec[i, 1] * ri
    D[:2, :2] = l * (C_T * (ur.T @ u) + C_N * (nr.T @ nvec))

    # translation / rotation
    cross = (l * l) * (C_T * (A @ u) + C_N * (B @ nvec) + 0.5 * C_N * nr)
    for i in range(n):
        c0 = cross[i, 0]
        c1 = cross[i, 1]
        D[0, 2 + i] = c0
        D[1, 2 + i] = c1
        D[2 + i, 0] = c0
        D[2 + i, 1] = c1

    # rotation / rotation
    tt = C_T * (A_s @ A_s.T) + C_N * (B_s @ B_s.T)
    l3 = l * l * l
    for i in range(n):
        for j in range(n):
            v = tt[i, j] + C_N * 0.5 * Q[i, j] * rho_max_off[i, j]
            if i == j:
                v += C_N * rho[i] / 3.0
            D[2 + i, 2 + j] = l3 * v
    return D


@njit(cache=True, nogil=True)
def fast_nervous_core(
    V, s, a, D_arr, I_total,
    G_syn, GE_syn, G_gap,
    g_leak, E_leak, gap_total, g_adapt, g_ca, ca_vhalf, k_vhalf, V_th, C_nF,
    ca_slope, k_slope, E_K, E_Ca, E_inh, E_exc, beta, a_rise, a_decay,
    adapt_decay, recover, use, dt, gap_iters, v_lo, v_hi,
    any_depress, has_g_mod, g_mod, has_g_exc, g_exc, has_g_inh, g_inh
):
    N = V.shape[0]
    release = np.empty(N, dtype=np.float64)
    if any_depress:
        for i in range(N):
            release[i] = s[i] * D_arr[i]
    else:
        for i in range(N):
            release[i] = s[i]

    gs = G_syn @ release
    Es = GE_syn @ release

    g_tot = np.empty(N, dtype=np.float64)
    fixed = np.empty(N, dtype=np.float64)
    decay = np.empty(N, dtype=np.float64)
    for i in range(N):
        vi = V[i]
        g_ad = g_adapt[i] * a[i]
        g_c = g_ca[i] * 0.5 * (1.0 + math.tanh((vi - ca_vhalf[i]) / ca_slope))
        gt = g_leak[i] + gap_total[i] + gs[i] + g_ad + g_c
        fx = g_leak[i] * E_leak[i] + Es[i] + g_ad * E_K + g_c * E_Ca + I_total[i]
        if has_g_mod:
            gm = g_mod[i]
            gt += gm
            fx += gm * E_inh
        if has_g_exc:
            ge = g_exc[i]
            gt += ge
            fx += ge * E_exc
        if has_g_inh:
            gi = g_inh[i]
            gt += gi
            fx += gi * E_inh
        g_tot[i] = gt
        fixed[i] = fx
        decay[i] = math.exp(-gt * dt / C_nF[i])

    V_new = V.copy()
    for _ in range(gap_iters):
        gv = G_gap @ V_new
        for i in range(N):
            v_inf = (fixed[i] + gv[i]) / g_tot[i]
            V_new[i] = v_inf + (V[i] - v_inf) * decay[i]

    V_out = np.empty(N, dtype=np.float64)
    s_out = np.empty(N, dtype=np.float64)
    a_out = np.empty(N, dtype=np.float64)
    D_out = D_arr.copy()

    for i in range(N):
        vn = V_new[i]
        if vn < v_lo:
            vn = v_lo
        elif vn > v_hi:
            vn = v_hi
        V_out[i] = vn

        vi = V[i]
        x = beta * (vi - V_th[i])
        if x >= 0.0:
            phi = 1.0 / (1.0 + math.exp(-x))
        else:
            ex = math.exp(x)
            phi = ex / (1.0 + ex)

        n_inf = 0.5 * (1.0 + math.tanh((vi - k_vhalf[i]) / k_slope))
        a_out[i] = n_inf + (a[i] - n_inf) * adapt_decay[i]

        rise = a_rise * phi
        rate = rise + a_decay
        s_inf = (rise / rate) if rate > 0.0 else 0.0
        s_out[i] = s_inf + (s[i] - s_inf) * math.exp(-rate * dt)

        if any_depress:
            d_rate = recover[i] + use[i] * phi
            if d_rate > 0.0:
                d_inf = recover[i] / d_rate
                D_out[i] = d_inf + (D_arr[i] - d_inf) * math.exp(-d_rate * dt)

    return V_out, s_out, a_out, D_out


def unwrap_immutable_arrays(obj, _seen=None):
    """Replace _ImmutableArray subclasses with plain read-only ndarray views (zero __array_ufunc__ overhead)."""
    if _seen is None:
        _seen = set()
    oid = id(obj)
    if oid in _seen:
        return
    _seen.add(oid)
    d = getattr(obj, "__dict__", None)
    if not isinstance(d, dict):
        return
    for k, v in list(d.items()):
        if isinstance(v, np.ndarray) and type(v) is not np.ndarray:
            try:
                d[k] = v.view(np.ndarray)
            except Exception:
                pass
        elif hasattr(v, "__dict__") and not isinstance(v, type):
            if type(v).__module__.startswith("worm."):
                unwrap_immutable_arrays(v, _seen)


def install_fast_kernels(sim):
    """Attach Numba-accelerated kernels to one celegans-sim Simulation instance."""
    unwrap_immutable_arrays(sim)

    # 1. Fast _drag_matrix on body
    body = sim.body
    rho = np.ascontiguousarray(body.rho, dtype=np.float64)
    mask_rho = np.ascontiguousarray(body._mask_rho, dtype=np.float64)
    mask_sqrt = np.ascontiguousarray(body._mask_sqrt, dtype=np.float64)
    rho_max_off = np.ascontiguousarray(body._rho_max_off, dtype=np.float64)

    def _fast_drag(u, nvec):
        return fast_drag_matrix(
            np.ascontiguousarray(u, dtype=np.float64),
            np.ascontiguousarray(nvec, dtype=np.float64),
            rho, mask_rho, mask_sqrt, rho_max_off,
            float(body.l), float(body.medium.c_tangential), float(body.medium.c_normal),
        )
    body._drag_matrix = _fast_drag

    # 2. Fast nervous.step (when no neurons are ablated; falls back cleanly if ablated)
    nerv = sim.nervous
    orig_step = nerv.step
    G_syn = np.ascontiguousarray(nerv.G_syn, dtype=np.float64)
    GE_syn = np.ascontiguousarray(nerv.GE_syn, dtype=np.float64)
    G_gap = np.ascontiguousarray(nerv.G_gap, dtype=np.float64)
    g_leak = np.ascontiguousarray(np.broadcast_to(nerv.g_leak, nerv.V.shape), dtype=np.float64)
    E_leak_arr = np.ascontiguousarray(np.broadcast_to(nerv.E_leak, nerv.V.shape), dtype=np.float64)
    gap_total = np.ascontiguousarray(nerv.gap_total, dtype=np.float64)
    g_adapt = np.ascontiguousarray(nerv.g_adapt, dtype=np.float64)
    g_ca = np.ascontiguousarray(nerv.g_ca, dtype=np.float64)
    ca_vhalf = np.ascontiguousarray(nerv.ca_vhalf, dtype=np.float64)
    k_vhalf = np.ascontiguousarray(nerv.k_vhalf, dtype=np.float64)
    V_th = np.ascontiguousarray(nerv.V_th, dtype=np.float64)
    C_nF = np.ascontiguousarray(np.broadcast_to(nerv._C_nF, nerv.V.shape), dtype=np.float64)
    adapt_decay_arr = np.ascontiguousarray(np.broadcast_to(nerv._adapt_decay, nerv.V.shape), dtype=np.float64)
    recover_arr = np.ascontiguousarray(np.broadcast_to(nerv._recover, nerv.V.shape), dtype=np.float64)
    use_arr = np.ascontiguousarray(np.broadcast_to(nerv._use, nerv.V.shape), dtype=np.float64)
    dummy = np.zeros(nerv.V.shape[0], dtype=np.float64)

    def _fast_nervous_step(I_ext=None, g_mod=None, g_exc=None, E_exc=0.0, g_inh=None):
        if nerv._any_dead:
            return orig_step(I_ext=I_ext, g_mod=g_mod, g_exc=g_exc, E_exc=E_exc, g_inh=g_inh)
        p = nerv.p
        nerv.I_noise *= nerv._noise_decay
        nerv.I_noise += nerv._noise_kick * nerv.rng.standard_normal(nerv.V.shape)
        I_tot = nerv.I_noise if I_ext is None else (nerv.I_noise + I_ext)
        V_out, s_out, a_out, D_out = fast_nervous_core(
            nerv.V, nerv.s, nerv.a, nerv.D, I_tot,
            G_syn, GE_syn, G_gap,
            g_leak, E_leak_arr, gap_total, g_adapt, g_ca, ca_vhalf, k_vhalf, V_th, C_nF,
            float(p.ca_slope), float(p.k_slope), float(p.E_K), float(p.E_Ca),
            float(p.E_inh), float(E_exc), float(p.beta), float(p.a_rise), float(p.a_decay),
            adapt_decay_arr, recover_arr, use_arr,
            float(nerv.dt), int(nerv.gap_iters), float(p.v_clamp[0]), float(p.v_clamp[1]),
            bool(nerv._any_depress),
            g_mod is not None, dummy if g_mod is None else np.ascontiguousarray(g_mod, dtype=np.float64),
            g_exc is not None, dummy if g_exc is None else np.ascontiguousarray(g_exc, dtype=np.float64),
            g_inh is not None, dummy if g_inh is None else np.ascontiguousarray(g_inh, dtype=np.float64),
        )
        nerv.V = V_out
        nerv.s = s_out
        nerv.a = a_out
        nerv.D = D_out
        nerv.t += nerv.dt

    nerv.step = _fast_nervous_step
