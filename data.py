# -*- coding: utf-8 -*-
"""
data.py — составление данных (шаг 1). Ничего не знает о сетях и фильтрах.

1. Траектории одиночных целей: CV, CT, CA (разгон вдоль скорости или парабола), составные (виды C.KINDS).
   TrajSet — набор трасс с шумом и пропусками для обучения и проверки фильтра.
2. Сцены для отождествления: несколько целей (группы, пересечения) + датчик (σ, P_D, помехи).
   Сцена — словарь: T, N, targets [(s0, states [L, 4])], scans [(pts [J, 2], lab [J])], sigma, pd, dens.
   lab — номер цели или −1 (помеха). Строка истины NaN — нет данных о цели на этом обзоре (нет и отметки).
3. Реальные наборы: пересборка tracks_csv → сцены с периодом обзора T сцены (ADS-B: trajair, eglc;
   синтетические птицы по параметрам Col de la Croix), загрузка CSV.
4. Фиксированные наборы на диске: data/<профиль>/*.pkl.gz — все этапы читают одни и те же сцены.

Латинский гиперкуб (C.LHS): n трасс (сцен) — диапазон каждого параметра делится на n равных полос, в каждой
  полосе ровно одна трасса (сцена); сочетания параметров перемешаны. Параметры трассы: длина, ε_x, ε_y, T,
  скорость, курс, выбор режима, ω, a, тип CA, направление ускорения параболы, моменты начала и конца манёвра.
  Параметры сцены: обзоров, T, целей, σ, P_D, плотность помех, есть ли группа, разнос группы.
  Шум, пропуски, разбивка вида 6 на участки — случайные (это процесс, а не параметр ситуации).
При C.LHS = False — независимые равномерные розыгрыши.

Запуск:  python data.py           — все наборы текущего профиля в data/<профиль>/
"""
import glob, gzip, os, pickle, sys
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

import config as C


# ══════════════════════════════════════════════════════════════════
#  Латинский гиперкуб
# ══════════════════════════════════════════════════════════════════
def lhs(n, d, rng):
    """[n, d] в [0, 1): в каждом столбце ровно по одной точке в каждой из n полос."""
    from scipy.stats import qmc
    return qmc.LatinHypercube(d=d, seed=int(rng.integers(1 << 31))).random(n)


class _Draw:
    """Случайные величины трассы: из столбцов гиперкуба (если заданы) или из rng."""
    def __init__(self, rng, u=None): self.rng, self.u = rng, u
    def unit(self, col):
        return float(self.u[col]) if self.u is not None else float(self.rng.random())
    def uniform(self, lo, hi, col):
        return lo + (hi - lo)*self.u[col] if self.u is not None else float(self.rng.uniform(lo, hi))
    def integers(self, lo, hi, col):                     # [lo, hi)
        return lo + min(int(self.u[col]*(hi - lo)), hi - lo - 1) if self.u is not None else int(self.rng.integers(lo, hi))


# столбцы гиперкуба трассы
U_LEN, U_EX, U_EY, U_T, U_V, U_CRS, U_MODE, U_OM, U_AC, U_CATYPE, U_ANG, U_K1, U_K2 = range(13)
N_U = 13


# ══════════════════════════════════════════════════════════════════
#  Кинематика
# ══════════════════════════════════════════════════════════════════
def ct_F(omega, dt):
    th = omega*dt
    if abs(th) < 1e-8: a, b, c, s = dt, 0.0, 1.0, 0.0
    else: c, s = np.cos(th), np.sin(th); a, b = s/omega, (1.0 - c)/omega
    F = np.eye(4); F[0, 2] = a; F[0, 3] = -b; F[1, 2] = b; F[1, 3] = a; F[2, 2] = c; F[2, 3] = -s; F[3, 2] = s; F[3, 3] = c
    return F


def domega(v):
    """Предел |ω| для скорости v: N_MAX_G·g / v в пределах [DOMEGA_FLOOR, DOMEGA_CEIL]."""
    return np.clip(C.N_MAX_G*C.G/np.maximum(v, 1e-6), C.DOMEGA_FLOOR, C.DOMEGA_CEIL)


# ══════════════════════════════════════════════════════════════════
#  Набор трасс (обучение и проверка фильтра)
# ══════════════════════════════════════════════════════════════════
class TrajSet(Dataset):
    """n трасс вида kind (C.KINDS). Тензоры: EPS [n,2], Z [n,N,2], STATE [n,N,4], DT [n,N], OM [n,N], AC [n,N,2],
       OBS [n,N] (1 — отметка есть), lengths [n]. Элемент: (EPS, Z, STATE, DT, OM, AC, OBS, length).
       T — фиксированный период (иначе U(C.T_RANGE)); lhs — гиперкуб (None — C.LHS); gap — доля трасс с пропусками."""
    def __init__(self, n, n_lo=None, n_hi=None, ct_frac=None, ca_frac=None, om_max=None, a_max_g=None, kind=0,
                 seed=None, gap=0.0, T=None, lhs_=None, verbose=False):
        n_lo = C.LEN_RANGE[0] if n_lo is None else n_lo; n_hi = C.LEN_RANGE[1] if n_hi is None else n_hi
        ct_frac = C.CT_FRAC if ct_frac is None else ct_frac; ca_frac = C.CA_FRAC if ca_frac is None else ca_frac
        om_max = C.OM_MAX if om_max is None else om_max; a_max_g = C.A_MAX_G if a_max_g is None else a_max_g
        use_lhs = C.LHS if lhs_ is None else lhs_
        rng = np.random.default_rng(seed)
        Tlo, Thi = (T, T) if T is not None else C.T_RANGE
        U = lhs(n, N_U, rng) if use_lhs else None
        if U is None:                                      # независимые розыгрыши
            lengths = rng.integers(n_lo, n_hi + 1, size=n)
            eps_x = rng.uniform(*C.EPS_RANGE, n).astype(np.float32); eps_y = rng.uniform(*C.EPS_RANGE, n).astype(np.float32)
            Ts = rng.uniform(Tlo, Thi, n).astype(np.float32)
            v_abs = rng.uniform(*C.V_RANGE, n).astype(np.float32); course = rng.uniform(0, 2*np.pi, n).astype(np.float32)
        else:
            span = lambda c, lo, hi: (lo + (hi - lo)*U[:, c]).astype(np.float32)
            lengths = np.minimum(n_lo + (U[:, U_LEN]*(n_hi - n_lo + 1)).astype(int), n_hi)
            eps_x, eps_y = span(U_EX, *C.EPS_RANGE), span(U_EY, *C.EPS_RANGE)
            Ts = span(U_T, Tlo, Thi); v_abs = span(U_V, *C.V_RANGE); course = span(U_CRS, 0, 2*np.pi)
        vx = (v_abs*np.sin(course)).astype(np.float32); vy = (v_abs*np.cos(course)).astype(np.float32)
        Z = np.zeros((n, n_hi, 2), np.float32); ST = np.zeros((n, n_hi, 4), np.float32); DT = np.zeros((n, n_hi), np.float32)
        OM = np.zeros((n, n_hi), np.float32); AC = np.zeros((n, n_hi, 2), np.float32); OBS = np.ones((n, n_hi), np.float32)

        for i in range(n):
            L = int(lengths[i]); dt = float(Ts[i]); DT[i, :L] = dt; d = _Draw(rng, None if U is None else U[i])
            Sdet = np.zeros((L, 4)); omv = np.zeros(L, np.float32); acv = np.zeros((L, 2), np.float32)
            st = np.array([0.0, 0.0, vx[i], vy[i]], np.float64)

            def draw_omega():
                dw = min(float(domega(v_abs[i])), om_max)
                if dw <= 0: return 0.0
                om = d.uniform(-dw, dw, U_OM); cap = C.THETA_MAX_STEP/max(dt, 1e-6)
                return float(np.clip(om, -cap, cap))

            def draw_accel():
                return 0.0 if a_max_g <= 0 else float(d.uniform(-a_max_g, a_max_g, U_AC)*C.G)

            def run_ct(st, om, nsteps, idx):
                F = ct_F(om, dt)
                for _ in range(nsteps):
                    st = F@st; Sdet[idx] = st; omv[idx] = om; idx += 1
                return st, idx

            def run_ca(st, a, nsteps, idx):
                """Скорость не выходит за C.V_RANGE: дойдя до предела, цель летит прямо с постоянной скоростью
                   (ускорение и метка манёвра на этих обзорах — 0)."""
                vlo, vhi = C.V_RANGE
                if d.unit(U_CATYPE) < 0.5:                 # разгон / торможение вдоль курса
                    sp = np.hypot(st[2], st[3]); u = np.array([st[2], st[3]])/max(sp, 1e-9)
                    for _ in range(nsteps):
                        sp_new = min(max(sp + a*dt, vlo), vhi); a_eff = (sp_new - sp)/dt
                        pos = st[:2] + u*(0.5*(sp + sp_new))*dt
                        st = np.array([pos[0], pos[1], u[0]*sp_new, u[1]*sp_new]); sp = sp_new
                        Sdet[idx] = st; acv[idx] = u*a_eff; idx += 1
                else:                                      # парабола: постоянный вектор ускорения
                    ang = d.uniform(0, 2*np.pi, U_ANG); av = np.array([np.cos(ang), np.sin(ang)])*abs(a)
                    for _ in range(nsteps):
                        v_new = st[2:4] + av*dt
                        if not (vlo <= np.hypot(*v_new) <= vhi): av = np.zeros(2); v_new = st[2:4]   # предел — дальше прямо
                        pos = st[:2] + st[2:4]*dt + 0.5*av*dt*dt
                        st = np.array([pos[0], pos[1], v_new[0], v_new[1]]); Sdet[idx] = st; acv[idx] = av; idx += 1
                return st, idx

            if kind == 0:
                u = d.unit(U_MODE)
                if u < ct_frac and om_max > 0: run_ct(st, draw_omega(), L, 0)
                elif u < ct_frac + ca_frac and a_max_g > 0: run_ca(st, draw_accel(), L, 0)
                else: run_ct(st, 0.0, L, 0)
            elif kind in (1, 2):
                kp = d.integers(max(1, L//4), max(2, 3*L//4), U_K1)
                st, idx = run_ct(st, 0.0, kp, 0)
                if kind == 1: run_ct(st, draw_omega(), L - kp, idx)
                else: run_ca(st, draw_accel(), L - kp, idx)
            elif kind in (3, 4):
                k1 = d.integers(max(1, L//5), max(2, 2*L//5), U_K1)
                k2 = d.integers(k1 + 1, max(k1 + 2, 4*L//5), U_K2)
                st, idx = run_ct(st, 0.0, k1, 0)
                if kind == 3: st, idx = run_ct(st, draw_omega(), k2 - k1, idx)
                else: st, idx = run_ca(st, draw_accel(), k2 - k1, idx)
                run_ct(st, 0.0, L - k2, idx)
            else:                                          # 6: два манёвра (CT и CA) через участки CV
                b = sorted(rng.choice(range(2, L - 1), size=4, replace=False))
                seglens = [b[0], b[1] - b[0], b[2] - b[1], b[3] - b[2], L - b[3]]
                man = [("ct", draw_omega()), ("ca", draw_accel())]
                if rng.random() < 0.5: man = man[::-1]
                idx = 0
                for (typ, par), sl in zip([("ct", 0.0), man[0], ("ct", 0.0), man[1], ("ct", 0.0)], seglens):
                    st, idx = run_ct(st, par, sl, idx) if typ == "ct" else run_ca(st, par, sl, idx)
            ST[i, :L] = Sdet; OM[i, :L] = omv; AC[i, :L] = acv
            Z[i, :L] = Sdet[:, :2] + rng.normal(0, 1, (L, 2))*np.array([eps_x[i], eps_y[i]])
            if gap > 0 and rng.random() < gap:             # пропуски: после WARMUP, не больше MAX_GAP подряд
                run = 0
                for kk in range(C.WARMUP, L):
                    if rng.random() < C.GAP_PROB and run < C.MAX_GAP: OBS[i, kk] = 0.; run += 1
                    else: run = 0

        self.EPS = torch.from_numpy(np.stack([eps_x, eps_y], 1).astype(np.float32)); self.Z = torch.from_numpy(Z)
        self.STATE = torch.from_numpy(ST); self.DT = torch.from_numpy(DT)
        self.OM = torch.from_numpy(OM); self.AC = torch.from_numpy(AC); self.OBS = torch.from_numpy(OBS)
        self.lengths = torch.tensor(lengths, dtype=torch.long)
        if verbose:
            print(f"  трасс: {n}, N∈[{n_lo},{n_hi}], CT={ct_frac:.0%} CA={ca_frac:.0%}, |ω|≤{om_max:.2f}, "
                  f"a≤{a_max_g:g}g, {C.KINDS[kind]}, T={'%.2f' % T if T is not None else C.T_RANGE}, гиперкуб: {use_lhs}")

    def __len__(self): return len(self.EPS)
    def __getitem__(self, i):
        return (self.EPS[i], self.Z[i], self.STATE[i], self.DT[i], self.OM[i], self.AC[i], self.OBS[i], self.lengths[i])


def make_mixed(n, n_lo=None, n_hi=None, ct_frac=None, ca_frac=None, om_max=None, a_max_g=None, kinds=0, seed=None,
               gap=0.0, **kw):
    """kinds — вид или словарь {вид: доля}; для словаря наборы по видам склеиваются в один"""
    if not isinstance(kinds, dict):
        return TrajSet(n, n_lo, n_hi, ct_frac, ca_frac, om_max, a_max_g, kinds, seed=seed, gap=gap, **kw)
    parts = [TrajSet(int(round(fr*n)), n_lo, n_hi, ct_frac, ca_frac, om_max, a_max_g, k,
                     seed=(None if seed is None else seed + 97*q), gap=gap, **kw)
             for q, (k, fr) in enumerate(kinds.items()) if int(round(fr*n)) > 0]
    ds = parts[0]
    for a in ("EPS", "Z", "STATE", "DT", "OM", "AC", "OBS", "lengths"):
        setattr(ds, a, torch.cat([getattr(p, a) for p in parts], 0))
    return ds


# ══════════════════════════════════════════════════════════════════
#  Сцены: истина
# ══════════════════════════════════════════════════════════════════
# столбцы гиперкуба сцены
S_N, S_T, S_K, S_SIG, S_PD, S_DENS, S_GRP, S_SEP = range(8)
N_S = 8


def _gen(n, kind, T, n_lo, n_hi, seed, use_lhs):
    ds = TrajSet(n, n_lo, n_hi, kind=kind, seed=seed, T=T, lhs_=use_lhs)
    return [ds.STATE[i, :int(ds.lengths[i])].numpy().astype(np.float64) for i in range(n)]


def synth_truth(rng, u=None):
    """Истина сцены. u — строка гиперкуба сцены (None — независимые розыгрыши)."""
    lin = lambda c, lo, hi: lo + (hi - lo)*u[c]
    pick = lambda c, lo, hi: lo + min(int(u[c]*(hi - lo + 1)), hi - lo)          # целое в [lo, hi]
    if u is None:
        N = int(rng.integers(C.N_SCANS[0], C.N_SCANS[1] + 1)); T = float(rng.uniform(*C.T_RANGE))
        K = int(rng.integers(C.N_TGT[0], C.N_TGT[1] + 1))
    else:
        N, T, K = pick(S_N, *C.N_SCANS), float(lin(S_T, *C.T_RANGE)), pick(S_K, *C.N_TGT)
    kinds = rng.choice(list(C.MIX), size=K, p=np.array(list(C.MIX.values()))/sum(C.MIX.values()))
    n_lo = min(C.TGT_LEN_MIN, N); tracks = [None]*K
    for tr in np.unique(kinds):
        idx = np.where(kinds == tr)[0]
        for i, s in zip(idx, _gen(len(idx), int(tr), T, n_lo, N, int(rng.integers(1 << 30)), u is not None)): tracks[i] = s
    targets = []; i0 = 0
    grp = (rng.random() < C.P_GROUP) if u is None else (u[S_GRP] < C.P_GROUP)
    if K >= 2 and grp:                                     # группа: одна траектория, копии рядом поперёк курса
        g = int(rng.integers(C.GROUP_N[0], min(C.GROUP_N[1], K) + 1)); base = tracks[0]
        s0 = int(rng.integers(0, N - len(base) + 1)); P = rng.uniform(-1, 1, 2)*C.R_MEET/2
        v0 = base[0, 2:4]; uu = v0/max(np.linalg.norm(v0), 1e-6); nrm = np.array([-uu[1], uu[0]])
        sep = rng.uniform(*C.GROUP_SEP) if u is None else lin(S_SEP, *C.GROUP_SEP)
        for q in range(g):
            s = base.copy(); s[:, :2] += P - base[0, :2] + (q - (g - 1)/2)*sep*nrm + rng.uniform(-0.3, 0.3)*sep*uu
            targets.append((s0, s))
        i0 = g
    for s in tracks[i0:]:                                  # остальные — через точку в круге R_MEET
        L = len(s); s0 = int(rng.integers(0, N - L + 1)); km = int(rng.integers(0, L))
        r, ph = C.R_MEET*np.sqrt(rng.uniform()), rng.uniform(0, 2*np.pi)
        s = s.copy(); s[:, :2] += np.array([r*np.cos(ph), r*np.sin(ph)]) - s[km, :2]
        targets.append((s0, s))
    return {"T": T, "N": N, "targets": targets}


# ══════════════════════════════════════════════════════════════════
#  Датчик
# ══════════════════════════════════════════════════════════════════
def sense(scene, rng, sigma=None, pd=None, dens=None):
    """Отметки по обзорам (одинаково для синтетики и реальных данных): шум N(0, σ²) по осям, отметка цели
       с вероятностью P_D, помехи — пуассоновское число равномерно в квадрате ±C.zone(T) вокруг каждой цели."""
    sigma = float(rng.uniform(*C.SIG_RANGE)) if sigma is None else float(sigma)
    pd = float(rng.uniform(*C.PD_RANGE)) if pd is None else float(pd)
    dens = float(rng.uniform(0, C.DENS_MAX)) if dens is None else float(dens)
    Z = C.zone(scene["T"]); lam_t = dens*(2*Z/1000.0)**2
    scans = []
    for k in range(scene["N"]):
        pts, lab = [], []
        for t, (s0, s) in enumerate(scene["targets"]):
            if not (s0 <= k < s0 + len(s)): continue
            p = s[k - s0, :2]
            if not np.all(np.isfinite(p)): continue
            if rng.random() < pd: pts.append(p + rng.normal(0, sigma, 2)); lab.append(t)
            for _ in range(rng.poisson(lam_t)): pts.append(p + rng.uniform(-Z, Z, 2)); lab.append(-1)
        pts = np.array(pts, float).reshape(-1, 2); lab = np.array(lab, int)
        perm = rng.permutation(len(lab)); scans.append((pts[perm], lab[perm]))
    return dict(scene, sigma=sigma, pd=pd, dens=dens, scans=scans)


def synth_scene(rng, u=None, **kw):
    if u is not None:
        kw.setdefault("sigma", C.SIG_RANGE[0] + (C.SIG_RANGE[1] - C.SIG_RANGE[0])*u[S_SIG])
        kw.setdefault("pd", C.PD_RANGE[0] + (C.PD_RANGE[1] - C.PD_RANGE[0])*u[S_PD])
        kw.setdefault("dens", C.DENS_MAX*u[S_DENS])
    return sense(synth_truth(rng, u), rng, **kw)


KIND_SPEC = {"CV": (0, 0.0, 0.0), "CT": (0, 1.0, 0.0), "CA": (0, 0.0, 1.0),
             "CV→CT→CV": (3, 0.45, 0.45), "CV→CA→CV": (4, 0.45, 0.45)}   # вид → (kind, доля CT, доля CA)


def kind_scene(kind, rng, K=None, n_min=30, **kw):
    """Синтетическая сцена, где все K целей одного вида движения (KIND_SPEC); K по умолчанию — случайно из C.N_TGT.
       Цели проходят через случайные точки круга C.R_MEET, как в synth_truth (без групп). Для примеров (plots.py)."""
    kd, ct, ca = KIND_SPEC[kind]
    N = int(rng.integers(max(C.N_SCANS[0], n_min), C.N_SCANS[1] + 1)); T = float(rng.uniform(*C.T_RANGE))
    K = int(rng.integers(C.N_TGT[0], C.N_TGT[1] + 1)) if K is None else int(K)
    ds = TrajSet(K, min(C.TGT_LEN_MIN, N), N, ct_frac=ct, ca_frac=ca, kind=kd, seed=int(rng.integers(1 << 30)), T=T, lhs_=False)
    targets = []
    for i in range(K):
        s = ds.STATE[i, :int(ds.lengths[i])].numpy().astype(np.float64); L = len(s)
        s0 = int(rng.integers(0, N - L + 1)); km = int(rng.integers(0, L))
        r, ph = C.R_MEET*np.sqrt(rng.uniform()), rng.uniform(0, 2*np.pi)
        s[:, :2] += np.array([r*np.cos(ph), r*np.sin(ph)]) - s[km, :2]; targets.append((s0, s))
    return sense({"T": T, "N": N, "targets": targets}, rng, **kw)


def make_scenes(n, seed, use_lhs=None):
    """n синтетических сцен; гиперкуб по параметрам сцены (и траекторий внутри) при C.LHS."""
    use_lhs = C.LHS if use_lhs is None else use_lhs
    rng = np.random.default_rng(seed); U = lhs(n, N_S, rng) if use_lhs else None
    return [synth_scene(rng, None if U is None else U[i]) for i in range(n)]


# ══════════════════════════════════════════════════════════════════
#  Реальные данные
# ══════════════════════════════════════════════════════════════════
def csv_truth(path, T=None):
    """CSV сцены (t, id, x, y, z, v, course; t — моменты обзоров k·T) → истина сцены."""
    d = pd.read_csv(path)
    if T is None:
        tt = np.unique(np.round(d.t.values, 3)); T = float(np.median(np.diff(tt))) if len(tt) > 1 else 3.0
    d["k"] = np.round(d.t/T).astype(int)
    targets = []
    for _, g in d.groupby("id"):
        g = g.drop_duplicates("k").sort_values("k"); k0, k1 = int(g.k.min()), int(g.k.max())
        s = np.full((k1 - k0 + 1, 4), np.nan); i = g.k.values - k0
        s[i, 0], s[i, 1] = g.x.values, g.y.values
        if "v" in g and g.v.notna().all() and g.course.notna().all():
            c = np.radians(g.course.values); s[i, 2], s[i, 3] = g.v.values*np.sin(c), g.v.values*np.cos(c)
        targets.append((k0, s))
    N = max(s0 + len(s) for s0, s in targets) if targets else 0
    return {"T": T, "N": N, "targets": targets, "source": os.path.basename(path)}


def load_dir(folder, rng, split="test", n=None, **kw):
    """Сцены пересобранного набора: folder/{train,test}/*.csv, T сцены — из folder/scenes.csv."""
    base = os.path.abspath(folder.rstrip("/\\"))
    files = sorted(glob.glob(os.path.join(base, split, "*.csv")))
    if not files:
        for c in sorted(glob.glob(os.path.join(base, "**", split), recursive=True)):
            files = sorted(glob.glob(os.path.join(c, "*.csv")))
            if files: base = os.path.dirname(c); break
    if not files:
        raise FileNotFoundError(f"нет сцен: не найдено {os.path.join(base, split, '*.csv')} (и глубже). "
                                f"Рабочая папка: {os.getcwd()}.")
    Tmap = {}
    sc = os.path.join(base, "scenes.csv")
    if os.path.exists(sc):
        s = pd.read_csv(sc); s = s[s.split == split]; Tmap = dict(zip(s.file, s["T"]))
    if n is not None: files = files[:n]
    return [sense(csv_truth(f, T=Tmap.get(os.path.basename(f))), rng, **kw) for f in files]


def _resample(d, T):
    """ADS-B → моменты обзоров k·T: линейная интерполяция, если соседние точки не дальше C.MAX_INTERP с."""
    tk = np.arange(0.0, d.t.max() + 1e-9, T); rows = []
    for i, g in d.groupby("id"):
        t = g.t.values; j = np.searchsorted(t, tk)
        ok = (j > 0) & (j < len(t))
        j0, j1 = np.clip(j - 1, 0, len(t) - 1), np.clip(j, 0, len(t) - 1)
        exact = (j < len(t)) & (np.abs(t[j1] - tk) < 1e-6)
        ok = (ok & (tk - t[j0] <= C.MAX_INTERP) & (t[j1] - tk <= C.MAX_INTERP)) | exact
        if ok.sum() < C.MIN_SCANS: continue
        a = np.where(exact, 1.0, (tk - t[j0])/np.maximum(t[j1] - t[j0], 1e-9))[ok]; j0, j1 = j0[ok], j1[ok]
        o = {"t": tk[ok], "id": i}
        for c in ("x", "y", "z", "v"):
            v = g[c].values.astype(float); o[c] = v[j0] + a*(v[j1] - v[j0])
        crs = g.course.values.astype(float); o["course"] = np.where(a < 0.5, crs[j0], crs[j1])
        rows.append(pd.DataFrame(o))
    return pd.concat(rows) if rows else None


def _write_csv(df, path):
    o = df.copy()
    for c, n in (("t", 3), ("x", 1), ("y", 1), ("z", 1), ("v", 2), ("course", 1)): o[c] = o[c].round(n)
    o.sort_values(["t", "id"]).to_csv(path, index=False, na_rep="")


def build_real(name, src, out, rng):
    """tracks_csv/<набор> → out/<набор>/{train,test}/*.csv с T ~ U(C.T_RANGE) на сцену + scenes.csv."""
    idx = []
    for sp in ("train", "test"):
        os.makedirs(os.path.join(out, name, sp), exist_ok=True); n = 0
        for f in sorted(glob.glob(os.path.join(src, name, sp, "*.csv"))):
            T = float(rng.uniform(*C.T_RANGE)); r = _resample(pd.read_csv(f), T)
            if r is None: continue
            n += 1; fn = f"{n:05d}.csv"; _write_csv(r, os.path.join(out, name, sp, fn))
            idx.append((sp, fn, round(T, 3), int(r.t.nunique()), int(r.id.nunique()), os.path.basename(f)))
    s = pd.DataFrame(idx, columns=["split", "file", "T", "scans", "tracks", "source_scene"])
    s.to_csv(os.path.join(out, name, "scenes.csv"), index=False)
    print(f"  {name}: сцен train {(s.split == 'train').sum()}, test {(s.split == 'test').sum()}; "
          f"обзоров — медиана {s.scans.median():.0f}; траекторий — медиана {s.tracks.median():.0f}, макс {s.tracks.max()}")
    return s


def build_birds(csv, out, rng):
    """Синтетические прямолинейные трассы птиц по параметрам Col de la Croix 1988 (только test)."""
    from io import StringIO
    raw = open(csv, encoding="cp1252").read().splitlines()
    k = next(i for i, l in enumerate(raw) if l.startswith("Code;Date;FNr"))
    b = pd.read_csv(StringIO("\n".join(raw[k:])), sep=";").dropna(subset=["Vg", "Rg", "Z"])
    b = b[b.Code == "C88"].copy()
    b["night"] = (pd.to_datetime(b.Date, format="mixed", dayfirst=True) - pd.Timedelta(hours=12)).dt.date
    b["id"] = np.arange(1, len(b) + 1)
    os.makedirs(os.path.join(out, "birds", "test"), exist_ok=True); idx = []; n = 0
    for night, g in b.groupby("night"):
        g = g.sample(frac=1.0, random_state=int(rng.integers(1 << 30))); i = 0
        while i < len(g):
            m = int(rng.integers(C.BIRDS_PER_SCENE[0], C.BIRDS_PER_SCENE[1] + 1)); part = g.iloc[i:i + m]; i += m
            T = float(rng.uniform(*C.T_RANGE)); tk = np.arange(0.0, C.BIRD_SCENE + 1e-9, T); rows = []
            for _, r in part.iterrows():
                dur = rng.uniform(*C.BIRD_DUR); t0 = rng.uniform(0, max(C.BIRD_SCENE - dur, 0))
                tt = tk[(tk >= t0) & (tk <= t0 + dur)]
                if len(tt) < C.MIN_SCANS: continue
                rr = C.BIRD_R_START*np.sqrt(rng.uniform()); ph = rng.uniform(0, 2*np.pi)
                v = r.Vg/100.0; crs = float(r.Rg) % 360; c = np.radians(crs); tm = tt - tt[0]
                rows.append(pd.DataFrame({"t": tt, "id": int(r.id), "x": rr*np.cos(ph) + v*np.sin(c)*tm,
                                          "y": rr*np.sin(ph) + v*np.cos(c)*tm,
                                          "z": float(r.Z) + r.Vz/100.0*(tm - tm.mean()), "v": v, "course": crs}))
            if not rows: continue
            n += 1; fn = f"{n:05d}.csv"; dd = pd.concat(rows); _write_csv(dd, os.path.join(out, "birds", "test", fn))
            idx.append(("test", fn, round(T, 3), int(dd.t.nunique()), int(dd.id.nunique()), str(night)))
    pd.DataFrame(idx, columns=["split", "file", "T", "scans", "tracks", "night"]).to_csv(
        os.path.join(out, "birds", "scenes.csv"), index=False)
    print(f"  birds: сцен test {len(idx)}, трасс {len(b)}")


# ══════════════════════════════════════════════════════════════════
#  Фиксированные наборы на диске
# ══════════════════════════════════════════════════════════════════
def save_scenes(path, scns):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with gzip.open(path, "wb") as f: pickle.dump(scns, f, protocol=4)


def load_scenes(name, split="test", n=None):
    """Сцены набора name ('synth', 'trajair', 'eglc', 'birds') из data/<профиль>/<name>_<split>.pkl.gz."""
    path = os.path.join(C.data_dir(), f"{name}_{split}.pkl.gz")
    if not os.path.exists(path):
        raise FileNotFoundError(f"нет {path}: сначала  python data.py build  (профиль {C.PROFILE})")
    with gzip.open(path, "rb") as f: scns = pickle.load(f)
    return scns if n is None else scns[:n]


def build(src=None, birds_csv=None, real=True):
    """Все наборы текущего профиля: синтетика train/val/test; реальные — пересборка CSV под C.T_RANGE и датчик."""
    out = C.data_dir(); print(C.summary()); print(f"  → {out}")
    for sp in ("train", "val", "test"):
        save_scenes(os.path.join(out, f"synth_{sp}.pkl.gz"), make_scenes(C.N_SCN[sp], C.SEED_SCN[sp]))
        print(f"  синтетика {sp}: {C.N_SCN[sp]} сцен")
    if not real: return
    src = os.path.abspath(src or os.path.join(C.ROOT, C.REAL_SRC)); rng = np.random.default_rng(C.SEED_DATA)
    csv_dir = os.path.join(out, "csv")
    for name in C.REAL_SETS:
        if not glob.glob(os.path.join(src, name, "train", "*.csv")):
            print(f"  [!] {name} пропущен: нет {os.path.join(src, name, 'train', '*.csv')}\n"
                  f"      распакуйте tracks_{name}.zip и укажите в src папку, где лежит {name}{os.sep}train")
            continue
        build_real(name, src, csv_dir, rng)
    bc = birds_csv or os.path.join(C.ROOT, C.BIRDS_CSV)
    if os.path.exists(bc): build_birds(bc, csv_dir, rng)
    else: print(f"  [!] нет {bc} — птицы пропущены")
    for name in list(C.REAL_SETS) + ["birds"]:
        for sp in ("train", "test"):
            if not glob.glob(os.path.join(csv_dir, name, sp, "*.csv")): continue
            scns = load_dir(os.path.join(csv_dir, name), np.random.default_rng(C.SEED_SENSE[sp]), split=sp)
            save_scenes(os.path.join(out, f"{name}_{sp}.pkl.gz"), scns); print(f"  {name} {sp}: {len(scns)} сцен с датчиком")
