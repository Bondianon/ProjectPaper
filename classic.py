# -*- coding: utf-8 -*-
"""
classic.py — классика (шаг 2): фильтры Калмана и классическое отождествление.
 
Фильтры (старт — по первой отметке, скорость неизвестна, СКО C.V_INIT):
  ФК-CV, ФК-CA   — линейные, белый шум ускорения (CV) / рывка (CA) интенсивности q по каждой оси;
  ФК-CT (EKF)    — состояние [x, y, vx, vy, ω] (Bar-Shalom, «coordinated turn with unknown turn rate»),
                   Q = blockdiag(q_a·Q_CV(T) по осям, q_ω·T).
  kf_run / ekf_ct_run — батчем по трассам (таблицы фильтрации); tune_q / tune_ct — подбор q по сетке;
  KFTrack        — пошаговый ФК-CV/CA с интерфейсом трекера (start / step / prior / out), как nn_filter.Track.
Отождествление (для tracker.run_tracker):
  classic_decider — венгерский алгоритм по классическим оценкам tracker.gate_base (тот же строб и фильтр);
                    песочница: пара — прямолинейный прогноз, одиночка — равномерно в стробе;
  подтверждение   — SPRT: накопленный логарифм отношения правдоподобия цепочки «цель / помехи» ≥ порога;
                    порог — tune_sprt (сбалансированная точность на примерах tracker.conf_samples);
                    confirm_3pt — «3 точки — трасса» (для сравнения).
"""
import json, os
import numpy as np
import torch
 
import config as C
import tracker as TR
 
 
def grid(g): return np.logspace(np.log10(g[0]), np.log10(g[1]), g[2])
 
 
# ══════════════════════════════════════════════════════════════════
#  ФК-CV / ФК-CA
# ══════════════════════════════════════════════════════════════════
def _blocks(Tb, model):
    o, z = torch.ones_like(Tb), torch.zeros_like(Tb)
    if model == "cv":
        F1 = torch.stack([torch.stack([o, Tb], -1), torch.stack([z, o], -1)], -2)
        Q1 = torch.stack([torch.stack([Tb**3/3, Tb**2/2], -1), torch.stack([Tb**2/2, Tb], -1)], -2)
    else:
        F1 = torch.stack([torch.stack([o, Tb, Tb**2/2], -1), torch.stack([z, o, Tb], -1),
                          torch.stack([z, z, o], -1)], -2)
        Q1 = torch.stack([torch.stack([Tb**5/20, Tb**4/8, Tb**3/6], -1),
                          torch.stack([Tb**4/8, Tb**3/3, Tb**2/2], -1),
                          torch.stack([Tb**3/6, Tb**2/2, Tb], -1)], -2)
    return F1, Q1
 
 
def _kron_i2(A):
    """A ⊗ I₂: порядок состояния [x, y, vx, vy(, ax, ay)]."""
    B, d, _ = A.shape; I2 = torch.eye(2, dtype=A.dtype, device=A.device)
    return (A[:, :, None, :, None]*I2[None, None, :, None, :]).reshape(B, 2*d, 2*d)
 
 
def _init(z0, ex2, ey2, d):
    B = z0.shape[0]; n = 2*d
    s = torch.zeros(B, n, dtype=z0.dtype, device=z0.device); s[:, :2] = z0
    p0 = [ex2, ey2, torch.full_like(ex2, C.V_INIT**2), torch.full_like(ex2, C.V_INIT**2)] \
        + ([torch.full_like(ex2, C.ACCEL_MAX**2)]*2 if d == 3 else [])
    return s, torch.diag_embed(torch.stack(p0, -1))
 
 
def _kf_step(s, P, z, R, Tb, q, model, m):
    F1, Q1 = _blocks(Tb, model); F = _kron_i2(F1); Q = q*_kron_i2(Q1); n = s.shape[1]; B = s.shape[0]
    s_p = torch.einsum("bij,bj->bi", F, s)
    P_p = torch.einsum("bij,bjk,blk->bil", F, P, F) + Q
    S = P_p[:, :2, :2] + R
    K = torch.einsum("bij,bjk->bik", P_p[:, :, :2], torch.linalg.inv(S))
    s_u = s_p + torch.einsum("bij,bj->bi", K, z - s_p[:, :2])
    KH = torch.cat([K, torch.zeros(B, n, n - 2, dtype=s.dtype, device=s.device)], -1)
    P_u = (torch.eye(n, dtype=s.dtype, device=s.device) - KH) @ P_p
    mm = m[:, None]
    s = mm*s_u + (1 - mm)*s_p
    P = mm[..., None]*P_u + (1 - mm[..., None])*P_p
    return s, 0.5*(P + P.transpose(1, 2))
 
 
@torch.no_grad()
def kf_run(z, eps, dt, obs, q, model="cv"):
    """Батч трасс: оценки [B,N,4] и дисперсии положения [B,N,2]. model: "cv" или "ca"."""
    dtp = torch.float64; z, eps, dt, obs = z.to(dtp), eps.to(dtp), dt.to(dtp), obs.to(dtp)
    B, N, _ = z.shape; d = 3 if model == "ca" else 2
    ex2, ey2 = eps[:, 0]**2, eps[:, 1]**2; R = torch.diag_embed(torch.stack([ex2, ey2], -1))
    s, P = _init(z[:, 0], ex2, ey2, d)
    S_out, V_out = [s[:, :4]], [torch.stack([P[:, 0, 0], P[:, 1, 1]], -1)]
    for k in range(1, N):
        s, P = _kf_step(s, P, z[:, k], R, dt[:, k].clamp(min=1e-6), q, model, obs[:, k])
        S_out.append(s[:, :4]); V_out.append(torch.stack([P[:, 0, 0], P[:, 1, 1]], -1))
    return torch.stack(S_out, 1).float(), torch.stack(V_out, 1).float()
 
 
# ══════════════════════════════════════════════════════════════════
#  ФК-CT (EKF, состояние [x, y, vx, vy, ω])
# ══════════════════════════════════════════════════════════════════
def _ct_terms(w, T):
    """sin(wT)/w, (1−cos wT)/w и их производные по w; ряды при малом wT."""
    th = w*T; small = th.abs() < 1e-4; ws = torch.where(small, torch.ones_like(w), w)
    s, c = torch.sin(th), torch.cos(th)
    A = torch.where(small, T - w**2*T**3/6, s/ws)
    B = torch.where(small, w*T**2/2, (1 - c)/ws)
    dA = torch.where(small, -w*T**3/3, (T*c*ws - s)/ws**2)
    dB = torch.where(small, T**2/2 - w**2*T**4/8, (T*s*ws - (1 - c))/ws**2)
    return s, c, A, B, dA, dB
 
 
def ct_predict(s5, T):
    """Прогноз и якобиан F (5×5) батчем."""
    x, y, vx, vy, w = s5.unbind(-1)
    sn, cs, A, Bc, dA, dB = _ct_terms(w, T)
    sp = torch.stack([x + A*vx - Bc*vy, y + Bc*vx + A*vy, cs*vx - sn*vy, sn*vx + cs*vy, w], -1)
    Bn = s5.shape[0]; F = torch.zeros(Bn, 5, 5, dtype=s5.dtype, device=s5.device)
    F[:, 0, 0] = 1; F[:, 1, 1] = 1; F[:, 4, 4] = 1
    F[:, 0, 2] = A;  F[:, 0, 3] = -Bc; F[:, 1, 2] = Bc; F[:, 1, 3] = A
    F[:, 2, 2] = cs; F[:, 2, 3] = -sn; F[:, 3, 2] = sn; F[:, 3, 3] = cs
    F[:, 0, 4] = dA*vx - dB*vy;  F[:, 1, 4] = dB*vx + dA*vy
    F[:, 2, 4] = -T*sn*vx - T*cs*vy;  F[:, 3, 4] = T*cs*vx - T*sn*vy
    return sp, F
 
 
@torch.no_grad()
def ekf_ct_run(z, eps, dt, obs, qa, qw):
    """Батч трасс: оценки [B,N,4] и дисперсии положения [B,N,2]."""
    dtp = torch.float64; z, eps, dt, obs = z.to(dtp), eps.to(dtp), dt.to(dtp), obs.to(dtp)
    B, N, _ = z.shape; dev = z.device
    ex2, ey2 = eps[:, 0]**2, eps[:, 1]**2; R = torch.diag_embed(torch.stack([ex2, ey2], -1))
    s = torch.zeros(B, 5, dtype=dtp, device=dev); s[:, :2] = z[:, 0]
    P = torch.diag_embed(torch.stack([ex2, ey2, torch.full_like(ex2, C.V_INIT**2), torch.full_like(ex2, C.V_INIT**2),
                                      torch.full_like(ex2, C.W_INIT**2)], -1))
    I = torch.eye(5, dtype=dtp, device=dev)
    S_out, V_out = [s[:, :4]], [torch.stack([P[:, 0, 0], P[:, 1, 1]], -1)]
    for k in range(1, N):
        T = dt[:, k].clamp(min=1e-6)
        s_p, F = ct_predict(s, T)
        Q = torch.zeros(B, 5, 5, dtype=dtp, device=dev)
        q11, q12, q22 = qa*T**3/3, qa*T**2/2, qa*T
        Q[:, 0, 0] = q11; Q[:, 1, 1] = q11; Q[:, 0, 2] = q12; Q[:, 2, 0] = q12; Q[:, 1, 3] = q12; Q[:, 3, 1] = q12
        Q[:, 2, 2] = q22; Q[:, 3, 3] = q22; Q[:, 4, 4] = qw*T
        P_p = F @ P @ F.transpose(1, 2) + Q
        S = P_p[:, :2, :2] + R
        K = P_p[:, :, :2] @ torch.linalg.inv(S)
        s_u = s_p + torch.einsum("bij,bj->bi", K, z[:, k] - s_p[:, :2])
        KH = torch.cat([K, torch.zeros(B, 5, 3, dtype=dtp, device=dev)], -1)
        P_u = (I - KH) @ P_p
        m = obs[:, k][:, None]
        s = m*s_u + (1 - m)*s_p; s[:, 4] = s[:, 4].clamp(-C.W_CLIP, C.W_CLIP)
        P = m[..., None]*P_u + (1 - m[..., None])*P_p; P = 0.5*(P + P.transpose(1, 2))
        S_out.append(s[:, :4]); V_out.append(torch.stack([P[:, 0, 0], P[:, 1, 1]], -1))
    return torch.stack(S_out, 1).float(), torch.stack(V_out, 1).float()
 
 
# ══════════════════════════════════════════════════════════════════
#  Подбор q по сетке (минимум СКО положения без пропусков, видимые точки после SKIP)
# ══════════════════════════════════════════════════════════════════
def run_batched(fn, ds, obs, *args, chunk=1000):
    outs = []
    for i in range(0, len(ds), chunk):
        sl = slice(i, i + chunk)
        outs.append(fn(*(t[sl].to(C.DEVICE) for t in (ds.Z, ds.EPS, ds.DT, obs)), *args))
    return tuple(torch.cat([o[j].cpu() for o in outs], 0) for j in range(2))
 
 
def eval_mask(ds):
    N = ds.Z.shape[1]; k = torch.arange(N)[None, :]
    return (k < ds.lengths[:, None]) & (k >= C.SKIP)
 
 
def _mse(est, ds, mask):
    e = ((est[..., :2] - ds.STATE[..., :2])**2).sum(-1); return float(e[mask].mean())
 
 
def tune_q(ds, model):
    """q ФК-CV/CA для набора трасс ds (TrajSet). Возвращает (q, СКО)."""
    obs = torch.ones(len(ds), ds.Z.shape[1]); val = eval_mask(ds)
    M = [_mse(run_batched(kf_run, ds, obs, float(q), model)[0], ds, val) for q in grid(C.Q_GRID)]
    i = int(np.argmin(M)); return float(grid(C.Q_GRID)[i]), M[i]**0.5
 
 
def tune_ct(ds):
    """(q_a, q_ω) ФК-CT для набора трасс ds. Возвращает (q_a, q_ω, СКО)."""
    obs = torch.ones(len(ds), ds.Z.shape[1]); val = eval_mask(ds); best = (None, None, np.inf)
    for qa in grid(C.QA_GRID):
        for qw in grid(C.QW_GRID):
            e = _mse(run_batched(ekf_ct_run, ds, obs, float(qa), float(qw))[0], ds, val)
            if np.isfinite(e) and e < best[2]: best = (float(qa), float(qw), e)
    return best[0], best[1], best[2]**0.5
 
 
# ══════════════════════════════════════════════════════════════════
#  Пошаговый ФК для трекера
# ══════════════════════════════════════════════════════════════════
class KFTrack:
    """ФК-CV или ФК-CA с интерфейсом трекера (как nn_filter.Track). q — интенсивность шума, м²/с³ (CV) / м²/с⁵ (CA).
       prior отдаёт те же поля, что нейросетевой фильтр: «CV-» и «манёвровая» части совпадают, μ̄ = μ = 0, ω̂ = â = 0."""
    def __init__(self, q, model="cv"):
        self.q, self.model, self.d, self.dev = float(q), model, (3 if model == "ca" else 2), C.DEVICE
 
    def _R(self, esc): return torch.diag_embed(esc**2)
 
    def start(self, z0, esc, dt):
        s, P = _init(z0, esc[:, 0]**2, esc[:, 1]**2, self.d)
        return {"s": s, "P": P, "esc": esc.clone()}
 
    def step(self, st, z, dt, m):
        s, P = _kf_step(st["s"], st["P"], torch.nan_to_num(z), self._R(st["esc"]), dt.clamp(min=1e-6), self.q, self.model, m)
        return {"s": s, "P": P, "esc": st["esc"]}
 
    @staticmethod
    def out(st): return st["s"][:, :4], st["P"][:, :4, :4]
 
    def prior(self, st, dt):
        F1, Q1 = _blocks(dt.clamp(min=1e-6), self.model); F = _kron_i2(F1); Q = self.q*_kron_i2(Q1)
        s_p = torch.einsum("bij,bj->bi", F, st["s"]); P_p = torch.einsum("bij,bjk,blk->bil", F, st["P"], F) + Q
        S = P_p[:, :2, :2] + self._R(st["esc"]); z = s_p[:, :2]; zero = torch.zeros_like(z[:, 0])
        return {"z_c": z, "S_c": S, "z_m": z, "S_m": S, "cM": zero, "z": z, "S": S, "v": s_p[:, 2:4],
                "mu": zero, "om": zero, "ac": zero}
 
 
# ══════════════════════════════════════════════════════════════════
#  Классическое отождествление
# ══════════════════════════════════════════════════════════════════
def classic_decider(objs, pts, k, scn, filt):
    """Венгерский алгоритм по логарифму отношения правдоподобия (строб и оценка трасс — tracker.gate_base);
       песочница: пара — прямолинейный прогноз, одиночка — равномерно в стробе."""
    from scipy.optimize import linear_sum_assignment
    O, J = len(objs), len(pts); T, sig = scn["T"], scn["sigma"]
    if O == 0 or J == 0: return [], list(range(O)), list(range(J))
    with torch.no_grad():
        gb = TR.gate_base(*TR.pack(objs, pts, k, scn, filt))
    gate, base = gb["gate"][0].cpu().numpy(), gb["base"][0].cpu().numpy()
    LN_PD, LN_MISS, LN_LAM = TR.ln_pd(), TR.ln_miss(), TR.ln_lam()
    BIG = 1e6; Cm = np.full((O + J, J + O), BIG)
    var = 6*sig**2 + (0.5*TR.a_max()*T**2)**2
    for o, ob in enumerate(objs):
        if ob["track"]: sc = base[o]
        else:
            p = np.asarray(ob["pts"][-1]); g = k - ob["ks"][-1]; R = TR.gate_r(T, sig, g)
            if len(ob["pts"]) >= 2:
                st = (p - np.asarray(ob["pts"][-2]))/max(ob["ks"][-1] - ob["ks"][-2], 1); pred = p + st*g
                d2 = ((pts - pred)**2).sum(1)/(var*g)
                sc = LN_PD - 0.5*d2 - np.log(2*np.pi*var*g) - LN_LAM
            else:
                sc = np.full(J, LN_PD - np.log(np.pi*R**2) - LN_LAM)
        Cm[o, :J] = np.where(gate[o], -sc, BIG); Cm[o, J + o] = -LN_MISS
    for j in range(J): Cm[O + j, j] = 0.0
    Cm[O:, J:] = 0.0
    r, c = linear_sum_assignment(Cm)
    pairs = [(o, j) for o, j in zip(r, c) if o < O and j < J and Cm[o, j] < BIG/2]
    uo = {o for o, _ in pairs}; uj = {j for _, j in pairs}
    return pairs, [o for o in range(O) if o not in uo], [j for j in range(J) if j not in uj]
 
 
def confirm_3pt(obs_list, k, scn):
    """«3 точки — трасса» (для сравнения)."""
    return [True]*len(obs_list)
 
 
def sprt_score(a, kk, n, T, sig):
    """Логарифм отношения правдоподобия цепочки «цель / помехи» по последним n ≤ M_PTS точкам (как в песочнице
       classic_decider): 2-я точка — равномерно в стробе, далее — прямолинейный прогноз; пропуски — ln(1 − P_D)."""
    M = C.M_PTS; p = np.asarray(a[M - n:], float); q = np.asarray(kk[M - n:], float)
    var = 6*sig**2 + (0.5*TR.a_max()*T**2)**2; L = 0.0
    LN_PD, LN_MISS, LN_LAM = TR.ln_pd(), TR.ln_miss(), TR.ln_lam()
    for i in range(1, n):
        g = max(q[i] - q[i - 1], 1.0); L += (g - 1)*LN_MISS
        if i == 1:
            L += LN_PD - np.log(np.pi*TR.gate_r(T, sig, g)**2) - LN_LAM
        else:
            st = (p[i - 1] - p[i - 2])/max(q[i - 1] - q[i - 2], 1.0); d2 = ((p[i] - p[i - 1] - st*g)**2).sum()/(var*g)
            L += LN_PD - 0.5*d2 - np.log(2*np.pi*var*g) - LN_LAM
    return L
 
 
def tune_sprt(val_scenes, seed=8, save=True):
    """Порог SPRT: максимум сбалансированной точности на примерах tracker.conf_samples(val_scenes).
       Сохраняется в ckpt/<профиль>/sprt.json."""
    Cv = TR.conf_samples(val_scenes, np.random.default_rng(seed))
    sc = np.array([sprt_score(c[0], c[1], c[2], c[3], c[4]) for c in Cv]); y = np.array([c[5] for c in Cv]) > 0.5
    gr = np.unique(np.quantile(sc, np.linspace(0.01, 0.99, 197)))
    ba = np.array([0.5*((sc[y] >= t).mean() + (sc[~y] < t).mean()) for t in gr]); i = int(np.argmax(ba))
    thr = float(gr[i]); a_, b_ = (sc[~y] >= thr).mean(), (sc[y] < thr).mean()
    print(f"  порог SPRT = {thr:.2f} (сбалансированная точность {100*ba[i]:.1f} %; ложное подтверждение "
          f"α = {100*a_:.1f} %, отказ цели β = {100*b_:.1f} %; {len(sc)} примеров)")
    if save:
        with open(sprt_path(), "w") as f: json.dump({"thr": thr, "profile": C.PROFILE, "n": len(sc)}, f)
    return thr
 
 
def sprt_path(): return os.path.join(os.path.dirname(C.ckpt("assoc")), "sprt.json")
 
 
def load_sprt():
    with open(sprt_path()) as f: return json.load(f)["thr"]
 
 
def sprt_confirm(thr):
    def confirm(obs_list, k, scn):
        out = []
        for ob in obs_list:
            a, kk, n = TR.obj_arrays(ob["pts"], ob["ks"], k + 1, ob["pts"][-1])
            out.append(sprt_score(a, kk, n, scn["T"], scn["sigma"]) >= thr)
        return out
    return confirm
 