# -*- coding: utf-8 -*-
"""
nn_filter.py — нейросетевой фильтр (шаг 3): модель, обучение, пошаговый режим для трекера.
 
Состояние s = [x, y, vx, vy]; оба фильтра работают всегда.
  CV-фильтр        Элман (C.HID_CV) по [slog(Δz/σ), ν_{k−1}/σ] → поправка прогноза Δf, Q_k, R_k → прогноз CV + формулы ФК.
  Модуль манёвра   Элман (C.HID_M) по [slog(Δz/σ), невязки CV-фильтра, свои прошлые невязки, флаг] → ω̂, â (вдоль курса),
                   Q_M = G·Σ_a·Gᵀ (Σ_a — дисперсии ускорения вдоль/поперёк курса), R_M →
                   прогноз F_CT(ω̂)·s + G·â·u + формулы ФК.
  Вероятность      смешивание IMM с матрицей Π (C.IMM_A, C.IMM_B); в пропуске μ не меняется и фильтры не смешиваются;
  манёвра μ        logit μ_M = logit μ̄_M + (ln Λ_M − ln Λ_CV) + c·tanh(g/c), g — MLP (C.G_HID), c = C.G_CLIP.
  Выход            смесь оценок по μ (как в IMM).
Старт — по первой отметке: положение — отметка, скорость неизвестна (СКО C.V_INIT).
slog(x) = sign(x)·ln(1 + |x|): перемещение за обзор Δz в десятки–тысячи раз больше σ; без сжатия большие значения
  загоняют tanh в насыщение, а малые (|x| < 1) логарифм почти не меняет — разрешение сохраняется на всём диапазоне.
 
Один шаг фильтра (step) — общий для обучения (forward — проход по трассам) и для трекера (start / step / prior / out).
 
Режимы прохода (mode):
  "cv"      — только CV-фильтр (выход — CV-фильтр);
  "teacher" — активный фильтр = истинная метка манёвра; неактивный стартует обзор от оценки активного;
  "imm"     — рабочий режим (смешивание IMM, μ с поправкой g).
Стадии обучения — C.STAGES_FILTER: cv → teacher (постоянные режимы) → teacher (переходы) → imm_g (учится g) →
  imm_gm (g + модуль манёвра малым шагом).
 
Запуск:  import nn_filter as NF
         NF.train()                              — все стадии с нуля → ckpt/<профиль>/filter.pt
         NF.train(first="S", init=путь)          — продолжить со стадии S
         NF.finetune(init=путь, epochs=10)       — дообучить (стадия imm_gm) на данных текущего профиля
         NF.smoke()                              — проверка кода: 1 эпоха на стадию, 200 трасс
"""
import json, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn
 
import config as C
import data as D
 
G_IN = 11                       # вход g: ℓ, logit μ̄, Δln Λ | ν CV (2) | ν манёвра (2) | ω̂, â | пропуск, T
 
 
# ══════════════════════════════════════════════════════════════════
#  Формулы
# ══════════════════════════════════════════════════════════════════
def unit(v):
    sp = v.norm(dim=-1, keepdim=True)
    e = torch.zeros_like(v); e[..., 0] = 1.0
    return torch.where(sp > 1e-3, v/sp.clamp(min=1e-9), e)
 
 
def resid_feats(nu, S, vp):
    """ν∥/σ∥, ν⊥/σ⊥ относительно направления прогнозной скорости vp. [B,2]"""
    u = unit(vp); up = torch.stack([-u[:, 1], u[:, 0]], -1)
    sp = torch.einsum("bi,bij,bj->b", u, S, u).clamp(min=1e-9).sqrt()
    sq = torch.einsum("bi,bij,bj->b", up, S, up).clamp(min=1e-9).sqrt()
    return torch.stack([(nu*u).sum(-1)/sp, (nu*up).sum(-1)/sq], -1).clamp(-C.NU_CLIP, C.NU_CLIP)
 
 
def F_cv(dt):
    B = dt.shape[0]; F = torch.eye(4, device=dt.device).repeat(B, 1, 1)
    F[:, 0, 2] = dt; F[:, 1, 3] = dt; return F
 
 
def F_ct(om, dt):
    th = om*dt; small = th.abs() < 1e-4
    oms = torch.where(small, torch.ones_like(om), om)
    c, s = torch.cos(th), torch.sin(th)
    a = torch.where(small, dt, s/oms); b = torch.where(small, 0.5*dt*th, (1 - c)/oms)
    B = dt.shape[0]; F = torch.eye(4, device=dt.device).repeat(B, 1, 1)
    F[:, 0, 2] = a; F[:, 0, 3] = -b; F[:, 1, 2] = b; F[:, 1, 3] = a
    F[:, 2, 2] = c; F[:, 2, 3] = -s; F[:, 3, 2] = s; F[:, 3, 3] = c
    return F
 
 
def acc_term(ac, dt, u):
    """G·â·u: продольное ускорение за шаг — [u·T²/2, u·T]·â."""
    return ac.unsqueeze(-1)*torch.cat([u*(dt**2/2).unsqueeze(-1), u*dt.unsqueeze(-1)], -1)
 
 
def kf_update(s_pred, P_pred, z, Rd):
    """Обновление ФК; P — в форме Джозефа (I − KH)·P·(I − KH)ᵀ + K·R·Kᵀ: остаётся положительно определённой
       и при больших P во float32 (простая форма P − K·H·P на T до 10 с уходила в минус)."""
    R = torch.diag_embed(Rd); S = P_pred[:, :2, :2] + R
    K = torch.einsum("bij,bjk->bik", P_pred[:, :, :2], torch.linalg.inv(S))
    nu = z - s_pred[:, :2]
    s = s_pred + torch.einsum("bij,bj->bi", K, nu)
    IKH = torch.eye(4, device=P_pred.device).expand_as(P_pred).clone(); IKH[:, :, :2] -= K
    P = IKH @ P_pred @ IKH.transpose(1, 2) + K @ R @ K.transpose(1, 2)
    return s, 0.5*(P + P.transpose(1, 2)), nu, S
 
 
def loglik(nu, S):
    return -0.5*torch.einsum("bi,bij,bj->b", nu, torch.linalg.inv(S), nu) - 0.5*torch.logdet(S)
 
 
def slog(x):
    """Знаковый логарифм sign(x)·ln(1 + |x|)."""
    return torch.sign(x)*torch.log1p(x.abs())
 
 
def select(st, idx):
    return {k: v[idx] for k, v in st.items()}
 
 
def cat(states):
    return {k: torch.cat([s[k] for s in states], 0) for k in states[0]}
 
 
# ══════════════════════════════════════════════════════════════════
#  Модель
# ══════════════════════════════════════════════════════════════════
class NNFilter(nn.Module):
    def __init__(self, hid_cv=None, hid_m=None, g_hid=None):
        super().__init__()
        self.hid_cv, self.hid_m, self.g_hid = hid_cv or C.HID_CV, hid_m or C.HID_M, g_hid or C.G_HID
        H, HM, HG = self.hid_cv, self.hid_m, self.g_hid
        self.WihX = nn.Linear(4, H); self.WhhX = nn.Linear(H, H, bias=False)                       # CV-фильтр
        self.head_F = nn.Linear(H, 4); self.head_Q = nn.Linear(H, 4); self.head_R = nn.Linear(H, 2)
        self.WiM = nn.Linear(7, HM); self.WhM = nn.Linear(HM, HM, bias=False)                     # модуль манёвра
        self.m_om = nn.Linear(HM, 1); self.m_ac = nn.Linear(HM, 1)
        self.m_qa = nn.Linear(HM, 2); self.m_r = nn.Linear(HM, 2)
        self.g1 = nn.Linear(G_IN, HG); self.g2 = nn.Linear(HG, HG); self.g3 = nn.Linear(HG, 1)    # поправка g
        self._init()
        self.register_buffer("dz_log", torch.tensor(1.0 if C.DZ_LOG else 0.0))   # вход Δz: 1 — slog(Δz/σ), 0 — Δz/σ
        Pi = torch.tensor([[1 - C.IMM_A, C.IMM_A], [C.IMM_B, 1 - C.IMM_B]])
        self.register_buffer("Pi", Pi)
 
    def _init(self):
        for m in [self.WihX, self.head_Q, self.head_R, self.WiM, self.m_qa, self.m_r, self.g1, self.g2]:
            nn.init.xavier_uniform_(m.weight); nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.WhhX.weight); nn.init.orthogonal_(self.WhM.weight)
        nn.init.zeros_(self.head_F.weight); nn.init.zeros_(self.head_F.bias)       # старт: прогноз CV
        self.head_Q.bias.data.fill_(-1.0); self.head_R.bias.data.fill_(0.5); self.m_r.bias.data.fill_(0.5)
        for m in [self.m_om, self.m_ac]:
            nn.init.uniform_(m.weight, -0.05, 0.05); nn.init.zeros_(m.bias)
        nn.init.zeros_(self.g3.weight); nn.init.zeros_(self.g3.bias)              # старт: g ≡ 0 → ровно IMM
 
    # группы параметров
    def p_cv(self):  return [*self.WihX.parameters(), *self.WhhX.parameters(), *self.head_F.parameters(),
                             *self.head_Q.parameters(), *self.head_R.parameters()]
    def p_man(self): return [*self.WiM.parameters(), *self.WhM.parameters(), *self.m_om.parameters(),
                             *self.m_ac.parameters(), *self.m_qa.parameters(), *self.m_r.parameters()]
    def p_g(self):   return [*self.g1.parameters(), *self.g2.parameters(), *self.g3.parameters()]
 
    # ── части шага ──
    def _mix(self, mu, gap):
        cbar = mu @ self.Pi
        w = mu.unsqueeze(-1)*self.Pi.unsqueeze(0)/cbar.clamp(min=1e-12).unsqueeze(1)          # w[b,i,j] = μ^{i|j}
        if gap is not None:                                                                     # пропуск: без перехода
            cbar = torch.where(gap.unsqueeze(-1), mu, cbar)
            w = torch.where(gap[:, None, None], torch.eye(2, device=mu.device).expand(mu.shape[0], 2, 2), w)
        return cbar, w
 
    @staticmethod
    def _apply_mix(w, s_c, s_m, P_c, P_m):
        S_all = torch.stack([s_c, s_m], 1); P_all = torch.stack([P_c, P_m], 1)
        s0 = torch.einsum("bij,bin->bjn", w, S_all)
        dv = S_all.unsqueeze(2) - s0.unsqueeze(1)
        P0 = torch.einsum("bij,binm->bjnm", w, P_all) + torch.einsum("bij,bijn,bijm->bjnm", w, dv, dv)
        return s0[:, 0], s0[:, 1], P0[:, 0], P0[:, 1]
 
    def _cv_pred(self, hc, s_c, P_c, dtk, vx2, vy2):
        q = Fn.softplus(self.head_Q(hc)); r = Fn.softplus(self.head_R(hc)); Fc = F_cv(dtk)
        sp = torch.einsum("bij,bj->bi", Fc, s_c) + self.head_F(hc)
        Pp = torch.einsum("bij,bjk,blk->bil", Fc, P_c, Fc) + torch.diag_embed(
            torch.stack([q[:, 0]*vx2, q[:, 1]*vy2, q[:, 2]*vx2/dtk**2, q[:, 3]*vy2/dtk**2], -1))
        return sp, Pp, torch.stack([r[:, 0]*vx2, r[:, 1]*vy2], -1)
 
    def _man_params(self, hm):
        om = C.OMEGA_MAX*torch.tanh(self.m_om(hm))[:, 0]; ac = C.ACCEL_MAX*torch.tanh(self.m_ac(hm))[:, 0]
        return om, ac, Fn.softplus(self.m_qa(hm)), Fn.softplus(self.m_r(hm))
 
    @staticmethod
    def _man_pred(s_m, P_m, om, ac, qa, rm, dtk, vx2, vy2, sbar):
        u = unit(s_m[:, 2:4]); up = torch.stack([-u[:, 1], u[:, 0]], -1)
        Fm = F_ct(om, dtk)
        sp = torch.einsum("bij,bj->bi", Fm, s_m) + acc_term(ac, dtk, u)
        Rot = torch.stack([u, up], -1)                                                         # столбцы: вдоль, поперёк
        Sa = (sbar/dtk**2).pow(2)[:, None, None]*torch.einsum("bij,bj,bkj->bik", Rot, qa, Rot)
        G = torch.cat([torch.diag_embed(torch.stack([dtk**2/2]*2, -1)), torch.diag_embed(torch.stack([dtk]*2, -1))], 1)
        Qm = torch.einsum("bij,bjk,blk->bil", G, Sa, G) + 1e-4*torch.diag_embed(
            torch.stack([vx2, vy2, vx2/dtk**2, vy2/dtk**2], -1))
        Pp = torch.einsum("bij,bjk,blk->bil", Fm, P_m, Fm) + Qm
        return sp, Pp, torch.stack([rm[:, 0]*vx2, rm[:, 1]*vy2], -1)
 
    # ── начальное состояние ──
    def init_state(self, z0, esc):
        B = z0.shape[0]; dev = z0.device; vx2, vy2 = esc[:, 0]**2, esc[:, 1]**2
        s0 = torch.cat([z0, torch.zeros(B, 2, device=dev)], -1)
        P0 = torch.diag_embed(torch.stack([vx2, vy2, torch.full_like(vx2, C.V_INIT**2), torch.full_like(vx2, C.V_INIT**2)], -1))
        mu = torch.zeros(B, 2, device=dev); mu[:, 0] = 1.0
        return {"s_c": s0.clone(), "P_c": P0.clone(), "s_m": s0.clone(), "P_m": P0.clone(),
                "hc": torch.zeros(B, self.hid_cv, device=dev), "hm": torch.zeros(B, self.hid_m, device=dev),
                "nu_prev": torch.zeros(B, 2, device=dev), "fm_prev": torch.zeros(B, 2, device=dev), "z_prev": z0.clone(),
                "gap_prev": torch.zeros(B, device=dev), "mu": mu, "d": torch.zeros(B, device=dev),
                "k": torch.zeros(B, device=dev), "esc": esc.clone()}
 
    # ── один обзор ──
    def step(self, st, z, dt, m, mode="imm", valid=None, man_k=None):
        """z [B,2] (NaN — нет отметки), dt [B], m [B] (1 — отметка есть). valid [B] — обзор внутри трассы.
           man_k [B] — истинная метка манёвра (режим teacher). Возвращает (новое состояние, выходы обзора)."""
        B = z.shape[0]; dev = z.device
        z = torch.nan_to_num(z); dtk = dt.clamp(min=1e-6); mm = m.unsqueeze(-1); mP = mm.unsqueeze(-1)
        valid = torch.ones(B, device=dev) if valid is None else valid
        esc = st["esc"]; vx2, vy2 = esc[:, 0]**2, esc[:, 1]**2; sbar = 0.5*(esc[:, 0] + esc[:, 1])
        k = st["k"]; kok = (k >= C.K_START).float(); vis = (m > 0.5) & (valid > 0.5)
        run_man = mode in ("teacher", "imm"); imm = mode == "imm"
        s_c, s_m, P_c, P_m, d, mu = st["s_c"], st["s_m"], st["P_c"], st["P_m"], st["d"], st["mu"]
        if imm:                                   # смешивание IMM
            cbar, w = self._mix(mu, m < 0.5)
            s_c, s_m, P_c, P_m = self._apply_mix(w, s_c, s_m, P_c, P_m)
        elif run_man:                             # учитель: неактивный фильтр стартует от оценки активного
            a1, a2 = d[:, None], d[:, None, None]
            s_c, P_c, s_m, P_m = (a1*s_m.detach() + (1 - a1)*s_c, a2*P_m.detach() + (1 - a2)*P_c,
                                  (1 - a1)*s_c.detach() + a1*s_m, (1 - a2)*P_c.detach() + a2*P_m)
        # CV-фильтр
        dz = (z - st["z_prev"])/esc
        if self.dz_log > 0.5: dz = slog(dz)
        inp = torch.cat([dz, st["nu_prev"]/esc], -1)*mm
        hc = mm*torch.tanh(self.WihX(inp) + self.WhhX(st["hc"])) + (1 - mm)*st["hc"]
        sp_c, Pp_c, R_c = self._cv_pred(hc, s_c, P_c, dtk, vx2, vy2)
        su, Pu, nu, S = kf_update(sp_c, Pp_c, z, R_c)
        s_c = mm*su + (1 - mm)*sp_c; P_c = mP*Pu + (1 - mP)*Pp_c
        avail = m*kok
        fc = resid_feats(nu, S, sp_c[:, 2:4])*avail.unsqueeze(-1)
        out = {}
        hm, fm_prev = st["hm"], st["fm_prev"]
        if run_man:
            inp_m = torch.cat([dz*mm, fc, st["fm_prev"], avail.unsqueeze(-1)], -1)
            hm = mm*torch.tanh(self.WiM(inp_m) + self.WhM(st["hm"])) + (1 - mm)*st["hm"]
            om, ac, qa, rm = self._man_params(hm)
            if mode == "teacher":
                d = torch.where(vis & (k >= C.K_START), man_k, d)
            sp_m, Pp_m, R_m = self._man_pred(s_m, P_m, om, ac, qa, rm, dtk, vx2, vy2, sbar)
            su_m, Pu_m, nu_m, S_m = kf_update(sp_m, Pp_m, z, R_m)
            s_m = mm*su_m + (1 - mm)*sp_m; P_m = mP*Pu_m + (1 - mP)*Pp_m
            fm_now = resid_feats(nu_m, S_m, sp_m[:, 2:4])*avail.unsqueeze(-1)
            fm_prev = mm*fm_now + (1 - mm)*st["fm_prev"]
            out["om"], out["ac"], out["d"] = om, ac, d
        if imm:                                   # вероятность манёвра: Байес + ограниченная поправка g
            ll = torch.stack([loglik(nu, S), loglik(nu_m, S_m)], -1)
            post = torch.softmax(ll + torch.log(cbar.clamp(min=1e-12)), -1)
            fin = torch.isfinite(post).all(-1) & torch.isfinite(ll).all(-1)
            lp = torch.logit(cbar[:, 1].clamp(1e-6, 1 - 1e-6))
            dl = torch.nan_to_num(ll[:, 1] - ll[:, 0], nan=0.0, posinf=50.0, neginf=-50.0).clamp(-50, 50)
            ell = lp + dl
            x = torch.cat([torch.stack([ell/10, lp/10, dl/10], -1), fc, fm_now,
                           torch.stack([om/C.OMEGA_MAX, ac/C.ACCEL_MAX, st["gap_prev"], dtk/C.T_NORM], -1)], -1)
            x = torch.nan_to_num(x, nan=0.0).clamp(-C.NU_CLIP, C.NU_CLIP)
            g = self.g3(torch.tanh(self.g2(torch.tanh(self.g1(x)))))[:, 0]
            glogit = torch.where(fin, ell + C.G_CLIP*torch.tanh(g/C.G_CLIP), torch.zeros_like(ell))
            pg = torch.sigmoid(glogit)
            post = torch.stack([1 - pg, pg], -1)
            upd = (vis & (k >= C.K_START) & fin).unsqueeze(-1)
            mu = torch.where(upd, post, cbar)
            mu = torch.where((k < C.K_START).unsqueeze(-1), torch.tensor([1.0, 0.0], device=dev).expand(B, 2), mu)
            mu = mu.clamp(min=C.MU_MIN); mu = mu/mu.sum(-1, keepdim=True)
            out["glogit"] = glogit
        new = {"s_c": s_c, "P_c": P_c, "s_m": s_m, "P_m": P_m, "hc": hc, "hm": hm,
               "nu_prev": mm*nu + (1 - mm)*st["nu_prev"], "fm_prev": fm_prev, "z_prev": mm*z + (1 - mm)*st["z_prev"],
               "gap_prev": 1.0 - m, "mu": mu, "d": d, "k": k + 1, "esc": esc}
        out["s"], out["P"] = self.output(new, mode)
        return new, out
 
    @staticmethod
    def output(st, mode="imm"):
        """Оценка s, P: imm — смесь по μ; teacher — активный фильтр; cv — CV-фильтр."""
        if mode == "cv": return st["s_c"], st["P_c"]
        if mode == "teacher":
            dd = st["d"][:, None]; dd2 = dd[..., None]
            return dd*st["s_m"] + (1 - dd)*st["s_c"], dd2*st["P_m"] + (1 - dd2)*st["P_c"]
        wm = st["mu"][:, 1:2]; wm2 = wm.unsqueeze(-1)
        s = (1 - wm)*st["s_c"] + wm*st["s_m"]
        dc, dm = (st["s_c"] - s).unsqueeze(-1), (st["s_m"] - s).unsqueeze(-1)
        return s, (1 - wm2)*(st["P_c"] + dc @ dc.transpose(1, 2)) + wm2*(st["P_m"] + dm @ dm.transpose(1, 2))
 
    # ── проход по трассам (обучение, оценка) ──
    def forward(self, z, eps, dt, obs, mode="imm", man_true=None, valid=None):
        """z [B,N,2], eps [B,2], dt [B,N], obs [B,N]. Возвращает словарь тензоров [B,N,…]:
           s, P (выход), s_c, P_c, s_m, P_m, mu (μ_M), om, ac, glogit."""
        B, N, _ = z.shape; dev = z.device
        valid = torch.ones(B, N, device=dev) if valid is None else valid
        esc = torch.stack([eps[:, 0].clamp(min=1e-6), eps[:, 1].clamp(min=1e-6)], -1)
        st = self.init_state(z[:, 0], esc); R = {}
        for k in range(N):
            st, o = self.step(st, z[:, k], dt[:, k], obs[:, k], mode, valid[:, k],
                              None if man_true is None else man_true[:, k])
            o.update(s_c=st["s_c"], P_c=st["P_c"], s_m=st["s_m"], P_m=st["P_m"], mu=st["mu"][:, 1])
            for key, v in o.items(): R.setdefault(key, []).append(v)
            if C.TBPTT and (k + 1) % C.TBPTT == 0:
                st = {key: v.detach() for key, v in st.items()}
        return {key: torch.stack(v, 1) for key, v in R.items()}
 
 
# ══════════════════════════════════════════════════════════════════
#  Пошаговый режим для трекера (без градиента)
# ══════════════════════════════════════════════════════════════════
class Track:
    """Интерфейс фильтра для tracker.py (тот же у classic.KFTrack):
       start(z0, esc, dt) — состояние после первой отметки; step(st, z, dt, m) — обзор (m = 0 — пропуск);
       prior(st, dt) — прогноз отметки на следующий обзор без изменения состояния: z_c, S_c, z_m, S_m, cM (μ̄ манёвра),
       z, S, v (смесь по μ̄), mu, om, ac; out(st) — оценка s, P."""
    def __init__(self, model, calib=None):
        self.M = model.eval(); self.dev = next(model.parameters()).device; self.calib = calib
        for p in model.parameters(): p.requires_grad_(False)
 
    @torch.no_grad()
    def start(self, z0, esc, dt):
        st = self.M.init_state(z0, esc)
        st = self.M.step(st, z0, dt, torch.ones(z0.shape[0], device=self.dev))[0]
        st["nmiss"] = torch.zeros(z0.shape[0], device=self.dev); return st
 
    @torch.no_grad()
    def step(self, st, z, dt, m):
        new = self.M.step(st, z, dt, m)[0]
        new["nmiss"] = (st["nmiss"] + 1)*(1 - m); return new                # обзоров без отметки подряд
 
    def kappa(self, st, dt):
        """Множитель ковариации прогноза отметки по калибровке (T, был ли пропуск перед обзором); без калибровки — 1."""
        if self.calib is None: return torch.ones_like(dt)
        edges = torch.tensor(self.calib["T_edges"], device=dt.device)
        i = (torch.bucketize(dt, edges) - 1).clamp(0, len(edges) - 2)
        k = torch.tensor([self.calib["k_vis"], self.calib["k_gap"]], device=dt.device)
        return k[(st["nmiss"] > 0).long(), i]
 
    @staticmethod
    def out(st): return NNFilter.output(st, "imm")
 
    @torch.no_grad()
    def prior(self, st, dt):
        M = self.M; dtk = dt.clamp(min=1e-6); esc = st["esc"]; vx2, vy2 = esc[:, 0]**2, esc[:, 1]**2
        sbar = 0.5*(esc[:, 0] + esc[:, 1])
        cbar, w = M._mix(st["mu"], None)
        s_c, s_m, P_c, P_m = M._apply_mix(w, st["s_c"], st["s_m"], st["P_c"], st["P_m"])
        sp_c, Pp_c, R_c = M._cv_pred(st["hc"], s_c, P_c, dtk, vx2, vy2)
        om, ac, qa, rm = M._man_params(st["hm"])
        sp_m, Pp_m, R_m = M._man_pred(s_m, P_m, om, ac, qa, rm, dtk, vx2, vy2, sbar)
        S_c = Pp_c[:, :2, :2] + torch.diag_embed(R_c); S_m = Pp_m[:, :2, :2] + torch.diag_embed(R_m)
        kap = self.kappa(st, dtk)[:, None, None]; S_c = kap*S_c; S_m = kap*S_m       # калибровка S (C.CALIB)
        cM = cbar[:, 1]; a = cM[:, None]
        z = (1 - a)*sp_c[:, :2] + a*sp_m[:, :2]
        dc, dm = (sp_c[:, :2] - z).unsqueeze(-1), (sp_m[:, :2] - z).unsqueeze(-1)
        S = (1 - a)[..., None]*(S_c + dc @ dc.transpose(1, 2)) + a[..., None]*(S_m + dm @ dm.transpose(1, 2))
        v = (1 - a)*sp_c[:, 2:4] + a*sp_m[:, 2:4]
        return {"z_c": sp_c[:, :2], "S_c": S_c, "z_m": sp_m[:, :2], "S_m": S_m, "cM": cM,
                "z": z, "S": 0.5*(S + S.transpose(1, 2)), "v": v, "mu": st["mu"][:, 1], "om": om, "ac": ac}
 
 
# ══════════════════════════════════════════════════════════════════
#  Метки и потери
# ══════════════════════════════════════════════════════════════════
def true_targets(ds):
    """Эффективные ω и продольное ускорение (поперечная часть ускорения даёт ω). [B,N]"""
    v = ds.STATE[..., 2:4]; sp = v.norm(dim=-1).clamp(min=1.0); u = v/sp.unsqueeze(-1)
    up = torch.stack([-u[..., 1], u[..., 0]], -1)
    a_par = (ds.AC*u).sum(-1); a_per = (ds.AC*up).sum(-1)
    return (ds.OM + a_per/sp).clamp(-C.OMEGA_MAX, C.OMEGA_MAX), a_par.clamp(-C.ACCEL_MAX, C.ACCEL_MAX)
 
 
def labels(ds):
    """man — манёвр по генератору; y — значимый манёвр; use — 0 у незначимого манёвра."""
    v = ds.STATE[..., 2:4].norm(dim=-1)
    a = torch.maximum(ds.OM.abs()*v, ds.AC.norm(dim=-1))
    man = (ds.OM.abs() > 1e-6) | (ds.AC.abs().sum(-1) > 1e-6)
    sig = 0.5*a*(C.SIG_STEPS*ds.DT)**2 >= C.SIG_K*ds.EPS.mean(-1, keepdim=True)
    return man.float(), (man & sig).float(), (~man | sig).float()
 
 
class _Labeled(torch.utils.data.Dataset):
    def __init__(self, ds):
        self.ds = ds; self.man, self.y, self.use = labels(ds); self.om_t, self.a_t = true_targets(ds)
    def __len__(self): return len(self.ds)
    def __getitem__(self, i):
        return (*self.ds[i], self.man[i], self.y[i], self.use[i], self.om_t[i], self.a_t[i])
 
 
def make_data(n, mix, ct, ca, seed, gap=None):
    return _Labeled(D.make_mixed(n, ct_frac=ct, ca_frac=ca, kinds=mix, seed=seed,
                                 gap=C.GAP_FRAC if gap is None else gap))
 
 
def state_loss(s, P, st, dt, w):
    """RMSE положения + W_VEL·RMSE(скорость·T) + LAMBDA_CAL·NLL положения на точках с весом w."""
    den = w.sum().clamp(min=1)
    ep = ((s[..., :2] - st[..., :2])**2).sum(-1); ev = (((s[..., 2:4] - st[..., 2:4])*dt.unsqueeze(-1))**2).sum(-1)
    L = ((ep*w).sum()/den + 1e-8).sqrt() + C.W_VEL*((ev*w).sum()/den + 1e-8).sqrt()
    if C.LAMBDA_CAL > 0:
        e = (s[..., :2] - st[..., :2]).detach(); I2 = torch.eye(2, device=s.device)
        Pp = torch.where((w > 0)[..., None, None], P[..., :2, :2], I2) + 1e-3*I2
        nees = torch.einsum("bni,bnij,bnj->bn", e, torch.linalg.inv(Pp), e)
        nll = 0.5*(nees + torch.logdet(Pp)); ok = torch.isfinite(nll)          # невычислимые точки — без калибровки
        L = L + C.LAMBDA_CAL*(torch.where(ok, nll, torch.zeros_like(nll))*w).sum()/den
    return L
 
 
def _aux(out, om_t, a_t, w):
    den = w.sum().clamp(min=1)
    return (C.LAMBDA_OM*((((out["om"] - om_t)**2)*w).sum()/den + 1e-8).sqrt()
            + C.LAMBDA_AC*((((out["ac"] - a_t)**2)*w).sum()/den + 1e-8).sqrt()/C.ACCEL_MAX*C.OMEGA_MAX)
 
 
def batch_loss(model, b, mode):
    eps, z, st, dt, omt, act, obs, ln, man, y, use, om_t, a_t = [t.to(C.DEVICE) for t in b]
    N = z.shape[1]; k = torch.arange(N, device=C.DEVICE)[None, :]
    valid = (k < ln[:, None]).float()
    fmode = {"cv": "cv", "teacher": "teacher", "imm_g": "imm", "imm_gm": "imm"}[mode]
    out = model(z, eps, dt, obs, mode=fmode, man_true=man, valid=valid)
    if mode == "cv":
        return state_loss(out["s_c"], out["P_c"], st, dt, valid)
    if mode == "teacher":                         # модуль манёвра там, где он активен (d); ω, a — на всех видимых точках
        return state_loss(out["s_m"], out["P_m"], st, dt, valid*out["d"]) + _aux(out, om_t, a_t, valid*obs)
    ref = 0.5*(C.REF_CV + C.REF_M)                # imm_g / imm_gm: выход по классам точек + BCE(μ_M)
    L = ref*(state_loss(out["s"], out["P"], st, dt, valid*(1 - man))/C.REF_CV
             + state_loss(out["s"], out["P"], st, dt, valid*man)/C.REF_M)
    far = torch.ones_like(man)
    for i in range(1, C.BCE_MASK + 1):
        ch = (man[:, i:] != man[:, :-i]).float()
        far[:, i:] = far[:, i:]*(1 - ch); far[:, :-i] = far[:, :-i]*(1 - ch)
    w = valid*obs*(k >= C.K_START).float()*use*far
    pw = ((w*(1 - y)).sum()/(w*y).sum().clamp(min=1)).detach()
    L = L + C.LAMBDA_BCE*(Fn.binary_cross_entropy_with_logits(out["glogit"], y, reduction="none", pos_weight=pw)*w).sum()/w.sum().clamp(min=1)
    if mode == "imm_gm":
        L = L + C.AUX_FT*_aux(out, om_t, a_t, valid*obs*(man + C.AUX_CV_W*(1 - man)))
    return L
 
 
# ══════════════════════════════════════════════════════════════════
#  Сохранение
# ══════════════════════════════════════════════════════════════════
def save(model, path, stage=None, extra=None):
    meta = {"profile": C.PROFILE, "sizes": (model.hid_cv, model.hid_m, model.g_hid), "stage": stage,
            "T_RANGE": C.T_RANGE, "IMM": (C.IMM_A, C.IMM_B), "G_CLIP": C.G_CLIP, **(extra or {})}
    torch.save({"sd": model.state_dict(), "meta": meta}, path); print(f"[OK] → {path}")
 
 
def load(path):
    """Чекпоинт → NNFilter (размеры — из чекпоинта). Веса, которых в модели нет, пропускаются с предупреждением."""
    ck = torch.load(path, map_location=C.DEVICE); sd = ck["sd"]; meta = ck.get("meta", {})
    sizes = meta.get("sizes") or (sd["WhhX.weight"].shape[0], sd["WhM.weight"].shape[0], sd["g1.weight"].shape[0])
    m = NNFilter(*sizes).to(C.DEVICE); own = m.state_dict()
    ok = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
    bad = [k for k in own if k not in ok and k not in ("Pi", "dz_log")]
    if bad: raise RuntimeError(f"{path}: нет весов {bad}")
    m.load_state_dict(ok, strict=False)
    if "dz_log" not in sd: m.dz_log.fill_(0.0)          # чекпоинт до введения slog: вход Δz/σ без сжатия
    if meta.get("profile") and meta["profile"] != C.PROFILE:
        print(f"[!] {path}: фильтр обучен в профиле {meta['profile']}, сейчас {C.PROFILE}")
    return m
 
 
def calib_path(): return os.path.join(os.path.dirname(C.ckpt("filter")), "s_calib.json")
 
 
def tracker_filter(path=None, calib=None):
    """Фильтр для трекера: Track(load(path)); path=None — ckpt/<профиль>/filter.pt.
       calib: None — по C.CALIB (калибровка S из ckpt/<профиль>/s_calib.json, если файл есть); False — без неё."""
    use = C.CALIB if calib is None else calib; cal = None
    if use and os.path.exists(calib_path()):
        with open(calib_path()) as f: cal = json.load(f)
    return Track(load(path or C.ckpt("filter")), cal)
 
 
# ══════════════════════════════════════════════════════════════════
#  Обучение
# ══════════════════════════════════════════════════════════════════
@torch.no_grad()
def quick_eval(model, mode, n=300, seed=777):
    """СКО положения выхода (видимые точки после K_START) на смеси видов движения, м."""
    model.eval(); ds = make_data(n, C.MIX_MAN, 0.45, 0.45, seed)
    eps, z, st, dt, obs, ln = (t.to(C.DEVICE) for t in (ds.ds.EPS, ds.ds.Z, ds.ds.STATE, ds.ds.DT, ds.ds.OBS, ds.ds.lengths))
    N = z.shape[1]; k = torch.arange(N, device=C.DEVICE)[None, :]; valid = (k < ln[:, None]).float()
    fmode = {"cv": "cv", "teacher": "teacher", "imm_g": "imm", "imm_gm": "imm"}[mode]
    out = model(z, eps, dt, obs, mode=fmode, man_true=ds.man.to(C.DEVICE), valid=valid)
    w = valid*obs*(k >= C.K_START).float()
    e = lambda s: float((((s[..., :2] - st[..., :2])**2).sum(-1)*w).sum()/w.sum())**0.5
    ez = float((((z - st[..., :2])**2).sum(-1)*w).sum()/w.sum())**0.5
    print(f"  проверка ({n} трасс, смесь видов): измерения {ez:.1f} м, выход {e(out['s']):.1f} м")
 
 
def train_stage(model, label, mode, mix, ct, ca, epochs, n_traj, seed):
    params = {"cv": model.p_cv, "teacher": model.p_man, "imm_g": model.p_g,
              "imm_gm": lambda: model.p_man() + model.p_g()}[mode]()
    for p in model.parameters(): p.requires_grad_(False)
    for p in params: p.requires_grad_(True)
    print(f"\n══ СТАДИЯ {label} [{mode}]: смесь {mix}, CT={ct:.0%} CA={ca:.0%}, эпох {epochs}, "
          f"трасс {n_traj}, обучаемых параметров {sum(p.numel() for p in params)}")
    dl = torch.utils.data.DataLoader(make_data(n_traj, mix, ct, ca, seed), batch_size=C.BATCH, shuffle=True)
    if mode == "imm_gm":
        opt = torch.optim.Adam([{"params": model.p_man(), "lr": C.LR_MAN_FT}, {"params": model.p_g(), "lr": C.LR}], weight_decay=C.WD)
    else:
        opt = torch.optim.Adam(params, lr=C.LR, weight_decay=C.WD)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=8, min_lr=1e-4)
    names = {id(p): n for n, p in model.named_parameters()}
    for ep in range(1, epochs + 1):
        model.train(); t0 = time.time(); tot = 0.; nb = 0; skip_l = 0; skip_g = 0; bad = set()
        for b in dl:
            loss = batch_loss(model, b, mode)
            if not torch.isfinite(loss): skip_l += 1; continue
            opt.zero_grad(); loss.backward()
            nonfin = [names[id(p)] for p in params if p.grad is not None and not torch.isfinite(p.grad).all()]
            if nonfin: skip_g += 1; bad.update(n.split(".")[0] for n in nonfin); continue
            nn.utils.clip_grad_norm_(params, C.GRAD_CLIP); opt.step(); tot += loss.item(); nb += 1
        sch.step(tot/max(nb, 1))
        why = []
        if skip_l: why.append(f"потеря не число: {skip_l}")
        if skip_g: why.append(f"градиент не число: {skip_g} ({', '.join(sorted(bad))})")
        print(f"  эпоха {ep:3d}/{epochs}: потеря {tot/max(nb, 1):.4f}  ({time.time() - t0:.0f} с"
              + (f"; пропущено батчей {skip_l + skip_g} из {skip_l + skip_g + nb} — " + "; ".join(why) if why else "") + ")")
    return model
 
 
def train(first=None, init=None, stages=None, n_traj=None, out=None, seed=0, prefix=""):
    """Стадии C.STAGES_FILTER (начиная с first); после каждой — ckpt/<профиль>/filter_<prefix><метка>.pt,
       в конце — out (по умолчанию ckpt/<профиль>/filter.pt)."""
    stages = stages or C.STAGES_FILTER; n_traj = n_traj or C.N_TRAJ
    torch.manual_seed(seed); np.random.seed(seed)
    model = load(init) if init else NNFilter().to(C.DEVICE)
    print(C.summary())
    i0 = [s[0] for s in stages].index(first) if first else 0
    for i, (label, mode, mix, ct, ca, ep) in enumerate(stages[i0:], i0):
        train_stage(model, label, mode, mix, ct, ca, ep, n_traj, seed=1000 + 17*i)
        save(model, C.ckpt("filter", prefix + label), stage=label); quick_eval(model, mode)
    save(model, out or C.ckpt("filter"), stage=stages[-1][0])
    return model
 
 
def finetune(init, epochs=10, n_traj=None, out=None, stage=("F", "imm_gm", C.MIX_MAN, 0.45, 0.45)):
    """Дообучение готового фильтра (по умолчанию — как стадия imm_gm) на данных текущего профиля."""
    label, mode, mix, ct, ca = stage
    return train(init=init, stages=[(label, mode, mix, ct, ca, epochs)], n_traj=n_traj,
                 out=out or C.ckpt("filter", "ft"), prefix="ft_")
 
 
def smoke():
    """Проверка кода: 1 эпоха на стадию, 200 трасс."""
    st = [(l, m, mix, ct, ca, 1) for (l, m, mix, ct, ca, _) in C.STAGES_FILTER]
    return train(stages=st, n_traj=200, out=C.ckpt("filter", "smoke"), prefix="smoke_")
 