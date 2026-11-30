# -*- coding: utf-8 -*-
"""
nn_filter2.py — нейросетевой фильтр, вариант 2: ковариации из физики манёвра, причинный прогноз, NLL прогноза.
Структура (две ветви, смешивание IMM, поправка g, выход — смесь) — как в nn_filter.py. Отличия:

1. Причинность. Прогноз на обзор k задаёт состояние сети h_{k−1} (данные до k−1); затем отметка z_k обновляет ветви,
   и только после этого сеть получает невязку обзора k и обновляет h_k. В nn_filter.py сеть видела z_k (через Δz)
   до прогноза — S на обучении «знала» отметку, а в трекере (Track.prior) — нет.
2. Шум процесса — неизвестное ускорение, постоянное на обзоре (дисперсия положения ∝ T⁴), плюс малый белый шум:
       Q(T) = G(T)·A·G(T)ᵀ + Q_W2·Q_WNA(T),   G = [T²/2·I; T·I],   A = U·diag(σ∥², σ⊥²)·Uᵀ, U = [u, n] по скорости.
   CV-ветвь: σ∥, σ⊥ — допустимое ускорение, м/с² (≤ A_SIG_MAX); поправка прогноза Δf = G·U·m_a, m_a — ожидаемое
   ускорение вдоль/поперёк курса (вместо свободного 4-вектора). Ветвь манёвра: σ∥ = σ_â, σ⊥ = |v|·σ_ω.
3. Шум измерения R = diag(σx², σy²) — параметр датчика, не обучается.
4. Входы сетей порядка единицы: невязки, приведённые к единичной ковариации вдоль/поперёк скорости (при правильном
   фильтре — N(0, 1)), мягко ограниченные 5·tanh(x/5); T/T_max; ln(σ/30 м); признак отметки; длина пропуска/3;
   ln(1 + |v̂|·T/σ)/5. Сырое Δz/σ не подаётся.
5. Потеря: как в nn_filter.py (точность + NLL оценки, в том числе на обзорах пропуска) + C.LAMBDA_PRED·NLL прогноза:
       −ln[(1 − μ̄)·N(ν_c; 0, S_c) + μ̄·N(ν_m; 0, S_m)]   (CV: только ν_c; учитель: активная ветвь).
   Минимум E[½νᵀS⁻¹ν + ½ln det S] по S — при S = E[ννᵀ]: S согласована по построению (E[NIS] = 2).

Трекер: nn_filter.Track (интерфейс прежний). Чекпоинт — ckpt/<профиль>/filter2.pt.
Запуск:  import nn_filter2 as NF2
         NF2.smoke()                          — проверка кода: 1 эпоха на стадию, 200 трасс
         NF2.train()                          — все стадии C.STAGES_FILTER → ckpt/<профиль>/filter2.pt
         NF2.train(first="S", init=путь)      — продолжить со стадии
         NF2.finetune()                       — дообучить все части от filter2.pt → filter2_ft.pt (C.FT2_*)
"""
import os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

import config as C
import nn_filter as NF1
from nn_filter import unit, F_cv, F_ct, kf_update, loglik, make_data, state_loss, _aux, Track

IN_CV, IN_M = 7, 11            # входы: CV-сеть [w_c(2), контекст(5)]; сеть манёвра [w_c(2), w_m(2), контекст(5), ω̂, â]
G_IN = NF1.G_IN


# ══════════════════════════════════════════════════════════════════
#  Формулы
# ══════════════════════════════════════════════════════════════════
def G_mat(dt):
    """G(T) [B,4,2]: положение += T²/2·a, скорость += T·a."""
    B = dt.shape[0]; G = torch.zeros(B, 4, 2, device=dt.device)
    G[:, 0, 0] = G[:, 1, 1] = dt**2/2; G[:, 2, 0] = G[:, 3, 1] = dt; return G


def Q_wna(dt, q):
    """Белый шум ускорения интенсивности q (м²/с³) по каждой оси [B,4,4]."""
    B = dt.shape[0]; Q = torch.zeros(B, 4, 4, device=dt.device)
    a, b, c = q*dt**3/3, q*dt**2/2, q*dt
    Q[:, 0, 0] = Q[:, 1, 1] = a; Q[:, 0, 2] = Q[:, 2, 0] = Q[:, 1, 3] = Q[:, 3, 1] = b; Q[:, 2, 2] = Q[:, 3, 3] = c
    return Q


def frame(v):
    """U [B,2,2]: столбцы — направление скорости u и нормаль n."""
    u = unit(v); n = torch.stack([-u[:, 1], u[:, 0]], -1); return torch.stack([u, n], -1)


def Q_acc(dt, U, sig, q_w):
    """G·U·diag(σ∥², σ⊥²)·Uᵀ·Gᵀ + q_w·Q_WNA — шум процесса [B,4,4]; sig [B,2] — σ∥, σ⊥, м/с²; q_w — м²/с³."""
    A = torch.einsum("bij,bj,bkj->bik", U, sig**2, U); G = G_mat(dt)
    return torch.einsum("bij,bjk,blk->bil", G, A, G) + Q_wna(dt, q_w)


def white(nu, S, v):
    """Невязка, приведённая к единичной дисперсии вдоль/поперёк направления v; мягкое ограничение 5·tanh(x/5). [B,2]"""
    U = frame(v); u, n = U[..., 0], U[..., 1]
    su = torch.einsum("bi,bij,bj->b", u, S, u).clamp(min=1e-9).sqrt()
    sn = torch.einsum("bi,bij,bj->b", n, S, n).clamp(min=1e-9).sqrt()
    w = torch.stack([(nu*u).sum(-1)/su, (nu*n).sum(-1)/sn], -1)
    return 5*torch.tanh(torch.nan_to_num(w)/5)


# ══════════════════════════════════════════════════════════════════
#  Модель
# ══════════════════════════════════════════════════════════════════
class NNFilter2(NF1.NNFilter):
    def __init__(self, hid_cv=None, hid_m=None, g_hid=None):
        nn.Module.__init__(self)
        self.hid_cv, self.hid_m, self.g_hid = hid_cv or C.HID_CV, hid_m or C.HID_M, g_hid or C.G_HID
        H, HM, HG = self.hid_cv, self.hid_m, self.g_hid
        self.WihX = nn.Linear(IN_CV, H); self.WhhX = nn.Linear(H, H, bias=False)                   # CV-ветвь
        self.head_F = nn.Linear(H, 2); self.head_Q = nn.Linear(H, 2)                              # m_a; σ∥, σ⊥
        self.WiM = nn.Linear(IN_M, HM); self.WhM = nn.Linear(HM, HM, bias=False)                  # ветвь манёвра
        self.m_om = nn.Linear(HM, 1); self.m_ac = nn.Linear(HM, 1); self.m_qa = nn.Linear(HM, 2)  # ω̂, â; σ_â, σ_ω
        self.g1 = nn.Linear(G_IN, HG); self.g2 = nn.Linear(HG, HG); self.g3 = nn.Linear(HG, 1)
        self._init2()
        self.register_buffer("Pi", torch.tensor([[1 - C.IMM_A, C.IMM_A], [C.IMM_B, 1 - C.IMM_B]]))
        self.register_buffer("q_w", torch.tensor(float(C.Q_W2)))              # белый шум ускорения, м²/с³
        self.register_buffer("qw_beta", torch.tensor(0.0))                     # q_w(T) = q_w·(T/C.QW_TREF)^β; β = 0 — как раньше

    def _init2(self):
        for m in [self.WihX, self.WiM, self.g1, self.g2]:
            nn.init.xavier_uniform_(m.weight); nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.WhhX.weight); nn.init.orthogonal_(self.WhM.weight)
        nn.init.zeros_(self.head_F.weight); nn.init.zeros_(self.head_F.bias)        # старт: m_a = 0 → прогноз CV
        for m in [self.head_Q, self.m_qa]:                                            # старт: σ ≈ 5 % предела
            nn.init.uniform_(m.weight, -0.05, 0.05); m.bias.data.fill_(-3.0)
        for m in [self.m_om, self.m_ac]:
            nn.init.uniform_(m.weight, -0.05, 0.05); nn.init.zeros_(m.bias)
        nn.init.zeros_(self.g3.weight); nn.init.zeros_(self.g3.bias)

    def p_cv(self):  return [*self.WihX.parameters(), *self.WhhX.parameters(), *self.head_F.parameters(), *self.head_Q.parameters()]
    def p_man(self): return [*self.WiM.parameters(), *self.WhM.parameters(), *self.m_om.parameters(),
                             *self.m_ac.parameters(), *self.m_qa.parameters()]

    def qw(self, dtk):
        """Интенсивность белого шума ускорения на обзоре периода dtk [B], м²/с³."""
        return self.q_w*(dtk/C.QW_TREF)**self.qw_beta

    # ── прогнозы (сигнатуры — как в nn_filter.py: их вызывает nn_filter.Track.prior) ──
    def _cv_pred(self, hc, s_c, P_c, dtk, vx2, vy2):
        U = frame(s_c[:, 2:4]); G = G_mat(dtk); Fc = F_cv(dtk)
        m_a = C.A_SIG_MAX*torch.tanh(self.head_F(hc)); sig = C.A_SIG_MAX*torch.sigmoid(self.head_Q(hc))
        sp = torch.einsum("bij,bj->bi", Fc, s_c) + torch.einsum("bij,bjk,bk->bi", G, U, m_a)
        Pp = torch.einsum("bij,bjk,blk->bil", Fc, P_c, Fc) + Q_acc(dtk, U, sig, self.qw(dtk))
        return sp, Pp, torch.stack([vx2, vy2], -1)

    def _man_params(self, hm):
        om = C.OMEGA_MAX*torch.tanh(self.m_om(hm))[:, 0]; ac = C.ACCEL_MAX*torch.tanh(self.m_ac(hm))[:, 0]
        q = torch.sigmoid(self.m_qa(hm)); sig = torch.stack([C.ACCEL_MAX*q[:, 0], C.OMEGA_MAX*q[:, 1]], -1)   # σ_â, σ_ω
        return om, ac, sig, None

    def _man_pred(self, s_m, P_m, om, ac, qa, rm, dtk, vx2, vy2, sbar):
        U = frame(s_m[:, 2:4]); Fm = F_ct(om, dtk)
        sp = torch.einsum("bij,bj->bi", Fm, s_m) + NF1.acc_term(ac, dtk, U[..., 0])
        sig = torch.stack([qa[:, 0], s_m[:, 2:4].norm(dim=-1)*qa[:, 1]], -1)            # σ∥ = σ_â, σ⊥ = |v|·σ_ω
        Pp = torch.einsum("bij,bjk,blk->bil", Fm, P_m, Fm) + Q_acc(dtk, U, sig, self.qw(dtk))
        return sp, Pp, torch.stack([vx2, vy2], -1)

    # ── начальное состояние ──
    def init_state(self, z0, esc):
        st = super().init_state(z0, esc); B = z0.shape[0]; dev = z0.device
        st.update(gap_run=torch.zeros(B, device=dev), om_prev=torch.zeros(B, device=dev), ac_prev=torch.zeros(B, device=dev))
        return st

    @staticmethod
    def _context(dtk, esc, m, gap_run, v):
        sb = 0.5*(esc[:, 0] + esc[:, 1])
        return torch.stack([dtk/C.T_RANGE[1], torch.log(sb/30.0), m, gap_run/3.0,
                            torch.log1p(v.norm(dim=-1)*dtk/sb)/5.0], -1)

    # ── один обзор ──
    def step(self, st, z, dt, m, mode="imm", valid=None, man_k=None):
        """Как nn_filter.NNFilter.step, но прогноз — по h_{k−1}, сети обновляются после отметки. out["nll"] — NLL прогноза."""
        B = z.shape[0]; dev = z.device
        z = torch.nan_to_num(z); dtk = dt.clamp(min=1e-6); mm = m.unsqueeze(-1); mP = mm.unsqueeze(-1)
        valid = torch.ones(B, device=dev) if valid is None else valid; vv = valid.unsqueeze(-1)
        esc = st["esc"]; vx2, vy2 = esc[:, 0]**2, esc[:, 1]**2; sbar = 0.5*(esc[:, 0] + esc[:, 1])
        k = st["k"]; kok = (k >= C.K_START).float(); vis = (m > 0.5) & (valid > 0.5)
        run_man = mode in ("teacher", "imm"); imm = mode == "imm"
        s_c, s_m, P_c, P_m, d, mu = st["s_c"], st["s_m"], st["P_c"], st["P_m"], st["d"], st["mu"]
        cbar = None
        if imm:
            cbar, w = self._mix(mu, m < 0.5); s_c, s_m, P_c, P_m = self._apply_mix(w, s_c, s_m, P_c, P_m)
        elif run_man:
            a1, a2 = d[:, None], d[:, None, None]
            s_c, P_c, s_m, P_m = (a1*s_m.detach() + (1 - a1)*s_c, a2*P_m.detach() + (1 - a2)*P_c,
                                  (1 - a1)*s_c.detach() + a1*s_m, (1 - a2)*P_c.detach() + a2*P_m)
        # прогноз и обновление CV-ветви (по h_{k−1})
        sp_c, Pp_c, R_c = self._cv_pred(st["hc"], s_c, P_c, dtk, vx2, vy2)
        su, Pu, nu, S = kf_update(sp_c, Pp_c, z, R_c)
        s_c = mm*su + (1 - mm)*sp_c; P_c = mP*Pu + (1 - mP)*Pp_c
        avail = m*kok
        w_c = white(nu, S, sp_c[:, 2:4])*mm
        gap_run = (st["gap_run"] + 1)*(1 - m)
        ctx = self._context(dtk, esc, m, gap_run, sp_c[:, 2:4])
        out = {}; hm = st["hm"]; om_p, ac_p = st["om_prev"], st["ac_prev"]
        ll_c = loglik(nu, S)
        if run_man:
            om, ac, qa, _ = self._man_params(st["hm"])
            if mode == "teacher": d = torch.where(vis & (k >= C.K_START), man_k, d)
            sp_m, Pp_m, R_m = self._man_pred(s_m, P_m, om, ac, qa, None, dtk, vx2, vy2, sbar)
            su_m, Pu_m, nu_m, S_m = kf_update(sp_m, Pp_m, z, R_m)
            s_m = mm*su_m + (1 - mm)*sp_m; P_m = mP*Pu_m + (1 - mP)*Pp_m
            w_m = white(nu_m, S_m, sp_m[:, 2:4])*mm
            hm = vv*torch.tanh(self.WiM(torch.cat([w_c, w_m, ctx, (om/C.OMEGA_MAX).unsqueeze(-1), (ac/C.ACCEL_MAX).unsqueeze(-1)], -1))
                               + self.WhM(st["hm"])) + (1 - vv)*st["hm"]
            ll_m = loglik(nu_m, S_m); om_p, ac_p = om, ac
            out["om"], out["ac"], out["d"] = om, ac, d
        hc = vv*torch.tanh(self.WihX(torch.cat([w_c, ctx], -1)) + self.WhhX(st["hc"])) + (1 - vv)*st["hc"]
        # NLL прогноза отметки
        if imm:
            lm = torch.logsumexp(torch.stack([torch.log(cbar[:, 0].clamp(min=1e-12)) + ll_c,
                                              torch.log(cbar[:, 1].clamp(min=1e-12)) + ll_m], -1), -1)
        elif run_man:
            lm = torch.where(d > 0.5, ll_m, ll_c)
        else:
            lm = ll_c
        out["nll"] = torch.nan_to_num(-lm, nan=0.0, posinf=0.0, neginf=0.0)
        if imm:                                   # вероятность манёвра: Байес + ограниченная поправка g
            ll = torch.stack([ll_c, ll_m], -1)
            post = torch.softmax(ll + torch.log(cbar.clamp(min=1e-12)), -1)
            fin = torch.isfinite(post).all(-1) & torch.isfinite(ll).all(-1)
            lp = torch.logit(cbar[:, 1].clamp(1e-6, 1 - 1e-6))
            dl = torch.nan_to_num(ll[:, 1] - ll[:, 0], nan=0.0, posinf=50.0, neginf=-50.0).clamp(-50, 50)
            ell = lp + dl
            x = torch.cat([torch.stack([ell/10, lp/10, dl/10], -1), w_c*avail.unsqueeze(-1), w_m*avail.unsqueeze(-1),
                           torch.stack([om/C.OMEGA_MAX, ac/C.ACCEL_MAX, st["gap_prev"], dtk/C.T_NORM], -1)], -1)
            x = torch.nan_to_num(x, nan=0.0).clamp(-C.NU_CLIP, C.NU_CLIP)
            g = self.g3(torch.tanh(self.g2(torch.tanh(self.g1(x)))))[:, 0]
            glogit = torch.where(fin, ell + C.G_CLIP*torch.tanh(g/C.G_CLIP), torch.zeros_like(ell))
            pg = torch.sigmoid(glogit); post = torch.stack([1 - pg, pg], -1)
            upd = (vis & (k >= C.K_START) & fin).unsqueeze(-1)
            mu = torch.where(upd, post, cbar)
            mu = torch.where((k < C.K_START).unsqueeze(-1), torch.tensor([1.0, 0.0], device=dev).expand(B, 2), mu)
            mu = mu.clamp(min=C.MU_MIN); mu = mu/mu.sum(-1, keepdim=True)
            out["glogit"] = glogit
        new = {"s_c": s_c, "P_c": P_c, "s_m": s_m, "P_m": P_m, "hc": hc, "hm": hm, "nu_prev": st["nu_prev"],
               "fm_prev": st["fm_prev"], "z_prev": mm*z + (1 - mm)*st["z_prev"], "gap_prev": 1.0 - m, "mu": mu, "d": d,
               "k": k + 1, "esc": esc, "gap_run": gap_run, "om_prev": om_p, "ac_prev": ac_p}
        out["s"], out["P"] = self.output(new, mode)
        return new, out


# ══════════════════════════════════════════════════════════════════
#  Потеря, сохранение, обучение
# ══════════════════════════════════════════════════════════════════
class _Capture(NNFilter2):
    """Модель, запоминающая выход последнего прохода — чтобы NLL прогноза считалась по тому же проходу, что и
       остальная потеря nn_filter.batch_loss (без второго прохода)."""
    def forward(self, *a, **kw):
        out = super().forward(*a, **kw); self._last_out = out; return out


def save(model, path, stage=None):
    NF1.save(model, path, stage, extra={"variant": 2, "Q_W2": float(model.q_w), "QW_BETA": float(model.qw_beta), "A_SIG_MAX": C.A_SIG_MAX, "LAMBDA_PRED": C.LAMBDA_PRED})


def load(path=None):
    path = path or C.ckpt("filter2")
    ck = torch.load(path, map_location=C.DEVICE); sd = ck["sd"]; meta = ck.get("meta", {})
    if meta.get("variant") != 2: raise RuntimeError(f"{path}: не чекпоинт nn_filter2 (variant = {meta.get('variant')})")
    m = _Capture(*meta["sizes"]).to(C.DEVICE); m.load_state_dict(sd, strict=False)
    if "q_w" not in sd: m.q_w.fill_(float(meta.get("Q_W2", C.Q_W2)))     # чекпоинт до буфера q_w
    fit = (C.QW_FIT or {}).get(os.path.splitext(os.path.basename(path))[0])        # подбор evaluate.fit_qw
    if fit is not None: m.q_w.fill_(float(fit[0])); m.qw_beta.fill_(float(fit[1]))
    if meta.get("profile") and meta["profile"] != C.PROFILE:
        print(f"[!] {path}: фильтр обучен в профиле {meta['profile']}, сейчас {C.PROFILE}")
    return m


def tracker_filter(path=None):
    """Фильтр для трекера и для evaluate.filter_eval: nn_filter.Track(load(path)), без калибровки κ.
       path — по умолчанию ckpt/<профиль>/filter2.pt."""
    return Track(load(path), None)


def train_stage(model, label, mode, mix, ct, ca, epochs, n_traj, seed):
    """Как nn_filter.train_stage, с потерей nn_filter2.batch_loss."""
    old = NF1.batch_loss
    try:
        NF1.batch_loss = _wrapped(old)
        return NF1.train_stage(model, label, mode, mix, ct, ca, epochs, n_traj, seed)
    finally:
        NF1.batch_loss = old


def _wrapped(base):
    def bl(model, b, mode):
        model._last_out = None; L = base(model, b, mode)
        eps, z, st, dt, omt, act, obs, ln = [t.to(C.DEVICE) for t in b[:8]]
        N = z.shape[1]; k = torch.arange(N, device=C.DEVICE)[None, :]
        w = (k < ln[:, None]).float()*obs*(k >= 1).float()
        return L + C.LAMBDA_PRED*(model._last_out["nll"]*w).sum()/w.sum().clamp(min=1)
    return bl


def train(first=None, init=None, stages=None, n_traj=None, out=None, seed=0, prefix=""):
    """Стадии C.STAGES_FILTER (с first); после каждой — ckpt/<профиль>/filter2_<prefix><метка>.pt, в конце — out
       (по умолчанию ckpt/<профиль>/filter2.pt)."""
    stages = stages or C.STAGES_FILTER; n_traj = n_traj or C.N_TRAJ
    torch.manual_seed(seed); np.random.seed(seed)
    model = load(init) if init else _Capture().to(C.DEVICE)
    print(C.summary() + "\n  вариант 2: причинный прогноз, Q = G·A·Gᵀ (T⁴), R = σ², NLL прогноза")
    i0 = [s[0] for s in stages].index(first) if first else 0
    for i, (label, mode, mix, ct, ca, ep) in enumerate(stages[i0:], i0):
        train_stage(model, label, mode, mix, ct, ca, ep, n_traj, seed=1000 + 17*i)
        save(model, C.ckpt("filter2", prefix + label), stage=label); NF1.quick_eval(model, mode)
    save(model, out or C.ckpt("filter2"), stage=stages[-1][0])
    return model


def smoke():
    """Проверка кода: 1 эпоха на стадию, 200 трасс."""
    st = [(l, m, mix, ct, ca, 1) for (l, m, mix, ct, ca, _) in C.STAGES_FILTER]
    return train(stages=st, n_traj=200, out=C.ckpt("filter2", "smoke"), prefix="smoke_")


# ══════════════════════════════════════════════════════════════════
#  Дообучение всех частей (после filter_eval: q_w, оценка ускорения â, CV-ветвь)
# ══════════════════════════════════════════════════════════════════
def finetune(init=None, epochs=None, n_traj=None, out=None, seed=0):
    """Дообучение готового НФ2 — все части сразу (CV-ветвь, модуль манёвра, g), режим imm:
       q_w → C.FT2_Q_W; якорь â, ω̂ без притягивания к нулю на прямых (C.FT2_AUX_CV_W); вес ошибки â — C.FT2_LAMBDA_AC.
       init — по умолчанию ckpt/<профиль>/filter2.pt; результат — ckpt/<профиль>/filter2_ft.pt."""
    init = init or C.ckpt("filter2"); out = out or C.ckpt("filter2", "ft")
    epochs = epochs or C.FT2_EPOCHS; n_traj = n_traj or C.N_TRAJ
    torch.manual_seed(seed); np.random.seed(seed)
    model = load(init); model.q_w.fill_(float(C.FT2_Q_W))
    keep = (C.AUX_CV_W, C.LAMBDA_AC)
    C.AUX_CV_W, C.LAMBDA_AC = C.FT2_AUX_CV_W, C.FT2_LAMBDA_AC
    try:
        params = model.p_cv() + model.p_man() + model.p_g()
        print(f"{C.summary()}\n  дообучение НФ2 от {init}: q_w = {float(model.q_w):g} м²/с³, якорь на прямых {C.AUX_CV_W:g}, "
              f"вес â {C.LAMBDA_AC:g}, эпох {epochs}, трасс {n_traj}, обучаемых параметров {sum(p.numel() for p in params)}")
        for p in model.parameters(): p.requires_grad_(False)
        for p in params: p.requires_grad_(True)
        dl = torch.utils.data.DataLoader(make_data(n_traj, C.MIX_MAN, 0.45, 0.45, seed + 4242), batch_size=C.BATCH, shuffle=True)
        opt = torch.optim.Adam(params, lr=C.FT2_LR, weight_decay=C.WD)
        bl = _wrapped(NF1.batch_loss)
        for ep in range(1, epochs + 1):
            model.train(); t0 = time.time(); tot = 0.; nb = 0; skip = 0
            for b in dl:
                loss = bl(model, b, "imm_gm")
                if not torch.isfinite(loss): skip += 1; continue
                opt.zero_grad(); loss.backward()
                if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in params): skip += 1; continue
                nn.utils.clip_grad_norm_(params, C.GRAD_CLIP); opt.step(); tot += loss.item(); nb += 1
            print(f"  эпоха {ep:3d}/{epochs}: потеря {tot/max(nb, 1):.4f}  ({time.time() - t0:.0f} с"
                  + (f"; пропущено батчей {skip}" if skip else "") + ")")
        save(model, out, stage="FT"); NF1.quick_eval(model, "imm_gm")
    finally:
        C.AUX_CV_W, C.LAMBDA_AC = keep
    return model


# ══════════════════════════════════════════════════════════════════
#  Дообучение на реальных трассах (train-часть trajair, eglc) в смеси с синтетикой
# ══════════════════════════════════════════════════════════════════
def real_data(sets=("trajair", "eglc"), split="train", n_scn=None, val_frac=None):
    """Трассы реальных сцен для обучения фильтра: отметки цели (с пропусками P_D) и истина ADS-B на тех же обзорах.
       Трасса режется на окна ≤ C.LEN_RANGE[1] обзоров, окно начинается с отметки; берутся только окна с конечной
       истиной на всех обзорах и ≥ C.MIN_SCANS обзоров. Последние val_frac сцен каждого набора — валидация.
       Возвращает (обучение, валидация) — TensorDataset (eps, z, st, dt, obs, ln)."""
    import data as D, tracker as TR
    val_frac = C.RFT_VAL if val_frac is None else val_frac; Lm = C.LEN_RANGE[1]
    parts = {"tr": [], "va": []}
    for nm in sets:
        S = D.load_scenes(nm, split, n_scn); nv = max(1, int(len(S)*val_frac))
        for i, scn in enumerate(S):
            part = parts["va" if i >= len(S) - nv else "tr"]; T = float(scn["T"]); sg = float(scn["sigma"])
            for t, d in TR.dets(scn).items():
                k0, k1 = d[0][0], d[-1][0]; s0, s = scn["targets"][t]; n = k1 - k0 + 1
                z = np.full((n, 2), np.nan)
                for k, j in d: z[k - k0] = scn["scans"][k][0][j]
                tr = np.full((n, 4), np.nan)
                for k in range(k0, k1 + 1):
                    if s0 <= k < s0 + len(s): tr[k - k0] = s[k - s0, :4]
                a = 0
                while a < n:
                    while a < n and not np.isfinite(z[a, 0]): a += 1
                    b = min(a + Lm, n)
                    if b - a >= C.MIN_SCANS and np.isfinite(tr[a:b]).all():
                        part.append((sg, z[a:b], tr[a:b], T))
                    a = b
    def pack(rows):
        M = len(rows); E = np.zeros((M, 2), np.float32); Z = np.zeros((M, Lm, 2), np.float32)
        ST = np.zeros((M, Lm, 4), np.float32); DT = np.zeros((M, Lm), np.float32); OB = np.zeros((M, Lm), np.float32)
        LN = np.zeros(M, np.int64)
        for i, (sg, z, tr, T) in enumerate(rows):
            n = len(z); ok = np.isfinite(z[:, 0]); E[i] = sg; Z[i, :n] = np.nan_to_num(z); ST[i, :n] = tr
            DT[i, :n] = T; OB[i, :n] = ok; LN[i] = n
        return torch.utils.data.TensorDataset(*(torch.from_numpy(x) for x in (E, Z, ST, DT, OB, LN)))
    return pack(parts["tr"]), pack(parts["va"])


def _real_loss(model, b):
    """Потеря на реальной трассе: точность выхода (state_loss) + LAMBDA_PRED·NLL прогноза отметки. Без потерь на ω, a
       и вероятность манёвра — их эталон на реальных данных ненадёжен (ускорения — импульсы в 1–2 обзора)."""
    eps, z, st, dt, obs, ln = (t.to(C.DEVICE) for t in b)
    N = z.shape[1]; k = torch.arange(N, device=C.DEVICE)[None, :]; valid = (k < ln[:, None]).float()
    out = model(z, eps, dt, obs, mode="imm", man_true=torch.zeros_like(obs), valid=valid)
    w = valid*obs*(k >= 1).float()
    return state_loss(out["s"], out["P"], st, dt, valid) + C.LAMBDA_PRED*(out["nll"]*w).sum()/w.sum().clamp(min=1), out, w, st


@torch.no_grad()
def _real_val(model, ds):
    """Валидация на реальных: потеря, СКО выхода на обзорах с отметкой, средний NIS прогноза."""
    model.eval(); L = []; se = 0.; n = 0.; nll = 0.
    for b in torch.utils.data.DataLoader(ds, batch_size=C.RFT_BATCH):
        loss, out, w, st = _real_loss(model, b); L.append(float(loss)*len(b[0]))
        se += float((((out["s"][..., :2] - st[..., :2])**2).sum(-1)*w).sum()); n += float(w.sum())
        nll += float((out["nll"]*w).sum())
    return sum(L)/len(ds), (se/max(n, 1))**0.5, nll/max(n, 1)


def finetune_real(init=None, out=None, sets=("trajair", "eglc"), epochs=None, lr=None, syn_w=None, seed=0, n_scn=None):
    """Дообучение НФ2 на train-части реальных наборов. Каждый шаг: батч реальных трасс (_real_loss) +
       syn_w × батч синтетики с полной потерей (как при обучении: точность по классам, BCE μ, ω и a, NLL прогноза) —
       чтобы фильтр не разучился манёврам, которых в реальных данных почти нет. Обучаются все части; q_w(T) — как в
       init (с C.QW_FIT), не меняется. Лучшая эпоха — по потере на валидации реальных (последние C.RFT_VAL сцен).
       init — ckpt/<профиль>/filter2.pt; результат — ckpt/<профиль>/filter2_rft.pt; n_scn — сцен каждого набора (None — все)."""
    init = init or C.ckpt("filter2"); out = out or C.ckpt("filter2", "rft")
    epochs = epochs or C.RFT_EPOCHS; lr = lr or C.RFT_LR; syn_w = C.RFT_SYN_W if syn_w is None else syn_w
    torch.manual_seed(seed); np.random.seed(seed)
    model = load(init); tr, va = real_data(sets, n_scn=n_scn)
    syn = make_data(C.RFT_N_SYN, C.MIX_MAN, 0.45, 0.45, seed + 5151)
    params = model.p_cv() + model.p_man() + model.p_g()
    for p in model.parameters(): p.requires_grad_(False)
    for p in params: p.requires_grad_(True)
    print(f"{C.summary()}\n  дообучение НФ2 на реальных от {init}: q_w = {float(model.q_w):g}, β = {float(model.qw_beta):g}; "
          f"окон обучения {len(tr)}, валидации {len(va)} ({', '.join(sets)}); синтетика {len(syn)} трасс, вес {syn_w:g}; "
          f"эпох {epochs}, lr {lr:g}")
    dl = torch.utils.data.DataLoader(tr, batch_size=C.RFT_BATCH, shuffle=True)
    ds = torch.utils.data.DataLoader(syn, batch_size=C.RFT_BATCH, shuffle=True); it = iter(ds)
    opt = torch.optim.Adam(params, lr=lr, weight_decay=C.WD); bl = _wrapped(NF1.batch_loss)
    v0 = _real_val(model, va); best = v0[0]
    print(f"  до дообучения: валидация реальных — потеря {v0[0]:.4f}, СКО {v0[1]:.1f} м, NLL {v0[2]:.3f}")
    save(model, out, stage="RFT")
    for ep in range(1, epochs + 1):
        model.train(); t0 = time.time(); tr_ = 0.; ts_ = 0.; nb = 0; skip = 0
        for b in dl:
            lr_ = _real_loss(model, b)[0]; ls_ = torch.zeros((), device=C.DEVICE)
            if syn_w > 0:
                try: bs = next(it)
                except StopIteration: it = iter(ds); bs = next(it)
                ls_ = bl(model, bs, "imm_gm")
            loss = lr_ + syn_w*ls_
            if not torch.isfinite(loss): skip += 1; continue
            opt.zero_grad(); loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in params): skip += 1; continue
            nn.utils.clip_grad_norm_(params, C.GRAD_CLIP); opt.step(); tr_ += lr_.item(); ts_ += ls_.item(); nb += 1
        v = _real_val(model, va); mark = ""
        if v[0] < best: best = v[0]; save(model, out, stage="RFT"); mark = " [best]"
        print(f"  эпоха {ep:3d}/{epochs}: потеря реальные {tr_/max(nb, 1):.3f} + {syn_w:g}×синтетика {ts_/max(nb, 1):.3f}; валидация реальных — потеря {v[0]:.4f}, "
              f"СКО {v[1]:.1f} м, NLL {v[2]:.3f}  ({time.time() - t0:.0f} с" + (f"; пропущено {skip}" if skip else "") + ")" + mark)
        NF1.quick_eval(model, "imm_gm")
    print(f"[OK] → {out} (лучшая валидационная потеря {best:.4f}, до дообучения {v0[0]:.4f})")
    return load(out)