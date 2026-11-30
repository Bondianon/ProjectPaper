# -*- coding: utf-8 -*-
"""
tracker.py — общий онлайн-трекер (движок): одинаковый для классики и сети.
 
Онлайн по обзорам; прошлые решения не меняются, будущее не видно.
Объекты: песочница — одиночки, пары и неподтверждённые цепочки; трасса — ≥3 точек, подтверждена решением confirm.
Правила: объект песочницы живёт до C.SAND_MISS пропусков подряд; трасса — до C.N_MISS, затем в архив
  (архив не продолжается); в конце данных все трассы — в архив. Точки коаста в трассе не хранятся.
Строб: трасса — эллипс вокруг прогноза фильтра d² ≤ C.GATE_D2 (и не уже C.R_MIN_K·σ·√2);
       песочница — круг вокруг последней точки: v_max·T·g + ½·a_max·(T·g)² + C.GATE_K·σ·√2 (g — обзоров с последней точки).
Классическая оценка пары «трасса — отметка» (её используют и классика, и сеть):
       ln P_D + ln Λ − ln λ,  Λ = μ̄·N(ν_M; S_M) + (1 − μ̄)·N(ν_CV; S_CV);  «нет отметки» — ln(1 − P_D).
       P_D, λ — номинальные (C.PD_NOM, C.dens_nom()).
 
Подключается снаружи:
  фильтр   — объект с start / step / prior / out (nn_filter.Track или classic.KFTrack);
  decide(objs, pts, k, scn, filt) → (пары, закончившиеся объекты, новые отметки[, ветвления песочницы]);
  confirm(кандидаты, k, scn) → [True/False] — подтверждать ли цепочку как трассу.
run_tracker(scn, filt, decide, confirm) → архив трасс: [{meas: [(k, j)], conf: обзор подтверждения,
  est: {k: оценка положения}, pri: {k: прогноз z, S}}].
"""
import numpy as np
import torch
 
import config as C
 
NF = 22          # строка прогноза фильтра: z(2) S(3) z_c(2) S_c(3) z_m(2) S_m(3) μ̄ v(2) μ ω̂ â флаг трассы
 
 
def ln_pd(): return np.log(C.PD_NOM)
def ln_miss(): return np.log(1 - C.PD_NOM)
def ln_lam(): return np.log(C.dens_nom()*1e-6)
def v_max(): return C.V_RANGE[1]
def a_max(): return C.A_MAX_G*C.G
 
 
# ══════════════════════════════════════════════════════════════════
#  Состояния фильтра и прогноз
# ══════════════════════════════════════════════════════════════════
def select(st, idx): return {k: v[idx] for k, v in st.items()}
def cat(states): return {k: torch.cat([s[k] for s in states], 0) for k in states[0]}
 
 
def filt_rows(pr):
    """prior фильтра → строки [B, NF]: z(2) S(3) z_c(2) S_c(3) z_m(2) S_m(3) μ̄ v(2) μ ω̂ â флаг."""
    f = lambda S: torch.stack([S[:, 0, 0], S[:, 0, 1], S[:, 1, 1]], -1)
    return torch.cat([pr["z"], f(pr["S"]), pr["z_c"], f(pr["S_c"]), pr["z_m"], f(pr["S_m"]), pr["cM"][:, None],
                      pr["v"], pr["mu"][:, None], pr["om"][:, None], pr["ac"][:, None],
                      torch.ones_like(pr["cM"])[:, None]], -1).cpu().numpy()
 
 
def seq_run(filt, seqs):
    """Пакетный прогон фильтра. seqs: (z [L,2] с NaN на пропусках, T, σ). Для каждой последовательности —
       [L, NF]: строка i — прогноз на обзор i+1 по данным до обзора i."""
    if not seqs: return []
    dev = filt.dev; B = len(seqs); L = max(len(z) for z, _, _ in seqs)
    Z = np.full((B, L, 2), np.nan, np.float32)
    for b, (z, _, _) in enumerate(seqs): Z[b, :len(z)] = z
    T = torch.tensor([s[1] for s in seqs], dtype=torch.float32, device=dev)
    esc = torch.tensor([[s[2], s[2]] for s in seqs], dtype=torch.float32, device=dev)
    Zt = torch.tensor(Z, device=dev); M = (~torch.isnan(Zt[..., 0])).float()
    st = filt.start(torch.nan_to_num(Zt[:, 0]), esc, T); out = [filt_rows(filt.prior(st, T))]
    for i in range(1, L):
        st = filt.step(st, Zt[:, i], T, M[:, i]); out.append(filt_rows(filt.prior(st, T)))
    F = np.stack(out, 1)
    return [F[b, :len(seqs[b][0])] for b in range(B)]
 
 
# ══════════════════════════════════════════════════════════════════
#  Объекты, отметки, строб
# ══════════════════════════════════════════════════════════════════
def gate_r(T, sig, g):
    """Радиус строба песочницы, м."""
    return v_max()*T*g + 0.5*a_max()*(T*g)**2 + C.GATE_K*sig*np.sqrt(2)
 
 
def obj_arrays(pts, ks, k, ref):
    """Последние M_PTS точек объекта: [M,2] относительно ref, [M] обзоры относительно k (выравнивание вправо), n."""
    M = C.M_PTS; a = np.zeros((M, 2), np.float32); kk = np.zeros(M, np.float32)
    p = np.asarray(pts[-M:], float) - ref; q = np.asarray(ks[-M:], float) - k; n = len(p)
    a[M-n:] = p; kk[M-n:] = q; kk[:M-n] = q[0] if n else -1
    return a, kk, n
 
 
def rel_filt(f, ref):
    f = f.copy(); f[0:2] -= ref; f[5:7] -= ref; f[10:12] -= ref; return f
 
 
def dets(scn):
    """Отметки целей: {цель: [(k, j), …]}."""
    det = {}
    for k, (pts, lab) in enumerate(scn["scans"]):
        for j, l in enumerate(lab):
            if l >= 0: det.setdefault(int(l), []).append((k, j))
    return det
 
 
def syn_chain(scn, k_end, rng, max_len):
    """Цепочка из помех на обзорах …, k_end (по одной на обзор, в стробе песочницы)."""
    pts_k, lab_k = scn["scans"][k_end]; cl = np.where(lab_k < 0)[0]
    if len(cl) == 0: return None
    j = int(rng.choice(cl)); chain = [(k_end, j)]; L = int(rng.integers(2, max_len + 1))
    R = gate_r(scn["T"], scn["sigma"], 1)
    for kk in range(k_end - 1, max(-1, k_end - L), -1):
        p, l = scn["scans"][kk]; p0 = scn["scans"][chain[0][0]][0][chain[0][1]]
        c = np.where((l < 0) & (np.linalg.norm(p - p0, axis=1) <= R))[0]
        if len(c) == 0: break
        chain.insert(0, (kk, int(rng.choice(c))))
    return chain if len(chain) >= 2 else None
 
 
def conf_samples(scns, rng, per_scn=20):
    """Примеры для решения «подтверждать ли цепочку» (обучение сети, подбор порога SPRT):
       положительные — отрезки 3..M_PTS отметок цели; отрицательные — подмена последней точки и цепочки помех.
       Элемент: (точки [M,2], обзоры [M], n, T, σ, метка)."""
    X = []
    for scn in scns:
        det = dets(scn); scans = scn["scans"]; tg = [t for t, d in det.items() if len(d) >= 3]
        R = gate_r(scn["T"], scn["sigma"], 1)
        def add(ch, y):
            pts = [scans[k][0][j] if j >= 0 else jpt for k, j, jpt in ch]
            a, kk, n = obj_arrays(pts, [c[0] for c in ch], ch[-1][0] + 1, pts[-1]); X.append((a, kk, n, scn["T"], scn["sigma"], y))
        for _ in range(per_scn):
            if tg:
                t = tg[int(rng.integers(len(tg)))]; d = det[t]; e = int(rng.integers(2, len(d)))
                L = int(rng.integers(3, C.M_PTS + 1)); ch = [(k, j, None) for k, j in d[max(0, e - L + 1):e + 1]]
                if len(ch) >= 3:
                    add(ch, 1.0)
                    k_l = ch[-1][0]; p, l = scans[k_l]; prev = scans[ch[-2][0]][0][ch[-2][1]]
                    c = np.where((l != t) & (np.linalg.norm(p - prev, axis=1) <= R))[0]
                    if len(c): add(ch[:-1] + [(k_l, int(rng.choice(c)), None)], 0.0)
            K = len(scans)
            if K > 3:
                chn = syn_chain(scn, int(rng.integers(2, K)), rng, C.M_PTS)
                if chn and len(chn) >= 3: add([(k, j, None) for k, j in chn], 0.0)
    return X
 
 
def pack(objs, pts, k, scn, filt):
    """Объекты и отметки обзора k → тензоры [1, …] (координаты относительно центра отметок):
       op [1,O,M,2], ok [1,O,M], on [1,O], filt [1,O,NF], npt [1,J,2], nok [1,J], T [1], σ [1]."""
    O, J = len(objs), len(pts); ref = pts.mean(0) if J else np.zeros(2); M = C.M_PTS
    op = np.zeros((1, O, M, 2), np.float32); ok = np.zeros((1, O, M), np.float32)
    on = np.zeros((1, O), np.float32); fl = np.zeros((1, O, NF), np.float32)
    for i, ob in enumerate(objs):
        op[0, i], ok[0, i], on[0, i] = obj_arrays(ob["pts"], ob["ks"], k, ref)
        if ob["track"]: fl[0, i] = rel_filt(filt[i], ref)
    t = lambda x: torch.tensor(x, device=C.DEVICE)
    return (t(op), t(ok), t(on), t(fl), t((pts - ref)[None].astype(np.float32)), torch.ones(1, J, device=C.DEVICE),
            t(np.array([scn["T"]], np.float32)), t(np.array([scn["sigma"]], np.float32)))
 
 
def sym(f, i, fallback):
    S = torch.stack([torch.stack([f[..., i], f[..., i+1]], -1), torch.stack([f[..., i+1], f[..., i+2]], -1)], -2)
    return torch.where(fallback[..., None, None], S, torch.eye(2, device=f.device)*1e6)
 
 
def lnN(nu, S):
    Si = torch.linalg.inv(S)
    return (-0.5*torch.einsum("...i,...ij,...j->...", nu, Si.unsqueeze(-3), nu)
            - 0.5*torch.logdet(2*np.pi*S).unsqueeze(-1))
 
 
def gate_base(op, ok, on, filt, npt, nok, T, sig):
    """Строб и классическая оценка пар [B,O,J] (батчем). Возвращает словарь: gate, base, trk и промежуточные
       величины (d — смещение от последней точки, dn, g — обзоров с последней точки, R, nu, d2, S, lN_c, lN_m, cM)."""
    trk = filt[..., 21] > 0.5; tf = trk.float()
    S = sym(filt, 2, trk); S_c = sym(filt, 7, trk); S_m = sym(filt, 12, trk); sg = sig[:, None]
    last = op[:, :, -1]; g = (-ok[:, :, -1]).clamp(min=1)
    d = npt[:, None] - last[:, :, None]; dn = d.norm(dim=-1)
    R = v_max()*T[:, None]*g + 0.5*a_max()*(T[:, None]*g)**2 + C.GATE_K*sg*np.sqrt(2)
    nu = npt[:, None] - filt[:, :, None, 0:2]
    d2 = torch.einsum("boji,boik,bojk->boj", nu, torch.linalg.inv(S), nu)
    gate_tr = (d2 <= C.GATE_D2) | (nu.norm(dim=-1) <= C.R_MIN_K*sg[..., None]*np.sqrt(2))
    gate = torch.where(trk[..., None], gate_tr, dn <= R[..., None])
    gate = gate & (on[..., None] > 0) & (nok[:, None] > 0)
    cM = filt[..., 15].clamp(1e-4, 1 - 1e-4)
    lN_c = lnN(npt[:, None] - filt[:, :, None, 5:7], S_c); lN_m = lnN(npt[:, None] - filt[:, :, None, 10:12], S_m)
    lnL = torch.logsumexp(torch.stack([torch.log(cM)[..., None] + lN_m, torch.log(1 - cM)[..., None] + lN_c], -1), -1)
    h3 = tf[..., None].expand(-1, -1, npt.shape[1])
    base = torch.nan_to_num((ln_pd() + lnL - ln_lam())*h3, nan=0.0).clamp(-50, 50)
    return {"gate": gate, "base": base, "trk": trk, "tf": tf, "d": d, "dn": dn, "g": g, "R": R, "nu": nu, "d2": d2,
            "S": S, "lN_c": lN_c, "lN_m": lN_m, "cM": cM}
 
 
# ══════════════════════════════════════════════════════════════════
#  Онлайн-трекер
# ══════════════════════════════════════════════════════════════════
def init_tracks(filt, obs_list, k, scn):
    """Фильтр новых трасс: с первой точки объекта по обзор k (пропуски — коаст). Состояния — по одному."""
    dev = filt.dev; seqs = []
    for ob in obs_list:
        z = np.full((k - ob["ks"][0] + 1, 2), np.nan)
        for kk, p in zip(ob["ks"], ob["pts"]): z[kk - ob["ks"][0]] = p
        seqs.append(z)
    B = len(seqs); L = max(len(z) for z in seqs)
    Z = np.full((B, L, 2), np.nan, np.float32)
    for b, z in enumerate(seqs): Z[b, L - len(z):] = z                 # выравнивание вправо: последний элемент — обзор k
    T = torch.full((B,), scn["T"], device=dev); esc = torch.full((B, 2), scn["sigma"], device=dev)
    Zt = torch.tensor(Z, device=dev); Mt = (~torch.isnan(Zt[..., 0])).float()
    starts = [L - len(z) for z in seqs]; st = None
    for i in range(L):
        act = [b for b in range(B) if starts[b] == i]
        if act:
            idx = torch.tensor(act, device=dev)
            s_new = filt.start(Zt[idx, i], esc[idx], T[idx])
            if st is None: st = {kk: torch.zeros((B,) + v.shape[1:], device=dev) for kk, v in s_new.items()}
            for kk in st: st[kk][idx] = s_new[kk]
        if st is not None and i > 0:
            old = [b for b in range(B) if starts[b] < i]
            if old:
                idx = torch.tensor(old, device=dev); s_n = filt.step(select(st, idx), Zt[idx, i], T[idx], Mt[idx, i])
                for kk in st: st[kk][idx] = s_n[kk]
    return [select(st, torch.tensor([b], device=dev)) for b in range(B)]
 
 
def run_tracker(scn, filt, decide, confirm):
    """Трекер по сцене. filt — фильтр (start/step/prior/out); decide, confirm — решения (classic или nn_assoc)."""
    objs, archive = [], []; dev = filt.dev
    T = torch.tensor([scn["T"]], device=dev)
    def to_arch(ob): archive.append({"meas": ob["meas"], "conf": ob["conf"], "est": ob["est"], "pri": ob.get("pri", {})})
    for k, (pts, lab) in enumerate(scn["scans"]):
        trk_i = [i for i, ob in enumerate(objs) if ob["track"]]
        fr = {}
        if trk_i:
            st = cat([objs[i]["f"] for i in trk_i])
            F = filt_rows(filt.prior(st, T.expand(len(trk_i))))
            fr = {i: F[r] for r, i in enumerate(trk_i)}
            for r, i in enumerate(trk_i): objs[i].setdefault("pri", {})[k] = F[r][:5]
        if objs and len(pts):
            res = decide(objs, pts, k, scn, fr); pairs, ended, new = res[:3]; branches = res[3] if len(res) > 3 else []
        else:
            pairs, ended, new, branches = [], list(range(len(objs))), list(range(len(pts))), []
        got = dict(pairs)
        if trk_i:                                                  # шаг фильтра трасс: отметка или коаст
            st = cat([objs[i]["f"] for i in trk_i])
            z = torch.tensor(np.array([pts[got[i]] if i in got else [np.nan, np.nan] for i in trk_i], np.float32), device=dev)
            m = torch.tensor([1.0 if i in got else 0.0 for i in trk_i], device=dev)
            st = filt.step(st, z, T.expand(len(trk_i)), m); pos = filt.out(st)[0][:, :2].cpu().numpy()
            for r, i in enumerate(trk_i):
                objs[i]["f"] = select(st, torch.tensor([r], device=dev))
                if i in got: objs[i]["est"][k] = pos[r]
        keep = []
        for o, ob in enumerate(objs):
            if o in got:
                j = got[o]; ob["pts"].append(pts[j]); ob["ks"].append(k); ob["meas"].append((k, j)); ob["miss"] = 0; keep.append(ob)
            else:
                ob["miss"] += 1
                if ob["track"]:
                    if ob["miss"] > C.N_MISS: to_arch(ob)
                    else: keep.append(ob)
                elif ob["miss"] <= C.SAND_MISS and not any(b[0] == o for b in branches): keep.append(ob)
        for j in new: keep.append({"pts": [pts[j]], "ks": [k], "meas": [(k, j)], "track": False, "miss": 0})
        for o, j in branches:
            ob = objs[o]
            keep.append({"pts": ob["pts"] + [pts[j]], "ks": ob["ks"] + [k], "meas": ob["meas"] + [(k, j)], "track": False, "miss": 0})
        owned = {mm for ob in keep if ob["track"] for mm in ob["meas"]}
        cands = sorted([ob for ob in keep if not ob["track"] and len(ob["pts"]) >= 3 and ob["miss"] == 0],
                       key=lambda ob: -len(ob["pts"]))
        cands = [ob for ob in cands if not (set(ob["meas"]) & owned)]
        if cands:
            ok_ = confirm(cands, k, scn); newt = []
            for ob, y in zip(cands, ok_):
                if y and not (set(ob["meas"]) & owned):
                    ob["track"] = True; ob["conf"] = k; ob["est"] = {}; owned |= set(ob["meas"]); newt.append(ob)
            if newt:
                for ob, s in zip(newt, init_tracks(filt, newt, k, scn)):
                    ob["f"] = s; ob["est"][k] = filt.out(s)[0][0, :2].cpu().numpy()
        objs = [ob for ob in keep if ob["track"] or not (set(ob["meas"]) & owned)]
    for ob in objs:
        if ob["track"]: to_arch(ob)
    return archive
 