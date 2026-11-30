# -*- coding: utf-8 -*-
"""
nn_assoc.py — нейросетевой отождествитель (шаг 4): модель, обучение, решения для трекера.

Сеть: кодировщик объекта (последние M_PTS точек + признаки прогноза фильтра) → рёбра «объект — отметка» →
  C.N_ROUNDS раундов обмена сообщениями → оценки; Синкхорн по таблице с вариантами «у объекта нет отметки»
  и «отметка — новый объект»; отдельная голова — подтверждать ли цепочку песочницы как трассу.
Оценка для ТРАССЫ — классика + ограниченная поправка (строб и классика — tracker.gate_base):
  пара:          ln P_D + ln Λ − ln λ + c·tanh(h/c);   нет отметки:  ln(1 − P_D) + c·tanh(h/c);
  новый объект:  0 + c·tanh(h/c);   c = C.C_CORR; поправки стартуют с нуля → в начале обучения ровно классика.
Для объектов песочницы (фильтра нет) оценки пары и «нет отметки» сеть вычисляет без ограничения.
Учитель — истинная история отметок; relabel согласует его с правилами трекера (верная отметка за стробом →
  «нет отметки», а сама отметка — новый объект).
Чекпоинт хранит имя и хеш фильтра, с которым обучен отождествитель; при загрузке с другим фильтром —
  предупреждение (его входы — выходы фильтра: после смены фильтра отождествитель нужно дообучить).

Запуск:  import nn_assoc as NA
         NA.train()                                — обучение на data/<профиль>/synth_{train,val} → ckpt/<профиль>/assoc.pt
         NA.finetune()                             — дообучение на eglc и trajair (train) → ckpt/<профиль>/assoc_ft.pt
         net, t_conf = NA.load();  decide, confirm = NA.deciders(net, t_conf)   — решения для tracker.run_tracker
         NA.smoke()                                — проверка кода: 2 эпохи, мало сцен
"""
import hashlib, os, time
import numpy as np
import torch
import torch.nn as nn

import config as C
import data as D
import tracker as TR
import nn_filter as NF

NF_ = TR.NF


# ══════════════════════════════════════════════════════════════════
#  Признаки (батчем)
# ══════════════════════════════════════════════════════════════════
def features(op, ok, on, filt, npt, nok, T, sig):
    """op [B,O,M,2], ok [B,O,M] (обзоры точек относительно текущего, ≤ −1), on [B,O], filt [B,O,NF],
       npt [B,J,2], nok [B,J], T, sig [B]. Возвращает вход кодировщика, признаки рёбер, строб, классическую
       оценку пары и признак трассы."""
    gb = TR.gate_base(op, ok, on, filt, npt, nok, T, sig)
    B, O, M, _ = op.shape; J = npt.shape[1]; dev = op.device
    vdt = (TR.v_max()*T)[:, None, None]
    steps = op[:, :, 1:] - op[:, :, :-1]
    smask = (torch.arange(M-1, device=dev)[None, None] >= (M - on[..., None])).float()
    dks = (ok[:, :, 1:] - ok[:, :, :-1]).clamp(min=1); vs = steps/dks[..., None]
    u = vs[:, :, -1]; un = u.norm(dim=-1, keepdim=True); has_v = (on >= 2).float()[..., None]
    e1 = torch.tensor([1.0, 0.0], device=dev)
    uh = torch.where(has_v > 0, u/un.clamp(min=1e-6), e1); nh = torch.stack([-uh[..., 1], uh[..., 0]], -1)
    along = (vs*uh[:, :, None]).sum(-1)/vdt*smask; across = (vs*nh[:, :, None]).sum(-1)/vdt*smask
    dkf = ((dks - 1).clamp(max=C.N_MISS + 1)/(C.N_MISS + 1))*smask
    trk, tf, S = gb["trk"], gb["tf"], gb["S"]; sg = sig[:, None]
    lsig = ((0.25*torch.logdet(S) - torch.log(sg)).clamp(-5, 5))*tf
    mu = filt[..., 18]*tf
    enc = torch.cat([along, across, smask, dkf, (on/M)[..., None],
                     torch.stack([tf, mu, lsig, filt[..., 19]/C.OMEGA_MAX*tf, filt[..., 20]/C.ACCEL_MAX*tf], -1)], -1)
    gate, d, dn, g, nu, d2 = gb["gate"], gb["d"], gb["dn"], gb["g"], gb["nu"], gb["d2"]
    # геометрия ребра
    g3 = g[..., None]; ep = sg[..., None]; hv = has_v[..., 0][..., None]
    dev_ = d - u[:, :, None]*g3[..., None]
    dev_al = ((dev_*uh[:, :, None]).sum(-1)/ep).clamp(-20, 20)*hv
    dev_ac = ((dev_*nh[:, :, None]).sum(-1)/ep).clamp(-20, 20)*hv
    ratio = (dn/(un*g3).clamp(min=1e-6)).clamp(0, 5)*hv
    ang = torch.atan2(u[:, :, None, 0]*d[..., 1] - u[:, :, None, 1]*d[..., 0], (u[:, :, None]*d).sum(-1))*hv
    dens = torch.log1p(gate.float().sum(-1, keepdim=True)).expand(-1, -1, J)
    geo = torch.stack([dn/(vdt*g3), dev_al, dev_ac, ratio, ang, dens, (on/M)[..., None].expand(-1, -1, J),
                       hv.expand(-1, -1, J), torch.log(ep/vdt).expand(-1, O, J), ((g3 - 1)/C.N_MISS).expand(-1, -1, J)], -1)
    # признаки фильтра на ребре
    vh = filt[..., 16:18]; vn = vh.norm(dim=-1, keepdim=True)
    fu = torch.where(vn > 1e-3, vh/vn.clamp(min=1e-6), e1); fn_ = torch.stack([-fu[..., 1], fu[..., 0]], -1)
    s_al = torch.einsum("boi,boik,bok->bo", fu, S, fu).clamp(min=1e-6).sqrt()
    s_ac = torch.einsum("boi,boik,bok->bo", fn_, S, fn_).clamp(min=1e-6).sqrt()
    n_al = ((nu*fu[:, :, None]).sum(-1)/s_al[..., None]).clamp(-20, 20)
    n_ac = ((nu*fn_[:, :, None]).sum(-1)/s_ac[..., None]).clamp(-20, 20)
    h3 = tf[..., None].expand(-1, -1, J)
    fgeo = torch.stack([n_al*h3, n_ac*h3, torch.log1p(d2.clamp(max=1e6))*h3,
                        ((gb["lN_m"] - gb["lN_c"])/10).clamp(-5, 5)*h3, lsig[..., None].expand(-1, -1, J),
                        mu[..., None].expand(-1, -1, J), h3], -1)
    return enc, torch.cat([geo, fgeo], -1), gate, gb["base"], trk


def n_enc(): return 4*(C.M_PTS - 1) + 1 + 5
N_EDGE = 10 + 7


# ══════════════════════════════════════════════════════════════════
#  Сеть
# ══════════════════════════════════════════════════════════════════
def mlp(i, o, h=None):
    h = h or C.HID_A; return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, o))


def log_sinkhorn(Z, log_a, log_b, iters=None):
    u = torch.zeros_like(log_a); v = torch.zeros_like(log_b)
    for _ in range(iters or C.SINK_ITERS):
        u = log_a - torch.logsumexp(Z + v[:, None, :], dim=2)
        v = log_b - torch.logsumexp(Z + u[:, :, None], dim=1)
    return Z + u[:, :, None] + v[:, None, :]


class AssocNet(nn.Module):
    def __init__(self, hid=None):
        super().__init__()
        H = self.hid = hid or C.HID_A
        self.enc = mlp(n_enc(), H, H); self.edge = mlp(H + N_EDGE, H, H)
        self.mq, self.mr, self.me = mlp(2*H, H, H), mlp(2*H, H, H), mlp(3*H, H, H)
        self.s_pair, self.s_miss, self.s_new = nn.Linear(H, 1), nn.Linear(H, 1), nn.Linear(H, 1)
        for m in (self.s_pair, self.s_miss, self.s_new): nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
        self.conf = mlp(H + 1, 1, H)

    def forward(self, op, ok, on, filt, npt, nok, T, sig, with_parts=False):
        """log-вероятности назначения [B, O+1, J+1]: строка O — «новый объект», столбец J — «у объекта нет отметки»."""
        enc, geo, gate, base, trk = features(op, ok, on, filt, npt, nok, T, sig)
        B, O, J = gate.shape; H = self.hid
        emb = self.enc(enc)
        e = self.edge(torch.cat([emb[:, :, None].expand(-1, -1, J, -1), geo], -1))
        gm = gate.float()[..., None]; r = emb; q = torch.zeros(B, J, H, device=e.device)
        for _ in range(C.N_ROUNDS):
            q = self.mq(torch.cat([q, (e*gm).sum(1)], -1))
            r = self.mr(torch.cat([r, (e*gm).sum(2)], -1))
            e = self.me(torch.cat([e, q[:, None].expand(-1, O, -1, -1), r[:, :, None].expand(-1, -1, J, -1)], -1))
        cl = lambda x: C.C_CORR*torch.tanh(x/C.C_CORR)
        hp, hm_, hn = self.s_pair(e)[..., 0], self.s_miss(r)[..., 0], self.s_new(q)[..., 0]
        pair = torch.where(trk[..., None], base + cl(hp), hp)
        miss = torch.where(trk, TR.ln_miss() + cl(hm_), hm_)
        big = -1e4; real_o = on > 0; real_j = nok > 0
        Z = torch.full((B, O+1, J+1), big, device=e.device)
        Z[:, :O, :J] = torch.where(gate & real_o[..., None] & real_j[:, None], pair, torch.full_like(pair, big))
        Z[:, :O, J] = torch.where(real_o, miss, torch.zeros_like(miss))
        Z[:, O, :J] = torch.where(real_j, cl(hn), torch.zeros_like(hn))
        Z[:, O, J] = 0.0
        log_a = torch.zeros(B, O+1, device=e.device); log_a[:, O] = np.log(max(J, 1))
        log_b = torch.zeros(B, J+1, device=e.device); log_b[:, J] = np.log(max(O, 1))
        out = log_sinkhorn(Z, log_a, log_b)
        if with_parts: return out, {"base": base, "trk": trk, "gate": gate}
        return out

    def confirm_logit(self, op, ok, on, T, sig):
        B, O = on.shape; dev = op.device
        filt = torch.zeros(B, O, NF_, device=dev)
        enc = features(op, ok, on, filt, op[:, :1, -1], torch.ones(B, 1, device=dev), T, sig)[0]
        return self.conf(torch.cat([self.enc(enc), (on/C.M_PTS)[..., None]], -1))[..., 0]


# ══════════════════════════════════════════════════════════════════
#  Обучающие примеры (учитель — истинная история с пропусками)
# ══════════════════════════════════════════════════════════════════
def build_samples(scns, rng, filt):
    A = []; M = C.M_PTS
    for c0 in range(0, len(scns), C.CHUNK_A):
        chunk = scns[c0:c0 + C.CHUNK_A]; seqs, keys = [], []
        dets = [TR.dets(s) for s in chunk]
        for si, (scn, det) in enumerate(zip(chunk, dets)):
            K = len(scn["scans"])
            for t, dl in det.items():                            # фильтр вдоль истории цели (с её пропусками)
                f, last = dl[0][0], min(K - 1, dl[-1][0] + C.N_MISS + 1)
                z = np.full((last - f + 1, 2), np.nan)
                for k, j in dl:
                    if k <= last: z[k - f] = scn["scans"][k][0][j]
                seqs.append((z, scn["T"], scn["sigma"])); keys.append(("t", si, t, f))
            for _ in range(C.N_FALSE):                           # ложные трассы из помех (≥3 точки)
                k_end = int(rng.integers(2, K - 1)) if K > 3 else None
                ch = TR.syn_chain(scn, k_end, rng, M) if k_end else None
                if ch is None or len(ch) < 3: continue
                z = np.array([scn["scans"][k][0][j] for k, j in ch])
                seqs.append((z, scn["T"], scn["sigma"])); keys.append(("f", si, ch, None))
        F = TR.seq_run(filt, seqs)
        prior = {}; ftr = {}
        for key, fr in zip(keys, F):
            if key[0] == "t": prior[(key[1], key[2])] = (key[3], fr)
            else: ftr.setdefault((key[1], key[2][-1][0] + 1), []).append((key[2], fr[-1]))
        for si, (scn, det) in enumerate(zip(chunk, dets)):
            scans, T, sig = scn["scans"], scn["T"], scn["sigma"]
            for k in range(1, len(scans)):
                pts_k, lab_k = scans[k]; J = len(pts_k)
                if J == 0: continue
                ref = pts_k.mean(0); objs = []; owned = set()
                for t, dl in det.items():
                    before = [(kk, j) for kk, j in dl if kk < k]
                    if not before: continue
                    g = k - before[-1][0]
                    jk = [j for kk, j in dl if kk == k]; match = jk[0] if jk else -2
                    if len(before) >= 3 and g - 1 <= C.N_MISS and rng.random() < C.P_TRACK:
                        f0, fr = prior[(si, t)]; frow = fr[k - 1 - f0]
                        objs.append((before, TR.rel_filt(frow, ref), match)); owned.add(t); continue
                    if g - 1 > C.SAND_MISS: continue
                    Lh = 1 if rng.random() < C.P_AGE1 else int(rng.integers(1, min(M, len(before)) + 1))
                    hist = before[-Lh:]
                    for i in range(len(hist) - 1, 0, -1):          # в песочнице разрыв не больше SAND_MISS пропусков
                        if hist[i][0] - hist[i-1][0] - 1 > C.SAND_MISS: hist = hist[i:]; break
                    objs.append((hist, None, match)); owned.add(t)
                for back in (1, 2):                                # помехи-одиночки (с прошлого и позапрошлого обзора)
                    if k - back < 0 or (back == 2 and rng.random() > C.P_OLD_SINGLE): continue
                    p, l = scans[k - back]
                    for j in np.where(l < 0)[0]: objs.append(([(k - back, int(j))], None, -2))
                for _ in range(int(rng.integers(0, C.N_SYN + 1))):   # цепочки помех в песочнице
                    ch = TR.syn_chain(scn, k - 1, rng, M)
                    if ch: objs.append((ch, None, -2))
                for ch, frow in ftr.get((si, k), []):              # ложные трассы
                    objs.append((ch, TR.rel_filt(frow, ref), -2))
                O = len(objs)
                if O == 0: continue
                op = np.zeros((O, M, 2), np.float32); okk = np.zeros((O, M), np.float32)
                on = np.zeros(O, np.float32); fl = np.zeros((O, NF_), np.float32); mt = np.zeros(O, np.int64)
                for i, (hist, frow, match) in enumerate(objs):
                    pp = [scans[kk][0][j] for kk, j in hist]; ks = [kk for kk, _ in hist]
                    op[i], okk[i], on[i] = TR.obj_arrays(pp, ks, k, ref)
                    if frow is not None: fl[i] = frow
                    mt[i] = match
                isn = np.array([1.0 if (lab_k[j] < 0 or int(lab_k[j]) not in owned) else 0.0 for j in range(J)], np.float32)
                A.append((op, okk, on, fl, (pts_k - ref).astype(np.float32), T, sig, mt, isn))
    return A


def collate(samples):
    B = len(samples); Ob = max(len(s[2]) for s in samples); Jb = max(len(s[4]) for s in samples); M = C.M_PTS
    op = np.zeros((B, Ob, M, 2), np.float32); ok = np.full((B, Ob, M), -1, np.float32)
    on = np.zeros((B, Ob), np.float32); fl = np.zeros((B, Ob, NF_), np.float32)
    npt = np.zeros((B, Jb, 2), np.float32); nok = np.zeros((B, Jb), np.float32)
    mt = np.full((B, Ob), -1, np.int64); isn = np.zeros((B, Jb), np.float32)
    T = np.zeros(B, np.float32); sg = np.zeros(B, np.float32)
    for b, (o_, k_, n_, f_, p_, T_, s_, m_, i_) in enumerate(samples):
        O, J = len(n_), len(p_)
        op[b, :O], ok[b, :O], on[b, :O], fl[b, :O] = o_, k_, n_, f_
        npt[b, :J] = p_; nok[b, :J] = 1; isn[b, :J] = i_; T[b] = T_; sg[b] = s_
        mt[b, :O] = np.where(m_ >= 0, m_, Jb)
    t = lambda x: torch.tensor(x, device=C.DEVICE)
    return tuple(t(x) for x in (op, ok, on, fl, npt, nok, T, sg, mt, isn))


def assign_loss(logP, mt, isn, on, nok):
    B, O1, J1 = logP.shape; O, J = O1 - 1, J1 - 1
    ro = (on > 0).float(); m = mt.clamp(min=0)
    lo = -torch.gather(logP[:, :O, :], 2, m[..., None])[..., 0]
    w = ro*torch.where((on == 1) & (mt >= 0) & (mt < J), torch.full_like(ro, C.W_SINGLE), torch.ones_like(ro))
    lo = (lo*w).sum()/w.sum().clamp(min=1)
    w = isn*nok; ln = (-logP[:, O, :J]*w).sum()/w.sum().clamp(min=1)
    return lo + ln


def relabel(mt, isn, nok, gate):
    """Учитель согласуется с правилами трекера: верная отметка за стробом недоступна → «нет отметки»,
       а сама отметка тогда — новый объект."""
    B, O, J = gate.shape
    m = mt.clamp(min=0, max=J - 1)
    ok_ = (mt >= 0) & (mt < J) & torch.gather(gate, 2, m[..., None])[..., 0]
    mt2 = torch.where((mt >= 0) & (mt < J) & ~ok_, torch.full_like(mt, J), mt)
    owned = torch.zeros(B, J + 1, device=gate.device).scatter_(1, torch.where(ok_, mt, torch.full_like(mt, J)), 1.0)[:, :J]
    isn2 = torch.where(nok > 0, torch.maximum(isn, 1.0 - owned), isn)
    return mt2, isn2, float((((mt >= 0) & (mt < J)) & ~ok_).sum())


def _size_batches(A, batch, rng, budget=None):
    """Батчи из примеров похожего размера: не больше batch примеров и не больше budget пар «объект — отметка»
       с учётом дополнения до самого большого примера батча (n·O_max·J_max) — иначе крупные сцены не влезают в память."""
    budget = budget or C.PAIR_BUDGET
    O = np.array([len(s[2]) for s in A]); J = np.array([len(s[4]) for s in A])
    order = np.argsort(O*J*rng.uniform(0.9, 1.1, len(A))); bs, cur, mo, mj = [], [], 0, 0
    for i in order:
        o, j = max(mo, O[i]), max(mj, J[i])
        if cur and (len(cur) >= batch or (len(cur) + 1)*o*j > budget):
            bs.append(np.array(cur)); cur, o, j = [], O[i], J[i]
        cur.append(i); mo, mj = o, j
    if cur: bs.append(np.array(cur))
    rng.shuffle(bs); return bs


def _conf_batch(Cs, idx):
    t = lambda x, dt=torch.float32: torch.tensor(np.array(x), dtype=dt, device=C.DEVICE)
    s = [Cs[i] for i in idx]
    return (t([x[0] for x in s])[:, None], t([x[1] for x in s])[:, None], t([float(x[2]) for x in s])[:, None],
            t([x[3] for x in s]), t([x[4] for x in s]), t([x[5] for x in s]))


# ══════════════════════════════════════════════════════════════════
#  Сохранение, привязка к фильтру
# ══════════════════════════════════════════════════════════════════
def file_hash(path):
    with open(path, "rb") as f: return hashlib.sha1(f.read()).hexdigest()[:12]


def save(net, path, t_conf, filt_path, extra=None):
    meta = {"profile": C.PROFILE, "hid": net.hid, "t_conf": t_conf, "filter": os.path.basename(filt_path),
            "filter_hash": file_hash(filt_path), **(extra or {})}
    torch.save({"sd": net.state_dict(), "meta": meta, "t_conf": t_conf}, path)


def tracker_filter(path):
    """Фильтр трекера по чекпоинту: НФ2 (meta variant = 2, с C.QW_FIT) или НФ без калибровки κ."""
    meta = torch.load(path, map_location="cpu").get("meta", {})
    if meta.get("variant") == 2:
        import nn_filter2 as NF2
        return NF2.tracker_filter(path)
    return NF.tracker_filter(path)


def load(path=None, filt_path=None):
    """Отождествитель (сеть, порог подтверждения). Если фильтр сейчас другой — предупреждение."""
    path = path or C.ckpt("assoc"); filt_path = filt_path or C.ckpt("filter")
    ck = torch.load(path, map_location=C.DEVICE); meta = ck.get("meta", {})
    net = AssocNet(meta.get("hid")).to(C.DEVICE); net.load_state_dict(ck["sd"]); net.eval()
    if meta.get("filter_hash") and os.path.exists(filt_path) and meta["filter_hash"] != file_hash(filt_path):
        print(f"[!] отождествитель {os.path.basename(path)} обучен с фильтром {meta['filter']} "
              f"(хеш {meta['filter_hash']}), а сейчас {os.path.basename(filt_path)} другой — дообучите или переоцените")
    return net, ck.get("t_conf", meta.get("t_conf", 0.5))


# ══════════════════════════════════════════════════════════════════
#  Обучение
# ══════════════════════════════════════════════════════════════════
def train(out=None, scenes=None, val_scenes=None, init=None, n_epochs=None, lr=None, filt_path=None, seed=None):
    """Обучение (или дообучение с init). Сцены по умолчанию — data/<профиль>/synth_{train,val};
       фильтр — filt_path (по умолчанию ckpt/<профиль>/filter.pt; чекпоинт НФ2 — filter2*.pt). Порог подтверждения T_CONF — по максимуму
       сбалансированной точности на валидации."""
    out = out or C.ckpt("assoc"); n_epochs = n_epochs or C.N_EPOCHS_A; lr = lr or C.LR_A
    seed = C.SEED_A if seed is None else seed; filt_path = filt_path or C.ckpt("filter")
    torch.manual_seed(seed); rng = np.random.default_rng(seed); t0 = time.time()
    filt = tracker_filter(filt_path)
    tr_s = scenes if scenes is not None else D.load_scenes("synth", "train")
    va_s = val_scenes if val_scenes is not None else D.load_scenes("synth", "val")
    print(f"{C.summary()}\n  фильтр: {filt_path}; сцен: обучение {len(tr_s)}, валидация {len(va_s)}")
    A = build_samples(tr_s, rng, filt); Av = build_samples(va_s, np.random.default_rng(7), filt)
    Cs = TR.conf_samples(tr_s, rng); Cv = TR.conf_samples(va_s, np.random.default_rng(8))
    print(f"  примеров назначения: {len(A)} (вал. {len(Av)}), подтверждения: {len(Cs)} "
          f"(доля положительных {np.mean([c[5] for c in Cs]):.2f})  [{time.time() - t0:.0f} с]")
    net = AssocNet().to(C.DEVICE)
    if init: net.load_state_dict(torch.load(init, map_location=C.DEVICE)["sd"]); print(f"  старт с {init}")
    print(f"  параметров сети: {sum(p.numel() for p in net.parameters())}")
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3, min_lr=1e-5)
    bce = nn.BCEWithLogitsLoss(); best = 1e9; brng = np.random.default_rng(seed + 5)
    vb = _size_batches(Av, 512, np.random.default_rng(0)); cv_idx = np.arange(len(Cv))
    for ep in range(1, n_epochs + 1):
        net.train(); tot = 0.; nb = 0; t0 = time.time()
        for ib in _size_batches(A, C.BATCH_A, brng):
            b = collate([A[i] for i in ib])
            logP, parts = net(*b[:8], with_parts=True)
            mt, isn, _ = relabel(b[8], b[9], b[5], parts["gate"])
            la = assign_loss(logP, mt, isn, b[2], b[5])
            c = _conf_batch(Cs, brng.integers(0, len(Cs), C.BATCH_A))
            lc = bce(net.confirm_logit(*c[:5])[:, 0], c[5])
            loss = la + C.LAMBDA_CONF*lc
            if not torch.isfinite(loss): continue
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 5.0); opt.step()
            tot += float(loss.detach()); nb += 1
        net.eval()
        with torch.no_grad():
            vl = cnt = n_out = n_all = 0
            for ib in vb:
                b = collate([Av[i] for i in ib]); logP, parts = net(*b[:8], with_parts=True)
                mt, isn, nout = relabel(b[8], b[9], b[5], parts["gate"]); n_out += nout
                vl += float(assign_loss(logP, mt, isn, b[2], b[5]))*len(ib); cnt += len(ib)
                n_all += float(((b[8] >= 0) & (b[8] < b[5].shape[1])).sum())
            vl /= max(cnt, 1)
            c = _conf_batch(Cv, cv_idx); cl = net.confirm_logit(*c[:5])[:, 0]
            vc = float(bce(cl, c[5])); acc = float(((cl > 0).float() == c[5]).float().mean())
        sch.step(vl + vc); flag = ""
        if vl + vc < best: best = vl + vc; torch.save({"sd": net.state_dict()}, out); flag = " [best]"
        print(f"  эпоха {ep:3d}/{n_epochs}: потеря {tot/max(nb, 1):.4f}  вал.: назначение {vl:.4f}, подтверждение {vc:.4f} "
              f"(точн. {100*acc:.1f} %); верных отметок за стробом {100*n_out/max(n_all, 1):.1f} %  [{time.time() - t0:.0f} с]{flag}")
    net.load_state_dict(torch.load(out, map_location=C.DEVICE)["sd"]); net.eval()
    with torch.no_grad():
        c = _conf_batch(Cv, cv_idx); p = torch.sigmoid(net.confirm_logit(*c[:5])[:, 0]).cpu().numpy(); y = c[5].cpu().numpy()
    grid = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    ba = [0.5*((p[y > 0.5] >= t).mean() + (p[y < 0.5] < t).mean()) for t in grid]
    t_conf = grid[int(np.argmax(ba))]
    save(net, out, t_conf, filt_path)
    print(f"  порог подтверждения T_CONF = {t_conf} (сбалансированная точность {100*max(ba):.1f} %)\n[OK] → {out}")
    return net, t_conf


def finetune(init=None, sets=("eglc", "trajair"), out=None, n_epochs=20, lr=3e-4, val_frac=0.1, filt_path=None, syn=0.0):
    """Дообучение на train-частях реальных наборов (data/<профиль>/<набор>_train); валидация — последние val_frac
       сцен каждого набора. syn — доля синтетических сцен в смеси (0 — только реальные; 0.5 — поровну): они
       генерируются заново (D.make_scenes) и не дают отождествителю «забыть» синтетику."""
    tr_s, va_s = [], []
    for nm in sets:
        S = D.load_scenes(nm, "train"); nv = max(1, int(len(S)*val_frac))
        tr_s += S[:-nv]; va_s += S[-nv:]
        print(f"  {nm}: сцен для дообучения {len(S) - nv}, для валидации {nv}")
    if syn > 0:
        nt, nv = int(len(tr_s)*syn/(1 - syn)), int(len(va_s)*syn/(1 - syn))
        tr_s += D.make_scenes(nt, 9101); va_s += D.make_scenes(nv, 9102)
        print(f"  синтетика: сцен для дообучения {nt}, для валидации {nv}")
    return train(out or C.ckpt("assoc", "ft"), scenes=tr_s, val_scenes=va_s, init=init or C.ckpt("assoc"),
                 n_epochs=n_epochs, lr=lr, filt_path=filt_path)


def smoke(epochs=2, n_train=40, n_val=10, filt_path=None):
    """Проверка кода: сцены генерируются на месте, 2 эпохи."""
    return train(C.ckpt("assoc", "smoke"), scenes=D.make_scenes(n_train, 101), val_scenes=D.make_scenes(n_val, 102),
                 n_epochs=epochs, filt_path=filt_path)


# ══════════════════════════════════════════════════════════════════
#  Решения для трекера
# ══════════════════════════════════════════════════════════════════
def net_decider(net, diag=None):
    """decide для tracker.run_tracker. diag — список: для каждой трассы на каждом обзоре дописывается
       (решение по классической оценке, решение сети, обзор) — сколько решений сеть меняет относительно классики."""
    @torch.no_grad()
    def decide(objs, pts, k, scn, filt):
        b = TR.pack(objs, pts, k, scn, filt)
        logP, parts = net(*b, with_parts=True); P = logP[0].exp().cpu().numpy(); O, J = len(objs), len(pts)
        base, gate = parts["base"][0].cpu().numpy(), parts["gate"][0].cpu().numpy()
        single = [len(ob["pts"]) == 1 and not ob["track"] for ob in objs]
        cand = sorted(((P[o, j], o, j) for o in range(O) for j in range(J) if not single[o]), reverse=True)
        uo, uj, pairs = set(), set(), []
        for p, o, j in cand:
            if o in uo or j in uj: continue
            if p > P[o, J] and p > P[O, j]: pairs.append((o, j)); uo.add(o); uj.add(j)
        branches = [(o, j) for o in range(O) if single[o] for j in range(J) if j not in uj and P[o, j] >= C.BRANCH_THR]
        hb = {o for o, _ in branches}
        if diag is not None:
            for o, ob in enumerate(objs):
                if not ob["track"]: continue
                sc = np.where(gate[o], base[o], -np.inf); jc = int(np.argmax(sc)) if J else -1
                cls = jc if J and sc[jc] > TR.ln_miss() else -1
                diag.append((cls, dict(pairs).get(o, -1), k))
        return pairs, [o for o in range(O) if o not in uo and o not in hb], [j for j in range(J) if j not in uj], branches
    return decide


def net_confirmer(net, t_conf):
    @torch.no_grad()
    def confirm(obs_list, k, scn):
        if not obs_list: return []
        t = lambda x: torch.tensor(np.array(x), device=C.DEVICE)
        arr = [TR.obj_arrays(ob["pts"], ob["ks"], k + 1, ob["pts"][-1]) for ob in obs_list]
        lg = net.confirm_logit(t([a[0] for a in arr])[None], t([a[1] for a in arr])[None],
                               t(np.array([a[2] for a in arr], np.float32))[None],
                               t(np.array([scn["T"]], np.float32)), t(np.array([scn["sigma"]], np.float32)))[0]
        return list((torch.sigmoid(lg) >= t_conf).cpu().numpy())
    return confirm


def deciders(net, t_conf, diag=None):
    """(decide, confirm) для tracker.run_tracker."""
    return net_decider(net, diag), net_confirmer(net, t_conf)