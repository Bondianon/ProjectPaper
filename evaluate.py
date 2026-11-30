# -*- coding: utf-8 -*-
"""
evaluate.py — оценка трекера на тестовых сценах и диагностика фильтра.

Варианты (трекер tracker.run_tracker один и тот же, меняются фильтр и решения):
  ФК+класс.  — ФК-CV (q подобран на смеси видов движения) + венгерский алгоритм (classic_decider) + SPRT;
  НФ+класс.  — нейросетевой фильтр + венгерский алгоритм + SPRT          (вклад фильтра: разница с ФК+класс.);
  НФ+сеть    — нейросетевой фильтр + нейросетевой отождествитель и подтверждение (вклад отождествителя).
Порог SPRT подбирается один раз на synth/val (classic.tune_sprt) и хранится в ckpt/<профиль>/sprt.json;
q ФК-CV — в ckpt/<профиль>/kf_q.json.

Метрики (трасса приписывается цели, чьих отметок в ней больше всего; если больше помех — трасса ложная;
учитываются цели с ≥ C.MIN_DET отметками):
  полнота, %       — доля обзоров цели от подтверждения её трассы до последней отметки трассы, по всем трассам цели;
  пропущено, %     — цели без единой трассы;
  ложных           — ложных трасс на сцену и на час наблюдения;
  разрывов         — трасс на цель сверх одной (по целям, у которых есть трасса);
  чужих, %         — доля чужих отметок (помехи и другие цели) в трассах после подтверждения;
  задержка         — обзоров от первой отметки цели до подтверждения первой её трассы;
  СКО, м           — ошибка положения трасс цели на обзорах с отметкой;
  GOSPA, м         — на каждом обзоре: истинные цели против оценок трасс, обновлённых на этом обзоре
                     (c = C.GOSPA_C, p = 2, α = 2); среднее по обзорам.
Разбивка — по T (C.EVAL_T_BINS) и плотности помех (C.EVAL_DENS_BINS).

Запуск:
  import evaluate as E
  E.main(n=20)        # дымовой тест: 20 сцен каждого набора
  E.main()            # все тестовые сцены
  E.main(workers=8)   # параллельно на 8 процессах (CPU); в .py-файле — внутри if __name__ == "__main__":
  E.main(names=("ФК+класс.", "НФ+класс.", "НФ2+класс."), workers=8)   # трекер с НФ2 (и "НФ2д+класс." — дообученный)
  E.sweep(workers=8)  # кривые «полнота — ложные трассы» при нескольких порогах (200 сцен каждого набора)
  E.stats()           # распределения по сценам, попарные сравнения и решения трекера (по eval_<набор>.csv)
  E.filter_eval()     # фильтры: точность и её распределение, NEES/NIS, смещение на манёвре (НФ и ФК на одних траекториях)
  E.gate_check()      # доля истинных отметок вне строба трассы
  E.calib_fit()       # калибровка ковариации прогноза S нейросетевого фильтра (s_calib.json; C.CALIB, C.CALIB_NET)
  E.filter_diag()     # диагностика нейросетевого фильтра (бывший diag_filter.py)
Результат: консоль + results/<профиль>/: eval.txt, eval_<набор>.csv (по сценам), sweep.txt, sweep_<набор>.csv,
  gate_check.txt — для plots.py.
"""
import csv, json, multiprocessing as mp, os, time
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

import config as C
import data as D
import tracker as TR
import classic as CL
import nn_filter as NF
import nn_filter2 as NF2
import nn_assoc as NA

SYSTEMS = ("ФК+класс.", "НФ+класс.", "НФ+сеть")


def res_dir():
    d = os.path.join(C.ROOT, "results", C.PROFILE); os.makedirs(d, exist_ok=True); return d


# ══════════════════════════════════════════════════════════════════
#  Базовые настройки классики: q ФК-CV и порог SPRT
# ══════════════════════════════════════════════════════════════════
def kf_q():
    path = os.path.join(os.path.dirname(C.ckpt("assoc")), "kf_q.json")
    if os.path.exists(path):
        with open(path) as f: return json.load(f)["q"]
    print("  подбор q ФК-CV на смеси видов движения …")
    ds = D.make_mixed(C.N_KFQ, kinds=C.MIX, seed=C.SEED_KFQ)
    q, e = CL.tune_q(ds, "cv")
    print(f"  q ФК-CV = {q:.3g} м²/с³ (СКО положения {e:.1f} м)")
    with open(path, "w") as f: json.dump({"q": q, "profile": C.PROFILE, "rmse": e}, f)
    return q


def sprt_thr():
    if os.path.exists(CL.sprt_path()): return CL.load_sprt()
    print("  подбор порога SPRT на synth/val …")
    return CL.tune_sprt(D.load_scenes("synth", "val"))


def make_systems(names=SYSTEMS, thr=None, t_conf=None):
    """{имя: (фильтр, decide, confirm)}. thr — порог SPRT (None — подобранный), t_conf — порог сети (None — из чекпоинта)."""
    out = {}; thr = sprt_thr() if thr is None else thr
    if "ФК+класс." in names: out["ФК+класс."] = (CL.KFTrack(kf_q(), "cv"), CL.classic_decider, CL.sprt_confirm(thr))
    if "НФ+класс." in names: out["НФ+класс."] = (NF.tracker_filter(), CL.classic_decider, CL.sprt_confirm(thr))
    for nm, tag in (("НФ2+класс.", None), ("НФ2д+класс.", "ft"), ("НФ2р+класс.", "rft")):   # НФ2, НФ2д, НФ2 на реальных
        if nm in names: out[nm] = (NF2.tracker_filter(C.ckpt("filter2", tag)), CL.classic_decider, CL.sprt_confirm(thr))
    if "НФ+сеть" in names:
        net, tc = NA.load(); dec, conf = NA.deciders(net, tc if t_conf is None else t_conf)
        out["НФ+сеть"] = (NF.tracker_filter(calib=C.CALIB_NET), dec, conf)
    if "НФ2+сеть" in names:                       # отождествитель, обученный на НФ2: assoc_nf2_ft.pt, иначе assoc_nf2.pt
        ap = C.ckpt("assoc", "nf2_ft") if os.path.exists(C.ckpt("assoc", "nf2_ft")) else C.ckpt("assoc", "nf2")
        net, tc = NA.load(ap, C.ckpt("filter2")); dec, conf = NA.deciders(net, tc if t_conf is None else t_conf)
        out["НФ2+сеть"] = (NF2.tracker_filter(), dec, conf)
    if "НФ2−Δf+класс." in names:                  # НФ2 без поправки прогноза Δf (те же веса)
        out["НФ2−Δf+класс."] = (NF2.tracker_filter(no_df=True), CL.classic_decider, CL.sprt_confirm(thr))
    if "НФ2−Δf+сеть" in names:
        ap = C.ckpt("assoc", "nf2_ft") if os.path.exists(C.ckpt("assoc", "nf2_ft")) else C.ckpt("assoc", "nf2")
        net, tc = NA.load(ap, C.ckpt("filter2")); dec, conf = NA.deciders(net, tc if t_conf is None else t_conf)
        out["НФ2−Δf+сеть"] = (NF2.tracker_filter(no_df=True), dec, conf)
    if "НФ2р+сеть" in names:                      # НФ2, дообученный на реальных + отождествитель на нём (nf2r_ft, иначе nf2r)
        ap = C.ckpt("assoc", "nf2r_ft") if os.path.exists(C.ckpt("assoc", "nf2r_ft")) else C.ckpt("assoc", "nf2r")
        net, tc = NA.load(ap, C.ckpt("filter2", "rft")); dec, conf = NA.deciders(net, tc if t_conf is None else t_conf)
        out["НФ2р+сеть"] = (NF2.tracker_filter(C.ckpt("filter2", "rft")), dec, conf)
    if "НФ2+сеть0" in names:                      # тот же, но без дообучения на реальных (assoc_nf2.pt)
        net, tc = NA.load(C.ckpt("assoc", "nf2"), C.ckpt("filter2")); dec, conf = NA.deciders(net, tc if t_conf is None else t_conf)
        out["НФ2+сеть0"] = (NF2.tracker_filter(), dec, conf)
    return out


# ══════════════════════════════════════════════════════════════════
#  Метрики сцены
# ══════════════════════════════════════════════════════════════════
def truth_at(scn, t, k):
    s0, s = scn["targets"][t]
    if not (s0 <= k < s0 + len(s)): return None
    p = s[k - s0, :2]; return p if np.all(np.isfinite(p)) else None


def gospa(X, Y, c):
    """GOSPA (p = 2, α = 2): (значение, сумма квадратов локализации, пропущено, ложных)."""
    nx, ny = len(X), len(Y)
    if nx == 0 or ny == 0: return (c**2/2*(nx + ny))**0.5, 0.0, nx, ny
    D2 = np.minimum(((X[:, None] - Y[None])**2).sum(-1), c**2)
    r, cc = linear_sum_assignment(D2); ok = D2[r, cc] < c**2
    loc = float(D2[r, cc][ok].sum()); na = int(ok.sum())
    return (loc + c**2/2*(nx + ny - 2*na))**0.5, loc, nx - na, ny - na


def score_scene(scn, archive):
    """Суммы по сцене (агрегируются в таблицы)."""
    lab = lambda k, j: int(scn["scans"][k][1][j])
    det = TR.dets(scn); tg = [t for t, d in det.items() if len(d) >= C.MIN_DET]
    owner, n_false = [], 0
    for tr in archive:
        ls = [lab(k, j) for k, j in tr["meas"]]; u, n = np.unique(ls, return_counts=True)
        t = int(u[np.argmax(n)])
        if t < 0: n_false += 1
        owner.append(t)
    r = dict(T=scn["T"], dens=scn["dens"], pd=scn["pd"], sigma=scn["sigma"], hours=scn["N"]*scn["T"]/3600,
             n_tgt=len(tg), n_false=n_false, n_tracks=len(archive), cov_num=0, cov_den=0, missed=0,
             frag=0, n_tracked=0, imp_num=0, imp_den=0, delay_sum=0.0, delay_n=0, se_sum=0.0, se_n=0)
    for t in tg:
        mine = [tr for tr, o in zip(archive, owner) if o == t]
        alive = {k for k in range(scn["N"]) if truth_at(scn, t, k) is not None}
        cov = set()
        for tr in mine:
            k_last = max(k for k, _ in tr["meas"]); cov |= {k for k in alive if tr["conf"] <= k <= k_last}
            after = [lab(k, j) for k, j in tr["meas"] if k >= tr["conf"]]
            r["imp_num"] += sum(1 for l in after if l != t); r["imp_den"] += len(after)
            for k, p in tr["est"].items():
                q = truth_at(scn, t, k)
                if q is not None: r["se_sum"] += float(((np.asarray(p) - q)**2).sum()); r["se_n"] += 1
        r["cov_num"] += len(cov); r["cov_den"] += len(alive)
        if mine:
            r["n_tracked"] += 1; r["frag"] += len(mine) - 1
            r["delay_sum"] += min(tr["conf"] for tr in mine) - det[t][0][0]; r["delay_n"] += 1
        else:
            r["missed"] += 1
    r.update(decisions(scn, archive, owner))
    g = []
    for k in range(scn["N"]):
        X = np.array([p for t in range(len(scn["targets"])) for p in [truth_at(scn, t, k)] if p is not None]).reshape(-1, 2)
        Y = np.array([tr["est"][k] for tr in archive if k in tr["est"]], float).reshape(-1, 2)
        g.append(gospa(X, Y, C.GOSPA_C)[0])
    r["gospa_sum"], r["gospa_n"] = float(np.sum(g)), len(g)
    return r


DEC = ("dec_ok", "dec_clutter", "dec_other", "dec_miss_in", "dec_miss_out", "dec_nomark")
DEC_NAMES = {"dec_ok": "верная отметка", "dec_clutter": "взята помеха", "dec_other": "взята чужая цель",
             "dec_miss_in": "пропуск, отметка в стробе", "dec_miss_out": "пропуск, отметка вне строба",
             "dec_nomark": "пропуск, отметки цели нет"}


def decisions(scn, archive, owner):
    """Решения трекера по подтверждённым трассам настоящих целей, на каждом обзоре, где трасса принимала решение:
       взята отметка своей цели / помеха / отметка другой цели; не взято ничего, хотя отметка своей цели была
       (в стробе или вне строба по прогнозу трассы) / не взято ничего, и отметки своей цели не было."""
    c = dict.fromkeys(DEC, 0); sg = scn["sigma"]
    for tr, t in zip(archive, owner):
        if t < 0: continue
        got = dict(tr["meas"])
        for k, f in tr["pri"].items():
            pts, lab = scn["scans"][k]
            if k in got:
                l = int(lab[got[k]]); c["dec_ok" if l == t else "dec_clutter" if l < 0 else "dec_other"] += 1
                continue
            j = np.where(lab == t)[0]
            if not len(j): c["dec_nomark"] += 1; continue
            nu = pts[j[0]] - f[0:2]; S = np.array([[f[2], f[3]], [f[3], f[4]]])
            ing = float(nu @ np.linalg.solve(S, nu)) <= C.GATE_D2 or np.linalg.norm(nu) <= C.R_MIN_K*sg*np.sqrt(2)
            c["dec_miss_in" if ing else "dec_miss_out"] += 1
    return c


def aggregate(rows):
    """Строки сцен → метрики."""
    s = lambda key: sum(r[key] for r in rows); f = lambda a, b: a/b if b else float("nan")
    return {"сцен": len(rows),
            "трасс/сцену": f(s("n_tracks"), len(rows)),
            "полнота, %": 100*f(s("cov_num"), s("cov_den")),
            "пропущено, %": 100*f(s("missed"), s("n_tgt")),
            "ложных/сцену": f(s("n_false"), len(rows)),
            "ложных/час": f(s("n_false"), s("hours")),
            "разрывов/цель": f(s("frag"), s("n_tracked")),
            "чужих, %": 100*f(s("imp_num"), s("imp_den")),
            "задержка, обз.": f(s("delay_sum"), s("delay_n")),
            "СКО, м": f(s("se_sum"), s("se_n"))**0.5,
            "GOSPA, м": f(s("gospa_sum"), s("gospa_n"))}


# ══════════════════════════════════════════════════════════════════
#  Прогон
# ══════════════════════════════════════════════════════════════════
_W = {}                                    # состояние процесса-исполнителя (пул)


def _w_init(set_name, n, sname, thr, t_conf):
    """Исполнитель: свои сцены и своя система на CPU в один поток (батчи трекера малы — GPU здесь не выигрывает)."""
    C.DEVICE = "cpu"; torch.set_num_threads(1)
    _W["scns"] = D.load_scenes(set_name, "test", n); _W["sys"] = make_systems((sname,), thr, t_conf)[sname]


def _w_scene(i):
    filt, dec, conf = _W["sys"]; scn = _W["scns"][i]
    with torch.no_grad(): return score_scene(scn, TR.run_tracker(scn, filt, dec, conf))


def run_set(name, names, n=None, workers=1, thr=None, t_conf=None, quiet=False):
    """{система: [строки сцен]} для набора name (split test). workers > 1 — пул процессов по сценам (CPU)."""
    try: scns = D.load_scenes(name, "test", n)
    except FileNotFoundError as e: print(f"  [!] {name}: {e}"); return None
    out = {}; N = len(scns)
    if workers <= 1: systems = make_systems(names, thr, t_conf)
    for sname in names:
        t0 = time.time(); rows = []
        if workers <= 1:
            filt, dec, conf = systems[sname]
            for i, scn in enumerate(scns):
                with torch.no_grad(): rows.append(score_scene(scn, TR.run_tracker(scn, filt, dec, conf)))
                if not quiet and (i + 1) % 50 == 0: print(f"    {name} / {sname}: {i + 1}/{N}  [{time.time() - t0:.0f} с]")
        else:
            ctx = mp.get_context("spawn")
            with ctx.Pool(workers, initializer=_w_init, initargs=(name, n, sname, thr, t_conf)) as pool:
                for i, r in enumerate(pool.imap(_w_scene, range(N), chunksize=4)):
                    rows.append(r)
                    if not quiet and (i + 1) % 100 == 0: print(f"    {name} / {sname}: {i + 1}/{N}  [{time.time() - t0:.0f} с]")
        out[sname] = rows
        print(f"  {name} / {sname}: {N} сцен  [{time.time() - t0:.0f} с]")
    return out


KEYS = ("трасс/сцену", "полнота, %", "пропущено, %", "ложных/сцену", "ложных/час", "разрывов/цель", "чужих, %",
        "задержка, обз.", "СКО, м", "GOSPA, м")


def table(res, title):
    L = [title, f"  {'вариант':<11}{'сцен':>6}" + "".join(f"{k:>16}" for k in KEYS)]
    for sname, rows in res.items():
        a = aggregate(rows)
        L.append(f"  {sname:<11}{a['сцен']:>6}" + "".join(f"{a[k]:>16.2f}" for k in KEYS))
    return L


def breakdown(res, key, bins, label, cap):
    L = [f"  по {label} (полнота, % / ложных на сцену / GOSPA, м):",
         f"    {'вариант':<11}" + "".join(f"{f'{lo:g}–{min(hi, cap):g}':>24}" for lo, hi in bins)]
    for sname, rows in res.items():
        cells = []
        for lo, hi in bins:
            a = aggregate([r for r in rows if lo <= r[key] < hi])
            cells.append(f"{a['полнота, %']:6.1f} / {a['ложных/сцену']:5.2f} / {a['GOSPA, м']:5.0f}" if a["сцен"] else "—")
        L.append(f"    {sname:<11}" + "".join(f"{c:>24}" for c in cells))
    return L


def save_csv(name, res, keep=False):
    """keep — оставить в файле строки систем, которых нет в res (дописать новые системы к прошлому прогону)."""
    path = os.path.join(res_dir(), f"eval_{name}.csv")
    cols = list(next(iter(res.values()))[0].keys()); old = []
    if keep and os.path.exists(path):
        with open(path, newline="", encoding="utf-8") as f:
            rd = csv.reader(f); hdr = next(rd, None)
            if hdr == ["система", "сцена"] + cols: old = [r for r in rd if r[0] not in res]
            else: print(f"[!] {path}: другие столбцы — прошлые строки не сохранены")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["система", "сцена"] + cols); w.writerows(old)
        for sname, rows in res.items():
            for i, r in enumerate(rows): w.writerow([sname, i] + [r[c] for c in cols])
    return path


def prepare():
    """q ФК и порог SPRT подбираются один раз в главном процессе (до пула, чтобы исполнители не подбирали их одновременно)."""
    kf_q(); sprt_thr()


def main(n=None, sets=None, names=SYSTEMS, workers=1, keep=False):
    """n — сцен каждого набора (None — все); sets — наборы (по умолчанию C.EVAL_SETS); names — варианты;
       workers — процессов (> 1 — параллельно по сценам на CPU); keep — в eval_<набор>.csv оставить строки других
       систем из прошлого прогона (пересчитать только names, n — то же, что в прошлый раз)."""
    print(f"{C.summary()}\n  фильтр: {C.ckpt('filter')}; отождествитель: {C.ckpt('assoc')}; процессов: {workers}")
    prepare(); L = [C.summary(), ""]
    for name in (sets or C.EVAL_SETS):
        res = run_set(name, names, n, workers)
        if not res: continue
        L += table(res, f"Набор {name} (test)")
        L += breakdown(res, "T", C.EVAL_T_BINS, "периоду обзора T, с", C.T_RANGE[1])
        L += breakdown(res, "dens", C.EVAL_DENS_BINS, "плотности помех, на км² за обзор", C.DENS_MAX)
        L.append(f"  сцены: {save_csv(name, res, keep)}\n")
    txt = "\n".join(L); print("\n" + txt)
    path = os.path.join(res_dir(), "eval.txt")
    with open(path, "w", encoding="utf-8") as f: f.write(txt + "\n")
    print(f"[OK] → {path}")


# ══════════════════════════════════════════════════════════════════
#  Статистика по сценам и решениям (по eval_<набор>.csv, без новых прогонов)
# ══════════════════════════════════════════════════════════════════
# метрика сцены: (имя, функция строки, больше — лучше)
SCENE_METRICS = (
    ("полнота, %", lambda r: 100*r["cov_num"]/r["cov_den"] if r["cov_den"] else np.nan, True),
    ("ложных/час", lambda r: r["n_false"]/r["hours"] if r["hours"] else np.nan, False),
    ("СКО, м", lambda r: (r["se_sum"]/r["se_n"])**0.5 if r["se_n"] else np.nan, False),
)
# сводная метрика набора — отношение сумм по сценам (как в таблицах main): (имя, числитель, знаменатель, множитель)
POOLED = (("полнота, %", "cov_num", "cov_den", 100.0), ("ложных/час", "n_false", "hours", 1.0),
          ("СКО, м", "se_sum", "se_n", None))
PAIRS = (("ФК+класс.", "НФ+класс."), ("НФ+класс.", "НФ+сеть"), ("ФК+класс.", "НФ+сеть"),
         ("НФ+класс.", "НФ2+класс."), ("ФК+класс.", "НФ2+класс."), ("НФ2+класс.", "НФ2д+класс."), ("ФК+класс.", "НФ2д+класс."),
         ("НФ2+класс.", "НФ2+сеть"), ("НФ+сеть", "НФ2+сеть"), ("ФК+класс.", "НФ2+сеть"),
         ("НФ2+сеть0", "НФ2+сеть"), ("ФК+класс.", "НФ2+сеть0"),
         ("НФ2+класс.", "НФ2р+класс."), ("ФК+класс.", "НФ2р+класс."), ("НФ2+сеть", "НФ2р+сеть"), ("ФК+класс.", "НФ2р+сеть"),
         ("НФ2+класс.", "НФ2−Δf+класс."), ("НФ2+сеть", "НФ2−Δf+сеть"))


def _read_csv(name):
    path = os.path.join(res_dir(), f"eval_{name}.csv")
    if not os.path.exists(path): return None
    out = {}
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sname = row.pop("система"); i = int(row.pop("сцена"))
            out.setdefault(sname, {})[i] = {k: float(v) for k, v in row.items()}
    return out


def _ci(boot):
    return np.nanpercentile(boot, 2.5), np.nanpercentile(boot, 97.5)


def _fmt(x, d=1): return "—" if not np.isfinite(x) else f"{x:.{d}f}"


def stats(sets=None, B=2000, seed=0):
    """По сценам (eval_<набор>.csv из main):
       1) распределение метрики сцены у каждого варианта: медиана [квартили], среднее [95 % ДИ, бутстреп по сценам];
          для числа ложных трасс — индекс дисперсии (дисперсия / среднее; у пуассоновского 1);
       2) сводная метрика (отношение сумм, как в main) [95 % ДИ, бутстреп по сценам];
       3) попарно на одних и тех же сценах (B − A): медиана разности, средняя разность [95 % ДИ], критерий Уилкоксона,
          доля сцен, где B лучше / хуже / так же;
       4) решения трекера: доли событий [95 % ДИ, бутстреп по сценам] и попарные разности долей.
       Пишет results/<профиль>/stats.txt."""
    from scipy.stats import wilcoxon
    rng = np.random.default_rng(seed); L = []
    for name in (sets or C.EVAL_SETS):
        R = _read_csv(name)
        if not R: print(f"  [!] нет eval_{name}.csv — сначала main()"); continue
        sysn = [s_ for s_ in SYSTEMS if s_ in R] + [s_ for s_ in R if s_ not in SYSTEMS]
        idx = sorted(set.intersection(*[set(R[s_]) for s_ in sysn])); n = len(idx)
        Bi = rng.integers(0, n, (B, n))                    # одни и те же выборки сцен для всех вариантов (парность)
        col = lambda s_, k: np.array([R[s_][i][k] for i in idx])
        L += [f"\n══ Набор {name}: {n} сцен, бутстреп {B} ══"]

        L += ["\n1) Распределение по сценам: медиана [Q1; Q3]   среднее [95 % ДИ]"]
        for mname, fn, _ in SCENE_METRICS:
            L.append(f"  {mname}")
            for s_ in sysn:
                x = np.array([fn(R[s_][i]) for i in idx]); xb = x[Bi]
                q1, md, q3 = np.nanpercentile(x, [25, 50, 75]); lo, hi = _ci(np.nanmean(xb, 1))
                extra = ""
                if mname == "ложных/час":
                    c = col(s_, "n_false"); extra = f"   ложных на сцену: среднее {c.mean():.2f}, индекс дисперсии {c.var()/max(c.mean(), 1e-9):.1f}"
                L.append(f"    {s_:<11} {_fmt(md):>8} [{_fmt(q1)}; {_fmt(q3)}]   {_fmt(np.nanmean(x)):>8} [{_fmt(lo)}; {_fmt(hi)}]"
                         f"   (сцен {int(np.isfinite(x).sum())}){extra}")

        L += ["\n2) Сводная метрика (отношение сумм по сценам) [95 % ДИ]"]
        for mname, a, b, mul in POOLED:
            cells = []
            for s_ in sysn:
                num, den = col(s_, a), col(s_, b)
                f = (lambda nu, de: (nu.sum(-1)/de.sum(-1))**0.5) if mul is None else (lambda nu, de: mul*nu.sum(-1)/de.sum(-1))
                v = float(f(num, den)); lo, hi = _ci(f(num[Bi], den[Bi]))
                cells.append(f"{s_} {_fmt(v)} [{_fmt(lo)}; {_fmt(hi)}]")
            L.append(f"  {mname:<12} " + "   ".join(cells))

        L += ["\n3) Попарно, B − A на одних сценах: медиана разности; средняя разность [95 % ДИ]; Уилкоксон p; "
              "B лучше / хуже / так же, % сцен"]
        for A, Bn in PAIRS:
            if A not in R or Bn not in R: continue
            L.append(f"  {Bn} − {A}")
            for mname, fn, up in SCENE_METRICS:
                xa = np.array([fn(R[A][i]) for i in idx]); xb_ = np.array([fn(R[Bn][i]) for i in idx])
                ok = np.isfinite(xa) & np.isfinite(xb_); d = (xb_ - xa)[ok]
                if not len(d): L.append(f"    {mname:<12} —"); continue
                db = np.where(ok, xb_ - xa, np.nan)[Bi]; lo, hi = _ci(np.nanmean(db, 1))
                try: pv = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
                except ValueError: pv = float("nan")
                better = (d > 0) if up else (d < 0); worse = (d < 0) if up else (d > 0)
                L.append(f"    {mname:<12} {_fmt(np.median(d)):>8}; {_fmt(d.mean()):>8} [{_fmt(lo)}; {_fmt(hi)}];  p = {pv:.2g};  "
                         f"{100*better.mean():.0f} / {100*worse.mean():.0f} / {100*(d == 0).mean():.0f}")

        if all(k in R[sysn[0]][idx[0]] for k in DEC):
            L += ["\n4) Решения трекера по трассам настоящих целей: доля от всех решений, % [95 % ДИ]"]
            tot = {s_: sum(col(s_, k) for k in DEC) for s_ in sysn}
            L.append(f"  {'':<28}" + "".join(f"{s_:>26}" for s_ in sysn))
            for k in DEC:
                cells = []
                for s_ in sysn:
                    c, t_ = col(s_, k), tot[s_]; v = 100*c.sum()/max(t_.sum(), 1)
                    lo, hi = _ci(100*c[Bi].sum(1)/np.maximum(t_[Bi].sum(1), 1))
                    cells.append(f"{v:.2f} [{lo:.2f}; {hi:.2f}]")
                L.append(f"  {DEC_NAMES[k]:<28}" + "".join(f"{c_:>26}" for c_ in cells))
            L.append(f"  {'решений всего':<28}" + "".join(f"{int(tot[s_].sum()):>26}" for s_ in sysn))
            L.append("  попарно, разность долей B − A, п. п. [95 % ДИ]: ошибка отождествления (помеха + чужая цель); "
                     "пропуск при отметке в стробе")
            for A, Bn in PAIRS:
                if A not in R or Bn not in R: continue
                cells = []
                for ks in (("dec_clutter", "dec_other"), ("dec_miss_in",)):
                    sh = lambda s_, I: 100*sum(col(s_, k)[I].sum(-1) for k in ks)/np.maximum(tot[s_][I].sum(-1), 1)
                    v = float(sh(Bn, slice(None)) - sh(A, slice(None))); lo, hi = _ci(sh(Bn, Bi) - sh(A, Bi))
                    cells.append(f"{v:+.2f} [{lo:+.2f}; {hi:+.2f}]")
                L.append(f"    {Bn} − {A}:   ошибка {cells[0]};   пропуск в стробе {cells[1]}")
    txt = "\n".join(L); print(txt)
    path = os.path.join(res_dir(), "stats.txt")
    with open(path, "w", encoding="utf-8") as f: f.write(C.summary() + "\n" + txt + "\n")
    print(f"[OK] → {path}")


# ══════════════════════════════════════════════════════════════════
#  Кривые порогов: полнота — ложные трассы
# ══════════════════════════════════════════════════════════════════
def sweep(n=200, sets=None, names=SYSTEMS, workers=1, sprt=None, tconf=None):
    """Каждый вариант при нескольких порогах подтверждения: классика — SPRT (C.SWEEP_SPRT — сдвиги от подобранного
       порога), сеть — T_CONF (C.SWEEP_TCONF). Пары «полнота — ложные трассы в час» → sweep_<набор>.csv (для plots.py).
       n — сцен каждого набора (по умолчанию 200: кривые, а не точные числа)."""
    prepare(); thr0 = sprt_thr()
    sprt = [thr0 + d for d in (sprt or C.SWEEP_SPRT)]; tconf = list(tconf or C.SWEEP_TCONF)
    print(f"{C.summary()}\n  пороги SPRT: {', '.join(f'{t:.2f}' for t in sprt)} (подобранный {thr0:.2f}); "
          f"T_CONF: {', '.join(f'{t:g}' for t in tconf)}; процессов: {workers}")
    L = [C.summary(), ""]
    for name in (sets or C.EVAL_SETS):
        recs = []
        for sname in names:
            grid = [("T_CONF", t) for t in tconf] if sname.endswith("+сеть") else [("SPRT", t) for t in sprt]
            for kind, t in grid:
                res = run_set(name, (sname,), n, workers, thr=t if kind == "SPRT" else None,
                              t_conf=t if kind == "T_CONF" else None, quiet=True)
                if not res: break
                a = aggregate(res[sname]); recs.append(dict(система=sname, порог=kind, значение=t, **a))
        if not recs: continue
        L += [f"Набор {name} (test, {recs[0]['сцен']} сцен): кривые порогов",
              f"  {'вариант':<11}{'порог':>16}" + "".join(f"{k:>16}" for k in KEYS)]
        L += [f"  {r['система']:<11}{r['порог'] + ' ' + format(r['значение'], '.2f'):>16}" +
              "".join(f"{r[k]:>16.2f}" for k in KEYS) for r in recs]
        path = os.path.join(res_dir(), f"sweep_{name}.csv")
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(recs[0].keys())); w.writeheader(); w.writerows(recs)
        L.append(f"  → {path}\n")
    txt = "\n".join(L); print("\n" + txt)
    path = os.path.join(res_dir(), "sweep.txt")
    with open(path, "w", encoding="utf-8") as f: f.write(txt + "\n")
    print(f"[OK] → {path}")


# ══════════════════════════════════════════════════════════════════
#  Проверка строба: попадает ли истинная отметка в строб трассы
# ══════════════════════════════════════════════════════════════════
def _gate_rows(filt, scn):
    """Фильтр ведётся по истинным отметкам каждой цели (пропуски — экстраполяция). Для каждого обзора с отметкой:
       (T, d², в стробе, обзоров без отметки перед ним, манёвр по истине)."""
    det = TR.dets(scn); seqs, meta = [], []
    for t, d in det.items():
        if len(d) < C.MIN_DET: continue
        k0, k1 = d[0][0], d[-1][0]; z = np.full((k1 - k0 + 1, 2), np.nan)
        for k, j in d: z[k - k0] = scn["scans"][k][0][j]
        seqs.append((z, scn["T"], scn["sigma"])); meta.append((t, k0))
    if not seqs: return []
    F = TR.seq_run(filt, seqs); out = []; T, sg = scn["T"], scn["sigma"]
    for (z, _, _), f, (t, k0) in zip(seqs, F, meta):
        s0, s = scn["targets"][t]; miss = 0
        for i in range(len(z) - 1):
            if not np.all(np.isfinite(z[i + 1])): miss += 1; continue
            nu = z[i + 1] - f[i, 0:2]; S = np.array([[f[i, 2], f[i, 3]], [f[i, 3], f[i, 4]]])
            d2 = float(nu @ np.linalg.solve(S, nu))
            ing = (d2 <= C.GATE_D2) or (np.linalg.norm(nu) <= C.R_MIN_K*sg*np.sqrt(2))
            k = k0 + i + 1; a = k - s0                     # манёвр: |Δv|/T > 1 м/с² по истине
            man = bool(1 <= a < len(s) and np.all(np.isfinite(s[a - 1:a + 1, 2:4]))
                       and np.linalg.norm(s[a, 2:4] - s[a - 1, 2:4])/T > 1.0)
            out.append((T, d2, ing, miss, man)); miss = 0
    return out


def gate_check(sets=None, n=200, names=("ФК+класс.", "НФ+класс.")):
    """Доля истинных отметок вне строба трассы (C.GATE_D2) и согласованность d² = νᵀS⁻¹ν (для верной S:
       среднее ≈ 2, доля d² > 9,21 ≈ 1 %) — по T, после пропусков и на манёвре. n — сцен каждого набора."""
    systems = make_systems(names); L = [f"Проверка строба: d² ≤ {C.GATE_D2:g} или |ν| ≤ {C.R_MIN_K:g}·σ√2; "
                                        f"фильтр ведётся по истинным отметкам; {n} сцен каждого набора"]
    for name in (sets or C.EVAL_SETS):
        try: scns = D.load_scenes(name, "test", n)
        except FileNotFoundError as e: print(f"  [!] {name}: {e}"); continue
        L.append(f"\nНабор {name}: вне строба, % / среднее d² / d² > 9,21, % (число отметок)")
        groups = [("все", lambda r: True)] + [(f"T {lo:g}–{min(hi, C.T_RANGE[1]):g}", lambda r, lo=lo, hi=hi: lo <= r[0] < hi)
                                              for lo, hi in C.EVAL_T_BINS]
        groups += [("после пропуска", lambda r: r[3] > 0), ("манёвр", lambda r: r[4]), ("манёвр, T ≥ 7", lambda r: r[4] and r[0] >= 7)]
        L.append(f"  {'':<16}" + "".join(f"{s:>30}" for s in systems))
        R = {}
        for sname, (filt, _, _) in systems.items():
            t0 = time.time(); rows = []
            with torch.no_grad():
                for scn in scns: rows += _gate_rows(filt, scn)
            R[sname] = rows; print(f"  {name} / {sname}: {len(rows)} отметок  [{time.time() - t0:.0f} с]")
        for gname, cond in groups:
            cells = []
            for sname in systems:
                r = [x for x in R[sname] if cond(x)]
                if not r: cells.append("—"); continue
                d2 = np.array([x[1] for x in r]); out = 100*(1 - np.mean([x[2] for x in r]))
                cells.append(f"{out:5.2f} / {np.mean(np.minimum(d2, 1e4)):6.1f} / {100*np.mean(d2 > 9.21):5.1f} ({len(r)})")
            L.append(f"  {gname:<16}" + "".join(f"{c:>30}" for c in cells))
    txt = "\n".join(L); print("\n" + txt)
    path = os.path.join(res_dir(), "gate_check.txt")
    with open(path, "w", encoding="utf-8") as f: f.write(txt + "\n")
    print(f"[OK] → {path}")


# ══════════════════════════════════════════════════════════════════
#  Калибровка ковариации прогноза S нейросетевого фильтра (для трекера)
# ══════════════════════════════════════════════════════════════════
def calib_fit(n=None):
    """κ по корзинам T (C.CALIB_T_EDGES) отдельно для обзоров без пропуска перед ними и после пропуска:
       κ = max(1, квантиль C.CALIB_Q от d² / квантиль χ²₂ того же уровня) на synth/val, фильтр без калибровки.
       Сохраняет ckpt/<профиль>/s_calib.json — его подхватывает NF.tracker_filter при C.CALIB."""
    filt = NF.tracker_filter(calib=False); scns = D.load_scenes("synth", "val", n); rows = []; t0 = time.time()
    with torch.no_grad():
        for scn in scns: rows += _gate_rows(filt, scn)
    R = np.array([(r[0], r[1], r[3] > 0) for r in rows], float)
    chi = -2*np.log(1 - C.CALIB_Q); E_ = C.CALIB_T_EDGES; k_vis, k_gap = [], []
    print(f"Калибровка S: {len(scns)} сцен synth/val, {len(R)} отметок  [{time.time() - t0:.0f} с]; "
          f"κ = квантиль {C.CALIB_Q:g} от d² / {chi:.2f}")
    print(f"  {'T, с':<10}{'κ без пропуска':>18}{'κ после пропуска':>20}{'отметок':>16}")
    for lo, hi in zip(E_[:-1], E_[1:]):
        b = (R[:, 0] >= lo) & (R[:, 0] < hi); kk = []
        for g in (False, True):
            m = b & (R[:, 2] == g); mm = m if m.sum() >= C.CALIB_MIN else b
            kk.append(max(1.0, float(np.quantile(R[mm, 1], C.CALIB_Q))/chi) if mm.sum() else 1.0)
        k_vis.append(kk[0]); k_gap.append(kk[1])
        print(f"  {f'{lo:g}–{min(hi, C.T_RANGE[1]):g}':<10}{kk[0]:>18.2f}{kk[1]:>20.2f}"
              f"{f'{int((b & (R[:, 2] == 0)).sum())} / {int((b & (R[:, 2] == 1)).sum())}':>16}")
    have = [i for i, (lo, hi) in enumerate(zip(E_[:-1], E_[1:])) if ((R[:, 0] >= lo) & (R[:, 0] < hi)).any()]
    for i in range(len(k_vis)):                            # пустая корзина — κ ближайшей заполненной
        if have and i not in have:
            j = min(have, key=lambda h: abs(h - i)); k_vis[i], k_gap[i] = k_vis[j], k_gap[j]
            print(f"  [!] корзина {E_[i]:g}–{E_[i + 1]:g} с пуста — κ взят из корзины {E_[j]:g}–{E_[j + 1]:g} с")
    cal = {"T_edges": list(E_), "k_vis": k_vis, "k_gap": k_gap, "q": C.CALIB_Q, "profile": C.PROFILE,
           "filter": C.ckpt("filter"), "n_marks": len(R)}
    with open(NF.calib_path(), "w") as f: json.dump(cal, f, indent=1)
    print(f"[OK] → {NF.calib_path()}")
    return cal


# ══════════════════════════════════════════════════════════════════
#  Оценка фильтров: распределения, согласованность ковариаций, смещение на манёвре
# ══════════════════════════════════════════════════════════════════
FE_KINDS = (("CV", 0, 0.0, 0.0), ("CT", 0, 1.0, 0.0), ("CA", 0, 0.0, 1.0),
            ("CV→CT→CV", 3, 0.45, 0.45), ("CV→CA→CV", 4, 0.45, 0.45))
CHI2_99 = 9.21                                  # квантиль 0,99 χ² с 2 степенями свободы
SINCE_BINS = ((1, 1), (2, 2), (3, 3), (4, 5), (6, 10), (11, 10**6))   # обзоров с начала манёвра


def kf_q_kind():
    """q ФК «вид движения известен»: для каждого вида FE_KINDS — своя сетка, модель CV для CV, CA для остальных."""
    path = os.path.join(os.path.dirname(C.ckpt("assoc")), "kf_q_kind.json")
    if os.path.exists(path):
        with open(path) as f: return json.load(f)
    out = {}
    for i, (nm, kd, ct, ca) in enumerate(FE_KINDS):
        mdl = "cv" if nm == "CV" else "ca"
        q, e = CL.tune_q(D.make_mixed(C.N_KFQ, ct_frac=ct, ca_frac=ca, kinds=kd, seed=C.SEED_KFQ + 10 + i), mdl)
        out[nm] = [q, mdl]; print(f"  q ФК-{mdl.upper()} для {nm}: {q:.3g} (СКО {e:.1f} м)")
    with open(path, "w") as f: json.dump(out, f)
    return out


def _seqs_synth(nm, kd, ct, ca, n, seed, gap):
    """Траектории генератора → последовательности: z (NaN — пропуск), T, esc, истина [L,4], манёвр [L]."""
    ds = NF.make_data(n, {kd: 1.0}, ct, ca, seed, gap=gap); X = ds.ds; out = []
    for i in range(len(X)):
        L = int(X.lengths[i]); z = X.Z[i, :L].numpy().astype(float).copy(); z[X.OBS[i, :L].numpy() < 0.5] = np.nan
        out.append(dict(z=z, T=float(X.DT[i, 1]), esc=X.EPS[i].numpy().astype(float), truth=X.STATE[i, :L].numpy().astype(float),
                        man=ds.man[i, :L].numpy() > 0.5, acc=X.AC[i, :L].numpy().astype(float)))
    return out


def _seqs_real(name, n_scn, split="test"):
    """Цели реальных сцен (≥ C.MIN_DET отметок): фильтр ведётся по истинным отметкам; манёвр — по истине (|Δv|/T > 1 м/с²)."""
    out = []
    for scn in D.load_scenes(name, split, n_scn):
        for t, d in TR.dets(scn).items():
            if len(d) < C.MIN_DET: continue
            k0, k1 = d[0][0], d[-1][0]; L = k1 - k0 + 1; z = np.full((L, 2), np.nan)
            for k, j in d: z[k - k0] = scn["scans"][k][0][j]
            s0, s = scn["targets"][t]; tr = np.full((L, 4), np.nan)
            for k in range(k0, k1 + 1):
                if s0 <= k < s0 + len(s): tr[k - k0] = s[k - s0, :4]
            dv = np.r_[np.nan, np.linalg.norm(np.diff(tr[:, 2:4], axis=0), axis=1)]/scn["T"]
            out.append(dict(z=z, T=scn["T"], esc=np.array([scn["sigma"]]*2, float), truth=tr, man=np.nan_to_num(dv) > 1.0))
    return out


@torch.no_grad()
def _run_filter(filt, seqs, batch=512):
    """Фильтр по последовательностям (интерфейс трекера). Для каждой — словарь массивов по обзорам:
       e, ev [L,2] — ошибка положения и скорости; nees; nis (NaN без отметки); w [L,2] — невязка, приведённая к
       единичной ковариации (S = LLᵀ → L⁻¹ν); mu; gap — номер обзора в пропуске (0 — отметка есть); sat — |h|>0.99."""
    dev = filt.dev; res = []
    for b0 in range(0, len(seqs), batch):
        sb = seqs[b0:b0 + batch]; B = len(sb); L = max(len(q["z"]) for q in sb)
        Z = np.full((B, L, 2), np.nan)
        for i, q in enumerate(sb): Z[i, :len(q["z"])] = q["z"]
        Zt = torch.tensor(Z, dtype=torch.float32, device=dev); M = (~torch.isnan(Zt[..., 0])).float()
        T = torch.tensor([q["T"] for q in sb], dtype=torch.float32, device=dev)
        esc = torch.tensor(np.array([q["esc"] for q in sb]), dtype=torch.float32, device=dev)
        st = filt.start(torch.nan_to_num(Zt[:, 0]), esc, T)
        S_, P_, nu_, Sp_, mu_, sat_, om_, ac_ = [], [], [], [], [], [], [], []
        def rec(st, zp=None, Sp=None, k=0):
            if hasattr(filt, "M") and "hm" in st:
                o, a = filt.M._man_params(st["hm"])[:2]; om_.append(o.cpu().numpy()); ac_.append(a.cpu().numpy())
            else:
                om_.append(np.full(B, np.nan)); ac_.append(np.full(B, np.nan))
            s, P = filt.out(st); S_.append(s[:, :4].cpu().numpy()); P_.append(P[:, :2, :2].cpu().numpy())
            nu_.append((Zt[:, k] - zp).cpu().numpy() if zp is not None else np.full((B, 2), np.nan))
            Sp_.append(Sp.cpu().numpy() if Sp is not None else np.tile(np.eye(2), (B, 1, 1)))
            mu_.append(st["mu"][:, 1].cpu().numpy() if "mu" in st else np.zeros(B))
            sat_.append(((st["hc"].abs() > 0.99).float().mean(1)).cpu().numpy() if "hc" in st else np.full(B, np.nan))
        rec(st)
        for k in range(1, L):
            pr = filt.prior(st, T); st = filt.step(st, Zt[:, k], T, M[:, k]); rec(st, pr["z"], pr["S"], k)
        S_, P_, nu_, Sp_ = np.stack(S_, 1), np.stack(P_, 1), np.stack(nu_, 1), np.stack(Sp_, 1)
        mu_, sat_, om_, ac_ = np.stack(mu_, 1), np.stack(sat_, 1), np.stack(om_, 1), np.stack(ac_, 1)
        for i, q in enumerate(sb):
            n = len(q["z"]); tr = q["truth"]; e = S_[i, :n, :2] - tr[:, :2]; ev = S_[i, :n, 2:4] - tr[:, 2:4]
            P = P_[i, :n] + 1e-9*np.eye(2); nees = np.einsum("ki,kij,kj->k", e, np.linalg.inv(P), e)
            Sp = Sp_[i, :n] + 1e-9*np.eye(2); nu = nu_[i, :n]
            obs = np.isfinite(q["z"][:, 0]); obs0 = obs.copy(); obs0[0] = False
            nis = np.where(obs0, np.einsum("ki,kij,kj->k", np.nan_to_num(nu), np.linalg.inv(Sp), np.nan_to_num(nu)), np.nan)
            Lc = np.linalg.cholesky(Sp); w = np.where(obs0[:, None], np.linalg.solve(Lc, np.nan_to_num(nu)[..., None])[..., 0], np.nan)
            gap = np.zeros(n, int)
            for k in range(1, n): gap[k] = 0 if obs[k] else gap[k - 1] + 1
            res.append(dict(e=e, ev=ev, nees=nees, nis=nis, w=w, mu=mu_[i, :n], gap=gap, obs=obs, sat=sat_[i, :n],
                            om=om_[i, :n], ac=ac_[i, :n]))
    return res


def _traj_rows(seqs, out):
    """Строки «точка траектории» (только k ≥ C.SKIP и где есть истина положения)."""
    rows = []
    for tid, (q, r) in enumerate(zip(seqs, out)):
        tr = q["truth"]; n = len(tr); sig = float(np.mean(q["esc"]))
        v = tr[:, 2:4]; sp = np.linalg.norm(v, axis=1); u = v/np.maximum(sp, 1e-6)[:, None]; nrm = np.c_[-u[:, 1], u[:, 0]]
        dv = np.r_[np.full((1, 2), np.nan), np.diff(v, axis=0)]
        s_al = np.sign(np.einsum("ki,ki->k", dv, u)); s_ac = np.sign(np.einsum("ki,ki->k", dv, nrm))   # куда манёвр
        a_t = np.einsum("ki,ki->k", dv, u)/q["T"]                                      # истинное продольное ускорение
        v0 = np.r_[np.full((1, 2), np.nan), v[:-1]]
        om_t = (v0[:, 0]*v[:, 1] - v0[:, 1]*v[:, 0])/np.maximum(np.einsum("ki,ki->k", v0, v), 1e-6)/q["T"]   # истинная ω
        since = np.zeros(n, int)
        for k in range(n): since[k] = (since[k - 1] + 1 if k else 1) if q["man"][k] else 0
        for k in range(C.SKIP, n):
            if not np.all(np.isfinite(tr[k, :2])): continue
            e = r["e"][k]
            rows.append((tid, q["T"], sig, r["obs"][k], r["gap"][k], bool(q["man"][k]), since[k],
                         float(e @ e), float(r["ev"][k] @ r["ev"][k]) if np.all(np.isfinite(r["ev"][k])) else np.nan,
                         r["nees"][k], r["nis"][k], float(e @ u[k])*s_al[k], float(e @ nrm[k])*s_ac[k],
                         r["mu"][k], r["sat"][k], r["ac"][k], a_t[k], r["om"][k], om_t[k]))
    cols = ("tid", "T", "sig", "obs", "gap", "man", "since", "e2", "ev2", "nees", "nis", "e_al", "e_ac", "mu", "sat",
            "ac", "a_t", "om", "om_t")
    A = np.array(rows, float) if rows else np.zeros((0, len(cols)))
    return {c: A[:, i] for i, c in enumerate(cols)}


def _rho1(out):
    """Корреляция соседних нормированных невязок по траектории (обе оси), для белой невязки ≈ 0."""
    r = []
    for o in out:
        w = o["w"]; ok = np.isfinite(w[:-1, 0]) & np.isfinite(w[1:, 0])
        if ok.sum() >= 5: r.append(float(np.mean([np.corrcoef(w[:-1][ok, a], w[1:][ok, a])[0, 1] for a in (0, 1)])))
        else: r.append(np.nan)
    return np.array(r)


def _boot(tid, num, den, B, rng, post=None):
    """Значение и 95 % ДИ отношения сумм num/den с бутстрепом по траекториям."""
    ids, inv = np.unique(tid, return_inverse=True); n = len(ids)
    sn = np.bincount(inv, num, n); sd = np.bincount(inv, den, n)
    f = (lambda a, b: a/b) if post is None else (lambda a, b: post(a/b))
    v = f(sn.sum(), sd.sum()) if sd.sum() else np.nan
    I = rng.integers(0, n, (B, n)); bs = f(sn[I].sum(1), np.maximum(sd[I].sum(1), 1e-12))
    return v, *_ci(bs)


def _cell(v, lo, hi, d=1): return f"{_fmt(v, d)} [{_fmt(lo, d)}; {_fmt(hi, d)}]"


def filter_eval(n=1000, n_scn=200, B=1000, seed=0, real=("trajair", "eglc")):
    """Оценка фильтров на одних и тех же траекториях: НФ (без калибровки S), ФК-CV (q на смеси видов),
       ФК «вид известен» (только синтетика). Синтетика — FE_KINDS по n траекторий, без пропусков и с пропусками;
       реальные цели — n_scn тестовых сцен каждого набора (фильтр ведётся по истинным отметкам).
       Главное (1–3): точность и её распределение по траекториям, попарно с ФК; согласованность P и S (NEES, NIS);
       смещение на манёвре. Ниже — для поиска причин. Пишет results/<профиль>/filter_eval.txt."""
    from scipy.stats import wilcoxon
    rng = np.random.default_rng(seed); qk = kf_q_kind()
    filts = {"НФ": NF.tracker_filter(calib=False)}
    if os.path.exists(C.ckpt("filter2")): filts["НФ2"] = NF2.tracker_filter()
    if os.path.exists(C.ckpt("filter2", "ft")): filts["НФ2д"] = NF2.tracker_filter(C.ckpt("filter2", "ft"))
    if os.path.exists(C.ckpt("filter2", "rft")): filts["НФ2р"] = NF2.tracker_filter(C.ckpt("filter2", "rft"))
    if os.path.exists(C.ckpt("filter2")): filts["НФ2−Δf"] = NF2.tracker_filter(no_df=True)
    filts["ФК-CV"] = CL.KFTrack(kf_q(), "cv")
    L = [C.summary(), f"фильтр: {C.ckpt('filter')}; траекторий на вид {n}; реальные сцены {n_scn}; бутстреп по траекториям {B}"]
    J = {}                                         # числа для plots.py → filter_eval.json
    tasks = [(nm, lambda nm=nm, kd=kd, ct=ct, ca=ca, g=g, i=i: _seqs_synth(nm, kd, ct, ca, n, 5000 + 10*i + g, float(g)), g)
             for i, (nm, kd, ct, ca) in enumerate(FE_KINDS) for g in (0, 1)]
    tasks += [(nm, lambda nm=nm: _seqs_real(nm, n_scn), 1) for nm in real]
    for nm, make, g in tasks:
        try: seqs = make()
        except FileNotFoundError as e: print(f"  [!] {nm}: {e}"); continue
        F = dict(filts)
        if nm in qk: F["ФК по виду"] = CL.KFTrack(qk[nm][0], qk[nm][1])
        t0 = time.time(); outs = {f: _run_filter(F[f], seqs) for f in F}; R = {f: _traj_rows(seqs, outs[f]) for f in F}
        print(f"  {nm} ({'с пропусками' if g else 'без пропусков'}): {len(seqs)} траекторий  [{time.time() - t0:.0f} с]")
        L += [f"\n══ {nm}, {'с пропусками' if g else 'без пропусков'}: {len(seqs)} траекторий ══"]
        names = list(F); r0 = R[names[0]]; vis = r0["obs"] > 0.5; tid = r0["tid"]
        J[f"{nm}|{g}"] = _fe_json(R, r0, names, vis, tid, B, rng)
        L.append(f"  {'':<34}" + "".join(f"{f:>28}" for f in names))
        row = lambda title, cells: L.append(f"  {title:<34}" + "".join(f"{c:>28}" for c in cells))

        # 1) точность
        L.append("1) Точность")
        row("СКО положения, м (обзоры с отм.)", [_cell(*_boot(tid[vis], R[f]["e2"][vis], np.ones(vis.sum()), B, rng, np.sqrt)) for f in names])
        okv = vis & np.isfinite(r0["ev2"])
        row("СКО скорости, м/с", [_cell(*_boot(tid[okv], np.nan_to_num(R[f]["ev2"][okv]), np.ones(okv.sum()), B, rng, np.sqrt)) for f in names])
        if g:
            for j in (1, 2, 3):
                m = r0["gap"] == j
                if m.any(): row(f"СКО положения на {j}-м обзоре пропуска", [_cell(*_boot(tid[m], R[f]["e2"][m], np.ones(m.sum()), B, rng, np.sqrt), 0) for f in names])
        per = {}
        for f in names:
            ids, inv = np.unique(tid[vis], return_inverse=True)
            per[f] = np.sqrt(np.bincount(inv, R[f]["e2"][vis])/np.bincount(inv))/np.bincount(inv, r0["sig"][vis])*np.bincount(inv)
        row("СКО/σ по траекториям: медиана [Q1; Q3]", [f"{np.median(per[f]):.2f} [{np.percentile(per[f], 25):.2f}; {np.percentile(per[f], 75):.2f}]" for f in names])
        nnf = [f for f in names if f.startswith("НФ")]
        pairs = ([("НФ2", "НФ")] if "НФ2" in names else []) + ([("НФ2д", "НФ2")] if "НФ2д" in names else []) \
                + ([("НФ2р", "НФ2")] if "НФ2р" in names and "НФ2" in names else []) \
                + ([("НФ2−Δf", "НФ2")] if "НФ2−Δf" in names and "НФ2" in names else []) \
                + [(a, b) for a in nnf for b in names if not b.startswith("НФ")]
        for a, b_ in pairs:
            d = per[a] - per[b_]; I = rng.integers(0, len(d), (B, len(d))); lo, hi = _ci(d[I].mean(1))
            pv = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
            L.append(f"    {a} − {b_}: СКО/σ, медиана разности {np.median(d):+.3f}, средняя {d.mean():+.3f} [{lo:+.3f}; {hi:+.3f}], "
                     f"p = {pv:.2g}; {a} лучше / хуже: {100*(d < 0).mean():.0f} / {100*(d > 0).mean():.0f} % траекторий")

        # 2) согласованность
        L.append("2) Согласованность ковариаций: среднее [95 % ДИ] (норма 2) / доля > 9,21, % (норма 1)")
        for title, key, base in (("NEES (оценка, P)", "nees", vis), ("NIS (прогноз, S)", "nis", vis & np.isfinite(r0["nis"]))):
            for lab, m in [("все", base)] + [(f"T {lo:g}–{min(hi, C.T_RANGE[1]):g}", base & (r0["T"] >= lo) & (r0["T"] < hi)) for lo, hi in C.EVAL_T_BINS] \
                          + [("манёвр", base & (r0["man"] > 0.5))]:
                if not m.any(): continue
                row(f"{title}, {lab}", [f"{_cell(*_boot(tid[m], np.minimum(R[f][key][m], 1e4), np.ones(m.sum()), B, rng))} / "
                                        f"{100*np.mean(R[f][key][m] > CHI2_99):.1f}" for f in names])
        if g:
            for j in (1, 2, 3):
                m = r0["gap"] == j
                if m.any(): row(f"NEES на {j}-м обзоре пропуска", [f"{_cell(*_boot(tid[m], np.minimum(R[f]['nees'][m], 1e4), np.ones(m.sum()), B, rng))} / "
                                                                    f"{100*np.mean(R[f]['nees'][m] > CHI2_99):.1f}" for f in names])

        # 3) смещение на манёвре
        if (r0["man"] > 0.5).any():
            L.append("3) Смещение на манёвре, м: вдоль ускорения / поперёк, к центру поворота; среднее (минус — оценка отстаёт от манёвра, норма 0)")
            for lo, hi in SINCE_BINS:
                m = vis & (r0["since"] >= lo) & (r0["since"] <= hi) & np.isfinite(r0["e_al"])
                if m.sum() < 20: continue
                row(f"обзоров с начала манёвра {lo}{'' if lo == hi else ('+' if hi > 1000 else f'–{hi}')}",
                    [f"{_fmt(_boot(tid[m], R[f]['e_al'][m], np.ones(m.sum()), B, rng)[0], 0)} / {_fmt(_boot(tid[m], R[f]['e_ac'][m], np.ones(m.sum()), B, rng)[0], 0)}" for f in names])

        # для поиска причин
        L.append("Для поиска причин")
        rho = {f: _rho1(outs[f]) for f in names}
        row("белизна: ρ(1) невязки, среднее (норма 0)", [f"{np.nanmean(rho[f]):+.3f}" for f in names])
        row("доля ошибок > 3σ измерения, %", [f"{100*np.mean(np.sqrt(R[f]['e2'][vis]) > 3*np.sqrt(2)*r0['sig'][vis]):.2f}" for f in names])
        row("максимум ошибки положения, м", [f"{np.sqrt(np.nanmax(R[f]['e2'][vis])):.0f}" for f in names])
        mu = R["НФ"]["mu"]
        if (r0["man"] > 0.5).any():
            fa = vis & (r0["man"] < 0.5)
            dl = []
            for t in np.unique(tid):
                mt = tid == t; on = np.where(mt & (r0["since"] == 1))[0]
                for i0 in on:
                    j = np.where((tid == t) & (np.arange(len(tid)) >= i0) & (mu > 0.5))[0]
                    if len(j) and r0["since"][j[0]] > 0: dl.append(r0["since"][j[0]] - 1)
            dl = np.array(dl)
            L.append(f"    НФ: μ > 0,5 без манёвра {100*np.mean(mu[fa] > 0.5):.1f} % обзоров; задержка обнаружения манёвра, обзоров: "
                     + (f"медиана {np.median(dl):.0f} [{np.percentile(dl, 25):.0f}; {np.percentile(dl, 75):.0f}], "
                        f"не обнаружен за время манёвра {100*(1 - len(dl)/max(len(np.where(r0['since'] == 1)[0]), 1)):.0f} %" if len(dl) else "—"))
        for f in [f for f in names if f.startswith("НФ")]:
            r = R[f]; cells = []
            for est, tru, thr, lab in (("ac", "a_t", 1.0, "â/a"), ("om", "om_t", 0.01, "ω̂/ω")):
                m = vis & (r0["man"] > 0.5) & np.isfinite(r[tru]) & (np.abs(r[tru]) > thr) & np.isfinite(r[est])
                if m.sum() >= 20:
                    sg = np.sign(r[tru][m]); cells.append(f"{lab} = {np.mean(r[est][m]*sg)/np.mean(np.abs(r[tru][m])):.2f}")
            if cells: L.append(f"    {f}: оценка манёвра относительно истины на манёвре (1 — без недооценки): " + ", ".join(cells))
        for f in [f for f in names if f.startswith("НФ")]:
            sat = R[f]["sat"][vis]
            if np.isfinite(sat).any(): L.append(f"    {f}: насыщение |h| > 0,99 в CV-сети {100*np.nanmean(sat):.1f} %")
    txt = "\n".join(L); print("\n" + txt)
    path = os.path.join(res_dir(), "filter_eval.txt")
    with open(path, "w", encoding="utf-8") as f: f.write(txt + "\n")
    with open(os.path.join(res_dir(), "filter_eval.json"), "w", encoding="utf-8") as f: json.dump(J, f, ensure_ascii=False)
    print(f"[OK] → {path} (+ filter_eval.json для plots.py)")


def _fe_json(R, r0, names, vis, tid, B, rng):
    """Числа filter_eval для рисунков: СКО положения и скорости [значение, нижн., верхн. 95 % ДИ]; NIS и NEES по
       корзинам T; смещение вдоль / поперёк по обзорам с начала манёвра."""
    tr = lambda v: [float(x) for x in v]
    out = {"filters": names, "rmse": {}, "vrmse": {}, "nis_T": {}, "nees_T": {}, "lag": {},
           "T_bins": [f"{lo:g}–{min(hi, C.T_RANGE[1]):g}" for lo, hi in C.EVAL_T_BINS]}
    okv = vis & np.isfinite(r0["ev2"]); nis_ok = vis & np.isfinite(r0["nis"])
    for f in names:
        out["rmse"][f] = tr(_boot(tid[vis], R[f]["e2"][vis], np.ones(vis.sum()), B, rng, np.sqrt))
        out["vrmse"][f] = tr(_boot(tid[okv], np.nan_to_num(R[f]["ev2"][okv]), np.ones(okv.sum()), B, rng, np.sqrt))
        for key, base, dst in (("nis", nis_ok, "nis_T"), ("nees", vis, "nees_T")):
            cells = []
            for lo, hi in C.EVAL_T_BINS:
                m = base & (r0["T"] >= lo) & (r0["T"] < hi)
                cells.append(tr(_boot(tid[m], np.minimum(R[f][key][m], 1e4), np.ones(m.sum()), B, rng)) if m.any() else [np.nan]*3)
            out[dst][f] = cells
        if (r0["man"] > 0.5).any():
            lab, al, ac = [], [], []
            for lo, hi in SINCE_BINS:
                m = vis & (r0["since"] >= lo) & (r0["since"] <= hi) & np.isfinite(r0["e_al"])
                if m.sum() < 20: continue
                lab.append(f"{lo}" if lo == hi else (f"{lo}+" if hi > 1000 else f"{lo}–{hi}"))
                al.append(float(np.mean(R[f]["e_al"][m]))); ac.append(float(np.mean(R[f]["e_ac"][m])))
            out["lag"][f] = {"bins": lab, "al": al, "ac": ac}
    return json.loads(json.dumps(out).replace("NaN", "null"))


# ══════════════════════════════════════════════════════════════════
#  Диагностика ускорения НФ2: чем фильтр объясняет манёвр — средним (m_a, â) или дисперсией (σ∥, σ_â)
# ══════════════════════════════════════════════════════════════════
SAT = 0.95                                      # порог насыщения выхода tanh / sigmoid


@torch.no_grad()
def _run_acc(filt, seqs, batch=512):
    """НФ2 по последовательностям; на каждом обзоре k ≥ 1 — параметры прогноза на k (по состоянию после k−1), как их
       использует Track.prior: μ̄ манёвра; ускорение CV-ветви m (мировые оси) и её σ∥, σ⊥; â ветви манёвра (вдоль её
       скорости, мировые оси) и σ_â; |tanh|, sigmoid выходов — для насыщения. Обзор k = 0 — NaN."""
    M = filt.M; dev = filt.dev; A, AM = C.A_SIG_MAX, C.ACCEL_MAX; res = []
    for b0 in range(0, len(seqs), batch):
        sb = seqs[b0:b0 + batch]; B = len(sb); L = max(len(q["z"]) for q in sb)
        Z = np.full((B, L, 2), np.nan)
        for i, q in enumerate(sb): Z[i, :len(q["z"])] = q["z"]
        Zt = torch.tensor(Z, dtype=torch.float32, device=dev); Mk = (~torch.isnan(Zt[..., 0])).float()
        T = torch.tensor([q["T"] for q in sb], dtype=torch.float32, device=dev)
        esc = torch.tensor(np.array([q["esc"] for q in sb]), dtype=torch.float32, device=dev)
        st = filt.start(torch.nan_to_num(Zt[:, 0]), esc, T)
        keys = ("cM", "m", "ac", "sig", "sa", "tF", "tA", "sQ", "sQa")
        rec = {k: [np.full((B, 2) if k in ("m", "ac", "sig", "tF", "sQ") else B, np.nan)] for k in keys}
        for k in range(1, L):
            cbar, w = M._mix(st["mu"], None)
            s_c, s_m, _, _ = M._apply_mix(w, st["s_c"], st["s_m"], st["P_c"], st["P_m"])
            U = NF2.frame(s_c[:, 2:4]); pF = M.head_F(st["hc"]); pQ = M.head_Q(st["hc"])
            m_w = torch.einsum("bij,bj->bi", U, A*torch.tanh(pF))
            pa = M.m_ac(st["hm"])[:, 0]; pqa = M.m_qa(st["hm"])[:, 0]
            ac_w = (AM*torch.tanh(pa)).unsqueeze(-1)*NF2.unit(s_m[:, 2:4])
            for key, x in (("cM", cbar[:, 1]), ("m", m_w), ("ac", ac_w), ("sig", A*torch.sigmoid(pQ)),
                           ("sa", AM*torch.sigmoid(pqa)), ("tF", torch.tanh(pF).abs()), ("tA", torch.tanh(pa).abs()),
                           ("sQ", torch.sigmoid(pQ)), ("sQa", torch.sigmoid(pqa))):
                rec[key].append(x.cpu().numpy())
            st = filt.step(st, Zt[:, k], T, Mk[:, k])
        rec = {k: np.stack(v, 1) for k, v in rec.items()}
        for i, q in enumerate(sb):
            n = len(q["z"]); res.append({k: v[i, :n] for k, v in rec.items()})
    return res


def _acc_rows(seqs, out, real):
    """Строки «обзор»: истинное продольное ускорение a∥ на интервале k−1 → k (синтетика — из генератора; реальные —
       Δv/T по скорости ADS-B), проекции на истинное направление движения, μ̄, σ, насыщение."""
    rows = []
    for tid, (q, r) in enumerate(zip(seqs, out)):
        tr = q["truth"]; n = len(tr); v = tr[:, 2:4]; sp = np.linalg.norm(v, axis=1)
        u = v/np.maximum(sp, 1e-6)[:, None]
        if real: av = np.r_[np.full((1, 2), np.nan), np.diff(v, axis=0)/q["T"]]
        else: av = q["acc"]
        a = np.einsum("ki,ki->k", av, u); m = np.einsum("ki,ki->k", r["m"], u); ac = np.einsum("ki,ki->k", r["ac"], u)
        obs = np.isfinite(q["z"][:, 0]); since = np.zeros(n, int)
        for k in range(n): since[k] = (since[k - 1] + 1 if k else 1) if q["man"][k] else 0
        for k in range(max(C.SKIP, 1), n):
            if not (np.isfinite(a[k]) and np.isfinite(m[k])): continue
            rows.append((tid, k, q["T"], obs[k], q["man"][k], since[k], a[k], m[k], ac[k], r["cM"][k], r["sig"][k, 0],
                         r["sig"][k, 1], r["sa"][k], r["tF"][k].max(), r["tA"][k], r["sQ"][k, 0], r["sQa"][k]))
    cols = ("tid", "k", "T", "obs", "man", "since", "a", "m", "ac", "cM", "sP", "sN", "sa", "tF", "tA", "sQ", "sQa")
    X = np.array(rows, float) if rows else np.zeros((0, len(cols)))
    d = {c: X[:, i] for i, c in enumerate(cols)}
    d["ae"] = (1 - d["cM"])*d["m"] + d["cM"]*d["ac"]                       # ускорение, которое реально идёт в прогноз
    d["se"] = np.sqrt((1 - d["cM"])*d["sP"]**2 + d["cM"]*d["sa"]**2)       # σ ускорения вдоль курса в смеси
    return d


def _lag_rows(seqs, out, lags=(-2, -1, 0, 1, 2, 3)):
    """Для реальных: a_eff на обзоре k против истины на k − j (j > 0 — истина раньше: фильтр запаздывает)."""
    res = {j: [[], []] for j in lags}
    for q, r in zip(seqs, out):
        tr = q["truth"]; v = tr[:, 2:4]; u = v/np.maximum(np.linalg.norm(v, axis=1), 1e-6)[:, None]
        a = np.einsum("ki,ki->k", np.r_[np.full((1, 2), np.nan), np.diff(v, axis=0)/q["T"]], u)
        ae = (1 - r["cM"])*np.einsum("ki,ki->k", r["m"], u) + r["cM"]*np.einsum("ki,ki->k", r["ac"], u)
        n = len(a)
        for j in lags:
            for k in range(max(C.SKIP, 1), n):
                kk = k - j
                if 1 <= kk < n and np.isfinite(a[kk]) and abs(a[kk]) > 1 and np.isfinite(ae[k]):
                    res[j][0].append(ae[k]*np.sign(a[kk])); res[j][1].append(abs(a[kk]))
    return {j: (np.sum(x)/max(np.sum(y), 1e-9), len(x)) for j, (x, y) in res.items()}


def filter_diag_acc(n=1000, n_scn=200, B=1000, seed=0, real=("trajair", "eglc"), paths=None):
    """Почему НФ2 недооценивает ускорение (â/a ≈ 0,3) и почему на реальных â/a < 0.
       На каждом обзоре — то, что входит в прогноз: μ̄ манёвра, ускорение CV-ветви m∥, ветви манёвра â∥, их смесь
       a_eff = (1 − μ̄)·m∥ + μ̄·â∥ и σ ускорения вдоль курса в смеси σ_eff. Гипотезы:
         H1 «дисперсия вместо среднего»: на манёвре a_eff/a ≪ 1, а σ_eff²/(a − a_eff)² ≈ 1 и σ∥ растёт на манёвре;
         H2 насыщение: доля |tanh| > 0,95 у m_a или â, sigmoid > 0,95 у σ — заметна;
         H3 (реальные) a∥ > 1 м/с² — короткие импульсы, â/a < 0 — смещение â на прямых и запаздывание (лаг > 0).
       paths — {имя: чекпоинт}; по умолчанию НФ2 и НФ2д. Пишет results/<профиль>/filter_diag_acc.txt."""
    rng = np.random.default_rng(seed)
    paths = paths or {"НФ2": C.ckpt("filter2"), "НФ2д": C.ckpt("filter2", "ft")}
    filts = {f: NF2.tracker_filter(p) for f, p in paths.items() if os.path.exists(p)}
    if not filts: raise FileNotFoundError(f"нет чекпоинтов: {list(paths.values())}")
    names = list(filts); w = 24
    L = [C.summary(), "диагностика ускорения: " + ", ".join(f"{f} — {paths[f]}" for f in names),
         f"синтетика без пропусков, {n} траекторий на вид; реальные — {n_scn} тестовых сцен; бутстреп по траекториям {B}",
         "a_eff = (1 − μ̄)·m∥ + μ̄·â∥ — продольное ускорение в прогнозе; σ_eff — его σ в смеси; отношения со знаком истины,",
         "1 — без недооценки. «покрытие» = Σσ_eff² / Σ(a − a_eff)²: ≈ 1 — недостающее ускорение списано на шум процесса."]
    sets = [("CA", _seqs_synth("CA", 0, 0.0, 1.0, n, seed + 701, 0.0), False),
            ("CV→CA→CV", _seqs_synth("CV→CA→CV", 4, 0.45, 0.45, n, seed + 702, 0.0), False)]
    for nm in real: sets.append((nm, _seqs_real(nm, n_scn), True))
    hdr = lambda t: L.append(f"  {t:40s}" + "".join(f"{f:>{w}s}" for f in names))
    for nm, seqs, is_real in sets:
        t0 = time.time(); O = {f: _run_acc(filts[f], seqs) for f in names}; R = {f: _acc_rows(seqs, O[f], is_real) for f in names}
        print(f"  {nm}: {len(seqs)} траекторий  [{time.time() - t0:.0f} с]")
        r0 = R[names[0]]; vis = r0["obs"] > 0.5
        man = vis & (r0["man"] > 0.5) & (np.abs(r0["a"]) > 1.0); stra = vis & (r0["man"] < 0.5)
        L.append(f"\n══ {nm}: {len(seqs)} траекторий; обзоров с |a∥| > 1 м/с² на манёвре {man.sum()} "
                 f"({100*man.sum()/max(vis.sum(), 1):.1f} % обзоров с отметкой) ══")
        if man.sum() < 20: L.append("  мало обзоров с ускорением"); continue
        L.append("  1. Манёвр (|a∥| > 1 м/с²), всё время манёвра")
        hdr("")
        sg = np.sign(r0["a"][man]); den = np.abs(r0["a"][man])
        for key, lab in (("m", "m∥/a — CV-ветвь"), ("ac", "â∥/a — ветвь манёвра"), ("ae", "a_eff/a — в прогнозе")):
            cells = []
            for f in names:
                v, lo, hi = _boot(R[f]["tid"][man], R[f][key][man]*sg, den, B, rng); cells.append(_cell(v, lo, hi, 2))
            L.append(f"  {lab:40s}" + "".join(f"{c:>{w}s}" for c in cells))
        for lab, fn in (("μ̄ манёвра", lambda r, m: np.mean(r["cM"][m])),
                        ("σ_eff/|a|", lambda r, m: np.mean(r["se"][m])/np.mean(np.abs(r["a"][m]))),
                        ("покрытие Σσ_eff²/Σ(a − a_eff)²", lambda r, m: np.sum(r["se"][m]**2)/np.sum((r["a"][m] - r["ae"][m])**2)),
                        ("σ∥ CV на манёвре / на прямой, раз", lambda r, m: np.mean(r["sP"][m])/np.mean(r["sP"][stra]) if stra.any() else np.nan),
                        ("σ_â на манёвре / на прямой, раз", lambda r, m: np.mean(r["sa"][m])/np.mean(r["sa"][stra]) if stra.any() else np.nan)):
            L.append(f"  {lab:40s}" + "".join(f"{_fmt(fn(R[f], man), 2):>{w}s}" for f in names))
        L.append("  2. По обзорам с начала манёвра: a_eff/a | μ̄ | σ_eff/|a|")
        hdr("")
        for a_, b_ in SINCE_BINS:
            mb = man & (r0["since"] >= a_) & (r0["since"] <= b_)
            if mb.sum() < 20: continue
            sgb = np.sign(r0["a"][mb]); db = np.abs(r0["a"][mb]).sum()
            cells = [f"{np.sum(R[f]['ae'][mb]*sgb)/db:.2f} | {np.mean(R[f]['cM'][mb]):.2f} | "
                     f"{np.mean(R[f]['se'][mb])/np.mean(np.abs(r0['a'][mb])):.2f}" for f in names]
            lab = f"обзоров с начала манёвра {a_}" + (f"–{b_}" if b_ != a_ and b_ < 10**6 else ("+" if b_ >= 10**6 else ""))
            L.append(f"  {lab:40s}" + "".join(f"{c:>{w}s}" for c in cells))
        if stra.sum() >= 20:
            L.append("  3. Прямые участки (без манёвра): смещение и шум")
            hdr("")
            for lab, fn in (("среднее m∥, м/с²", lambda r: np.mean(r["m"][stra])),
                            ("среднее â∥, м/с²", lambda r: np.mean(r["ac"][stra])),
                            ("среднее a_eff, м/с²", lambda r: np.mean(r["ae"][stra])),
                            ("μ̄ манёвра", lambda r: np.mean(r["cM"][stra])),
                            ("σ∥ CV, м/с²", lambda r: np.mean(r["sP"][stra])),
                            ("σ_â, м/с²", lambda r: np.mean(r["sa"][stra]))):
                L.append(f"  {lab:40s}" + "".join(f"{_fmt(fn(R[f]), 2):>{w}s}" for f in names))
        L.append(f"  4. Насыщение, % обзоров с отметкой (манёвр / прямая): |tanh| > {SAT}, sigmoid > {SAT}")
        hdr("")
        for lab, key in (("m_a CV-ветви (tanh)", "tF"), ("â ветви манёвра (tanh)", "tA"),
                         ("σ∥ CV-ветви (sigmoid)", "sQ"), ("σ_â (sigmoid)", "sQa")):
            cells = [f"{100*np.mean(R[f][key][man] > SAT):.1f} / " + (f"{100*np.mean(R[f][key][stra] > SAT):.1f}" if stra.any() else "—")
                     for f in names]
            L.append(f"  {lab:40s}" + "".join(f"{c:>{w}s}" for c in cells))
        if is_real:
            ep = []; tid = r0["tid"]; big = vis & (np.abs(r0["a"]) > 1)
            for t in np.unique(tid[big]):
                kk = np.sort(r0["k"][big & (tid == t)]); run = 1
                for d in np.diff(kk):
                    if d == 1: run += 1
                    else: ep.append(run); run = 1
                ep.append(run)
            ep = np.array(ep)
            L.append(f"  5. Эпизоды |a∥| > 1 м/с²: {len(ep)}; длиной 1 обзор {100*np.mean(ep == 1):.0f} %, 2 — "
                     f"{100*np.mean(ep == 2):.0f} %, ≥ 3 — {100*np.mean(ep >= 3):.0f} %; разгон {100*np.mean(r0['a'][big] > 0):.0f} %")
            L.append("     a_eff на обзоре k против истины на k − j (j > 0 — фильтр запаздывает): отношение (обзоров)")
            for f in names:
                lr = _lag_rows(seqs, O[f])
                L.append(f"     {f}: " + "; ".join(f"j = {j:+d}: {v:+.2f} ({c})" for j, (v, c) in lr.items()))
    txt = "\n".join(L); print("\n" + txt)
    path = os.path.join(res_dir(), "filter_diag_acc.txt")
    with open(path, "w", encoding="utf-8") as f: f.write(txt + "\n")
    print(f"[OK] → {path}")


# ══════════════════════════════════════════════════════════════════
#  q_w(T) НФ2 по максимуму правдоподобия прогноза отметки (калибровка S от периода обзора)
# ══════════════════════════════════════════════════════════════════
@torch.no_grad()
def _pred_nll(filt, seqs, batch=512):
    """Прогноз отметки, как в трекере (Track.prior): по обзорам с отметкой, k ≥ C.SKIP — T, NIS, NLL = ½(NIS + ln|S|) + ln 2π."""
    dev = filt.dev; Ts, nis, nll = [], [], []
    for b0 in range(0, len(seqs), batch):
        sb = seqs[b0:b0 + batch]; B = len(sb); L = max(len(q["z"]) for q in sb)
        Z = np.full((B, L, 2), np.nan)
        for i, q in enumerate(sb): Z[i, :len(q["z"])] = q["z"]
        Zt = torch.tensor(Z, dtype=torch.float32, device=dev); Mk = (~torch.isnan(Zt[..., 0])).float()
        T = torch.tensor([q["T"] for q in sb], dtype=torch.float32, device=dev)
        esc = torch.tensor(np.array([q["esc"] for q in sb]), dtype=torch.float32, device=dev)
        st = filt.start(torch.nan_to_num(Zt[:, 0]), esc, T)
        for k in range(1, L):
            pr = filt.prior(st, T)
            if k >= C.SKIP:
                ok = Mk[:, k] > 0.5; nu = (torch.nan_to_num(Zt[:, k]) - pr["z"])[ok]; S = pr["S"][ok]
                d2 = torch.einsum("bi,bij,bj->b", nu, torch.linalg.inv(S), nu)
                Ts.append(T[ok].cpu().numpy()); nis.append(d2.cpu().numpy())
                nll.append((0.5*(d2 + torch.logdet(S)) + np.log(2*np.pi)).cpu().numpy())
            st = filt.step(st, Zt[:, k], T, Mk[:, k])
    Ts, nis, nll = (np.concatenate(x) for x in (Ts, nis, nll)); ok = np.isfinite(nll)
    return Ts[ok], nis[ok], nll[ok]


def _nis_line(Ts, nis, nll):
    cells = [f"NLL {np.mean(nll):.3f}", f"NIS {np.mean(nis):.2f}", f"> 9,21: {100*np.mean(nis > CHI2_99):.1f} %"]
    for lo, hi in C.EVAL_T_BINS:
        m = (Ts >= lo) & (Ts < hi)
        if m.any(): cells.append(f"T {lo:g}–{hi:g}: NIS {np.mean(nis[m]):.2f}, > 9,21 {100*np.mean(nis[m] > CHI2_99):.1f} %")
    return "; ".join(cells)


def fit_qw(sets=("trajair", "eglc"), n_scn=100, n_test=200, n_syn=500, paths=None,
           q_grid=(1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0), b_grid=(0.0, 1.0, 2.0, 3.0), seed=0):
    """Интенсивность белого шума ускорения НФ2 как функция периода: q_w(T) = q_w·(T/C.QW_TREF)^β.
       Подбор по сетке — минимум средней NLL прогноза отметки (то, что задаёт строб) на train-сценах sets, наборы с
       равным весом; сеть не меняется. Проверка — test-сцены и синтетика с пропусками (не должна ухудшиться).
       Это не подгонка NIS к 2: NLL штрафует и узкий, и лишне широкий S. Результат — строка для C.QW_FIT.
       paths — {имя: чекпоинт}; по умолчанию НФ2. Пишет results/<профиль>/fit_qw.txt."""
    paths = paths or {"НФ2": C.ckpt("filter2")}
    tr = {nm: _seqs_real(nm, n_scn, "train") for nm in sets}
    te = {nm: _seqs_real(nm, n_test, "test") for nm in sets}
    syn = {nm: _seqs_synth(nm, kd, ct, ca, n_syn, seed + 801 + i, C.GAP_FRAC)
           for i, (nm, kd, ct, ca) in enumerate(FE_KINDS) if nm in ("CV→CT→CV", "CV→CA→CV")}
    L = [C.summary(), f"q_w(T) = q_w·(T/{C.QW_TREF:g} с)^β; подбор — train: " + ", ".join(f"{k} {len(v)} траекторий" for k, v in tr.items())
         + "; проверка — test: " + ", ".join(f"{k} {len(v)}" for k, v in te.items()) + f"; синтетика с пропусками по {n_syn}"]
    fits = {}; JQ = {"q_grid": list(q_grid), "b_grid": list(b_grid), "T_bins": [list(b) for b in C.EVAL_T_BINS], "fits": {}}
    for f, p in paths.items():
        if not os.path.exists(p): L.append(f"\n{f}: нет {p}"); continue
        filt = NF2.tracker_filter(p); M = filt.M; q0, b0 = float(M.q_w), float(M.qw_beta)
        grid = np.full((len(q_grid), len(b_grid)), np.nan); t0 = time.time()
        for i, q in enumerate(q_grid):
            for j, b in enumerate(b_grid):
                M.q_w.fill_(q); M.qw_beta.fill_(b)
                grid[i, j] = np.mean([np.mean(_pred_nll(filt, s)[2]) for s in tr.values()])
            print(f"  {f}: q_w = {q:g} готово  [{time.time() - t0:.0f} с]")
        i, j = np.unravel_index(np.nanargmin(grid), grid.shape); qb, bb = q_grid[i], b_grid[j]
        M.q_w.fill_(q0); M.qw_beta.fill_(b0)
        base = np.mean([np.mean(_pred_nll(filt, s)[2]) for s in tr.values()])
        L.append(f"\n══ {f} ({p}): сейчас q_w = {q0:g}, β = {b0:g} → NLL train {base:.3f} ══")
        L.append("  средняя NLL train по сетке (строки q_w, столбцы β):")
        L.append(f"  {'q_w':>8s}" + "".join(f"{'β = ' + format(b, 'g'):>12s}" for b in b_grid))
        for i_, q in enumerate(q_grid):
            L.append(f"  {q:8g}" + "".join(f"{grid[i_, j_]:12.3f}" + ("*" if (i_, j_) == (i, j) else " ")
                                           for j_ in range(len(b_grid))))
        edge = i in (0, len(q_grid) - 1) or j in (0, len(b_grid) - 1)
        L.append(f"  минимум: q_w = {qb:g}, β = {bb:g}" + ("  [!] на краю сетки — расширить" if edge else ""))
        jf = {"grid": grid.tolist(), "base": [q0, b0], "best": [qb, bb], "nis": {}}
        for lab, (q, b) in (("было", (q0, b0)), ("подбор", (qb, bb))):
            M.q_w.fill_(q); M.qw_beta.fill_(b)
            for nm, s in {**te, **syn}.items():
                Ts, nis, nll = _pred_nll(filt, s)
                L.append(f"  {lab:7s} {nm:12s} " + _nis_line(Ts, nis, nll))
                jf["nis"].setdefault(nm, {})[lab] = [float(np.mean(nis[(Ts >= lo) & (Ts < hi)])) if ((Ts >= lo) & (Ts < hi)).any() else None
                                                    for lo, hi in C.EVAL_T_BINS]
        JQ["fits"][f] = jf
        M.q_w.fill_(q0); M.qw_beta.fill_(b0)
        fits[os.path.splitext(os.path.basename(p))[0]] = (qb, bb)
    L.append(f"\nдля config.py: QW_FIT = {fits}  (затем filter_eval и main / stats — трекер)")
    txt = "\n".join(L); print("\n" + txt)
    path = os.path.join(res_dir(), "fit_qw.txt")
    with open(path, "w", encoding="utf-8") as fh: fh.write(txt + "\n")
    with open(os.path.join(res_dir(), "fit_qw.json"), "w", encoding="utf-8") as fh: json.dump(JQ, fh, ensure_ascii=False)
    print(f"[OK] → {path}")
    return fits


# ══════════════════════════════════════════════════════════════════
#  Диагностика нейросетевого фильтра (бывший diag_filter.py)
# ══════════════════════════════════════════════════════════════════
@torch.no_grad()
def _diag_run(model, kind, ct, ca, seed, n):
    ds = NF.make_data(n, {kind: 1.0}, ct, ca, seed, gap=0.0)          # без пропусков
    eps, z, st, dt, obs, ln = (t.to(C.DEVICE) for t in (ds.ds.EPS, ds.ds.Z, ds.ds.STATE, ds.ds.DT, ds.ds.OBS, ds.ds.lengths))
    Nk = z.shape[1]; k = torch.arange(Nk, device=C.DEVICE)[None]; valid = (k < ln[:, None]) & (k >= C.K_START)
    out = model(z, eps, dt, obs, mode="imm", valid=valid.float())
    esc = eps.clamp(min=1e-6); stt = model.init_state(z[:, 0], esc); sat_c, sat_m, dzs = [], [], []
    for kk in range(Nk):
        dz = (z[:, kk] - stt["z_prev"])/esc
        stt, _ = model.step(stt, z[:, kk], dt[:, kk], obs[:, kk], "imm", valid[:, kk].float())
        m = valid[:, kk]
        sat_c.append((stt["hc"][m].abs() > 0.99).float().mean().item() if m.any() else np.nan)
        sat_m.append((stt["hm"][m].abs() > 0.99).float().mean().item() if m.any() else np.nan)
        dzs.append(dz[m].abs().max(-1).values.cpu() if m.any() else torch.zeros(0))
    e = ((out["s"][..., :2] - st[..., :2])**2).sum(-1); em = ((z - st[..., :2])**2).sum(-1)
    man = (ds.man.to(C.DEVICE) > 0.5)
    return dict(e=e, em=em, valid=valid, man=man, T=dt[:, :1].expand_as(e), mu=out["mu"],
                sat_c=np.nanmean(sat_c), sat_m=np.nanmean(sat_m), dz=torch.cat(dzs))


def _rmse(x, m): return float(x[m].mean().sqrt()) if m.any() else float("nan")


def filter_diag(path=None, n=2000):
    """Где нейросетевой фильтр ошибается: по T, по видам движения, CV/манёвр, насыщение сетей."""
    path = path or C.ckpt("filter"); model = NF.load(path); model.eval()
    print(f"фильтр: {path}; {C.summary()}\n")
    kinds = [("CV", 0, 0.0, 0.0), ("CT", 0, 1.0, 0.0), ("CA", 0, 0.0, 1.0), ("CV→CT→CV", 3, .45, .45), ("CV→CA→CV", 4, .45, .45)]
    Tb = [(2, 4), (4, 6), (6, 8), (8, 10.01)]
    print("1) СКО положения, м: выход / измерения (без пропусков)")
    print(f"   {'вид':<10}{'все':>14}" + "".join(f"{f'T {a}–{int(b)}':>14}" for a, b in Tb) + f"{'на CV-точках':>16}{'на манёвре':>14}")
    R = {}
    for i, (nm, kd, ct, ca) in enumerate(kinds):
        r = _diag_run(model, kd, ct, ca, 900 + i, n); R[nm] = r; v = r["valid"]
        cells = [(_rmse(r["e"], v), _rmse(r["em"], v))] + [(_rmse(r["e"], v & (r["T"] >= a) & (r["T"] < b)),
                                                            _rmse(r["em"], v & (r["T"] >= a) & (r["T"] < b))) for a, b in Tb]
        cells += [(_rmse(r["e"], v & ~r["man"]), _rmse(r["em"], v & ~r["man"])), (_rmse(r["e"], v & r["man"]), _rmse(r["em"], v & r["man"]))]
        print(f"   {nm:<10}" + "".join(f"{a:7.1f}/{b:5.1f} " for a, b in cells))
    print("\n2) Хвосты: доля точек с ошибкой > 3σ измерения и максимум ошибки, м; нечисловые оценки")
    for nm, r in R.items():
        v = r["valid"]; e = r["e"].sqrt(); thr = 3*r["em"][v].mean().sqrt()
        print(f"   {nm:<10} >3σ: {100*float((e[v] > thr).float().mean()):5.1f} %   максимум {float(e[v].max()):8.0f}   "
              f"нечисловых {int((~torch.isfinite(r['e']) & v).sum())}")
    print("\n3) Вероятность манёвра μ: среднее на CV-точках / на точках манёвра")
    for nm, r in R.items():
        v = r["valid"]; mu = r["mu"]
        print(f"   {nm:<10} {float(mu[v & ~r['man']].mean()) if (v & ~r['man']).any() else float('nan'):6.2f} / "
              f"{float(mu[v & r['man']].mean()) if (v & r['man']).any() else float('nan'):6.2f}")
    print("\n4) Входы и насыщение сетей")
    for nm, r in R.items():
        dz = r["dz"]
        print(f"   {nm:<10} |Δz/σ|: медиана {float(dz.median()):6.1f}, 95 % {float(dz.quantile(.95)):6.1f}, макс {float(dz.max()):6.1f};  "
              f"|h| > 0.99: CV-фильтр {100*r['sat_c']:5.1f} %, модуль манёвра {100*r['sat_m']:5.1f} %")
