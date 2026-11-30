# -*- coding: utf-8 -*-
"""
plots.py — рисунки проекта (plotly, интерактивные HTML; при установленном kaleido — ещё PNG и PDF).

Рисунки по готовым результатам evaluate (ничего не пересчитывают):
  sweep_curves      — полнота против ложных трасс в час при разных порогах подтверждения (sweep_<набор>.csv);
  distributions     — распределения метрик по сценам: полнота, ложных/ч, СКО (eval_<набор>.csv);
  pair_diffs        — разности B − A на одних сценах с долями «лучше / хуже» и p Уилкоксона;
  decisions         — ошибки решений трекера по трассам настоящих целей;
  breakdown         — полнота по периоду обзора и по плотности помех;
  filter_accuracy   — СКО положения и скорости фильтров по видам движения (filter_eval.json);
  maneuver_lag      — смещение оценки вдоль и поперёк по обзорам с начала манёвра (filter_eval.json);
  consistency       — NIS и NEES по периоду обзора против нормы 2 (filter_eval.json);
  qw_fit            — подбор q_w(T): NLL на сетке, NIS по T до и после, q_w(T) (fit_qw.json).
Примеры (прогон фильтров / трекера на месте, секунды):
  track_example     — одиночная трасса: истина, отметки, оценки НФ2, ФК-CV, ФК по виду; ошибка и μ по обзорам;
  scene_example     — сцена с 2–12 целями: истина, помехи, трассы ФК+класс., НФ2+класс., НФ2р+сеть.
all_plots() — всё сразу. Вывод: results/<профиль>/plots/.
"""
import csv, json, os
import numpy as np
import torch
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import config as C
import data as D
import tracker as TR
import classic as CL
import nn_filter2 as NF2
import evaluate as E

SETS = ("synth", "trajair", "eglc")
SET_NAMES = {"synth": "синтетика", "trajair": "TrajAir", "eglc": "EGLC"}
MAIN = ("ФК+класс.", "НФ2+класс.", "НФ2р+сеть")                  # системы трекера на рисунках
PAIRS = (("ФК+класс.", "НФ2р+сеть"), ("НФ2+класс.", "НФ2р+сеть"), ("ФК+класс.", "НФ2+класс."))
FILTERS = ("НФ2", "ФК-CV", "ФК по виду")                          # фильтры на рисунках
KINDS = ("CV", "CT", "CA", "CV→CT→CV", "CV→CA→CV", "trajair", "eglc")
COL = {"ФК+класс.": "#7f7f7f", "НФ2+класс.": "#1f77b4", "НФ2р+сеть": "#ff7f0e", "НФ2+сеть": "#d62728",
       "НФ2": "#1f77b4", "ФК-CV": "#7f7f7f", "ФК по виду": "#2ca02c"}
DEC_COL = {"dec_clutter": "#d62728", "dec_other": "#9467bd", "dec_miss_in": "#ff7f0e", "dec_miss_out": "#8c564b"}
TGT_COL = ("#1f77b4", "#2ca02c", "#9467bd", "#17becf", "#bcbd22", "#e377c2", "#8c564b", "#ff7f0e",
           "#7f7f7f", "#393b79", "#637939", "#843c39")
FONT = dict(family="Times New Roman, Times, serif", size=15)
_warned = []


# ══════════════════════════════════════════════════════════════════
#  Общее
# ══════════════════════════════════════════════════════════════════
def out_dir():
    d = os.path.join(E.res_dir(), "plots"); os.makedirs(d, exist_ok=True); return d


def _style(fig, title, height=None, width=None):
    fig.update_layout(template="simple_white", font=FONT, title=dict(text=title, x=0.01, font=dict(size=18)),
                      legend=dict(orientation="h", y=-0.12), height=height, width=width, margin=dict(l=70, r=30, t=80, b=80))
    return fig


def save(fig, name):
    """HTML (plotly.min.js — один файл рядом, работает без сети); PNG (scale 3) и PDF — если установлен kaleido."""
    d = out_dir(); fig.write_html(os.path.join(d, f"{name}.html"), include_plotlyjs="directory")
    try:
        fig.write_image(os.path.join(d, f"{name}.png"), scale=3); fig.write_image(os.path.join(d, f"{name}.pdf"))
    except Exception as e:
        if not _warned:
            print(f"  [!] PNG/PDF не сохранены ({type(e).__name__}): pip install kaleido. HTML сохраняются."); _warned.append(1)
    print(f"  → {os.path.join(d, name)}.html")
    return fig


def _rgba(hex_, a):
    h = hex_.lstrip("#"); return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


def _scene_values(rows, fn):
    v = np.array([fn(r) for r in rows], float); return v[np.isfinite(v)]


# ══════════════════════════════════════════════════════════════════
#  Трекер
# ══════════════════════════════════════════════════════════════════
def sweep_curves(sets=SETS, names=("ФК+класс.", "НФ2р+сеть")):
    """Кривые «полнота — ложные трассы в час» по порогам подтверждения; звезда — рабочая точка (все сцены, eval)."""
    fig = make_subplots(1, len(sets), subplot_titles=[SET_NAMES.get(s, s) for s in sets], horizontal_spacing=0.06)
    for j, s in enumerate(sets, 1):
        path = os.path.join(E.res_dir(), f"sweep_{s}.csv")
        if not os.path.exists(path): print(f"  [!] нет {path}"); continue
        rows = list(csv.DictReader(open(path, encoding="utf-8"))); ev = E._read_csv(s) or {}
        for sname in names:
            rr = [r for r in rows if r["система"] == sname]
            if not rr: continue
            fa = [float(r["ложных/час"]) for r in rr]; x = [max(v, 0.05) for v in fa]; y = [float(r["полнота, %"]) for r in rr]
            txt = [f"{r['порог']} {float(r['значение']):.2f}<br>ложных/ч {v:.2f}<br>полнота {yy:.1f} %" for r, v, yy in zip(rr, fa, y)]
            fig.add_trace(go.Scatter(x=x, y=y, mode="lines+markers", name=sname, legendgroup=sname, showlegend=j == 1,
                                     line=dict(color=COL.get(sname)), marker=dict(size=8), text=txt, hoverinfo="text"), 1, j)
            if sname in ev:
                a = E.aggregate(list(ev[sname].values()))
                fig.add_trace(go.Scatter(x=[max(a["ложных/час"], 0.05)], y=[a["полнота, %"]], mode="markers",
                                         name=f"{sname}: рабочая точка", legendgroup=sname, showlegend=j == 1,
                                         marker=dict(symbol="star", size=17, color=COL.get(sname), line=dict(width=1, color="black")),
                                         hovertext=f"рабочая точка (все сцены): полнота {a['полнота, %']:.1f} %, ложных/ч {a['ложных/час']:.1f}",
                                         hoverinfo="text"), 1, j)
    fig.update_xaxes(type="log", title_text="ложных трасс в час (0 показан как 0,05)")
    fig.update_yaxes(title_text="полнота, %", col=1)
    return save(_style(fig, "Полнота против ложных трасс при разных порогах подтверждения", 520, 1500), "01_sweep")


def distributions(sets=SETS, names=MAIN):
    """Ящики с усами по сценам: полнота, ложных/ч, СКО (СКО — в логарифмическом масштабе); точка — среднее."""
    M = E.SCENE_METRICS
    fig = make_subplots(len(M), len(sets), subplot_titles=[SET_NAMES.get(s, s) for s in sets], vertical_spacing=0.07)
    for j, s in enumerate(sets, 1):
        ev = E._read_csv(s) or {}
        for i, (mname, fn, _) in enumerate(M, 1):
            for sname in names:
                if sname not in ev: continue
                v = _scene_values(ev[sname].values(), fn)
                fig.add_trace(go.Box(y=v, name=sname, marker_color=COL.get(sname), boxmean=True, boxpoints="outliers",
                                     legendgroup=sname, showlegend=(i == 1 and j == 1)), i, j)
            fig.update_yaxes(title_text=mname if j == 1 else None, row=i, col=j, type="log" if mname.startswith("СКО") else None)
    fig.update_xaxes(showticklabels=False)
    return save(_style(fig, "Распределения метрик по сценам (ящик — квартили, линия — медиана, пунктир — среднее)", 1050, 1500),
                "02_distributions")


def pair_diffs(pairs=PAIRS, sets=SETS):
    """Для каждой пары (A, B): распределение разности B − A по сценам; подпись — доли сцен лучше / хуже, p Уилкоксона."""
    from scipy.stats import wilcoxon
    M = E.SCENE_METRICS
    for a, b in pairs:
        fig = make_subplots(len(M), len(sets), subplot_titles=[SET_NAMES.get(s, s) for s in sets], vertical_spacing=0.09)
        for j, s in enumerate(sets, 1):
            ev = E._read_csv(s) or {}
            if a not in ev or b not in ev: continue
            common = sorted(set(ev[a]) & set(ev[b]))
            for i, (mname, fn, hi_good) in enumerate(M, 1):
                va = np.array([fn(ev[a][k]) for k in common]); vb = np.array([fn(ev[b][k]) for k in common])
                ok = np.isfinite(va) & np.isfinite(vb); d = vb[ok] - va[ok]
                if not len(d): continue
                better = (d > 0) if hi_good else (d < 0); worse = (d < 0) if hi_good else (d > 0)
                p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
                fig.add_trace(go.Violin(y=d, name=mname, box_visible=True, meanline_visible=True, points=False,
                                        line_color=COL.get(b, "#444"), fillcolor=_rgba(COL.get(b, "#444444"), 0.35),
                                        showlegend=False), i, j)
                fig.add_hline(y=0, line=dict(color="black", dash="dash", width=1), row=i, col=j)
                fig.add_annotation(text=f"{b} лучше / хуже: {100*better.mean():.0f} / {100*worse.mean():.0f} %<br>"
                                        f"медиана {np.median(d):+.1f}; p = {p:.2g}",
                                   xref="x domain", yref="y domain", x=0.98, y=0.98, showarrow=False, align="right",
                                   font=dict(size=12), row=i, col=j)
                fig.update_yaxes(title_text=f"Δ {mname}" if j == 1 else None, row=i, col=j)
        fig.update_xaxes(showticklabels=False)
        save(_style(fig, f"Разность по сценам: {b} − {a}", 1000, 1500), f"03_pair_{b}_vs_{a}".replace("+", "_").replace(".", ""))


def decisions(sets=SETS, names=MAIN):
    """Ошибки решений трекера по трассам настоящих целей, % всех решений; над столбцом — доля верных отметок."""
    fig = make_subplots(1, len(sets), subplot_titles=[SET_NAMES.get(s, s) for s in sets], horizontal_spacing=0.06)
    for j, s in enumerate(sets, 1):
        ev = E._read_csv(s) or {}; ns = [n for n in names if n in ev]
        if not ns: continue
        tot = {n: sum(sum(r[k] for k in E.DEC) for r in ev[n].values()) for n in ns}
        share = lambda n, k: 100*sum(r[k] for r in ev[n].values())/max(tot[n], 1)
        for k in ("dec_clutter", "dec_other", "dec_miss_in", "dec_miss_out"):
            fig.add_trace(go.Bar(x=ns, y=[share(n, k) for n in ns], name=E.DEC_NAMES[k], marker_color=DEC_COL[k],
                                 legendgroup=k, showlegend=j == 1,
                                 hovertemplate="%{x}<br>" + E.DEC_NAMES[k] + ": %{y:.2f} %<extra></extra>"), 1, j)
        top = [sum(share(n, k) for k in DEC_COL) for n in ns]
        fig.add_trace(go.Scatter(x=ns, y=[t + 0.4 for t in top], mode="text", showlegend=False, hoverinfo="skip",
                                 text=[f"верных {share(n, 'dec_ok'):.1f} %" for n in ns], textposition="top center"), 1, j)
    fig.update_layout(barmode="stack"); fig.update_yaxes(title_text="% решений", col=1)
    return save(_style(fig, "Ошибки решений трекера (остальное до 100 % — верные отметки и обзоры без отметки цели)", 560, 1500),
                "04_decisions")


def breakdown(sets=SETS, names=MAIN):
    """Полнота по корзинам периода обзора T и плотности помех (отношение сумм по сценам корзины)."""
    specs = (("T", C.EVAL_T_BINS, "период обзора T, с"), ("dens", C.EVAL_DENS_BINS, "плотность помех, на км² за обзор"))
    fig = make_subplots(2, len(sets), subplot_titles=[SET_NAMES.get(s, s) for s in sets], vertical_spacing=0.16)
    for j, s in enumerate(sets, 1):
        ev = E._read_csv(s) or {}
        for i, (key, bins, lab) in enumerate(specs, 1):
            xl = [f"{lo:g}–{hi:g}" for lo, hi in bins]
            for n in names:
                if n not in ev: continue
                y = []
                for lo, hi in bins:
                    rr = [r for r in ev[n].values() if lo <= r[key] < hi + 1e-9]
                    den = sum(r["cov_den"] for r in rr); y.append(100*sum(r["cov_num"] for r in rr)/den if den else None)
                fig.add_trace(go.Scatter(x=xl, y=y, mode="lines+markers", name=n, line=dict(color=COL.get(n)),
                                         legendgroup=n, showlegend=(i == 1 and j == 1)), i, j)
            fig.update_xaxes(title_text=lab, row=i, col=j)
            fig.update_yaxes(title_text="полнота, %" if j == 1 else None, row=i, col=j)
    return save(_style(fig, "Полнота по периоду обзора и плотности помех", 800, 1500), "05_breakdown")


# ══════════════════════════════════════════════════════════════════
#  Фильтр
# ══════════════════════════════════════════════════════════════════
def _fe():
    path = os.path.join(E.res_dir(), "filter_eval.json")
    if not os.path.exists(path): raise FileNotFoundError(f"нет {path}: запустите evaluate.filter_eval()")
    return json.load(open(path, encoding="utf-8"))


FE_CASES = [(f"{nm}|0", nm) for nm, *_ in E.FE_KINDS] + [("trajair|1", "TrajAir"), ("eglc|1", "EGLC")]


def filter_accuracy(filters=FILTERS):
    """СКО положения и скорости [95 % ДИ]: синтетика без пропусков по видам движения, реальные — с пропусками."""
    J = _fe(); cases = [(k, lab) for k, lab in FE_CASES if k in J]
    fig = make_subplots(2, 1, subplot_titles=["СКО положения, м", "СКО скорости, м/с"], vertical_spacing=0.14)
    for i, key in enumerate(("rmse", "vrmse"), 1):
        for f in filters:
            pts = [(lab, J[k][key][f]) for k, lab in cases if f in J[k][key]]
            if not pts: continue
            fig.add_trace(go.Bar(x=[p[0] for p in pts], y=[p[1][0] for p in pts], name=f, marker_color=COL.get(f),
                                 legendgroup=f, showlegend=i == 1,
                                 error_y=dict(type="data", array=[p[1][2] - p[1][0] for p in pts],
                                              arrayminus=[p[1][0] - p[1][1] for p in pts])), i, 1)
    fig.update_layout(barmode="group")
    return save(_style(fig, "Точность фильтров по видам движения (95 % ДИ, бутстреп по траекториям)", 800, 1300), "06_filter_accuracy")


def maneuver_lag(filters=FILTERS, cases=("CV→CT→CV|0", "CV→CA→CV|0", "CT|0", "CA|0")):
    """Смещение оценки по обзорам с начала манёвра: вдоль ускорения и поперёк (к центру поворота); минус — отставание."""
    J = _fe(); cases = [c for c in cases if c in J and J[c]["lag"]]
    fig = make_subplots(2, len(cases), subplot_titles=[c.split("|")[0] for c in cases], vertical_spacing=0.14)
    for j, c in enumerate(cases, 1):
        for i, (key, lab) in enumerate((("al", "вдоль ускорения, м"), ("ac", "поперёк, к центру поворота, м")), 1):
            for f in filters:
                if f not in J[c]["lag"]: continue
                g = J[c]["lag"][f]
                fig.add_trace(go.Scatter(x=g["bins"], y=g[key], mode="lines+markers", name=f, line=dict(color=COL.get(f)),
                                         legendgroup=f, showlegend=(i == 1 and j == 1)), i, j)
            fig.add_hline(y=0, line=dict(color="black", dash="dash", width=1), row=i, col=j)
            fig.update_yaxes(title_text=lab if j == 1 else None, row=i, col=j)
            fig.update_xaxes(title_text="обзоров с начала манёвра" if i == 2 else None, row=i, col=j)
    return save(_style(fig, "Смещение оценки на манёвре (норма 0)", 760, 1500), "07_maneuver_lag")


def consistency(filters=FILTERS, cases=("CV|1", "CV→CT→CV|1", "CV→CA→CV|1", "trajair|1", "eglc|1")):
    """Средние NIS и NEES по периоду обзора [95 % ДИ]; пунктир — норма 2 (χ² с двумя степенями свободы)."""
    J = _fe(); cases = [c for c in cases if c in J]
    fig = make_subplots(2, len(cases), subplot_titles=[c.split("|")[0] for c in cases], vertical_spacing=0.14)
    for j, c in enumerate(cases, 1):
        xl = J[c]["T_bins"]
        for i, (key, lab) in enumerate((("nis_T", "NIS (прогноз отметки)"), ("nees_T", "NEES (оценка)")), 1):
            for f in filters:
                if f not in J[c][key]: continue
                v = J[c][key][f]; y = [t[0] for t in v]
                fig.add_trace(go.Scatter(x=xl, y=y, mode="lines+markers", name=f, line=dict(color=COL.get(f)),
                                         legendgroup=f, showlegend=(i == 1 and j == 1), connectgaps=True,
                                         error_y=dict(type="data", array=[(t[2] or 0) - (t[0] or 0) for t in v],
                                                      arrayminus=[(t[0] or 0) - (t[1] or 0) for t in v])), i, j)
            fig.add_hline(y=2, line=dict(color="black", dash="dash", width=1), row=i, col=j)
            fig.update_yaxes(title_text=lab if j == 1 else None, row=i, col=j)
            fig.update_xaxes(title_text="T, с" if i == 2 else None, row=i, col=j)
    return save(_style(fig, "Согласованность ковариаций фильтров (норма 2)", 760, 1500), "08_consistency")


def qw_fit(name="НФ2"):
    """Подбор q_w(T) = q_w·(T/T₀)^β: NLL на сетке (минимум — рамка), NIS по T до и после, сама q_w(T)."""
    path = os.path.join(E.res_dir(), "fit_qw.json")
    if not os.path.exists(path): raise FileNotFoundError(f"нет {path}: запустите evaluate.fit_qw()")
    Q = json.load(open(path, encoding="utf-8")); F = Q["fits"][name]; qg, bg = Q["q_grid"], Q["b_grid"]
    fig = make_subplots(1, 3, subplot_titles=["Средняя NLL прогноза (train; рамка — минимум)", "NIS по T: в модели → подбор", "q_w(T), м²/с³"],
                        horizontal_spacing=0.09, column_widths=[0.33, 0.4, 0.27])
    Z = np.array(F["grid"], float)
    fig.add_trace(go.Heatmap(z=Z, x=[f"β = {b:g}" for b in bg], y=[f"{q:g}" for q in qg], colorscale="Viridis_r",
                             showscale=False, text=np.round(Z, 3), texttemplate="%{text}",
                             hovertemplate="q_w %{y}, %{x}: NLL %{z:.3f}<extra></extra>"), 1, 1)
    ib, jb = np.unravel_index(np.nanargmin(Z), Z.shape)
    fig.add_shape(type="rect", x0=jb - 0.5, x1=jb + 0.5, y0=ib - 0.5, y1=ib + 0.5, line=dict(color="red", width=3), row=1, col=1)
    fig.update_yaxes(title_text="q_w, м²/с³", row=1, col=1)
    xl = [f"{lo:g}–{min(hi, C.T_RANGE[1]):g}" for lo, hi in Q["T_bins"]]
    pal = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b"]
    for i, (nm, d) in enumerate(F["nis"].items()):
        for lab, dash in (("было", "dot"), ("подбор", "solid")):
            fig.add_trace(go.Scatter(x=xl, y=d.get(lab), mode="lines+markers", name=f"{nm}: {'в модели' if lab == 'было' else lab}",
                                     connectgaps=True, line=dict(color=pal[i % len(pal)], dash=dash)), 1, 2)
    fig.add_hline(y=2, line=dict(color="black", dash="dash", width=1), row=1, col=2)
    fig.update_xaxes(title_text="T, с", row=1, col=2); fig.update_yaxes(title_text="средний NIS", row=1, col=2)
    T = np.linspace(*C.T_RANGE, 50); (q0, b0), (q1, b1) = F["base"], F["best"]
    for (q, b), lab, dash in (((q0, b0), "в модели", "dot"), ((q1, b1), "подбор", "solid")):
        fig.add_trace(go.Scatter(x=T, y=q*(T/C.QW_TREF)**b, mode="lines", name=f"q_w(T): {lab} ({q:g}·(T/{C.QW_TREF:g})^{b:g})",
                                 line=dict(color="black", dash=dash)), 1, 3)
    fig.update_xaxes(title_text="T, с", row=1, col=3)
    return save(_style(fig, f"Подбор шума процесса {name} по максимуму правдоподобия на реальных данных", 560, 1600), "09_qw_fit")


# ══════════════════════════════════════════════════════════════════
#  Примеры
# ══════════════════════════════════════════════════════════════════
FE_SPEC = {nm: (kd, ct, ca) for nm, kd, ct, ca in E.FE_KINDS}


def _runs(mask):
    """Отрезки подряд идущих True: [(начало, конец включительно)]."""
    out, a = [], None
    for i, v in enumerate(list(mask) + [False]):
        if v and a is None: a = i
        if not v and a is not None: out.append((a, i - 1)); a = None
    return out


def _filters(kind):
    F = {"НФ2": NF2.tracker_filter(), "ФК-CV": CL.KFTrack(E.kf_q(), "cv")}
    qk = E.kf_q_kind()
    if kind in qk: F["ФК по виду"] = CL.KFTrack(qk[kind][0], qk[kind][1])
    return F


def track_example(kind, seed=0, gaps=True, min_len=30):
    """Одиночная трасса вида kind (KINDS): сверху — истина (жёлтым — манёвр), отметки и оценки фильтров, км;
       снизу — ошибка положения по обзорам, μ манёвра у НФ2 (правая ось), пропуски отметок — штрихи у оси."""
    rng = np.random.default_rng(seed)
    if kind in FE_SPEC:
        seqs = E._seqs_synth(kind, *FE_SPEC[kind], 40, 7000 + seed, 1.0 if gaps else 0.0)
    else:
        seqs = E._seqs_real(kind, 80)
    cand = [q for q in seqs if len(q["z"]) >= min_len and np.isfinite(q["truth"][:, :2]).all()
            and (kind in ("CV",) or kind not in FE_SPEC or q["man"].any())]
    if not cand: cand = [q for q in seqs if np.isfinite(q["truth"][:, :2]).all()]
    q = cand[int(rng.integers(len(cand)))]; F = _filters(kind)
    with torch.no_grad(): R = {f: E._run_filter(F[f], [q])[0] for f in F}
    tr = q["truth"]; n = len(tr); k = np.arange(n); obs = np.isfinite(q["z"][:, 0]); man = np.asarray(q["man"], bool)
    sig = float(np.mean(q["esc"]))
    fig = make_subplots(2, 1, row_heights=[0.72, 0.28], vertical_spacing=0.08, specs=[[{}], [{"secondary_y": True}]])
    km = lambda a: a/1000.0
    for a, b in _runs(man):
        fig.add_trace(go.Scatter(x=km(tr[a:b + 1, 0]), y=km(tr[a:b + 1, 1]), mode="lines", line=dict(color="gold", width=10),
                                 opacity=0.6, name="манёвр", legendgroup="man", showlegend=a == _runs(man)[0][0],
                                 hoverinfo="skip"), 1, 1)
    fig.add_trace(go.Scatter(x=km(tr[:, 0]), y=km(tr[:, 1]), mode="lines", line=dict(color="black", width=1.5), name="истина",
                             text=[f"обзор {i}" for i in k], hoverinfo="text"), 1, 1)
    fig.add_trace(go.Scatter(x=km(q["z"][obs, 0]), y=km(q["z"][obs, 1]), mode="markers", name="отметки",
                             marker=dict(symbol="x", size=6, color="#555"), text=[f"отметка, обзор {i}" for i in k[obs]],
                             hoverinfo="text"), 1, 1)
    rm = {}
    for f, r in R.items():
        est = tr[:, :2] + r["e"]; err = np.linalg.norm(r["e"], axis=1); rm[f] = float(np.sqrt(np.nanmean(err[obs]**2)))
        fig.add_trace(go.Scatter(x=km(est[:, 0]), y=km(est[:, 1]), mode="lines+markers", name=f, legendgroup=f,
                                 line=dict(color=COL.get(f), width=2), marker=dict(size=4),
                                 text=[f"{f}, обзор {i}: ошибка {e:.0f} м" for i, e in zip(k, err)], hoverinfo="text"), 1, 1)
        fig.add_trace(go.Scatter(x=k, y=err, mode="lines", name=f, legendgroup=f, showlegend=False,
                                 line=dict(color=COL.get(f), width=1.5)), 2, 1)
    if "НФ2" in R:
        fig.add_trace(go.Scatter(x=k, y=R["НФ2"]["mu"], mode="lines", name="μ манёвра (НФ2)", line=dict(color="#1f77b4", dash="dot")),
                      2, 1, secondary_y=True)
    if man.any():
        fig.add_trace(go.Scatter(x=k, y=man.astype(float), mode="lines", fill="tozeroy", line=dict(width=0),
                                 fillcolor="rgba(255,215,0,0.25)", name="манёвр (истина)", legendgroup="man", showlegend=False,
                                 hoverinfo="skip"), 2, 1, secondary_y=True)
    if (~obs).any():
        fig.add_trace(go.Scatter(x=k[~obs], y=np.zeros((~obs).sum()), mode="markers", name="пропуск отметки",
                                 marker=dict(symbol="line-ns-open", size=12, color="red")), 2, 1)
    fig.update_yaxes(scaleanchor="x", scaleratio=1, title_text="y, км", row=1, col=1); fig.update_xaxes(title_text="x, км", row=1, col=1)
    fig.update_yaxes(title_text="ошибка, м", row=2, col=1); fig.update_xaxes(title_text="обзор", row=2, col=1)
    fig.update_yaxes(title_text="μ", range=[0, 1.05], dtick=0.25, row=2, col=1, secondary_y=True)
    title = (f"{kind}: одиночная трасса — T = {q['T']:.1f} с, σ = {sig:.0f} м, обзоров {n}, пропусков {(~obs).sum()}; СКО: "
             + ", ".join(f"{f} {v:.0f} м" for f, v in rm.items()))
    return save(_style(fig, title, 900, 1100), f"10_track_{kind}_s{seed}".replace("→", "-"))


def _n_tgt(scn): return sum(1 for d in TR.dets(scn).values() if len(d) >= C.MIN_DET)


def scene_example(kind, seed=0, names=MAIN, K=None):
    """Сцена вида kind (KINDS) с K целями (по умолчанию случайно 2–12; для реальных — тестовая сцена с ближайшим числом
       целей): по панели на систему — истина (тонкий пунктир), помехи (серые), трассы (цвет цели; ложные — красный пунктир)."""
    rng = np.random.default_rng(seed)
    K = int(rng.integers(C.N_TGT[0], C.N_TGT[1] + 1)) if K is None else int(K)
    if kind in D.KIND_SPEC:
        scn = D.kind_scene(kind, rng, K)
    else:
        S = D.load_scenes(kind, "test"); nt = np.array([_n_tgt(s) for s in S])
        ok = np.where((nt >= C.N_TGT[0]) & (nt <= C.N_TGT[1]))[0]
        best = ok[np.abs(nt[ok] - K) == np.abs(nt[ok] - K).min()]; scn = S[int(rng.choice(best))]
    systems = E.make_systems(names); res = {}
    for sname in names:
        filt, dec, conf = systems[sname]
        with torch.no_grad(): arch = TR.run_tracker(scn, filt, dec, conf)
        r = E.score_scene(scn, arch); res[sname] = (arch, E.aggregate([r]), r)
    km = lambda a: np.asarray(a)/1000.0
    fm = lambda v: "—" if not np.isfinite(v) else f"{v:.0f}"
    titles = [f"{s}: полнота {fm(a['полнота, %'])} %, ложных {r['n_false']}, СКО {fm(a['СКО, м'])} м" for s, (_, a, r) in res.items()]
    fig = make_subplots(1, len(names), subplot_titles=titles, shared_xaxes=True, shared_yaxes=True, horizontal_spacing=0.03)
    clut = np.array([p for pts, lab in scn["scans"] for p, l in zip(pts, lab) if l < 0]).reshape(-1, 2)
    mark = np.array([p for pts, lab in scn["scans"] for p, l in zip(pts, lab) if l >= 0]).reshape(-1, 2)
    for j, sname in enumerate(names, 1):
        first = j == 1
        fig.add_trace(go.Scatter(x=km(clut[:, 0]), y=km(clut[:, 1]), mode="markers", name="помехи", legendgroup="cl",
                                   showlegend=first, marker=dict(size=4, color="rgba(110,110,110,0.5)"), hoverinfo="skip"), 1, j)
        fig.add_trace(go.Scatter(x=km(mark[:, 0]), y=km(mark[:, 1]), mode="markers", name="отметки целей", legendgroup="mk",
                                   showlegend=first, visible="legendonly", marker=dict(size=4, color="black"), hoverinfo="skip"), 1, j)
        for t, (s0, s) in enumerate(scn["targets"]):
            fig.add_trace(go.Scatter(x=km(s[:, 0]), y=km(s[:, 1]), mode="lines", name="истина", legendgroup="tr",
                                     showlegend=first and t == 0, line=dict(color="black", width=1, dash="dot"),
                                     text=f"цель {t}", hoverinfo="text"), 1, j)
        arch = res[sname][0]
        for tr in arch:
            ls = [int(scn["scans"][k][1][jj]) for k, jj in tr["meas"]]; u, c = np.unique(ls, return_counts=True)
            own = int(u[np.argmax(c)]); ks = sorted(tr["est"]); P = np.array([tr["est"][k] for k in ks], float)
            false = own < 0
            fig.add_trace(go.Scatter(x=km(P[:, 0]), y=km(P[:, 1]), mode="lines",
                                     name="ложная трасса" if false else "трасса цели", legendgroup="ft" if false else "tt",
                                     showlegend=False,
                                     line=dict(color="red" if false else TGT_COL[own % len(TGT_COL)], width=1.5 if false else 2.5,
                                               dash="dash" if false else "solid"),
                                     text=f"{'ложная' if false else f'цель {own}'}; обзоры {ks[0]}–{ks[-1]}; подтверждена на {tr['conf']}",
                                     hoverinfo="text"), 1, j)
    for nm_, col, dash in (("трасса цели (цвет — цель)", "#1f77b4", "solid"), ("ложная трасса", "red", "dash")):
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", name=nm_, line=dict(color=col, dash=dash, width=2)), 1, 1)
    fig.update_yaxes(scaleanchor="x", scaleratio=1, title_text="y, км", col=1); fig.update_xaxes(title_text="x, км")
    head = (f"{kind}: сцена — целей {_n_tgt(scn)}, обзоров {scn['N']}, T = {scn['T']:.1f} с, σ = {scn['sigma']:.0f} м, "
            f"P_D = {scn['pd']:.2f}, помехи {scn['dens']:.3f}/км² за обзор")
    return save(_style(fig, head, 720, 1700), f"11_scene_{kind}_s{seed}".replace("→", "-"))


# ══════════════════════════════════════════════════════════════════
#  Всё
# ══════════════════════════════════════════════════════════════════
def all_plots(seed=0, kinds=KINDS):
    """Все рисунки; рисунок без входных данных пропускается с причиной."""
    jobs = [("01 кривые порогов", sweep_curves), ("02 распределения", distributions), ("03 разности", pair_diffs),
            ("04 решения", decisions), ("05 по T и помехам", breakdown), ("06 точность фильтров", filter_accuracy),
            ("07 смещение на манёвре", maneuver_lag), ("08 согласованность", consistency), ("09 подбор q_w", qw_fit)]
    jobs += [(f"10 трасса {k}", lambda k=k: track_example(k, seed)) for k in kinds]
    jobs += [(f"11 сцена {k}", lambda k=k: scene_example(k, seed)) for k in kinds]
    for lab, fn in jobs:
        print(f"{lab}:")
        try: fn()
        except Exception as e: print(f"  [!] пропущен: {type(e).__name__}: {e}")
    print(f"[OK] → {out_dir()}")
