# -*- coding: utf-8 -*-
"""
prep_scanT.py — сцены с периодом обзора T ~ U(2, 5) с (свой T на сцену) из tracks_csv/ и синтетические птицы.

ADS-B (trajair, eglc): точки берутся в моменты обзоров t_k = k·T; положение, высота, скорость — линейная
  интерполяция между соседними точками источника, только если обе отстоят от t_k не дальше MAX_INTERP с
  (иначе обзор для этого борта пропускается — как отсутствие данных). Курс — от ближайшей точки.
  Траектории (их куски в сцене) короче MIN_SCANS обзоров удаляются. opensky_nrw не включён (шаг 75 с).
Птицы (Col de la Croix, 1988): СИНТЕТИЧЕСКИЕ прямолинейные траектории по параметрам реальных трасс —
  путевая скорость Vg, направление Rg, средняя высота Z, вертикальная скорость Vz (на трассу по одному значению,
  точек в источнике нет). В сцене — BIRDS_PER_SCENE трасс одной ночи; старт — равномерно в круге радиуса R_START,
  начало — равномерно в сцене, длительность — U(DUR_RANGE). Каждая трасса используется один раз; всё — test.
Результат: OUT/<набор>/{train,test}/NNNNN.csv (столбцы t, id, x, y, z, v, course — как в tracks_csv) и
  OUT/<набор>/scenes.csv (файл, T, обзоров, траекторий). Птицы: OUT/birds/classes.csv — класс эха по id.
"""
import glob, os, sys
import numpy as np, pandas as pd

SRC, OUT = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ("tracks_csv", "tracks_T")
BIRDS_CSV = "/mnt/user-data/uploads/9bb3b990-Col_de_la_Croix_1988.csv"
T_RANGE, MAX_INTERP, MIN_SCANS, SEED = (2.0, 5.0), 3.0, 10, 2026
SCENE = 600.0                                   # длина сцены птиц, с
BIRDS_PER_SCENE, R_START, DUR_RANGE = (3, 10), 5000.0, (60.0, 600.0)
CLASSES = {1: "кулик крупный", 2: "кулик мелкий", 3: "воробьиный крупный", 4: "воробьиный мелкий",
           5: "стрижеобразный", 6: "хищник", 7: "крупная птица", 8: "стая", 9: "неизвестно"}


def resample_scene(d, T):
    tk = np.arange(0.0, d.t.max() + 1e-9, T); rows = []
    for i, g in d.groupby("id"):
        t = g.t.values; j = np.searchsorted(t, tk)
        ok = (j > 0) & (j < len(t))
        j0, j1 = np.clip(j - 1, 0, len(t) - 1), np.clip(j, 0, len(t) - 1)
        exact = (j < len(t)) & (np.abs(t[j1] - tk) < 1e-6)
        ok = (ok & (tk - t[j0] <= MAX_INTERP) & (t[j1] - tk <= MAX_INTERP)) | exact
        if ok.sum() < MIN_SCANS: continue
        a = np.where(exact, 1.0, (tk - t[j0])/np.maximum(t[j1] - t[j0], 1e-9))[ok]; j0, j1 = j0[ok], j1[ok]
        o = {"t": tk[ok], "id": i}
        for c in ("x", "y", "z", "v"):
            v = g[c].values.astype(float); o[c] = v[j0] + a*(v[j1] - v[j0])
        crs = g.course.values.astype(float); o["course"] = np.where(a < 0.5, crs[j0], crs[j1])
        rows.append(pd.DataFrame(o))
    return pd.concat(rows) if rows else None


def write(df, path):
    o = df.copy()
    for c, n in (("t", 3), ("x", 1), ("y", 1), ("z", 1), ("v", 2), ("course", 1)): o[c] = o[c].round(n)
    o.sort_values(["t", "id"]).to_csv(path, index=False, na_rep="")


def adsb(name, rng):
    idx = []
    for sp in ("train", "test"):
        os.makedirs(os.path.join(OUT, name, sp), exist_ok=True); n = 0
        for f in sorted(glob.glob(os.path.join(SRC, name, sp, "*.csv"))):
            T = float(rng.uniform(*T_RANGE)); r = resample_scene(pd.read_csv(f), T)
            if r is None: continue
            n += 1; fn = f"{n:05d}.csv"; write(r, os.path.join(OUT, name, sp, fn))
            idx.append((sp, fn, round(T, 3), int(r.t.nunique()), int(r.id.nunique()), os.path.basename(f)))
    s = pd.DataFrame(idx, columns=["split", "file", "T", "scans", "tracks", "source_scene"])
    s.to_csv(os.path.join(OUT, name, "scenes.csv"), index=False); return s


def birds(rng):
    raw = open(BIRDS_CSV, encoding="cp1252").read().splitlines()
    k = next(i for i, l in enumerate(raw) if l.startswith("Code;Date;FNr"))
    from io import StringIO
    b = pd.read_csv(StringIO("\n".join(raw[k:])), sep=";").dropna(subset=["Vg", "Rg", "Z"])
    b = b[b.Code == "C88"].copy()
    dt = pd.to_datetime(b.Date, format="mixed", dayfirst=True)   # у части строк время 00:00 не записано
    b["night"] = (dt - pd.Timedelta(hours=12)).dt.date              # ночь: с полудня до полудня
    b["id"] = np.arange(1, len(b) + 1)
    os.makedirs(os.path.join(OUT, "birds", "test"), exist_ok=True); idx = []; n = 0
    for night, g in b.groupby("night"):
        g = g.sample(frac=1.0, random_state=int(rng.integers(1 << 30)))
        i = 0
        while i < len(g):
            m = int(rng.integers(BIRDS_PER_SCENE[0], BIRDS_PER_SCENE[1] + 1)); part = g.iloc[i:i + m]; i += m
            T = float(rng.uniform(*T_RANGE)); tk = np.arange(0.0, SCENE + 1e-9, T); rows = []
            for _, r in part.iterrows():
                dur = rng.uniform(*DUR_RANGE); t0 = rng.uniform(0, max(SCENE - dur, 0))
                tt = tk[(tk >= t0) & (tk <= t0 + dur)]
                if len(tt) < MIN_SCANS: continue
                rr = R_START*np.sqrt(rng.uniform()); ph = rng.uniform(0, 2*np.pi)
                v = r.Vg/100.0; crs = float(r.Rg) % 360; c = np.radians(crs)
                tm = tt - tt[0]
                rows.append(pd.DataFrame({"t": tt, "id": int(r.id), "x": rr*np.cos(ph) + v*np.sin(c)*tm,
                                          "y": rr*np.sin(ph) + v*np.cos(c)*tm,
                                          "z": float(r.Z) + r.Vz/100.0*(tm - tm.mean()), "v": v, "course": crs}))
            if not rows: continue
            n += 1; fn = f"{n:05d}.csv"; d = pd.concat(rows); write(d, os.path.join(OUT, "birds", "test", fn))
            idx.append(("test", fn, round(T, 3), int(d.t.nunique()), int(d.id.nunique()), str(night)))
    pd.DataFrame(idx, columns=["split", "file", "T", "scans", "tracks", "night"]).to_csv(
        os.path.join(OUT, "birds", "scenes.csv"), index=False)
    cl = b[["id", "FieldClass"]].copy(); cl["класс"] = cl.FieldClass.map(CLASSES)
    cl.to_csv(os.path.join(OUT, "birds", "classes.csv"), index=False)
    return pd.DataFrame(idx, columns=["split", "file", "T", "scans", "tracks", "night"]), b


def main():
    rng = np.random.default_rng(SEED)
    for name in ("trajair", "eglc"):
        s = adsb(name, rng)
        txt = (f"Набор {name}: T ~ U(2, 5) с на сцену; интерполяция между точками ADS-B не дальше {MAX_INTERP} с; "
               f"кусок траектории в сцене — не меньше {MIN_SCANS} обзоров.\n"
               f"Сцен: train {(s.split=='train').sum()}, test {(s.split=='test').sum()}; обзоров в сцене: медиана "
               f"{s.scans.median():.0f}; траекторий в сцене: медиана {s.tracks.median():.0f}, макс {s.tracks.max()}.\n"
               "Столбцы: t [с], id, x, y [м], z [м], v [м/с], course [°]; T сцены — в scenes.csv.\n")
        print(txt); open(os.path.join(OUT, name, "README.txt"), "w", encoding="utf-8").write(txt)
    s, b = birds(rng)
    txt = ("Набор birds — СИНТЕТИЧЕСКИЕ траектории птиц по параметрам реальных трасс РЛС (Col de la Croix, 1988,\n"
           "Swiss Ornithological Institute, https://zenodo.org/records/10209093). В источнике на трассу — только средние\n"
           "путевая скорость, направление, высота и вертикальная скорость, поэтому движение прямолинейное и равномерное\n"
           "(высота меняется линейно). В сцене (600 с) — 3–10 трасс одной ночи; старт в круге 5 км; длительность 60–600 с.\n"
           f"Трасс: {len(b)}; сцен: {len(s)} (всё — test); T ~ U(2, 5) с на сцену.\n"
           f"Путевая скорость, м/с: 5 % {b.Vg.quantile(.05)/100:.1f}, медиана {b.Vg.median()/100:.1f}, 95 % {b.Vg.quantile(.95)/100:.1f}\n"
           f"  — ЗАМЕТНАЯ ЧАСТЬ НИЖЕ 15 м/с, т. е. ниже диапазона скоростей обучения фильтра (15–300 м/с).\n"
           "classes.csv — класс эха по id (по частоте взмахов крыльев).\n"
           "Столбцы: t [с], id, x, y [м], z [м], v [м/с], course [°]; T сцены — в scenes.csv.\n")
    print(txt); open(os.path.join(OUT, "birds", "README.txt"), "w", encoding="utf-8").write(txt)


if __name__ == "__main__":
    main()
