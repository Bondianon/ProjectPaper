# -*- coding: utf-8 -*-
"""
prep_tracks.py — реальные траектории ADS-B в едином формате для фильтра и отождествления.

Источники: TrajAir 7days1 (raw_data, CMU), EGLC — заходы в London City (4TU, Olive et al. 2022),
OpenSky NRW — июль 2019 (Zenodo 12751775, шаг 75 с, только lat/lon).
Результат: OUT/<набор>/{train,test}/NNNN.csv — «сцены» (отрезки времени длиной WINDOW[набор] со всеми бортами в нём).
Столбцы (одинаковые везде):  t [с от начала сцены], id [номер траектории в наборе], x, y [м, азимутальная
равнопромежуточная проекция с центром REF[набор]: x — восток, y — север], z [м, высота; пусто, если нет],
v [м/с, путевая скорость из источника; пусто, если нет], course [°, от севера по часовой; пусто, если нет].
Очистка (по каждому борту, по времени): повторы времени; повторы того же положения (устаревшие сообщения); точки с невозможной скоростью между соседними точками
(> V_JUMP м/с) и скачком высоты (> Z_JUMP м/с); стоящие на земле (v < V_GROUND); разрыв по времени > GAP[набор] —
новая траектория; короткие (< MIN_DUR с или < MIN_PTS точек) — удаляются. Отчёт: OUT/<набор>/README.txt.
Деление на train/test — по дням (последние TEST_DAYS[набор] дней — test).
Запуск: python prep_tracks.py
"""
import glob, os, sys
import numpy as np
import pandas as pd

OUT = sys.argv[1] if len(sys.argv) > 1 else "tracks_csv"
SRC = {"trajair": "/home/claude/data_trajair/7days1/raw_data",
       "eglc": "/home/claude/data_eglc/eglc.parquet",
       "opensky_nrw": "/mnt/user-data/uploads/321c954a-opensky_aviation_dataset.csv"}
FT, KT = 0.3048, 0.514444
R_E = 6371000.0
REF = {"trajair": None,                       # точка приёмника — восстанавливается по Range/Bearing
       "eglc": (51.5053, 0.0553),             # аэропорт London City
       "opensky_nrw": (51.0, 7.0)}            # центр района 50–52° с. ш., 5–9° в. д.
WINDOW = {"trajair": 600, "eglc": 600, "opensky_nrw": 1500}   # длина сцены, с
GAP = {"trajair": 30, "eglc": 30, "opensky_nrw": 300}          # разрыв по времени → новая траектория, с
MIN_PTS = {"trajair": 10, "eglc": 10, "opensky_nrw": 5}       # мин. точек траектории (и её куска в сцене)
MIN_DUR = 60.0                                                 # мин. длительность траектории, с
TEST_DAYS = {"trajair": 2, "eglc": 12, "opensky_nrw": 7}
V_JUMP, Z_JUMP, V_GROUND = 400.0, 100.0, 15.0


def aeqd(lat, lon, lat0, lon0):
    """Азимутальная равнопромежуточная проекция (сфера): расстояния от центра сохраняются."""
    p, l, p0, l0 = map(np.radians, (lat, lon, lat0, lon0))
    cc = np.clip(np.sin(p0)*np.sin(p) + np.cos(p0)*np.cos(p)*np.cos(l - l0), -1, 1)
    c = np.arccos(cc); k = np.where(c < 1e-12, 1.0, c/np.sin(np.maximum(c, 1e-12)))
    return R_E*k*np.cos(p)*np.sin(l - l0), R_E*k*(np.cos(p0)*np.sin(p) - np.sin(p0)*np.cos(p)*np.cos(l - l0))


# ── чтение источников → общий вид: key (борт), ts [с UTC], lat, lon, z [м], v [м/с], course ──
def read_trajair():
    fs = sorted(glob.glob(os.path.join(SRC["trajair"], "*", "1.csv")))
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    ts = pd.to_datetime(d.Date + " " + d.Time, format="%m/%d/%Y %H:%M:%S.%f", utc=True)
    ts = (ts - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()        # секунды UTC (без зависимости от единиц pandas)
    out = pd.DataFrame({"key": d.ID.astype(str), "ts": ts, "lat": d.Lat, "lon": d.Lon,
                        "z": d.Altitude*FT, "v": d.Speed*KT, "course": d.Heading})
    # приёмник: точка в Range по азимуту Bearing+180° от отметки; Range в морских милях или км — выбираем
    # единицу, при которой оценки положения приёмника согласованы (меньше разброс)
    best = None
    for unit in (1852.0, 1000.0):
        r = d.Range.values*unit; b = np.radians(d.Bearing.values + 180.0)
        lat_r = d.Lat.values + np.degrees(r*np.cos(b)/R_E)
        lon_r = d.Lon.values + np.degrees(r*np.sin(b)/(R_E*np.cos(np.radians(d.Lat.values))))
        m = np.isfinite(lat_r) & (d.Range.values > 1)
        sp = np.nanstd(lat_r[m]) + np.nanstd(lon_r[m])
        if best is None or sp < best[0]: best = (sp, unit, float(np.median(lat_r[m])), float(np.median(lon_r[m])))
    REF["trajair"] = (round(best[2], 5), round(best[3], 5))
    return out, f"Range в {'морских милях' if best[1] == 1852 else 'км'}; приёмник {REF['trajair']}"


def read_eglc():
    d = pd.read_parquet(SRC["eglc"], columns=["timestamp", "altitude", "groundspeed", "latitude", "longitude",
                                              "track", "flight_id"])
    ts = (d.timestamp - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()
    return pd.DataFrame({"key": d.flight_id.astype(str), "ts": ts,
                         "lat": d.latitude, "lon": d.longitude, "z": d.altitude*FT, "v": d.groundspeed*KT,
                         "course": d.track}), "flight_id из источника"


def read_opensky():
    d = pd.read_csv(SRC["opensky_nrw"])
    return pd.DataFrame({"key": d.icao24.astype(str) + "_" + d.batch_num.astype(str), "ts": d.time.astype(float),
                         "lat": d.lat, "lon": d.lon, "z": np.nan, "v": np.nan, "course": np.nan}), \
           "высоты, скорости и курса в источнике нет; шаг 75 с"


# ── очистка и разбиение на траектории ──
def clean(df, name):
    st = {"точек в источнике": len(df)}
    df = df.dropna(subset=["ts", "lat", "lon"]).copy(); st["без координат/времени"] = st["точек в источнике"] - len(df)
    x, y = aeqd(df.lat.values, df.lon.values, *REF[name]); df["x"], df["y"] = x, y
    df = df.sort_values(["key", "ts"]).drop_duplicates(["key", "ts"], keep="last")
    st["повтор времени"] = st["точек в источнике"] - st["без координат/времени"] - len(df)
    n0 = len(df); g0 = df.groupby("key")                 # «застывшая» позиция: те же lat/lon, что у предыдущей точки
    stale = (g0.lat.shift() == df.lat) & (g0.lon.shift() == df.lon)  # (сообщение без нового положения) — первая остаётся
    df = df[~stale]; st["повтор положения (устаревшее сообщение)"] = n0 - len(df)
    n0 = len(df); df = df[~(df.v < V_GROUND)]; st["на земле (v < 15 м/с)"] = n0 - len(df)
    keep, n_jump, n_zjump = [], 0, 0
    for _, g in df.groupby("key", sort=False):
        a = g[["ts", "x", "y", "z"]].values; ok = np.ones(len(a), bool); last = 0
        for i in range(1, len(a)):
            dt = a[i, 0] - a[last, 0]
            if dt > GAP[name]: last = i; continue
            if np.hypot(a[i, 1] - a[last, 1], a[i, 2] - a[last, 2])/dt > V_JUMP: ok[i] = False; n_jump += 1; continue
            if np.isfinite(a[i, 3]) and np.isfinite(a[last, 3]) and abs(a[i, 3] - a[last, 3])/dt > Z_JUMP:
                ok[i] = False; n_zjump += 1; continue
            last = i
        keep.append(g[ok])
    df = pd.concat(keep); st["скачок положения (> 400 м/с)"] = n_jump; st["скачок высоты (> 100 м/с)"] = n_zjump
    seg = (df.groupby("key").ts.diff() > GAP[name]).astype(int).groupby(df.key).cumsum()
    df["tid"] = df.key + "#" + seg.astype(str)
    g = df.groupby("tid"); dur = g.ts.transform("max") - g.ts.transform("min"); n = g.ts.transform("size")
    good = (dur >= MIN_DUR) & (n >= MIN_PTS[name])
    st["короткие траектории (точек)"] = int((~good).sum()); st["коротких траекторий"] = int(df.tid[~good].nunique())
    df = df[good].copy()
    df["id"] = df.tid.astype("category").cat.codes + 1
    st["траекторий"] = int(df.id.nunique()); st["точек в результате"] = len(df)
    return df, st


def write_scenes(df, name):
    W = WINDOW[name]; t0 = np.floor(df.ts.min()/W)*W
    df["win"] = ((df.ts - t0)//W).astype(int)
    days = pd.to_datetime(df.ts, unit="s").dt.date
    test_days = set(sorted(days.unique())[-TEST_DAYS[name]:])
    df["split"] = np.where(days.isin(test_days), "test", "train")
    cnt = {"train": 0, "test": 0}; npts = {"train": 0, "test": 0}; ntr = {"train": 0, "test": 0}
    for sp in ("train", "test"): os.makedirs(os.path.join(OUT, name, sp), exist_ok=True)
    for w, g in df.groupby("win"):
        sp = g.split.mode()[0]
        c = g.groupby("id").ts.transform("size"); g = g[c >= MIN_PTS[name]]
        if g.empty: continue
        cnt[sp] += 1; npts[sp] += len(g); ntr[sp] += g.id.nunique()
        o = pd.DataFrame({"t": (g.ts - (t0 + w*W)).round(3), "id": g.id, "x": g.x.round(1), "y": g.y.round(1),
                          "z": g.z.round(1), "v": g.v.round(2), "course": g.course.round(1)}).sort_values(["t", "id"])
        o.to_csv(os.path.join(OUT, name, sp, f"{cnt[sp]:05d}.csv"), index=False, na_rep="")
    return cnt, npts, ntr, sorted(test_days)


def main():
    readers = {"trajair": read_trajair, "eglc": read_eglc, "opensky_nrw": read_opensky}
    for name, rd in readers.items():
        print(f"── {name} ──"); df, note = rd(); df, st = clean(df, name)
        dt = df.groupby("id").ts.diff().dropna()
        cnt, npts, ntr, tdays = write_scenes(df, name)
        L = [f"Набор: {name}. {note}.", f"Центр проекции (lat, lon): {REF[name]}",
             f"Сцена: {WINDOW[name]} с; новая траектория при разрыве > {GAP[name]} с; мин. {MIN_PTS[name]} точек и {MIN_DUR:.0f} с.",
             f"Шаг по времени внутри траекторий, с: медиана {dt.median():.2f}, 90 % ≤ {dt.quantile(.9):.2f}",
             f"Высота z, м: медиана {df.z.median():.0f}, макс {df.z.max():.0f}" if df.z.notna().any() else "Высоты нет.",
             f"Скорость v, м/с: медиана {df.v.median():.0f}, 99 % ≤ {df.v.quantile(.99):.0f}" if df.v.notna().any() else "Скорости нет.",
             "Очистка:"] + [f"  {k}: {v}" for k, v in st.items()] + [
             f"Сцен: train {cnt['train']}, test {cnt['test']}; точек: train {npts['train']}, test {npts['test']}; "
             f"кусков траекторий в сценах: train {ntr['train']}, test {ntr['test']}",
             f"Дни test: {', '.join(map(str, tdays))}",
             "Столбцы: t [с от начала сцены], id, x, y [м; x — восток, y — север], z [м], v [м/с], course [°]."]
        txt = "\n".join(L); print(txt)
        with open(os.path.join(OUT, name, "README.txt"), "w", encoding="utf-8") as f: f.write(txt + "\n")


if __name__ == "__main__":
    main()
