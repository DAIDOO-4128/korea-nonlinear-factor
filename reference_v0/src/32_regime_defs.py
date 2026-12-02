"""변동성 국면 정의별 시기 분포 비교 + 핵심 결과의 강건성 점검.

정의:
  roll120 : vol63 >= 직전 120개월 중앙값      (최초 설정)
  roll36  : vol63 >= 직전 36개월 중앙값       (최근 대비 변동성 확대)
  expand  : vol63 >= 1996년 이후 누적 중앙값
  full    : vol63 >= 전체 표본 중앙값         (임계값만 사후적)
  abs20   : vol63 >= 연 20%                 (고정 임계값)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROC, TAB = Path(sys.argv[1]), Path(sys.argv[2])
FEATS = {"mom_z": "모멘텀", "resvol_z": "잔차변동성", "liq_z": "유동성", "spec_trail": "직전1M 고유수익률"}
mk = pd.read_parquet(PROC / "market.parquet")
v = mk["vol63"]
defs = pd.DataFrame(
    {
        "roll120": v >= v.rolling(120, min_periods=36).median(),
        "roll36": v >= v.rolling(36, min_periods=24).median(),
        "expand": v >= v.expanding(min_periods=36).median(),
        "full": v >= v.median(),
        "abs20": v >= 0.20,
    }
)
p = pd.read_parquet(PROC / "preds.parquet")
p = p[p["spec_fwd"].notna()].copy()
p["w"] = np.sqrt(p["mcap"])
dates = np.sort(p["date"].unique())
defs = defs.loc[dates]
per = pd.cut(defs.index.year, [2000, 2005, 2010, 2015, 2020, 2027], labels=["01-05", "06-10", "11-15", "16-20", "21-26"])
print("고변동 개월 비중 (정의 x 시기)")
tab = defs.groupby(per, observed=True).mean().T
tab["전체"] = defs.mean()
print(tab.round(2).to_string())
print("vol63 분위: ", v.loc[dates].quantile([0.25, 0.5, 0.75]).round(3).to_dict())


def decile_table(key):
    d = p[["date", key, "spec_fwd", "w"]].dropna()
    d["q"] = d.groupby("date")[key].transform(lambda x: pd.qcut(x.rank(method="first"), 10, labels=False)) + 1
    d["rw"] = d["spec_fwd"] * d["w"]
    g = d.groupby(["date", "q"])[["rw", "w"]].sum()
    return (g["rw"] / g["w"]).unstack("q") * 100


def welch(a, b):
    return a.mean() - b.mean(), (a.mean() - b.mean()) / np.sqrt(a.var() / len(a) + b.var() / len(b))


sp = pd.read_csv(TAB / "decile_spread_monthly.csv", index_col=0, parse_dates=True) * 100
series = {"RF(롤링) 스프레드": sp["RF(롤링60M)"], "RF(누적) 스프레드": sp["RF(누적)"]}
for f, kr in FEATS.items():
    dt = decile_table(f)
    series[f"{kr} 곡률"] = (dt[1] + dt[10]) / 2 - (dt[5] + dt[6]) / 2
    series[f"{kr} D1"] = dt[1]
    series[f"{kr} D10"] = dt[10]
rows = []
for name, s in series.items():
    s = s.dropna()
    for dname in defs.columns:
        h = defs.loc[s.index, dname].to_numpy()
        d, t = welch(s[h], s[~h])
        rows.append(dict(measure=name, definition=dname, high=s[h].mean(), low=s[~h].mean(), diff=d, t=t, n_high=int(h.sum())))
rob = pd.DataFrame(rows)
rob.to_csv(TAB / "robustness_vol_regime_definitions.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 220)
print("\n고변동 - 저변동 차이 (월 %p)")
print(rob.pivot(index="measure", columns="definition", values="diff").round(2).to_string())
print("\nt-값")
print(rob.pivot(index="measure", columns="definition", values="t").round(2).to_string())
