"""모형 비교표: 신경망(기본/개선) x 입력(15개/4개) x 랜덤포레스트(15개/4개) x 선형 -> results/tables/m1_model_zoo.csv

같은 표본 외 구간·같은 종목에서 비교한다.
  spread  : 예측 10분위 고유수익률 스프레드(√시총 가중)
  factor  : 신호를 팩터모형에 추가 스타일로 넣었을 때의 팩터 수익률 (MSCI의 IR 측정 방식)
  turnover: 상·하위 10% 포트폴리오의 월 회전율 평균,  net30: 편도 0.30% 비용 차감 후 스프레드
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROC, TAB = Path(sys.argv[1]), Path(sys.argv[2])
pd.set_option("display.width", 250)
s = pd.read_parquet(PROC / "surrogate_core_msci.parquet")
STYLES = [c[:-5] for c in s.columns if c.endswith("_miss")]
s = s.rename(columns={"ml": "nn1_15", "rf": "rf_4"})
extra = {
    "rf_15": (PROC / "surrogate_core_all.parquet", "rf"),
    "nn2_15": (PROC / "ml_scores_v2_all.parquet", "ml_v2"),
    "nn2_4": (PROC / "ml_scores_v2_msci4.parquet", "ml_v2"),
}
for name, (path, col) in extra.items():
    if path.exists():
        s = s.merge(pd.read_parquet(path, columns=["date", "code", col]).rename(columns={col: name}), on=["date", "code"], how="left")
NAMES = {"nn1_15": "신경망 기본 · 입력 15", "nn2_15": "신경망 개선 · 입력 15", "nn2_4": "신경망 개선 · 입력 4", "rf_15": "랜덤포레스트 · 입력 15",
         "rf_4": "랜덤포레스트 · 입력 4", "lin": "선형(릿지) · 입력 15"}
sig = [k for k in NAMES if k in s.columns]
ev = s[s["spec_fwd"].notna()].dropna(subset=sig).copy()
ev["w"] = np.sqrt(ev["mcap"])
ev.to_parquet(PROC / "model_zoo_panel.parquet")
print(f"공통 표본: {ev['date'].min().date()} ~ {ev['date'].max().date()} ({ev['date'].nunique()}개월, {len(ev):,}행) | 모형 {len(sig)}개")


def decile_legs(col):
    q = ev.groupby("date")[col].transform(lambda x: pd.qcut(x.rank(method="first"), 10, labels=False)) + 1
    out = {}
    for leg, k in (("long", 10), ("short", 1)):
        d = ev[q == k].copy()
        d["wn"] = d["w"] / d.groupby("date")["w"].transform("sum")
        W = d.pivot(index="date", columns="code", values="wn").fillna(0.0)
        out[leg] = ((d["wn"] * d["spec_fwd"]).groupby(d["date"]).sum() * 100, 0.5 * W.diff().abs().sum(axis=1))
    return out


def factor_return(col):
    res = {}
    for dt, g in ev.groupby("date"):
        z = (g[col] - np.average(g[col], weights=g["mcap"])) / g[col].std()
        D = pd.get_dummies(g["sector"].where(g.groupby("sector")["code"].transform("size") >= 8, "기타"), dtype=float).to_numpy()
        Xm = np.column_stack([np.ones(len(g)), D, g[STYLES].to_numpy(), z.to_numpy()])
        sw = np.sqrt(g["w"].to_numpy())
        b, *_ = np.linalg.lstsq(Xm * sw[:, None], g["fwd_ret"].to_numpy() * sw, rcond=None)
        res[dt] = b[-1]
    return pd.Series(res) * 100


rows, spreads, frets = [], {}, {}
for col in sig:
    legs = decile_legs(col)
    sp = legs["long"][0] - legs["short"][0]
    to = (legs["long"][1] + legs["short"][1]).iloc[1:]
    net = sp.iloc[1:] - 2 * 0.003 * to * 100
    fr = factor_return(col)
    ic = ev.groupby("date").apply(lambda g: g[col].corr(g["y_fwd"], method="spearman"), include_groups=False)
    l5 = fr.index >= fr.index.max() - pd.DateOffset(years=5)
    rows.append({"모형": NAMES[col], "스프레드 연율(%)": sp.mean() * 12, "스프레드 IR": sp.mean() / sp.std() * np.sqrt(12), "팩터 IR": fr.mean() / fr.std() * np.sqrt(12),
                 "팩터 IR 최근5년": fr[l5].mean() / fr[l5].std() * np.sqrt(12), "IC": ic.mean(), "IC t": ic.mean() / ic.std() * np.sqrt(len(ic)),
                 "월 회전율 합(%)": to.mean() * 100, "비용 차감 스프레드(편도 0.30%)": net.mean() * 12})
    spreads[NAMES[col]], frets[NAMES[col]] = sp, fr
zoo = pd.DataFrame(rows).set_index("모형")
zoo.to_csv(TAB / "m1_model_zoo.csv", encoding="utf-8-sig")
pd.DataFrame(frets).to_csv(TAB / "m2_model_zoo_factor_returns.csv", encoding="utf-8-sig")
print(zoo.round(3).to_string())

print("\n짝비교 (10분위 스프레드 차이, 월 %p)")
pairs = [("nn2_15", "nn1_15"), ("nn2_4", "nn2_15"), ("rf_4", "rf_15"), ("rf_4", "nn2_4"), ("rf_15", "nn2_15"), ("rf_4", "nn2_15")]
tests = []
for a, b in pairs:
    if a in sig and b in sig:
        dsp = spreads[NAMES[a]] - spreads[NAMES[b]]
        dfr = frets[NAMES[a]] - frets[NAMES[b]]
        tests.append({"비교": f"{NAMES[a]}  -  {NAMES[b]}", "스프레드 차": dsp.mean(), "t": dsp.mean() / dsp.std() * np.sqrt(len(dsp)),
                      "팩터수익률 차": dfr.mean(), "t(팩터)": dfr.mean() / dfr.std() * np.sqrt(len(dfr))})
tests = pd.DataFrame(tests)
tests.to_csv(TAB / "m3_model_zoo_tests.csv", index=False, encoding="utf-8-sig")
print(tests.round(3).to_string(index=False))
c = ev.groupby("date")[sig].corr(method="spearman").groupby(level=1).mean().reindex(index=sig, columns=sig)
c.index, c.columns = [NAMES[k] for k in sig], [NAMES[k] for k in sig]
c.to_csv(TAB / "m4_model_zoo_rank_corr.csv", encoding="utf-8-sig")
print("\n예측 순위상관(월평균)")
print(c.round(2).to_string())
