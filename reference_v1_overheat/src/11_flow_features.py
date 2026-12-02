"""투자자별 일별 순매수 -> 월별 수급 변수 (data/processed/flows_monthly.parquet).

변수 (모두 '발행주식수 대비 %', 일별 순매수수량/당일 상장주식수를 합산 -> 액면분할 영향 없음):
  ind_1m, frg_1m, org_1m : 월말 기준 직전 21거래일 누적 순매수
  ind_3m, frg_3m, org_3m : 직전 63거래일 누적 순매수
  ind_int_1m ...         : 직전 21거래일 순매수수량 / 거래량 (순매수 강도, -1~1)
  ind_m, frg_m, org_m    : 해당 달(월말 간) 순매수 — 사건 전후 추적용
  frg_ratio              : 월말 외국인 지분율(%)
주의: 네이버는 개인 순매수를 2009년 3월 말부터 제공(외국인·기관은 2005년 1월부터). 그 이전 구간의 ind_* 는 결측으로 둔다.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

FLOW_DIR, RAW, PROC = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
INV = ["ind", "frg", "org"]

# ------------------------------------------------------------ 일별 수급 로드
fl = []
for f in sorted(FLOW_DIR.glob("*.csv")):
    d = pd.read_csv(f, dtype={"date": str})
    if len(d):
        d["code"] = f.stem
        fl.append(d)
fl = pd.concat(fl, ignore_index=True)
fl["date"] = pd.to_datetime(fl["date"], format="%Y%m%d")
print("flow rows", len(fl), "codes", fl["code"].nunique(), fl["date"].min().date(), "->", fl["date"].max().date())

# ------------------------------------------------------------ 일별 상장주식수·거래량 (marcap)
mc = []
for y in range(2004, 2027):
    d = pd.read_parquet(RAW / f"marcap-{y}.parquet", columns=["Code", "Date", "Stocks", "Volume"])
    d["Code"] = d["Code"].astype(str).str.zfill(6)
    mc.append(d[d["Code"].isin(set(fl["code"]))])
mc = pd.concat(mc, ignore_index=True).rename(columns={"Code": "code", "Date": "date"})
df = mc.merge(fl, on=["code", "date"], how="left")
del mc, fl
chk = df.dropna(subset=["volume"])
print("거래량 일치율(네이버 vs marcap, 1% 이내):", round((np.abs(chk["volume"] - chk["Volume"]) <= 0.01 * chk["Volume"].clip(lower=1)).mean(), 4))
tot = df[INV].sum(axis=1, min_count=3)
print("개인+외국인+기관 합의 |합|/거래량 중앙값(기타법인 등 잔차):", round((tot.abs() / df["Volume"].where(df["Volume"] > 0)).median(), 4))

dates = np.sort(df["date"].unique())
codes = np.sort(df["code"].unique())
di = pd.Index(dates).get_indexer(df["date"])
ci = pd.Index(codes).get_indexer(df["code"])
T, N = len(dates), len(codes)


def wide(col):
    a = np.full((T, N), np.nan)
    a[di, ci] = df[col].to_numpy(float)
    return a


shares, volume = wide("Stocks"), wide("Volume")
has = ~np.isnan(wide("frg"))
has_ind = ~np.isnan(wide("ind"))
cum = {}
with np.errstate(invalid="ignore", divide="ignore"):
    for k in INV:
        q = wide(k)
        cum[k] = np.vstack([np.zeros((1, N)), np.cumsum(np.nan_to_num(q / shares * 100), axis=0)])     # % of shares
        cum[k + "_q"] = np.vstack([np.zeros((1, N)), np.cumsum(np.nan_to_num(q), axis=0)])             # 수량
cum_vol = np.vstack([np.zeros((1, N)), np.cumsum(np.nan_to_num(volume), axis=0)])
cum_has = np.vstack([np.zeros((1, N)), np.cumsum(has, axis=0)])
cum_has_ind = np.vstack([np.zeros((1, N)), np.cumsum(has_ind, axis=0)])
frg_ratio = pd.DataFrame(wide("frg_ratio")).ffill(limit=5).to_numpy()
del df

ds = pd.DatetimeIndex(dates)
ym = ds.year * 100 + ds.month
me = np.array([np.where(ym == m)[0][-1] for m in np.unique(ym)])
if ds[-1].day < 20:
    me = me[:-1]

rows = []
for k, t in enumerate(me):
    if t < 63:
        continue
    prev = me[k - 1]
    out = dict(date=ds[t], code=codes, n21=cum_has[t + 1] - cum_has[t - 20], n63=cum_has[t + 1] - cum_has[t - 62], frg_ratio=frg_ratio[t])
    v21 = cum_vol[t + 1] - cum_vol[t - 20]
    for i in INV:
        out[i + "_1m"] = cum[i][t + 1] - cum[i][t - 20]
        out[i + "_3m"] = cum[i][t + 1] - cum[i][t - 62]
        out[i + "_m"] = cum[i][t + 1] - cum[i][prev + 1]
        with np.errstate(invalid="ignore", divide="ignore"):
            out[i + "_int_1m"] = np.where(v21 > 0, (cum[i + "_q"][t + 1] - cum[i + "_q"][t - 20]) / v21, np.nan)
    out["n21_ind"] = cum_has_ind[t + 1] - cum_has_ind[t - 20]
    out["n63_ind"] = cum_has_ind[t + 1] - cum_has_ind[t - 62]
    out["nm_ind"] = cum_has_ind[t + 1] - cum_has_ind[prev + 1]
    d = pd.DataFrame(out)
    rows.append(d[d["n21"] >= 15])
fm = pd.concat(rows, ignore_index=True)
# 3개월 창은 수급 관측 50일 이상일 때만
fm.loc[fm["n63"] < 50, [i + "_3m" for i in INV]] = np.nan
fm.loc[fm["n21_ind"] < 15, ["ind_1m", "ind_int_1m"]] = np.nan
fm.loc[fm["n63_ind"] < 50, "ind_3m"] = np.nan
fm.loc[fm["nm_ind"] < 12, "ind_m"] = np.nan
fm["nonind_1m"] = -(fm["frg_1m"] + fm["org_1m"])  # 개인 순매수 대용치(외국인+기관 순매도)
fm.to_parquet(PROC / "flows_monthly.parquet")
print("monthly rows", len(fm), fm["date"].min().date(), "->", fm["date"].max().date())
print(fm[[i + s for i in INV for s in ("_1m", "_int_1m")]].describe(percentiles=[0.01, 0.1, 0.5, 0.9, 0.99]).round(3).T.to_string())

panel = pd.read_parquet(PROC / "panel.parquet", columns=["date", "code"])
panel = panel[panel["date"] >= fm["date"].min()]
cov = panel.merge(fm[["date", "code", "ind_1m"]], on=["date", "code"], how="left")
print("패널 대비 수급 커버리지(연도별):")
print(cov.groupby(cov["date"].dt.year)["ind_1m"].apply(lambda x: x.notna().mean()).round(3).to_string())
