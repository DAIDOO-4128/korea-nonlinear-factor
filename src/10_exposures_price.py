"""가격·거래 기반 디스크립터 (월말 기준) -> data/processed/expo_price.parquet, market.parquet

Barra 방식 디스크립터:
  size     ln(시가총액)
  beta     시총가중 시장수익률에 대한 252일 회귀 기울기
  dastd    일별 수익률 표준편차(252일, 반감기 42일 지수가중)
  cmra     12개월 누적 로그수익률의 최대-최소 범위
  hsigma   beta 회귀 잔차의 표준편차
  mom      t-252 ~ t-21 누적 로그수익률 (최근 1개월 제외)
  strev    최근 21일 누적 로그수익률
  stom/stoq/stoa  1/3/12개월 회전율 로그
부가: abn_turn(=stom-stoa), max1(1개월 최대 일수익률)
유니버스: KOSPI·KOSDAQ 보통주, 252일 중 200일 이상 관측, 최근 21일 중 15일 이상 거래,
         주가 1,000원 이상, 관리·투자주의환기 종목 제외, 시총 하위 30% 제외.
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAW, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
WIN, SKIP, MIN_OBS, HL = 252, 21, 200, 42

cols = ["Code", "Name", "Market", "Dept", "Close", "ChangesRatio", "Volume", "Amount", "Marcap", "Stocks", "Date"]
frames = []
for y in range(1995, 2027):
    d = pd.read_parquet(RAW / f"marcap-{y}.parquet", columns=cols)
    d["Code"] = d["Code"].astype(str).str.zfill(6)
    frames.append(d[d["Market"].astype(str).str.startswith(("KOSPI", "KOSDAQ"))])
df = pd.concat(frames, ignore_index=True)
del frames
df["Market"] = np.where(df["Market"].astype(str).str.startswith("KOSDAQ"), "KOSDAQ", "KOSPI")
bad = re.compile(r"스팩|기업인수|(?<!메)리츠|인프라|맥쿼리|유전|선박|하이골드|바다로|맵스리얼티|베트남개발|\d+호$|투자회사")
df = df[df["Code"].str[-1] == "0"]
df = df[~df["Name"].astype(str).str.contains(bad)]
df = df[~df["Dept"].astype(str).str.contains("SPAC")]
print("rows", len(df), "codes", df["Code"].nunique(), df["Date"].min().date(), "->", df["Date"].max().date())

dates = np.sort(df["Date"].unique())
codes = np.sort(df["Code"].unique())
di = pd.Index(dates).get_indexer(df["Date"])
ci = pd.Index(codes).get_indexer(df["Code"])
T, N = len(dates), len(codes)


def wide(col, dtype="float64"):
    a = np.full((T, N), np.nan, dtype=dtype)
    a[di, ci] = df[col].to_numpy(dtype=dtype)
    return a


ret = wide("ChangesRatio", "float32") / 100.0
mcap, close, vol, shares, amount = wide("Marcap"), wide("Close", "float32"), wide("Volume"), wide("Stocks"), wide("Amount")
flag = np.zeros((T, N), dtype=bool)
flag[di, ci] = df["Dept"].astype(str).str.contains("관리종목|투자주의환기").to_numpy()
is_kq = np.zeros((T, N), dtype=bool)
is_kq[di, ci] = (df["Market"] == "KOSDAQ").to_numpy()
names = df.groupby("Code")["Name"].last().reindex(codes).to_numpy()
del df

listed = ~np.isnan(close)
ret[listed.argmax(axis=0), np.arange(N)] = np.nan          # 상장 첫날(공모가 대비) 제외
ret = np.clip(ret, -0.95, 3.0)
with np.errstate(invalid="ignore", divide="ignore"):
    turn = np.where(shares > 0, vol / shares, np.nan)
traded = (vol > 0) & listed

w = np.vstack([np.full((1, N), np.nan), mcap[:-1]])
ok = ~np.isnan(ret) & ~np.isnan(w)
mkt = np.where(ok, ret * w, 0).sum(1) / np.where(ok, w, 0).sum(1).clip(min=1)
mkt[0] = 0.0

ds = pd.DatetimeIndex(dates)
ym = ds.year * 100 + ds.month
me = np.array([np.where(ym == m)[0][-1] for m in np.unique(ym)])
if ds[-1].day < 20:
    me = me[:-1]

logr = np.log1p(np.nan_to_num(ret, nan=0.0)).astype("float64")
cum = np.vstack([np.zeros((1, N)), np.cumsum(logr, axis=0)])
cum_turn = np.vstack([np.zeros((1, N)), np.cumsum(np.nan_to_num(turn), axis=0)])
cum_amt = np.vstack([np.zeros((1, N)), np.cumsum(np.nan_to_num(amount), axis=0)])
cum_traded = np.vstack([np.zeros((1, N)), np.cumsum(traded, axis=0)])
ew = 0.5 ** (np.arange(WIN)[::-1] / HL)                       # 최근일 가중치 1

rows = []
for k, t in enumerate(me):
    if t < WIN:
        continue
    R = ret[t - WIN + 1 : t + 1].astype("float64")
    m = mkt[t - WIN + 1 : t + 1]
    v = ~np.isnan(R)
    n = v.sum(0)
    R0 = np.where(v, R, 0.0)
    mm = np.where(v, m[:, None], 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        sr, sm = R0.sum(0), mm.sum(0)
        cov = (R0 * mm).sum(0) / n - (sr / n) * (sm / n)
        varm = (mm * mm).sum(0) / n - (sm / n) ** 2
        varr = (R0 * R0).sum(0) / n - (sr / n) ** 2
        beta = cov / varm
        hsigma = np.sqrt(np.clip(varr - beta * cov, 0, None)) * np.sqrt(252)
        W = np.where(v, ew[:, None], 0.0)
        ws = W.sum(0)
        mu = (W * R0).sum(0) / ws
        dastd = np.sqrt(np.clip((W * R0 * R0).sum(0) / ws - mu**2, 0, None)) * np.sqrt(252)
        Z = np.stack([cum[t + 1] - cum[t + 1 - 21 * j] for j in range(1, 13)])
        cmra = Z.max(0) - Z.min(0)
        mom = cum[t - SKIP + 1] - cum[t - WIN + 1]
        strev = cum[t + 1] - cum[t - SKIP + 1]
        stom = np.log(cum_turn[t + 1] - cum_turn[t - 20])
        stoq = np.log((cum_turn[t + 1] - cum_turn[t - 62]) / 3)
        stoa = np.log((cum_turn[t + 1] - cum_turn[t - 251]) / 12)
        r21 = np.where(np.isnan(ret[t - 20 : t + 1]), -1.0, ret[t - 20 : t + 1])
        max1 = r21.max(0)
        adv = (cum_amt[t + 1] - cum_amt[t - 62]) / 63          # 3개월 일평균 거래대금
    tr21 = cum_traded[t + 1] - cum_traded[t - 20]
    if k + 1 < len(me):
        t2 = me[k + 1]
        fwd = np.where((~np.isnan(ret[t + 1 : t2 + 1])).any(0), np.expm1(cum[t2 + 1] - cum[t + 1]), np.nan)
    else:
        fwd = np.full(N, np.nan)
    cand = (listed[t] & (n >= MIN_OBS) & (tr21 >= 15) & (close[t] >= 1000) & ~flag[t] & np.isfinite(stom) & np.isfinite(stoa)
            & np.isfinite(hsigma) & (hsigma > 0) & (mcap[t] > 0))
    idx = np.where(cand)[0]
    if len(idx) < 100:
        continue
    idx = idx[mcap[t, idx] >= np.quantile(mcap[t, idx], 0.30)]
    rows.append(pd.DataFrame(dict(
        date=ds[t], code=codes[idx], name=names[idx], kosdaq=is_kq[t, idx], mcap=mcap[t, idx], close=close[t, idx], adv=adv[idx],
        size=np.log(mcap[t, idx]), beta=beta[idx], dastd=dastd[idx], cmra=cmra[idx], hsigma=hsigma[idx], mom=mom[idx], strev=strev[idx],
        stom=stom[idx], stoq=stoq[idx], stoa=stoa[idx], abn_turn=(stom - stoa)[idx], max1=max1[idx], fwd_ret=fwd[idx])))
panel = pd.concat(rows, ignore_index=True)
panel.to_parquet(OUT / "expo_price.parquet")
print("panel rows", len(panel), "months", panel["date"].nunique(), panel["date"].min().date(), "->", panel["date"].max().date())
print(panel.groupby(panel["date"].dt.year)["code"].count().div(12).round(0).iloc[::4].to_string())

cum_m = np.concatenate([[0.0], np.cumsum(np.log1p(mkt))])
lvl = np.exp(cum_m[1:])
mk = []
for k, t in enumerate(me):
    if t < WIN:
        continue
    mk.append(dict(date=ds[t], vol21=mkt[t - 20 : t + 1].std() * np.sqrt(252), vol63=mkt[t - 62 : t + 1].std() * np.sqrt(252),
                   ret12=np.expm1(cum_m[t + 1] - cum_m[t - 251]), dd=lvl[t] / lvl[: t + 1].max() - 1,
                   mkt_fwd=np.expm1(cum_m[me[k + 1] + 1] - cum_m[t + 1]) if k + 1 < len(me) else np.nan, level=lvl[t]))
pd.DataFrame(mk).set_index("date").to_parquet(OUT / "market.parquet")
pd.DataFrame({"date": ds[me]}).to_csv(OUT / "month_ends.csv", index=False)
print(panel[["beta", "dastd", "cmra", "hsigma", "mom", "strev", "stom"]].describe().round(3).T.to_string())
