"""일별 marcap -> 월별 팩터 패널 (+ 거래 과열 지표).

과열 지표: abn_turn(1개월 회전율 / 12개월 평균 회전율의 로그), max1(직전 1개월 일수익률 최댓값),
          n_big(직전 1개월 +10% 이상 급등일 수), ret3(3개월 수익률), near_high(52주 고점 대비 로그 괴리)

산출물 (data/processed/):
  panel.parquet   종목-월 패널: 팩터 익스포저, 다음 달 수익률, 고유수익률(선형 팩터모형 잔차)
  market.parquet  월별 시장 지표(국면 정의용): 실현변동성, 12개월 수익률, 낙폭
  factor_returns.parquet  월별 선형 팩터 수익률

선형 팩터모형(Barra 방식 단순화): 매월 말 t의 익스포저로 t+1월 수익률을 횡단면 WLS 회귀
  r_{i,t+1} = 시장 + KOSDAQ더미 + 업종더미 + 사이즈 + 베타 + 모멘텀 + 잔차변동성 + 유동성 + 단기반전 + u_{i,t+1}
  가중치 = sqrt(시가총액). 잔차 u 가 고유수익률(specific return).
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(sys.argv[1])
IND = Path(sys.argv[2])
OUT = Path(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)

WIN = 252          # 베타/잔차변동성/모멘텀 창
SKIP = 21          # 모멘텀에서 건너뛰는 최근 1개월
MIN_OBS = 200      # 창 내 최소 관측일
STYLES = ["size", "beta", "mom", "resvol", "liq", "strev"]

# ---------------------------------------------------------------- 1. 일별 로드
cols = ["Code", "Name", "Market", "Dept", "Close", "ChangesRatio", "Volume", "Marcap", "Stocks", "Date"]
frames = []
for y in range(1995, 2027):
    d = pd.read_parquet(RAW / f"marcap-{y}.parquet", columns=cols)
    d["Code"] = d["Code"].astype(str).str.zfill(6)
    d = d[d["Market"].astype(str).str.startswith(("KOSPI", "KOSDAQ"))]
    frames.append(d)
df = pd.concat(frames, ignore_index=True)
del frames
df["Market"] = np.where(df["Market"].astype(str).str.startswith("KOSDAQ"), "KOSDAQ", "KOSPI")
print("daily rows:", len(df), df["Date"].min().date(), df["Date"].max().date())

# 보통주만: 코드 끝자리 0, 스팩·리츠·선박/인프라 펀드류 제외
bad = re.compile(r"스팩|기업인수|(?<!메)리츠|인프라|맥쿼리|유전|선박|하이골드|바다로|맵스리얼티|베트남개발|\d+호$|투자회사")
# (행 단위로 제외: 스팩 합병 후 사명이 바뀐 사업회사는 그 시점부터 편입)
df = df[df["Code"].str[-1] == "0"]
df = df[~df["Name"].astype(str).str.contains(bad)]
df = df[~df["Dept"].astype(str).str.contains("SPAC")]
print("common-stock codes:", df["Code"].nunique(), "rows:", len(df))

dates = np.sort(df["Date"].unique())
codes = np.sort(df["Code"].unique())
di = pd.Index(dates).get_indexer(df["Date"])
ci = pd.Index(codes).get_indexer(df["Code"])
T, N = len(dates), len(codes)


def wide(col, dtype="float32"):
    a = np.full((T, N), np.nan, dtype=dtype)
    a[di, ci] = df[col].to_numpy(dtype=dtype)
    return a


ret = wide("ChangesRatio") / 100.0
mcap = wide("Marcap", "float64")
close = wide("Close")
vol = wide("Volume", "float64")
shares = wide("Stocks", "float64")
flag = np.zeros((T, N), dtype=bool)  # 관리종목/투자주의환기
flag[di, ci] = df["Dept"].astype(str).str.contains("관리종목|투자주의환기").to_numpy()
is_kq = np.zeros((T, N), dtype=bool)
is_kq[di, ci] = (df["Market"] == "KOSDAQ").to_numpy()
names = df.groupby("Code")["Name"].last().reindex(codes).to_numpy()
del df

listed = ~np.isnan(close)
# 상장 첫 거래일 수익률은 공모가 대비(최대 +300%)이므로 제외
first_idx = listed.argmax(axis=0)
ret[first_idx, np.arange(N)] = np.nan
ret = np.clip(ret, -0.95, 3.0)
with np.errstate(invalid="ignore", divide="ignore"):
    turn = np.where(shares > 0, vol / shares, np.nan).astype("float32")
traded = (vol > 0) & listed
del shares

# 시가총액 가중 시장수익률 (전일 시총 가중)
w = np.vstack([np.full((1, N), np.nan), mcap[:-1]])
ok = ~np.isnan(ret) & ~np.isnan(w)
mkt = np.where(ok, ret * w, 0).sum(1) / np.where(ok, w, 0).sum(1).clip(min=1)
mkt[0] = 0.0
print("market ann. return %.1f%%, vol %.1f%%" % (100 * ((1 + mkt).prod() ** (252 / T) - 1), 100 * mkt.std() * np.sqrt(252)))

# ---------------------------------------------------------------- 2. 월말 익스포저
ds = pd.DatetimeIndex(dates)
ym = ds.year * 100 + ds.month
me_pos = np.array([np.where(ym == m)[0][-1] for m in np.unique(ym)])
if ds[-1].day < 20:  # 마지막 달이 미완성이면 제외
    me_pos = me_pos[:-1]
print("month-ends:", len(me_pos), ds[me_pos[0]].date(), "->", ds[me_pos[-1]].date())

logr = np.log1p(np.nan_to_num(ret, nan=0.0)).astype("float64")
cum = np.vstack([np.zeros((1, N)), np.cumsum(logr, axis=0)])           # cum[k] = sum logr[:k]
turn0 = np.nan_to_num(turn, nan=0.0).astype("float64")
cum_turn = np.vstack([np.zeros((1, N)), np.cumsum(turn0, axis=0)])
cum_traded = np.vstack([np.zeros((1, N)), np.cumsum(traded, axis=0)])

industry = pd.read_csv(IND, dtype=str).set_index("Code")["Industry"].reindex(codes).fillna("미분류").to_numpy()

rows = []
for k, t in enumerate(me_pos):
    if t < WIN:
        continue
    sl = slice(t - WIN + 1, t + 1)
    R = ret[sl].astype("float64")
    m = mkt[sl]
    v = ~np.isnan(R)
    n = v.sum(0)
    R0 = np.where(v, R, 0.0)
    mm = np.where(v, m[:, None], 0.0)
    sr, sm = R0.sum(0), mm.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        cov = (R0 * mm).sum(0) / n - (sr / n) * (sm / n)
        varm = (mm * mm).sum(0) / n - (sm / n) ** 2
        varr = (R0 * R0).sum(0) / n - (sr / n) ** 2
        beta = cov / varm
        resvol = np.sqrt(np.clip(varr - beta * cov, 0, None)) * np.sqrt(252)
        mom = cum[t - SKIP + 1] - cum[t - WIN + 1]
        strev = cum[t + 1] - cum[t - SKIP + 1]
        stom = np.log(cum_turn[t + 1] - cum_turn[t - 20])
        stoq = np.log((cum_turn[t + 1] - cum_turn[t - 62]) / 3)
        stoa = np.log((cum_turn[t + 1] - cum_turn[t - 251]) / 12)
        liq = 0.35 * stom + 0.35 * stoq + 0.30 * stoa
        r21 = np.where(np.isnan(ret[t - 20 : t + 1]), -1.0, ret[t - 20 : t + 1])
        max1 = r21.max(0)
        n_big = (r21 >= 0.10).sum(0)
        ret3 = cum[t + 1] - cum[t - 62]
        near_high = cum[t + 1] - cum[t - WIN + 2 : t + 2].max(0)
    tr21 = cum_traded[t + 1] - cum_traded[t - 20]

    # 다음 달 수익률 (상폐 시 마지막 거래일까지의 수익률)
    if k + 1 < len(me_pos):
        t2 = me_pos[k + 1]
        fwd = np.expm1(cum[t2 + 1] - cum[t + 1])
        has_fwd = (~np.isnan(ret[t + 1 : t2 + 1])).any(0)
        fwd = np.where(has_fwd, fwd, np.nan)
    else:
        fwd = np.full(N, np.nan)

    cand = (
        listed[t]
        & (n >= MIN_OBS)
        & (tr21 >= 15)
        & (close[t] >= 1000)
        & ~flag[t]
        & np.isfinite(liq)
        & np.isfinite(resvol)
        & (resvol > 0)
        & (mcap[t] > 0)
    )
    idx = np.where(cand)[0]
    if len(idx) < 100:
        continue
    cut = np.quantile(mcap[t, idx], 0.30)  # 시총 하위 30% 제외
    idx = idx[mcap[t, idx] >= cut]
    rows.append(
        pd.DataFrame(
            dict(
                date=ds[t],
                code=codes[idx],
                name=names[idx],
                kosdaq=is_kq[t, idx],
                industry=industry[idx],
                mcap=mcap[t, idx],
                size=np.log(mcap[t, idx]),
                beta=beta[idx],
                mom=mom[idx],
                resvol=resvol[idx],
                liq=liq[idx],
                strev=strev[idx],
                close=close[t, idx],
                stom=stom[idx],
                stoa=stoa[idx],
                abn_turn=(stom - stoa)[idx],
                max1=max1[idx],
                n_big=n_big[idx],
                ret3=ret3[idx],
                near_high=near_high[idx],
                fwd_ret=fwd[idx],
            )
        )
    )
panel = pd.concat(rows, ignore_index=True)
print("panel rows:", len(panel), "months:", panel["date"].nunique())
print(panel.groupby(panel["date"].dt.year)["code"].count().div(12).round(0).iloc[::3].to_string())


# ---------------------------------------------------------------- 3. 표준화 + 횡단면 회귀
def zscore(x):
    lo, hi = np.nanpercentile(x, [1, 99])
    x = np.clip(x, lo, hi)
    return (x - x.mean()) / x.std()


for s in STYLES:
    panel[s + "_z"] = panel.groupby("date")[s].transform(lambda x: zscore(x.to_numpy()))

fr_rows = []
spec = np.full(len(panel), np.nan)
for dt, g in panel.groupby("date", sort=True):
    g = g[g["fwd_ret"].notna()]
    if len(g) < 100:
        continue
    ind = g["industry"].where(g.groupby("industry")["code"].transform("size") >= 10, "기타")
    D = pd.get_dummies(ind, dtype=float)
    X = np.column_stack([np.ones(len(g)), g["kosdaq"].to_numpy(float), D.to_numpy(), g[[s + "_z" for s in STYLES]].to_numpy()])
    y = g["fwd_ret"].to_numpy()
    sw = np.sqrt(np.sqrt(g["mcap"].to_numpy()))  # sqrt(weight), weight = sqrt(mcap)
    b, *_ = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)
    u = y - X @ b
    spec[g.index.to_numpy()] = u
    fr_rows.append(dict(date=dt, n=len(g), **{s: b[-len(STYLES) + i] for i, s in enumerate(STYLES)}))
panel["spec_fwd"] = spec  # t+1월 고유수익률 (t 시점 행에 기록)
fr = pd.DataFrame(fr_rows).set_index("date")

# 표준화 고유수익률: 종목별 예상 고유위험(잔차변동성의 월 환산)으로 나눈 뒤 횡단면 z-score
monthly_sig = panel["resvol"] / np.sqrt(12)
raw = panel["spec_fwd"] / monthly_sig
panel["y_fwd"] = raw.groupby(panel["date"]).transform(lambda x: ((x - x.mean()) / x.std()).clip(-4, 4))
# 직전 1개월 표준화 고유수익률: 같은 종목의 전월 행에 기록된 y_fwd
panel = panel.sort_values(["code", "date"])
prev_date = panel.groupby("code")["date"].shift(1)
month_gap = (panel["date"].dt.year - prev_date.dt.year) * 12 + (panel["date"].dt.month - prev_date.dt.month)
panel["spec_trail"] = panel.groupby("code")["y_fwd"].shift(1).where(month_gap == 1)
panel["spec_trail_raw"] = panel.groupby("code")["spec_fwd"].shift(1).where(month_gap == 1)
panel = panel.sort_values(["date", "code"]).reset_index(drop=True)

# ---------------------------------------------------------------- 4. 시장 지표
mk = []
cum_m = np.concatenate([[0.0], np.cumsum(np.log1p(mkt))])
lvl = np.exp(cum_m[1:])
for k, t in enumerate(me_pos):
    if t < WIN:
        continue
    nxt = np.expm1(cum_m[me_pos[k + 1] + 1] - cum_m[t + 1]) if k + 1 < len(me_pos) else np.nan
    mk.append(
        dict(
            date=ds[t],
            vol21=mkt[t - 20 : t + 1].std() * np.sqrt(252),
            vol63=mkt[t - 62 : t + 1].std() * np.sqrt(252),
            ret12=np.expm1(cum_m[t + 1] - cum_m[t - 251]),
            ret6=np.expm1(cum_m[t + 1] - cum_m[t - 125]),
            dd=lvl[t] / lvl[: t + 1].max() - 1,
            mkt_fwd=nxt,
            level=lvl[t],
        )
    )
market = pd.DataFrame(mk).set_index("date")

panel.to_parquet(OUT / "panel.parquet")
market.to_parquet(OUT / "market.parquet")
fr.to_parquet(OUT / "factor_returns.parquet")

# ---------------------------------------------------------------- 5. 점검 출력
print("\n[factor returns] ann. mean %, t-stat")
print(pd.DataFrame({"ann%": fr[STYLES].mean() * 1200, "t": fr[STYLES].mean() / fr[STYLES].std() * np.sqrt(len(fr))}).round(2))
print("\n[panel] non-null share")
print(panel[["fwd_ret", "spec_fwd", "y_fwd", "spec_trail"]].notna().mean().round(3))
print("미분류 업종 비중:", round((panel["industry"] == "미분류").mean(), 3), "| 최근 5년:", round((panel[panel.date >= "2022"]["industry"] == "미분류").mean(), 3))
print(market.tail(3).round(3))
