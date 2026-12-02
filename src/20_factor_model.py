"""한국형 풀 팩터모형 추정 (Barra 방식 횡단면 회귀) -> data/processed/model_*.parquet, results/tables/f*.csv

스타일 팩터 (디스크립터 -> 합성):
  Size        ln(시총)
  MidCap      Size^3 을 Size 에 직교화 (비선형 사이즈)
  Beta        시장 베타
  ResVol      0.74 dastd + 0.16 cmra + 0.10 hsigma, Beta·Size 에 직교화
  Momentum    12-1개월 수익률
  STRev       직전 1개월 수익률
  Liquidity   0.35 stom + 0.35 stoq + 0.30 stoa, Size 에 직교화
  Value       B/P                     EarnYield  E/P            DivYield  배당/시총
  Profit      ROE                     Growth     0.5 이익성장 + 0.5 자본성장
  -- 확장(DART, 2016~): Leverage 부채/자산, SalesYield 매출/시총, OpProfit 영업이익/자산, Investment 0.5 매출성장 + 0.5 자산성장
표준화: 디스크립터를 3 MAD 로 윈저라이즈 -> 시총가중 평균 0, 동일가중 표준편차 1. 결측은 0(중립).
회귀: r(t+1) = 국가 + 업종 + 스타일, 가중치 sqrt(시총), 업종 팩터수익률의 시총가중 합 = 0 제약.
사용: python 20_factor_model.py <processed> <tables> [core|ext]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROC, TAB = Path(sys.argv[1]), Path(sys.argv[2])
MODE = sys.argv[3] if len(sys.argv) > 3 else "core"
TAB.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 220)

CORE = ["Size", "MidCap", "Beta", "ResVol", "Momentum", "STRev", "Liquidity", "Value", "EarnYield", "DivYield", "Profit", "Growth"]
EXT = ["Leverage", "SalesYield", "OpProfit", "Investment"]
STYLES = CORE + (EXT if MODE == "ext" else [])
START = "2016-06-30" if MODE == "ext" else "2002-01-01"

p = pd.read_parquet(PROC / "expo_price.parquet").merge(pd.read_parquet(PROC / "expo_fund.parquet"), on=["date", "code"], how="left")
sec = pd.read_parquet(PROC / "sector.parquet")
p = p.merge(sec[["date", "code", "sector"]], on=["date", "code"], how="left")
p = p[p["date"] >= START].reset_index(drop=True)
p = p[p.groupby("date")["sector"].transform(lambda x: x.notna().mean()) > 0.5].reset_index(drop=True)   # 업종 자료 있는 달만
p["sector"] = p["sector"].fillna("미분류")
print(f"[{MODE}] rows {len(p):,}  months {p['date'].nunique()}  {p['date'].min().date()} -> {p['date'].max().date()}")


def std_desc(x, w):
    """윈저라이즈(3 MAD) -> 시총가중 평균 0, 표준편차 1. 결측 유지."""
    x = x.astype(float).copy()
    ok = np.isfinite(x)
    if ok.sum() < 30:
        return np.full(len(x), np.nan)
    med = np.median(x[ok])
    mad = np.median(np.abs(x[ok] - med)) * 1.4826
    if mad > 0:
        x = np.clip(x, med - 3 * mad, med + 3 * mad)
    mu = np.sum(x[ok] * w[ok]) / np.sum(w[ok])
    sd = np.std(x[ok])
    return (x - mu) / sd if sd > 0 else np.full(len(x), np.nan)


def combine(parts, weights):
    """결측을 건너뛰는 가중 평균."""
    num = sum(np.nan_to_num(a) * wt for a, wt in zip(parts, weights))
    den = sum(np.isfinite(a) * wt for a, wt in zip(parts, weights))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def orth(y, X, w):
    """y 를 X(열 목록)에 회귀한 잔차. 가중치는 본 회귀와 같은 sqrt(시총)."""
    ok = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    A = np.column_stack([np.ones(ok.sum()), X[ok]])
    sw = np.sqrt(np.sqrt(w[ok]))
    b, *_ = np.linalg.lstsq(A * sw[:, None], y[ok] * sw, rcond=None)
    out = np.full(len(y), np.nan)
    out[ok] = y[ok] - A @ b
    return out


expo = np.full((len(p), len(STYLES)), np.nan)
for dt, g in p.groupby("date", sort=True):
    ix = g.index.to_numpy()
    w = g["mcap"].to_numpy()
    z = {c: std_desc(g[c].to_numpy(), w) for c in ["size", "beta", "dastd", "cmra", "hsigma", "mom", "strev", "stom", "stoq", "stoa",
                                                    "bp", "ep", "dy", "roe", "e_growth", "b_growth", "lev", "sp", "op_a", "s_growth", "a_growth"]}
    s = {}
    s["Size"] = z["size"]
    s["MidCap"] = std_desc(orth(z["size"] ** 3, z["size"][:, None], w), w)
    s["Beta"] = z["beta"]
    rv = std_desc(combine([z["dastd"], z["cmra"], z["hsigma"]], [0.74, 0.16, 0.10]), w)
    s["ResVol"] = std_desc(orth(rv, np.column_stack([z["beta"], z["size"]]), w), w)
    s["Momentum"] = z["mom"]
    s["STRev"] = z["strev"]
    lq = std_desc(combine([z["stom"], z["stoq"], z["stoa"]], [0.35, 0.35, 0.30]), w)
    s["Liquidity"] = std_desc(orth(lq, z["size"][:, None], w), w)
    s["Value"], s["EarnYield"], s["DivYield"], s["Profit"] = z["bp"], z["ep"], z["dy"], z["roe"]
    s["Growth"] = std_desc(combine([z["e_growth"], z["b_growth"]], [0.5, 0.5]), w)
    s["Leverage"], s["SalesYield"], s["OpProfit"] = z["lev"], z["sp"], z["op_a"]
    s["Investment"] = std_desc(combine([z["s_growth"], z["a_growth"]], [0.5, 0.5]), w)
    expo[ix] = np.column_stack([s[k] for k in STYLES])
cover = pd.DataFrame(np.isfinite(expo), columns=STYLES).groupby(p["date"].dt.year).mean()
print("\n스타일 익스포저 커버리지(연도별):")
print(cover.round(2).iloc[:: max(1, len(cover) // 9)].to_string())
for j, k in enumerate(STYLES):
    p[k] = np.nan_to_num(expo[:, j])                    # 결측 = 0 (중립)
    p[k + "_miss"] = ~np.isfinite(expo[:, j])

# ------------------------------------------------------------ 횡단면 회귀
fr, diag, spec = [], [], np.full(len(p), np.nan)
for dt, g in p.groupby("date", sort=True):
    g = g[g["fwd_ret"].notna()]
    if len(g) < 200:
        continue
    ind = g["sector"].where(g.groupby("sector")["code"].transform("size") >= 8, "기타")
    D = pd.get_dummies(ind, dtype=float)
    inds = list(D.columns)
    cap = g["mcap"].to_numpy()
    wj = (D.to_numpy() * cap[:, None]).sum(0)
    wj = wj / wj.sum()
    # 제약: sum_j wj f_j = 0  ->  마지막 업종을 나머지로 표현
    Rm = np.vstack([np.eye(len(inds) - 1), -wj[:-1] / wj[-1]])
    X = np.column_stack([np.ones(len(g)), D.to_numpy() @ Rm, g[STYLES].to_numpy()])
    y = g["fwd_ret"].to_numpy()
    wt = np.sqrt(cap)
    wt = wt / wt.sum()
    XtW = X.T * wt
    G = np.linalg.pinv(XtW @ X)
    b = G @ (XtW @ y)
    u = y - X @ b
    spec[g.index.to_numpy()] = u
    # Var(u_i) = c / w_i 가정 -> Var(b) = c (X'WX)^-1,  c 추정치 = sum(w u^2) / (n - k)
    c_hat = np.sum(wt * u**2) / max(len(g) - X.shape[1], 1)
    se = np.sqrt(np.clip(np.diag(G) * c_hat, 0, None))
    f_ind = Rm @ b[1 : len(inds)]
    ybar = np.sum(wt * y)
    r2 = 1 - np.sum(wt * u**2) / np.sum(wt * (y - ybar) ** 2)
    row = {"date": dt, "Country": b[0], **{f"IND_{n}": v for n, v in zip(inds, f_ind)}, **{k: b[len(inds) + i] for i, k in enumerate(STYLES)}}
    fr.append(row)
    diag.append({"date": dt, "n": len(g), "r2": r2, **{"t_" + k: (b[len(inds) + i] / se[len(inds) + i] if se[len(inds) + i] > 1e-10 else np.nan) for i, k in enumerate(STYLES)}})
fr = pd.DataFrame(fr).set_index("date")
diag = pd.DataFrame(diag).set_index("date")
p["spec_fwd"] = spec

# 표준화 고유수익률과 직전 고유수익률 이력
p["y_fwd"] = (p["spec_fwd"] / (p["hsigma"] / np.sqrt(12))).groupby(p["date"]).transform(lambda x: ((x - x.mean()) / x.std()).clip(-4, 4))
p = p.sort_values(["code", "date"])
gc = p.groupby("code")
mnum = p["date"].dt.year * 12 + p["date"].dt.month
for lag in range(1, 13):
    okl = (mnum - gc["date"].shift(lag).pipe(lambda d: d.dt.year * 12 + d.dt.month)) == lag
    p[f"sr_l{lag}"] = gc["y_fwd"].shift(lag).where(okl)                # lag=1: 이번 달 실현된 표준화 고유수익률
p["spec_1m"] = p["sr_l1"]
p["spec_3m"] = p[[f"sr_l{i}" for i in range(1, 4)]].mean(axis=1, skipna=False)
p["spec_12m"] = p[[f"sr_l{i}" for i in range(1, 13)]].mean(axis=1, skipna=False)
p = p.drop(columns=[f"sr_l{i}" for i in range(2, 13)]).sort_values(["date", "code"]).reset_index(drop=True)

p.to_parquet(PROC / f"model_panel_{MODE}.parquet")
fr.to_parquet(PROC / f"model_factor_returns_{MODE}.parquet")
diag.to_parquet(PROC / f"model_diag_{MODE}.parquet")

# ------------------------------------------------------------ 요약
n = len(fr)
tcols = ["t_" + k for k in STYLES]
summ = pd.DataFrame({
    "연수익률(%)": fr[STYLES].mean() * 1200,
    "연변동성(%)": fr[STYLES].std() * np.sqrt(12) * 100,
    "IR": fr[STYLES].mean() / fr[STYLES].std() * np.sqrt(12),
    "t(평균)": fr[STYLES].mean() / fr[STYLES].std() * np.sqrt(n),
    "평균|t|": diag[tcols].abs().mean().to_numpy(),
    "|t|>2 비율(%)": ((diag[tcols].abs() > 2).sum() / diag[tcols].notna().sum()).to_numpy() * 100,
})
summ.to_csv(TAB / f"f1_style_factor_summary_{MODE}.csv", encoding="utf-8-sig")
fr[STYLES].corr().to_csv(TAB / f"f2_factor_return_corr_{MODE}.csv", encoding="utf-8-sig")
fr.to_csv(TAB / f"f3_factor_returns_monthly_{MODE}.csv", encoding="utf-8-sig")
print(f"\n[{MODE}] 회귀 {n}개월, 평균 종목 수 {diag['n'].mean():.0f}, 평균 R² {diag['r2'].mean():.3f} (중앙값 {diag['r2'].median():.3f})")
print(summ.round(2).to_string())
print("\n국가 팩터: 연 %.1f%%, 변동성 %.1f%%" % (fr["Country"].mean() * 1200, fr["Country"].std() * np.sqrt(12) * 100))
ex = pd.DataFrame(p[STYLES].to_numpy(), columns=STYLES)
print("\n익스포저 상관(절댓값 상위):")
c = ex.corr().where(~np.eye(len(STYLES), dtype=bool)).stack()
print(c.reindex(c.abs().sort_values(ascending=False).index).iloc[::2].head(8).round(2).to_string())
vif = pd.Series(np.diag(np.linalg.inv(ex.corr().to_numpy())), index=STYLES)
vif.to_csv(TAB / f"f4_vif_{MODE}.csv", encoding="utf-8-sig")
print("\nVIF:", vif.round(2).to_dict())
print("\n표본:", p["y_fwd"].notna().sum(), "| spec_1m 유효:", p["spec_1m"].notna().mean().round(3), "| spec_12m 유효:", p["spec_12m"].notna().mean().round(3))
