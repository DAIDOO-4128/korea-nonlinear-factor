"""ML 팩터의 대리모형(랜덤포레스트) + SHAP -> results/tables/h*.csv, data/processed/surrogate_<mode>.parquet

절차 (MSCI와 동일):
  1) ML 팩터의 변수 중요도 상위 4개를 대리모형 입력으로 선택
  2) 랜덤포레스트(500그루, 깊이 8, 직전 60개월 롤링, 분기 재학습)로 다음 달 표준화 고유수익률 예측
  3) 대리모형이 ML 팩터를 얼마나 닮았는지(예측 상관), 성과(10분위 스프레드, 팩터모형에 추가했을 때 IR) 비교
  4) SHAP(GPU)으로 변수 기여 분해: 중요도 추이, 반응 곡선, 개별 종목 예시
비교 기준: 같은 입력 전체를 쓴 선형(릿지) 모형.
사용: python 31_surrogate_shap.py <processed> <tables> [core|ext]
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

PROC, TAB = Path(sys.argv[1]), Path(sys.argv[2])
MODE = sys.argv[3] if len(sys.argv) > 3 else "core"
VAR = sys.argv[4] if len(sys.argv) > 4 else "top4"      # top4: ML 중요도 상위 4개 / msci: MSCI가 쓴 입력 4개
TAG = MODE if VAR == "top4" else f"{MODE}_{VAR}"
pd.set_option("display.width", 220)
ROLL, REFIT, NTOP = 60, 3, 4
RF = dict(tree_method="hist", objective="reg:squarederror", num_parallel_tree=500, max_depth=8, learning_rate=1.0, subsample=0.632,
          colsample_bynode=0.5, min_child_weight=50, reg_lambda=1.0, max_bin=256, base_score=0.0, seed=7)

p = pd.read_parquet(PROC / f"ml_scores_{MODE}.parquet")
STYLES = [c[:-5] for c in p.columns if c.endswith("_miss")]
ALLF = STYLES + ["spec_1m", "spec_3m", "spec_12m"]
imp = pd.read_csv(TAB / f"g2_ml_feature_importance_{MODE}.csv", index_col=0)["share_pct"]
TOP = list(imp.index[:NTOP]) if VAR == "top4" else ALLF if VAR == "all" else ["Momentum", "ResVol", "Liquidity", "spec_1m"]
NTOP = len(TOP)
print(f"[{TAG}] 대리모형 입력: {TOP}  (ML 중요도 비중 합 {imp[TOP].sum():.0f}%)", flush=True)

full = pd.read_parquet(PROC / f"model_panel_{MODE}.parquet")
full = full[full["spec_1m"].notna()].reset_index(drop=True)
for c in ["spec_3m", "spec_12m"]:
    full[c] = full[c].fillna(0.0)
months = np.sort(full["date"].unique())
d = full["date"].to_numpy()
y = full["y_fwd"].to_numpy("float32")
has_y = ~np.isnan(y)
Xs, Xa = full[TOP].to_numpy("float32"), full[ALLF].to_numpy("float64")
pred_rf = np.full(len(full), np.nan, "float32")
pred_lin = np.full(len(full), np.nan, "float32")
shap = np.full((len(full), NTOP), np.nan, "float32")
oos_start = np.datetime64(p["date"].min())
t0, bst, beta = time.time(), None, None
for i in range(ROLL, len(months)):
    if months[i] < oos_start:
        continue
    te = d == months[i]
    if bst is None or (i - ROLL) % REFIT == 0:
        tr = (d >= months[i - ROLL]) & (d < months[i]) & has_y
        # 학습도 GPU에서 수행: 이 크기에서는 CPU(12코어 전부 사용)가 약 3배 빠르지만, CPU 부하를 피하려고 GPU로 돌린다
        bst = xgb.train(dict(RF, device="cuda", nthread=2), xgb.DMatrix(Xs[tr], label=y[tr], nthread=2), num_boost_round=1)
        A = np.column_stack([np.ones(tr.sum()), Xa[tr]])
        beta = np.linalg.solve(A.T @ A + 10.0 * np.eye(A.shape[1]), A.T @ y[tr])       # 릿지
    c = bst.predict(xgb.DMatrix(Xs[te]), pred_contribs=True)
    shap[te] = c[:, :-1]
    pred_rf[te] = c.sum(1)
    pred_lin[te] = beta[0] + Xa[te] @ beta[1:]
full["rf"], full["lin"] = pred_rf, pred_lin
for j, f in enumerate(TOP):
    full["shap_" + f] = shap[:, j]
s = full.merge(p[["date", "code", "ml"]], on=["date", "code"], how="inner")
s = s[s["rf"].notna()].reset_index(drop=True)
s.to_parquet(PROC / f"surrogate_{TAG}.parquet")
print(f"OOS {s['date'].min().date()} -> {s['date'].max().date()} ({s['date'].nunique()}개월)  {time.time() - t0:.0f}s", flush=True)

# ------------------------------------------------------------ 성과
ev = s[s["spec_fwd"].notna()].copy()
ev["w"] = np.sqrt(ev["mcap"])
SIG = {"ml": "ML 팩터(신경망 18개)", "rf": f"RF 대리모형(입력 {NTOP}개)", "lin": "선형(릿지, 전체 입력)"}


def decile(col):
    q = ev.groupby("date")[col].transform(lambda x: pd.qcut(x.rank(method="first"), 10, labels=False)) + 1
    g = ev.assign(q=q, rw=ev["spec_fwd"] * ev["w"]).groupby(["date", "q"])[["rw", "w"]].sum()
    return (g["rw"] / g["w"]).unstack("q") * 100


def factor_return(col):
    """신호를 표준화해 팩터모형에 추가 스타일로 넣었을 때의 월별 팩터 수익률."""
    out = {}
    for dt, g in ev.groupby("date"):
        z = (g[col] - np.average(g[col], weights=g["mcap"])) / g[col].std()
        D = pd.get_dummies(g["sector"].where(g.groupby("sector")["code"].transform("size") >= 8, "기타"), dtype=float).to_numpy()
        X = np.column_stack([np.ones(len(g)), D, g[STYLES].to_numpy(), z.to_numpy()])
        sw = np.sqrt(g["w"].to_numpy())
        b, *_ = np.linalg.lstsq(X * sw[:, None], g["fwd_ret"].to_numpy() * sw, rcond=None)
        out[dt] = b[-1]
    return pd.Series(out) * 100


perf, dec_tab, spreads, frets = [], {}, {}, {}
for col, nm in SIG.items():
    dt = decile(col)
    sp = dt[10] - dt[1]
    fr = factor_return(col)
    ic = ev.groupby("date").apply(lambda g: g[col].corr(g["y_fwd"], method="spearman"), include_groups=False)
    last5 = sp.index >= sp.index.max() - pd.DateOffset(years=5)
    perf.append(dict(model=nm, spread_ann=sp.mean() * 12, spread_ir=sp.mean() / sp.std() * np.sqrt(12), spread_t=sp.mean() / sp.std() * np.sqrt(len(sp)),
                     factor_ann=fr.mean() * 12, factor_ir=fr.mean() / fr.std() * np.sqrt(12), factor_ir_5y=fr[last5].mean() / fr[last5].std() * np.sqrt(12),
                     ic=ic.mean(), ic_t=ic.mean() / ic.std() * np.sqrt(len(ic))))
    dec_tab[nm], spreads[nm], frets[nm] = dt.mean() * 12, sp, fr
perf = pd.DataFrame(perf)
perf.to_csv(TAB / f"h1_performance_{TAG}.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(dec_tab).to_csv(TAB / f"h2_decile_returns_{TAG}.csv", encoding="utf-8-sig")
pd.DataFrame(spreads).to_csv(TAB / f"h3_spread_monthly_{TAG}.csv", encoding="utf-8-sig")
pd.DataFrame(frets).to_csv(TAB / f"h4_factor_returns_monthly_{TAG}.csv", encoding="utf-8-sig")
print("\n[성과] 스프레드 = 고유수익률 10분위(√시총 가중), factor = 팩터모형에 추가했을 때의 팩터 수익률")
print(perf.round(3).to_string(index=False))
print("\n분위별 연율 고유수익률(%)")
print(pd.DataFrame(dec_tab).round(1).T.to_string())
fid = ev.groupby("date").apply(lambda g: pd.Series({"rf~ml": g["rf"].corr(g["ml"], method="spearman"), "lin~ml": g["lin"].corr(g["ml"], method="spearman")}), include_groups=False).mean()
fcorr = pd.DataFrame(frets).corr()
print(f"\n[닮음] 횡단면 순위상관 평균: RF~ML {fid['rf~ml']:.3f}, 선형~ML {fid['lin~ml']:.3f} | 월별 팩터수익률 상관 RF~ML {fcorr.iloc[0, 1]:.3f}")
d_ = spreads[SIG["rf"]] - spreads[SIG["lin"]]
print("RF - 선형 스프레드: 월 %+.2f%%p (t=%.1f)" % (d_.mean(), d_.mean() / d_.std() * np.sqrt(len(d_))))
pd.Series({"rank_corr_rf_ml": fid["rf~ml"], "rank_corr_lin_ml": fid["lin~ml"], "factor_ret_corr_rf_ml": fcorr.iloc[0, 1]}).to_csv(TAB / f"h5_fidelity_{TAG}.csv", header=["value"], encoding="utf-8-sig")

# ------------------------------------------------------------ SHAP
sh = s.set_index("date")[["shap_" + f for f in TOP]].abs().groupby("date").mean()
sh.columns = TOP
share = sh.div(sh.sum(1), axis=0) * 100
share.to_csv(TAB / f"h6_shap_share_monthly_{TAG}.csv", encoding="utf-8-sig")
print("\n[SHAP] 중요도 비중(%) 기간별")
yrs = share.index.year
bins = pd.cut(yrs, [2000, 2010, 2015, 2020, 2027], labels=["~2010", "11-15", "16-20", "21-26"])
print(share.groupby(bins, observed=True).mean().round(1).to_string())

edges = np.arange(-2.5, 2.51, 0.25)
mid = (edges[:-1] + edges[1:]) / 2
rows = []
periods = {"전체": s["date"] > "1900", "전반": s["date"] < s["date"].quantile(0.5), "후반": s["date"] >= s["date"].quantile(0.5),
           "최근 3년": s["date"] >= s["date"].max() - pd.DateOffset(years=3)}
for f in TOP:
    b = np.digitize(s[f].clip(-2.49, 2.49), edges) - 1
    for pn, m in periods.items():
        g = s[m.to_numpy()].assign(b=b[m.to_numpy()]).groupby("b").agg(shap=("shap_" + f, "mean"), real=("y_fwd", "mean"), n=("code", "size")).reset_index()
        g["x"], g["feature"], g["period"] = mid[g["b"]], f, pn
        rows.append(g)
pd.concat(rows, ignore_index=True).to_csv(TAB / f"h7_shap_dependence_{TAG}.csv", index=False, encoding="utf-8-sig")

# 개별 종목 예시: 최근 월, 시총 상위 200 중 예측이 가장 낮은 종목과 가장 높은 종목
last = s[s["date"] == s["date"].max()].nlargest(200, "mcap")
ex = pd.concat([last.nsmallest(1, "rf"), last.nlargest(1, "rf")])
exr = []
for _, r in ex.iterrows():
    for f in TOP:
        exr.append(dict(date=r["date"].date(), code=r["code"], name=r["name"], pred=r["rf"], feature=f, exposure=r[f], shap=r["shap_" + f]))
pd.DataFrame(exr).to_csv(TAB / f"h8_shap_example_{TAG}.csv", index=False, encoding="utf-8-sig")
print("\n[SHAP 예시]")
print(pd.DataFrame(exr).round(3).to_string(index=False))
