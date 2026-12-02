"""국면별 비선형 팩터 효과 분석 -> results/tables/*.csv

국면(사전적, t 시점에 관측 가능 -> t+1월 성과에 적용):
  변동성: 시장 63일 실현변동성(연율)이 20% 이상이면 '고변동'  (고정 임계값. 다른 정의는 32_regime_defs.py 에서 강건성 점검)
  추세  : 시장 12개월 수익률 > 0 이면 '상승'
시기: 전반(2001-2013) / 후반(2014-2026) — 국면 효과와 구조 변화를 구분하기 위한 대조군
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROC = Path(sys.argv[1])
OUT = Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
FEATS = ["mom_z", "resvol_z", "liq_z", "spec_trail"]
KR = {"mom_z": "모멘텀", "resvol_z": "잔차변동성", "liq_z": "유동성", "spec_trail": "직전1M 고유수익률"}
MODELS = {"pred_rf": "RF(롤링60M)", "pred_lin": "선형(롤링60M)", "pred_rf_exp": "RF(누적)", "pred_rf_reg": "RF+국면변수(누적)"}

p = pd.read_parquet(PROC / "preds.parquet")
mk = pd.read_parquet(PROC / "market.parquet")
mk["vol_reg"] = np.where(mk["vol63"] >= 0.20, "고변동", "저변동")
mk["period"] = np.where(mk.index < "2014", "전반(01-13)", "후반(14-26)")
mk["trend_reg"] = np.where(mk["ret12"] > 0, "상승", "하락")
mk["regime"] = mk["trend_reg"] + "·" + mk["vol_reg"]
p = p.merge(mk[["vol_reg", "trend_reg", "regime", "period"]], left_on="date", right_index=True, how="left")
p = p[p["spec_fwd"].notna()].copy()
p["w"] = np.sqrt(p["mcap"])
dates = np.sort(p["date"].unique())
reg_m = mk.loc[dates, ["vol_reg", "trend_reg", "regime", "period", "vol63", "ret12", "vol_pct"]]
reg_m.to_csv(OUT / "regime_by_month.csv", encoding="utf-8-sig")
print("OOS months:", len(dates), pd.Timestamp(dates[0]).date(), "->", pd.Timestamp(dates[-1]).date())
print(reg_m["regime"].value_counts().to_string())


def wmean(x, w):
    return np.sum(x * w) / np.sum(w)


def decile_table(df, key, ret="spec_fwd", nq=10):
    """월별 x 분위별 sqrt-시총가중 평균 수익률."""
    d = df[["date", key, ret, "w"]].dropna()
    d["q"] = d.groupby("date")[key].transform(lambda x: pd.qcut(x.rank(method="first"), nq, labels=False)) + 1
    d["rw"] = d[ret] * d["w"]
    g = d.groupby(["date", "q"])[["rw", "w"]].sum()
    return (g["rw"] / g["w"]).unstack("q")


def stats(s):
    s = s.dropna()
    n = len(s)
    if n < 6:
        return dict(n=n, ann=np.nan, ir=np.nan, t=np.nan, hit=np.nan)
    return dict(n=n, ann=s.mean() * 12 * 100, ir=s.mean() / s.std() * np.sqrt(12), t=s.mean() / s.std() * np.sqrt(n), hit=(s > 0).mean())


# ------------------------------------------------------------ 1. 모형 성과
perf, spreads, ics, dec_avg = [], {}, {}, {}
for col, nm in MODELS.items():
    dt = decile_table(p, col)
    sp = dt[10] - dt[1]
    ic = p.dropna(subset=[col]).groupby("date").apply(lambda g: g[col].corr(g["spec_fwd"], method="spearman"), include_groups=False)
    spreads[nm], ics[nm] = sp, ic
    dec_avg[nm] = dt.mean() * 12 * 100
    for lab, mask in [
        ("전체", slice(None)),
        ("최근5년", sp.index >= sp.index.max() - pd.DateOffset(years=5)),
        *[(r, (reg_m.loc[sp.index, "regime"] == r).to_numpy()) for r in sorted(reg_m["regime"].unique())],
        *[(r, (reg_m.loc[sp.index, "vol_reg"] == r).to_numpy()) for r in ["저변동", "고변동"]],
        *[(r, (reg_m.loc[sp.index, "trend_reg"] == r).to_numpy()) for r in ["상승", "하락"]],
        *[(r, (reg_m.loc[sp.index, "period"] == r).to_numpy()) for r in ["전반(01-13)", "후반(14-26)"]],
    ]:
        s, i = sp[mask], ic.reindex(sp.index)[mask]
        perf.append(dict(model=nm, sample=lab, **stats(s), ic=i.mean(), ic_t=i.mean() / i.std() * np.sqrt(i.notna().sum())))
perf = pd.DataFrame(perf)
perf.to_csv(OUT / "model_performance.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(spreads).to_csv(OUT / "decile_spread_monthly.csv", encoding="utf-8-sig")
pd.DataFrame(ics).to_csv(OUT / "ic_monthly.csv", encoding="utf-8-sig")
pd.DataFrame(dec_avg).to_csv(OUT / "decile_avg_return.csv", encoding="utf-8-sig")
pd.set_option("display.width", 220)
print("\n[1] 모형 성과: 10분위 스프레드(연율 %, 고유수익률 기준)")
print(perf.pivot(index="sample", columns="model", values="ann").round(2).to_string())
print("\n    IR")
print(perf.pivot(index="sample", columns="model", values="ir").round(2).to_string())
print("\n    평균 순위IC")
print(perf.pivot(index="sample", columns="model", values="ic").round(4).to_string())
print("\n    10분위별 연율 고유수익률(%)")
print(pd.DataFrame(dec_avg).round(2).T.to_string())

# ------------------------------------------------------------ 2. SHAP 중요도
sh = p[["date"] + ["shap_" + f for f in FEATS]].copy()
imp = sh.set_index("date").abs().groupby("date").mean()
imp.columns = [KR[f] for f in FEATS]
share = imp.div(imp.sum(1), axis=0)
share.to_csv(OUT / "shap_importance_share_monthly.csv", encoding="utf-8-sig")
by_reg = share.join(reg_m["regime"]).groupby("regime").mean()
by_vol = share.join(reg_m["vol_reg"]).groupby("vol_reg").mean()
by_tr = share.join(reg_m["trend_reg"]).groupby("trend_reg").mean()
by_pd = share.join(reg_m["period"]).groupby("period").mean()
imp_reg = pd.concat([by_reg, by_vol, by_tr, by_pd])
imp_reg.to_csv(OUT / "shap_importance_by_regime.csv", encoding="utf-8-sig")
print("\n[2] SHAP 중요도 비중(%) — 기간별")
yr = share.groupby(pd.cut(share.index.year, [2000, 2005, 2010, 2015, 2020, 2027], labels=["01-05", "06-10", "11-15", "16-20", "21-26"]), observed=True).mean()
print((yr * 100).round(1).to_string())
print("\n    국면별")
print((imp_reg * 100).round(1).to_string())

# ------------------------------------------------------------ 3. SHAP 반응곡선(국면별)
edges = np.arange(-2.5, 2.51, 0.25)
mid = (edges[:-1] + edges[1:]) / 2
dep = []
for f in FEATS:
    x = p[f].clip(-2.49, 2.49)
    b = np.digitize(x, edges) - 1
    for regcol in ["regime", "vol_reg", "trend_reg", "period"]:
        g = p.assign(b=b).groupby([regcol, "b"])["shap_" + f].agg(["mean", "size"]).reset_index()
        g["x"] = mid[g["b"]]
        g["feature"], g["split"] = KR[f], regcol
        dep.append(g.rename(columns={regcol: "regime"}))
    g = p.assign(b=b).groupby("b")["shap_" + f].agg(["mean", "size"]).reset_index()
    g["x"], g["feature"], g["split"], g["regime"] = mid[g["b"]], KR[f], "all", "전체"
    dep.append(g)
dep = pd.concat(dep, ignore_index=True)
dep.to_csv(OUT / "shap_dependence_by_regime.csv", index=False, encoding="utf-8-sig")

# 스냅샷: 특정 시점의 반응곡선 (MSCI: 2000-12 vs 2025-12)
snap = []
for label, lo, hi in [("2001-2003", "2001", "2004"), ("2010-2012", "2010", "2013"), ("2024-2026", "2024", "2027")]:
    q = p[(p["date"] >= lo) & (p["date"] < hi)]
    for f in FEATS:
        b = np.digitize(q[f].clip(-2.49, 2.49), edges) - 1
        g = q.assign(b=b).groupby("b")["shap_" + f].mean().reset_index(name="mean")
        g["x"], g["feature"], g["period"] = mid[g["b"]], KR[f], label
        snap.append(g)
pd.concat(snap).to_csv(OUT / "shap_dependence_by_period.csv", index=False, encoding="utf-8-sig")

# ------------------------------------------------------------ 4. 모형과 무관한 검증: 팩터 10분위별 실현 고유수익률
mf_rows, mf_series = [], {}
for f in FEATS:
    dt = decile_table(p, f) * 100  # 월 %, sqrt-시총가중
    mf_series[f] = dt
    ls = dt[10] - dt[1]
    curv = (dt[1] + dt[10]) / 2 - (dt[5] + dt[6]) / 2  # +: U자형, -: 역U자형
    for split, col in [("all", None), ("regime", "regime"), ("vol", "vol_reg"), ("trend", "trend_reg"), ("period", "period")]:
        groups = [("전체", np.ones(len(dt), bool))] if col is None else [(r, (reg_m.loc[dt.index, col] == r).to_numpy()) for r in sorted(reg_m[col].unique())]
        for r, m in groups:
            d = dt[m]
            n = len(d)
            row = dict(feature=KR[f], split=split, regime=r, n=n)
            for q in range(1, 11):
                row[f"D{q}"] = d[q].mean()
            row["D10-D1"] = ls[m].mean()
            row["t(D10-D1)"] = ls[m].mean() / ls[m].std() * np.sqrt(n)
            row["curv"] = curv[m].mean()
            row["t(curv)"] = curv[m].mean() / curv[m].std() * np.sqrt(n)
            mf_rows.append(row)
mf = pd.DataFrame(mf_rows)
mf.to_csv(OUT / "modelfree_decile_specret_by_regime.csv", index=False, encoding="utf-8-sig")
print("\n[4] 팩터 10분위별 다음 달 고유수익률(월 %, sqrt-시총가중)")
show = mf[mf["split"].isin(["all", "vol", "trend", "period"])]
print(show[["feature", "regime", "n", "D1", "D2", "D5", "D6", "D9", "D10", "D10-D1", "t(D10-D1)", "curv", "t(curv)"]].round(2).to_string(index=False))
print("\n    4국면")
show = mf[mf["split"] == "regime"]
print(show[["feature", "regime", "n", "D1", "D2", "D5", "D6", "D9", "D10", "D10-D1", "t(D10-D1)", "curv", "t(curv)"]].round(2).to_string(index=False))


# 국면 간 차이 검정 (Welch t): 고변동 - 저변동, 하락 - 상승
def welch(a, b):
    a, b = a.dropna(), b.dropna()
    return (a.mean() - b.mean()), (a.mean() - b.mean()) / np.sqrt(a.var() / len(a) + b.var() / len(b))


tests = []
for f in FEATS:
    dt = mf_series[f]
    ls = dt[10] - dt[1]
    curv = (dt[1] + dt[10]) / 2 - (dt[5] + dt[6]) / 2
    for nm, s in [("D10-D1", ls), ("curv", curv), ("D10", dt[10]), ("D1", dt[1])]:
        for lab, col, a, b in [("고변동-저변동", "vol_reg", "고변동", "저변동"), ("하락-상승", "trend_reg", "하락", "상승"), ("후반-전반", "period", "후반(14-26)", "전반(01-13)")]:
            r = reg_m.loc[s.index, col]
            d, t = welch(s[(r == a).to_numpy()], s[(r == b).to_numpy()])
            tests.append(dict(feature=KR[f], measure=nm, contrast=lab, diff=d, t=t))
tests = pd.DataFrame(tests)
tests.to_csv(OUT / "regime_difference_tests.csv", index=False, encoding="utf-8-sig")
print("\n[5] 국면 간 차이 검정 (월 %p, Welch t)")
print(tests.pivot(index=["feature", "measure"], columns="contrast", values=["diff", "t"]).round(2).to_string())
