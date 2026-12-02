"""진단: (a) 선형모형 순위IC가 음수인 이유, (b) 국면 간 RF 성과 차이 검정, (c) SHAP 비중의 시간추세 통제."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROC, TAB = Path(sys.argv[1]), Path(sys.argv[2])
FEATS = ["mom_z", "resvol_z", "liq_z", "spec_trail"]
p = pd.read_parquet(PROC / "preds.parquet")
p = p[p["spec_fwd"].notna()]
reg = pd.read_csv(TAB / "regime_by_month.csv", index_col=0, parse_dates=True)

print("(a) 월별 순위상관 평균: 각 입력변수/예측 vs 다음 달 고유수익률")
rows = {}
for c in FEATS + ["pred_lin", "pred_rf"]:
    g = p.groupby("date")
    rows[c] = dict(
        rankIC_raw=g.apply(lambda d: d[c].corr(d["spec_fwd"], method="spearman"), include_groups=False).mean(),
        rankIC_std=g.apply(lambda d: d[c].corr(d["y_fwd"], method="spearman"), include_groups=False).mean(),
        pearson_std=g.apply(lambda d: d[c].corr(d["y_fwd"]), include_groups=False).mean(),
        pearson_raw=g.apply(lambda d: d[c].corr(d["spec_fwd"]), include_groups=False).mean(),
    )
print(pd.DataFrame(rows).T.round(4).to_string())
sk = p.groupby("date")["spec_fwd"].skew().mean()
print("고유수익률 횡단면 왜도 평균:", round(sk, 2), "| 중앙값 평균(월 %):", round(p.groupby("date")["spec_fwd"].median().mean() * 100, 3))
q = p.assign(rq=p.groupby("date")["resvol_z"].transform(lambda x: pd.qcut(x.rank(method="first"), 5, labels=False)) + 1)
print("잔차변동성 5분위별 고유수익률: 평균 / 중앙값 (월 %, 동일가중)")
print((q.groupby("rq")["spec_fwd"].agg(["mean", "median"]) * 100).round(2).T.to_string())

print("\n(b) RF(롤링) 10분위 스프레드의 국면 간 차이 (월 %p, Welch t)")
sp = pd.read_csv(TAB / "decile_spread_monthly.csv", index_col=0, parse_dates=True) * 100


def welch(a, b):
    return a.mean() - b.mean(), (a.mean() - b.mean()) / np.sqrt(a.var() / len(a) + b.var() / len(b))


out = []
for m in sp.columns:
    s = sp[m].dropna()
    r = reg.loc[s.index]
    for lab, col, a, b in [("고변동-저변동", "vol_reg", "고변동", "저변동"), ("하락-상승", "trend_reg", "하락", "상승"), ("후반-전반", "period", "후반(14-26)", "전반(01-13)")]:
        d, t = welch(s[(r[col] == a).to_numpy()], s[(r[col] == b).to_numpy()])
        out.append(dict(model=m, contrast=lab, diff=d, t=t))
    calm = (r["regime"] == "상승·저변동").to_numpy()
    d, t = welch(s[~calm], s[calm])
    out.append(dict(model=m, contrast="그 외-상승·저변동", diff=d, t=t))
out = pd.DataFrame(out)
out.to_csv(TAB / "spread_regime_tests.csv", index=False, encoding="utf-8-sig")
print(out.round(2).to_string(index=False))
for a, b in [("RF+국면변수(누적)", "RF(누적)"), ("RF(롤링60M)", "선형(롤링60M)"), ("RF(누적)", "RF(롤링60M)")]:
    d = (sp[a] - sp[b]).dropna()
    print(f"  짝비교 {a} - {b}: 월 {d.mean():+.3f}%p, t={d.mean() / d.std() * np.sqrt(len(d)):.2f}")
ic = pd.read_csv(TAB / "ic_monthly.csv", index_col=0, parse_dates=True)
d = (ic["RF+국면변수(누적)"] - ic["RF(누적)"]).dropna()
print(f"  IC 짝비교 RF+국면 - RF(누적): {d.mean():+.4f}, t={d.mean() / d.std() * np.sqrt(len(d)):.2f}")
print("  RF(롤링) 스프레드: 월평균 %.2f%%, t=%.2f, 양(+)인 달 비율 %.0f%%, 최악의 달 %.1f%%, 최대낙폭 %.1f%%p" % (
    sp["RF(롤링60M)"].mean(), sp["RF(롤링60M)"].mean() / sp["RF(롤링60M)"].std() * np.sqrt(len(sp)), (sp["RF(롤링60M)"] > 0).mean() * 100,
    sp["RF(롤링60M)"].min(), (sp["RF(롤링60M)"].cumsum() - sp["RF(롤링60M)"].cumsum().cummax()).min()))

print("\n(c) SHAP 비중: 고변동 더미 + 시간추세 회귀 (계수 = %p)")
sh = pd.read_csv(TAB / "shap_importance_share_monthly.csv", index_col=0, parse_dates=True) * 100
r = reg.loc[sh.index]
X = np.column_stack([np.ones(len(sh)), (r["vol_reg"] == "고변동").to_numpy(float), (r["trend_reg"] == "하락").to_numpy(float), np.arange(len(sh)) / 120])
res = []
for c in sh.columns:
    y = sh[c].to_numpy()
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ b
    # Newey-West(12) 표준오차
    L, n = 12, len(y)
    Xe = X * e[:, None]
    S = Xe.T @ Xe
    for l in range(1, L + 1):
        G = Xe[l:].T @ Xe[:-l]
        S += (1 - l / (L + 1)) * (G + G.T)
    XtXi = np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(XtXi @ S @ XtXi))
    res.append(dict(feature=c, 고변동=b[1], t_고변동=b[1] / se[1], 하락=b[2], t_하락=b[2] / se[2], 추세_10년당=b[3], t_추세=b[3] / se[3]))
res = pd.DataFrame(res)
res.to_csv(TAB / "shap_share_regression.csv", index=False, encoding="utf-8-sig")
print(res.round(2).to_string(index=False))
print("\n기간별 고변동 개월 비중:")
print(r.groupby(pd.cut(r.index.year, [2000, 2005, 2010, 2015, 2020, 2027], labels=["01-05", "06-10", "11-15", "16-20", "21-26"]), observed=True)["vol_reg"].apply(lambda x: (x == "고변동").mean()).round(2).to_string())
