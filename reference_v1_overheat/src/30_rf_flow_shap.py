"""수급 변수를 넣은 랜덤포레스트 + SHAP: 유동성의 비선형 효과가 수급으로 얼마나 옮겨 가는가.

  base : 모멘텀·잔차변동성·유동성·직전 1개월 고유수익률 (MSCI 대리모형과 동일한 입력 4개)
  flow : base + 개인 순매수·외국인 순매수(1M, 주식수 대비)·회전율 급증·최대 일수익률
학습: 직전 60개월 롤링, 분기마다 재학습(CPU). SHAP·상호작용 값: GPU.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

PROC, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
BASE = ["mom_z", "resvol_z", "liq_z", "spec_trail"]
EXTRA = ["ind_1m_z", "frg_1m_z", "abn_turn_z", "max1_z"]
FLOW = BASE + EXTRA
KR = {"mom_z": "모멘텀", "resvol_z": "잔차변동성", "liq_z": "유동성", "spec_trail": "직전1M 고유수익률",
      "ind_1m_z": "개인 순매수", "frg_1m_z": "외국인 순매수", "abn_turn_z": "회전율 급증", "max1_z": "최대 일수익률"}
ROLL, REFIT = 60, 3
PARAMS = dict(tree_method="hist", objective="reg:squarederror", num_parallel_tree=500, max_depth=8, learning_rate=1.0, subsample=0.632,
              colsample_bynode=0.5, min_child_weight=50, reg_lambda=1.0, max_bin=256, base_score=0.0, seed=7)

p = pd.read_parquet(PROC / "analysis_panel.parquet").dropna(subset=FLOW + ["y_fwd"]).reset_index(drop=True)
months = np.sort(p["date"].unique())
d = p["date"].to_numpy()
y = p["y_fwd"].to_numpy("float32")
X = {"base": p[BASE].to_numpy("float32"), "flow": p[FLOW].to_numpy("float32")}
pred = {k: np.full(len(p), np.nan, "float32") for k in X}
shap = {k: np.full((len(p), X[k].shape[1]), np.nan, "float32") for k in X}
inter_sum, inter_n = np.zeros((len(FLOW), len(FLOW))), 0
inter_liq_ind = np.full(len(p), np.nan, "float32")
t0 = time.time()
bst = {}
for i in range(ROLL, len(months)):
    te = d == months[i]
    if (i - ROLL) % REFIT == 0:
        tr = (d >= months[i - ROLL]) & (d < months[i])
        for k in X:
            bst[k] = xgb.train(dict(PARAMS, device="cpu"), xgb.DMatrix(X[k][tr], label=y[tr]), num_boost_round=1)
            bst[k].set_param({"device": "cuda"})
    for k in X:
        c = bst[k].predict(xgb.DMatrix(X[k][te]), pred_contribs=True)
        shap[k][te] = c[:, :-1]
        pred[k][te] = c.sum(1)
    it = bst["flow"].predict(xgb.DMatrix(X["flow"][te]), pred_interactions=True)[:, :-1, :-1]
    inter_sum += np.abs(it).sum(0)
    inter_n += te.sum()
    inter_liq_ind[te] = 2 * it[:, FLOW.index("liq_z"), FLOW.index("ind_1m_z")]
    if (i - ROLL) % 24 == 0:
        print(f"{pd.Timestamp(months[i]).date()} test={te.sum()} elapsed={time.time() - t0:.0f}s", flush=True)

for k in X:
    p["pred_" + k] = pred[k]
    for j, f in enumerate(BASE if k == "base" else FLOW):
        p[f"shap_{k}_{f}"] = shap[k][:, j]
p["inter_liq_ind"] = inter_liq_ind
p = p[p["pred_base"].notna()].reset_index(drop=True)
p.to_parquet(PROC / "preds_flow.parquet")
print("OOS", p["date"].min().date(), "->", p["date"].max().date(), p["date"].nunique(), "months", f"{time.time() - t0:.0f}s")

# ------------------------------------------------------------ 성과 비교
def decile_spread(col):
    q = p.groupby("date")[col].transform(lambda x: pd.qcut(x.rank(method="first"), 10, labels=False)) + 1
    g = p.assign(q=q, rw=p["r"] * p["w"]).groupby(["date", "q"])[["rw", "w"]].sum()
    t = (g["rw"] / g["w"]).unstack("q")
    return t


perf, sp = [], {}
for k in X:
    t = decile_spread("pred_" + k)
    s = t[10] - t[1]
    sp[k] = s
    ic = p.groupby("date").apply(lambda g: g["pred_" + k].corr(g["y_fwd"], method="spearman"), include_groups=False)
    perf.append(dict(model=k, ann_spread=s.mean() * 12, ir=s.mean() / s.std() * np.sqrt(12), t=s.mean() / s.std() * np.sqrt(len(s)),
                     d1=t[1].mean() * 12, d10=t[10].mean() * 12, ic_std=ic.mean()))
    t.mean().mul(12).to_frame(k).to_csv(OUT / f"m_decile_{k}.csv", encoding="utf-8-sig")
perf = pd.DataFrame(perf)
dd = sp["flow"] - sp["base"]
perf.to_csv(OUT / "m1_model_performance.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(sp).to_csv(OUT / "m1_spread_monthly.csv", encoding="utf-8-sig")
print("\n[M1] 성과 (연율 %, 고유수익률 10분위 스프레드)")
print(perf.round(3).to_string(index=False))
print("수급모형 - 기본모형: 월 %+.3f%%p, t=%.2f" % (dd.mean(), dd.mean() / dd.std() * np.sqrt(len(dd))))

# ------------------------------------------------------------ SHAP 중요도
imp = pd.DataFrame({k: pd.Series({KR[f]: p[f"shap_{k}_{f}"].abs().mean() for f in (BASE if k == "base" else FLOW)}) for k in X})
imp_share = imp / imp.sum() * 100
imp_share.to_csv(OUT / "m2_shap_importance.csv", encoding="utf-8-sig")
print("\n[M2] SHAP 중요도 비중 (%)")
print(imp_share.round(1).to_string())

# ------------------------------------------------------------ SHAP 반응곡선: 유동성(기본 vs 수급모형) + 추가 변수
edges = np.arange(-2.5, 2.51, 0.25)
mid = (edges[:-1] + edges[1:]) / 2
rows = []
for k in X:
    for f in (BASE if k == "base" else FLOW):
        b = np.digitize(p[f].clip(-2.49, 2.49), edges) - 1
        g = p.assign(b=b).groupby("b")[f"shap_{k}_{f}"].agg(["mean", "size"]).reset_index()
        g["x"], g["feature"], g["model"] = mid[g["b"]], KR[f], k
        rows.append(g)
dep = pd.concat(rows, ignore_index=True)
dep.to_csv(OUT / "m3_shap_dependence.csv", index=False, encoding="utf-8-sig")
liq = dep[dep["feature"] == "유동성"].pivot(index="x", columns="model", values="mean")
print("\n[M3] 유동성 SHAP 반응곡선: 기본 vs 수급모형")
print(liq.round(3).T.to_string())

# ------------------------------------------------------------ 상호작용
M = pd.DataFrame(inter_sum / inter_n, index=[KR[f] for f in FLOW], columns=[KR[f] for f in FLOW])
M.to_csv(OUT / "m4_shap_interactions.csv", encoding="utf-8-sig")
off = M.where(~np.eye(len(M), dtype=bool)).stack().sort_values(ascending=False)
print("\n[M4] 평균 |SHAP 상호작용| 상위 쌍")
print((off[::2] * 2).head(8).round(4).to_string())

# 유동성 x 개인 순매수 2차원: 예측값과 실현값
p["lb"] = pd.cut(p["liq_z"], [-9, -1.5, -0.75, 0, 0.75, 1.5, 9], labels=["<-1.5", "-1.5~-0.75", "-0.75~0", "0~0.75", "0.75~1.5", ">1.5"])
p["ib"] = pd.cut(p["ind_1m_z"], [-9, -1, -0.25, 0.25, 1, 9], labels=["강한 순매도", "순매도", "중립", "순매수", "강한 순매수"])
g = p.groupby(["ib", "lb"], observed=True)
grid = pd.DataFrame({"pred": g["pred_flow"].mean(), "inter": g["inter_liq_ind"].mean(), "real": g["r"].mean(), "n": g.size()}).reset_index()
grid.to_csv(OUT / "m5_liq_x_retail_grid.csv", index=False, encoding="utf-8-sig")
print("\n[M5] 유동성(열) x 개인 순매수(행): 수급모형 예측값(표준화 고유수익률)")
print(grid.pivot(index="ib", columns="lb", values="pred").round(3).to_string())
print("     실현 고유수익률(월 %, 동일가중)")
print(grid.pivot(index="ib", columns="lb", values="real").round(2).to_string())
print("     관측 수")
print(grid.pivot(index="ib", columns="lb", values="n").to_string())
