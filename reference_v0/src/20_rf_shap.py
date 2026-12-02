"""GPU 랜덤포레스트 대리모형 + SHAP (MSCI 방식 복제 + 국면 확장).

모형:
  rf      : 입력 4개(모멘텀·잔차변동성·유동성·직전 1개월 고유수익률), 직전 60개월 롤링 학습, 매월 재학습  <- MSCI 복제
  lin     : 같은 입력 4개의 선형회귀(롤링 60개월)                                                  <- 선형 벤치마크
  rf_exp  : 입력 4개, 누적(expanding) 학습, 매년 재학습
  rf_reg  : 입력 4개 + 국면변수 2개(시장 변동성 백분위, 시장 12개월 수익률), 누적 학습, 매년 재학습  <- 국면 확장
타깃: 다음 달 표준화 고유수익률(y_fwd). RF = 500 trees, depth 8 (MSCI 각주와 동일).
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

PROC = Path(sys.argv[1])
FEATS = ["mom_z", "resvol_z", "liq_z", "spec_trail"]
REG = ["vol_pct", "mkt_ret12"]
ROLL = 60

panel = pd.read_parquet(PROC / "panel.parquet")
market = pd.read_parquet(PROC / "market.parquet")
# 국면 변수(사전적으로 관측 가능): 63일 실현변동성의 직전 120개월 내 백분위, 시장 12개월 수익률
market["vol_pct"] = market["vol63"].rolling(120, min_periods=36).apply(lambda x: (x <= x[-1]).mean(), raw=True)
market["mkt_ret12"] = market["ret12"]
market.to_parquet(PROC / "market.parquet")
panel = panel.merge(market[REG], left_on="date", right_index=True, how="left")
panel = panel.dropna(subset=FEATS).reset_index(drop=True)
months = np.sort(panel["date"].unique())
print("rows", len(panel), "months", len(months), pd.Timestamp(months[0]).date(), "->", pd.Timestamp(months[-1]).date())

RF_PARAMS = dict(
    device="cuda",
    tree_method="hist",
    objective="reg:squarederror",
    num_parallel_tree=500,
    max_depth=8,
    learning_rate=1.0,
    subsample=0.632,
    colsample_bynode=0.5,
    min_child_weight=50,
    reg_lambda=1.0,
    max_bin=256,
    base_score=0.0,
    seed=7,
)


def fit_rf(X, y, params=RF_PARAMS):
    # 벤치마크(21_bench.py): 7만 행 학습은 CPU 2.8초 vs GPU 9.1초, 37만 행은 비슷 -> 학습은 CPU
    return xgb.train(dict(params, device="cpu"), xgb.DMatrix(X, label=y), num_boost_round=1)


def shap(bst, X):
    # TreeSHAP 은 GPU 가 약 34배 빠름 (5만 행: 1.8초 vs 62초)
    bst.set_param({"device": "cuda"})
    return bst.predict(xgb.DMatrix(X), pred_contribs=True)


date_arr = panel["date"].to_numpy()
Xall = panel[FEATS].to_numpy("float32")
Xreg = panel[FEATS + REG].to_numpy("float32")
yall = panel["y_fwd"].to_numpy("float32")
has_y = ~np.isnan(yall)
has_reg = ~np.isnan(Xreg).any(1)

out = {k: np.full(len(panel), np.nan, "float32") for k in ["pred_rf", "pred_lin", "pred_rf_exp", "pred_rf_reg"]}
shap_rf = np.full((len(panel), len(FEATS)), np.nan, "float32")
shap_reg = np.full((len(panel), len(FEATS) + len(REG)), np.nan, "float32")

t0 = time.time()
bst_exp = bst_reg = None
for i in range(ROLL, len(months)):
    t = months[i]
    te = date_arr == t
    # 학습 구간: 특성 시점 s 가 [t-60, t-1], 타깃(s+1월 고유수익률)은 t 시점에 모두 실현됨
    tr = (date_arr >= months[i - ROLL]) & (date_arr < t) & has_y
    bst = fit_rf(Xall[tr], yall[tr])
    c = shap(bst, Xall[te])
    shap_rf[te] = c[:, :-1]
    out["pred_rf"][te] = c.sum(1)

    A = np.column_stack([np.ones(tr.sum()), Xall[tr]])
    b, *_ = np.linalg.lstsq(A, yall[tr], rcond=None)
    out["pred_lin"][te] = b[0] + Xall[te] @ b[1:]

    if (i - ROLL) % 12 == 0:  # 누적 학습 모형은 매년 재학습
        tre = (date_arr < t) & has_y
        bst_exp = fit_rf(Xall[tre], yall[tre])
        trr = tre & has_reg
        bst_reg = fit_rf(Xreg[trr], yall[trr], dict(RF_PARAMS, colsample_bynode=0.5))
    out["pred_rf_exp"][te] = bst_exp.predict(xgb.DMatrix(Xall[te]))
    if has_reg[te].all():
        c2 = shap(bst_reg, Xreg[te])
        shap_reg[te] = c2[:, :-1]
        out["pred_rf_reg"][te] = c2.sum(1)
    if (i - ROLL) % 24 == 0:
        print(f"{pd.Timestamp(t).date()}  train={tr.sum():>6}  test={te.sum():>5}  elapsed={time.time() - t0:5.0f}s", flush=True)

for k, v in out.items():
    panel[k] = v
for j, f in enumerate(FEATS):
    panel["shap_" + f] = shap_rf[:, j]
for j, f in enumerate(FEATS + REG):
    panel["shapreg_" + f] = shap_reg[:, j]
panel = panel[panel["pred_rf"].notna()].reset_index(drop=True)
panel.to_parquet(PROC / "preds.parquet")
print("saved", len(panel), "rows;", panel["date"].min().date(), "->", panel["date"].max().date(), f"total {time.time() - t0:.0f}s")

# 최신 시점 모형으로 SHAP 상호작용 값(국면 x 팩터) 저장
last = months[-1]
te = (date_arr >= months[-36]) & has_reg
bst_reg.set_param({"device": "cuda"})
inter = bst_reg.predict(xgb.DMatrix(Xreg[te]), pred_interactions=True)
m = np.abs(inter[:, :-1, :-1]).mean(0)
pd.DataFrame(m, index=FEATS + REG, columns=FEATS + REG).to_csv(PROC / "shap_interactions_rf_reg.csv", encoding="utf-8-sig")
print(pd.DataFrame(m, index=FEATS + REG, columns=FEATS + REG).round(4))
