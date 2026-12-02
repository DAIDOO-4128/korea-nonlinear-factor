"""RF 학습/SHAP 속도 벤치마크: GPU vs CPU, 표본 크기별."""
import sys
import time

import pandas as pd
import xgboost as xgb

p = pd.read_parquet(sys.argv[1] + "/panel.parquet").dropna(subset=["mom_z", "resvol_z", "liq_z", "spec_trail", "y_fwd"])
X = p[["mom_z", "resvol_z", "liq_z", "spec_trail"]].to_numpy("float32")
y = p["y_fwd"].to_numpy("float32")
base = dict(tree_method="hist", objective="reg:squarederror", num_parallel_tree=500, max_depth=8, learning_rate=1.0,
            subsample=0.632, colsample_bynode=0.5, min_child_weight=50, base_score=0.0, seed=7, max_bin=256)
for n in (70_000, len(X)):
    for dev in ("cuda", "cpu"):
        t = time.time()
        b = xgb.train({**base, "device": dev}, xgb.DMatrix(X[:n], label=y[:n]), num_boost_round=1)
        print(n, dev, "fit", round(time.time() - t, 1), "s", flush=True)
for dev in ("cuda", "cpu"):
    b.set_param({"device": dev})
    t = time.time()
    b.predict(xgb.DMatrix(X[:50_000]), pred_contribs=True)
    print(dev, "shap 50k rows", round(time.time() - t, 2), "s", flush=True)
    t = time.time()
    b.predict(xgb.DMatrix(X[:20_000]), pred_interactions=True)
    print(dev, "shap interactions 20k rows", round(time.time() - t, 2), "s", flush=True)
