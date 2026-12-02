"""신경망 ML 팩터를 직접 해석 (captum GradientSHAP) -> results/tables/k*.csv

MSCI는 블랙박스(신경망)를 직접 열지 않고 대리모형(랜덤포레스트)의 SHAP으로 설명했다.
여기서는 신경망 앙상블 자체에 SHAP 계열 기여도(GradientSHAP)를 계산해, 대리모형이 그린 반응 곡선이
신경망이 실제로 쓰는 곡선과 같은지 검증한다.

절차: 6개월마다 30_ml_factor.py 와 같은 설정으로 하위모형 18개를 다시 학습 -> 이후 6개월 종목에 대해
      앙상블 평균 예측의 변수별 기여도를 계산(기준선 = 같은 달 횡단면에서 뽑은 64종목 평균).
외부 라이브러리: captum (PyTorch 공식 해석 라이브러리, https://github.com/pytorch/captum)
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from captum.attr import GradientShap
from torch import nn

PROC, TAB = Path(sys.argv[1]), Path(sys.argv[2])
MODE = sys.argv[3] if len(sys.argv) > 3 else "core"
dev = torch.device("cuda")
torch.set_num_threads(2)
LOOKBACKS, SEEDS, STEP, START = [24, 30, 36, 48, 60, 72], [1, 2, 3], 6, "2007-02-01"
EPOCHS, BATCH, LR, WD, DROP = 12, 2048, 2e-3, 1e-3, 0.2

p = pd.read_parquet(PROC / f"model_panel_{MODE}.parquet")
STYLES = [c[:-5] for c in p.columns if c.endswith("_miss")]
FEATS = STYLES + ["spec_1m", "spec_3m", "spec_12m"]
p = p[p["spec_1m"].notna()].reset_index(drop=True)
for c in ["spec_3m", "spec_12m"]:
    p[c] = p[c].fillna(0.0)
months = np.sort(p["date"].unique())
d = p["date"].to_numpy()
X = torch.tensor(p[FEATS].to_numpy("float32"), device=dev)
y_np = p["y_fwd"].to_numpy("float32")
Y = torch.tensor(np.nan_to_num(y_np), device=dev)
has_y = ~np.isnan(y_np)
midx = {m: np.where(d == m)[0] for m in months}


def train(idx, seed):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(len(FEATS), 64), nn.SiLU(), nn.Dropout(DROP), nn.Linear(64, 32), nn.SiLU(), nn.Dropout(DROP),
                        nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WD)
    ix = torch.tensor(idx, device=dev)
    n = len(ix)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=EPOCHS * max(1, n // BATCH))
    g = torch.Generator(device=dev).manual_seed(seed)
    net.train()
    for _ in range(EPOCHS):
        perm = ix[torch.randperm(n, device=dev, generator=g)]
        for b in range(max(1, n // BATCH)):
            bi = perm[b * BATCH : (b + 1) * BATCH]
            loss = nn.functional.huber_loss(net(X[bi]).squeeze(1), Y[bi], delta=2.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
    return net.eval()


class Ensemble(nn.Module):
    def __init__(self, nets):
        super().__init__()
        self.nets = nn.ModuleList(nets)

    def forward(self, x):
        return torch.stack([n(x).squeeze(1) for n in self.nets]).mean(0)


attr = np.full((len(p), len(FEATS)), np.nan, "float32")
pred = np.full(len(p), np.nan, "float32")
i0 = int(np.searchsorted(months, np.datetime64(START)))
t0 = time.time()
for i in range(i0, len(months), STEP):
    nets = []
    for L in LOOKBACKS:
        if L > i:
            continue
        tr = np.concatenate([midx[m] for m in months[i - L : i]])
        tr = tr[has_y[tr]]
        nets += [train(tr, s * 1000 + L) for s in SEEDS]
    ens = Ensemble(nets).to(dev).eval()
    gs = GradientShap(ens)
    for m in months[i : i + STEP]:
        ix = midx[m]
        xt = X[torch.tensor(ix, device=dev)]
        gen = torch.Generator(device=dev).manual_seed(int(i))
        base = xt[torch.randperm(len(ix), device=dev, generator=gen)[:64]]
        a = gs.attribute(xt, baselines=base, n_samples=32, stdevs=0.0)
        attr[ix] = a.detach().cpu().numpy()
        with torch.no_grad():
            pred[ix] = ens(xt).cpu().numpy()
    print(f"{pd.Timestamp(months[i]).date()} nets={len(nets)} elapsed={time.time() - t0:.0f}s", flush=True)

ok = ~np.isnan(pred)
out = p.loc[ok, ["date", "code"] + FEATS].copy()
A = pd.DataFrame(attr[ok], columns=FEATS, index=out.index)
out["nn_pred"] = pred[ok]
for f in FEATS:
    out["attr_" + f] = A[f]
out.to_parquet(PROC / f"nn_attr_{MODE}.parquet")

# 중요도: 평균 |기여도| 비중
imp = A.abs().groupby(out["date"]).mean()
share = imp.div(imp.sum(1), axis=0) * 100
share.to_csv(TAB / f"k1_nn_attr_share_monthly_{MODE}.csv", encoding="utf-8-sig")
tot = share.mean().sort_values(ascending=False)
perm = pd.read_csv(TAB / f"g2_ml_feature_importance_{MODE}.csv", index_col=0)["share_pct"]
cmp_imp = pd.DataFrame({"GradientSHAP(%)": tot, "순열 중요도(%)": perm.reindex(tot.index)})
cmp_imp.to_csv(TAB / f"k2_nn_importance_compare_{MODE}.csv", encoding="utf-8-sig")
print("\n[신경망 직접 해석] 변수 중요도 비중")
print(cmp_imp.round(1).to_string())
print("두 방법의 순위상관:", round(cmp_imp.corr(method="spearman").iloc[0, 1], 3))

# 반응 곡선: 익스포저 구간별 평균 기여도
edges = np.arange(-2.5, 2.51, 0.25)
mid = (edges[:-1] + edges[1:]) / 2
rows = []
for f in FEATS:
    b = np.digitize(out[f].clip(-2.49, 2.49), edges) - 1
    g = pd.DataFrame({"b": b, "a": A[f].to_numpy()}).groupby("b")["a"].agg(["mean", "size"]).reset_index()
    g["x"], g["feature"] = mid[g["b"]], f
    rows.append(g)
dep = pd.concat(rows, ignore_index=True)
dep.to_csv(TAB / f"k3_nn_attr_dependence_{MODE}.csv", index=False, encoding="utf-8-sig")

# 대리모형 SHAP 곡선과 비교
res = []
for tag in (MODE, f"{MODE}_msci"):
    fpath = TAB / f"h7_shap_dependence_{tag}.csv"
    if not fpath.exists():
        continue
    rf = pd.read_csv(fpath)
    rf = rf[(rf["period"] == "전체") & (rf["n"] >= 200)]
    for f in rf["feature"].unique():
        a = dep[(dep["feature"] == f) & (dep["size"] >= 200)].set_index("x")["mean"]
        b = rf[rf["feature"] == f].set_index("x")["shap"]
        j = pd.concat([a, b], axis=1, keys=["nn", "rf"]).dropna()
        res.append(dict(surrogate=tag, feature=f, curve_corr=j["nn"].corr(j["rf"]), nn_range=j["nn"].max() - j["nn"].min(), rf_range=j["rf"].max() - j["rf"].min()))
res = pd.DataFrame(res)
res.to_csv(TAB / f"k4_curve_agreement_{MODE}.csv", index=False, encoding="utf-8-sig")
print("\n[곡선 일치도] 신경망 기여도 곡선 vs 대리모형 SHAP 곡선 (익스포저 구간 평균 기준 상관)")
print(res.round(3).to_string(index=False))
