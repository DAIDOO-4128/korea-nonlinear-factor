"""ML 팩터 (MSCI 방식): 신경망 앙상블로 다음 달 표준화 고유수익률을 예측 -> data/processed/ml_scores_<mode>.parquet

입력: 스타일 팩터 익스포저 전부 + 직전 고유수익률(1·3·12개월)
하위모형 18개 = 학습 기간 6종(24·30·36·48·60·72개월) x 시드 3개  (MSCI: 2~6년 구간의 하위모형 18개)
분기마다 재학습, 예측은 매월. 각 하위모형 예측을 횡단면 표준화한 뒤 평균 -> ML 팩터 익스포저.
변수 중요도: 변수 하나를 같은 달 안에서 섞었을 때 앙상블 예측이 변하는 평균 크기(순열 중요도).
사용: python 30_ml_factor.py <processed> <tables> [core|ext]
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

PROC, TAB = Path(sys.argv[1]), Path(sys.argv[2])
MODE = sys.argv[3] if len(sys.argv) > 3 else "core"
dev = torch.device("cuda")
LOOKBACKS, SEEDS, REFIT, MIN_HIST = [24, 30, 36, 48, 60, 72], [1, 2, 3], 3, 36
EPOCHS, BATCH, LR, WD, DROP = 12, 2048, 2e-3, 1e-3, 0.2

p = pd.read_parquet(PROC / f"model_panel_{MODE}.parquet")
STYLES = [c[:-5] for c in p.columns if c.endswith("_miss")]
HIST = ["spec_1m", "spec_3m", "spec_12m"]
FEATS = STYLES + HIST
p = p[p["spec_1m"].notna()].reset_index(drop=True)
for c in HIST:
    p[c] = p[c].fillna(0.0)
months = np.sort(p["date"].unique())
d = p["date"].to_numpy()
X = torch.tensor(p[FEATS].to_numpy("float32"), device=dev)
y_np = p["y_fwd"].to_numpy("float32")
Y = torch.tensor(np.nan_to_num(y_np), device=dev)
has_y = ~np.isnan(y_np)
midx = {m: np.where(d == m)[0] for m in months}
print(f"[{MODE}] rows {len(p):,} months {len(months)} feats {len(FEATS)}: {FEATS}", flush=True)


def make_net(seed):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(len(FEATS), 64), nn.SiLU(), nn.Dropout(DROP), nn.Linear(64, 32), nn.SiLU(), nn.Dropout(DROP),
                         nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1)).to(dev)


def train(idx, seed):
    net = make_net(seed)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WD)
    ix = torch.tensor(idx, device=dev)
    n = len(ix)
    steps = EPOCHS * max(1, n // BATCH)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps)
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
    net.eval()
    return net


def zrow(v):
    return (v - v.mean()) / v.std().clamp_min(1e-8)


score = np.full(len(p), np.nan, "float32")
imp_rows, t0, nets, n_fit = [], time.time(), [], 0
for i in range(MIN_HIST, len(months)):
    if (i - MIN_HIST) % REFIT == 0:
        nets = []
        for L in LOOKBACKS:
            if L > i:
                continue
            tr = np.concatenate([midx[m] for m in months[i - L : i]])
            tr = tr[has_y[tr]]
            for s in SEEDS:
                nets.append(train(tr, s * 1000 + L))
                n_fit += 1
    te = torch.tensor(midx[months[i]], device=dev)
    with torch.no_grad():
        xt = X[te]
        base = torch.stack([zrow(net(xt).squeeze(1)) for net in nets]).mean(0)
        score[midx[months[i]]] = zrow(base).cpu().numpy()
        row = {"date": months[i], "n_models": len(nets)}
        g = torch.Generator(device=dev).manual_seed(int(i))
        for j, f in enumerate(FEATS):
            xp = xt.clone()
            xp[:, j] = xt[torch.randperm(len(te), device=dev, generator=g), j]
            pert = torch.stack([zrow(net(xp).squeeze(1)) for net in nets]).mean(0)
            row[f] = float((pert - base).abs().mean())
        imp_rows.append(row)
    if (i - MIN_HIST) % 24 == 0:
        print(f"{pd.Timestamp(months[i]).date()} models={len(nets)} fits={n_fit} elapsed={time.time() - t0:.0f}s", flush=True)

p["ml"] = score
out = p[p["ml"].notna()].reset_index(drop=True)
out.to_parquet(PROC / f"ml_scores_{MODE}.parquet")
imp = pd.DataFrame(imp_rows).set_index("date")
imp.to_csv(TAB / f"g1_ml_feature_importance_monthly_{MODE}.csv", encoding="utf-8-sig")
share = imp[FEATS].div(imp[FEATS].sum(1), axis=0).mean().sort_values(ascending=False) * 100
share.to_csv(TAB / f"g2_ml_feature_importance_{MODE}.csv", encoding="utf-8-sig", header=["share_pct"])
print(f"\nOOS {out['date'].min().date()} -> {out['date'].max().date()} ({out['date'].nunique()}개월), 학습 {n_fit}회, {time.time() - t0:.0f}s")
print("\n변수 중요도 비중(%):")
print(share.round(1).to_string())

# 간단 성과: 순위 IC, 10분위 스프레드(sqrt 시총 가중, 고유수익률)
ev = out[out["spec_fwd"].notna()].copy()
ev["w"] = np.sqrt(ev["mcap"])
ic = ev.groupby("date").apply(lambda g: g["ml"].corr(g["y_fwd"], method="spearman"), include_groups=False)
q = ev.groupby("date")["ml"].transform(lambda x: pd.qcut(x.rank(method="first"), 10, labels=False)) + 1
g = ev.assign(q=q, rw=ev["spec_fwd"] * ev["w"]).groupby(["date", "q"])[["rw", "w"]].sum()
dec = (g["rw"] / g["w"]).unstack("q") * 100
sp = dec[10] - dec[1]
print(f"\nIC {ic.mean():.4f} (t={ic.mean() / ic.std() * np.sqrt(len(ic)):.1f}) | 10분위 스프레드 연 {sp.mean() * 12:.1f}% IR {sp.mean() / sp.std() * np.sqrt(12):.2f} t={sp.mean() / sp.std() * np.sqrt(len(sp)):.1f}")
print("분위별 연율(%):", (dec.mean() * 12).round(1).to_dict())
