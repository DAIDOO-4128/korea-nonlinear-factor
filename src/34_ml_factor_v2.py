"""개선 신경망 ML 팩터 (Gu·Kelly·Xiu 2020 방식) -> data/processed/ml_scores_v2_<fs>.parquet

기본 설정(30_ml_factor.py) 대비 바뀐 점:
  - 구조: ReLU + 배치 정규화, 후보 2종 (GKX NN3 = 32-16-8, 넓은 구조 = 64-32-16)
  - 규제: 가중치 L1 벌점 (후보 1e-5, 1e-4) + 모형별 행 부표집(80%)
  - 조기 종료: 학습 구간의 마지막 1/4(최소 6개월)을 검증 구간으로 떼어 검증 손실이 최소인 에폭을 찾음
  - 선택: 구조·L1 강도를 검증 손실로 선택(표본 외 성과를 보지 않음) -> 전체 구간에 그 에폭 수만큼 재학습
  - 앙상블: 학습 기간 6종 x 시드 8개 = 하위모형 48개
구현: 같은 구조의 모형 여러 개를 배치 행렬곱으로 묶어 GPU에서 한 번에 학습한다(GroupMLP).
참고: Gu, Kelly, Xiu (2020) "Empirical Asset Pricing via Machine Learning", RFS.
사용: python 34_ml_factor_v2.py <processed> <tables> <mode> <all|msci4> [max_refits]
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

PROC, TAB, MODE, FS = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4]
EXTRA = sys.argv[5:]
ATTR = "attr" in EXTRA            # 직접 해석(captum GradientSHAP)만 계산하고 점수 파일은 덮어쓰지 않는다
MAX_REFITS = next((int(a) for a in EXTRA if a.isdigit()), None)
dev = torch.device("cuda")
torch.set_num_threads(2)
LOOKBACKS, REFIT, MIN_HIST = [24, 30, 36, 48, 60, 72], 3, 36
ARCHS = {"NN3(32-16-8)": [32, 16, 8], "WIDE(64-32-16)": [64, 32, 16]}
L1S, VAL_SEEDS, FINAL_SEEDS = [1e-5, 1e-4], 3, 8
BATCH, LR, MAX_EPOCHS, PATIENCE, KEEP = 2048, 5e-3, 50, 4, 0.8

p = pd.read_parquet(PROC / f"model_panel_{MODE}.parquet")
STYLES = [c[:-5] for c in p.columns if c.endswith("_miss")]
FEATS = STYLES + ["spec_1m", "spec_3m", "spec_12m"] if FS == "all" else ["Momentum", "ResVol", "Liquidity", "spec_1m"]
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
print(f"[{MODE}/{FS}] rows {len(p):,} months {len(months)} feats {len(FEATS)}", flush=True)


class GroupMLP(nn.Module):
    """구조가 같은 MLP M개를 한 번에 계산. 출력 (M, B)."""

    def __init__(self, M, n_in, hidden, seed):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        sizes = [n_in] + hidden + [1]
        self.M = M
        self.W = nn.ParameterList([nn.Parameter(torch.randn(M, a, b, generator=g) * (2.0 / a) ** 0.5) for a, b in zip(sizes[:-1], sizes[1:])])
        self.b = nn.ParameterList([nn.Parameter(torch.zeros(M, 1, b)) for b in sizes[1:]])
        self.bn = nn.ModuleList([nn.BatchNorm1d(M * h) for h in hidden])

    def forward(self, x):
        h = x.unsqueeze(0).expand(self.M, -1, -1)
        B = x.shape[0]
        for k in range(len(self.W) - 1):
            h = torch.bmm(h, self.W[k]) + self.b[k]
            h = self.bn[k](h.permute(1, 0, 2).reshape(B, -1)).reshape(B, self.M, -1).permute(1, 0, 2)
            h = torch.relu(h)
        return (torch.bmm(h, self.W[-1]) + self.b[-1]).squeeze(2)

    def l1(self):
        return sum(w.abs().sum(dim=(1, 2)) for w in self.W)


def group_loss(net, ix):
    return nn.functional.huber_loss(net(X[ix]), Y[ix].unsqueeze(0).expand(net.M, -1), delta=2.0, reduction="none")   # (M, B)


def fit_group(tr, hidden, lambdas, seed, val=None, epochs=None):
    """val 이 있으면 조기 종료용 검증(최소 검증 손실과 그 에폭을 모형별로 반환), 없으면 epochs 만큼 학습."""
    M = len(lambdas)
    net = GroupMLP(M, len(FEATS), hidden, seed).to(dev)
    lam = torch.tensor(lambdas, device=dev)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    ix = torch.tensor(tr, device=dev)
    vx = torch.tensor(val, device=dev) if val is not None else None
    g = torch.Generator(device=dev).manual_seed(seed)
    best = torch.full((M,), float("inf"), device=dev)
    best_ep = torch.zeros(M, dtype=torch.long, device=dev)
    n = len(ix)
    for ep in range(1, (MAX_EPOCHS if val is not None else epochs) + 1):
        net.train()
        perm = ix[torch.randperm(n, device=dev, generator=g)]
        for b in range(0, n, BATCH):
            bi = perm[b : b + BATCH]
            if len(bi) < 64:
                continue
            keep = (torch.rand(M, len(bi), device=dev, generator=g) < KEEP).float()
            loss = ((group_loss(net, bi) * keep).sum(1) / keep.sum(1).clamp_min(1) + lam * net.l1()).sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if vx is not None:
            net.eval()
            with torch.no_grad():
                vl = group_loss(net, vx).mean(1)
            imp = vl < best - 1e-6
            best = torch.where(imp, vl, best)
            best_ep = torch.where(imp, torch.full_like(best_ep, ep), best_ep)
            if ep - int(best_ep.max()) >= PATIENCE:
                break
    net.eval()
    return (best.cpu().numpy(), best_ep.cpu().numpy()) if val is not None else net


class Ensemble(nn.Module):
    """하위모형 전체의 평균 예측 (기여도 계산용)."""

    def __init__(self, nets):
        super().__init__()
        self.nets = nn.ModuleList(nets)

    def forward(self, x):
        return torch.cat([n(x) for n in self.nets]).mean(0)


attr = np.full((len(p), len(FEATS)), np.nan, "float32") if ATTR else None


def zrow(v):
    return (v - v.mean(-1, keepdim=True)) / v.std(-1, keepdim=True).clamp_min(1e-8)


def ens_pred(nets, xt):
    return torch.cat([zrow(n(xt)) for n in nets]).mean(0)


score = np.full(len(p), np.nan, "float32")
imp_rows, log, nets, t0, n_refit = [], [], [], time.time(), 0
for i in range(MIN_HIST, len(months)):
    if (i - MIN_HIST) % REFIT == 0:
        if MAX_REFITS and n_refit >= MAX_REFITS:
            break
        n_refit += 1
        nets = []
        for L in LOOKBACKS:
            if L > i:
                continue
            nval = max(6, L // 4)
            tr = np.concatenate([midx[m] for m in months[i - L : i - nval]])
            va = np.concatenate([midx[m] for m in months[i - nval : i]])
            tr, va = tr[has_y[tr]], va[has_y[va]]
            cands = []
            for an, hidden in ARCHS.items():
                lambdas = [l for l in L1S for _ in range(VAL_SEEDS)]
                vl, ve = fit_group(tr, hidden, lambdas, seed=1000 * i + L, val=va)
                for k, l1 in enumerate(L1S):
                    sl = slice(k * VAL_SEEDS, (k + 1) * VAL_SEEDS)
                    cands.append((float(vl[sl].mean()), an, l1, int(np.median(ve[sl]))))
            vloss, an, l1, ep = min(cands)
            full = np.concatenate([tr, va])
            nets.append(fit_group(full, ARCHS[an], [l1] * FINAL_SEEDS, seed=7000 * i + L, epochs=max(ep, 2)))
            log.append(dict(date=months[i], lookback=L, arch=an, l1=l1, epochs=ep, val_loss=vloss))
    te = torch.tensor(midx[months[i]], device=dev)
    if ATTR:
        from captum.attr import GradientShap

        gg = torch.Generator(device=dev).manual_seed(int(i))
        xt = X[te]
        bl = xt[torch.randperm(len(te), device=dev, generator=gg)[:64]]
        a_ = GradientShap(Ensemble(nets).eval()).attribute(xt, baselines=bl, n_samples=32, stdevs=0.0)
        attr[midx[months[i]]] = a_.detach().cpu().numpy()
    with torch.no_grad():
        xt = X[te]
        base = ens_pred(nets, xt)
        score[midx[months[i]]] = zrow(base).cpu().numpy()
        row = {"date": months[i]}
        g = torch.Generator(device=dev).manual_seed(int(i))
        for j, f in enumerate(FEATS):
            xp = xt.clone()
            xp[:, j] = xt[torch.randperm(len(te), device=dev, generator=g), j]
            row[f] = float((ens_pred(nets, xp) - base).abs().mean())
        imp_rows.append(row)
    if (i - MIN_HIST) % 24 == 0:
        print(f"{pd.Timestamp(months[i]).date()} lookbacks={len(nets)} elapsed={time.time() - t0:.0f}s", flush=True)

p["ml_v2"] = score
out = p.loc[p["ml_v2"].notna(), ["date", "code", "ml_v2"]]
if MAX_REFITS:
    print(f"시험 실행: refits {n_refit}, 예측 {len(out)}행, {time.time() - t0:.0f}s")
    print(pd.DataFrame(log).to_string())
    sys.exit(0)
if ATTR:
    ok = ~np.isnan(attr[:, 0])
    A = pd.DataFrame(attr[ok], columns=FEATS)
    dts = p.loc[ok, "date"].to_numpy()
    sh = A.abs().groupby(dts).mean()
    sh = sh.div(sh.sum(1), axis=0) * 100
    sh.to_csv(TAB / f"k5_nn2_attr_share_monthly_{FS}.csv", encoding="utf-8-sig")
    edges = np.arange(-2.5, 2.51, 0.25)
    mid = (edges[:-1] + edges[1:]) / 2
    rows = []
    for f in FEATS:
        b = np.digitize(p.loc[ok, f].clip(-2.49, 2.49), edges) - 1
        g = pd.DataFrame({"b": b, "a": A[f].to_numpy()}).groupby("b")["a"].agg(["mean", "size"]).reset_index()
        g["x"], g["feature"] = mid[g["b"]], f
        rows.append(g)
    dep = pd.concat(rows, ignore_index=True)
    dep.to_csv(TAB / f"k6_nn2_attr_dependence_{FS}.csv", index=False, encoding="utf-8-sig")
    rf_tag = "core_msci" if FS == "msci4" else "core_all"
    rf = pd.read_csv(TAB / f"h7_shap_dependence_{rf_tag}.csv")
    rf = rf[(rf["period"] == "전체") & (rf["n"] >= 200)]
    res = []
    for f in FEATS:
        a = dep[(dep["feature"] == f) & (dep["size"] >= 200)].set_index("x")["mean"]
        b = rf[rf["feature"] == f].set_index("x")["shap"]
        j = pd.concat([a, b], axis=1, keys=["nn", "rf"]).dropna()
        if len(j) > 5:
            res.append(dict(feature=f, curve_corr=j["nn"].corr(j["rf"]), nn_range=j["nn"].max() - j["nn"].min(), rf_range=j["rf"].max() - j["rf"].min(),
                            nn_share=sh[f].mean()))
    res = pd.DataFrame(res)
    res.to_csv(TAB / f"k7_nn2_curve_agreement_{FS}.csv", index=False, encoding="utf-8-sig")
    print()
    print(f"[개선 신경망 직접 해석 / {FS}] 곡선 일치도(vs 랜덤포레스트 SHAP)와 기여 비중(%)  {time.time() - t0:.0f}s")
    print(res.round(3).to_string(index=False))
    sys.exit(0)
out.to_parquet(PROC / f"ml_scores_v2_{FS}.parquet")
imp = pd.DataFrame(imp_rows).set_index("date")
share = imp.div(imp.sum(1), axis=0).mean().sort_values(ascending=False) * 100
share.to_csv(TAB / f"g3_ml_v2_importance_{FS}.csv", encoding="utf-8-sig", header=["share_pct"])
lg = pd.DataFrame(log)
lg.to_csv(TAB / f"g4_ml_v2_selection_log_{FS}.csv", index=False, encoding="utf-8-sig")
print(f"\nOOS {out['date'].min().date()} -> {out['date'].max().date()} ({out['date'].nunique()}개월), {time.time() - t0:.0f}s")
print("선택된 구조:", lg["arch"].value_counts(normalize=True).round(2).to_dict(), "| L1:", lg["l1"].value_counts(normalize=True).round(2).to_dict(),
      "| 에폭 중앙값:", int(lg["epochs"].median()))
print("\n변수 중요도 비중(%):")
print(share.round(1).to_string())
ev = p[p["ml_v2"].notna() & p["spec_fwd"].notna()]
ic = ev.groupby("date").apply(lambda g: g["ml_v2"].corr(g["y_fwd"], method="spearman"), include_groups=False)
print(f"\nIC {ic.mean():.4f} (t={ic.mean() / ic.std() * np.sqrt(len(ic)):.1f})")
