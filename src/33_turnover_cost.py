"""회전율과 거래비용 민감도 (MSCI 글에 없는 검증) -> results/tables/t1_turnover_cost_<tag>.csv

각 신호의 상위 10%(매수)·하위 10%(매도) 포트폴리오(√시총 가중)의 월간 회전율을 구하고,
편도 거래비용 가정별로 비용 차감 후 스프레드를 계산한다.
  회전율 = 0.5 * sum|w_t - w_{t-1}|  (한 달에 교체되는 비중, 편도)
  월 비용 = 2 * 편도비용 * (매수쪽 회전율 + 매도쪽 회전율)
주의: 스프레드는 고유수익률 기준이며 공매도 비용·제약은 반영하지 않았다.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROC, TAB = Path(sys.argv[1]), Path(sys.argv[2])
TAG = sys.argv[3] if len(sys.argv) > 3 else "core_msci"
s = pd.read_parquet(PROC / f"surrogate_{TAG}.parquet", columns=["date", "code", "mcap", "spec_fwd", "ml", "rf", "lin"])
s = s[s["spec_fwd"].notna()].copy()
s["w0"] = np.sqrt(s["mcap"])
NAMES = {"ml": "ML 팩터(신경망)", "rf": "RF 대리모형", "lin": "선형(릿지)"}
COSTS = [0.0, 0.0015, 0.003, 0.005]          # 편도 0 / 0.15% / 0.30% / 0.50%
rows = []
for col, nm in NAMES.items():
    q = s.groupby("date")[col].transform(lambda x: pd.qcut(x.rank(method="first"), 10, labels=False)) + 1
    legs = {}
    for leg, k in (("long", 10), ("short", 1)):
        d = s[q == k].copy()
        d["w"] = d["w0"] / d.groupby("date")["w0"].transform("sum")
        W = d.pivot(index="date", columns="code", values="w").fillna(0.0)
        to = 0.5 * W.diff().abs().sum(axis=1).iloc[1:]
        ret = (d["w"] * d["spec_fwd"]).groupby(d["date"]).sum() * 100
        legs[leg] = (to, ret)
    gross = (legs["long"][1] - legs["short"][1]).iloc[1:]
    to_sum = legs["long"][0] + legs["short"][0]
    row = {"model": nm, "매수쪽 월 회전율(%)": legs["long"][0].mean() * 100, "매도쪽 월 회전율(%)": legs["short"][0].mean() * 100}
    for c in COSTS:
        net = gross - 2 * c * to_sum * 100
        row[f"스프레드 연율(%) 편도 {c * 100:.2f}%"] = net.mean() * 12
        row[f"IR 편도 {c * 100:.2f}%"] = net.mean() / net.std() * np.sqrt(12)
    row["손익분기 편도비용(%)"] = gross.mean() / (2 * to_sum.mean() * 100) * 100
    rows.append(row)
out = pd.DataFrame(rows).set_index("model")
out.to_csv(TAB / f"t1_turnover_cost_{TAG}.csv", encoding="utf-8-sig")
pd.set_option("display.width", 250)
print(out.round(2).T.to_string())
