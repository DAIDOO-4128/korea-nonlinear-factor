"""논문용 추가 그림 (산포도 포함) -> results/figures/fig14~17
  fig14  예측 10분위 수익률 막대 + 누적 10분위 스프레드          (MSCI Exhibit 1 형식)
  fig15  누적 팩터 수익률 + 월별 팩터 수익률 산포도               (MSCI Exhibit 2 형식)
  fig16  SHAP 값 대 익스포저 산포도, 두 시점                      (MSCI Exhibit 5 형식)
  fig17  두 모형 예측의 종목 단위 산포도 + 예측 분위별 실현 수익률
사용: python 41_paper_figures.py <processed> <tables> <figures> <titles.json>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from chartlib import LegacyCanvas, P, Panel, grid, scatter  # noqa: E402

PROC, TAB, FIG = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
T = json.loads(Path(sys.argv[4]).read_text(encoding="utf-8"))
SRC = "KRX 정보데이터시스템, FinanceData/marcap, 자체 계산"
FN = lambda k: f"{T.get('label', 'Figure')} {T.get('num', {}).get(k, k[1:])}."  # noqa: E731
KR = {"Momentum": "모멘텀", "ResVol": "잔차변동성", "Liquidity": "유동성", "spec_1m": "직전 1M 고유수익률"}
M = {"rf_4": ("랜덤포레스트 대리모형", P["crimson"]), "nn2_15": ("신경망 ML 팩터", P["navy"]), "lin": ("선형모형", P["gray_mid"])}


def yr(idx):
    idx = pd.DatetimeIndex(idx)
    return (idx.year + (idx.month - 0.5) / 12).to_numpy()


def lim(v, frac=0.1, zero=True):
    lo, hi = np.nanmin(v), np.nanmax(v)
    if zero:
        lo, hi = min(lo, 0), max(hi, 0)
    d = (hi - lo) * frac or 1
    return lo - d, hi + d


def yticks(x, step=3):
    a, b = int(np.ceil(x.min())), int(np.floor(x.max()))
    return [(float(v), str(v)) for v in range(a, b + 1, step)]


ev = pd.read_parquet(PROC / "model_zoo_panel.parquet")
period = f"{ev['date'].min():%Y.%m}~{ev['date'].max():%Y.%m}".replace(".0", ".")

# ------------------------------------------------------------------ fig14: 분위 막대 + 누적 스프레드
dec, cum = {}, {}
for k in M:
    q = ev.groupby("date")[k].transform(lambda x: pd.qcut(x.rank(method="first"), 10, labels=False)) + 1
    g = ev.assign(q=q, rw=ev["spec_fwd"] * ev["w"]).groupby(["date", "q"])[["rw", "w"]].sum()
    t = (g["rw"] / g["w"]).unstack("q") * 100
    dec[k], cum[k] = t.mean() * 12, (t[10] - t[1]).cumsum()
c = LegacyCanvas(height=820)
box = c.exhibit_frame(FN("f14"), T["f14"], "왼쪽: 예측 10분위별 다음 달 고유수익률(연율 %) · 오른쪽: 상위 10% − 하위 10% 스프레드의 누적 합(%)",
                      f"고유수익률 = 한국형 팩터모형 잔차. 분위 포트폴리오는 √시가총액 가중, 매월 재구성. 표본 외 {period}. 거래비용 미반영.", SRC)
pl, pr = grid((box[0], box[1], box[2] - 150, box[3] - 6), 1, 2, hgap=100)
qs = np.arange(1, 11)
pn = Panel(c, pl, (0.4, 10.6), lim(np.concatenate([dec[k].to_numpy() for k in M]), 0.12))
pn.title("분위별 연율 고유수익률")
pn.yaxis(fmt="{:+.0f}")
for j, k in enumerate(["lin", "nn2_15", "rf_4"]):
    pn.bars(qs, dec[k].to_numpy(), 7, M[k][1], offset=(j - 1) * 16)
pn.xaxis([(q, f"D{q}") for q in qs], size=11.5)
x = yr(cum["rf_4"].index)
pn = Panel(c, pr, (x.min() - 0.2, x.max() + 0.2), lim(np.concatenate([cum[k].to_numpy() for k in M]), 0.06))
pn.title("누적 10분위 스프레드")
pn.yaxis(fmt="{:+.0f}")
pn.xaxis(yticks(x, 4), size=11.5)
for k in ["lin", "nn2_15", "rf_4"]:
    pn.line(x, cum[k].to_numpy(), M[k][1], width=2.6 if k == "rf_4" else 2.2)
    pn.end_label(x.max(), cum[k].iloc[-1], f"{M[k][0]}", M[k][1], dx=8, size=12)
c.legend_row(box[0], box[1] - 22, [("bar", M[k][1], M[k][0]) for k in ["rf_4", "nn2_15", "lin"]])
c.save(FIG / "fig14_decile_and_cumspread.png")

# ------------------------------------------------------------------ fig15: 누적 팩터 수익률 + 산포도
fr = pd.read_csv(TAB / "m2_model_zoo_factor_returns.csv", index_col=0, parse_dates=True)
cols = {"rf_4": "랜덤포레스트 · 입력 4", "nn2_15": "신경망 개선 · 입력 15", "lin": "선형(릿지) · 입력 15"}
ir = {k: fr[v].mean() / fr[v].std() * np.sqrt(12) for k, v in cols.items()}
c = LegacyCanvas(height=820)
box = c.exhibit_frame(FN("f15"), T["f15"], "왼쪽: 각 신호를 팩터모형에 추가했을 때의 누적 팩터 수익률(%) · 오른쪽: 월별 팩터 수익률 산포도(%)",
                      f"팩터 수익률 = 기존 팩터와 함께 넣은 월별 다변량 횡단면 회귀의 계수. 괄호 = 정보비율. 표본 외 {period}.", SRC)
pl, pr = grid((box[0], box[1], box[2] - 170, box[3] - 22), 1, 2, hgap=210)
x = yr(fr.index)
cf = fr.cumsum()
pn = Panel(c, pl, (x.min() - 0.2, x.max() + 0.2), lim(cf[list(cols.values())].to_numpy(), 0.06))
pn.title("누적 팩터 수익률")
pn.yaxis(fmt="{:+.0f}")
pn.xaxis(yticks(x, 4), size=11.5)
ends = sorted([[cf[cols[k]].iloc[-1], k] for k in cols])
gap = (pn.ylim[1] - pn.ylim[0]) * 0.06
for i in range(1, len(ends)):
    if ends[i][0] - ends[i - 1][0] < gap:
        ends[i][0] = ends[i - 1][0] + gap
for k in ["lin", "nn2_15", "rf_4"]:
    pn.line(x, cf[cols[k]].to_numpy(), M[k][1], width=2.6 if k == "rf_4" else 2.2)
for v, k in ends:
    pn.end_label(x.max(), v, f"{M[k][0]} ({ir[k]:.2f})", M[k][1], dx=8, size=11.5)
a, b = fr[cols["nn2_15"]].to_numpy(), fr[cols["rf_4"]].to_numpy()
r = np.corrcoef(a, b)[0, 1]
mx = float(np.ceil(max(np.abs(a).max(), np.abs(b).max()) / 2) * 2)
side = min(pr[2] - pr[0], pr[3] - pr[1])
sq = (pr[0] + 90, pr[1], pr[0] + 90 + side, pr[1] + side)
pn = Panel(c, sq, (-mx, mx), (-mx, mx))
pn.title(f"월별 팩터 수익률 (상관 {r:.2f})")
pn.yaxis(ticks=list(np.linspace(-mx, mx, 5)), fmt="{:+.0f}")
pn.xaxis([(v, f"{v:+.0f}" if v else "0") for v in np.linspace(-mx, mx, 5)], size=11.5)
c.line([(pn.X(0), pn.y0), (pn.X(0), pn.y1)], color=P["axis"], width=1.2)
c.line([(pn.X(-mx), pn.Y(-mx)), (pn.X(mx), pn.Y(mx))], color=P["gray_mid"], width=1.2, dashed=(6, 4))
scatter(c, pn, a, b, P["crimson"], r=3.4, alpha=170)
pn.xlabel("신경망 ML 팩터")
c.text(sq[0] - 62, (sq[1] + sq[3]) / 2, "대리\n모형", size=12, color=P["sub"], anchor="mm")
c.save(FIG / "fig15_factor_return_and_scatter.png")

# ------------------------------------------------------------------ fig16: SHAP 산포도 (두 시점)
s = pd.read_parquet(PROC / "surrogate_core_msci.parquet", columns=["date", "code"] + list(KR) + ["shap_" + f for f in KR])
dts = np.sort(s["date"].unique())
pick = {lab: dts[dts <= np.datetime64(d)][-1] for lab, d in (("2010년 12월", "2010-12-31"), ("2025년 12월", "2025-12-31"))}
c = LegacyCanvas(height=920)
box = c.exhibit_frame(FN("f16"), T["f16"], "점 하나 = 종목 하나. 가로 = 변수의 익스포저(표준화 점수), 세로 = 그 변수가 예측에 기여한 크기(SHAP 값)",
                      "랜덤포레스트 대리모형(입력 4개, 직전 60개월 학습)의 두 시점 횡단면. 점이 직선에서 벗어나 휘어 있으면 비선형 효과, 같은 가로 위치에서 위아래로 퍼져 있으면 변수 간 상호작용. 세로축 범위 밖의 극단값 일부는 표시하지 않음.", SRC)
cols2 = [P["navy"], P["crimson"]]
c.legend_row(box[0], box[1] - 30, [("dot", col, lab) for (lab, _), col in zip(pick.items(), cols2)])
allv = np.concatenate([s.loc[s["date"].isin(list(pick.values())), "shap_" + f].to_numpy() for f in KR])
lo, hi = np.nanpercentile(allv, [0.3, 99.7])
yl = (lo - (hi - lo) * 0.08, hi + (hi - lo) * 0.08)
for f, pb in zip(KR, grid((box[0], box[1] + 4, box[2], box[3] + 10), 2, 2)):
    pn = Panel(c, pb, (-3.1, 3.1), yl)
    pn.title(KR[f])
    pn.yaxis(fmt="{:+.2f}", n=4, size=11.5)
    pn.xaxis([(v, f"{v:+d}" if v else "0") for v in (-3, -2, -1, 0, 1, 2, 3)], size=11.5)
    for (lab, d), col in zip(pick.items(), cols2):
        g = s[s["date"] == d]
        scatter(c, pn, g[f].to_numpy(), g["shap_" + f].to_numpy(), col, r=2.3, alpha=115)
c.save(FIG / "fig16_shap_scatter.png")

# ------------------------------------------------------------------ fig17: 예측 산포도 + 예측 분위별 실현
last = pick["2025년 12월"]
g = ev[ev["date"] == last]
z = lambda v: (v - v.mean()) / v.std()  # noqa: E731
a, b = z(g["nn2_15"]).clip(-4, 4).to_numpy(), z(g["rf_4"]).clip(-4, 4).to_numpy()
rr = np.corrcoef(g["nn2_15"].rank(), g["rf_4"].rank())[0, 1]
c = LegacyCanvas(height=820)
box = c.exhibit_frame(FN("f17"), T["f17"], "왼쪽: 2025년 12월 종목별 예측값(표준화) · 오른쪽: 예측값 50분위별 다음 달 실현 표준화 고유수익률(전 기간 평균)",
                      f"왼쪽 점 하나 = 종목 하나({len(g):,}종목). 오른쪽 점 하나 = 매월 예측값 순으로 나눈 50개 구간 중 하나의 전 기간 평균. 표본 외 {period}.", SRC)
pl, pr = grid((box[0], box[1], box[2], box[3] - 22), 1, 2, hgap=130)
side = min(pl[2] - pl[0], pl[3] - pl[1])
sq = (pl[0] + 40, pl[1], pl[0] + 40 + side, pl[1] + side)
pn = Panel(c, sq, (-4.2, 4.2), (-4.2, 4.2))
pn.title(f"종목별 예측: 신경망 대 대리모형 (순위상관 {rr:.2f})")
pn.yaxis(ticks=[-4, -2, 0, 2, 4], fmt="{:+.0f}")
pn.xaxis([(v, f"{v:+d}" if v else "0") for v in (-4, -2, 0, 2, 4)], size=11.5)
c.line([(pn.X(0), pn.y0), (pn.X(0), pn.y1)], color=P["axis"], width=1.2)
c.line([(pn.X(-4.2), pn.Y(-4.2)), (pn.X(4.2), pn.Y(4.2))], color=P["gray_mid"], width=1.2, dashed=(6, 4))
scatter(c, pn, a, b, P["crimson"], r=2.4, alpha=120)
pn.xlabel("신경망 ML 팩터 예측(표준화)")
c.text(sq[0] - 58, (sq[1] + sq[3]) / 2, "대리\n모형", size=12, color=P["sub"], anchor="mm")
cal = {}
for k in ("rf_4", "nn2_15"):
    q = ev.groupby("date")[k].transform(lambda x: pd.qcut(x.rank(method="first"), 50, labels=False)) + 1
    cal[k] = ev.assign(q=q).groupby("q")["y_fwd"].mean()
pn = Panel(c, (pr[0] + 30, pr[1], pr[2], pr[1] + side), (0, 51), lim(np.concatenate([v.to_numpy() for v in cal.values()]), 0.1))
pn.title("예측 50분위별 실현 수익률")
pn.yaxis(fmt="{:+.2f}", n=5)
pn.xaxis([(v, str(v)) for v in (1, 10, 20, 30, 40, 50)], size=11.5)
for k in ("nn2_15", "rf_4"):
    scatter(c, pn, cal[k].index.to_numpy(), cal[k].to_numpy(), M[k][1], r=4.2, alpha=220)
pn.xlabel("예측값 분위 (1 = 가장 낮음, 50 = 가장 높음)")
c.legend_row(pr[0] + 30, pr[1] - 58, [("dot", M[k][1], M[k][0]) for k in ("rf_4", "nn2_15")], size=12)
c.save(FIG / "fig17_prediction_scatter.png")
print("saved fig14~17 | 두 시점:", {k: str(pd.Timestamp(v).date()) for k, v in pick.items()}, "| 팩터수익률 상관", round(r, 3), "| 종목 순위상관", round(rr, 3))
