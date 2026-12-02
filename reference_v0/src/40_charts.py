"""결과 차트 (results/figures/*.png). 제목(TITLES)은 결과 확인 후 결론형으로 기입."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from chartlib import LegacyCanvas, P, Panel, grid, nice_ticks  # noqa: E402

TAB = Path(sys.argv[1])
FIG = Path(sys.argv[2])
FIG.mkdir(parents=True, exist_ok=True)
TITLES = json.loads(Path(sys.argv[3]).read_text(encoding="utf-8"))
SRC = "FinanceData/marcap(KRX 일별 시세), 네이버 증권 업종분류, 자체 계산"
FEATS = ["모멘텀", "잔차변동성", "유동성", "직전1M 고유수익률"]


def yr(idx):
    idx = pd.DatetimeIndex(idx)
    return idx.year + (idx.month - 0.5) / 12


def pad_lim(lo, hi, frac=0.08):
    d = (hi - lo) * frac or 1
    return lo - d, hi + d


reg = pd.read_csv(TAB / "regime_by_month.csv", index_col=0, parse_dates=True)

# ------------------------------------------------------------------ Fig 1 누적 스프레드
sp = pd.read_csv(TAB / "decile_spread_monthly.csv", index_col=0, parse_dates=True) * 100
cum = sp.cumsum()
c = LegacyCanvas()
box = c.exhibit_frame("Figure 1.", TITLES["f1"], "예측 상위 10% − 하위 10% 고유수익률 스프레드의 누적 합 (%, 거래비용 미반영) · 음영 = 고변동 국면(시장 변동성 연 20% 이상)",
                      "고유수익률 = 선형 팩터모형(시장·업종·사이즈·베타·모멘텀·잔차변동성·유동성·단기반전) 잔차. 분위 포트폴리오는 √시가총액 가중, 월 1회 재구성.", SRC)
x = yr(cum.index)
pn = Panel(c, (box[0], box[1], box[2] - 150, box[3]), (x.min() - 0.2, x.max() + 0.2), pad_lim(min(0, cum.min().min()), cum.max().max()))
hv = (reg.loc[cum.index, "vol_reg"] == "고변동").to_numpy()
for xi, h in zip(x, hv):
    if h:
        pn.band(xi - 1 / 24, xi + 1 / 24, P["zone"])
pn.yaxis(fmt="{:.0f}")
pn.xaxis([(y + 0.0, str(y)) for y in range(2002, 2027, 3)])
style = {"RF(롤링60M)": (P["crimson"], 3.0, None), "선형(롤링60M)": (P["gray_mid"], 2.2, None), "RF+국면변수(누적)": (P["navy"], 2.2, None), "RF(누적)": (P["steel"], 1.8, (6, 4))}
ends = []
for k, (col, w, dash) in style.items():
    pn.line(x, cum[k].to_numpy(), col, width=w, dashed=dash)
    ends.append([cum[k].dropna().iloc[-1], k, col])
ends.sort()
for i in range(1, len(ends)):  # 끝 라벨 겹침 방지
    min_gap = (pn.ylim[1] - pn.ylim[0]) * 0.045
    if ends[i][0] - ends[i - 1][0] < min_gap:
        ends[i][0] = ends[i - 1][0] + min_gap
for yv, k, col in ends:
    pn.end_label(x.max(), yv, k, col, dx=10)
c.save(FIG / "fig1_cumulative_spread.png")

# ------------------------------------------------------------------ Fig 2 10분위 막대
dec = pd.read_csv(TAB / "decile_avg_return.csv", index_col=0)
c = LegacyCanvas()
box = c.exhibit_frame("Figure 2.", TITLES["f2"], "예측값 10분위별 다음 달 고유수익률 (연율 %, √시가총액 가중)",
                      "D1 = 예측 최하위 10%, D10 = 최상위 10%. 표본 외(out-of-sample) 예측만 사용.", SRC)
qs = np.arange(1, 11)
lo, hi = dec[["RF(롤링60M)", "선형(롤링60M)"]].min().min(), dec[["RF(롤링60M)", "선형(롤링60M)"]].max().max()
pn = Panel(c, box, (0.4, 10.6), (-10.5, 7.5))
pn.yaxis(ticks=[-10, -5, 0, 5], fmt="{:.0f}")
pn.bars(qs, dec["선형(롤링60M)"].to_numpy(), 17, P["gray_light"], offset=-19)
pn.bars(qs, dec["RF(롤링60M)"].to_numpy(), 17, P["crimson"], offset=19)
for q in qs:
    v = dec["RF(롤링60M)"].iloc[q - 1]
    c.text(pn.X(q) + 19, pn.Y(v) + (-16 if v >= 0 else 6), f"{v:.1f}", size=12, bold=True, color=P["ink"], anchor="ma")
    c.text(pn.X(q), pn.y1 + 10, f"D{q}", size=13, color=P["charcoal"], anchor="ma")
c.legend_row(box[0], box[1] - 24, [("bar", P["crimson"], "랜덤포레스트 대리모형"), ("bar", P["gray_light"], "선형모형(같은 입력 4개)")])
c.save(FIG / "fig2_decile_returns.png")

# ------------------------------------------------------------------ Fig 3 SHAP 중요도 추이
sh = pd.read_csv(TAB / "shap_importance_share_monthly.csv", index_col=0, parse_dates=True)
sm = (sh.rolling(12, min_periods=6).mean().dropna() * 100)[FEATS]
c = LegacyCanvas()
box = c.exhibit_frame("Figure 3.", TITLES["f3"], "랜덤포레스트 예측에 대한 입력변수별 기여 비중 (평균 |SHAP| 기준, %, 12개월 이동평균)",
                      "매월 횡단면 전 종목의 |SHAP| 평균을 변수별로 구해 합이 100%가 되도록 정규화.", SRC)
x = yr(sm.index)
pn = Panel(c, (box[0], box[1], box[2] - 170, box[3]), (x.min(), x.max()), (0, 100))
cols = [P["navy"], P["crimson"], P["peach"], P["gray_light"]]
base = np.zeros(len(sm))
for f, col in zip(FEATS, cols):
    top = base + sm[f].to_numpy()
    pts = [(pn.X(a), pn.Y(b)) for a, b in zip(x, top)] + [(pn.X(a), pn.Y(b)) for a, b in zip(x[::-1], base[::-1])]
    c.poly(pts, fill=col)
    c.line([(pn.X(a), pn.Y(b)) for a, b in zip(x, top)], color="#FFFFFF", width=1.2)
    yl = (base[-1] + top[-1]) / 2
    c.text(pn.x1 + 10, pn.Y(yl), f"{f}  {sm[f].iloc[-1]:.0f}%", size=12.5, bold=True, color=P["ink"], anchor="lm")
    base = top
for t in (0, 25, 50, 75, 100):
    c.text(pn.x0 - 8, pn.Y(t), str(t), size=12.5, color=P["charcoal"], anchor="rm")
pn.xaxis([(y + 0.0, str(y)) for y in range(2002, 2027, 3)])
c.save(FIG / "fig3_shap_importance.png")


# ------------------------------------------------------------------ Fig 4/5 SHAP 반응곡선 (국면별)
def dependence_fig(num, key, split, a, b, fname, note):
    dep = pd.read_csv(TAB / "shap_dependence_by_regime.csv")
    dep = dep[(dep["split"] == split) & (dep["size"] >= 200)]
    c = LegacyCanvas(height=900)
    box = c.exhibit_frame(num, TITLES[key], "팩터 익스포저(표준화 점수, 가로축)별 평균 SHAP 값 = 다음 달 표준화 고유수익률 예측에 대한 기여(세로축)", note, SRC)
    c.legend_row(box[0], box[1] - 30, [("line", P["navy"], a), ("line", P["crimson"], b)])
    lim = pad_lim(dep["mean"].min(), dep["mean"].max(), 0.1)
    for f, pb in zip(FEATS, grid((box[0], box[1] + 4, box[2], box[3] + 10), 2, 2)):
        pn = Panel(c, pb, (-2.6, 2.6), lim)
        pn.title(f)
        pn.yaxis(fmt="{:+.2f}", n=4, size=11.5)
        pn.xaxis([(v, f"{v:+d}" if v else "0") for v in (-2, -1, 0, 1, 2)], size=11.5)
        for r, col in ((a, P["navy"]), (b, P["crimson"])):
            d = dep[(dep["feature"] == f) & (dep["regime"] == r)].sort_values("x")
            pn.line(d["x"], d["mean"], col, width=2.6)
    c.save(FIG / fname)


NOTE_REG = "국면은 예측 시점에 관측 가능한 정보로 분류: 시장(전 종목 시총가중) 63일 실현변동성이 연 20% 이상이면 고변동. 표본 2001.4~2026.10."
NOTE_PER = "전반 = 2001.4~2013.12(153개월), 후반 = 2014.1~2026.10(154개월). 국면이 아닌 시간에 따른 변화를 보기 위한 대조."
dependence_fig("Figure 4.", "f4", "vol_reg", "저변동", "고변동", "fig4_shap_dependence_vol.png", NOTE_REG)
dependence_fig("Figure 5.", "f5", "period", "전반(01-13)", "후반(14-26)", "fig5_shap_dependence_period.png", NOTE_PER)


# ------------------------------------------------------------------ Fig 6/7 모형과 무관한 검증
def modelfree_fig(num, key, split, a, b, fname, note):
    mf = pd.read_csv(TAB / "modelfree_decile_specret_by_regime.csv")
    mf = mf[mf["split"] == split]
    dcols = [f"D{q}" for q in range(1, 11)]
    c = LegacyCanvas(height=900)
    box = c.exhibit_frame(num, TITLES[key], "팩터 익스포저 10분위별 다음 달 실현 고유수익률 (월 %, √시가총액 가중) — 모형을 거치지 않은 원자료 평균",
                          "D1 = 익스포저 최하위 10%, D10 = 최상위 10%. 선형 팩터 효과는 이미 제거됨. " + note, SRC)
    c.legend_row(box[0], box[1] - 30, [("line", P["navy"], a), ("line", P["crimson"], b)])
    lim = pad_lim(mf[dcols].min().min(), mf[dcols].max().max(), 0.1)
    for f, pb in zip(FEATS, grid((box[0], box[1] + 4, box[2], box[3] + 10), 2, 2)):
        pn = Panel(c, pb, (0.5, 10.5), lim)
        pn.title(f)
        pn.yaxis(fmt="{:+.1f}", n=4, size=11.5)
        pn.xaxis([(q, f"D{q}") for q in range(1, 11)], size=11)
        for r, col in ((a, P["navy"]), (b, P["crimson"])):
            row = mf[(mf["feature"] == f) & (mf["regime"] == r)]
            if len(row):
                y = row[dcols].iloc[0].to_numpy(float)
                pn.line(range(1, 11), y, col, width=2.4)
                pn.dots(range(1, 11), y, col)
    c.save(FIG / fname)


modelfree_fig("Figure 6.", "f6", "vol", "저변동", "고변동", "fig6_modelfree_vol.png", "고변동 = 시장 63일 변동성 연 20% 이상.")
modelfree_fig("Figure 7.", "f7", "period", "전반(01-13)", "후반(14-26)", "fig7_modelfree_period.png", "전반 153개월, 후반 154개월.")

# ------------------------------------------------------------------ Fig 8 국면별 성과
perf = pd.read_csv(TAB / "model_performance.csv")
order = ["상승·저변동", "상승·고변동", "하락·저변동", "하락·고변동"]
c = LegacyCanvas()
box = c.exhibit_frame("Figure 8.", TITLES["f8"], "국면별 10분위 스프레드 (연율 %, 고유수익률 기준) · 괄호 = 해당 국면 개월 수",
                      "국면은 예측 시점 기준(변동성 연 20% 이상 = 고변동, 시장 12개월 수익률 부호 = 추세)으로 분류하고 다음 달 성과를 집계. 거래비용 미반영.", SRC)
models = [("RF(롤링60M)", P["crimson"], "랜덤포레스트 대리모형"), ("선형(롤링60M)", P["gray_light"], "선형모형"), ("RF+국면변수(누적)", P["navy"], "RF + 국면변수")]
vals = {m: [perf[(perf.model == m) & (perf["sample"] == r)]["ann"].iloc[0] for r in order] for m, _, _ in models}
ns = [int(perf[(perf.model == models[0][0]) & (perf["sample"] == r)]["n"].iloc[0]) for r in order]
allv = np.array(list(vals.values()))
pn = Panel(c, box, (0.4, 4.6), pad_lim(min(0, allv.min()), allv.max(), 0.12))
pn.yaxis(fmt="{:.0f}")
for j, (m, col, _) in enumerate(models):
    off = (j - 1) * 62
    pn.bars(range(1, 5), vals[m], 28, col, offset=off)
    for i, v in enumerate(vals[m]):
        c.text(pn.X(i + 1) + off, pn.Y(v) + (-17 if v >= 0 else 6), f"{v:.1f}", size=12.5, bold=(j == 0), color=P["ink"], anchor="ma")
for i, (r, n) in enumerate(zip(order, ns)):
    c.text(pn.X(i + 1), pn.y1 + 10, f"{r} ({n})", size=13.5, bold=True, color=P["ink"], anchor="ma")
c.legend_row(box[0], box[1] - 24, [("bar", col, lab) for _, col, lab in models])
c.save(FIG / "fig8_performance_by_regime.png")
print("saved figures to", FIG)
