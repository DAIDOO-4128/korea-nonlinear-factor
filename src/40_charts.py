"""한국형 풀 팩터모형 + ML 팩터 차트 (results/figures/*.png). 결론형 제목은 results/figure_titles.json.
사용: python 40_charts.py <tables> <figures> <titles.json> [core|ext]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from chartlib import LegacyCanvas, P, Panel, grid  # noqa: E402

TAB, FIG = Path(sys.argv[1]), Path(sys.argv[2])
T = json.loads(Path(sys.argv[3]).read_text(encoding="utf-8"))
MODE = sys.argv[4] if len(sys.argv) > 4 else "core"
TAG = sys.argv[5] if len(sys.argv) > 5 else MODE          # 대리모형 결과(h*) 파일 꼬리표
FIG.mkdir(parents=True, exist_ok=True)
SRC = "KRX 정보데이터시스템, FinanceData/marcap, OpenDART, 자체 계산"
KR = {"Size": "사이즈", "MidCap": "중형주(비선형 사이즈)", "Beta": "베타", "ResVol": "잔차변동성", "Momentum": "모멘텀", "STRev": "단기반전",
      "Liquidity": "유동성", "Value": "밸류(B/P)", "EarnYield": "이익수익률", "DivYield": "배당수익률", "Profit": "수익성(ROE)", "Growth": "성장",
      "Leverage": "레버리지", "SalesYield": "매출수익률", "OpProfit": "영업수익성", "Investment": "투자(자산·매출 성장)",
      "spec_1m": "직전 1M 고유수익률", "spec_3m": "직전 3M 고유수익률", "spec_12m": "직전 12M 고유수익률"}
kr = lambda k: KR.get(k, k)  # noqa: E731
FN = lambda k: f"{T.get('label', 'Figure')} {T.get('num', {}).get(k, k[1:])}."  # noqa: E731  그림 번호는 titles.json 의 num 으로 재배열


def yr(idx):
    idx = pd.DatetimeIndex(idx)
    return (idx.year + (idx.month - 0.5) / 12).to_numpy()


def lim(vals, frac=0.1, zero=True):
    lo, hi = np.nanmin(vals), np.nanmax(vals)
    if zero:
        lo, hi = min(lo, 0), max(hi, 0)
    d = (hi - lo) * frac or 1
    return lo - d, hi + d


def hbar(c, box, labels, vals, notes, colors, fmt="{:+.2f}", label_w=250):
    x0, y0, x1, y1 = box
    x0 += label_w
    lo, hi = lim(vals, 0.14)
    X = lambda v: x0 + (v - lo) / (hi - lo) * (x1 - x0 - 110)  # noqa: E731
    rh = (y1 - y0) / len(labels)
    for i, (lab, v, note, col) in enumerate(zip(labels, vals, notes, colors)):
        cy = y0 + (i + 0.5) * rh
        c.text(x0 - 14, cy, lab, size=13.5, color=P["ink"], anchor="rm")
        c.rect(X(0), cy - rh * 0.3, X(v), cy + rh * 0.3, fill=col)
        tx = X(v) + 8 if v >= 0 else X(0) + 8          # 음수 막대의 수치는 0선 오른쪽 빈 곳에 적는다
        c.text(tx, cy, fmt.format(v) + (f"  {note}" if note else ""), size=12.5, bold=True, color=P["ink"], anchor="lm")
    c.line([(X(0), y0), (X(0), y1)], color=P["axis"], width=1.4)


def year_ticks(x):
    a, b = int(np.ceil(x.min())), int(np.floor(x.max()))
    step = 3 if b - a > 14 else 2
    return [(float(v), str(v)) for v in range(a, b + 1, step)]


# ------------------------------------------------------------------ Fig 1: 스타일 팩터 요약
fs = pd.read_csv(TAB / f"f1_style_factor_summary_{MODE}.csv", index_col=0).sort_values("IR", ascending=False)
c = LegacyCanvas(height=880)
box = c.exhibit_frame(FN("f1"), T["f1"], "스타일 팩터의 정보비율(IR = 연수익률 / 연변동성) · 괄호 = 연수익률, 평균 수익률의 t값",
                      f"매월 횡단면 회귀(√시총 가중)로 추정한 순수 팩터 수익률. 표본 {T['sample_model']}.", SRC)
hbar(c, (box[0] - 40, box[1] - 30, box[2], box[3] + 30), [kr(k) for k in fs.index], fs["IR"].to_numpy(),
     [f"({a:+.1f}%, t={t:.1f})" for a, t in zip(fs["연수익률(%)"], fs["t(평균)"])],
     [P["crimson"] if abs(t) >= 2 else P["gray_light"] for t in fs["t(평균)"]])
c.save(FIG / "fig1_style_factor_ir.png")

# ------------------------------------------------------------------ Fig 2: 누적 팩터 수익률
fr = pd.read_csv(TAB / f"f3_factor_returns_monthly_{MODE}.csv", index_col=0, parse_dates=True)
styles = list(fs.index)
top = list(fs.index[:3]) + list(fs.index[-3:])
cum = fr[styles].cumsum() * 100
c = LegacyCanvas()
box = c.exhibit_frame(FN("f2"), T["f2"], "순수 스타일 팩터 수익률의 누적 합 (%) · IR 상위 3개와 하위 3개", f"표본 {T['sample_model']}. 다른 팩터와 업종을 통제한 뒤의 수익률.", SRC)
x = yr(cum.index)
pn = Panel(c, (box[0], box[1], box[2] - 190, box[3]), (x.min() - 0.2, x.max() + 0.2), lim(cum[top].to_numpy(), 0.06))
pn.yaxis(fmt="{:+.0f}")
pn.xaxis(year_ticks(x))
cols = [P["crimson"], P["orange"], P["peach"], P["steel"], P["navy"], P["gray_dark"]]
ends = []
for k, col in zip(top, cols):
    pn.line(x, cum[k].to_numpy(), col, width=2.4)
    ends.append([cum[k].iloc[-1], kr(k), col])
ends.sort()
gap = (pn.ylim[1] - pn.ylim[0]) * 0.05
for i in range(1, len(ends)):
    if ends[i][0] - ends[i - 1][0] < gap:
        ends[i][0] = ends[i - 1][0] + gap
for v, lab, col in ends:
    pn.end_label(x.max(), v, lab, col, dx=10)
c.save(FIG / "fig2_factor_cumulative.png")

# ------------------------------------------------------------------ Fig 3: ML 팩터 변수 중요도
g3 = TAB / "g3_ml_v2_importance_all.csv"             # 개선 신경망 결과가 있으면 그것을 쓴다
imp = pd.read_csv(g3 if g3.exists() else TAB / f"g2_ml_feature_importance_{MODE}.csv", index_col=0)["share_pct"]
note3 = ("개선 신경망: 하위모형 48개(학습 기간 24~72개월 x 시드 8개), 구조·규제는 검증 손실로 선택, 분기 재학습." if g3.exists()
         else "하위모형 18개(학습 기간 24~72개월 x 시드 3개) 앙상블, 분기 재학습.")
c = LegacyCanvas(height=900)
box = c.exhibit_frame(FN("f3"), T["f3"], "신경망 ML 팩터의 변수 중요도 비중 (%, 변수를 섞었을 때 예측이 변하는 크기 기준) · 붉은색 = 중요도 상위 4개",
                      f"{note3} 표본 외 {T['sample_nn']}.", SRC)
hbar(c, (box[0] - 40, box[1] - 30, box[2], box[3] + 30), [kr(k) for k in imp.index], imp.to_numpy(), [""] * len(imp),
     [P["crimson"] if i < 4 else P["gray_light"] for i in range(len(imp))], fmt="{:.1f}%")
c.save(FIG / "fig3_ml_importance.png")

# ------------------------------------------------------------------ Fig 4: 10분위 수익률
dec = pd.read_csv(TAB / f"h2_decile_returns_{TAG}.csv", index_col=0)
names = list(dec.columns)
c = LegacyCanvas()
box = c.exhibit_frame(FN("f4"), T["f4"], "예측값 10분위별 다음 달 고유수익률 (연율 %, √시총 가중, 표본 외)", f"D10 = 예측 최상위 10%. 표본 외 {T['sample_ml']}. 거래비용 미반영.", SRC)
qs = np.arange(1, 11)
pn = Panel(c, box, (0.4, 10.6), lim(dec.to_numpy(), 0.12))
pn.yaxis(fmt="{:+.0f}")
bc = [P["crimson"], P["navy"], P["gray_light"]]
for j, (nm, col) in enumerate(zip(names, bc)):
    pn.bars(qs, dec[nm].to_numpy(), 13, col, offset=(j - 1) * 29)
for q in qs:
    c.text(pn.X(q), pn.y1 + 10, f"D{q}", size=13, color=P["charcoal"], anchor="ma")
c.legend_row(box[0], box[1] - 24, [("bar", col, nm) for nm, col in zip(names, bc)])
c.save(FIG / "fig4_decile_returns.png")

# ------------------------------------------------------------------ Fig 5: 누적 팩터 수익률 (ML vs RF vs 선형)
hf = pd.read_csv(TAB / f"h4_factor_returns_monthly_{TAG}.csv", index_col=0, parse_dates=True)
perf = pd.read_csv(TAB / f"h1_performance_{TAG}.csv").set_index("model")
cumf = hf.cumsum()
c = LegacyCanvas()
box = c.exhibit_frame(FN("f5"), T["f5"], "각 신호를 팩터모형에 추가 팩터로 넣었을 때의 누적 팩터 수익률 (%)", f"매월 다변량 횡단면 회귀의 계수. 괄호 = 전 기간 IR. 표본 외 {T['sample_ml']}.", SRC)
x = yr(cumf.index)
pn = Panel(c, (box[0], box[1], box[2] - 290, box[3]), (x.min() - 0.2, x.max() + 0.2), lim(cumf.to_numpy(), 0.06))
pn.yaxis(fmt="{:+.0f}")
pn.xaxis(year_ticks(x))
ends = []
for nm, col, w in zip(names, bc[:2] + [P["gray_mid"]], [3.0, 2.4, 2.0]):
    pn.line(x, cumf[nm].to_numpy(), col, width=w)
    ends.append([cumf[nm].iloc[-1], f"{nm} (IR {perf.loc[nm, 'factor_ir']:.2f})", col])
ends.sort()
gap = (pn.ylim[1] - pn.ylim[0]) * 0.05
for i in range(1, len(ends)):
    if ends[i][0] - ends[i - 1][0] < gap:
        ends[i][0] = ends[i - 1][0] + gap
for v, lab, col in ends:
    pn.end_label(x.max(), v, lab, col, dx=10, size=12)
c.save(FIG / "fig5_factor_cumulative_ml_rf.png")

# ------------------------------------------------------------------ Fig 6: SHAP 비중 추이
sh = pd.read_csv(TAB / f"h6_shap_share_monthly_{TAG}.csv", index_col=0, parse_dates=True)
sm = sh.rolling(12, min_periods=6).mean().dropna()
feats = list(sm.columns)
c = LegacyCanvas()
box = c.exhibit_frame(FN("f6"), T["f6"], "랜덤포레스트 대리모형의 입력변수별 기여 비중 (평균 |SHAP| 기준, %, 12개월 이동평균)", "매월 전 종목 |SHAP| 평균을 합 100%로 정규화.", SRC)
x = yr(sm.index)
pn = Panel(c, (box[0], box[1], box[2] - 250, box[3]), (x.min(), x.max()), (0, 100))
base = np.zeros(len(sm))
for f, col in zip(feats, [P["navy"], P["crimson"], P["peach"], P["gray_light"]]):
    topv = base + sm[f].to_numpy()
    c.poly([(pn.X(a), pn.Y(b)) for a, b in zip(x, topv)] + [(pn.X(a), pn.Y(b)) for a, b in zip(x[::-1], base[::-1])], fill=col)
    c.line([(pn.X(a), pn.Y(b)) for a, b in zip(x, topv)], color="#FFFFFF", width=1.2)
    c.text(pn.x1 + 10, pn.Y((base[-1] + topv[-1]) / 2), f"{kr(f)}  {sm[f].iloc[-1]:.0f}%", size=12.5, bold=True, color=P["ink"], anchor="lm")
    base = topv
for t in (0, 25, 50, 75, 100):
    c.text(pn.x0 - 8, pn.Y(t), str(t), size=12.5, color=P["charcoal"], anchor="rm")
pn.xaxis(year_ticks(x))
c.save(FIG / "fig6_shap_share.png")

# ------------------------------------------------------------------ Fig 7: SHAP 반응 곡선
dep = pd.read_csv(TAB / f"h7_shap_dependence_{TAG}.csv")
dep = dep[dep["n"] >= 200]
c = LegacyCanvas(height=900)
box = c.exhibit_frame(FN("f7"), T["f7"], "대리모형 입력 4개의 SHAP 반응 곡선: 익스포저(표준화 점수, 가로) → 다음 달 표준화 고유수익률 예측 기여(세로)",
                      f"전반·후반은 표본 외 구간({T['sample_ml']})을 절반으로 나눈 것. 직선이 아니면 비선형 효과.", SRC)
c.legend_row(box[0], box[1] - 30, [("line", P["navy"], "전반"), ("line", P["crimson"], "후반")])
sel = dep[dep["period"].isin(["전반", "후반"])]
yl = lim(sel["shap"].to_numpy(), 0.1)
for f, pb in zip(feats, grid((box[0], box[1] + 4, box[2], box[3] + 10), 2, 2)):
    pn = Panel(c, pb, (-2.6, 2.6), yl)
    pn.title(kr(f))
    pn.yaxis(fmt="{:+.2f}", n=4, size=11.5)
    pn.xaxis([(v, f"{v:+d}" if v else "0") for v in (-2, -1, 0, 1, 2)], size=11.5)
    for per, col in (("전반", P["navy"]), ("후반", P["crimson"])):
        dd = sel[(sel["feature"] == f) & (sel["period"] == per)].sort_values("x")
        pn.line(dd["x"], dd["shap"], col, width=2.6)
c.save(FIG / "fig7_shap_dependence.png")

# ------------------------------------------------------------------ Fig 8: 개별 종목 SHAP 예시
ex = pd.read_csv(TAB / f"h8_shap_example_{TAG}.csv", dtype={"code": str})
c = LegacyCanvas(height=760)
box = c.exhibit_frame(FN("f8"), T["f8"], f"개별 종목의 예측 분해 ({ex['date'].iloc[0]} 기준, 시총 상위 200종목 중 예측 최저·최고 종목) · 막대 = SHAP 값, 괄호 = 익스포저",
                      "SHAP 값의 합이 그 종목의 예측값(표준화 고유수익률)이 된다. 종목 추천이 아니라 모형 해석 예시임.", SRC)
panels = grid((box[0] + 120, box[1], box[2], box[3] + 10), 1, 2, hgap=200)
allv = ex["shap"].to_numpy()
for (code, g), pb in zip(ex.groupby("code", sort=False), panels):
    lo, hi = lim(allv, 0.25)
    x0, y0, x1, y1 = pb
    X = lambda v: x0 + (v - lo) / (hi - lo) * (x1 - x0)  # noqa: E731
    lab8 = "예측이 가장 낮은 종목" if g["pred"].iloc[0] < 0 else "예측이 가장 높은 종목"
    c.text(x0 - 110, y0 - 30, f"{lab8} · 예측 {g['pred'].iloc[0]:+.3f}", size=14.5, bold=True, color=P["ink"], anchor="la")
    rh = (y1 - y0) / len(g)
    for i, r in enumerate(g.itertuples()):
        cy = y0 + (i + 0.5) * rh
        c.text(x0 - 12, cy, f"{kr(r.feature)} ({r.exposure:+.1f})", size=12.5, color=P["ink"], anchor="rm")
        c.rect(X(0), cy - rh * 0.28, X(r.shap), cy + rh * 0.28, fill=P["navy"] if r.shap >= 0 else P["crimson"])
        c.text(X(r.shap) + (8 if r.shap >= 0 else -8), cy, f"{r.shap:+.3f}", size=12.5, bold=True, color=P["ink"], anchor="lm" if r.shap >= 0 else "rm")
    c.line([(X(0), y0), (X(0), y1)], color=P["axis"], width=1.4)
c.save(FIG / "fig8_shap_example.png")
# ------------------------------------------------------------------ Fig 9: 신경망 직접 해석 vs 대리모형 SHAP
k3 = TAB / f"k3_nn_attr_dependence_{MODE}.csv"
k6 = TAB / "k6_nn2_attr_dependence_msci4.csv"        # 개선 신경망(대리모형과 같은 입력 4개)이 있으면 그것을 쓴다
if k6.exists() or k3.exists():
    use_v2 = k6.exists()
    nn_dep = pd.read_csv(k6 if use_v2 else k3)
    nn_dep = nn_dep[nn_dep["size"] >= 200]
    rf_dep = dep[dep["period"] == "전체"]
    if use_v2:
        agree = pd.read_csv(TAB / "k7_nn2_curve_agreement_msci4.csv").set_index("feature")["curve_corr"]
        note9 = f"신경망 = 개선 설정, 대리모형과 같은 입력 4개. 기여도는 captum GradientSHAP(기준선 = 같은 달 64종목 평균), 분기마다 재학습. 표본 외 {T['sample_nn']}."
    else:
        agree = pd.read_csv(TAB / f"k4_curve_agreement_{MODE}.csv")
        agree = agree[agree["surrogate"] == TAG].set_index("feature")["curve_corr"]
        note9 = f"신경망 기여도는 captum GradientSHAP(기준선 = 같은 달 64종목 평균). 6개월마다 하위모형 18개를 재학습해 계산. 표본 외 {T['sample_ml']}."
    c = LegacyCanvas(height=900)
    box = c.exhibit_frame(FN("f9"), T["f9"], "같은 변수에 대해 신경망 자신의 기여도 곡선(GradientSHAP)과 대리모형의 SHAP 곡선을 겹쳐 본 것 · 괄호 = 두 곡선의 상관", note9, SRC)
    c.legend_row(box[0], box[1] - 30, [("line", P["crimson"], "신경망 ML 팩터(직접 해석)"), ("line", P["navy"], "랜덤포레스트 대리모형(SHAP)")])
    yl = lim(np.concatenate([nn_dep[nn_dep["feature"].isin(feats)]["mean"].to_numpy(), rf_dep["shap"].to_numpy()]), 0.1)
    for f_, pb in zip(feats, grid((box[0], box[1] + 4, box[2], box[3] + 10), 2, 2)):
        pn = Panel(c, pb, (-2.6, 2.6), yl)
        pn.title(f"{kr(f_)}  (상관 {agree.get(f_, float('nan')):.2f})")
        pn.yaxis(fmt="{:+.2f}", n=4, size=11.5)
        pn.xaxis([(v, f"{v:+d}" if v else "0") for v in (-2, -1, 0, 1, 2)], size=11.5)
        a_ = rf_dep[rf_dep["feature"] == f_].sort_values("x")
        b_ = nn_dep[nn_dep["feature"] == f_].sort_values("x")
        pn.line(a_["x"], a_["shap"], P["navy"], width=2.4)
        pn.line(b_["x"], b_["mean"], P["crimson"], width=2.6)
    c.save(FIG / "fig9_nn_vs_surrogate.png")
# ------------------------------------------------------------------ Fig 10: 모형 비교
mz = TAB / "m1_model_zoo.csv"
if mz.exists():
    zoo = pd.read_csv(mz, index_col=0)
    order = ["선형(릿지) · 입력 15", "신경망 기본 · 입력 15", "신경망 개선 · 입력 15", "신경망 개선 · 입력 4", "랜덤포레스트 · 입력 15", "랜덤포레스트 · 입력 4"]
    order = [o for o in order if o in zoo.index]
    c = LegacyCanvas()
    box = c.exhibit_frame(FN("f10"), T["f10"], "모형별 팩터 정보비율: 신호를 팩터모형에 추가 팩터로 넣었을 때의 연수익률 / 연변동성",
                          f"같은 표본 외 구간({T['sample_ml']})·같은 종목에서 비교. 개선 신경망 = 배치 정규화·L1 규제·조기 종료, 구조는 검증 손실로 선택.", SRC)
    a_, b_ = zoo.loc[order, "팩터 IR"].to_numpy(), zoo.loc[order, "팩터 IR 최근5년"].to_numpy()
    xs = np.arange(1, len(order) + 1)
    pn = Panel(c, (box[0], box[1], box[2], box[3] - 22), (0.4, len(order) + 0.6), lim(np.concatenate([a_, b_]), 0.14))
    pn.yaxis(fmt="{:+.1f}")
    pn.bars(xs, a_, 30, P["crimson"], offset=-33)
    pn.bars(xs, b_, 30, P["gray_mid"], offset=33)
    for x, va, vb, o in zip(xs, a_, b_, order):
        c.text(pn.X(x) - 33, pn.Y(va) + (-18 if va >= 0 else 6), f"{va:.2f}", size=13.5, bold=True, color=P["ink"], anchor="ma")
        c.text(pn.X(x) + 33, pn.Y(vb) + (-18 if vb >= 0 else 6), f"{vb:.2f}", size=13, color=P["ink"], anchor="ma")
        c.text(pn.X(x), pn.y1 + 10, o.replace(" · ", chr(10)), size=12.5, color=P["charcoal"], anchor="ma")
    c.legend_row(box[0], box[1] - 24, [("bar", P["crimson"], "전 기간"), ("bar", P["gray_mid"], "최근 5년")])
    c.save(FIG / "fig10_model_zoo.png")
# ------------------------------------------------------------------ Fig 11: 전반 vs 후반
r1p = TAB / "r1_subsample_spread.csv"
if r1p.exists():
    r1 = pd.read_csv(r1p)
    order = ["선형 · 15", "신경망 기본 · 15", "신경망 개선 · 15", "신경망 개선 · 4", "랜덤포레스트 · 15", "랜덤포레스트 · 4"]
    halves = [s_ for s_ in r1["sample"].unique() if s_.startswith(("전반", "후반"))]
    c = LegacyCanvas()
    box = c.exhibit_frame(FN("f11"), T["f11"], "표본 외 구간을 절반으로 나눈 10분위 스프레드 (연율 %, 괄호 = 자기상관 보정 t값)",
                          f"스프레드 = 예측 상·하위 10%의 고유수익률 차(√시총 가중). t값은 Newey-West(시차 6). 표본 외 {T['sample_ml']}.", SRC)
    xs = np.arange(1, len(order) + 1)
    vals = {h: r1[r1["sample"] == h].set_index("model").loc[order] for h in halves}
    pn = Panel(c, (box[0], box[1], box[2], box[3] - 22), (0.4, len(order) + 0.6), lim(np.concatenate([v["ann"].to_numpy() for v in vals.values()]), 0.16))
    pn.yaxis(fmt="{:+.0f}")
    for h, col, off in zip(halves, [P["gray_mid"], P["crimson"]], [-33, 33]):
        pn.bars(xs, vals[h]["ann"].to_numpy(), 30, col, offset=off)
        for x, a_, t_ in zip(xs, vals[h]["ann"], vals[h]["t_nw"]):
            c.text(pn.X(x) + off, pn.Y(a_) + (-32 if a_ >= 0 else 6), f"{a_:.1f}", size=13, bold=True, color=P["ink"], anchor="ma")
            c.text(pn.X(x) + off, pn.Y(a_) + (-16 if a_ >= 0 else 22), f"(t={t_:.1f})", size=10.5, color=P["sub"], anchor="ma")
    for x, o in zip(xs, order):
        c.text(pn.X(x), pn.y1 + 10, o.replace(" · ", chr(10) + "입력 "), size=12.5, color=P["charcoal"], anchor="ma")
    c.legend_row(box[0], box[1] - 24, [("bar", P["gray_mid"], halves[0]), ("bar", P["crimson"], halves[1])])
    c.save(FIG / "fig11_first_vs_second_half.png")

# ------------------------------------------------------------------ Fig 12: 회전율 절감 규칙
r4p = TAB / "r4_turnover_rules.csv"
if r4p.exists():
    r4 = pd.read_csv(r4p)
    rules = list(r4["규칙"].unique())
    short = ["매월 교체", "신호 3개월 평활", "보유 완충", "평활 + 완충"]
    c = LegacyCanvas(height=860)
    box = c.exhibit_frame(FN("f12"), T["f12"], "포트폴리오 구성 규칙별 스프레드: 비용 전(회색)과 편도 0.30% 비용 차감 후(붉은색), 연율 % · 막대 아래 = 월 회전율 합",
                          "보유 완충 = 상위 10%에 들면 편입, 상위 20% 밖으로 나가면 제외. 월 비용 = 2 x 편도비용 x (매수·매도 쪽 회전율 합). 공매도 비용 미반영.", SRC)
    for mdl, pb in zip(["랜덤포레스트 · 4", "신경망 개선 · 4"], grid((box[0], box[1], box[2], box[3] - 26), 1, 2, hgap=90)):
        d = r4[r4["모형"] == mdl].set_index("규칙").loc[rules]
        pn = Panel(c, pb, (0.4, 4.6), (0, 18.5))
        pn.title(mdl.replace(" · ", " (입력 ") + "개)")
        pn.yaxis(ticks=[0, 5, 10, 15], fmt="{:.0f}")
        xs = np.arange(1, 5)
        pn.bars(xs, d["스프레드"].to_numpy(), 22, P["gray_light"], offset=-24)
        pn.bars(xs, d["비용차감 편도0.30%"].to_numpy(), 22, P["crimson"], offset=24)
        for x, g_, n_, to_, lab in zip(xs, d["스프레드"], d["비용차감 편도0.30%"], d["월회전율합"], short):
            c.text(pn.X(x) - 24, pn.Y(g_) - 17, f"{g_:.1f}", size=12, color=P["ink"], anchor="ma")
            c.text(pn.X(x) + 24, pn.Y(n_) - 17, f"{n_:.1f}", size=12.5, bold=True, color=P["ink"], anchor="ma")
            c.text(pn.X(x), pn.y1 + 10, lab, size=12, color=P["charcoal"], anchor="ma")
            c.text(pn.X(x), pn.y1 + 30, f"회전율 {to_:.0f}%", size=11, color=P["sub"], anchor="ma")
    c.legend_row(box[0], box[1] - 22, [("bar", P["gray_light"], "비용 전"), ("bar", P["crimson"], "편도 0.30% 차감 후")])
    c.save(FIG / "fig12_turnover_rules.png")

# ------------------------------------------------------------------ Fig 13: 국면별 정보비율
r3p = TAB / "r3_factor_return_by_regime.csv"
if r3p.exists():
    r3 = pd.read_csv(r3p)
    order = [("금리", "금리 하락기"), ("금리", "금리 보합기"), ("금리", "금리 상승기"), ("환율", "원화 강세기"), ("환율", "환율 보합기"), ("환율", "원화 약세기"),
             ("변동성", "저변동"), ("변동성", "고변동"), ("추세", "상승장"), ("추세", "하락장")]
    mdl2 = [("랜덤포레스트 · 4", P["crimson"]), ("신경망 개선 · 4", P["navy"])]
    c = LegacyCanvas()
    box = c.exhibit_frame(FN("f13"), T["f13"], "국면별 팩터 정보비율 (괄호 = 해당 국면 개월 수) · 국면은 예측 시점에 알 수 있는 직전 6개월 변화로 분류",
                          "금리 = CD 91일물 6개월 변화 ±0.25%p, 환율 = 원/달러 6개월 변화 ±3%, 변동성 = 시장 63일 변동성 연 20%, 추세 = 시장 12개월 수익률 부호. 자료: 한국은행 ECOS.", SRC)
    xs = np.arange(1, len(order) + 1) + np.array([0, 0, 0, 0.5, 0.5, 0.5, 1.0, 1.0, 1.5, 1.5])
    allv = r3[r3["모형"].isin([m for m, _ in mdl2])]["IR"].to_numpy()
    pn = Panel(c, (box[0], box[1], box[2], box[3] - 22), (0.3, xs.max() + 0.7), (0, max(allv) * 1.18))
    pn.yaxis(fmt="{:.1f}")
    for (m, col), off in zip(mdl2, [-17, 17]):
        v = [r3[(r3["구분"] == d_) & (r3["국면"] == r_) & (r3["모형"] == m)]["IR"].iloc[0] for d_, r_ in order]
        pn.bars(xs, v, 15, col, offset=off)
        for x, y in zip(xs, v):
            c.text(pn.X(x) + off, pn.Y(y) - 15, f"{y:.1f}", size=11, bold=(off < 0), color=P["ink"], anchor="ma")
    for x, (d_, r_) in zip(xs, order):
        n_ = int(r3[(r3["구분"] == d_) & (r3["국면"] == r_)]["개월"].iloc[0])
        c.text(pn.X(x), pn.y1 + 10, r_.replace(" ", chr(10)) + chr(10) + f"({n_})", size=11.5, color=P["charcoal"], anchor="ma")
    c.legend_row(box[0], box[1] - 24, [("bar", col, m.replace(" · ", " (입력 ") + "개)") for m, col in mdl2])
    c.save(FIG / "fig13_regime_ir.png")
print("saved figures to", FIG)
