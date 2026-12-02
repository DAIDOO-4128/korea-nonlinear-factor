"""차트 (results/figures/*.png). 결론형 제목은 results/figure_titles.json 에서 읽는다."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from chartlib import LegacyCanvas, P, Panel, grid  # noqa: E402

TAB, FIG = Path(sys.argv[1]), Path(sys.argv[2])
FIG.mkdir(parents=True, exist_ok=True)
T = json.loads(Path(sys.argv[3]).read_text(encoding="utf-8"))
SRC = "FinanceData/marcap(KRX 일별 시세), 네이버 증권(투자자별 순매수·업종), 자체 계산"
SAMPLE = T.get("sample", "2009.4~2026.10")
NOTE_RET = f"고유수익률 = 선형 팩터모형 잔차(시장·업종·사이즈·베타·모멘텀·잔차변동성·유동성·단기반전 통제). √시가총액 가중. 표본 {SAMPLE}."


def lim(vals, frac=0.12, zero=True):
    lo, hi = np.nanmin(vals), np.nanmax(vals)
    if zero:
        lo, hi = min(lo, 0), max(hi, 0)
    d = (hi - lo) * frac or 1
    return lo - d, hi + d


def bar_labels(c, pn, xs, ys, off=0.0, fmt="{:+.2f}", size=12, bold=True):
    for x, y in zip(xs, ys):
        c.text(pn.X(x) + off, pn.Y(y) + (-16 if y >= 0 else 6), fmt.format(y), size=size, bold=bold, color=P["ink"], anchor="ma")


# ------------------------------------------------------------------ Fig 1: 유동성 10분위 수익률
t1 = pd.read_csv(TAB / "t1_liq_decile_returns.csv", index_col=0)
c = LegacyCanvas()
box = c.exhibit_frame("Figure 1.", T["f1"], "유동성(회전율) 10분위별 다음 달 고유수익률 (월 %)", NOTE_RET + " D10 = 회전율 최상위 10%.", SRC)
qs = np.arange(1, 11)
pn = Panel(c, box, (0.4, 10.6), lim(t1["mean"].to_numpy()))
pn.yaxis(fmt="{:+.1f}")
cols = [P["crimson"] if q == 10 else P["gray_mid"] if q == 1 else P["gray_light"] for q in qs]
for q, v, col in zip(qs, t1["mean"], cols):
    pn.bars([q], [v], 34, col)
    c.text(pn.X(q), pn.Y(v) + (-30 if v >= 0 else 6), f"{v:+.2f}", size=13, bold=True, color=P["ink"], anchor="ma")
    c.text(pn.X(q), pn.Y(v) + (-15 if v >= 0 else 22), f"(t={t1['t'].iloc[q - 1]:.1f})", size=11, color=P["sub"], anchor="ma")
    c.text(pn.X(q), pn.y1 + 10, f"D{q}", size=13, color=P["charcoal"], anchor="ma")
c.save(FIG / "fig1_liq_decile_returns.png")

# ------------------------------------------------------------------ Fig 2: 분위별 수급 프로필
pr = pd.read_csv(TAB / "t2_liq_decile_profile.csv", index_col=0)
pr.columns = [int(float(x)) for x in pr.columns]
rows = [("개인 순매수(1M, 주식수 대비 %)", "개인", P["crimson"]), ("외국인 순매수", "외국인", P["navy"]), ("기관 순매수", "기관", P["gray_mid"])]
c = LegacyCanvas()
box = c.exhibit_frame("Figure 2.", T["f2"], "유동성 10분위별 직전 1개월 투자자별 순매수 (발행주식수 대비 %, 분위 내 중앙값의 월평균)",
                      f"순매수 = 21거래일 순매수 수량 / 상장주식수. 표본 {SAMPLE}.", SRC)
vals = np.array([pr.loc[r, qs].to_numpy(float) for r, _, _ in rows])
pn = Panel(c, box, (0.4, 10.6), lim(vals))
pn.yaxis(fmt="{:+.2f}")
for j, (r, lab, col) in enumerate(rows):
    pn.bars(qs, vals[j], 13, col, offset=(j - 1) * 29)
for q in qs:
    c.text(pn.X(q), pn.y1 + 10, f"D{q}", size=13, color=P["charcoal"], anchor="ma")
c.legend_row(box[0], box[1] - 24, [("bar", col, lab) for _, lab, col in rows])
c.save(FIG / "fig2_flow_profile.png")

# ------------------------------------------------------------------ Fig 3: 유동성 5분위 x 개인 순매수 3분위
ds = pd.read_csv(TAB / "t3_double_sort.csv")
d = ds[(ds["var"] == "개인 순매수(1M)") & (ds["tercile"] != "3-1")].copy()
d["tercile"] = d["tercile"].astype(int)
c = LegacyCanvas()
box = c.exhibit_frame("Figure 3.", T["f3"], "유동성 5분위(가로) × 분위 내 개인 순매수 3분위별 다음 달 고유수익률 (월 %)", NOTE_RET, SRC)
pv = d.pivot(index="liq_q", columns="tercile", values="mean")
pn = Panel(c, box, (0.4, 5.6), lim(pv.to_numpy()))
pn.yaxis(fmt="{:+.1f}")
tcol = {1: P["navy"], 2: P["gray_light"], 3: P["crimson"]}
for tq in (1, 2, 3):
    off = (tq - 2) * 62
    pn.bars(pv.index, pv[tq].to_numpy(), 28, tcol[tq], offset=off)
    bar_labels(c, pn, pv.index, pv[tq].to_numpy(), off=off, bold=(tq == 3))
for q, lab in zip(range(1, 6), ["Q1 (거래 최저)", "Q2", "Q3", "Q4", "Q5 (거래 과열)"]):
    c.text(pn.X(q), pn.y1 + 10, lab, size=13.5, bold=(q == 5), color=P["ink"], anchor="ma")
c.legend_row(box[0], box[1] - 24, [("bar", P["navy"], "개인 순매도 상위(기관·외국인 매수)"), ("bar", P["gray_light"], "중간"), ("bar", P["crimson"], "개인 순매수 상위")])
c.save(FIG / "fig3_double_sort_retail.png")

# ------------------------------------------------------------------ Fig 4: 최상위 10% 내부 분해
sp = pd.read_csv(TAB / "t4b_top_decile_splits.csv")
sp = sp[sp["tercile"] != "3-1"].assign(tercile=lambda d: d["tercile"].astype(int))
gl = [("개인 순매수", "개인 순매수 (1M)"), ("회전율 급증", "거래 급증 (1M 회전율 / 12M 평균)"), ("최대 일수익률", "급등 (1M 최대 일수익률)")]
c = LegacyCanvas()
box = c.exhibit_frame("Figure 4.", T["f4"], "유동성 최상위 10%(과열 종목)를 세 가지 기준으로 3등분했을 때의 다음 달 고유수익률 (월 %, 괄호 = t값)", NOTE_RET, SRC)
vals = np.array([[sp[(sp["var"] == g) & (sp["tercile"] == t)]["mean"].iloc[0] for t in (1, 2, 3)] for g, _ in gl])
tv = np.array([[sp[(sp["var"] == g) & (sp["tercile"] == t)]["t"].iloc[0] for t in (1, 2, 3)] for g, _ in gl])
pn = Panel(c, box, (0.4, 3.6), lim(vals, 0.16))
pn.yaxis(fmt="{:+.1f}")
tc = [P["gray_light"], P["gray_mid"], P["crimson"]]
for j in range(3):
    off = (j - 1) * 92
    pn.bars([1, 2, 3], vals[:, j], 42, tc[j], offset=off)
    for i in range(3):
        y = vals[i, j]
        c.text(pn.X(i + 1) + off, pn.Y(y) + (6 if y < 0 else -34), f"{y:+.2f}", size=14, bold=True, color=P["ink"], anchor="ma")
        c.text(pn.X(i + 1) + off, pn.Y(y) + (25 if y < 0 else -16), f"(t={tv[i, j]:.1f})", size=11.5, color=P["sub"], anchor="ma")
for i, (_, lab) in enumerate(gl):
    c.text(pn.X(i + 1), pn.y1 + 10, lab, size=13.5, bold=True, color=P["ink"], anchor="ma")
c.legend_row(box[0], box[1] - 24, [("bar", tc[0], "하위 1/3"), ("bar", tc[1], "중간 1/3"), ("bar", tc[2], "상위 1/3")])
c.save(FIG / "fig4_top_decile_splits.png")

# ------------------------------------------------------------------ Fig 5: 회귀 — 과열 더미 계수의 변화
fm = pd.read_csv(TAB / "t5_fama_macbeth.csv")
d10 = fm[fm["var"] == "D10"].set_index("spec")
order = ["(1) 기본", "(7) 개인매수 상위 분리", "(8) 거래급증 상위 분리", "(9) 급등 상위 분리", "(10) 급증·급등 분리"]
labs = ["과열 종목 전체", "개인 순매수 상위 1/3\n제외", "거래 급증 상위 1/3\n제외", "급등 상위 1/3\n제외", "거래 급증·급등\n모두 제외"]
c = LegacyCanvas()
box = c.exhibit_frame("Figure 5.", T["f5"], "유동성 최상위 10% 더미의 계수: 특정 부분집합을 따로 떼어냈을 때 나머지 과열 종목의 부진 폭 (월 %p, 괄호 = t값)",
                      f"Fama-MacBeth 횡단면 회귀(매월 √시총 가중), 종속변수 = 다음 달 고유수익률. 모든 식에 최하위 10% 더미 포함. 표본 {SAMPLE}.", SRC)
v = d10.loc[order, "coef"].to_numpy()
tv = d10.loc[order, "t"].to_numpy()
pn = Panel(c, (box[0], box[1], box[2], box[3] - 20), (0.4, 5.6), lim(v, 0.2))
pn.yaxis(fmt="{:+.1f}")
for i, (x, y, tt) in enumerate(zip(range(1, 6), v, tv)):
    pn.bars([x], [y], 46, P["crimson"] if i == 0 else P["navy"] if i == 1 else P["gray_mid"])
    c.text(pn.X(x), pn.Y(y) + (6 if y < 0 else -34), f"{y:+.2f}", size=14, bold=True, color=P["ink"], anchor="ma")
    c.text(pn.X(x), pn.Y(y) + (24 if y < 0 else -16), f"(t={tt:.1f})", size=11.5, color=P["sub"], anchor="ma")
    c.text(pn.X(x), pn.y1 + 10, labs[i], size=12.5, color=P["charcoal"], anchor="ma")
c.save(FIG / "fig5_fm_explained.png")

# ------------------------------------------------------------------ Fig 6: 사건 연구 (2패널)
ev = pd.read_csv(TAB / "t6_event_time.csv")
c = LegacyCanvas(height=860)
box = c.exhibit_frame("Figure 6.", T["f6"], "과열 진입 월(0) 전후의 누적 고유수익률(왼쪽, %)과 투자자별 누적 순매수(오른쪽, 발행주식수 대비 %)",
                      f"사건 = 유동성 최상위 10% 진입. 거래 급증 상위/하위 = 최상위 10% 내 회전율 급증 3분위. 동일가중 평균, −6월부터 누적. 유니버스에서 이탈한 종목은 이후 평균에서 빠지므로 사후 구간은 다소 낙관적일 수 있음. 표본 {SAMPLE}.", SRC)
pl, prt = grid((box[0], box[1], box[2], box[3] - 24), 1, 2, hgap=110)
K = np.arange(-6, 13)
gsty = [("과열·거래 급증 상위", P["crimson"], 3.0), ("과열·거래 급증 하위", P["navy"], 2.4), ("비교: 유동성 중간(5~6분위)", P["gray_mid"], 2.0)]
cumr = {g: ev[ev["group"] == g].set_index("k")["ret"].reindex(K).cumsum() for g, _, _ in gsty}
allv = np.concatenate([v.to_numpy() for v in cumr.values()])
pn = Panel(c, pl, (-6.5, 12.5), lim(allv, 0.1))
pn.title("누적 고유수익률")
pn.band(-0.5, 0.5, P["zone"])
pn.yaxis(fmt="{:+.0f}")
pn.xaxis([(k, f"{k:+d}" if k else "0") for k in range(-6, 13, 3)])
pn.xlabel("과열 진입 월 기준 경과 개월")
for g, col, w in gsty:
    pn.line(K, cumr[g].to_numpy(), col, width=w)
    pn.dots(K, cumr[g].to_numpy(), col, r=2.6)
c.legend_row(pl[0], pl[1] - 58, [("line", col, g.replace("비교: ", "")) for g, col, _ in gsty], size=12, gap=16)
e = ev[ev["group"] == "과열·거래 급증 상위"].set_index("k").reindex(K)
isty = [("ind", "개인", P["crimson"], 3.0), ("frg", "외국인", P["navy"], 2.4), ("org", "기관", P["gray_mid"], 2.4)]
cumf = {k: e[k].cumsum() for k, _, _, _ in isty}
pn = Panel(c, prt, (-6.5, 12.5), lim(np.concatenate([v.to_numpy() for v in cumf.values()]), 0.1))
pn.title("'과열·거래 급증 상위' 종목의 투자자별 누적 순매수")
pn.band(-0.5, 0.5, P["zone"])
pn.yaxis(fmt="{:+.1f}")
pn.xaxis([(k, f"{k:+d}" if k else "0") for k in range(-6, 13, 3)])
pn.xlabel("과열 진입 월 기준 경과 개월")
for k, lab, col, w in isty:
    pn.line(K, cumf[k].to_numpy(), col, width=w)
    pn.dots(K, cumf[k].to_numpy(), col, r=2.6)
c.legend_row(prt[0], prt[1] - 58, [("line", col, lab) for _, lab, col, _ in isty], size=12)
c.save(FIG / "fig6_event_study.png")

# ------------------------------------------------------------------ Fig 7: SHAP — 유동성 반응곡선 (기본 vs 수급모형) + 수급 변수 곡선
dep = pd.read_csv(TAB / "m3_shap_dependence.csv")
dep = dep[dep["size"] >= 300]
c = LegacyCanvas(height=900)
box = c.exhibit_frame("Figure 7.", T["f7"], "랜덤포레스트의 변수별 SHAP 반응곡선: 익스포저(표준화 점수, 가로) → 다음 달 표준화 고유수익률 예측 기여(세로)",
                      f"기본모형 = 입력 4개(MSCI 대리모형과 동일). 수급모형 = 기본 + 개인·외국인 순매수, 회전율 급증, 최대 일수익률. 60개월 롤링 학습, 표본 외 {T.get('oos', '')}.", SRC)
panels = grid((box[0], box[1] + 4, box[2], box[3] + 10), 2, 2)
spec = [("유동성", [("base", "기본모형", P["gray_mid"]), ("flow", "수급모형", P["crimson"])]),
        ("개인 순매수", [("flow", "수급모형", P["crimson"])]),
        ("외국인 순매수", [("flow", "수급모형", P["crimson"])]),
        ("회전율 급증", [("flow", "수급모형", P["crimson"])])]
sel = dep[dep["feature"].isin([s[0] for s in spec])]
yl = lim(sel["mean"].to_numpy(), 0.1)
for (feat, lines), pb in zip(spec, panels):
    pn = Panel(c, pb, (-2.6, 2.6), yl)
    pn.title(feat)
    pn.yaxis(fmt="{:+.2f}", n=4, size=11.5)
    pn.xaxis([(x, f"{x:+d}" if x else "0") for x in (-2, -1, 0, 1, 2)], size=11.5)
    for m, lab, col in lines:
        dd = dep[(dep["feature"] == feat) & (dep["model"] == m)].sort_values("x")
        pn.line(dd["x"], dd["mean"], col, width=2.6)
c.legend_row(box[0], box[1] - 30, [("line", P["gray_mid"], "기본모형(입력 4개)"), ("line", P["crimson"], "수급모형(입력 8개)")])
c.save(FIG / "fig7_shap_dependence.png")

# ------------------------------------------------------------------ Fig 8: 유동성 x 개인 순매수 히트맵 (실현 수익률)
g = pd.read_csv(TAB / "m5_liq_x_retail_grid.csv")
xl = ["<-1.5", "-1.5~-0.75", "-0.75~0", "0~0.75", "0.75~1.5", ">1.5"]
yl_ = ["강한 순매수", "순매수", "중립", "순매도", "강한 순매도"]
c = LegacyCanvas()
box = c.exhibit_frame("Figure 8.", T["f8"], "유동성(가로, 표준화 점수) × 직전 1개월 개인 순매수(세로) 구간별 다음 달 실현 고유수익률 (월 %, 동일가중)",
                      f"칸 안 숫자 = 평균 고유수익률, 괄호 = 관측 수(천). 붉을수록 부진. 표본 외 구간 {T.get('oos', '')}.", SRC)
gx0, gy0, gx1, gy1 = box[0] + 70, box[1] - 14, box[2] - 10, box[3] - 12
cw, ch = (gx1 - gx0) / len(xl), (gy1 - gy0) / len(yl_)
vmax = np.nanmax(np.abs(g["real"]))


def shade(v):
    a = min(1.0, abs(v) / vmax)
    base = (200, 16, 46) if v < 0 else (31, 78, 121)
    rgb = tuple(int(255 + (b - 255) * a * 0.85) for b in base)
    return "#%02X%02X%02X" % rgb


for i, yb in enumerate(yl_):
    c.text(gx0 - 10, gy0 + (i + 0.5) * ch, yb, size=13, bold=True, color=P["ink"], anchor="rm")
    for j, xb in enumerate(xl):
        r = g[(g["ib"] == yb) & (g["lb"] == xb)]
        x0, y0 = gx0 + j * cw, gy0 + i * ch
        if len(r) and r["n"].iloc[0] >= 100:
            v = r["real"].iloc[0]
            c.rect(x0 + 1, y0 + 1, x0 + cw - 1, y0 + ch - 1, fill=shade(v))
            dark = abs(v) / vmax > 0.55
            c.text(x0 + cw / 2, y0 + ch / 2 - 8, f"{v:+.2f}", size=16, bold=True, color="#FFFFFF" if dark else P["ink"], anchor="mm")
            c.text(x0 + cw / 2, y0 + ch / 2 + 14, f"({r['n'].iloc[0] / 1000:.1f})", size=11, color="#FFFFFF" if dark else P["sub"], anchor="mm")
        else:
            c.rect(x0 + 1, y0 + 1, x0 + cw - 1, y0 + ch - 1, fill=P["zone"])
for j, xb in enumerate(xl):
    c.text(gx0 + (j + 0.5) * cw, gy1 + 10, xb, size=13, color=P["charcoal"], anchor="ma")
c.text((gx0 + gx1) / 2, gy1 + 32, "유동성 익스포저 (오른쪽일수록 거래 과열)", size=12, color=P["sub"], anchor="ma")
c.save(FIG / "fig8_liq_retail_heatmap.png")

# ------------------------------------------------------------------ Fig 9: 강건성
rb = pd.read_csv(TAB / "t7_robustness.csv")
order = ["전체", "2009-2017", "2018-2026", "KOSPI", "KOSDAQ", "대형(시총 중앙값 이상)", "소형(시총 중앙값 미만)", "2020-21 제외"]
order = [o for o in order if o in set(rb["sample"])]
c = LegacyCanvas()
box = c.exhibit_frame("Figure 9.", T["f9"], "하위표본별 과열 종목(유동성 최상위 10%)의 다음 달 고유수익률: 거래 급증 상위 1/3 vs 하위 1/3 (월 %)", NOTE_RET, SRC)
a = rb[rb["portfolio"] == "과열·거래급증 상위"].set_index("sample").loc[order]
b = rb[rb["portfolio"] == "과열·거래급증 하위"].set_index("sample").loc[order]
xs = np.arange(1, len(order) + 1)
pn = Panel(c, (box[0], box[1], box[2], box[3] - 16), (0.4, len(order) + 0.6), lim(np.concatenate([a["mean"], b["mean"]])))
pn.yaxis(fmt="{:+.1f}")
pn.bars(xs, b["mean"].to_numpy(), 22, P["navy"], offset=-24)
pn.bars(xs, a["mean"].to_numpy(), 22, P["crimson"], offset=24)
bar_labels(c, pn, xs, b["mean"].to_numpy(), off=-24, bold=False)
bar_labels(c, pn, xs, a["mean"].to_numpy(), off=24)
for x, o in zip(xs, order):
    c.text(pn.X(x), pn.y1 + 10, o.replace("(시총 중앙값 이상)", "주").replace("(시총 중앙값 미만)", "주"), size=12.5, color=P["charcoal"], anchor="ma")
c.legend_row(box[0], box[1] - 24, [("bar", P["crimson"], "과열 · 거래 급증 상위 1/3"), ("bar", P["navy"], "과열 · 거래 급증 하위 1/3")])
c.save(FIG / "fig9_robustness.png")
print("saved figures to", FIG)
