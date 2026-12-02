"""분석 보강: 강건성, 재검정, 금리·환율 국면, 회전율 절감 -> results/tables/r*.csv

  r1  하위표본(시기·시장·규모)별 10분위 스프레드
  r2  자기상관 보정(Newey-West, 시차 6) t값과 블록 부트스트랩(블록 6개월, 5,000회)으로 본 모형 간 차이
  r3  금리·환율·변동성·추세 국면별 팩터 수익률 (ECOS: CD 91일물, 원/달러)
  r4  회전율 절감 규칙(신호 3개월 평활, 보유 완충)의 회전율과 비용 차감 성과
입력: data/processed/model_zoo_panel.parquet (35_compare_models.py 가 저장)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROC, TAB, RAW = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
pd.set_option("display.width", 250)
ev = pd.read_parquet(PROC / "model_zoo_panel.parquet")
NAMES = {"lin": "선형 · 15", "nn1_15": "신경망 기본 · 15", "nn2_15": "신경망 개선 · 15", "nn2_4": "신경망 개선 · 4", "rf_15": "랜덤포레스트 · 15", "rf_4": "랜덤포레스트 · 4"}
SIG = [k for k in NAMES if k in ev.columns]
MAIN = [k for k in ["nn2_4", "rf_4", "nn2_15", "rf_15"] if k in SIG]
rng = np.random.default_rng(7)


def spread(df, col, w="w"):
    q = df.groupby("date")[col].transform(lambda x: pd.qcut(x.rank(method="first"), 10, labels=False) if len(x) >= 50 else np.nan) + 1
    d = df.assign(q=q, rw=df["spec_fwd"] * df[w])
    g = d[d["q"].isin([1, 10])].groupby(["date", "q"])[["rw", w]].sum()
    t = (g["rw"] / g[w]).unstack("q") * 100
    return t[10] - t[1]


def nw_t(x, lag=6):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n, e = len(x), x - x.mean()
    v = e @ e / n
    for l in range(1, lag + 1):
        v += 2 * (1 - l / (lag + 1)) * (e[l:] @ e[:-l]) / n
    return x.mean() / np.sqrt(v / n)


# ------------------------------------------------------------ r1 하위표본
half = ev["date"] < ev["date"].quantile(0.5)
big = ev["mcap"] >= ev.groupby("date")["mcap"].transform("median")
subs = {"전체": np.ones(len(ev), bool), f"전반(~{ev.loc[half, 'date'].max().year})": half.to_numpy(), f"후반({ev.loc[~half, 'date'].min().year}~)": (~half).to_numpy(),
        "KOSPI": (~ev["kosdaq"]).to_numpy(), "KOSDAQ": ev["kosdaq"].to_numpy(), "대형주": big.to_numpy(), "소형주": (~big).to_numpy()}
rows = []
for sn, m in subs.items():
    for col in SIG:
        sp = spread(ev[m], col).dropna()
        rows.append(dict(sample=sn, model=NAMES[col], ann=sp.mean() * 12, t_nw=nw_t(sp), n=len(sp)))
r1 = pd.DataFrame(rows)
r1.to_csv(TAB / "r1_subsample_spread.csv", index=False, encoding="utf-8-sig")
print("[r1] 하위표본별 10분위 스프레드 연율 % (괄호 = Newey-West t)")
tab = r1.pivot(index="sample", columns="model", values="ann").round(1).astype(str) + " (" + r1.pivot(index="sample", columns="model", values="t_nw").round(1).astype(str) + ")"
print(tab.loc[list(subs), [NAMES[c] for c in SIG]].to_string())

# ------------------------------------------------------------ r2 모형 간 차이 재검정
fr = pd.read_csv(TAB / "m2_model_zoo_factor_returns.csv", index_col=0, parse_dates=True)
fr.columns = [c.replace("(릿지)", "").replace(" · 입력 ", " · ") for c in fr.columns]
sps = pd.DataFrame({NAMES[c]: spread(ev, c) for c in SIG})


def block_boot(a, b, stat, n_boot=5000, block=6):
    """a, b 같은 달끼리 묶어 블록 부트스트랩. stat(a) - stat(b) 의 분포."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = len(a)
    nb = int(np.ceil(n / block))
    out = np.empty(n_boot)
    for i in range(n_boot):
        st = rng.integers(0, n - block + 1, nb)
        ix = (st[:, None] + np.arange(block)[None, :]).ravel()[:n]
        out[i] = stat(a[ix]) - stat(b[ix])
    return out


ir = lambda x: x.mean() / x.std() * np.sqrt(12)  # noqa: E731
mean12 = lambda x: x.mean() * 12  # noqa: E731
pairs = [("rf_4", "nn2_4"), ("rf_15", "nn2_15"), ("nn2_15", "nn1_15"), ("nn2_4", "nn2_15"), ("rf_4", "rf_15"), ("nn2_15", "lin")]
rows = []
for a, b in pairs:
    if a not in SIG or b not in SIG:
        continue
    A, B = NAMES[a], NAMES[b]
    for lab, df, stat, sname in [("스프레드", sps, mean12, "연율 차(%p)"), ("팩터수익률", fr, ir, "IR 차")]:
        j = df[[A, B]].dropna()
        bs = block_boot(j[A], j[B], stat)
        est = stat(j[A].to_numpy()) - stat(j[B].to_numpy())
        rows.append(dict(비교=f"{A} - {B}", 지표=f"{lab} {sname}", 추정=est, 하한95=np.quantile(bs, 0.025), 상한95=np.quantile(bs, 0.975),
                         p양측=2 * min((bs <= 0).mean(), (bs >= 0).mean()), nw_t=nw_t(j[A] - j[B])))
r2 = pd.DataFrame(rows)
r2.to_csv(TAB / "r2_model_difference_tests.csv", index=False, encoding="utf-8-sig")
print("\n[r2] 모형 간 차이: 블록 부트스트랩 95% 구간과 양측 p값, Newey-West t")
print(r2.round(3).to_string(index=False))

# ------------------------------------------------------------ r3 국면
mk = pd.read_parquet(PROC / "market.parquet")
ec = pd.read_parquet(RAW / "ecos" / "ecos_daily.parquet").ffill()
me = ec.groupby([ec.index.year, ec.index.month]).last()
me.index = pd.to_datetime([f"{y}-{m:02d}-01" for y, m in me.index]) + pd.offsets.MonthEnd(0)
reg = pd.DataFrame(index=fr.index)
key = reg.index + pd.offsets.MonthEnd(0)
d_rate = (me["cd91"] - me["cd91"].shift(6)).reindex(key).to_numpy()
d_fx = (me["usdkrw"] / me["usdkrw"].shift(6) - 1).reindex(key).to_numpy()
reg["금리"] = np.select([d_rate >= 0.25, d_rate <= -0.25], ["금리 상승기", "금리 하락기"], "금리 보합기")
reg["환율"] = np.select([d_fx >= 0.03, d_fx <= -0.03], ["원화 약세기", "원화 강세기"], "환율 보합기")
reg["변동성"] = np.where(mk["vol63"].reindex(reg.index) >= 0.20, "고변동", "저변동")
reg["추세"] = np.where(mk["ret12"].reindex(reg.index) > 0, "상승장", "하락장")
reg.to_csv(TAB / "r3_regimes_monthly.csv", encoding="utf-8-sig")
cols = [NAMES[c] for c in MAIN]
rows = []
for dim in ["금리", "환율", "변동성", "추세"]:
    for r, idx in reg.groupby(dim).groups.items():
        for c in cols:
            x = fr.loc[idx, c].dropna()
            rows.append(dict(구분=dim, 국면=r, 모형=c, 개월=len(x), 연수익률=x.mean() * 12, IR=ir(x), t=x.mean() / x.std() * np.sqrt(len(x))))
r3 = pd.DataFrame(rows)
r3.to_csv(TAB / "r3_factor_return_by_regime.csv", index=False, encoding="utf-8-sig")
print("\n[r3] 국면별 팩터 수익률 IR (괄호 = 개월 수) — 국면은 예측 시점 기준 직전 6개월 변화로 분류")
t3 = r3.pivot(index=["구분", "국면"], columns="모형", values="IR").round(2)
t3["개월"] = r3.drop_duplicates(["구분", "국면"]).set_index(["구분", "국면"])["개월"]
print(t3.to_string())
# 국면 간 차이 F-검정 대용: 각 구분에서 최고-최저 국면 Welch t
rows = []
for dim in ["금리", "환율", "변동성", "추세"]:
    for c in cols:
        g = {r: fr.loc[idx, c].dropna() for r, idx in reg.groupby(dim).groups.items()}
        hi, lo = max(g, key=lambda k: g[k].mean()), min(g, key=lambda k: g[k].mean())
        a, b = g[hi], g[lo]
        rows.append(dict(구분=dim, 모형=c, 최고=hi, 최저=lo, 월차=a.mean() - b.mean(), t=(a.mean() - b.mean()) / np.sqrt(a.var() / len(a) + b.var() / len(b))))
r3t = pd.DataFrame(rows)
r3t.to_csv(TAB / "r3_regime_tests.csv", index=False, encoding="utf-8-sig")
print("\n     국면 간 최고-최저 차이 (월 %p, Welch t) — 사후적으로 최고·최저를 골랐으므로 t는 과대평가됨")
print(r3t.round(2).to_string(index=False))

# ------------------------------------------------------------ r4 회전율 절감
def legs_perf(df, col, rule):
    """rule: 'base' 매월 상·하위 10% 교체 / 'buffer' 10% 진입·20% 이탈."""
    df = df.sort_values(["date", "code"])
    pct = df.groupby("date")[col].rank(pct=True)
    res = {}
    for leg in ("long", "short"):
        rk = pct if leg == "long" else 1 - pct + 1e-9
        enter, stay = rk > 0.90, rk > 0.80
        if rule == "base":
            hold = enter
        else:
            E = enter.groupby([df["date"], df["code"]]).first().unstack(fill_value=False)
            S = stay.groupby([df["date"], df["code"]]).first().unstack(fill_value=False)
            H = np.zeros(E.shape, bool)
            prev = np.zeros(E.shape[1], bool)
            for i in range(E.shape[0]):
                prev = E.to_numpy()[i] | (prev & S.to_numpy()[i])
                H[i] = prev
            hold = pd.Series(pd.DataFrame(H, index=E.index, columns=E.columns).stack().reindex(pd.MultiIndex.from_arrays([df["date"], df["code"]])).to_numpy(), index=df.index).fillna(False)
        d = df[hold.to_numpy()].copy()
        d["wn"] = d["w"] / d.groupby("date")["w"].transform("sum")
        W = d.pivot(index="date", columns="code", values="wn").fillna(0.0)
        res[leg] = ((d["wn"] * d["spec_fwd"]).groupby(d["date"]).sum() * 100, 0.5 * W.diff().abs().sum(axis=1), d.groupby("date")["code"].count().mean())
    gross = (res["long"][0] - res["short"][0]).iloc[1:]
    to = (res["long"][1] + res["short"][1]).iloc[1:]
    return gross, to, (res["long"][2] + res["short"][2]) / 2


ev = ev.sort_values(["code", "date"])
rows = []
for col in MAIN:
    gap = ev.groupby("code")["date"].diff().dt.days
    sm = ev.groupby("code")[col].transform(lambda x: x.rolling(3, min_periods=1).mean())
    ev[col + "_sm"] = np.where(gap.fillna(31) < 45, sm, ev[col])
    for lab, c2, rule in [("기본(매월 교체)", col, "base"), ("신호 3개월 평활", col + "_sm", "base"), ("보유 완충(10% 진입·20% 이탈)", col, "buffer"),
                          ("평활 + 완충", col + "_sm", "buffer")]:
        gross, to, nh = legs_perf(ev, c2, rule)
        row = dict(모형=NAMES[col], 규칙=lab, 평균종목수=nh, 월회전율합=to.mean() * 100, 스프레드=gross.mean() * 12)
        for cst in (0.0015, 0.003, 0.005):
            net = gross - 2 * cst * to * 100
            row[f"비용차감 편도{cst * 100:.2f}%"] = net.mean() * 12
            row[f"IR 편도{cst * 100:.2f}%"] = ir(net)
        row["손익분기 편도(%)"] = gross.mean() / (2 * to.mean() * 100) * 100
        rows.append(row)
r4 = pd.DataFrame(rows)
r4.to_csv(TAB / "r4_turnover_rules.csv", index=False, encoding="utf-8-sig")
print("\n[r4] 회전율 절감 규칙 (스프레드·비용차감 = 연율 %)")
print(r4.round(2).to_string(index=False))
