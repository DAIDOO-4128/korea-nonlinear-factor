"""거래 과열 종목은 왜 부진한가: 수급으로 분해 -> results/tables/*.csv

수익률은 모두 '다음 달 고유수익률'(선형 팩터모형 잔차, 월 %), 포트폴리오는 √시가총액 가중.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROC, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 250)
INV = {"ind": "개인", "frg": "외국인", "org": "기관"}

p = pd.read_parquet(PROC / "panel.parquet").merge(pd.read_parquet(PROC / "flows_monthly.parquet"), on=["date", "code"], how="inner")
p_all = p[p["spec_fwd"].notna()].reset_index(drop=True)   # 2005~ (개인 순매수는 2009.4~)
p = p_all[p_all["ind_1m"].notna()].reset_index(drop=True)
p["w"] = np.sqrt(p["mcap"])
p["r"] = p["spec_fwd"] * 100
months = np.sort(p["date"].unique())
print(f"표본: {pd.Timestamp(months[0]).date()} ~ {pd.Timestamp(months[-1]).date()}, {len(months)}개월, 월평균 {len(p) / len(months):.0f}종목")


def qcut_m(df, key, n, by=("date",)):
    return df.groupby(list(by))[key].transform(lambda x: pd.qcut(x.rank(method="first"), n, labels=False) if x.notna().sum() >= n * 5 else np.nan) + 1


def port(df, keys, val="r"):
    """월별 x 그룹별 가중평균 -> (월 x 그룹) 표."""
    d = df.dropna(subset=[val])
    g = d.assign(rw=d[val] * d["w"]).groupby(["date"] + keys)[["rw", "w"]].sum()
    return (g["rw"] / g["w"]).unstack(keys)


def ms(s):
    s = s.dropna()
    return pd.Series(dict(mean=s.mean(), t=s.mean() / s.std() * np.sqrt(len(s)), n=len(s)))


def zs(df, key):
    def f(x):
        lo, hi = np.nanpercentile(x, [1, 99])
        x = x.clip(lo, hi)
        return (x - x.mean()) / x.std()
    return df.groupby("date")[key].transform(f)


p["liq_d"] = qcut_m(p, "liq", 10)
p["liq_q"] = qcut_m(p, "liq", 5)

# ------------------------------------------------------------ 1. 사실: 유동성 10분위별 고유수익률
t1 = port(p, ["liq_d"])
res1 = t1.apply(ms).T
res1.to_csv(OUT / "t1_liq_decile_returns.csv", encoding="utf-8-sig")
print("\n[1] 유동성 10분위별 다음 달 고유수익률 (월 %)")
print(res1.round(2).T.to_string())

# ------------------------------------------------------------ 2. 과열 종목은 어떤 종목인가
prof_cols = {"ind_1m": "개인 순매수(1M, 주식수 대비 %)", "frg_1m": "외국인 순매수", "org_1m": "기관 순매수", "ind_int_1m": "개인 순매수 강도(거래량 대비)",
             "abn_turn": "회전율 급증(log 1M/12M)", "max1": "1M 최대 일수익률", "n_big": "+10% 급등일 수", "strev": "직전 1M 수익률(log)", "mom": "12-1M 모멘텀(log)",
             "resvol": "잔차변동성(연)", "frg_ratio": "외국인 지분율(%)", "kosdaq": "KOSDAQ 비중", "close": "주가(원)", "mcap_eok": "시가총액(억원)"}
p["mcap_eok"] = p["mcap"] / 1e8
p["turn_1m_pct"] = np.exp(p["stom"]) * 100
prof = p.groupby(["date", "liq_d"])[list(prof_cols) + ["turn_1m_pct"]].median().groupby("liq_d").mean()
prof["kosdaq"] = p.groupby(["date", "liq_d"])["kosdaq"].mean().groupby("liq_d").mean()
prof = prof.rename(columns={**prof_cols, "turn_1m_pct": "1M 회전율(%)"})
prof.T.to_csv(OUT / "t2_liq_decile_profile.csv", encoding="utf-8-sig")
print("\n[2] 유동성 10분위별 특성 (월별 횡단면 중앙값의 시계열 평균)")
print(prof.T.round(3).to_string())

# ------------------------------------------------------------ 3. 유동성 5분위 x 조건변수 3분위 (조건부 이중 정렬)
cond_vars = {"ind_1m": "개인 순매수(1M)", "frg_1m": "외국인 순매수(1M)", "org_1m": "기관 순매수(1M)", "ind_3m": "개인 순매수(3M)",
             "ind_int_1m": "개인 순매수 강도", "abn_turn": "회전율 급증", "max1": "최대 일수익률", "strev": "직전 1M 수익률"}
rows = []
for v, nm in cond_vars.items():
    p["c3"] = qcut_m(p, v, 3, by=("date", "liq_q"))
    tb = port(p, ["liq_q", "c3"])
    for q in range(1, 6):
        for c in (1, 2, 3):
            m = ms(tb[(q, c)])
            rows.append(dict(var=nm, liq_q=q, tercile=c, mean=m["mean"], t=m["t"]))
        m = ms(tb[(q, 3)] - tb[(q, 1)])
        rows.append(dict(var=nm, liq_q=q, tercile="3-1", mean=m["mean"], t=m["t"]))
ds = pd.DataFrame(rows)
ds.to_csv(OUT / "t3_double_sort.csv", index=False, encoding="utf-8-sig")
print("\n[3] 유동성 5분위(행) x 조건변수 3분위(열): 다음 달 고유수익률 월 % (괄호 t)")
for nm in cond_vars.values():
    d = ds[ds["var"] == nm]
    tab = d.pivot(index="liq_q", columns="tercile", values="mean").round(2).astype(str) + " (" + d.pivot(index="liq_q", columns="tercile", values="t").round(1).astype(str) + ")"
    print(f"\n  조건변수: {nm}  (1=하위, 3=상위)")
    print(tab.to_string())

# ------------------------------------------------------------ 4. 최상위 10분위 내부: 개인 순매수 3분위
p["d10_ind3"] = qcut_m(p[p["liq_d"] == 10], "ind_1m", 3).reindex(p.index)
t4 = port(p[p["liq_d"] == 10], ["d10_ind3"])
res4 = pd.concat([t4.apply(ms).T, ms(t4[3] - t4[1]).to_frame("3-1").T])
res4.to_csv(OUT / "t4_top_decile_by_retail.csv", encoding="utf-8-sig")
print("\n[4] 유동성 최상위 10% 내 개인 순매수 3분위별 수익률 (월 %)")
print(res4.round(2).to_string())
g = p[p["liq_d"] == 10].groupby(["date", "d10_ind3"])[["ind_1m", "frg_1m", "org_1m", "strev", "abn_turn"]].median().groupby("d10_ind3").mean()
print(g.round(3).to_string())
res4b = []
for v, nm in [("abn_turn", "회전율 급증"), ("max1", "최대 일수익률"), ("ind_1m", "개인 순매수")]:
    p["d10_" + v] = qcut_m(p[p["liq_d"] == 10], v, 3).reindex(p.index)
    tb = port(p[p["liq_d"] == 10], ["d10_" + v])
    for c3, ser in [(1, tb[1]), (2, tb[2]), (3, tb[3]), ("3-1", tb[3] - tb[1])]:
        m = ms(ser)
        res4b.append(dict(var=nm, tercile=c3, mean=m["mean"], t=m["t"]))
res4b = pd.DataFrame(res4b)
res4b.to_csv(OUT / "t4b_top_decile_splits.csv", index=False, encoding="utf-8-sig")
print("\n[4b] 유동성 최상위 10% 내부 3분위별 수익률 (월 %, 괄호 t)")
print((res4b.pivot(index="var", columns="tercile", values="mean").round(2).astype(str) + " (" + res4b.pivot(index="var", columns="tercile", values="t").round(1).astype(str) + ")").to_string())

# ------------------------------------------------------------ 5. Fama-MacBeth: 최상위 10분위 더미의 부진이 무엇으로 설명되는가
for v in ["ind_1m", "frg_1m", "org_1m", "ind_3m", "abn_turn", "max1", "n_big", "strev", "ind_int_1m"]:
    p[v + "_z"] = zs(p, v)
p["D10"] = (p["liq_d"] == 10).astype(float)
p["D1"] = (p["liq_d"] == 1).astype(float)
ind_hi = qcut_m(p, "ind_1m", 3) == 3
p["D10_indhi"] = p["D10"] * ind_hi
p["indhi"] = ind_hi.astype(float)
p["D10_spk"] = (p["d10_abn_turn"] == 3).astype(float)
p["D10_max"] = (p["d10_max1"] == 3).astype(float)
p["D10_ind"] = (p["d10_ind_1m"] == 3).astype(float)
specs = {
    "(1) 기본": ["D1", "D10"],
    "(2) +수급": ["D1", "D10", "ind_1m_z", "frg_1m_z"],
    "(3) +과열지표": ["D1", "D10", "abn_turn_z", "max1_z", "n_big_z"],
    "(4) +수급+과열": ["D1", "D10", "ind_1m_z", "frg_1m_z", "abn_turn_z", "max1_z", "n_big_z"],
    "(5) 개인매수 상호작용": ["D1", "D10", "indhi", "D10_indhi"],
    "(6) 전부": ["D1", "D10", "indhi", "D10_indhi", "frg_1m_z", "abn_turn_z", "max1_z", "n_big_z"],
    "(7) 개인매수 상위 분리": ["D1", "D10", "D10_ind"],
    "(8) 거래급증 상위 분리": ["D1", "D10", "D10_spk"],
    "(9) 급등 상위 분리": ["D1", "D10", "D10_max"],
    "(10) 급증·급등 분리": ["D1", "D10", "D10_spk", "D10_max"],
}
fm_rows = []
for sname, cols in specs.items():
    coefs = []
    for dt, g in p.groupby("date"):
        g = g.dropna(subset=cols)
        X = np.column_stack([np.ones(len(g)), g[cols].to_numpy(float)])
        sw = np.sqrt(g["w"].to_numpy())
        b, *_ = np.linalg.lstsq(X * sw[:, None], g["r"].to_numpy() * sw, rcond=None)
        coefs.append(b[1:])
    c = pd.DataFrame(coefs, columns=cols)
    for col in cols:
        fm_rows.append(dict(spec=sname, var=col, coef=c[col].mean(), t=c[col].mean() / c[col].std() * np.sqrt(len(c))))
fm = pd.DataFrame(fm_rows)
fm.to_csv(OUT / "t5_fama_macbeth.csv", index=False, encoding="utf-8-sig")
print("\n[5] Fama-MacBeth 회귀 (종속: 다음 달 고유수익률 월 %, √시총 가중) — 계수 (t)")
tab = fm.pivot(index="var", columns="spec", values="coef").round(2).astype(str) + " (" + fm.pivot(index="var", columns="spec", values="t").round(1).astype(str) + ")"
print(tab.replace("nan (nan)", "").to_string())

# ------------------------------------------------------------ 6. 사건 연구: 과열 진입 전후의 수익률과 수급
codes = np.sort(p["code"].unique())
full = pd.read_parquet(PROC / "panel.parquet", columns=["date", "code", "spec_fwd"])
fl = pd.read_parquet(PROC / "flows_monthly.parquet", columns=["date", "code", "ind_m", "frg_m", "org_m"])
all_m = np.sort(full[full["date"] >= months[0] - np.timedelta64(400, "D")]["date"].unique())
R = full.pivot(index="date", columns="code", values="spec_fwd").reindex(index=all_m, columns=codes).to_numpy() * 100
F = {k: fl.pivot(index="date", columns="code", values=k + "_m").reindex(index=all_m, columns=codes).to_numpy() for k in INV}
mi = pd.Index(all_m)
ci = pd.Index(codes)
groups = {
    "과열 전체(유동성 상위 10%)": p["liq_d"] == 10,
    "과열·개인 순매수 상위": (p["liq_d"] == 10) & (p["d10_ind3"] == 3),
    "과열·개인 순매수 하위": (p["liq_d"] == 10) & (p["d10_ind3"] == 1),
    "과열·거래 급증 상위": (p["liq_d"] == 10) & (p["d10_abn_turn"] == 3),
    "과열·거래 급증 하위": (p["liq_d"] == 10) & (p["d10_abn_turn"] == 1),
    "비교: 유동성 중간(5~6분위)": p["liq_d"].isin([5, 6]),
}
K = np.arange(-6, 13)
ev = []
for gname, mask in groups.items():
    e = p[mask]
    j0 = mi.get_indexer(e["date"])
    c0 = ci.get_indexer(e["code"])
    for k in K:
        jr = j0 + k - 1          # k월 수익률 = (k-1)월 말 행의 spec_fwd
        jf = j0 + k              # k월 수급 = k월 말 행의 *_m
        ok_r = (jr >= 0) & (jr < len(all_m))
        ok_f = (jf >= 0) & (jf < len(all_m))
        row = dict(group=gname, k=k, ret=np.nanmean(R[jr[ok_r], c0[ok_r]]), n=int(np.isfinite(R[jr[ok_r], c0[ok_r]]).sum()))
        for inv in INV:
            row[inv] = np.nanmean(F[inv][jf[ok_f], c0[ok_f]])
        ev.append(row)
ev = pd.DataFrame(ev)
ev.to_csv(OUT / "t6_event_time.csv", index=False, encoding="utf-8-sig")
print("\n[6] 사건 연구: 과열 진입(k=0) 전후 월별 고유수익률(%)과 투자자별 순매수(주식수 대비 %), 동일가중")
for gname in groups:
    d = ev[ev["group"] == gname].set_index("k")
    print(f"\n  {gname}  (사건 수 {int(d.loc[0, 'n']):,})")
    print(d[["ret", "ind", "frg", "org"]].T.round(2).to_string())
    print("   누적 고유수익률: 진입 전 6개월 %.1f%%, 진입 후 12개월 %.1f%%" % (d.loc[-5:0, "ret"].sum(), d.loc[1:12, "ret"].sum()))

# ------------------------------------------------------------ 7. 강건성: 하위표본별 '과열·개인매수 상위' vs '과열·개인매수 하위'
rb = []
subs = {
    "전체": np.ones(len(p), bool),
    "2009-2017": (p["date"] < "2018").to_numpy(),
    "2018-2026": (p["date"] >= "2018").to_numpy(),
    "KOSPI": (~p["kosdaq"]).to_numpy(),
    "KOSDAQ": p["kosdaq"].to_numpy(),
    "대형(시총 중앙값 이상)": (p["mcap"] >= p.groupby("date")["mcap"].transform("median")).to_numpy(),
    "소형(시총 중앙값 미만)": (p["mcap"] < p.groupby("date")["mcap"].transform("median")).to_numpy(),
    "2020-21 제외": (~p["date"].dt.year.isin([2020, 2021])).to_numpy(),
}
for sname, m in subs.items():
    s = p[m].copy()
    s["ld"] = qcut_m(s, "liq", 10)
    top = s[s["ld"] == 10].copy()
    top["i3"] = qcut_m(top, "ind_1m", 3)
    top["s3"] = qcut_m(top, "abn_turn", 3)
    a = port(s, ["ld"])
    b = port(top, ["i3"])
    sp3 = port(top, ["s3"])
    mid = (a[5] + a[6]) / 2
    for lab, ser in [("과열(D10)", a[10]), ("과열-중간(D10-D5·6)", a[10] - mid), ("과열·개인매수 상위", b[3]), ("과열·개인매수 하위", b[1]), ("상위-하위", b[3] - b[1]),
                     ("과열·거래급증 상위", sp3[3]), ("과열·거래급증 하위", sp3[1]), ("급증 상위-하위", sp3[3] - sp3[1])]:
        x = ms(ser)
        rb.append(dict(sample=sname, portfolio=lab, mean=x["mean"], t=x["t"], n=int(x["n"])))
rb = pd.DataFrame(rb)
rb.to_csv(OUT / "t7_robustness.csv", index=False, encoding="utf-8-sig")
print("\n[7] 강건성: 하위표본별 월 % (t)")
tab = rb.pivot(index="sample", columns="portfolio", values="mean").round(2).astype(str) + " (" + rb.pivot(index="sample", columns="portfolio", values="t").round(1).astype(str) + ")"
print(tab.loc[list(subs)].to_string())
p.drop(columns=["c3"]).to_parquet(PROC / "analysis_panel.parquet")
