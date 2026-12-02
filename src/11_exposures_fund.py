"""재무 디스크립터(월말, 시점 일치) -> data/processed/expo_fund.parquet, sector.parquet

KRX (2002~): 주당 BPS·EPS·DPS x 상장주식수 = 자본총계 B, 순이익 E, 배당총액 D  (액면분할 영향 제거)
  bp = B/시총, ep = E/시총, dy = D/시총, roe = E/B
  e_growth = (E_t - E_{t-12}) / |B_{t-12}|,  b_growth = ln(B_t / B_{t-12})
  KRX 값은 공시된 최근 결산 기준이므로 그 자체로 시점 일치(point-in-time).
DART (2016~): 다중회사 주요계정. 접수일(rcept_no 앞 8자리)이 월말 이전인 최신 보고서만 사용.
  lev = 부채총계/자산총계 (최신 보고서),  이하 사업보고서(연간) 기준:
  sp = 매출액/시총, op_a = 영업이익/자산총계, s_growth = ln(매출 당기/전기), a_growth = ln(자산 당기/전기)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAW, PROC = Path(sys.argv[1]), Path(sys.argv[2])
px = pd.read_parquet(PROC / "expo_price.parquet", columns=["date", "code", "mcap", "close"])
px["shares"] = px["mcap"] / px["close"]

# ------------------------------------------------------------ KRX 펀더멘털
fr = []
for f in sorted((RAW / "krx" / "fund").glob("*.parquet")):
    d = pd.read_parquet(f)
    d = d.rename(columns={d.columns[0]: "code"})
    d["date"] = pd.Timestamp(f.stem)
    fr.append(d[["date", "code", "BPS", "EPS", "DPS", "PER", "PBR", "DIV"]])
k = pd.concat(fr, ignore_index=True)
k["code"] = k["code"].astype(str).str.zfill(6)
p = px.merge(k, on=["date", "code"], how="left")
has = p["BPS"].notna() & ~((p["BPS"] == 0) & (p["EPS"] == 0))      # 둘 다 0이면 미제공으로 간주
p["B"] = np.where(has & (p["BPS"] > 0), p["BPS"] * p["shares"], np.nan)
p["E"] = np.where(has, p["EPS"] * p["shares"], np.nan)
p["D"] = np.where(has, p["DPS"] * p["shares"], np.nan)
p["bp"] = p["B"] / p["mcap"]
p["ep"] = p["E"] / p["mcap"]
p["dy"] = p["D"] / p["mcap"]
p["roe"] = (p["E"] / p["B"]).clip(-2, 2)
p = p.sort_values(["code", "date"])
g = p.groupby("code")
lagdate = g["date"].shift(12)
ok12 = ((p["date"].dt.year - lagdate.dt.year) * 12 + (p["date"].dt.month - lagdate.dt.month)) == 12
B12, E12 = g["B"].shift(12).where(ok12), g["E"].shift(12).where(ok12)
p["e_growth"] = ((p["E"] - E12) / B12.abs()).clip(-2, 2)
with np.errstate(invalid="ignore", divide="ignore"):
    p["b_growth"] = np.log(p["B"] / B12).clip(-2, 2)
print("KRX 커버리지(연도별, 유니버스 대비):")
print(p.groupby(p["date"].dt.year)[["bp", "ep", "dy", "roe", "e_growth", "b_growth"]].apply(lambda x: x.notna().mean()).round(2).iloc[::3].to_string())

# ------------------------------------------------------------ KRX 업종
sec = []
for f in sorted((RAW / "krx" / "sector").glob("*.parquet")):
    d = pd.read_parquet(f)
    d = d.rename(columns={d.columns[0]: "code"})
    dt, mk = f.stem.split("_")
    sec.append(pd.DataFrame({"date": pd.Timestamp(dt), "code": d["code"].astype(str).str.zfill(6), "sector": d["업종명"].astype(str), "market": mk}))
sec = pd.concat(sec, ignore_index=True).drop_duplicates(["date", "code"])
sec.to_parquet(PROC / "sector.parquet")
cov = px.merge(sec, on=["date", "code"], how="left")
print("\n업종 커버리지:", cov[cov["date"] >= sec["date"].min()].groupby(cov["date"].dt.year)["sector"].apply(lambda x: x.notna().mean()).round(3).iloc[::4].to_dict())
print("업종 수(최근월):", sec[sec["date"] == sec["date"].max()].groupby("market")["sector"].nunique().to_dict())

# ------------------------------------------------------------ DART
dart_files = sorted((RAW / "dart").glob("multi_*.parquet"))
out_cols = ["lev", "sp", "op_a", "s_growth", "a_growth"]
if dart_files:
    dd = pd.concat([pd.read_parquet(f) for f in dart_files if pd.read_parquet(f).shape[0]], ignore_index=True)
    num = lambda s: pd.to_numeric(s.astype(str).str.replace(",", "").replace({"": None, "-": None, "None": None}), errors="coerce")  # noqa: E731
    dd["th"], dd["fr"] = num(dd["thstrm_amount"]), num(dd["frmtrm_amount"])
    dd["avail"] = pd.to_datetime(dd["rcept_no"].astype(str).str[:8], format="%Y%m%d", errors="coerce")
    acc = {"자산총계": "A", "부채총계": "L", "자본총계": "Q", "매출액": "S", "영업이익": "OP", "당기순이익(손실)": "NI", "당기순이익": "NI"}
    dd = dd[dd["account_nm"].isin(acc)].assign(acc=lambda x: x["account_nm"].map(acc))
    dd["pri"] = (dd["fs_div"] == "CFS").astype(int)                 # 연결 우선
    dd = dd.sort_values("pri").drop_duplicates(["stock_code", "bsns_year", "reprt_code", "acc"], keep="last")
    wide_th = dd.pivot_table(index=["stock_code", "bsns_year", "reprt_code", "avail"], columns="acc", values="th", aggfunc="last").reset_index()
    wide_fr = dd.pivot_table(index=["stock_code", "bsns_year", "reprt_code", "avail"], columns="acc", values="fr", aggfunc="last").reset_index()
    rep = wide_th.merge(wide_fr, on=["stock_code", "bsns_year", "reprt_code", "avail"], suffixes=("", "_prev")).rename(columns={"stock_code": "code"})
    rep = rep.dropna(subset=["avail"]).sort_values("avail")
    for c in ["A", "L", "S", "OP", "A_prev", "S_prev"]:
        if c not in rep:
            rep[c] = np.nan
    with np.errstate(invalid="ignore", divide="ignore"):
        rep["lev"] = (rep["L"] / rep["A"]).clip(0, 3)
        fy = rep[rep["reprt_code"] == "11011"].copy()
        fy["op_a"] = (fy["OP"] / fy["A"]).clip(-2, 2)
        fy["s_growth"] = np.log(fy["S"] / fy["S_prev"]).clip(-3, 3)
        fy["a_growth"] = np.log(fy["A"] / fy["A_prev"]).clip(-3, 3)
    base = p[["date", "code", "mcap"]].sort_values("date")
    tol = pd.Timedelta(days=550)                                     # 18개월 넘게 갱신 없으면 결측
    m1 = pd.merge_asof(base, rep[["avail", "code", "lev"]].dropna(), left_on="date", right_on="avail", by="code", tolerance=tol)
    m2 = pd.merge_asof(base, fy[["avail", "code", "S", "op_a", "s_growth", "a_growth"]], left_on="date", right_on="avail", by="code", tolerance=tol)
    m1["sp"] = (m2["S"] / m2["mcap"]).to_numpy()
    for c in ["op_a", "s_growth", "a_growth"]:
        m1[c] = m2[c].to_numpy()
    p = p.merge(m1[["date", "code"] + out_cols], on=["date", "code"], how="left")
    print("\nDART 커버리지(연도별):")
    print(p[p["date"] >= "2015"].groupby(p["date"].dt.year)[out_cols].apply(lambda x: x.notna().mean()).round(2).to_string())
else:
    for c in out_cols:
        p[c] = np.nan
    print("\nDART 파일 없음 -> DART 디스크립터는 결측으로 둠")

keep = ["date", "code", "bp", "ep", "dy", "roe", "e_growth", "b_growth"] + out_cols
p[keep].to_parquet(PROC / "expo_fund.parquet")
print("\nsaved expo_fund", len(p))
print(p[keep[2:]].describe(percentiles=[0.01, 0.5, 0.99]).round(3).T.to_string())
