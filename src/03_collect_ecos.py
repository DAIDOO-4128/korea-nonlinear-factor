"""한국은행 ECOS 일별 시계열: CD 91일물, 국고채 3년, 원/달러.

ECOS 응답이 느려(1,000행에 약 50초) 연도 단위로 나눠 받는다: 3개 계열 x 32년 = 요청 96건, 요청 간 1초 간격.
(계열, 연도)별 파일로 캐시하고 연속 3회 실패 시 중단한다.
"""
import os
import sys
import time
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from envload import load_env, redact  # noqa: E402

load_env()
KEY = os.environ["ECOS_API_KEY"]
OUT = Path(sys.argv[1])
(OUT / "parts").mkdir(parents=True, exist_ok=True)
SERIES = {"cd91": ("817Y002", "010502000"), "ktb3y": ("817Y002", "010200000"), "usdkrw": ("731Y001", "0000001")}
jobs = [(n, y) for n in SERIES for y in range(1995, 2027) if not (OUT / "parts" / f"{n}_{y}.csv").exists()]
print(f"남은 요청 {len(jobs)}건 (요청 간 1초, 응답 대기 포함 건당 약 15~20초)", flush=True)
fails, t0 = 0, time.time()
for i, (name, y) in enumerate(jobs, 1):
    stat, item = SERIES[name]
    url = f"https://ecos.bok.or.kr/api/StatisticSearch/{KEY}/json/kr/1/400/{stat}/D/{y}0101/{y}1231/{item}"
    try:
        j = requests.get(url, timeout=120).json()
        rows = j.get("StatisticSearch", {}).get("row")
        if rows is None:
            code = j.get("RESULT", {}).get("CODE", "")
            if "200" not in code:          # INFO-200: 해당 자료 없음 (정상)
                raise ValueError(redact(str(j))[:120])
            rows = []
        pd.DataFrame([(r["TIME"], r["DATA_VALUE"]) for r in rows], columns=["date", name]).to_csv(OUT / "parts" / f"{name}_{y}.csv", index=False)
        fails = 0
    except Exception as e:  # noqa: BLE001
        fails += 1
        print(f"  실패 {name} {y}: {type(e).__name__} {redact(e)[:100]}", flush=True)
        if fails >= 3:
            print("연속 3회 실패 -> 중단", flush=True)
            break
    if i % 10 == 0:
        print(f"{i}/{len(jobs)}  {time.time() - t0:.0f}s", flush=True)
    time.sleep(1.0)

out = {}
for name in SERIES:
    parts = [pd.read_csv(f, dtype={"date": str}) for f in sorted((OUT / "parts").glob(f"{name}_*.csv"))]
    parts = [p for p in parts if len(p)]
    if parts:
        d = pd.concat(parts)
        out[name] = pd.Series(pd.to_numeric(d[name], errors="coerce").to_numpy(), index=pd.to_datetime(d["date"], format="%Y%m%d"))
if out:
    df = pd.DataFrame(out).sort_index()
    df.to_parquet(OUT / "ecos_daily.parquet")
    print("saved", df.shape, df.index.min().date(), "->", df.index.max().date(), df.notna().sum().to_dict(), flush=True)
