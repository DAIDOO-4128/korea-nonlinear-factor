"""KRX 월말 횡단면 수집: 펀더멘털(BPS·PER·PBR·EPS·DIV·DPS)과 업종분류.

속도 제한: 호출 사이 최소 1.0초 (분당 60건 이하). 날짜별 파일로 캐시하므로 재실행 시 받은 날짜는 건너뛴다.
연속 3회 실패하면 즉시 중단한다(차단·세션 만료 시 재시도 폭주 방지).
사용: python 01_collect_krx.py <month_ends.csv> <out_dir> [start_year]
"""
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from envload import load_env, redact  # noqa: E402

load_env()
from pykrx import stock  # noqa: E402

ME, OUT = Path(sys.argv[1]), Path(sys.argv[2])
START = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
(OUT / "fund").mkdir(parents=True, exist_ok=True)
(OUT / "sector").mkdir(parents=True, exist_ok=True)
MIN_GAP = 1.0
_last = [0.0]


def throttled(fn, *a, **k):
    wait = MIN_GAP - (time.time() - _last[0])
    if wait > 0:
        time.sleep(wait)
    try:
        return fn(*a, **k)
    finally:
        _last[0] = time.time()


dates = pd.to_datetime(pd.read_csv(ME)["date"])
dates = [d for d in dates if d.year >= START]
jobs = []
for d in dates:
    s = d.strftime("%Y%m%d")
    if not (OUT / "fund" / f"{s}.parquet").exists():
        jobs.append(("fund", s, None))
    for mkt in ("KOSPI", "KOSDAQ"):
        if not (OUT / "sector" / f"{s}_{mkt}.parquet").exists():
            jobs.append(("sector", s, mkt))
print(f"month-ends {len(dates)} | 남은 요청 {len(jobs)}건 | 속도 초당 {1 / MIN_GAP:.0f}건 이하 | 예상 {len(jobs) * (MIN_GAP + 0.5) / 60:.0f}분", flush=True)

fails, done, t0 = 0, 0, time.time()
for kind, s, mkt in jobs:
    try:
        if kind == "fund":
            df = throttled(stock.get_market_fundamental, s, market="ALL")
            path = OUT / "fund" / f"{s}.parquet"
        else:
            df = throttled(stock.get_market_sector_classifications, s, mkt)
            path = OUT / "sector" / f"{s}_{mkt}.parquet"
        if df is None or len(df) == 0:
            raise ValueError("empty")
        df = df.reset_index()
        df.columns = [str(c) for c in df.columns]
        df.to_parquet(path)
        fails = 0
    except Exception as e:  # noqa: BLE001
        fails += 1
        print(f"  실패 {kind} {s} {mkt or ''}: {type(e).__name__} {redact(e)[:80]}", flush=True)
        if fails >= 3:
            print("연속 3회 실패 -> 중단. 원인 확인 후 재실행하면 이어서 받습니다.", flush=True)
            break
    done += 1
    if done % 60 == 0:
        el = time.time() - t0
        print(f"{done}/{len(jobs)}  {el:.0f}s  ({done / el * 60:.0f}건/분)  최근 {s}", flush=True)
print("끝. fund", len(list((OUT / "fund").glob("*.parquet"))), "sector", len(list((OUT / "sector").glob("*.parquet"))))
