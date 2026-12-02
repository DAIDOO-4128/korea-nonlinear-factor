"""네이버 증권 투자자별(외국인·기관·개인) 일별 순매수 수량 수집 (2009.1~, 상폐 종목 포함).

사용: python 01_download_flows.py <panel.parquet> <out_dir> [limit]
종목별 CSV로 저장하며 이미 받은 종목은 건너뛴다(중단 후 재실행 가능).
"""
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

PANEL, OUT = Path(sys.argv[1]), Path(sys.argv[2])
LIMIT = int(sys.argv[3]) if len(sys.argv) > 3 else None
OUT.mkdir(parents=True, exist_ok=True)
URL = "https://m.stock.naver.com/api/stock/{}/trend"
HEAD = {"User-Agent": "Mozilla/5.0", "Referer": "https://m.stock.naver.com/"}
START = pd.Timestamp("2009-01-01")  # 개인 순매수는 2009.3 말부터 제공
THREADS, PAUSE = 10, 0.02
local = threading.local()


def session():
    if not hasattr(local, "s"):
        local.s = requests.Session()
        local.s.headers.update(HEAD)
    return local.s


def num(x):
    x = (x or "0").replace(",", "").replace("+", "").replace("%", "")
    try:
        return float(x)
    except ValueError:
        return float("nan")


def fetch(code, start, end):
    """end(포함)부터 start까지 거꾸로 페이지를 넘기며 수집."""
    rows, biz, n_req = [], (end + pd.Timedelta(days=1)).strftime("%Y%m%d"), 0
    while True:
        for attempt in range(4):
            try:
                r = session().get(URL.format(code), params=dict(pageSize=60, bizdate=biz), timeout=20)
                if r.status_code == 200:
                    j = r.json()
                    break
                if r.status_code in (400, 404):
                    j = []
                    break
            except Exception:  # noqa: BLE001
                pass
            time.sleep(1.5 * (attempt + 1))
        else:
            raise RuntimeError(f"{code} {biz} failed")
        n_req += 1
        if not j:
            break
        rows += [(x["bizdate"], num(x.get("foreignerPureBuyQuant")), num(x.get("organPureBuyQuant")), num(x.get("individualPureBuyQuant")),
                  num(x.get("foreignerHoldRatio")), num(x.get("accumulatedTradingVolume"))) for x in j]
        biz = j[-1]["bizdate"]
        if len(j) < 60 or pd.Timestamp(biz) <= start:
            break
        time.sleep(PAUSE)
    return rows, n_req


def work(job):
    code, start, end = job
    f = OUT / f"{code}.csv"
    if f.exists():
        return code, 0, 0, "cached"
    try:
        rows, n_req = fetch(code, start, end)
    except Exception as e:  # noqa: BLE001
        return code, 0, 0, f"ERR {e!r}"[:80]
    df = pd.DataFrame(rows, columns=["date", "frg", "org", "ind", "frg_ratio", "volume"]).drop_duplicates("date")
    df.to_csv(f, index=False)
    return code, len(df), n_req, "ok"


panel = pd.read_parquet(PANEL, columns=["date", "code"])
panel = panel[panel["date"] >= START - pd.Timedelta(days=31)]
rng = panel.groupby("code")["date"].agg(["min", "max"])
jobs = [(c, max(START, lo - pd.Timedelta(days=150)), hi + pd.Timedelta(days=40)) for c, lo, hi in rng.itertuples()]
jobs.sort(key=lambda x: x[0])
if LIMIT:
    jobs = jobs[:: max(1, len(jobs) // LIMIT)][:LIMIT]
est = sum(((hi - lo).days * 0.69 / 60 + 1) for _, lo, hi in jobs)
print(f"codes {len(jobs)}  est. requests {est:,.0f}", flush=True)

t0, done, tot_rows, tot_req, errs = time.time(), 0, 0, 0, []
with ThreadPoolExecutor(THREADS) as ex:
    for code, n, n_req, st in ex.map(work, jobs):
        done += 1
        tot_rows += n
        tot_req += n_req
        if st.startswith("ERR"):
            errs.append((code, st))
        if done % 200 == 0 or done == len(jobs):
            el = time.time() - t0
            print(f"{done}/{len(jobs)} codes  rows {tot_rows:,}  req {tot_req:,}  {el:,.0f}s  ({tot_req / max(el, 1):.1f} req/s)  errors {len(errs)}", flush=True)
print("errors:", errs[:20])
