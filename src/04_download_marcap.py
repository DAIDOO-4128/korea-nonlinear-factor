"""FinanceData/marcap (KRX 전 종목 일별 시가총액, 상폐 포함) 연도별 parquet 다운로드."""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
BASE = "https://github.com/FinanceData/marcap/raw/master/data/marcap-{y}.parquet"


def get(y):
    p = OUT / f"marcap-{y}.parquet"
    if p.exists() and p.stat().st_size > 1_000_000:
        return y, p.stat().st_size, "cached"
    with requests.get(BASE.format(y=y), stream=True, timeout=120) as r:
        r.raise_for_status()
        tmp = p.with_suffix(".part")
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
        tmp.replace(p)
    return y, p.stat().st_size, "downloaded"


with ThreadPoolExecutor(4) as ex:
    for y, sz, st in ex.map(get, range(1995, 2027)):
        print(y, f"{sz / 1e6:.1f}MB", st, flush=True)
