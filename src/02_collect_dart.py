"""OpenDART 다중회사 주요계정(fnlttMultiAcnt) 수집: 2015 사업연도~, 사업·분기·반기 보고서.

한 번에 100개사씩 요청한다. 속도 제한: 4개 스레드가 공유하는 전역 간격 0.25초(분당 240건 이하; 사용자 지정 상한 = 분당 500건 미만).
status 020(요청 제한 초과)이나 연속 3회 오류가 나오면 즉시 중단한다. (연도, 보고서)별 파일로 캐시.
사용: python 02_collect_dart.py <expo_price.parquet> <out_dir>
"""
import io
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from envload import load_env, redact  # noqa: E402

load_env()
KEY = os.environ["DART_API_KEY"]
PANEL, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
API = "https://opendart.fss.or.kr/api/"
MIN_GAP, THREADS = 0.25, 4
REPORTS = {"11013": "1Q", "11012": "H1", "11014": "3Q", "11011": "FY"}
_last = [0.0]
n_req = [0]
_lock = threading.Lock()


def get(path, **params):
    with _lock:                                   # 전역 속도 제한: 요청 시작 간격 MIN_GAP 이상
        wait = MIN_GAP - (time.time() - _last[0])
        if wait > 0:
            time.sleep(wait)
        _last[0] = time.time()
        n_req[0] += 1
    return requests.get(API + path, params={"crtfc_key": KEY, **params}, timeout=90)


# 기업코드 매핑
cc = OUT / "corp_codes.csv"
if not cc.exists():
    r = get("corpCode.xml")
    z = zipfile.ZipFile(io.BytesIO(r.content))
    root = ET.fromstring(z.read(z.namelist()[0]))
    rows = [(e.findtext("corp_code"), e.findtext("corp_name"), (e.findtext("stock_code") or "").strip(), e.findtext("modify_date")) for e in root.iter("list")]
    pd.DataFrame(rows, columns=["corp_code", "corp_name", "stock_code", "modify_date"]).to_csv(cc, index=False, encoding="utf-8-sig")
corp = pd.read_csv(cc, dtype=str).dropna(subset=["stock_code"])
corp = corp[corp["stock_code"].str.len() == 6]
codes = set(pd.read_parquet(PANEL, columns=["date", "code"]).query("date >= '2015-06-01'")["code"])
corp = corp[corp["stock_code"].isin(codes)].sort_values("modify_date").drop_duplicates("stock_code", keep="last")
ids = sorted(corp["corp_code"])
chunks = [ids[i : i + 100] for i in range(0, len(ids), 100)]
print(f"2015.6 이후 유니버스 종목 {len(codes)}개 중 DART 매핑 {len(ids)}개 ({len(ids) / len(codes):.1%})")

jobs = [(y, rc) for y in range(2015, 2027) for rc in REPORTS if not (OUT / f"multi_{y}_{rc}.parquet").exists() and not (y == 2026 and rc == "11011")]
print(f"남은 (연도,보고서) {len(jobs)}개 x {len(chunks)}묶음 = 요청 {len(jobs) * len(chunks)}건 | 분당 {60 / MIN_GAP:.0f}건 이하(스레드 {THREADS}개)", flush=True)

t0, errs = time.time(), 0
for y, rc in jobs:
    rows, stop = [], False

    def one(ch, y=y, rc=rc):
        try:
            return get("fnlttMultiAcnt.json", corp_code=",".join(ch), bsns_year=str(y), reprt_code=rc).json()
        except Exception as e:  # noqa: BLE001
            return {"status": "ERR", "message": f"{type(e).__name__} {redact(e)[:80]}"}

    with ThreadPoolExecutor(THREADS) as ex:
        res = list(ex.map(one, chunks))
    for j in res:
        st = j.get("status")
        if st == "000":
            rows += j["list"]
        elif st == "013":      # 조회된 데이터 없음
            pass
        elif st == "ERR":
            errs += 1
            print(f"  오류 {y} {rc}: {j.get('message')}", flush=True)
            stop = True        # 일부 묶음이 빠진 파일을 저장하지 않도록 이 (연도,보고서)는 다음 실행에서 다시 받는다
        else:                  # 020 요청 제한 초과 등
            print(f"  DART status={st} message={j.get('message')} -> 중단", flush=True)
            stop = True
            errs = 99
    if stop and errs < 3:
        print(f"  {y} {rc}: 일부 묶음 실패 -> 이 파일은 건너뛰고 계속", flush=True)
        continue
    if stop:
        print("중단. 원인 확인 후 재실행하면 이어서 받습니다.", flush=True)
        break
    errs = 0
    df = pd.DataFrame(rows)
    df.to_parquet(OUT / f"multi_{y}_{rc}.parquet")
    el = time.time() - t0
    print(f"{y} {REPORTS[rc]}: rows {len(df):,} 기업 {df['corp_code'].nunique() if len(df) else 0}  누적 요청 {n_req[0]} ({n_req[0] / el * 60:.0f}건/분)", flush=True)
print("끝. 총 요청", n_req[0])
