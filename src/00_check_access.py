"""KRX·DART·ECOS 접속 점검. 인증 값은 출력하지 않고 성공/실패와 표본만 보여준다."""
import io
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from envload import load_env, redact  # noqa: E402

have = load_env()
print("설정된 항목:", {k: ("있음" if v else "없음") for k, v in have.items()})

import os  # noqa: E402

import requests  # noqa: E402


def step(name, fn):
    try:
        print(f"[OK]   {name}: {fn()}")
    except Exception as e:  # noqa: BLE001
        print(f"[FAIL] {name}: {type(e).__name__}: {redact(e)[:300]}")


def krx():
    from pykrx import stock

    f = stock.get_market_fundamental("20240628", market="ALL")
    c = stock.get_market_cap("20100630", market="ALL")
    try:
        s = stock.get_market_sector_classifications("20100630", "KOSPI")
        sec = f"업종분류 {s.shape} {list(s.columns)[:6]}"
    except Exception as e:  # noqa: BLE001
        sec = f"업종분류 실패({type(e).__name__})"
    return f"펀더멘털 {f.shape} {list(f.columns)} | 2010 시총 {c.shape} | {sec}"


def dart():
    key = os.environ["DART_API_KEY"]
    r = requests.get("https://opendart.fss.or.kr/api/corpCode.xml", params={"crtfc_key": key}, timeout=60)
    z = zipfile.ZipFile(io.BytesIO(r.content))
    n = z.read(z.namelist()[0]).count(b"<list>")
    j = requests.get("https://opendart.fss.or.kr/api/fnlttMultiAcnt.json",
                     params={"crtfc_key": key, "corp_code": "00126380,00164779", "bsns_year": "2015", "reprt_code": "11011"}, timeout=60).json()
    rows = j.get("list", [])
    names = sorted({x["account_nm"] for x in rows})
    return f"기업코드 {n:,}개 | 다중회사 주요계정 status={j.get('status')} rows={len(rows)} 계정={names[:12]} | 필드={sorted(rows[0].keys()) if rows else None}"


def ecos():
    key = os.environ["ECOS_API_KEY"]
    out = []
    for stat, cyc, a, b, item, lab in [("817Y002", "D", "20240102", "20240110", "010502000", "CD91일"),
                                       ("731Y001", "D", "20240102", "20240110", "0000001", "원/달러")]:
        j = requests.get(f"https://ecos.bok.or.kr/api/StatisticSearch/{key}/json/kr/1/10/{stat}/{cyc}/{a}/{b}/{item}", timeout=30).json()
        rows = j.get("StatisticSearch", {}).get("row", [])
        out.append(f"{lab}: {len(rows)}행" + (f" 예 {rows[0]['TIME']}={rows[0]['DATA_VALUE']}" if rows else f" 응답={redact(str(j))[:120]}"))
    return " | ".join(out)


if have["KRX_ID"] and have["KRX_PW"]:
    step("KRX (pykrx)", krx)
else:
    print("[SKIP] KRX: KRX_ID / KRX_PW 없음")
if have["DART_API_KEY"]:
    step("OpenDART", dart)
else:
    print("[SKIP] OpenDART: DART_API_KEY 없음")
if have["ECOS_API_KEY"]:
    step("ECOS", ecos)
else:
    print("[SKIP] ECOS: ECOS_API_KEY 없음")
