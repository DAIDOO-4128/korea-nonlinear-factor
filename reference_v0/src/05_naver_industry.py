"""네이버 증권 업종 분류(현재 상장 종목 기준) 수집 -> data/raw/naver_industry.csv"""
import sys
import time
from pathlib import Path

import pandas as pd
import requests

OUT = Path(sys.argv[1])
H = {"User-Agent": "Mozilla/5.0"}
API = "https://m.stock.naver.com/api/stocks/industry"

groups, p = [], 1
while True:
    g = requests.get(API, params=dict(page=p, pageSize=100), headers=H, timeout=20).json().get("groups", [])
    groups += g
    if len(g) < 100:
        break
    p += 1
print("industries:", len(groups))
rows = []
for g in groups:
    page = 1
    while True:
        j = requests.get(f"{API}/{g['no']}", params=dict(page=page, pageSize=100), headers=H, timeout=20).json()
        st = j.get("stocks", [])
        rows += [(s["itemCode"], g["name"], g["no"]) for s in st]
        if len(st) < 100:
            break
        page += 1
        time.sleep(0.1)
    time.sleep(0.1)
df = pd.DataFrame(rows, columns=["Code", "Industry", "IndNo"]).drop_duplicates("Code")
OUT.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUT, index=False, encoding="utf-8-sig")
print(df.shape)
print(df["Industry"].value_counts().head(12))
