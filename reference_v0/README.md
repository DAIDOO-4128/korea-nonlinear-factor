# 한국 주식시장의 비선형 팩터 효과: 국면인가, 시간인가

MSCI 블로그 「Transparency and Insights into Nonlinear Factor Effects Through Market Regimes」(2026.3)의 방법
(랜덤포레스트 대리모형 + SHAP)을 KOSPI·KOSDAQ에 복제하고, MSCI 글이 정의하지 않은 "시장 국면"을 직접 정의해 검증한다.

## 핵심 결과 (표본 외 2001.4~2026.10, 307개월)

| 질문 | 결과 |
|---|---|
| 비선형 효과가 있는가 | RF 대리모형 10분위 스프레드 연 13.7%(IR 1.44, t=7.3). 같은 입력의 선형모형은 −0.6% |
| 어떤 모양인가 | 유동성·잔차변동성 모두 역U자(양극단이 부진). 유동성 곡률 월 −0.94%p(t=−7.6), 잔차변동성 −0.55%p(t=−4.5) |
| 국면에 따라 달라지는가 | 아니다. 고변동/저변동, 상승/하락 대비 32개 검정 중 5% 유의 0개. 국면 정의 5종으로 바꿔도 일관된 차이 없음 |
| 그러면 무엇이 바뀌었나 | 시간. 유동성 역U자 곡률 −1.35 → −0.53(전반→후반, t=3.4), SHAP 비중은 유동성 −9.6%p/10년, 모멘텀 +6.1%p/10년 |
| 국면변수를 모형에 넣으면 | 스프레드 개선 월 +0.09%p(t=0.8)로 유의하지 않음 |

## 실행 순서

```
python -I -X utf8 src/02_download_marcap.py data/raw/marcap
python -I -X utf8 src/05_naver_industry.py data/raw/naver_industry.csv
python -I -X utf8 src/10_build_panel.py data/raw/marcap data/raw/naver_industry.csv data/processed
python -I -X utf8 src/20_rf_shap.py data/processed            # 약 11분 (학습 CPU, SHAP GPU)
python -I -X utf8 src/30_analysis.py data/processed results/tables
python -I -X utf8 src/31_diagnostics.py data/processed results/tables
python -I -X utf8 src/32_regime_defs.py data/processed results/tables
python -I -X utf8 src/40_charts.py results/tables results/figures results/figure_titles.json
```

## 방법 요약

- 데이터: FinanceData/marcap (KRX 전 종목 일별 시세·시총, 1995~2026, 상장폐지 종목 포함), 네이버 증권 업종분류
- 유니버스: KOSPI·KOSDAQ 보통주, 주가 1,000원 이상, 관리종목 제외, 시총 하위 30% 제외 (월 400~1,450종목)
- 고유수익률: 매월 횡단면 WLS(√시총) 회귀 잔차. 설명변수 = 시장, KOSDAQ 더미, 업종, 사이즈, 베타, 모멘텀(12-1), 잔차변동성, 유동성, 단기반전
- 대리모형: 랜덤포레스트 500그루·깊이 8, 직전 60개월 롤링 학습, 입력 4개(모멘텀·잔차변동성·유동성·직전 1개월 고유수익률)
- 국면: 시장 63일 실현변동성 연 20% 이상 = 고변동, 시장 12개월 수익률 부호 = 추세 (모두 예측 시점에 관측 가능)

## 한계

- 업종분류는 현재 시점 기준이며 상장폐지 종목은 '미분류'(전체 15.6%, 최근 5년 1.8%)
- 가치(PBR 등) 팩터 없음: 재무 데이터 미확보
- 거래비용·회전율 미반영. 스프레드는 고유수익률 기준이라 그대로 실현 가능한 수익이 아님
- 고유수익률은 오른쪽 꼬리가 길어(왜도 2.2) 순위상관(IC)과 평균 스프레드의 부호가 다를 수 있음. 본 분석은 평균 기준
- pyarrow는 21.0.0 고정 (이 PC의 Windows 앱 제어 정책이 최신 빌드 DLL을 차단)
