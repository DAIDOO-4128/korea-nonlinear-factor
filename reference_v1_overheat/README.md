# 거래 과열 종목은 왜 부진한가: 수급으로 본 유동성의 비선형 효과

MSCI 「Transparency and Insights into Nonlinear Factor Effects Through Market Regimes」(2026.3)의 방법(랜덤포레스트 대리모형 + SHAP)을
한국 시장에 적용했을 때 가장 강하게 나온 비선형 효과 — **거래가 과열된 종목의 부진** — 의 원인을 투자자별 수급으로 추적한다.
앞선 탐색 작업(국면별 분석)은 `reference_v0/`에 있다.

## 핵심 결과 (2009.4~2026.10, 211개월, 월평균 1,241종목)

| 질문 | 결과 |
|---|---|
| 과열 종목은 정말 부진한가 | 유동성 최상위 10%의 다음 달 고유수익률 월 −0.65% (t=−5.2) |
| 어떤 종목인가 | 1개월 회전율 136%, KOSDAQ 77%, 개인 순매수 +0.20%(주식수 대비), 외국인 −0.06% |
| 개인 순매수가 원인인가 | 아니다. 과열 종목 내 개인 순매수 상위−하위 = −0.14%p (t=−0.4), 8개 하위표본 모두 비유의 |
| 그러면 무엇이 가르는가 | 거래 급증. 과열 종목 중 회전율 급증 상위 1/3은 −1.63% (t=−5.8), 하위 1/3은 +0.07% |
| 얼마나 설명되는가 | 거래 급증·급등 상위를 떼어내면 과열 더미 계수 −0.73 → −0.11 (t=−0.6) |
| 급증 종목의 전후 | 직전 두 달 +31% → 이후 석 달 −3.6%. 꼭지 달에 개인 +1.08%, 외국인 −0.24%, 기관 −0.26% |
| 개인 순매수는 쓸모없는 신호인가 | 아니다. 비과열 종목에서는 양(+)의 신호(유동성 1~3분위에서 +0.4~0.5%p, t=2.5~3.6) |
| 모형에 넣으면 | RF 10분위 스프레드 연 12.2% → 16.6% (차이 t=2.1), SHAP 비중 1위가 개인 순매수(21%) |

## 실행 순서

```
python -I -X utf8 reference_v0/src/02_download_marcap.py data/raw/marcap
python -I -X utf8 reference_v0/src/05_naver_industry.py data/raw/naver_industry.csv
python -I -X utf8 src/10_build_panel.py data/raw/marcap data/raw/naver_industry.csv data/processed
python -I -X utf8 src/01_download_flows.py data/processed/panel.parquet data/raw/naver_flows   # 약 25분
python -I -X utf8 src/11_flow_features.py data/raw/naver_flows data/raw/marcap data/processed
python -I -X utf8 src/20_overheat_analysis.py data/processed results/tables
python -I -X utf8 src/30_rf_flow_shap.py data/processed results/tables                           # 약 4분
python -I -X utf8 src/40_charts.py results/tables results/figures results/figure_titles.json
```

## 방법

- 데이터: FinanceData/marcap(KRX 일별 시세·시총, 상폐 포함), 네이버 증권 투자자별 일별 순매수 수량(개인은 2009.3 말부터 제공), 네이버 업종분류
- 유니버스: KOSPI·KOSDAQ 보통주, 주가 1,000원 이상, 관리종목 제외, 시총 하위 30% 제외
- 고유수익률: 매월 횡단면 WLS(√시총) 잔차. 통제 = 시장, KOSDAQ, 업종, 사이즈, 베타, 모멘텀, 잔차변동성, 유동성, 단기반전
- 유동성: 1·3·12개월 회전율의 가중 로그(Barra 방식). 과열 = 최상위 10%
- 수급: 21거래일 순매수 수량 / 상장주식수 (%). 거래 급증 = log(1개월 회전율 / 12개월 평균)
- RF: 500그루·깊이 8, 60개월 롤링, 분기 재학습. 표본 외 2014.4~2026.10

## 한계

- 수급은 순매수만 있고 매수·매도 총액이 없어 개인 거래 비중은 알 수 없음
- 사건 연구는 동일가중이며, 유니버스에서 이탈한 종목이 이후 평균에서 빠져 사후 구간이 낙관적일 수 있음
- 거래비용·공매도 제약 미반영: 과열 종목은 소형·저가주가 많아 부진을 그대로 수익화하기 어려움
- 가치 등 재무 팩터 없음, 업종분류는 현재 시점 기준(상폐 종목은 미분류)
- 3분위 분할을 여러 변수로 시도했으므로 t=2 안팎 결과는 다중검정에 유의
