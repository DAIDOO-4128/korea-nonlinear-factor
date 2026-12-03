# 한국형 풀 팩터모형과 ML 팩터: MSCI 「비선형 팩터 효과」 재현

INTEGRITY 데이터분석팀 프로젝트. MSCI 리서치 블로그 「Transparency and Insights into Nonlinear Factor Effects
Through Market Regimes」(2026.3)의 절차를 공개 자료만으로 한국 시장(KOSPI·KOSDAQ)에 처음부터 다시 만들었다.

절차는 다섯 단계다. 팩터모형 → 고유수익률 → 신경망(MLP) ML 팩터 → 랜덤포레스트 대리모형 → SHAP.
원문이 다루지 않은 세 가지를 더 확인했다.

1. 한국에서도 통하는가: 같은 입력 15개로 선형모형은 10분위 스프레드 연 1.9%, 개선 신경망은 13.2%
2. 대리모형의 설명을 신경망의 설명으로 봐도 되는가: 주요 변수 셋의 곡선 상관 0.97
3. 거래비용을 빼도 남는가: 신호를 3개월 평활하면 비용 차감 스프레드 7.2% → 10.3%

원문: https://www.msci.com/research-and-insights/blog-post/transparency-and-insights-into-nonlinear-factor-effects-through-market-regimes

이 저장소는 학생들의 학습용 재현 연구다. MSCI와 무관하며 MSCI의 자료·모형·코드를 쓰지 않았다.
모든 수치는 과거 자료로 한 모의 계산이고 투자 권유가 아니다.

## 폴더

| 경로 | 내용 |
|---|---|
| `src/` | 수집(00~04), 팩터 노출도(10~11), 팩터모형(20), 신경망·대리모형·해석(30~36), 차트(40~41) |
| `results/tables/` | 단계별 결과표 (CSV) |
| `results/figures/` | 그림 17종 |
| `paper/` | 결과를 글로 정리한 페이지 (HTML) |
| `notebooks/colab_run.ipynb` | Google Colab에서 모형 단계를 돌리는 노트북 (미검증, 아래 참고) |
| `reference_v0/`, `reference_v1_overheat/` | 주제를 정하기 전의 탐색 작업 (국면별 비선형 효과, 거래 과열과 수급) |

원자료와 가공 패널(`data/`, 약 2GB)은 저장소에 없다. 제공 기관의 이용 조건이 있고 파일 하나가 100MB를 넘는다.
아래 실행 순서대로 직접 수집해야 한다.

## 핵심 결과

| 단계 | 결과 |
|---|---|
| 팩터모형 (2002.1~2026.11, 298개월) | 스타일 12개 + 업종 50개, 월평균 1,143종목, 평균 R² 0.18, VIF 3.3 이하 |
| 유의한 스타일 팩터 | 모멘텀 +6.2%(t=5.7), 밸류 +3.0%(t=3.5), 잔차변동성 −7.3%(t=−6.2), 유동성 −4.2%(t=−4.0) |
| DART 확장 팩터 (2016.6~) | 레버리지·매출수익률·영업수익성·투자 모두 비유의(\|t\| ≤ 0.6) |
| 신경망 ML 팩터 (표본 외 2005.2~) | 하위모형 18개 앙상블, IC 0.043(t=10.2), 10분위 스프레드 연 10.2% |
| RF 대리모형, MSCI 입력 4개 (2007.2~) | 스프레드 연 15.8%(IR 1.92), 팩터 IR 2.19 (최근 5년 1.81) |
| RF 대리모형, ML 중요도 상위 4개 | 스프레드 연 12.7%(IR 1.48), 팩터 IR 1.73 (최근 5년 0.89) |
| 신경망 ML 팩터 (같은 기간) | 스프레드 연 10.0%(IR 1.23), 팩터 IR 1.18 (최근 5년 0.69) |
| 선형(릿지, 전체 입력) | 스프레드 연 1.9%, 팩터 IR 0.63 |
| 개선 신경망 (GKX 방식, 입력 15개) | 스프레드 연 13.2%, 팩터 IR 1.60 (최근 5년 0.85). 기본 대비 월 +0.27%p (t=2.3) |
| 개선 신경망 (입력 4개) | 스프레드 연 13.2%, 팩터 IR 1.71 (최근 5년 1.03). 입력 15개와 차이 없음 (t=0.0) |
| 랜덤포레스트 (입력 15개) | 스프레드 연 15.8%, 팩터 IR 2.18. 입력 4개와 차이 없음 (t=0.0) |
| 랜덤포레스트 − 개선 신경망 | 같은 입력에서 월 +0.21~0.22%p, t=1.4~1.7 (5% 수준에서 유의하지 않음) |
| 대리모형과 신경망의 닮음 | 예측 순위상관: 기본 신경망과 0.53, 같은 입력 4개를 쓴 개선 신경망과 0.78 |
| 신경망 직접 해석 (captum) | 같은 입력 4개로 학습한 개선 신경망의 기여도 곡선과 대리모형 SHAP 곡선의 상관: 모멘텀 0.97, 잔차변동성 0.97, 유동성 0.97, 직전 1M 고유수익률 0.24. 입력 15개에서도 유동성 0.99·잔차변동성 0.96은 일치하고 직전 고유수익률(−0.09, −0.27)은 어긋난다 |
| 회전율·비용 | RF 대리모형 월 회전율 합 122%. 편도 0.30% 가정 시 스프레드 16.0% → 7.2%, 손익분기 편도 0.55% |
| 회전율 절감 | 신호 3개월 평활로 회전율 64%, 비용 차감 스프레드 7.2% → 10.3%, 손익분기 0.97%. 평활 + 보유 완충은 회전율 41%, 손익분기 1.22% |
| 강건성 | 비선형 모형은 KOSPI·KOSDAQ·대형·소형 모두 유의. 후반기(2018~) 스프레드: RF 14.0%(t=4.6), 개선 신경망 7.6%(t=2.0), 선형 −1.5% |
| 모형 간 차이(블록 부트스트랩) | RF − 개선 신경망: 스프레드 p=0.11~0.17(비유의), 정보비율 +0.48~0.58(p≤0.002). 수익률 수준은 비슷하고 RF가 더 안정적 |
| 금리·환율 국면 (ECOS) | 열 개 국면 모두 팩터 IR 양(+) (1.0~2.5). 금리 상승기에 가장 낮음(사후 선택 비교라 잠정). 변동성·추세 국면 차이는 비유의 |
| SHAP 비중 변화 (MSCI 입력) | 모멘텀 15% → 40%, 유동성 36% → 27%, 잔차변동성 34% → 20% (2010년 이전 → 2021~26) |

MSCI 수치와의 비교: 전 기간 IR은 MSCI ML 2.3 / RF 2.0, 한국 개선 신경망 1.60 / RF 2.19. 최근 5년은 MSCI 1.4 / 0.9, 한국 0.85 / 1.81.

모형 비교에서 얻은 결론 세 가지:
1. 입력을 15개에서 4개로 줄여도 신경망·랜덤포레스트 모두 성과가 같다. MSCI의 "입력 4개면 핵심을 잡는다"는 전제는 한국에서도 성립한다.
2. 신경망은 학습 방식에 민감하다. 구조를 줄이고 규제·조기 종료를 넣자 스프레드가 10.0% → 13.2%로 올랐다.
3. 랜덤포레스트가 신경망보다 앞서지만 그 차이는 통계적으로 확정적이지 않다.

## 준비

```
python -m venv .venv
.venv\Scripts\activate                 # macOS·리눅스: source .venv/bin/activate
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cu128   # GPU에 맞는 빌드로
```

`env.template`을 `.env`로 복사하고 값을 채운다. `.env`는 `.gitignore`에 있어 올라가지 않는다.

| 자료 | 필요한 것 | 발급처 |
|---|---|---|
| 일별 시세·시가총액 (FinanceData/marcap) | 없음 | github.com/FinanceData/marcap |
| 주당순자산·EPS·배당, 업종 분류 (pykrx) | KRX 정보데이터시스템 계정 | data.krx.co.kr |
| 재무제표 (2015 사업연도~) | OpenDART 인증키 | opendart.fss.or.kr |
| 금리·환율 | ECOS 인증키 | ecos.bok.or.kr/api |

실행 환경: Windows 11, Python 3.12, NVIDIA RTX 5060 Ti 16GB, PyTorch 2.11 (CUDA 12.8), XGBoost 3.4.
신경망(30·32·34)과 대리모형(31)은 CUDA GPU가 있어야 돈다. 개선 신경망 한 번에 약 36분 걸렸다.

## 실행 순서

```
python src/04_download_marcap.py data/raw/marcap                      # 일별 시세·시총
python src/10_exposures_price.py data/raw/marcap data/processed       # 가격 기반 디스크립터
python src/00_check_access.py                                         # KRX·DART·ECOS 접속 점검
python src/01_collect_krx.py data/processed/month_ends.csv data/raw/krx 2002   # 897건, 분당 60건 이하
python src/02_collect_dart.py data/processed/expo_price.parquet data/raw/dart  # 약 1,200건, 분당 240건 이하
python src/03_collect_ecos.py data/raw/ecos                           # 96건
python src/11_exposures_fund.py data/raw data/processed               # 재무 디스크립터(시점 일치)
python src/20_factor_model.py data/processed results/tables core      # 핵심 모형 (ext = DART 확장)
python src/30_ml_factor.py data/processed results/tables core         # 신경망 ML 팩터 (GPU, 약 14분)
python src/31_surrogate_shap.py data/processed results/tables core msci   # 대리모형 + SHAP (top4 = ML 중요도 상위)
python src/32_nn_attribution.py data/processed results/tables core    # 신경망 직접 해석 (captum)
python src/34_ml_factor_v2.py data/processed results/tables core all  # 개선 신경망 (GPU, 약 36분; msci4 = 입력 4개)
python src/31_surrogate_shap.py data/processed results/tables core all    # 비교군: 입력 15개 랜덤포레스트
python src/35_compare_models.py data/processed results/tables         # 모형 비교표
python src/34_ml_factor_v2.py data/processed results/tables core msci4 attr   # 개선 신경망 직접 해석 (all 도 동일)
python src/36_robustness.py data/processed results/tables data/raw    # 강건성·재검정·국면·회전율 절감
python src/33_turnover_cost.py data/processed results/tables core_msci
python src/40_charts.py results/tables results/figures results/figure_titles.json core core_msci
python src/41_paper_figures.py data/processed results/tables results/figures results/figure_titles.json
```

수집기는 전부 속도 제한과 파일 캐시가 있고, 연속 실패나 한도 초과 응답이 오면 즉시 멈춘다.
한 번에 많이 긁으면 차단될 수 있으니 속도 설정을 올리지 않는 편이 안전하다.

## Colab에서 돌리기

GPU가 없으면 Google Colab의 GPU 런타임으로 모형 단계(30 → 31 → 34 → 35 → 33 → 40)를 돌릴 수 있다.
`notebooks/colab_run.ipynb`에 순서를 적어 두었다. 자료 수집은 KRX 로그인이 필요해 로컬에서 하고,
만들어진 `data/processed/model_panel_core.parquet`(약 100MB) 하나만 Google Drive에 올려 쓰는 방식이다.

이 노트북은 아직 Colab에서 끝까지 돌려 보지 않았다. 로컬에서 쓴 명령을 그대로 옮긴 것이라
패키지 버전 차이로 손볼 곳이 나올 수 있다.

## 방법

- 유니버스: KOSPI·KOSDAQ 보통주, 주가 1,000원 이상, 관리·투자주의환기 종목 제외, 시총 하위 30% 제외
- 스타일 팩터: 사이즈, 중형주(비선형 사이즈), 베타, 잔차변동성, 모멘텀, 단기반전, 유동성, 밸류(B/P), 이익수익률, 배당수익률, 수익성(ROE), 성장.
  디스크립터를 3 MAD로 윈저라이즈하고 시총가중 평균 0·표준편차 1로 표준화, 결측은 0(중립)
- 회귀: 매월 r(t+1) = 국가 + 업종 + 스타일, 가중치 √시총, 업종 팩터수익률의 시총가중 합 = 0 제약
- ML 팩터(기본): 입력 = 스타일 12개 + 직전 고유수익률(1·3·12개월). MLP(64-32-16), 학습 기간 24·30·36·48·60·72개월 × 시드 3개, 분기 재학습
- ML 팩터(개선): Gu·Kelly·Xiu(2020) 방식. ReLU + 배치 정규화 + L1 규제, 검증 구간 조기 종료, 구조·규제 강도는 검증 손실로 선택, 하위모형 48개
- 대리모형: 랜덤포레스트 500그루·깊이 8, 직전 60개월 롤링, 분기 재학습. SHAP은 GPU TreeSHAP
- 외부 라이브러리: xgboost, PyTorch, captum(신경망 해석), pykrx(KRX), FinanceDataReader

## 한계

- KRX의 주당순자산은 2002~2008년에 유니버스의 41~68%만 제공된다. 밸류·수익성 팩터는 2010년 무렵부터 신뢰할 수 있다
- KRX의 EPS는 적자 기업이 0으로 표시되어 이익수익률·ROE가 0에서 잘린다
- 성과는 고유수익률 기준이며 공매도 비용·제약은 반영하지 않았다. 회전율이 높아 비용에 민감하다
- 개선 신경망의 후보는 구조 2종 x L1 강도 2종뿐이다. 더 넓게 탐색하면 랜덤포레스트와의 격차가 달라질 수 있다
- 국면 간 비교는 가장 좋은 국면과 나쁜 국면을 사후에 골라 검정한 것이라 t값이 과대평가된다
- DART 재무는 2015 사업연도부터라 확장 모형 표본이 125개월로 짧다

## 발표 자료

학회 발표용 슬라이드(21장)와 MSCI 원문 요약 슬라이드(9장)는 따로 만들었다. 저장소에는 그림과 결과표만 둔다.
슬라이드의 설명용 이미지는 Gemini로 만든 것이고 저장소에는 넣지 않았다.

## 참고

- MSCI Research (2026.3), "Transparency and Insights into Nonlinear Factor Effects Through Market Regimes"
- Gu, Kelly, Xiu (2020), "Empirical Asset Pricing via Machine Learning", Review of Financial Studies
- Lundberg et al. (2020), "From local explanations to global understanding with explainable AI for trees", Nature Machine Intelligence
- FinanceData/marcap, pykrx, FinanceDataReader, XGBoost, PyTorch, captum
