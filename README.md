# 사용자 행동 데이터 기반 구매 전환 예측

> 2026.03 - 2026.06 · 강원대학교 데이터마이닝 팀 프로젝트 · 팀원 4명 · **데이터 전처리 담당**

온라인 쇼핑몰 방문 1회(세션) 동안의 상품 조회 · 장바구니 행동으로, 그 방문에서 구매가 일어났는지 예측하는 분류 모델

🏆 2026 한국정보기술학회 하계종합학술대회 대학생 논문경진대회 **우수논문상(동상)**

📄 [논문](reports/paper.pdf) · [발표자료](reports/presentation.pdf)

## 프로젝트 구조

```
ecommerce-purchase-prediction/
├── data/                         # 데이터 위치 (git 미포함)
├── notebooks/
│   ├── 01_preprocessing.ipynb    # 이상치 처리 · 샘플링 · 파생 변수 · 분할 · SMOTE
│   ├── 02_modelling.ipynb        # 인코딩 · 스케일링 · 후보 모델 학습 · threshold 튜닝
│   └── 03_evaluation.ipynb       # 최종 평가 · 시각화
├── reports/                      # 논문 · 발표자료
└── requirements.txt
```

## 데이터

- 출처: [Kaggle - eCommerce Events History in Cosmetics Shop](https://www.kaggle.com/datasets/mkechinov/ecommerce-events-history-in-cosmetics-shop)
- 이벤트 로그를 세션 단위로 집계한 MySQL `session_features` 테이블 (4,520,285 세션)
- 세션: 사용자가 쇼핑몰에 들어와서 나갈 때까지의 방문 1회 (`user_session` ID 기준)
- 타깃: `purchase` (해당 세션에서 구매가 일어났는지, 1/0)

| 범주 | 변수 | 설명 |
|------|------|------|
| 행동 | view_count | 세션 내 상품 조회 횟수 |
| | cart_count | 세션 내 장바구니 추가 횟수 |
| | remove_count | 세션 내 장바구니 제거 횟수 |
| | session_duration | 세션 지속 시간 (마지막 이벤트 시각 - 첫 이벤트 시각, 분) |
| 상품 | avg_price | 세션 내 이벤트 상품의 평균 가격 (달러) |
| | unique_products | 세션 내 조회한 고유 상품 수 |
| | unique_brands | 세션 내 조회한 고유 브랜드 수 |
| 시간 | hour_of_day | 세션 시작 시간대 (0~23시) |
| | day_of_week | 세션 시작 요일 (1=일 ~ 7=토) |

## 담당 파트: 데이터 전처리 및 발표자료 제작

`notebooks/01_preprocessing.ipynb`

### 1. 이상치 처리

빈 `user_session`을 제거한 뒤, 분포를 확인하고 변수별로 분위수 기반 클리핑을 적용했습니다.

| 변수 | 클리핑 기준 | 적용 값 |
|------|-------------|---------|
| view_count | 상위 1% | 21 |
| cart_count | 상위 1% | 22 |
| remove_count | 상위 1% | 19 |
| session_duration | 상위 2% | 148분 |
| avg_price | 하위 5% · 상위 1% | 1.11 ~ 138.1달러 |
| unique_products | 상위 1% | 32 |
| unique_brands | 상위 1% | 8 |

- session_duration은 상위 1% 값(964분)과 0.1% 값(약 10만 분)의 차이가 커서, 상위 5~1% 구간을 비교한 뒤 2%(148분)로 정했습니다.
- 지속 시간 0분 세션이 전체의 72.38%를 차지하고, 구매율이 0.5%로 그 외 세션(11.1%)보다 크게 낮은 것을 확인했습니다.

### 2. 샘플링

- 452만 세션에서 구매 비율을 유지한 채 **10만 건**을 추출했습니다 (구매율 3.44%).

### 3. 파생 변수

| 변수 | 생성 방법 | 의미 |
|------|-----------|------|
| total_event_count | view + cart + remove | 세션 내 총 행동 수 |
| has_cart | cart_count > 0 | 장바구니 담기 여부 |

- total_event_count는 최종 모델 특성 중요도 3위(0.1436)를 기록했습니다.

### 4. 데이터 분할 및 불균형 처리

- Train / Validation / Test = **70 : 15 : 15**
- 구매율 3.44%의 불균형을 줄이기 위해 **Train에만 SMOTE**(sampling_strategy=0.5)를 적용했습니다.
  - Train 70,000건 → 101,386건 (구매율 33.33%)
  - Validation · Test는 원본 분포를 유지해 실제 환경과 같은 조건에서 평가했습니다.

## 결과

XGBoost · 랜덤포레스트 · 로지스틱 회귀 계열 10개 모델 중 Validation F1 기준으로 **랜덤포레스트**(n_estimators=200, min_samples_leaf=5, threshold=0.67)를 최종 모델로 선정했습니다.

| 데이터 | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|--------|-----------|--------|----|---------|--------|
| Test | 0.4516 | 0.5872 | 0.5105 | 0.9700 | 0.5518 |

- 중요 변수: session_duration, unique_products, total_event_count, unique_brands, cart_count
- 한계: 클리핑 기준을 분할 전 전체 데이터로 계산해 정보 누수 가능성이 있으며, 세션 전체 행동을 집계한 피처를 사용하므로 실시간 사전 예측 모델로 해석하기는 어렵습니다.

## 기술 스택

- **Language**: Python
- **Data**: MySQL, Pandas, NumPy
- **ML**: scikit-learn, imbalanced-learn, XGBoost
- **Visualization**: Matplotlib, Seaborn

## 실행 방법

1. `pip install -r requirements.txt`로 패키지를 설치합니다.
2. Kaggle 데이터를 MySQL `session_features` 테이블로 집계합니다.
3. `01_preprocessing.ipynb`의 DB 접속 정보를 본인 환경에 맞게 수정합니다.
4. 노트북을 01 → 02 → 03 순서로 실행합니다. 01에서 `data/`에 train · val · test CSV가 생성됩니다.
