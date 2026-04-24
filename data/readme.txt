# 🛒 이커머스 유저 구매 전환 예측 (Purchase Conversion Prediction)

## 📌 프로젝트 개요
본 프로젝트는 이커머스 플랫폼의 유저 세션 로그 데이터를 분석하고, 해당 세션 내에서 **최종 구매(Conversion)가 발생할지 여부를 예측하는 이진 분류 머신러닝 모델**을 개발하는 것을 목표로 합니다. 
이를 통해 구매 가능성이 높은 타겟 유저를 선별하여 마케팅 효율을 극대화할 수 있습니다.

## 🛠️ 기술 스택
* **Language:** Python 3
* **Environment:** Jupyter Notebook, VS Code
* **Libraries:** Pandas, Scikit-learn, Matplotlib, Seaborn

## 📊 데이터셋 (`dummy_data.csv`)
유저의 세션 내 행동 및 환경 데이터로 구성되어 있습니다.
* **Target (y):** `purchase` (1: 구매 발생, 0: 미구매)
* **Features (X):** * 행동 지표: `view_count`, `cart_count`, `remove_count`, `session_duration`
  * 상품 지표: `avg_price`, `unique_products`, `unique_brands`
  * 환경 지표: `hour_of_day`, `day_of_week`

## 💡 주요 분석 인사이트 (EDA)
* **데이터 불균형:** 전체 세션 중 실제 구매로 이어진 전환율은 약 [본인의 결과값]%로, 타겟 데이터의 불균형(Class Imbalance)이 존재함을 확인했습니다.
* **주요 변수:** 상관관계 분석 결과, **장바구니 담기(`cart_count`)** 지표가 구매 여부와 가장 높은 양의 상관관계를 보였습니다.

## 🚀 진행 상황 및 계획
- [x] **1. 비즈니스 파악 및 데이터 이해 (EDA)**
  - 결측치/이상치 파악 및 컬럼명 정제
  - 타겟 변수 분포 및 피처 간 상관관계 시각화 분석
- [x] **2. 데이터 전처리 (Data Preparation)**
  - 범주형 데이터 원-핫 인코딩 (시간, 요일)
  - 연속형 데이터 스케일링 (StandardScaler)
  - Train / Test 데이터 분할
- [ ] **3. 모델링 (Modeling)**
  - 로지스틱 회귀, 랜덤 포레스트 등 분류 알고리즘 적용
- [ ] **4. 모델 평가 및 튜닝 (Evaluation)**
  - F1-Score, ROC-AUC 등 불균형 데이터에 적합한 평가지표 활용