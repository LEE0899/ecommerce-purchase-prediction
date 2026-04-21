# 유저 행동 데이터 기반 구매 전환 예측

## 프로젝트 개요
유저 세션 기준으로 구매 발생 여부를 예측하는 이진 분류 모델

## 데이터셋
- 출처: Kaggle - eCommerce Events History in Cosmetics Shop
- 테이블: sitebehavior

## 팀 구성
| 이름 | 역할 |
|------|------|
| 이헌영 | Feature Engineering, 데이터 전처리 |
| 김태성 | 모델링 |
| 김태훈 | 성능 분석 |
| 손명관 (팀장) | 성능 분석, 비즈니스 인사이트, 결론 |

## 프로젝트 구조
```
purchase-conversion-prediction/
├── data/          # 데이터 파일 (git 미포함)
├── feature_engineering.py  # 더미 이벤트 생성 + 세션 피처 집계
├── notebooks/     # 분석 노트북
└── reports/       # 결과물
```

## Feature 정의

### 입력 피처 (X)
| Feature명 | 생성 방법 | 설명 |
|-----------|-----------|------|
| view_count | view 이벤트 수 | 세션 내 상품 조회 횟수 |
| cart_count | cart 이벤트 수 | 세션 내 장바구니 추가 횟수 |
| remove_count | remove_from_cart 이벤트 수 | 세션 내 장바구니 제거 횟수 |
| avg_price | price mean | 세션 내 평균 가격 |
| session_duration | max(time) - min(time) | 세션 지속 시간 (분) |
| unique_products | product_id nunique | 세션 내 조회한 고유 상품 수 |
| unique_brands | brand nunique | 세션 내 조회한 고유 브랜드 수 |
| hour_of_day | 세션 시작 시간 | 세션 시작 시간대 (0~23) |
| day_of_week | 세션 시작 요일 | 세션 시작 요일 (1=일 ~ 7=토) |

### 타깃 (y)
| Feature명 | 생성 방법 | 설명 |
|-----------|-----------|------|
| purchase | purchase 이벤트 존재 여부 | 구매 발생 여부 (0/1) |

## 더미데이터 생성 흐름
1. `feature_engineering.py`가 `dummy_events.csv` 원시 이벤트 로그를 생성
2. 같은 스크립트가 세션 단위로 집계해서 `dummy_features.csv` 생성
3. `data_learning.py`는 `dummy_features.csv`를 우선 사용하고, 없으면 자동 생성

### 실행 예시
```bash
python feature_engineering.py --sessions 1000 --seed 42
python data_learning.py
```

## 사용 모델
- XGBoost
- Random Forest
