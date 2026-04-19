# purchase-conversion-prediction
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
purchase-conversion-prediction/
├── data/          # 데이터 파일 (git 미포함)
├── notebooks/     # 분석 노트북
└── reports/       # 결과물

## 사용 모델
- XGBoost
- Random Forest
- LightGBM
