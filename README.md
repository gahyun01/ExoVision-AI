# ExoVision AI

> Kepler · K2 · TESS 관측 데이터를 통합해 외계행성 후보를 `CONFIRMED` / `CANDIDATE` / `FALSE POSITIVE`로 판별하는 계층형 머신러닝 프로젝트

![ExoVision AI 개요: 데이터 통합부터 추론 API까지의 흐름과 주요 수치](docs/images/01-overview.png)

**NASA Space Apps Challenge 2025** 참가작입니다.
구조와 단위가 서로 다른 세 미션의 관측 데이터를 하나의 스키마로 통합하고, 두 개의 이진 분류기를 확신도 기준으로 연결한 2단계 분류 파이프라인과 이를 제공하는 FastAPI 추론 서비스를 구현했습니다.

| 구분 | 내용 |
| --- | --- |
| 대회 | NASA Space Apps Challenge 2025 (Seoul) |
| 팀 저장소 | [Exo-Vision/ExoVision-AI](https://github.com/Exo-Vision/ExoVision-AI) (English) |
| 담당 | 천문 데이터 통합·전처리, 특징 설계, 분류 모델 및 추론 파이프라인 구현 |
| 데이터 | Kepler, K2, TESS 외계행성 관측 데이터 (통합 21,271건) |
| 기술 | Python, Pandas, NumPy, Scikit-learn, XGBoost, LightGBM, CatBoost, FastAPI |

## 목차

- [문제 정의](#문제-정의)
- [데이터셋](#데이터셋)
- [결측치 처리](#결측치-처리)
- [피처 엔지니어링](#피처-엔지니어링)
- [모델 구조](#모델-구조)
- [결과](#결과)
- [API](#api)
- [폴더 구조](#폴더-구조)
- [실행 방법](#실행-방법)
- [주요 기여](#주요-기여)
- [한계와 개선 방향](#한계와-개선-방향)
- [상세 문서](#상세-문서)

## 문제 정의

`CANDIDATE`는 아직 판정이 끝나지 않은 중간 라벨입니다. 같은 천체가 후속 검증을 거쳐 `CONFIRMED`나 `FALSE POSITIVE`로 바뀔 수 있어, 세 라벨을 한 번에 분류하면 후보 라벨이 전체 성능을 끌어내립니다.

그래서 단일 3-class 분류 대신 문제를 두 단계로 나누었습니다.

1. 판정이 명확한 `CONFIRMED`와 `FALSE POSITIVE`를 먼저 분류
2. 1단계 모델의 확신도가 낮은 대상만 별도 모델로 `CANDIDATE` 여부 판별

## 데이터셋

NASA Exoplanet Archive의 세 관측 데이터셋을 사용했습니다. 세 데이터셋은 컬럼명, 단위, 결측 구조가 모두 달라 Kepler 스키마를 기준으로 K2와 TESS를 변환해 합쳤습니다.

![라벨별 미션 구성: 후보의 61%가 TESS 데이터](docs/images/02-dataset.png)

| 출처 | 샘플 수 | 비율 |
| --- | ---: | ---: |
| Kepler | 9,564 | 45.0% |
| TESS | 7,703 | 36.2% |
| K2 | 4,004 | 18.8% |
| **전체** | **21,271** | **100%** |

| 라벨 | 샘플 수 | 비율 |
| --- | ---: | ---: |
| CANDIDATE | 8,592 | 40.4% |
| FALSE POSITIVE | 6,329 | 29.8% |
| CONFIRMED | 6,328 | 29.7% |
| REFUTED | 22 | 0.1% |

미션마다 라벨 구성이 크게 다릅니다. TESS는 현재도 관측이 진행 중이라 68%가 후보 상태이고, Kepler는 절반이 오탐입니다.

### 스키마와 단위 통일

- 물리적으로 같은 의미를 가진 컬럼을 `koi_period`, `koi_prad`, `koi_srad` 등 Kepler 기준 이름으로 매핑
- 데이터셋별 라벨 체계를 공통 클래스 체계로 변환
- K2의 통과 깊이를 `%`에서 `ppm`으로 변환
- 출처를 구분하는 `data_source` 컬럼 추가
- 중복되거나 결측률이 지나치게 높은 컬럼 제거

## 결측치 처리

통합 직후 데이터에는 결측값이 90,142개(15.13%) 있었습니다. 단순 평균 대체는 천체의 물리적 관계를 훼손할 수 있어, 변수의 물리적 의미에 따라 세 단계로 보완했습니다.

![결측값 90,142개에서 19,967개로 감소, 물리 법칙·회귀 추정·조건부 통계 순서로 복원](docs/images/03-missing-values.png)

### 1. 물리 법칙 기반 계산

| 변수 | 처리 방식 |
| --- | --- |
| 궤도 반장축 | 케플러 제3법칙 |
| 항성 질량, 표면중력 | 뉴턴의 중력 관계 |
| 통과 깊이 | 행성·항성 반지름의 면적비 |
| 충격 매개변수 | 궤도 기하학 (반장축, 항성 반지름, 궤도 경사각) |
| 입사 플럭스 | 역제곱 법칙 |
| 평형 온도 | 복사 평형 관계 |

이 단계에서 7개 주요 특성의 결측값 13,463개를 보완했습니다.

### 2. 머신러닝 회귀 추정

물리식만으로 계산하기 어려운 행성 반지름, 항성 유효 온도, 통과 지속시간은 Random Forest Regressor로 관련 특성에서 추정했습니다.

### 3. 조건부 통계 추정

궤도 이심률처럼 조건에 따라 분포가 달라지는 값은 주기 등 관련 정보에 따라 추정하고, 항성 금속성·나이는 데이터 출처와 분포를 고려해 보완했습니다.

| 항목 | 처리 전 | 처리 후 | 변화 |
| --- | ---: | ---: | ---: |
| 전체 결측값 | 90,142 | 19,967 | 77.8% 감소 |
| 결측률 | 15.13% | 3.76% | 75.2% 감소 |

### 관측 오차 컬럼 정리

- 일반적인 관측 오차는 상·하한 절댓값의 평균 사용
- 항성 온도, 표면중력, 항성 질량처럼 보수적으로 다뤄야 하는 값은 최대 오차 사용
- 이심률처럼 비대칭성이 중요한 변수는 상한·하한 오차를 분리 보존

## 피처 엔지니어링

기본 수치형 피처에 물리적 의미를 가진 파생 피처 10개를 더해 총 29개 피처로 학습했습니다.

| 피처 | 정의 |
| --- | --- |
| `planet_star_ratio` | 행성 반지름 / 항성 반지름 |
| `orbital_energy` | 궤도 반장축의 역수 |
| `transit_signal` | 통과 깊이 × 통과 지속시간 |
| `stellar_density` | 항성 질량 / 항성 반지름³ |
| `planet_density_proxy` | 행성 반지름³ / 궤도 반장축² (밀도 근사) |
| `log_period`, `log_depth`, `log_insol` | 궤도 주기·통과 깊이·입사 플럭스의 로그 변환 |
| `orbit_stability` | 이심률 × 충격 매개변수 |
| `transit_snr` | 통과 깊이 / 통과 지속시간 |

## 모델 구조

![확신도 기반 2단계 계층형 분류 구조](docs/images/04-two-stage.png)

| 단계 | 대상 | 비교한 모델 | 선택 |
| --- | --- | --- | --- |
| Model 1 | `CONFIRMED` vs `FALSE POSITIVE` | CatBoost, XGBoost, LightGBM, Voting Ensemble | CatBoost |
| Model 2 | `CANDIDATE` vs 그 외 | CatBoost, XGBoost, LightGBM, Neural Network, Voting Ensemble | Voting Ensemble |

Model 1의 예측 확신도가 임계값 이상이면 그 결과를 그대로 쓰고, 낮으면 Model 2로 `CANDIDATE` 여부를 추가 판별합니다. 임계값은 0.80~0.96 범위에서 실험해 최종 3-class 정확도가 가장 높은 0.96을 선택했습니다.

PCA와 높은 상관관계 피처 제거도 실험했지만, 물리적 의미가 있는 정보가 손실되면서 성능이 낮아져 적용하지 않았습니다.

## 결과

![단계별 정확도와 통합 시스템의 클래스별 성능](docs/images/05-results.png)

| 구분 | 모델 | Test 정확도 |
| --- | --- | ---: |
| Model 1 | CatBoost | 89.49% |
| Model 2 | Voting Ensemble (CatBoost + XGBoost + LightGBM) | 74.39% |
| 통합 3-class | 확신도 임계값 0.96 | 70.86% |

- Model 1의 5-fold 교차검증 정확도는 89.51% ± 0.55%, 학습·테스트 정확도 차이는 1.04%p입니다.
- 전체 표본의 22.8%는 Model 1이 직접 판정하고, 나머지는 Model 2의 후보 판별을 거칩니다.

### 주요 피처

세 모델의 중요도를 종합했을 때 판별에 큰 영향을 준 피처입니다.

| 순위 | 피처 | 중요도 | 해석 |
| ---: | --- | ---: | --- |
| 1 | 행성 반지름 | 13.68% | 통과 신호 크기와 직접 연결되는 핵심 지표 |
| 2 | 적위 | 8.06% | 관측 위치와 미션별 관측 편향의 영향 |
| 3 | 항성 금속성 | 6.26% | 행성 형성 가능성과 관련된 항성 특성 |
| 4 | 행성·항성 크기 비율 | 5.87% | 통과 깊이에 영향을 주는 물리적 비율 |
| 5 | 행성 밀도 근사 | 5.24% | 행성 크기와 궤도 거리의 결합 정보 |

## API

`ai-service/`는 학습된 모델을 불러와 예측과 미션별 통계를 제공하는 FastAPI 서비스입니다.

| Method | Endpoint | 설명 |
| --- | --- | --- |
| GET | `/` | 서비스 정보 |
| GET | `/health` | 헬스 체크, 모델 로드 여부 |
| POST | `/api/v1/exoplanet/predict/beginner` | 핵심 5개 값만 입력 (나머지는 기본값으로 자동 채움) |
| POST | `/api/v1/exoplanet/predict/expert` | 전체 파라미터 입력 |
| GET | `/api/v1/statistics/mission/{mission_name}` | 미션별 통계 (TESS, K2, Kepler) |
| GET | `/api/v1/statistics/all` | 전체 미션 통계 |
| GET | `/api/v1/statistics/combined` | 통합 통계 |

초보자 모드 입력값은 `koi_prad`, `dec`, `koi_smet`, `planet_star_ratio`, `planet_density_proxy`입니다.

## 폴더 구조

```text
ExoVision-AI/
├── ai-service/                  # FastAPI 추론 서비스
│   ├── main.py
│   └── app/
│       ├── api/v1/              # 예측·통계 라우터
│       ├── core/                # 설정, 피처 엔지니어링, 미션 데이터
│       ├── domain/              # 모델 로더
│       └── schemas/             # 요청·응답 스키마
├── data_preprocessing/
│   ├── dataset_merge/           # 데이터셋 통합
│   ├── missing_value/           # 결측치 처리·검증
│   └── model_code/              # 모델 학습·예측 코드
├── datasets/                    # 원본 및 통합 데이터셋 (csv)
├── model/                       # 학습된 모델·스케일러·설정 (pkl), 예측 예제
├── model_code/                  # 최종 모델 학습 코드
├── docs/                        # 파이프라인 설명, 발표 자료, README 이미지
├── trial/                       # EDA, 모델 비교 등 실험 기록
└── final_two_model_system.py    # 최종 2-모델 시스템 학습 스크립트
```

## 실행 방법

### 모델 학습

```bash
pip install pandas numpy scikit-learn xgboost lightgbm catboost joblib
python final_two_model_system.py
```

`datasets/exoplanets.csv`를 읽어 두 모델을 학습하고, 모델·스케일러·설정을 `saved_models/`에 저장합니다.

### API 서버

```bash
pip install fastapi uvicorn pydantic python-multipart joblib pandas numpy scikit-learn catboost xgboost lightgbm

# API는 저장소 루트의 models/ 폴더에서 모델을 읽습니다.
cp -r model models

cd ai-service
python main.py
```

실행 후 `http://localhost:8000/docs`에서 API 문서를 확인할 수 있습니다. Python 3.11 이상이 필요합니다.

## 주요 기여

- Kepler, K2, TESS 데이터셋 통합 파이프라인 구현
- 데이터셋별 컬럼명과 단위 차이를 공통 스키마로 정규화
- 물리 법칙 기반 결측치 보완 로직 설계
- 회귀 모델을 활용한 주요 피처 결측치 추정
- 관측 오차 컬럼 통합 및 정제
- 외계행성 판별을 위한 파생 피처 설계
- 확신도 기반 2단계 계층형 분류 파이프라인 구현
- 모델·스케일러·설정값을 저장하고 재사용하는 예측 코드 구성

## 한계와 개선 방향

- `CANDIDATE`는 최종 판정이 아닌 중간 상태라 현재 피처만으로 참값을 완전히 학습하기 어렵고, 전체 3-class 성능의 병목입니다.
- 통합 후에도 약 3.76%의 결측값이 남아 있습니다.
- 망원경별 관측 범위와 측정 방식의 차이로 인한 편향이 있습니다.
- 이 모델은 관측 우선순위를 보조하는 도구이며 천문학적 확정 판정을 대체하지 않습니다.
- Light Curve 시계열 데이터와 후속 관측 데이터를 추가하면 후보 판별 성능을 높일 여지가 있습니다.

## 상세 문서

- [외계행성 분류 파이프라인](docs/EXOPLANET_PIPELINE_README.md)
- [AI 모델 핵심 정리](docs/ai.md)
- [프로젝트 종합 발표 자료](docs/프로젝트_종합_발표자료.md)
