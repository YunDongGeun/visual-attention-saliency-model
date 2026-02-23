# Visual Attention Task

Itti, Koch, Niebur (1998) 논문 기반의 **Saliency-Based Visual Attention Model** 실습 프로젝트

## 프로젝트 목적

1. 생물학 기반 시각 주의(Visual Attention) 모델 이해
2. 멀티스케일 신호처리 구현 능력 습득
3. 시각적 주의의 수학적 정의 학습
4. 고전 모델과 현대 딥러닝의 연결 고리 파악

## 디렉토리 구조

```
visual_attention_task/
├── CLAUDE.md                    # 이 파일
├── doc/
│   ├── GOAL.md                  # 학습 목표 및 실습 계획
│   ├── PRACTICE_GUIDE.md        # 단계별 실습 가이드
│   └── *.pdf                    # 참고 논문
├── code/
│   ├── environment.yml          # Conda 환경 설정
│   ├── 01_gaussian_pyramid.py   # 1단계: 가우시안 피라미드
│   ├── 02_center_surround.py    # 2단계: Center-Surround
│   ├── 03_feature_maps.py       # 3단계: Feature Maps
│   ├── 04_normalization.py      # 4단계: Normalization
│   ├── 05_conspicuity_maps.py   # 5단계: Conspicuity Maps
│   ├── 06_saliency_map.py       # 6단계: Saliency Map
│   ├── 07_attention_dynamics.py # 7단계: Attention Dynamics
│   ├── utils/                   # 유틸리티 모듈
│   │   ├── __init__.py
│   │   ├── pyramid.py           # 피라미드 관련 함수
│   │   ├── filters.py           # Gabor 필터 등
│   │   └── visualization.py     # 시각화 함수
│   └── images/                  # 테스트 이미지
└── output/                      # 결과 저장 디렉토리
```

## 환경 설정

### 1. Conda 환경 생성

```bash
cd code
conda env create -f environment.yml
conda activate visual_attention
```

### 2. 환경 활성화

```bash
conda activate visual_attention
```

### 3. Jupyter Notebook 실행 (선택)

```bash
jupyter notebook
```

## 실행 방법

### 단계별 실행

```bash
cd code
python 01_gaussian_pyramid.py
python 02_center_surround.py
# ... 순서대로 실행
```

### 전체 파이프라인 실행

```bash
python 06_saliency_map.py --image images/test.jpg
```

## 핵심 알고리즘

### Feature Extraction (42개 feature maps)
- **Intensity (6 maps)**: I = (R + G + B) / 3
- **Color (12 maps)**: R-G, B-Y opponent channels
- **Orientation (24 maps)**: Gabor filters (0°, 45°, 90°, 135°)

### Multi-scale Processing
- 9-scale Gaussian Pyramid (scale 0-8)
- Center: c ∈ {2, 3, 4}
- Surround: s = c + δ, δ ∈ {3, 4}

### Normalization N(.)
1. [0, M] 범위로 정규화
2. Global maximum M 계산
3. Local maxima 평균 m̄ 계산
4. (M - m̄)² 로 스케일링

### Saliency Map
```
S = (1/3) * (N(Ī) + N(C̄) + N(Ō))
```

## 코드 스타일

- Python 3.10+
- Type hints 사용
- Docstring (Google style)
- 함수명: snake_case
- 클래스명: PascalCase

## 참고 자료

- Itti, L., Koch, C., & Niebur, E. (1998). A model of saliency-based visual attention for rapid scene analysis. IEEE TPAMI.
- doc/GOAL.md: 상세 학습 목표
- doc/PRACTICE_GUIDE.md: 단계별 실습 가이드
