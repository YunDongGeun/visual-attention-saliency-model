# **학습목표**

- 생물학 기반 모델 이해
- 멀티스케일 신호처리 능력
- 시각적 주의(attention)의 수학적 정의 이해
- 고전 모델과 현대 딥러닝의 연결 고리 파악

# Saliency-Based Visual Attention Model 실습 계획서

*(Itti, Koch, Niebur, 1998 기반)*

---

# 1. 실습 목표

본 실습의 목적은 다음과 같다:

1. 인간 초기 시각 시스템 기반 Saliency 모델의 수학적 구조 이해
2. Multi-scale feature extraction 구현
3. Saliency map 생성 과정 재현
4. Attention dynamics (FOA 이동) 시뮬레이션
5. 모델의 강점 및 한계 분석

---

# 2. 전체 실습 로드맵

```text
1단계: Core Saliency Map 구현

2단계: 내부 구성요소 분석 실험

3단계: Attention Dynamics 구현

4단계: 현대 모델과 비교 분석
```

---

# 3. 1단계: Core Saliency Map 구현

## 3.1 Multi-scale Gaussian Pyramid

### 목표

- 9-scale Gaussian Pyramid 생성

### 구현 내용

- 입력 이미지 → 0~8 scale 생성
- Downsampling 및 Gaussian blur 적용

### 분석 질문

- scale 차이가 saliency에 어떤 영향을 주는가?
- scale 개수를 줄이면 어떤 현상이 발생하는가?

---

## 3.2 Center-Surround Difference

### 핵심 개념

`fine scale - coarse scale`

### 구현

- c ∈ {2,3,4}
- s = c + d, d ∈ {3,4}
- interpolation 후 subtraction

### 실험

- 같은 scale끼리 subtraction 했을 때 결과 비교

---

## 3.3 Feature Map 생성

### (1) Intensity Feature

$I = (R + G + B) / 3$

- 6개 feature map 생성

---

### (2) Color Opponent Feature

- R-G
- B-Y

Negative 값은 0으로 rectification

- 12개 feature map 생성

---

### (3) Orientation Feature

- Gabor filter (0°, 45°, 90°, 135°)
- 24개 feature map 생성

---

### 필수 실습

- 총 42개 feature map 모두 시각화
- 어떤 feature가 특정 이미지에서 지배적인지 분석

---

## 3.4 Normalization N(.) 구현

### 알고리즘

1. Map을 [0, M] 범위로 정규화
2. Global maximum M 계산
3. 다른 local maxima 평균 m 계산
4. 전체를 $(M - m)^2$  배 scaling

### 실험

- Normalization 제거
- Normalization 포함

결과 비교

---

## 3.5 Conspicuity Map 생성

### Intensity

$I_{conspicuity}$

### Color

$C_{conspicuity}$

### Orientation

$O_{conspicuity}$

---

## 3.6 Final Saliency Map

$S = \frac{1}{3} (N(I) + N(C) + N(O))$

### 출력

- Heatmap 생성
- 원본 이미지에 Overlay

---

# 4. 2단계: 내부 분석 실험

## 4.1 Pop-out 실험

### 실험 구성

- 하나만 다른 색
- 하나만 다른 방향
- 하나만 다른 밝기

### 관찰

- 항상 첫 번째 peak로 선택되는가?

---

## 4.2 Conjunction Search 실험

예:

- 빨간 수직 + 초록 수평
- 타겟: 빨간 수평

### 관찰

- 탐색이 느려지는가?
- 왜 pop-out이 실패하는가?

---

## 4.3 Noise Robustness 실험

- Intensity noise 추가
- Color noise 추가

### 분석

- 어떤 noise가 더 치명적인가?
- feature 충돌이 발생하는가?

---

## 4.4 Spatial Frequency 비교 실험

### 구현

- FFT 기반 SFC map 생성
- Saliency map과 비교

### 분석

- High frequency = Saliency 인가?
- 공간적 경쟁이 왜 중요한가?

---

# 5. 3단계: Attention Dynamics 구현

## 5.1 Winner-Take-All

- Saliency map 최대값 탐색
- 해당 위치를 FOA로 선택

---

## 5.2 Inhibition of Return

- 선택된 위치 주변을 일시적으로 억제
- 다음 위치 탐색

---

## 5.3 FOA 이동 시뮬레이션

출력:

- 이미지 위 순차적 점 이동
- GIF 또는 애니메이션 생성

---

# 6. 4단계: 확장 및 비교

## 6.1 Motion Channel 추가

- Optical flow 기반 saliency 추가

## 6.2 Top-down Weight 추가

- 특정 feature에 가중치 부여

## 6.3 CNN 기반 Saliency와 비교

비교 항목:

| 항목 | Classical Model | CNN |
| --- | --- | --- |
| Feature | Handcrafted | Learned |
| Multi-scale | Pyramid | Feature Pyramid |
| Competition | Explicit | Implicit |
| Top-down | 없음 | 가능 |

---

- 이론 요약
- 구현 과정
- 실험 결과
- 내부 분석