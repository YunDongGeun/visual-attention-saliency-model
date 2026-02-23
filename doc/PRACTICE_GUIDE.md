# Saliency-Based Visual Attention Model 실습 가이드

## 개요

이 가이드는 Itti, Koch, Niebur (1998) 논문의 Saliency-Based Visual Attention Model을 직접 구현하면서 학습하는 실습 과정을 안내합니다.

---

## 환경 설정

### 1. Conda 환경 생성

```bash
# 프로젝트 디렉토리로 이동
cd visual_attention_task/code

# conda 환경 생성
conda env create -f environment.yml

# 환경 활성화
conda activate visual_attention
```

### 2. 환경 확인

```bash
python -c "import cv2, numpy, scipy; print('환경 설정 완료!')"
```

### 3. 테스트 이미지 준비

`code/images/` 폴더에 테스트용 이미지를 넣어주세요:
- 자연 이미지 (풍경, 거리 사진 등)
- 인공 이미지 (pop-out 테스트용)

---

## 실습 단계

### 전체 흐름도

```
입력 이미지
    │
    ▼
┌─────────────────────────────────────────┐
│         Linear Filtering                │
│   (Gaussian Pyramid 생성)               │
└─────────────────────────────────────────┘
    │
    ├──────────────┬──────────────┐
    ▼              ▼              ▼
┌────────┐   ┌────────┐   ┌─────────────┐
│ Colors │   │Intensity│   │Orientations │
│(12 maps)│   │(6 maps) │   │ (24 maps)   │
└────────┘   └────────┘   └─────────────┘
    │              │              │
    ▼              ▼              ▼
┌─────────────────────────────────────────┐
│   Center-Surround + Normalization       │
└─────────────────────────────────────────┘
    │              │              │
    ▼              ▼              ▼
┌────────┐   ┌────────┐   ┌─────────────┐
│   C̄    │   │   Ī    │   │     Ō       │
│(Color) │   │(Intens)│   │(Orientation)│
└────────┘   └────────┘   └─────────────┘
    │              │              │
    └──────────────┼──────────────┘
                   ▼
         ┌─────────────────┐
         │  Saliency Map   │
         │ S = (Ī+C̄+Ō)/3  │
         └─────────────────┘
                   │
                   ▼
         ┌─────────────────┐
         │ Winner-Take-All │
         │ + Inhibition of │
         │     Return      │
         └─────────────────┘
                   │
                   ▼
         ┌─────────────────┐
         │ Attended Location│
         │   (FOA 이동)     │
         └─────────────────┘
```

---

## 1단계: Gaussian Pyramid 구현

### 목표
- 9-scale Gaussian Pyramid 이해 및 구현
- 다중 스케일에서 이미지 표현 학습

### 이론 배경

Gaussian Pyramid는 이미지를 여러 해상도(scale)로 표현합니다:
- **Scale 0**: 원본 해상도 (1:1)
- **Scale 8**: 가장 낮은 해상도 (1:256)

각 레벨은 이전 레벨을 Gaussian blur 후 2배 다운샘플링합니다.

### 실습 코드 (`01_gaussian_pyramid.py`)

```python
import cv2
import numpy as np
import matplotlib.pyplot as plt

def create_gaussian_pyramid(image: np.ndarray, levels: int = 9) -> list:
    """
    Gaussian Pyramid 생성

    Args:
        image: 입력 이미지 (H, W) 또는 (H, W, C)
        levels: 피라미드 레벨 수 (default: 9)

    Returns:
        pyramid: 각 레벨의 이미지 리스트 [scale_0, scale_1, ..., scale_8]
    """
    pyramid = [image.astype(np.float32)]

    for i in range(1, levels):
        # Gaussian blur 후 다운샘플링
        blurred = cv2.GaussianBlur(pyramid[-1], (5, 5), 1.0)
        downsampled = cv2.pyrDown(blurred)
        pyramid.append(downsampled)

    return pyramid
```

### 실험 과제

1. **시각화**: 각 scale의 이미지를 시각화하고 크기 변화 확인
2. **분석**: scale이 증가할수록 어떤 정보가 사라지는가?
3. **실험**: 레벨 수를 5, 7, 9로 변경했을 때 차이점 분석

---

## 2단계: Center-Surround Difference

### 목표
- 생물학적 receptive field 개념 이해
- 멀티스케일 차이 연산 구현

### 이론 배경

Center-Surround는 시각 뉴런의 receptive field를 모방합니다:
- **Center**: 세밀한 스케일 (c ∈ {2, 3, 4})
- **Surround**: 거친 스케일 (s = c + δ, δ ∈ {3, 4})

차이 연산:
```
Feature(c, s) = |I(c) ⊖ I(s)|
```
여기서 ⊖는 surround를 center 크기로 업스케일한 후 빼기입니다.

### 실습 코드 (`02_center_surround.py`)

```python
def center_surround_diff(pyramid: list, c: int, s: int) -> np.ndarray:
    """
    Center-Surround 차이 계산

    Args:
        pyramid: Gaussian pyramid
        c: center scale (2, 3, or 4)
        s: surround scale (c+3 or c+4)

    Returns:
        차이 맵 (center scale 크기)
    """
    center = pyramid[c]
    surround = pyramid[s]

    # surround를 center 크기로 업스케일
    h, w = center.shape[:2]
    surround_resized = cv2.resize(surround, (w, h), interpolation=cv2.INTER_LINEAR)

    # 차이의 절댓값
    diff = np.abs(center - surround_resized)

    return diff

def get_all_center_surround_pairs():
    """유효한 (c, s) 쌍 반환"""
    pairs = []
    for c in [2, 3, 4]:
        for delta in [3, 4]:
            s = c + delta
            if s <= 8:  # pyramid 범위 내
                pairs.append((c, s))
    return pairs
    # 결과: [(2,5), (2,6), (3,6), (3,7), (4,7), (4,8)]
```

### 실험 과제

1. **비교**: (2,5)와 (4,8)의 결과 차이 분석
2. **실험**: 같은 scale끼리 빼면 (c=s) 어떤 결과가 나오는가?
3. **분석**: center와 surround의 scale 차이가 큰 경우 어떤 특징이 강조되는가?

---

## 3단계: Feature Maps 생성

### 목표
- Intensity, Color, Orientation feature 추출
- 총 42개 feature map 생성

### 3.1 Intensity Feature (6 maps)

```python
def compute_intensity(image: np.ndarray) -> np.ndarray:
    """
    Intensity 계산: I = (R + G + B) / 3
    """
    if len(image.shape) == 3:
        return np.mean(image, axis=2)
    return image

def create_intensity_feature_maps(image: np.ndarray) -> list:
    """
    Intensity feature maps 생성 (6개)

    (c, s) pairs: (2,5), (2,6), (3,6), (3,7), (4,7), (4,8)
    """
    intensity = compute_intensity(image)
    pyramid = create_gaussian_pyramid(intensity)

    feature_maps = []
    for c, s in get_all_center_surround_pairs():
        fm = center_surround_diff(pyramid, c, s)
        feature_maps.append(fm)

    return feature_maps
```

### 3.2 Color Feature (12 maps)

Color opponent channels:
- **R-G**: Red - Green
- **B-Y**: Blue - Yellow

```python
def compute_color_channels(image: np.ndarray) -> dict:
    """
    Color opponent channels 계산

    논문 수식:
    - R = r - (g + b) / 2
    - G = g - (r + b) / 2
    - B = b - (r + g) / 2
    - Y = (r + g) / 2 - |r - g| / 2 - b
    """
    r, g, b = image[:,:,0], image[:,:,1], image[:,:,2]

    # Intensity로 정규화 (낮은 휘도에서는 색상 정보 무시)
    I = (r + g + b) / 3
    threshold = 0.1 * np.max(I)

    # 정규화된 채널
    norm_r = np.where(I > threshold, r / I, 0)
    norm_g = np.where(I > threshold, g / I, 0)
    norm_b = np.where(I > threshold, b / I, 0)

    # Opponent channels
    R = norm_r - (norm_g + norm_b) / 2
    G = norm_g - (norm_r + norm_b) / 2
    B = norm_b - (norm_r + norm_g) / 2
    Y = (norm_r + norm_g) / 2 - np.abs(norm_r - norm_g) / 2 - norm_b

    # Negative 값 제거
    R = np.maximum(R, 0)
    G = np.maximum(G, 0)
    B = np.maximum(B, 0)
    Y = np.maximum(Y, 0)

    return {'R': R, 'G': G, 'B': B, 'Y': Y}

def create_color_feature_maps(image: np.ndarray) -> list:
    """
    Color feature maps 생성 (12개)

    - RG: 6 maps (R-G vs G-R double opponent)
    - BY: 6 maps (B-Y vs Y-B double opponent)
    """
    channels = compute_color_channels(image)

    # R-G pyramid
    RG = channels['R'] - channels['G']
    GR = channels['G'] - channels['R']

    # B-Y pyramid
    BY = channels['B'] - channels['Y']
    YB = channels['Y'] - channels['B']

    # 각 채널에 대해 pyramid 생성 후 center-surround
    feature_maps = []

    for channel in [RG, BY]:  # 실제로는 double-opponent 처리
        pyramid = create_gaussian_pyramid(channel)
        for c, s in get_all_center_surround_pairs():
            fm = center_surround_diff(pyramid, c, s)
            feature_maps.append(fm)

    return feature_maps
```

### 3.3 Orientation Feature (24 maps)

Gabor filter로 4개 방향 (0°, 45°, 90°, 135°) 검출:

```python
def create_gabor_filter(theta: float, sigma: float = 2.0,
                        lambd: float = 10.0, gamma: float = 0.5) -> np.ndarray:
    """
    Gabor filter 생성

    Args:
        theta: 방향 (라디안)
        sigma: Gaussian envelope의 표준편차
        lambd: 파장
        gamma: 가로세로 비율
    """
    ksize = int(6 * sigma) | 1  # 홀수로 만들기
    kernel = cv2.getGaborKernel(
        (ksize, ksize), sigma, theta, lambd, gamma, 0, ktype=cv2.CV_32F
    )
    return kernel

def create_orientation_feature_maps(image: np.ndarray) -> list:
    """
    Orientation feature maps 생성 (24개)

    4 orientations × 6 (c,s) pairs = 24 maps
    """
    intensity = compute_intensity(image)

    orientations = [0, np.pi/4, np.pi/2, 3*np.pi/4]  # 0°, 45°, 90°, 135°
    feature_maps = []

    for theta in orientations:
        # Gabor filter 적용
        gabor = create_gabor_filter(theta)
        filtered = cv2.filter2D(intensity, -1, gabor)

        # Pyramid 생성 후 center-surround
        pyramid = create_gaussian_pyramid(np.abs(filtered))

        for c, s in get_all_center_surround_pairs():
            fm = center_surround_diff(pyramid, c, s)
            feature_maps.append(fm)

    return feature_maps
```

### 실험 과제

1. **시각화**: 42개 feature map 전체를 그리드로 시각화
2. **분석**: 특정 이미지에서 어떤 feature가 가장 강하게 활성화되는가?
3. **비교**: 자연 이미지 vs 인공 이미지에서 feature map 차이 분석

---

## 4단계: Normalization N(.)

### 목표
- 논문의 핵심 normalization 알고리즘 이해
- 구현 및 효과 검증

### 이론 배경

Normalization N(.)의 목적:
- 소수의 강한 peak를 가진 map 강조
- 여러 개의 비슷한 peak를 가진 map 억제

알고리즘:
1. [0, M] 범위로 정규화 (M은 고정값, 예: 1.0)
2. Global maximum M 찾기
3. 다른 local maxima의 평균 m̄ 계산
4. 전체 map을 (M - m̄)² 로 스케일링

### 실습 코드 (`04_normalization.py`)

```python
from scipy.ndimage import maximum_filter

def normalize_map(feature_map: np.ndarray, M: float = 1.0) -> np.ndarray:
    """
    Itti 논문의 Normalization N(.) 구현

    Args:
        feature_map: 입력 feature map
        M: 정규화 목표 최댓값

    Returns:
        정규화된 map
    """
    # 1. [0, M] 범위로 정규화
    map_min = np.min(feature_map)
    map_max = np.max(feature_map)

    if map_max - map_min < 1e-10:  # 상수 map
        return np.zeros_like(feature_map)

    normalized = M * (feature_map - map_min) / (map_max - map_min)

    # 2. Global maximum 찾기
    global_max = np.max(normalized)

    # 3. Local maxima 찾기 (3x3 neighborhood)
    local_max_map = maximum_filter(normalized, size=3)
    local_maxima_mask = (normalized == local_max_map)

    # Global maximum 위치 제외
    global_max_mask = (normalized == global_max)
    other_maxima_mask = local_maxima_mask & ~global_max_mask

    # 4. 다른 local maxima의 평균 계산
    if np.sum(other_maxima_mask) > 0:
        m_bar = np.mean(normalized[other_maxima_mask])
    else:
        m_bar = 0

    # 5. (M - m̄)² 로 스케일링
    scale_factor = (global_max - m_bar) ** 2
    result = normalized * scale_factor

    return result
```

### 실험 과제

1. **비교 실험**: Normalization 적용 전/후 결과 비교
2. **분석**: 단일 peak vs 다중 peak map에서 결과 차이
3. **시각화**: normalization이 saliency에 미치는 영향

---

## 5단계: Conspicuity Maps

### 목표
- 각 feature 채널의 conspicuity map 생성
- Across-scale addition 이해

### 실습 코드 (`05_conspicuity_maps.py`)

```python
def across_scale_addition(feature_maps: list, target_scale: int = 4) -> np.ndarray:
    """
    Across-scale addition: 모든 feature map을 target scale로 합침

    Args:
        feature_maps: feature map 리스트
        target_scale: 출력 scale (default: 4)

    Returns:
        합쳐진 map
    """
    # 첫 번째 map의 크기를 기준으로 설정
    # (실제로는 모든 map을 scale 4 크기로 조정)
    target_size = feature_maps[0].shape[:2]

    result = np.zeros(target_size, dtype=np.float32)

    for fm in feature_maps:
        # 크기 조정
        resized = cv2.resize(fm, (target_size[1], target_size[0]))
        # 정규화 후 합산
        result += normalize_map(resized)

    return result

def create_conspicuity_maps(image: np.ndarray) -> dict:
    """
    세 개의 conspicuity map 생성

    Returns:
        {'I': intensity_conspicuity,
         'C': color_conspicuity,
         'O': orientation_conspicuity}
    """
    # Feature maps 생성
    intensity_maps = create_intensity_feature_maps(image)
    color_maps = create_color_feature_maps(image)
    orientation_maps = create_orientation_feature_maps(image)

    # Conspicuity maps
    I_bar = across_scale_addition(intensity_maps)
    C_bar = across_scale_addition(color_maps)
    O_bar = across_scale_addition(orientation_maps)

    return {'I': I_bar, 'C': C_bar, 'O': O_bar}
```

### 실험 과제

1. **시각화**: 세 개의 conspicuity map 비교
2. **분석**: 각 map이 강조하는 영역의 특성 파악
3. **실험**: 다양한 이미지에서 지배적인 conspicuity 채널 확인

---

## 6단계: Saliency Map 생성

### 목표
- 최종 saliency map 생성
- 결과 시각화 및 분석

### 실습 코드 (`06_saliency_map.py`)

```python
def create_saliency_map(image: np.ndarray) -> np.ndarray:
    """
    최종 Saliency Map 생성

    S = (1/3) * (N(Ī) + N(C̄) + N(Ō))

    Args:
        image: 입력 이미지 (BGR)

    Returns:
        saliency_map: 정규화된 saliency map
    """
    # Conspicuity maps 생성
    conspicuity = create_conspicuity_maps(image)

    # 각 conspicuity map 정규화 후 합산
    I_norm = normalize_map(conspicuity['I'])
    C_norm = normalize_map(conspicuity['C'])
    O_norm = normalize_map(conspicuity['O'])

    # 평균
    saliency = (I_norm + C_norm + O_norm) / 3.0

    # 최종 정규화 [0, 1]
    saliency = (saliency - np.min(saliency)) / (np.max(saliency) - np.min(saliency) + 1e-10)

    return saliency

def visualize_saliency(image: np.ndarray, saliency: np.ndarray, save_path: str = None):
    """
    Saliency map 시각화
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # 원본 이미지
    axes[0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    axes[0].set_title('Original Image')
    axes[0].axis('off')

    # Saliency map (heatmap)
    axes[1].imshow(saliency, cmap='hot')
    axes[1].set_title('Saliency Map')
    axes[1].axis('off')

    # Overlay
    overlay = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    saliency_color = plt.cm.hot(saliency)[:, :, :3]
    blended = 0.6 * overlay + 0.4 * saliency_color
    axes[2].imshow(np.clip(blended, 0, 1))
    axes[2].set_title('Overlay')
    axes[2].axis('off')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show()
```

---

## 7단계: Attention Dynamics

### 목표
- Winner-Take-All (WTA) 구현
- Inhibition of Return (IOR) 구현
- FOA (Focus of Attention) 이동 시뮬레이션

### 실습 코드 (`07_attention_dynamics.py`)

```python
class AttentionDynamics:
    """
    Attention Dynamics 시뮬레이션

    - Winner-Take-All: 가장 salient한 위치 선택
    - Inhibition of Return: 선택된 위치 억제
    """

    def __init__(self, saliency_map: np.ndarray, inhibition_radius: int = 30):
        """
        Args:
            saliency_map: 입력 saliency map
            inhibition_radius: IOR 반경 (픽셀)
        """
        self.original_saliency = saliency_map.copy()
        self.current_saliency = saliency_map.copy()
        self.inhibition_radius = inhibition_radius
        self.attended_locations = []

    def winner_take_all(self) -> tuple:
        """
        가장 salient한 위치 반환

        Returns:
            (y, x): 최대 saliency 위치
        """
        max_idx = np.unravel_index(
            np.argmax(self.current_saliency),
            self.current_saliency.shape
        )
        return max_idx

    def inhibit_return(self, location: tuple):
        """
        Inhibition of Return 적용

        Args:
            location: (y, x) 억제할 위치
        """
        y, x = location
        h, w = self.current_saliency.shape

        # 원형 마스크 생성
        Y, X = np.ogrid[:h, :w]
        dist = np.sqrt((Y - y)**2 + (X - x)**2)
        mask = dist <= self.inhibition_radius

        # 억제 적용 (Gaussian 감쇠)
        inhibition = np.exp(-dist**2 / (2 * (self.inhibition_radius/2)**2))
        self.current_saliency = self.current_saliency * (1 - mask * inhibition)

    def run(self, num_fixations: int = 10) -> list:
        """
        Attention 시뮬레이션 실행

        Args:
            num_fixations: 시선 고정 횟수

        Returns:
            attended_locations: [(y1, x1), (y2, x2), ...] 방문 순서
        """
        self.attended_locations = []

        for i in range(num_fixations):
            # WTA로 다음 위치 선택
            location = self.winner_take_all()
            self.attended_locations.append(location)

            # IOR 적용
            self.inhibit_return(location)

        return self.attended_locations

    def visualize_scanpath(self, image: np.ndarray, save_path: str = None):
        """
        시선 경로 시각화
        """
        plt.figure(figsize=(10, 10))
        plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

        # 방문 순서대로 점과 선 그리기
        for i, (y, x) in enumerate(self.attended_locations):
            # 점
            color = plt.cm.viridis(i / len(self.attended_locations))
            plt.scatter(x, y, c=[color], s=200, edgecolors='white', linewidth=2)
            plt.text(x+10, y, str(i+1), fontsize=12, color='white',
                    bbox=dict(boxstyle='round', facecolor='black', alpha=0.5))

            # 이전 점과 연결선
            if i > 0:
                prev_y, prev_x = self.attended_locations[i-1]
                plt.plot([prev_x, x], [prev_y, y], 'w-', linewidth=2, alpha=0.5)

        plt.title('Attention Scanpath')
        plt.axis('off')

        if save_path:
            plt.savefig(save_path, dpi=150)
        plt.show()

def create_attention_gif(image: np.ndarray, attention: AttentionDynamics,
                         output_path: str = 'attention.gif'):
    """
    Attention 이동 애니메이션 GIF 생성
    """
    import imageio

    frames = []
    display_img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    for i, (y, x) in enumerate(attention.attended_locations):
        frame = display_img.copy()

        # 현재까지의 경로 그리기
        for j in range(i + 1):
            cy, cx = attention.attended_locations[j]
            cv2.circle(frame, (cx, cy), 20, (255, 0, 0), 3)

            if j > 0:
                py, px = attention.attended_locations[j-1]
                cv2.line(frame, (px, py), (cx, cy), (255, 255, 0), 2)

        frames.append(frame)

    imageio.mimsave(output_path, frames, duration=0.5)
    print(f"GIF saved to {output_path}")
```

---

## 추가 실험

### Pop-out 실험

```python
def create_popout_stimulus(size: int = 256, target_color: tuple = (255, 0, 0),
                           distractor_color: tuple = (0, 255, 0)) -> np.ndarray:
    """
    Pop-out 자극 이미지 생성

    하나의 빨간 원(타겟)과 여러 초록 원(방해자)
    """
    image = np.ones((size, size, 3), dtype=np.uint8) * 128

    # 방해자 (초록 원)
    for _ in range(20):
        x, y = np.random.randint(30, size-30, 2)
        cv2.circle(image, (x, y), 15, distractor_color, -1)

    # 타겟 (빨간 원) - 랜덤 위치
    tx, ty = np.random.randint(30, size-30, 2)
    cv2.circle(image, (tx, ty), 15, target_color, -1)

    return image, (ty, tx)  # 타겟 위치 반환
```

### Conjunction Search 실험

```python
def create_conjunction_stimulus(size: int = 256) -> np.ndarray:
    """
    Conjunction search 자극 생성

    빨간 수직선 + 초록 수평선 중에서
    타겟: 빨간 수평선
    """
    image = np.ones((size, size, 3), dtype=np.uint8) * 128

    # 방해자들
    for _ in range(10):
        x, y = np.random.randint(30, size-30, 2)
        # 빨간 수직선
        cv2.line(image, (x, y-15), (x, y+15), (0, 0, 255), 3)

    for _ in range(10):
        x, y = np.random.randint(30, size-30, 2)
        # 초록 수평선
        cv2.line(image, (x-15, y), (x+15, y), (0, 255, 0), 3)

    # 타겟: 빨간 수평선
    tx, ty = np.random.randint(30, size-30, 2)
    cv2.line(image, (tx-15, ty), (tx+15, ty), (0, 0, 255), 3)

    return image, (ty, tx)
```

---

## 학습 점검

각 단계를 완료한 후 다음 질문에 답해보세요:

### 1단계 점검
- [ ] Gaussian Pyramid의 목적은 무엇인가?
- [ ] scale이 증가하면 어떤 정보가 강조/소실되는가?

### 2단계 점검
- [ ] Center-Surround가 생물학적으로 어떤 의미인가?
- [ ] 왜 여러 (c, s) 조합을 사용하는가?

### 3단계 점검
- [ ] 왜 42개의 feature map이 필요한가?
- [ ] Color opponent channel의 의미는?

### 4단계 점검
- [ ] N(.) 정규화가 해결하는 문제는?
- [ ] (M - m̄)² 스케일링의 효과는?

### 5단계 점검
- [ ] 왜 같은 modality끼리 먼저 합치는가?
- [ ] across-scale addition의 목적은?

### 6단계 점검
- [ ] Saliency map이 SFC map과 다른 점은?
- [ ] 1/3 가중치의 의미는?

### 7단계 점검
- [ ] IOR이 없으면 어떤 문제가 발생하는가?
- [ ] 이 모델의 한계는 무엇인가?

---

## 참고 자료

1. Itti, L., Koch, C., & Niebur, E. (1998). A model of saliency-based visual attention for rapid scene analysis. IEEE TPAMI.
2. Treisman, A. M., & Gelade, G. (1980). A feature-integration theory of attention. Cognitive Psychology.
3. Koch, C., & Ullman, S. (1985). Shifts in selective visual attention. Human Neurobiology.
