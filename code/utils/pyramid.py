"""
Gaussian Pyramid 및 Center-Surround 연산 모듈

Itti, Koch, Niebur (1998) 논문 기반 구현
"""

import cv2
import numpy as np
from typing import List, Tuple


def create_gaussian_pyramid(image: np.ndarray, levels: int = 9) -> List[np.ndarray]:
    """
    Gaussian Pyramid 생성

    논문에서 사용하는 9-scale dyadic Gaussian pyramid를 구현합니다.
    각 레벨은 이전 레벨을 Gaussian blur 후 2배 다운샘플링합니다.

    Args:
        image: 입력 이미지 (H, W) 또는 (H, W, C)
        levels: 피라미드 레벨 수 (default: 9, scale 0~8)

    Returns:
        pyramid: 각 레벨의 이미지 리스트 [scale_0, scale_1, ..., scale_8]
                 - scale_0: 원본 해상도 (1:1)
                 - scale_8: 가장 낮은 해상도 (1:256)

    Example:
        >>> img = cv2.imread('test.jpg', cv2.IMREAD_GRAYSCALE)
        >>> pyramid = create_gaussian_pyramid(img)
        >>> print(f"Scale 0: {pyramid[0].shape}, Scale 8: {pyramid[8].shape}")
    """
    pyramid = [image.astype(np.float32)]

    for i in range(1, levels):
        # Gaussian blur (5x5 커널, sigma=1.0)
        blurred = cv2.GaussianBlur(pyramid[-1], (5, 5), 1.0)
        # 다운샘플링 (pyrDown은 blur 후 2배 축소)
        downsampled = cv2.pyrDown(blurred)
        pyramid.append(downsampled)

    return pyramid


def get_cs_pairs() -> List[Tuple[int, int]]:
    """
    유효한 (center, surround) scale 쌍 반환

    논문 정의:
    - center: c ∈ {2, 3, 4}
    - surround: s = c + δ, δ ∈ {3, 4}

    Returns:
        pairs: [(2,5), (2,6), (3,6), (3,7), (4,7), (4,8)] 총 6쌍
    """
    pairs = []
    for c in [2, 3, 4]:
        for delta in [3, 4]:
            s = c + delta
            if s <= 8:  # pyramid 범위 내
                pairs.append((c, s))
    return pairs


def center_surround_diff(pyramid: List[np.ndarray], c: int, s: int) -> np.ndarray:
    """
    Center-Surround 차이 계산

    논문 수식: Feature(c, s) = |I(c) ⊖ I(s)|
    여기서 ⊖는 surround를 center 크기로 업스케일한 후 빼기 연산

    이 연산은 생물학적 시각 뉴런의 receptive field를 모방합니다:
    - Center: 세밀한 스케일의 정보
    - Surround: 주변의 거친 스케일 정보
    - 차이: 지역적으로 눈에 띄는 특징 강조

    Args:
        pyramid: create_gaussian_pyramid()로 생성된 피라미드
        c: center scale (2, 3, or 4)
        s: surround scale (c+3 or c+4)

    Returns:
        차이 맵 (center scale 크기)

    Example:
        >>> pyramid = create_gaussian_pyramid(intensity_image)
        >>> diff = center_surround_diff(pyramid, c=2, s=5)
    """
    center = pyramid[c]
    surround = pyramid[s]

    # surround를 center 크기로 업스케일
    h, w = center.shape[:2]
    surround_resized = cv2.resize(
        surround,
        (w, h),
        interpolation=cv2.INTER_LINEAR
    )

    # 차이의 절댓값 (양방향 차이 모두 포착)
    diff = np.abs(center - surround_resized)

    return diff


def across_scale_addition(feature_maps: List[np.ndarray],
                          target_shape: Tuple[int, int] = None) -> np.ndarray:
    """
    Across-scale addition: 여러 scale의 feature map을 합산

    논문에서 conspicuity map 생성 시 사용하는 연산입니다.
    모든 map을 동일한 크기로 조정 후 합산합니다.

    Args:
        feature_maps: feature map 리스트
        target_shape: 출력 크기 (H, W). None이면 첫 번째 map 크기 사용

    Returns:
        합쳐진 map
    """
    if not feature_maps:
        raise ValueError("feature_maps가 비어있습니다")

    if target_shape is None:
        target_shape = feature_maps[0].shape[:2]

    h, w = target_shape
    result = np.zeros((h, w), dtype=np.float32)

    for fm in feature_maps:
        # 크기 조정
        resized = cv2.resize(fm, (w, h), interpolation=cv2.INTER_LINEAR)
        result += resized

    return result
