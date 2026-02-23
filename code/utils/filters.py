"""
Feature Extraction 필터 모듈

Intensity, Color, Orientation feature 추출을 위한 함수들
Itti, Koch, Niebur (1998) 논문 기반 구현
"""

import cv2
import numpy as np
from typing import Dict


def compute_intensity(image: np.ndarray) -> np.ndarray:
    """
    Intensity 이미지 계산

    논문 수식: I = (R + G + B) / 3

    Args:
        image: 입력 이미지 (H, W, 3) BGR 또는 (H, W) grayscale

    Returns:
        intensity: (H, W) intensity 이미지
    """
    if len(image.shape) == 3:
        # BGR to intensity
        return np.mean(image.astype(np.float32), axis=2)
    return image.astype(np.float32)


def compute_color_channels(image: np.ndarray) -> Dict[str, np.ndarray]:
    """
    Color opponent channels 계산

    논문에서 정의한 4개의 broadly-tuned color channel:
    - R = r - (g + b) / 2  (빨강)
    - G = g - (r + b) / 2  (초록)
    - B = b - (r + g) / 2  (파랑)
    - Y = (r + g) / 2 - |r - g| / 2 - b  (노랑)

    색상 채널은 intensity로 정규화되며, 낮은 휘도(< 0.1 * max)에서는
    색상 정보가 지각되지 않으므로 0으로 설정합니다.

    Args:
        image: 입력 BGR 이미지 (H, W, 3)

    Returns:
        channels: {'R': R, 'G': G, 'B': B, 'Y': Y} 딕셔너리
                 각 채널은 [0, 1] 범위로 정규화됨
    """
    # BGR → RGB 분리 및 정규화
    image = image.astype(np.float32)
    if image.max() > 1.0:
        image = image / 255.0

    b, g, r = image[:, :, 0], image[:, :, 1], image[:, :, 2]

    # Intensity 계산
    I = (r + g + b) / 3.0

    # 낮은 휘도 영역 마스크 (색상 정보 무시)
    threshold = 0.1 * np.max(I)
    valid_mask = I > threshold

    # 정규화된 색상 채널 (intensity로 나눔)
    # division by zero 방지
    I_safe = np.where(I > 1e-10, I, 1.0)

    norm_r = np.where(valid_mask, r / I_safe, 0.0)
    norm_g = np.where(valid_mask, g / I_safe, 0.0)
    norm_b = np.where(valid_mask, b / I_safe, 0.0)

    # Opponent color channels
    R = norm_r - (norm_g + norm_b) / 2.0
    G = norm_g - (norm_r + norm_b) / 2.0
    B = norm_b - (norm_r + norm_g) / 2.0
    Y = (norm_r + norm_g) / 2.0 - np.abs(norm_r - norm_g) / 2.0 - norm_b

    # Negative 값 제거 (rectification)
    R = np.maximum(R, 0)
    G = np.maximum(G, 0)
    B = np.maximum(B, 0)
    Y = np.maximum(Y, 0)

    return {'R': R, 'G': G, 'B': B, 'Y': Y}


def create_gabor_filter(theta: float,
                        sigma: float = 3.0,
                        lambd: float = 10.0,
                        gamma: float = 0.5,
                        psi: float = 0.0) -> np.ndarray:
    """
    Gabor filter 생성

    Gabor filter는 primary visual cortex의 orientation-selective 뉴런의
    receptive field를 근사합니다. 코사인 격자와 2D 가우시안의 곱으로 구성됩니다.

    Args:
        theta: 방향 (라디안). 0=수평, π/2=수직
        sigma: Gaussian envelope의 표준편차
        lambd: 사인파의 파장 (lambda)
        gamma: 가로세로 비율 (aspect ratio)
        psi: 위상 오프셋

    Returns:
        kernel: Gabor filter 커널 (2D numpy array)

    Example:
        >>> gabor_0 = create_gabor_filter(0)           # 0° (수평)
        >>> gabor_45 = create_gabor_filter(np.pi/4)   # 45°
        >>> gabor_90 = create_gabor_filter(np.pi/2)   # 90° (수직)
        >>> gabor_135 = create_gabor_filter(3*np.pi/4) # 135°
    """
    # 커널 크기 (6*sigma를 포함할 수 있도록)
    ksize = int(6 * sigma) | 1  # 홀수로 만들기
    if ksize < 3:
        ksize = 3

    kernel = cv2.getGaborKernel(
        ksize=(ksize, ksize),
        sigma=sigma,
        theta=theta,
        lambd=lambd,
        gamma=gamma,
        psi=psi,
        ktype=cv2.CV_32F
    )

    # 정규화
    kernel = kernel / np.sum(np.abs(kernel))

    return kernel


def apply_gabor_filter(image: np.ndarray, theta: float) -> np.ndarray:
    """
    이미지에 Gabor filter 적용

    Args:
        image: 입력 이미지 (grayscale)
        theta: Gabor filter 방향 (라디안)

    Returns:
        filtered: 필터링된 이미지 (절댓값)
    """
    gabor = create_gabor_filter(theta)
    filtered = cv2.filter2D(image.astype(np.float32), -1, gabor)
    return np.abs(filtered)


def get_orientations() -> list:
    """
    논문에서 사용하는 4개 방향 반환

    Returns:
        [0°, 45°, 90°, 135°] in radians
    """
    return [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
