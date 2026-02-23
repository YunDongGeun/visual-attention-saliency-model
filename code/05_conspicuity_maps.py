"""
5단계: Conspicuity Maps 생성

학습 목표:
- 각 feature 채널의 conspicuity map 생성
- Across-scale addition 이해

실행:
    python 05_conspicuity_maps.py [이미지경로]
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import argparse
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent))
from utils.pyramid import create_gaussian_pyramid, center_surround_diff, get_cs_pairs
from utils.filters import (compute_intensity, compute_color_channels,
                           apply_gabor_filter, get_orientations)
from utils.visualization import visualize_conspicuity_maps

# 04_normalization.py에서 함수 가져오기
from importlib.util import spec_from_loader, module_from_spec
from importlib.machinery import SourceFileLoader


def normalize_map(feature_map: np.ndarray, M: float = 1.0) -> np.ndarray:
    """Itti 논문의 Normalization N(.)"""
    from scipy.ndimage import maximum_filter

    map_min = np.min(feature_map)
    map_max = np.max(feature_map)

    if map_max - map_min < 1e-10:
        return np.zeros_like(feature_map)

    normalized = M * (feature_map - map_min) / (map_max - map_min)
    global_max = np.max(normalized)

    local_max_map = maximum_filter(normalized, size=3)
    local_maxima_mask = (normalized == local_max_map)
    global_max_mask = (normalized == global_max)
    other_maxima_mask = local_maxima_mask & ~global_max_mask

    if np.sum(other_maxima_mask) > 0:
        m_bar = np.mean(normalized[other_maxima_mask])
    else:
        m_bar = 0

    scale_factor = (global_max - m_bar) ** 2
    return normalized * scale_factor


def across_scale_addition(feature_maps: list, target_shape: tuple = None) -> np.ndarray:
    """Across-scale addition with normalization"""
    if not feature_maps:
        raise ValueError("feature_maps가 비어있습니다")

    if target_shape is None:
        target_shape = feature_maps[0].shape[:2]

    h, w = target_shape
    result = np.zeros((h, w), dtype=np.float32)

    for fm in feature_maps:
        # 정규화 후 크기 조정
        fm_norm = normalize_map(fm)
        resized = cv2.resize(fm_norm, (w, h), interpolation=cv2.INTER_LINEAR)
        result += resized

    return result


def create_intensity_conspicuity(image: np.ndarray) -> np.ndarray:
    """
    Intensity Conspicuity Map 생성

    논문 수식:
    Ī = ⊕_{c,s} N(I(c,s))
    """
    intensity = compute_intensity(image)
    pyramid = create_gaussian_pyramid(intensity)

    feature_maps = []
    for c, s in get_cs_pairs():
        fm = center_surround_diff(pyramid, c, s)
        feature_maps.append(fm)

    # 타겟 크기 (scale 4 기준)
    target_shape = pyramid[4].shape[:2]
    conspicuity = across_scale_addition(feature_maps, target_shape)

    return conspicuity


def create_color_conspicuity(image: np.ndarray) -> np.ndarray:
    """
    Color Conspicuity Map 생성

    논문 수식:
    C̄ = ⊕_{c,s} [N(RG(c,s)) + N(BY(c,s))]
    """
    channels = compute_color_channels(image)

    # R-G와 B-Y double opponent
    RG = channels['R'] - channels['G']
    GR = channels['G'] - channels['R']
    BY = channels['B'] - channels['Y']
    YB = channels['Y'] - channels['B']

    RG_pyramid = create_gaussian_pyramid(RG)
    GR_pyramid = create_gaussian_pyramid(GR)
    BY_pyramid = create_gaussian_pyramid(BY)
    YB_pyramid = create_gaussian_pyramid(YB)

    feature_maps = []

    for c, s in get_cs_pairs():
        # RG double opponent
        center = RG_pyramid[c]
        surround = GR_pyramid[s]
        h, w = center.shape[:2]
        surround_resized = cv2.resize(surround, (w, h))
        fm_rg = np.abs(center - surround_resized)
        feature_maps.append(fm_rg)

        # BY double opponent
        center = BY_pyramid[c]
        surround = YB_pyramid[s]
        surround_resized = cv2.resize(surround, (w, h))
        fm_by = np.abs(center - surround_resized)
        feature_maps.append(fm_by)

    # 타겟 크기
    target_shape = RG_pyramid[4].shape[:2]
    conspicuity = across_scale_addition(feature_maps, target_shape)

    return conspicuity


def create_orientation_conspicuity(image: np.ndarray) -> np.ndarray:
    """
    Orientation Conspicuity Map 생성

    논문 수식:
    Ō = Σ_θ N(⊕_{c,s} N(O(c,s,θ)))
    """
    intensity = compute_intensity(image)
    orientations = get_orientations()

    # 각 방향별로 먼저 합산
    orientation_maps = []

    for theta in orientations:
        filtered = apply_gabor_filter(intensity, theta)
        pyramid = create_gaussian_pyramid(filtered)

        feature_maps = []
        for c, s in get_cs_pairs():
            fm = center_surround_diff(pyramid, c, s)
            feature_maps.append(fm)

        # 같은 방향의 feature maps 합산
        target_shape = pyramid[4].shape[:2]
        theta_conspicuity = across_scale_addition(feature_maps, target_shape)
        orientation_maps.append(theta_conspicuity)

    # 모든 방향 합산
    h, w = orientation_maps[0].shape
    conspicuity = np.zeros((h, w), dtype=np.float32)

    for om in orientation_maps:
        conspicuity += normalize_map(om)

    return conspicuity


def create_all_conspicuity_maps(image: np.ndarray) -> dict:
    """
    세 개의 Conspicuity Map 생성

    Returns:
        {'I': Ī, 'C': C̄, 'O': Ō}
    """
    print("  Intensity conspicuity 계산 중...")
    I_bar = create_intensity_conspicuity(image)

    print("  Color conspicuity 계산 중...")
    C_bar = create_color_conspicuity(image)

    print("  Orientation conspicuity 계산 중...")
    O_bar = create_orientation_conspicuity(image)

    return {'I': I_bar, 'C': C_bar, 'O': O_bar}


def main():
    parser = argparse.ArgumentParser(description='Conspicuity Maps 생성 실습')
    parser.add_argument('image', nargs='?', default='images/test.jpg',
                        help='입력 이미지 경로')
    parser.add_argument('--save', type=str, default=None,
                        help='결과 저장 경로')
    args = parser.parse_args()

    # 이미지 로드
    image_path = Path(args.image)
    if not image_path.exists():
        print(f"이미지를 찾을 수 없습니다: {image_path}")
        print("샘플 이미지를 생성합니다...")
        image = create_sample_image()
    else:
        image = cv2.imread(str(image_path))

    print(f"원본 이미지 크기: {image.shape}")

    # Conspicuity Maps 생성
    print("\n=== Conspicuity Maps 생성 ===")
    conspicuity = create_all_conspicuity_maps(image)

    # 정보 출력
    print("\n=== Conspicuity Maps 정보 ===")
    for key, cmap in conspicuity.items():
        print(f"{key}: shape={cmap.shape}, max={cmap.max():.4f}, min={cmap.min():.4f}")

    # 시각화
    print("\n=== 시각화 ===")
    visualize_conspicuity_maps(conspicuity, save_path=args.save)

    # 분석
    print("\n=== 분석: 지배적인 Conspicuity 채널 ===")
    analyze_dominant_channel(image, conspicuity)


def create_sample_image() -> np.ndarray:
    """다양한 feature를 포함하는 샘플 이미지"""
    size = 512
    image = np.ones((size, size, 3), dtype=np.uint8) * 128

    # 색상 (Color 채널 활성화)
    cv2.circle(image, (100, 100), 50, (0, 0, 255), -1)  # 빨강

    # 밝기 (Intensity 채널 활성화)
    cv2.circle(image, (300, 100), 50, (255, 255, 255), -1)  # 밝음

    # 방향 (Orientation 채널 활성화)
    for i in range(10):
        cv2.line(image, (50 + i * 30, 300), (50 + i * 30, 450), (0, 0, 0), 3)

    return image


def analyze_dominant_channel(image: np.ndarray, conspicuity: dict):
    """지배적인 채널 분석"""
    total_I = np.sum(conspicuity['I'])
    total_C = np.sum(conspicuity['C'])
    total_O = np.sum(conspicuity['O'])
    total = total_I + total_C + total_O

    print(f"Intensity: {total_I/total*100:.1f}%")
    print(f"Color:     {total_C/total*100:.1f}%")
    print(f"Orientation: {total_O/total*100:.1f}%")

    # 막대 그래프
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # 원본 이미지
    axes[0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    axes[0].set_title('원본 이미지')
    axes[0].axis('off')

    # 채널별 기여도
    channels = ['Intensity', 'Color', 'Orientation']
    values = [total_I/total*100, total_C/total*100, total_O/total*100]
    colors = ['gray', 'red', 'blue']

    bars = axes[1].bar(channels, values, color=colors, alpha=0.7)
    axes[1].set_ylabel('기여도 (%)')
    axes[1].set_title('Conspicuity 채널별 기여도')
    axes[1].set_ylim(0, 100)

    for bar, val in zip(bars, values):
        axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                     f'{val:.1f}%', ha='center', fontsize=12)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
