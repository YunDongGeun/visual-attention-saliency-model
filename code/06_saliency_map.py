"""
6단계: Final Saliency Map 생성

학습 목표:
- 최종 saliency map 생성
- 결과 시각화 및 분석

실행:
    python 06_saliency_map.py [이미지경로]
    python 06_saliency_map.py --image images/test.jpg --save output/saliency.png
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import argparse
from pathlib import Path
from scipy.ndimage import maximum_filter

import sys
sys.path.insert(0, str(Path(__file__).parent))
from utils.pyramid import create_gaussian_pyramid, center_surround_diff, get_cs_pairs
from utils.filters import (compute_intensity, compute_color_channels,
                           apply_gabor_filter, get_orientations)
from utils.visualization import visualize_saliency, visualize_conspicuity_maps


def normalize_map(feature_map: np.ndarray, M: float = 1.0) -> np.ndarray:
    """Itti 논문의 Normalization N(.)"""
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


def across_scale_addition(feature_maps: list, target_shape: tuple) -> np.ndarray:
    """Across-scale addition with normalization"""
    h, w = target_shape
    result = np.zeros((h, w), dtype=np.float32)

    for fm in feature_maps:
        fm_norm = normalize_map(fm)
        resized = cv2.resize(fm_norm, (w, h), interpolation=cv2.INTER_LINEAR)
        result += resized

    return result


def create_conspicuity_maps(image: np.ndarray) -> dict:
    """세 개의 Conspicuity Map 생성"""
    cs_pairs = get_cs_pairs()
    intensity = compute_intensity(image)
    int_pyramid = create_gaussian_pyramid(intensity)
    target_shape = int_pyramid[4].shape[:2]

    # Intensity Conspicuity
    int_maps = [center_surround_diff(int_pyramid, c, s) for c, s in cs_pairs]
    I_bar = across_scale_addition(int_maps, target_shape)

    # Color Conspicuity
    channels = compute_color_channels(image)
    RG = channels['R'] - channels['G']
    GR = channels['G'] - channels['R']
    BY = channels['B'] - channels['Y']
    YB = channels['Y'] - channels['B']

    RG_pyr = create_gaussian_pyramid(RG)
    GR_pyr = create_gaussian_pyramid(GR)
    BY_pyr = create_gaussian_pyramid(BY)
    YB_pyr = create_gaussian_pyramid(YB)

    color_maps = []
    for c, s in cs_pairs:
        h, w = RG_pyr[c].shape[:2]
        fm_rg = np.abs(RG_pyr[c] - cv2.resize(GR_pyr[s], (w, h)))
        fm_by = np.abs(BY_pyr[c] - cv2.resize(YB_pyr[s], (w, h)))
        color_maps.extend([fm_rg, fm_by])

    C_bar = across_scale_addition(color_maps, target_shape)

    # Orientation Conspicuity
    orientations = get_orientations()
    orientation_maps = []

    for theta in orientations:
        filtered = apply_gabor_filter(intensity, theta)
        ori_pyr = create_gaussian_pyramid(filtered)
        ori_maps = [center_surround_diff(ori_pyr, c, s) for c, s in cs_pairs]
        theta_conspicuity = across_scale_addition(ori_maps, target_shape)
        orientation_maps.append(theta_conspicuity)

    O_bar = sum(normalize_map(om) for om in orientation_maps)

    return {'I': I_bar, 'C': C_bar, 'O': O_bar}


def create_saliency_map(image: np.ndarray, return_conspicuity: bool = False):
    """
    최종 Saliency Map 생성

    논문 수식:
    S = (1/3) * (N(Ī) + N(C̄) + N(Ō))

    Args:
        image: 입력 이미지 (BGR)
        return_conspicuity: True면 conspicuity maps도 반환

    Returns:
        saliency_map: 정규화된 saliency map [0, 1]
        (optional) conspicuity: {'I', 'C', 'O'} 딕셔너리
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
    sal_min = np.min(saliency)
    sal_max = np.max(saliency)
    if sal_max - sal_min > 1e-10:
        saliency = (saliency - sal_min) / (sal_max - sal_min)
    else:
        saliency = np.zeros_like(saliency)

    if return_conspicuity:
        return saliency, conspicuity
    return saliency


def main():
    parser = argparse.ArgumentParser(description='Saliency Map 생성')
    parser.add_argument('image', nargs='?', default='images/test.jpg',
                        help='입력 이미지 경로')
    parser.add_argument('--save', type=str, default=None,
                        help='결과 저장 경로')
    parser.add_argument('--show-conspicuity', action='store_true',
                        help='Conspicuity maps도 표시')
    args = parser.parse_args()

    # 이미지 로드
    image_path = Path(args.image)
    if not image_path.exists():
        print(f"이미지를 찾을 수 없습니다: {image_path}")
        print("샘플 이미지를 생성합니다...")
        image = create_sample_image()
    else:
        image = cv2.imread(str(image_path))
        if image is None:
            print(f"이미지를 로드할 수 없습니다: {image_path}")
            return

    print(f"원본 이미지 크기: {image.shape}")

    # Saliency Map 생성
    print("\n=== Saliency Map 생성 중... ===")
    saliency, conspicuity = create_saliency_map(image, return_conspicuity=True)

    # 정보 출력
    print(f"\nSaliency map 크기: {saliency.shape}")
    print(f"Saliency 범위: [{saliency.min():.4f}, {saliency.max():.4f}]")

    # 최대 saliency 위치
    max_idx = np.unravel_index(np.argmax(saliency), saliency.shape)
    print(f"최대 saliency 위치: {max_idx}")

    # Conspicuity maps 시각화
    if args.show_conspicuity:
        print("\n=== Conspicuity Maps ===")
        visualize_conspicuity_maps(conspicuity)

    # Saliency Map 시각화
    print("\n=== Saliency Map ===")
    visualize_saliency(image, saliency, title="Saliency Map",
                       save_path=args.save)

    # 추가 분석
    print("\n=== 추가 분석 ===")
    analyze_saliency(image, saliency, conspicuity)


def create_sample_image() -> np.ndarray:
    """논문 Figure 3과 유사한 샘플 이미지"""
    size = 512
    image = np.random.randint(100, 130, (size, size, 3), dtype=np.uint8)

    # 눈에 띄는 빨간 전화박스 (논문 예시)
    cv2.rectangle(image, (100, 150), (150, 350), (0, 0, 255), -1)

    # 배경에 여러 객체들
    cv2.rectangle(image, (300, 200), (400, 300), (180, 180, 180), -1)
    cv2.circle(image, (450, 400), 40, (100, 150, 100), -1)

    # 텍스트 (사람 시뮬레이션)
    cv2.ellipse(image, (200, 400), (20, 40), 0, 0, 360, (200, 180, 160), -1)

    return image


def analyze_saliency(image: np.ndarray, saliency: np.ndarray, conspicuity: dict):
    """Saliency 분석"""
    # 원본 이미지 크기로 saliency 업스케일
    h, w = image.shape[:2]
    saliency_full = cv2.resize(saliency, (w, h))

    # 상위 N% 영역 분석
    thresholds = [95, 90, 80]

    fig, axes = plt.subplots(1, len(thresholds) + 1, figsize=(16, 4))

    # 원본 이미지
    axes[0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    axes[0].set_title('원본 이미지')
    axes[0].axis('off')

    for ax, threshold in zip(axes[1:], thresholds):
        thresh_val = np.percentile(saliency_full, threshold)
        mask = saliency_full >= thresh_val

        # 마스크 오버레이
        overlay = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
        overlay[mask] = overlay[mask] * 0.5 + np.array([1, 0, 0]) * 0.5

        ax.imshow(overlay)
        ax.set_title(f'상위 {100-threshold}% 영역')
        ax.axis('off')

    plt.suptitle('Saliency 분석: 상위 영역 표시', fontsize=14)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
