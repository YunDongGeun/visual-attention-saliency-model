"""
3단계: Feature Maps 생성 (Intensity, Color, Orientation)

학습 목표:
- Intensity, Color, Orientation feature 추출
- 총 42개 feature map 생성

실행:
    python 03_feature_maps.py [이미지경로]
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
from utils.visualization import visualize_feature_maps


def create_intensity_feature_maps(image: np.ndarray) -> list:
    """
    Intensity feature maps 생성 (6개)

    논문 수식: I(c, s) = |I(c) ⊖ I(s)|
    """
    intensity = compute_intensity(image)
    pyramid = create_gaussian_pyramid(intensity)

    feature_maps = []
    for c, s in get_cs_pairs():
        fm = center_surround_diff(pyramid, c, s)
        feature_maps.append(fm)

    return feature_maps


def create_color_feature_maps(image: np.ndarray) -> list:
    """
    Color feature maps 생성 (12개)

    논문 수식:
    - RG(c, s) = |(R(c) - G(c)) ⊖ (G(s) - R(s))|
    - BY(c, s) = |(B(c) - Y(c)) ⊖ (Y(s) - B(s))|
    """
    channels = compute_color_channels(image)

    # R-G double opponent
    RG = channels['R'] - channels['G']
    GR = channels['G'] - channels['R']

    # B-Y double opponent
    BY = channels['B'] - channels['Y']
    YB = channels['Y'] - channels['B']

    feature_maps = []

    # RG feature maps
    RG_pyramid = create_gaussian_pyramid(RG)
    GR_pyramid = create_gaussian_pyramid(GR)

    for c, s in get_cs_pairs():
        # Double opponent: center의 R-G와 surround의 G-R 차이
        center = RG_pyramid[c]
        surround = GR_pyramid[s]
        h, w = center.shape[:2]
        surround_resized = cv2.resize(surround, (w, h))
        fm = np.abs(center - surround_resized)
        feature_maps.append(fm)

    # BY feature maps
    BY_pyramid = create_gaussian_pyramid(BY)
    YB_pyramid = create_gaussian_pyramid(YB)

    for c, s in get_cs_pairs():
        center = BY_pyramid[c]
        surround = YB_pyramid[s]
        h, w = center.shape[:2]
        surround_resized = cv2.resize(surround, (w, h))
        fm = np.abs(center - surround_resized)
        feature_maps.append(fm)

    return feature_maps


def create_orientation_feature_maps(image: np.ndarray) -> list:
    """
    Orientation feature maps 생성 (24개)

    논문 수식: O(c, s, θ) = |O(c, θ) ⊖ O(s, θ)|

    4 orientations × 6 (c,s) pairs = 24 maps
    """
    intensity = compute_intensity(image)
    orientations = get_orientations()

    feature_maps = []

    for theta in orientations:
        # Gabor filter 적용
        filtered = apply_gabor_filter(intensity, theta)

        # Pyramid 생성 후 center-surround
        pyramid = create_gaussian_pyramid(filtered)

        for c, s in get_cs_pairs():
            fm = center_surround_diff(pyramid, c, s)
            feature_maps.append(fm)

    return feature_maps


def main():
    parser = argparse.ArgumentParser(description='Feature Maps 생성 실습')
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

    # Intensity Feature Maps
    print("\n=== Intensity Feature Maps (6개) ===")
    intensity_maps = create_intensity_feature_maps(image)
    print(f"생성된 map 수: {len(intensity_maps)}")

    cs_pairs = get_cs_pairs()
    titles = [f'I({c},{s})' for c, s in cs_pairs]
    visualize_feature_maps(intensity_maps, titles=titles, ncols=6)

    # Color Feature Maps
    print("\n=== Color Feature Maps (12개) ===")
    color_maps = create_color_feature_maps(image)
    print(f"생성된 map 수: {len(color_maps)}")

    titles_rg = [f'RG({c},{s})' for c, s in cs_pairs]
    titles_by = [f'BY({c},{s})' for c, s in cs_pairs]
    visualize_feature_maps(color_maps, titles=titles_rg + titles_by, ncols=6)

    # Orientation Feature Maps
    print("\n=== Orientation Feature Maps (24개) ===")
    orientation_maps = create_orientation_feature_maps(image)
    print(f"생성된 map 수: {len(orientation_maps)}")

    orientations = ['0°', '45°', '90°', '135°']
    titles = []
    for theta in orientations:
        for c, s in cs_pairs:
            titles.append(f'O{theta}({c},{s})')
    visualize_feature_maps(orientation_maps, titles=titles, ncols=6)

    # 총 Feature Maps
    print("\n=== 총 Feature Maps ===")
    total = len(intensity_maps) + len(color_maps) + len(orientation_maps)
    print(f"Intensity: {len(intensity_maps)}")
    print(f"Color: {len(color_maps)}")
    print(f"Orientation: {len(orientation_maps)}")
    print(f"Total: {total}")

    # 분석: 가장 활성화된 feature map
    print("\n=== 분석: 각 채널별 최대 활성화 ===")
    analyze_activation(intensity_maps, color_maps, orientation_maps)


def create_sample_image() -> np.ndarray:
    """다양한 feature를 포함하는 샘플 이미지 생성"""
    size = 512
    image = np.ones((size, size, 3), dtype=np.uint8) * 128

    # 색상 영역
    cv2.circle(image, (100, 100), 50, (0, 0, 255), -1)  # 빨강
    cv2.circle(image, (200, 100), 50, (0, 255, 0), -1)  # 초록
    cv2.circle(image, (300, 100), 50, (255, 0, 0), -1)  # 파랑
    cv2.circle(image, (400, 100), 50, (0, 255, 255), -1)  # 노랑

    # 밝기 차이
    cv2.rectangle(image, (50, 200), (150, 300), (255, 255, 255), -1)
    cv2.rectangle(image, (200, 200), (300, 300), (50, 50, 50), -1)

    # 방향성 있는 선
    for i in range(5):
        y = 350 + i * 30
        cv2.line(image, (50, y), (150, y), (0, 0, 0), 3)  # 수평
        cv2.line(image, (200 + i * 30, 350), (200 + i * 30, 500), (0, 0, 0), 3)  # 수직

    # 대각선
    cv2.line(image, (350, 350), (500, 500), (0, 0, 0), 3)  # 45°
    cv2.line(image, (350, 500), (500, 350), (0, 0, 0), 3)  # 135°

    return image


def analyze_activation(intensity_maps, color_maps, orientation_maps):
    """각 채널별 활성화 분석"""
    def get_max_activation(maps):
        return max(np.max(m) for m in maps)

    def get_total_activation(maps):
        return sum(np.sum(m) for m in maps)

    print(f"Intensity - Max: {get_max_activation(intensity_maps):.4f}, "
          f"Total: {get_total_activation(intensity_maps):.2e}")
    print(f"Color     - Max: {get_max_activation(color_maps):.4f}, "
          f"Total: {get_total_activation(color_maps):.2e}")
    print(f"Orientation - Max: {get_max_activation(orientation_maps):.4f}, "
          f"Total: {get_total_activation(orientation_maps):.2e}")


if __name__ == "__main__":
    main()
