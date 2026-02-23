"""
2단계: Center-Surround Difference 구현 및 실습

학습 목표:
- 생물학적 receptive field 개념 이해
- 멀티스케일 차이 연산 구현

실행:
    python 02_center_surround.py [이미지경로]
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import argparse
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent))
from utils.pyramid import create_gaussian_pyramid, center_surround_diff, get_cs_pairs
from utils.filters import compute_intensity
from utils.visualization import visualize_feature_maps


def main():
    parser = argparse.ArgumentParser(description='Center-Surround Difference 실습')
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

    # Intensity 이미지 추출
    intensity = compute_intensity(image)

    # Gaussian Pyramid 생성
    pyramid = create_gaussian_pyramid(intensity)

    # 모든 (c, s) 쌍에 대해 center-surround 계산
    cs_pairs = get_cs_pairs()
    print("\n=== Center-Surround 쌍 ===")
    print("논문 정의: c ∈ {2,3,4}, s = c + δ, δ ∈ {3,4}")
    print(f"쌍: {cs_pairs}")

    feature_maps = []
    titles = []

    for c, s in cs_pairs:
        diff = center_surround_diff(pyramid, c, s)
        feature_maps.append(diff)
        titles.append(f'c={c}, s={s}')
        print(f"  ({c}, {s}): shape = {diff.shape}")

    # 시각화
    print("\n=== Center-Surround Feature Maps 시각화 ===")
    visualize_feature_maps(feature_maps, titles=titles, ncols=3,
                           save_path=args.save)

    # 실험 1: 같은 scale끼리 빼기
    print("\n=== 실험: 같은 scale 빼기 (c=s) ===")
    experiment_same_scale(pyramid)

    # 실험 2: 다른 delta 값 비교
    print("\n=== 실험: delta 값에 따른 차이 ===")
    experiment_delta_comparison(pyramid)


def create_sample_image() -> np.ndarray:
    """Edge와 contrast가 있는 샘플 이미지 생성"""
    size = 512
    image = np.ones((size, size, 3), dtype=np.uint8) * 128

    # 밝은 영역과 어두운 영역
    image[:, :size//2] = 200
    image[:, size//2:] = 50

    # 중앙에 원
    cv2.circle(image, (size//2, size//2), 100, (255, 255, 255), -1)

    # 작은 디테일
    for i in range(5):
        x = 100 + i * 80
        cv2.circle(image, (x, 400), 10 + i * 5, (0, 0, 255), -1)

    return image


def experiment_same_scale(pyramid: list):
    """같은 scale끼리 빼면 어떻게 되는지 실험"""
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    for ax, scale in zip(axes, [2, 3, 4]):
        # 같은 scale끼리 빼기 (결과는 0이어야 함)
        diff = np.abs(pyramid[scale] - pyramid[scale])

        ax.imshow(diff, cmap='hot')
        ax.set_title(f'|I({scale}) - I({scale})|\nMax: {diff.max():.4f}')
        ax.axis('off')

    plt.suptitle('같은 Scale 빼기 실험 (결과는 0)', fontsize=14)
    plt.tight_layout()
    plt.show()

    print("결론: 같은 scale끼리 빼면 0이 됨 (자기 자신과의 차이)")


def experiment_delta_comparison(pyramid: list):
    """delta 값 (3 vs 4)에 따른 차이 비교"""
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))

    for col, c in enumerate([2, 3, 4]):
        # delta = 3
        s3 = c + 3
        if s3 <= 8:
            diff3 = center_surround_diff(pyramid, c, s3)
            axes[0, col].imshow(diff3, cmap='hot')
            axes[0, col].set_title(f'c={c}, s={s3} (δ=3)')
            axes[0, col].axis('off')

        # delta = 4
        s4 = c + 4
        if s4 <= 8:
            diff4 = center_surround_diff(pyramid, c, s4)
            axes[1, col].imshow(diff4, cmap='hot')
            axes[1, col].set_title(f'c={c}, s={s4} (δ=4)')
            axes[1, col].axis('off')
        else:
            axes[1, col].axis('off')
            axes[1, col].set_title(f's={s4} > 8 (범위 초과)')

    plt.suptitle('δ=3 vs δ=4 비교\n(δ가 클수록 더 넓은 주변 영역과 비교)', fontsize=14)
    plt.tight_layout()
    plt.show()

    print("결론: δ가 클수록 더 넓은 공간적 맥락을 고려함")


if __name__ == "__main__":
    main()
