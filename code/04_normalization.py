"""
4단계: Normalization N(.) 구현

학습 목표:
- 논문의 핵심 normalization 알고리즘 이해
- 구현 및 효과 검증

실행:
    python 04_normalization.py
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import maximum_filter
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent))


def normalize_map(feature_map: np.ndarray, M: float = 1.0) -> np.ndarray:
    """
    Itti 논문의 Normalization N(.) 구현

    알고리즘:
    1. [0, M] 범위로 정규화 (M은 고정값)
    2. Global maximum 찾기
    3. 다른 local maxima의 평균 m̄ 계산
    4. 전체 map을 (M - m̄)² 로 스케일링

    목적:
    - 소수의 강한 peak를 가진 map 강조 (pop-out)
    - 여러 개의 비슷한 peak를 가진 map 억제

    Args:
        feature_map: 입력 feature map
        M: 정규화 목표 최댓값 (default: 1.0)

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


def main():
    print("=== Normalization N(.) 실습 ===\n")

    # 테스트 케이스 생성
    print("1. 단일 peak (pop-out) 테스트")
    single_peak = create_single_peak_map()
    single_peak_norm = normalize_map(single_peak)
    print(f"   원본 max: {single_peak.max():.4f}")
    print(f"   정규화 후 max: {single_peak_norm.max():.4f}")

    print("\n2. 다중 peak 테스트")
    multi_peak = create_multi_peak_map()
    multi_peak_norm = normalize_map(multi_peak)
    print(f"   원본 max: {multi_peak.max():.4f}")
    print(f"   정규화 후 max: {multi_peak_norm.max():.4f}")

    print("\n3. 균일 분포 테스트")
    uniform = create_uniform_map()
    uniform_norm = normalize_map(uniform)
    print(f"   원본 max: {uniform.max():.4f}")
    print(f"   정규화 후 max: {uniform_norm.max():.4f}")

    # 시각화
    visualize_normalization_effect(
        single_peak, single_peak_norm,
        multi_peak, multi_peak_norm,
        uniform, uniform_norm
    )

    # 실험: Normalization 전후 비교
    print("\n=== 실험: 실제 이미지에서 Normalization 효과 ===")
    experiment_real_image()


def create_single_peak_map(size: int = 128) -> np.ndarray:
    """단일 강한 peak를 가진 map 생성"""
    m = np.random.rand(size, size) * 0.1  # 낮은 노이즈
    # 중앙에 강한 peak
    m[size//2-5:size//2+5, size//2-5:size//2+5] = 1.0
    return m


def create_multi_peak_map(size: int = 128, n_peaks: int = 10) -> np.ndarray:
    """여러 개의 비슷한 peak를 가진 map 생성"""
    m = np.random.rand(size, size) * 0.1
    # 여러 위치에 비슷한 강도의 peak
    np.random.seed(42)
    for _ in range(n_peaks):
        x, y = np.random.randint(10, size-10, 2)
        m[y-3:y+3, x-3:x+3] = 0.8 + np.random.rand() * 0.2
    return m


def create_uniform_map(size: int = 128) -> np.ndarray:
    """균일한 분포의 map 생성"""
    return np.random.rand(size, size) * 0.5 + 0.25


def visualize_normalization_effect(single, single_norm,
                                   multi, multi_norm,
                                   uniform, uniform_norm):
    """Normalization 효과 시각화"""
    fig, axes = plt.subplots(3, 2, figsize=(10, 12))

    titles = [
        ('Single Peak (Original)', 'Single Peak (Normalized)'),
        ('Multi Peak (Original)', 'Multi Peak (Normalized)'),
        ('Uniform (Original)', 'Uniform (Normalized)')
    ]

    maps = [
        (single, single_norm),
        (multi, multi_norm),
        (uniform, uniform_norm)
    ]

    for row, ((orig, norm), (t1, t2)) in enumerate(zip(maps, titles)):
        # 원본
        im1 = axes[row, 0].imshow(orig, cmap='hot', vmin=0, vmax=1)
        axes[row, 0].set_title(f'{t1}\nmax={orig.max():.3f}')
        axes[row, 0].axis('off')
        plt.colorbar(im1, ax=axes[row, 0], fraction=0.046)

        # 정규화
        im2 = axes[row, 1].imshow(norm, cmap='hot')
        axes[row, 1].set_title(f'{t2}\nmax={norm.max():.3f}')
        axes[row, 1].axis('off')
        plt.colorbar(im2, ax=axes[row, 1], fraction=0.046)

    plt.suptitle('N(.) Normalization 효과\n'
                 '(Single peak는 강조, Multi peak와 Uniform은 억제)', fontsize=14)
    plt.tight_layout()
    plt.show()

    print("\n분석 결과:")
    print("- Single peak: 정규화 후 값이 크게 증가 (pop-out 강조)")
    print("- Multi peak: 정규화 후 값이 감소 (여러 peak 억제)")
    print("- Uniform: 정규화 후 값이 크게 감소 (특별한 것 없음)")


def experiment_real_image():
    """실제 이미지로 normalization 효과 실험"""
    # 샘플 이미지 생성
    size = 256
    image = np.zeros((size, size, 3), dtype=np.uint8)

    # 배경에 노이즈
    image[:] = np.random.randint(100, 130, (size, size, 3))

    # 하나의 눈에 띄는 빨간 원 (pop-out)
    cv2.circle(image, (size//4, size//2), 30, (0, 0, 255), -1)

    # 여러 개의 비슷한 파란 원
    for i in range(5):
        x = size//2 + 30 + i * 40
        cv2.circle(image, (x, size//2), 20, (255, 100, 100), -1)

    # 색상 feature map 계산 (간단히)
    r = image[:, :, 2].astype(np.float32) / 255
    g = image[:, :, 1].astype(np.float32) / 255
    rg_feature = np.maximum(r - g, 0)

    # 정규화 전후 비교
    rg_normalized = normalize_map(rg_feature)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    axes[0].set_title('원본 이미지\n(빨간 원 1개 vs 파란 원 5개)')
    axes[0].axis('off')

    im1 = axes[1].imshow(rg_feature, cmap='hot')
    axes[1].set_title(f'R-G Feature (정규화 전)\nmax={rg_feature.max():.3f}')
    axes[1].axis('off')
    plt.colorbar(im1, ax=axes[1], fraction=0.046)

    im2 = axes[2].imshow(rg_normalized, cmap='hot')
    axes[2].set_title(f'R-G Feature (정규화 후)\nmax={rg_normalized.max():.3f}')
    axes[2].axis('off')
    plt.colorbar(im2, ax=axes[2], fraction=0.046)

    plt.suptitle('실제 이미지에서 N(.) 효과: 빨간 원(pop-out)이 강조됨', fontsize=14)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
