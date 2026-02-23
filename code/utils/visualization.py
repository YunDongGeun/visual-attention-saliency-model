"""
시각화 유틸리티 모듈

Pyramid, Feature Maps, Saliency Map 시각화 함수들
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Optional, Tuple

# 폰트변경
plt.rcParams['font.family'] = 'AppleGothic'
plt.rcParams['axes.unicode_minus'] = False

def visualize_pyramid(pyramid: List[np.ndarray],
                      title: str = "Gaussian Pyramid",
                      save_path: Optional[str] = None) -> None:
    """
    Gaussian Pyramid 시각화

    Args:
        pyramid: create_gaussian_pyramid()으로 생성된 피라미드
        title: 그래프 제목
        save_path: 저장 경로 (None이면 저장 안 함)
    """
    n_levels = len(pyramid)
    fig, axes = plt.subplots(1, n_levels, figsize=(2 * n_levels, 3))

    for i, (ax, level) in enumerate(zip(axes, pyramid)):
        # 정규화
        img = level.copy()
        if img.max() > img.min():
            img = (img - img.min()) / (img.max() - img.min())

        ax.imshow(img, cmap='gray')
        ax.set_title(f'Scale {i}\n{level.shape[1]}x{level.shape[0]}')
        ax.axis('off')

    plt.suptitle(title, fontsize=14)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def visualize_feature_maps(feature_maps: List[np.ndarray],
                           titles: Optional[List[str]] = None,
                           ncols: int = 6,
                           save_path: Optional[str] = None) -> None:
    """
    Feature maps 그리드 시각화

    Args:
        feature_maps: feature map 리스트
        titles: 각 map의 제목 리스트
        ncols: 열 개수
        save_path: 저장 경로
    """
    n_maps = len(feature_maps)
    nrows = (n_maps + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(2 * ncols, 2 * nrows))
    axes = axes.flatten() if n_maps > 1 else [axes]

    for i, (ax, fm) in enumerate(zip(axes, feature_maps)):
        # 정규화
        img = fm.copy()
        if img.max() > img.min():
            img = (img - img.min()) / (img.max() - img.min())

        ax.imshow(img, cmap='hot')
        if titles and i < len(titles):
            ax.set_title(titles[i], fontsize=8)
        else:
            ax.set_title(f'Map {i}', fontsize=8)
        ax.axis('off')

    # 남은 축 숨기기
    for j in range(i + 1, len(axes)):
        axes[j].axis('off')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def visualize_saliency(image: np.ndarray,
                       saliency: np.ndarray,
                       title: str = "Saliency Map",
                       save_path: Optional[str] = None) -> None:
    """
    Saliency map 시각화 (원본, heatmap, overlay)

    Args:
        image: 원본 이미지 (BGR)
        saliency: saliency map
        title: 그래프 제목
        save_path: 저장 경로
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # 원본 이미지
    if len(image.shape) == 3:
        display_img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    else:
        display_img = image
    axes[0].imshow(display_img, cmap='gray' if len(image.shape) == 2 else None)
    axes[0].set_title('Original Image')
    axes[0].axis('off')

    # Saliency map (heatmap)
    # 정규화
    sal_norm = saliency.copy()
    if sal_norm.max() > sal_norm.min():
        sal_norm = (sal_norm - sal_norm.min()) / (sal_norm.max() - sal_norm.min())

    im = axes[1].imshow(sal_norm, cmap='hot')
    axes[1].set_title('Saliency Map')
    axes[1].axis('off')
    plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

    # Overlay
    # saliency를 원본 이미지 크기로 조정
    h, w = display_img.shape[:2]
    sal_resized = cv2.resize(sal_norm, (w, h))

    if len(display_img.shape) == 2:
        overlay_base = np.stack([display_img] * 3, axis=-1).astype(np.float32)
        if overlay_base.max() > 1:
            overlay_base = overlay_base / 255.0
    else:
        overlay_base = display_img.astype(np.float32)
        if overlay_base.max() > 1:
            overlay_base = overlay_base / 255.0

    saliency_color = plt.cm.hot(sal_resized)[:, :, :3]
    blended = 0.6 * overlay_base + 0.4 * saliency_color
    blended = np.clip(blended, 0, 1)

    axes[2].imshow(blended)
    axes[2].set_title('Overlay')
    axes[2].axis('off')

    plt.suptitle(title, fontsize=14)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def visualize_conspicuity_maps(conspicuity: dict,
                               save_path: Optional[str] = None) -> None:
    """
    세 개의 Conspicuity map 시각화

    Args:
        conspicuity: {'I': intensity, 'C': color, 'O': orientation} 딕셔너리
        save_path: 저장 경로
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    titles = {
        'I': 'Intensity Conspicuity (Ī)',
        'C': 'Color Conspicuity (C̄)',
        'O': 'Orientation Conspicuity (Ō)'
    }

    for ax, (key, cmap) in zip(axes, conspicuity.items()):
        # 정규화
        img = cmap.copy()
        if img.max() > img.min():
            img = (img - img.min()) / (img.max() - img.min())

        im = ax.imshow(img, cmap='hot')
        ax.set_title(titles[key])
        ax.axis('off')
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def visualize_attention_scanpath(image: np.ndarray,
                                 locations: List[Tuple[int, int]],
                                 save_path: Optional[str] = None) -> None:
    """
    Attention scanpath (시선 경로) 시각화

    Args:
        image: 원본 이미지
        locations: [(y1, x1), (y2, x2), ...] 방문 순서
        save_path: 저장 경로
    """
    plt.figure(figsize=(10, 10))

    # 이미지 표시
    if len(image.shape) == 3:
        display_img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    else:
        display_img = image
    plt.imshow(display_img, cmap='gray' if len(image.shape) == 2 else None)

    # 방문 순서대로 점과 선 그리기
    n_locations = len(locations)
    for i, (y, x) in enumerate(locations):
        # 색상 (시간에 따라 변화)
        color = plt.cm.viridis(i / max(n_locations - 1, 1))

        # 점
        plt.scatter(x, y, c=[color], s=300, edgecolors='white',
                    linewidth=2, zorder=10)

        # 번호
        plt.text(x + 10, y, str(i + 1), fontsize=12, color='white',
                 fontweight='bold',
                 bbox=dict(boxstyle='round', facecolor='black', alpha=0.7))

        # 이전 점과 연결선
        if i > 0:
            prev_y, prev_x = locations[i - 1]
            plt.plot([prev_x, x], [prev_y, y], 'w-', linewidth=2, alpha=0.7)
            # 화살표 효과
            plt.annotate('', xy=(x, y), xytext=(prev_x, prev_y),
                         arrowprops=dict(arrowstyle='->', color='yellow',
                                         lw=2, alpha=0.7))

    plt.title(f'Attention Scanpath ({n_locations} fixations)')
    plt.axis('off')

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def compare_maps(map1: np.ndarray, map2: np.ndarray,
                 title1: str = "Map 1", title2: str = "Map 2",
                 save_path: Optional[str] = None) -> None:
    """
    두 개의 map 비교 시각화

    Args:
        map1, map2: 비교할 두 map
        title1, title2: 각 map의 제목
        save_path: 저장 경로
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # 정규화 함수
    def normalize(m):
        if m.max() > m.min():
            return (m - m.min()) / (m.max() - m.min())
        return m

    # Map 1
    axes[0].imshow(normalize(map1), cmap='hot')
    axes[0].set_title(title1)
    axes[0].axis('off')

    # Map 2
    axes[1].imshow(normalize(map2), cmap='hot')
    axes[1].set_title(title2)
    axes[1].axis('off')

    # 차이
    # 크기 맞추기
    h, w = min(map1.shape[0], map2.shape[0]), min(map1.shape[1], map2.shape[1])
    m1 = cv2.resize(normalize(map1), (w, h))
    m2 = cv2.resize(normalize(map2), (w, h))
    diff = np.abs(m1 - m2)

    axes[2].imshow(diff, cmap='hot')
    axes[2].set_title('Absolute Difference')
    axes[2].axis('off')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
