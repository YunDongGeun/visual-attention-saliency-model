"""
7단계: Attention Dynamics (WTA + IOR) 구현

학습 목표:
- Winner-Take-All (WTA) 구현
- Inhibition of Return (IOR) 구현
- FOA (Focus of Attention) 이동 시뮬레이션

실행:
    python 07_attention_dynamics.py [이미지경로]
    python 07_attention_dynamics.py --image images/test.jpg --fixations 10
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import argparse
from pathlib import Path
from typing import List, Tuple
from scipy.ndimage import maximum_filter

import sys
sys.path.insert(0, str(Path(__file__).parent))
from utils.visualization import visualize_attention_scanpath


class AttentionDynamics:
    """
    Attention Dynamics 시뮬레이션

    논문의 핵심 동작:
    1. Winner-Take-All: Saliency map에서 가장 salient한 위치 선택
    2. Inhibition of Return: 선택된 위치를 일시적으로 억제
    3. FOA 이동: 다음 salient 위치로 시선 이동
    """

    def __init__(self, saliency_map: np.ndarray,
                 inhibition_radius: int = None,
                 inhibition_strength: float = 1.0):
        """
        Args:
            saliency_map: 입력 saliency map
            inhibition_radius: IOR 반경 (픽셀). None이면 자동 계산
            inhibition_strength: IOR 강도 (0-1)
        """
        self.original_saliency = saliency_map.copy()
        self.current_saliency = saliency_map.copy()
        self.shape = saliency_map.shape

        # IOR 반경: 논문에서는 이미지 크기의 1/6
        if inhibition_radius is None:
            self.inhibition_radius = min(self.shape) // 6
        else:
            self.inhibition_radius = inhibition_radius

        self.inhibition_strength = inhibition_strength
        self.attended_locations = []
        self.saliency_history = [saliency_map.copy()]

    def winner_take_all(self) -> Tuple[int, int]:
        """
        Winner-Take-All: 가장 salient한 위치 반환

        논문에서는 2D leaky integrate-and-fire 뉴런 네트워크로 구현하지만,
        여기서는 간단히 최댓값 위치를 찾음

        Returns:
            (y, x): 최대 saliency 위치
        """
        max_idx = np.unravel_index(
            np.argmax(self.current_saliency),
            self.current_saliency.shape
        )
        return max_idx

    def inhibit_return(self, location: Tuple[int, int]):
        """
        Inhibition of Return (IOR) 적용

        선택된 위치 주변을 Gaussian 형태로 억제하여
        같은 위치로 즉시 돌아가지 않도록 함

        논문에서 IOR은 약 500-900ms 동안 지속됨

        Args:
            location: (y, x) 억제할 위치
        """
        y, x = location
        h, w = self.current_saliency.shape

        # 거리 맵 생성
        Y, X = np.ogrid[:h, :w]
        dist = np.sqrt((Y - y) ** 2 + (X - x) ** 2)

        # Gaussian 형태의 억제
        sigma = self.inhibition_radius / 2
        inhibition = np.exp(-dist ** 2 / (2 * sigma ** 2))

        # 원형 마스크 내에서만 억제
        mask = dist <= self.inhibition_radius
        inhibition_masked = inhibition * mask * self.inhibition_strength

        # 억제 적용
        self.current_saliency = self.current_saliency * (1 - inhibition_masked)

    def run(self, num_fixations: int = 10) -> List[Tuple[int, int]]:
        """
        Attention 시뮬레이션 실행

        Args:
            num_fixations: 시선 고정 횟수

        Returns:
            attended_locations: [(y1, x1), (y2, x2), ...] 방문 순서
        """
        self.attended_locations = []
        self.current_saliency = self.original_saliency.copy()
        self.saliency_history = [self.current_saliency.copy()]

        for i in range(num_fixations):
            # 1. WTA로 다음 위치 선택
            location = self.winner_take_all()
            self.attended_locations.append(location)

            # 2. IOR 적용
            self.inhibit_return(location)
            self.saliency_history.append(self.current_saliency.copy())

            # 진행 상황 출력
            saliency_val = self.original_saliency[location]
            print(f"  Fixation {i+1}: ({location[0]:3d}, {location[1]:3d}) "
                  f"- saliency: {saliency_val:.4f}")

        return self.attended_locations

    def visualize_scanpath(self, image: np.ndarray, save_path: str = None):
        """시선 경로 시각화"""
        visualize_attention_scanpath(image, self.attended_locations, save_path)

    def visualize_ior_effect(self):
        """IOR 효과 시각화"""
        n_steps = min(6, len(self.saliency_history))
        fig, axes = plt.subplots(2, n_steps, figsize=(3 * n_steps, 6))

        for i in range(n_steps):
            # Saliency map
            axes[0, i].imshow(self.saliency_history[i], cmap='hot')
            if i < len(self.attended_locations):
                y, x = self.attended_locations[i]
                axes[0, i].scatter(x, y, c='cyan', s=100, marker='x', linewidths=2)
            axes[0, i].set_title(f'Step {i}')
            axes[0, i].axis('off')

            # IOR mask (현재 - 이전 차이)
            if i > 0:
                diff = self.saliency_history[i-1] - self.saliency_history[i]
                axes[1, i].imshow(diff, cmap='hot')
                axes[1, i].set_title('IOR effect')
            else:
                axes[1, i].imshow(np.zeros_like(self.saliency_history[0]), cmap='hot')
                axes[1, i].set_title('(Initial)')
            axes[1, i].axis('off')

        plt.suptitle('Inhibition of Return 효과', fontsize=14)
        plt.tight_layout()
        plt.show()


def create_attention_animation(image: np.ndarray,
                               attention: AttentionDynamics,
                               output_path: str = 'attention.gif'):
    """
    Attention 이동 애니메이션 GIF 생성

    Args:
        image: 원본 이미지
        attention: AttentionDynamics 객체 (run() 실행 후)
        output_path: 출력 파일 경로
    """
    try:
        import imageio
    except ImportError:
        print("imageio가 설치되어 있지 않습니다. pip install imageio")
        return

    frames = []
    display_img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # 원본 이미지 크기로 위치 조정
    h_ratio = display_img.shape[0] / attention.shape[0]
    w_ratio = display_img.shape[1] / attention.shape[1]

    for i in range(len(attention.attended_locations)):
        frame = display_img.copy()

        # 현재까지의 경로 그리기
        for j in range(i + 1):
            sy, sx = attention.attended_locations[j]
            cy, cx = int(sy * h_ratio), int(sx * w_ratio)

            # 이전 점과 연결선
            if j > 0:
                py, px = attention.attended_locations[j - 1]
                py, px = int(py * h_ratio), int(px * w_ratio)
                cv2.line(frame, (px, py), (cx, cy), (255, 255, 0), 2)

            # 점
            color = (255, 0, 0) if j == i else (0, 255, 0)
            cv2.circle(frame, (cx, cy), 15, color, 3)

            # 번호
            cv2.putText(frame, str(j + 1), (cx + 20, cy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        frames.append(frame)

    # GIF 저장
    imageio.mimsave(output_path, frames, duration=0.7)
    print(f"GIF 저장됨: {output_path}")


# Saliency map 생성을 위한 함수들 (06에서 복사)
def normalize_map(feature_map: np.ndarray, M: float = 1.0) -> np.ndarray:
    map_min, map_max = np.min(feature_map), np.max(feature_map)
    if map_max - map_min < 1e-10:
        return np.zeros_like(feature_map)
    normalized = M * (feature_map - map_min) / (map_max - map_min)
    global_max = np.max(normalized)
    local_max_map = maximum_filter(normalized, size=3)
    local_maxima_mask = (normalized == local_max_map)
    other_maxima_mask = local_maxima_mask & ~(normalized == global_max)
    m_bar = np.mean(normalized[other_maxima_mask]) if np.sum(other_maxima_mask) > 0 else 0
    return normalized * (global_max - m_bar) ** 2


def create_simple_saliency(image: np.ndarray) -> np.ndarray:
    """간단한 saliency map 생성 (06에서 import 대신 직접 구현)"""
    from utils.pyramid import create_gaussian_pyramid, center_surround_diff, get_cs_pairs
    from utils.filters import compute_intensity, compute_color_channels, apply_gabor_filter, get_orientations

    intensity = compute_intensity(image)
    int_pyr = create_gaussian_pyramid(intensity)
    target_shape = int_pyr[4].shape[:2]
    cs_pairs = get_cs_pairs()

    def across_scale_add(maps):
        h, w = target_shape
        result = np.zeros((h, w), dtype=np.float32)
        for m in maps:
            resized = cv2.resize(normalize_map(m), (w, h))
            result += resized
        return result

    # Intensity
    int_maps = [center_surround_diff(int_pyr, c, s) for c, s in cs_pairs]
    I_bar = across_scale_add(int_maps)

    # Color
    channels = compute_color_channels(image)
    RG, GR = channels['R'] - channels['G'], channels['G'] - channels['R']
    BY, YB = channels['B'] - channels['Y'], channels['Y'] - channels['B']
    RG_pyr, GR_pyr = create_gaussian_pyramid(RG), create_gaussian_pyramid(GR)
    BY_pyr, YB_pyr = create_gaussian_pyramid(BY), create_gaussian_pyramid(YB)

    color_maps = []
    for c, s in cs_pairs:
        h, w = RG_pyr[c].shape[:2]
        color_maps.append(np.abs(RG_pyr[c] - cv2.resize(GR_pyr[s], (w, h))))
        color_maps.append(np.abs(BY_pyr[c] - cv2.resize(YB_pyr[s], (w, h))))
    C_bar = across_scale_add(color_maps)

    # Orientation
    ori_maps = []
    for theta in get_orientations():
        filtered = apply_gabor_filter(intensity, theta)
        ori_pyr = create_gaussian_pyramid(filtered)
        maps = [center_surround_diff(ori_pyr, c, s) for c, s in cs_pairs]
        ori_maps.append(across_scale_add(maps))
    O_bar = sum(normalize_map(m) for m in ori_maps)

    # Final
    saliency = (normalize_map(I_bar) + normalize_map(C_bar) + normalize_map(O_bar)) / 3
    s_min, s_max = saliency.min(), saliency.max()
    return (saliency - s_min) / (s_max - s_min + 1e-10)


def main():
    parser = argparse.ArgumentParser(description='Attention Dynamics 실습')
    parser.add_argument('image', nargs='?', default='images/test.jpg',
                        help='입력 이미지 경로')
    parser.add_argument('--fixations', type=int, default=10,
                        help='시선 고정 횟수')
    parser.add_argument('--ior-radius', type=int, default=None,
                        help='IOR 반경 (None=자동)')
    parser.add_argument('--save-gif', type=str, default=None,
                        help='GIF 저장 경로')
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

    # Saliency Map 생성
    print("\n=== Saliency Map 생성 ===")
    saliency = create_simple_saliency(image)
    print(f"Saliency map 크기: {saliency.shape}")

    # Attention Dynamics 실행
    print(f"\n=== Attention Dynamics (n={args.fixations}) ===")
    attention = AttentionDynamics(
        saliency,
        inhibition_radius=args.ior_radius
    )
    print(f"IOR 반경: {attention.inhibition_radius} 픽셀")

    locations = attention.run(num_fixations=args.fixations)

    # 시각화
    print("\n=== 시선 경로 시각화 ===")
    attention.visualize_scanpath(image)

    # IOR 효과 시각화
    print("\n=== IOR 효과 시각화 ===")
    attention.visualize_ior_effect()

    # GIF 생성
    if args.save_gif:
        print(f"\n=== GIF 생성 ===")
        create_attention_animation(image, attention, args.save_gif)

    # Pop-out 실험
    print("\n=== Pop-out 실험 ===")
    run_popout_experiment()


def create_sample_image() -> np.ndarray:
    """테스트용 샘플 이미지"""
    size = 512
    image = np.random.randint(100, 130, (size, size, 3), dtype=np.uint8)

    # 여러 salient 객체
    cv2.circle(image, (100, 100), 40, (0, 0, 255), -1)  # 빨강 (가장 salient)
    cv2.circle(image, (300, 150), 30, (0, 200, 200), -1)  # 노랑
    cv2.rectangle(image, (400, 300), (480, 400), (255, 255, 255), -1)  # 흰색
    cv2.circle(image, (150, 400), 35, (255, 0, 0), -1)  # 파랑

    return image


def run_popout_experiment():
    """Pop-out 실험: 하나만 다른 타겟이 첫 번째로 선택되는지 확인"""
    size = 256

    # 하나만 빨간색 (나머지 초록)
    image = np.ones((size, size, 3), dtype=np.uint8) * 128

    # 초록 원들 (방해자)
    np.random.seed(42)
    for _ in range(15):
        x, y = np.random.randint(30, size - 30, 2)
        cv2.circle(image, (x, y), 15, (0, 200, 0), -1)

    # 빨간 원 (타겟)
    target_x, target_y = 200, 150
    cv2.circle(image, (target_x, target_y), 15, (0, 0, 255), -1)

    # Saliency 계산
    saliency = create_simple_saliency(image)

    # Attention 실행
    attention = AttentionDynamics(saliency)
    locations = attention.run(num_fixations=5)

    # 결과 분석
    first_y, first_x = locations[0]
    h_ratio = size / saliency.shape[0]
    w_ratio = size / saliency.shape[1]
    first_y_img = int(first_y * h_ratio)
    first_x_img = int(first_x * w_ratio)

    dist_to_target = np.sqrt((first_x_img - target_x)**2 + (first_y_img - target_y)**2)

    print(f"\n타겟 위치: ({target_y}, {target_x})")
    print(f"첫 번째 fixation: ({first_y_img}, {first_x_img})")
    print(f"타겟까지 거리: {dist_to_target:.1f} 픽셀")

    if dist_to_target < 30:
        print("✓ Pop-out 성공! 타겟이 첫 번째로 선택됨")
    else:
        print("✗ Pop-out 실패: 타겟이 첫 번째로 선택되지 않음")

    # 시각화
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    axes[0].scatter(target_x, target_y, c='yellow', s=300, marker='*', edgecolors='black')
    axes[0].set_title('Pop-out 자극\n(빨간 원 = 타겟)')
    axes[0].axis('off')

    axes[1].imshow(saliency, cmap='hot')
    axes[1].set_title('Saliency Map')
    axes[1].axis('off')

    axes[2].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    for i, (y, x) in enumerate(locations[:3]):
        y_img, x_img = int(y * h_ratio), int(x * w_ratio)
        color = ['red', 'orange', 'yellow'][i]
        axes[2].scatter(x_img, y_img, c=color, s=200, edgecolors='white', linewidth=2)
        axes[2].text(x_img + 15, y_img, str(i+1), fontsize=12, color='white',
                     bbox=dict(facecolor='black', alpha=0.7))
    axes[2].set_title('Attention 경로 (상위 3개)')
    axes[2].axis('off')

    plt.suptitle('Pop-out 실험: 빨간 원이 첫 번째로 선택되어야 함', fontsize=14)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
