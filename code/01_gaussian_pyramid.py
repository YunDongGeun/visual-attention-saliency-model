"""
1단계: Gaussian Pyramid 구현 및 실습

학습 목표:
- 9-scale Gaussian Pyramid 이해 및 구현
- 다중 스케일에서 이미지 표현 학습

실행:
    python 01_gaussian_pyramid.py [이미지경로]
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import argparse
from pathlib import Path

# 유틸리티 모듈 임포트
import sys
sys.path.insert(0, str(Path(__file__).parent))
from utils.pyramid import create_gaussian_pyramid
from utils.visualization import visualize_pyramid


def main():
    parser = argparse.ArgumentParser(description='Gaussian Pyramid 실습')
    parser.add_argument('image', nargs='?', default='./images/test.jpg',
                        help='입력 이미지 경로')
    parser.add_argument('--levels', type=int, default=9,
                        help='피라미드 레벨 수 (default: 9)')
    parser.add_argument('--save', type=str, default='../output',
                        help='결과 저장 경로')
    args = parser.parse_args()

    # 이미지 로드
    image_path = Path(args.image)
    if not image_path.exists():
        print(f"이미지를 찾을 수 없습니다: {image_path}")
        print("샘플 이미지를 생성합니다...")

        # 샘플 이미지 생성
        image = create_sample_image()
    else:
        image = cv2.imread(str(image_path))
        if image is None:
            print(f"이미지를 로드할 수 없습니다: {image_path}")
            return

    print(f"원본 이미지 크기: {image.shape}")

    # Grayscale 변환
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Gaussian Pyramid 생성
    pyramid = create_gaussian_pyramid(gray, levels=args.levels)

    # 각 레벨 정보 출력
    print("\n=== Gaussian Pyramid 정보 ===")
    for i, level in enumerate(pyramid):
        print(f"Scale {i}: {level.shape[1]:4d} x {level.shape[0]:4d} "
              f"(축소 비율 1:{2**i})")

    # 시각화
    visualize_pyramid(pyramid, title="Gaussian Pyramid", save_path=args.save)

    # 추가 실험: 다양한 레벨 수 비교
    print("\n=== 실험: 레벨 수에 따른 차이 ===")
    experiment_different_levels(gray)


def create_sample_image() -> np.ndarray:
    """샘플 테스트 이미지 생성"""
    size = 512
    image = np.ones((size, size, 3), dtype=np.uint8) * 200

    # 여러 크기의 원 그리기
    cv2.circle(image, (100, 100), 30, (255, 0, 0), -1)  # 파란 원
    cv2.circle(image, (300, 150), 50, (0, 255, 0), -1)  # 초록 원
    cv2.circle(image, (200, 350), 70, (0, 0, 255), -1)  # 빨간 원

    # 사각형
    cv2.rectangle(image, (350, 300), (450, 400), (255, 255, 0), -1)

    # 텍스트
    cv2.putText(image, "TEST", (150, 480), cv2.FONT_HERSHEY_SIMPLEX,
                2, (0, 0, 0), 3)

    return image


def experiment_different_levels(gray_image: np.ndarray):
    """다양한 레벨 수로 피라미드 생성 비교"""
    level_options = [5, 7, 9]

    fig, axes = plt.subplots(len(level_options), 1, figsize=(12, 4 * len(level_options)))

    for ax, levels in zip(axes, level_options):
        pyramid = create_gaussian_pyramid(gray_image, levels=levels)

        # 모든 레벨을 한 줄로 표시
        combined = np.zeros((gray_image.shape[0], 10), dtype=np.float32)
        x_offset = 0

        for i, level in enumerate(pyramid):
            # 첫 번째 레벨 높이에 맞춰 조정
            h = gray_image.shape[0]
            level_resized = cv2.resize(level, (level.shape[1], h))

            # 너비 계산
            w = level_resized.shape[1]
            if x_offset + w > combined.shape[1]:
                # 필요시 캔버스 확장
                new_combined = np.zeros((h, x_offset + w + 100), dtype=np.float32)
                new_combined[:, :combined.shape[1]] = combined
                combined = new_combined

            combined[:, x_offset:x_offset + w] = level_resized
            x_offset += w + 10

        # 정규화
        if combined.max() > combined.min():
            combined = (combined - combined.min()) / (combined.max() - combined.min())

        ax.imshow(combined[:, :x_offset], cmap='gray')
        ax.set_title(f'Levels = {levels}')
        ax.axis('off')

    plt.suptitle('레벨 수에 따른 Gaussian Pyramid 비교', fontsize=14)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
