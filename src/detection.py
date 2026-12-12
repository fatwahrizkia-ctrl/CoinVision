"""Hough Circle Transform configuration and coin-circle detection."""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class DetectionConfig:
    """Validated preprocessing and Hough parameters for a single image."""

    dp: float = 1.2
    min_distance: float = 60
    hough_param1: float = 120
    hough_param2: float = 18
    min_radius: int = 5
    max_radius: int = 0
    blur_kernel_size: int = 7
    canny_threshold_low: int = 50
    canny_threshold_high: int = 150

    def __post_init__(self) -> None:
        if self.dp <= 0:
            raise ValueError("dp harus lebih besar dari 0.")
        if self.min_distance <= 0:
            raise ValueError("Jarak minimum antarpusat harus lebih besar dari 0.")
        if self.hough_param1 <= 0 or self.hough_param2 <= 0:
            raise ValueError("param1 dan param2 harus lebih besar dari 0.")
        if self.min_radius < 0 or self.max_radius < 0:
            raise ValueError("Radius tidak boleh bernilai negatif.")
        if self.max_radius != 0 and self.max_radius < self.min_radius:
            raise ValueError(
                "Radius maksimum harus 0 (otomatis) atau setidaknya "
                "sama dengan radius minimum."
            )
        if self.blur_kernel_size < 3 or self.blur_kernel_size % 2 == 0:
            raise ValueError("Kernel Gaussian harus ganjil dan minimal 3.")
        if not (
            0
            <= self.canny_threshold_low
            < self.canny_threshold_high
            <= 255
        ):
            raise ValueError(
                "Ambang Canny harus memenuhi 0 <= bawah < atas <= 255."
            )


def detect_coin_circles(
    blurred_grayscale: np.ndarray, config: DetectionConfig
) -> tuple[tuple[int, int, int], ...]:
    """Return detected circles as (center_x, center_y, radius) tuples."""
    detected = cv2.HoughCircles(
        blurred_grayscale,
        cv2.HOUGH_GRADIENT,
        dp=config.dp,
        minDist=config.min_distance,
        param1=config.hough_param1,
        param2=config.hough_param2,
        minRadius=config.min_radius,
        maxRadius=config.max_radius,
    )
    if detected is None:
        return ()

    rounded_circles = np.rint(detected[0]).astype(np.int32)
    return tuple(
        (int(center_x), int(center_y), int(radius))
        for center_x, center_y, radius in rounded_circles
        if radius > 0
    )


def draw_detected_circles(
    rgb_image: np.ndarray,
    circles: tuple[tuple[int, int, int], ...],
    labels: tuple[str, ...] | None = None,
) -> np.ndarray:
    """Draw circle boundaries, centers, and optional labels on an RGB copy."""
    if labels is not None and len(labels) != len(circles):
        raise ValueError("Jumlah label harus sama dengan jumlah lingkaran.")

    annotated_image = rgb_image.copy()
    for index, (center_x, center_y, radius) in enumerate(circles, start=1):
        cv2.circle(
            annotated_image, (center_x, center_y), radius, (30, 180, 90), 3
        )
        cv2.circle(
            annotated_image, (center_x, center_y), 3, (255, 80, 40), -1
        )
        label = labels[index - 1] if labels is not None else str(index)
        cv2.putText(
            annotated_image,
            label,
            (center_x - max(8, len(label) * 5), center_y + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return annotated_image
