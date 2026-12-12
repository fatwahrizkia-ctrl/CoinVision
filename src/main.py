"""Image-processing pipeline that connects preprocessing and detection."""

from dataclasses import dataclass

import numpy as np

from src.detection import (
    DetectionConfig,
    detect_coin_circles,
    draw_detected_circles,
)
from src.preprocessing import (
    apply_gaussian_blur,
    convert_to_grayscale,
    detect_edges,
)


@dataclass(frozen=True)
class ProcessingResult:
    """All image stages and detections produced for an uploaded image."""

    grayscale_image: np.ndarray
    blurred_image: np.ndarray
    edge_image: np.ndarray
    annotated_image: np.ndarray
    circles: tuple[tuple[int, int, int], ...]


def process_image(
    rgb_image: np.ndarray, config: DetectionConfig | None = None
) -> ProcessingResult:
    """Process an RGB image and return intermediate stages and coin estimates."""
    if (
        not isinstance(rgb_image, np.ndarray)
        or rgb_image.ndim != 3
        or rgb_image.shape[2] != 3
        or rgb_image.dtype != np.uint8
        or rgb_image.shape[0] == 0
        or rgb_image.shape[1] == 0
    ):
        raise ValueError("Gambar masukan harus berupa array RGB uint8 yang valid.")

    settings = config or DetectionConfig()
    grayscale_image = convert_to_grayscale(rgb_image)
    blurred_image = apply_gaussian_blur(
        grayscale_image, settings.blur_kernel_size
    )
    edge_image = detect_edges(
        blurred_image,
        settings.canny_threshold_low,
        settings.canny_threshold_high,
    )
    circles = detect_coin_circles(blurred_image, settings)
    annotated_image = draw_detected_circles(rgb_image, circles)

    return ProcessingResult(
        grayscale_image=grayscale_image,
        blurred_image=blurred_image,
        edge_image=edge_image,
        annotated_image=annotated_image,
        circles=circles,
    )
