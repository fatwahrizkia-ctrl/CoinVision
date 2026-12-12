"""Image preprocessing stages used by the CoinVision pipeline."""

import cv2
import numpy as np


def convert_to_grayscale(rgb_image: np.ndarray) -> np.ndarray:
    """Convert an 8-bit RGB image to a single-channel grayscale image."""
    return cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)


def apply_gaussian_blur(
    grayscale_image: np.ndarray, kernel_size: int
) -> np.ndarray:
    """Smooth small intensity variations using a square Gaussian kernel."""
    if kernel_size < 3 or kernel_size % 2 == 0:
        raise ValueError("Ukuran kernel Gaussian harus bilangan ganjil minimal 3.")
    return cv2.GaussianBlur(
        grayscale_image, (kernel_size, kernel_size), sigmaX=0
    )


def detect_edges(
    blurred_image: np.ndarray, threshold_low: int, threshold_high: int
) -> np.ndarray:
    """Create a binary Canny edge map from the blurred grayscale image."""
    if not 0 <= threshold_low < threshold_high <= 255:
        raise ValueError(
            "Ambang Canny harus memenuhi 0 <= ambang bawah < "
            "ambang atas <= 255."
        )
    return cv2.Canny(blurred_image, threshold_low, threshold_high)
