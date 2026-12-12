"""Thread-safe live camera processing for Streamlit WebRTC."""

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from threading import Lock
from typing import Callable

import av
import cv2
import numpy as np

from src.coin_filter import CoinAppearanceClassifier
from src.classification import (
    classify_coin_radii,
    format_rupiah,
    summarize_predictions,
)
from src.detection import DetectionConfig, draw_detected_circles
from src.main import process_image


@dataclass(frozen=True)
class LiveSummary:
    """Most recent thread-safe summary produced by the live frame callback."""

    counts_by_denomination: dict[int, int]
    estimated_total: int
    coin_count: int
    unknown_count: int
    frames_processed: int
    annotated_image: np.ndarray | None
    last_saved_path: str | None


class LiveResultStore:
    """Share the latest detection summary between the video and UI threads."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._snapshot = LiveSummary(
            counts_by_denomination={100: 0, 200: 0, 500: 0, 1000: 0},
            estimated_total=0,
            coin_count=0,
            unknown_count=0,
            frames_processed=0,
            annotated_image=None,
            last_saved_path=None,
        )

    def update(
        self,
        counts_by_denomination: dict[int, int],
        estimated_total: int,
        coin_count: int,
        unknown_count: int,
        annotated_image: np.ndarray,
        saved_image_path: Path | None,
    ) -> None:
        with self._lock:
            self._snapshot = LiveSummary(
                counts_by_denomination=counts_by_denomination.copy(),
                estimated_total=estimated_total,
                coin_count=coin_count,
                unknown_count=unknown_count,
                frames_processed=self._snapshot.frames_processed + 1,
                annotated_image=annotated_image.copy(),
                last_saved_path=(
                    str(saved_image_path)
                    if saved_image_path is not None
                    else self._snapshot.last_saved_path
                ),
            )

    def get_snapshot(self) -> LiveSummary:
        with self._lock:
            return LiveSummary(
                counts_by_denomination=self._snapshot.counts_by_denomination.copy(),
                estimated_total=self._snapshot.estimated_total,
                coin_count=self._snapshot.coin_count,
                unknown_count=self._snapshot.unknown_count,
                frames_processed=self._snapshot.frames_processed,
                annotated_image=(
                    self._snapshot.annotated_image.copy()
                    if self._snapshot.annotated_image is not None
                    else None
                ),
                last_saved_path=self._snapshot.last_saved_path,
            )


class DetectionImageSaver:
    """Save one annotated JPEG for each stable coin-detection event."""

    def __init__(
        self,
        output_directory: Path,
        stable_frames: int = 3,
        reset_frames: int = 15,
    ) -> None:
        if stable_frames < 1 or reset_frames < 1:
            raise ValueError("Jumlah frame harus lebih besar dari 0.")
        self._output_directory = output_directory
        self._stable_frames = stable_frames
        self._reset_frames = reset_frames
        self._lock = Lock()
        self._detection_streak = 0
        self._absence_streak = 0
        self._saved_for_event = False

    def save_if_detected(
        self, annotated_rgb: np.ndarray, has_coin: bool
    ) -> Path | None:
        with self._lock:
            if not has_coin:
                self._detection_streak = 0
                self._absence_streak += 1
                if self._absence_streak >= self._reset_frames:
                    self._saved_for_event = False
                return None

            self._absence_streak = 0
            if self._saved_for_event:
                return None

            self._detection_streak += 1
            if self._detection_streak < self._stable_frames:
                return None

            image_bgr = cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR)
            encoded, jpeg_image = cv2.imencode(".jpg", image_bgr)
            if not encoded:
                raise RuntimeError("Gambar hasil deteksi gagal dikonversi ke JPEG.")

            self._output_directory.mkdir(parents=True, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            output_path = self._output_directory / f"koin_{timestamp}.jpg"
            output_path.write_bytes(jpeg_image.tobytes())
            self._saved_for_event = True
            return output_path


def create_video_frame_callback(
    config: DetectionConfig,
    reference_radii_by_denomination: dict[int, float],
    max_relative_error: float,
    result_store: LiveResultStore,
    coin_classifier: CoinAppearanceClassifier,
    image_saver: DetectionImageSaver,
) -> Callable[[av.VideoFrame], av.VideoFrame]:
    """Create a WebRTC callback that annotates and counts each camera frame."""

    def process_video_frame(video_frame: av.VideoFrame) -> av.VideoFrame:
        frame_bgr = video_frame.to_ndarray(format="bgr24")
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        height, width = frame_rgb.shape[:2]
        scale = min(1.0, 800.0 / max(height, width))
        if scale < 1.0:
            analysis_rgb = cv2.resize(
                frame_rgb,
                (round(width * scale), round(height * scale)),
                interpolation=cv2.INTER_AREA,
            )
        else:
            analysis_rgb = frame_rgb

        detected_result = process_image(analysis_rgb, config)
        coin_circles = coin_classifier.filter_circles(
            analysis_rgb, detected_result.circles
        )
        detected_radii = tuple(radius for _, _, radius in coin_circles)
        radius_predictions = classify_coin_radii(
            detected_radii,
            reference_radii_by_denomination,
            max_relative_error,
        )
        visual_predictions = coin_classifier.classify_coin_denominations(
            analysis_rgb, coin_circles
        )
        predictions = tuple(
            visual_prediction
            if visual_prediction is not None
            else radius_prediction
            for visual_prediction, radius_prediction in zip(
                visual_predictions, radius_predictions
            )
        )
        counts, estimated_total, unknown_count = summarize_predictions(predictions)
        labels = tuple(
            format_rupiah(denomination) if denomination is not None else "?"
            for denomination in predictions
        )
        annotated_rgb = draw_detected_circles(
            analysis_rgb, coin_circles, labels=labels
        )
        saved_image_path = image_saver.save_if_detected(
            annotated_rgb, bool(coin_circles)
        )
        result_store.update(
            counts,
            estimated_total,
            len(coin_circles),
            unknown_count,
            annotated_rgb,
            saved_image_path,
        )
        gray_rgb = cv2.cvtColor(
            detected_result.grayscale_image, cv2.COLOR_GRAY2RGB
        )
        blur_rgb = cv2.cvtColor(detected_result.blurred_image, cv2.COLOR_GRAY2RGB)
        edge_rgb = cv2.cvtColor(detected_result.edge_image, cv2.COLOR_GRAY2RGB)
        live_montage = _create_live_montage(
            (
                ("DETEKSI", annotated_rgb),
                ("GRAYSCALE", gray_rgb),
                ("GAUSSIAN BLUR", blur_rgb),
                ("CANNY", edge_rgb),
            )
        )
        montage_bgr = cv2.cvtColor(live_montage, cv2.COLOR_RGB2BGR)
        return av.VideoFrame.from_ndarray(montage_bgr, format="bgr24")

    return process_video_frame


def _create_live_montage(
    labeled_images: tuple[tuple[str, np.ndarray], ...],
) -> np.ndarray:
    """Render the live detector and three processing stages in a 2x2 view."""
    if len(labeled_images) != 4:
        raise ValueError("Tampilan live memerlukan tepat empat panel.")

    image_height, image_width = labeled_images[0][1].shape[:2]
    tile_width = max(1, image_width // 2)
    tile_height = max(1, image_height // 2)
    montage = np.zeros(
        (tile_height * 2, tile_width * 2, 3), dtype=np.uint8
    )

    for index, (label, image) in enumerate(labeled_images):
        tile = cv2.resize(
            image, (tile_width, tile_height), interpolation=cv2.INTER_AREA
        )
        cv2.putText(
            tile,
            label,
            (8, min(24, tile_height - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        row, column = divmod(index, 2)
        y_start, x_start = row * tile_height, column * tile_width
        montage[
            y_start : y_start + tile_height,
            x_start : x_start + tile_width,
        ] = tile

    return montage
