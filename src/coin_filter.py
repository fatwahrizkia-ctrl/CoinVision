"""Experimental coin-vs-round-object classifier trained from local samples."""

import json
from pathlib import Path
from typing import TypeAlias

import cv2
import numpy as np

from src.classification import COIN_DENOMINATIONS


Circle: TypeAlias = tuple[int, int, int]
MINIMUM_COIN_MARGIN = 0.05
MAX_DENOMINATION_FEATURE_DISTANCE = 3.0
MIN_DENOMINATION_DISTANCE_GAP = 0.6


class CoinAppearanceClassifier:
    """Train a small HOG/SVM filter from manually annotated coin samples."""

    def __init__(self, dataset_directory: Path) -> None:
        annotations_path = dataset_directory / "coin_samples.json"
        annotations = json.loads(annotations_path.read_text(encoding="utf-8"))
        self._hog = cv2.HOGDescriptor(
            (64, 64),
            (16, 16),
            (8, 8),
            (8, 8),
            9,
        )

        features: list[np.ndarray] = []
        labels: list[int] = []
        denomination_templates: dict[int, list[np.ndarray]] = {
            denomination: [] for denomination in COIN_DENOMINATIONS
        }
        for class_name, class_label in (("coin", 1), ("non_coin", 0)):
            samples = annotations.get(class_name)
            if not isinstance(samples, list) or len(samples) < 2:
                raise ValueError(
                    f"Dataset kelas {class_name!r} harus memiliki "
                    "setidaknya dua anotasi."
                )
            for sample in samples:
                image_path = dataset_directory / sample["image"]
                image_bgr = cv2.imread(str(image_path))
                if image_bgr is None:
                    raise FileNotFoundError(
                        f"Gambar dataset tidak dapat dibaca: {image_path}"
                    )
                image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
                coordinates = sample["circle"]
                if not isinstance(coordinates, list) or len(coordinates) != 3:
                    raise ValueError(
                        f"Anotasi lingkaran tidak valid pada {image_path}."
                    )
                circle: Circle = (
                    int(coordinates[0]),
                    int(coordinates[1]),
                    int(coordinates[2]),
                )
                if circle[2] <= 0:
                    raise ValueError(
                        f"Radius anotasi harus positif pada {image_path}."
                    )
                if not self._fits_image(image_rgb, circle):
                    raise ValueError(
                        f"Anotasi lingkaran harus utuh di dalam {image_path}."
                    )
                normalized_patch = self._extract_normalized_grayscale(
                    image_rgb, circle
                )
                features.append(self._hog.compute(normalized_patch).reshape(-1))
                labels.append(class_label)
                if class_name == "coin":
                    denomination = sample.get("denomination")
                    if denomination not in denomination_templates:
                        raise ValueError(
                            f"Nominal koin tidak didukung pada {image_path}: "
                            f"{denomination!r}."
                        )
                    denomination_templates[denomination].extend(
                        self._denomination_features(
                            self._extract_denomination_patch(
                                image_rgb, circle
                            )
                        )
                    )

        missing_denominations = tuple(
            denomination
            for denomination, templates in denomination_templates.items()
            if not templates
        )
        if missing_denominations:
            raise ValueError(
                "Dataset tidak memiliki contoh nominal: "
                f"{missing_denominations}."
            )

        training_samples = np.asarray(features, dtype=np.float32)
        training_labels = np.asarray(labels, dtype=np.int32)
        class_counts = np.bincount(training_labels, minlength=2)
        class_weights = np.asarray(
            [
                [len(training_labels) / (2 * class_counts[0])],
                [len(training_labels) / (2 * class_counts[1])],
            ],
            dtype=np.float32,
        )
        self._model = cv2.ml.SVM_create()
        self._model.setType(cv2.ml.SVM_C_SVC)
        self._model.setKernel(cv2.ml.SVM_LINEAR)
        self._model.setC(0.1)
        self._model.setClassWeights(class_weights)
        if not self._model.train(
            training_samples, cv2.ml.ROW_SAMPLE, training_labels
        ):
            raise RuntimeError("Classifier koin gagal dilatih dari dataset.")
        self._denomination_templates = {
            denomination: tuple(templates)
            for denomination, templates in denomination_templates.items()
        }

    def filter_circles(
        self, rgb_image: np.ndarray, circles: tuple[Circle, ...]
    ) -> tuple[Circle, ...]:
        """Keep circles whose visual features match the labeled coin samples."""
        accepted: list[Circle] = []
        for circle in circles:
            if not self._fits_image(rgb_image, circle):
                continue
            features = self._extract_features(rgb_image, circle).reshape(1, -1)
            _, prediction = self._model.predict(features)
            _, raw_score = self._model.predict(
                features, flags=cv2.ml.STAT_MODEL_RAW_OUTPUT
            )
            if (
                int(prediction[0, 0]) == 1
                and float(raw_score[0, 0]) <= -MINIMUM_COIN_MARGIN
            ):
                accepted.append(circle)
        return tuple(accepted)

    def classify_coin_denominations(
        self, rgb_image: np.ndarray, circles: tuple[Circle, ...]
    ) -> tuple[int | None, ...]:
        """Recognize denomination from scale-normalized visual coin patterns."""
        predictions: list[int | None] = []
        for circle in circles:
            if not self._fits_image(rgb_image, circle):
                predictions.append(None)
                continue

            denomination_patch = self._extract_denomination_patch(
                rgb_image, circle
            )
            features = self._hog.compute(denomination_patch).reshape(-1)
            distances = sorted(
                (
                    min(
                        float(np.linalg.norm(features - template))
                        for template in templates
                    ),
                    denomination,
                )
                for denomination, templates in self._denomination_templates.items()
            )
            best_distance, best_denomination = distances[0]
            next_distance = distances[1][0]
            if (
                best_distance <= MAX_DENOMINATION_FEATURE_DISTANCE
                and next_distance - best_distance
                >= MIN_DENOMINATION_DISTANCE_GAP
            ):
                predictions.append(best_denomination)
            else:
                predictions.append(None)
        return tuple(predictions)

    @staticmethod
    def _fits_image(rgb_image: np.ndarray, circle: Circle) -> bool:
        center_x, center_y, radius = circle
        return (
            center_x - radius >= 0
            and center_y - radius >= 0
            and center_x + radius < rgb_image.shape[1]
            and center_y + radius < rgb_image.shape[0]
        )

    def _denomination_features(
        self, normalized_patch: np.ndarray
    ) -> tuple[np.ndarray, ...]:
        rotations = (
            normalized_patch,
            cv2.rotate(normalized_patch, cv2.ROTATE_90_CLOCKWISE),
            cv2.rotate(normalized_patch, cv2.ROTATE_180),
            cv2.rotate(normalized_patch, cv2.ROTATE_90_COUNTERCLOCKWISE),
        )
        features: list[np.ndarray] = []
        for rotated in rotations:
            for gain, bias in ((0.75, 20), (1.0, 0), (1.2, -15)):
                adjusted = np.clip(
                    rotated.astype(np.float32) * gain + bias, 0, 255
                ).astype(np.uint8)
                features.append(
                    self._hog.compute(adjusted).reshape(-1).astype(np.float32)
                )
        return tuple(features)

    @staticmethod
    def _extract_denomination_patch(
        rgb_image: np.ndarray, circle: Circle
    ) -> np.ndarray:
        center_x, center_y, radius = circle
        half_width = max(1, round(radius * 0.82))
        half_height = max(1, round(radius * 0.56))
        left = max(0, center_x - half_width)
        top = max(0, center_y - half_height)
        right = min(rgb_image.shape[1], center_x + half_width + 1)
        bottom = min(rgb_image.shape[0], center_y + half_height + 1)
        crop = cv2.cvtColor(
            rgb_image[top:bottom, left:right], cv2.COLOR_RGB2GRAY
        )
        height, width = crop.shape
        side = max(height, width)
        padded = np.full((side, side), int(np.mean(crop)), dtype=np.uint8)
        offset_y = (side - height) // 2
        offset_x = (side - width) // 2
        padded[offset_y : offset_y + height, offset_x : offset_x + width] = crop
        return cv2.resize(padded, (64, 64), interpolation=cv2.INTER_AREA)

    def _extract_features(
        self, rgb_image: np.ndarray, circle: Circle
    ) -> np.ndarray:
        normalized = self._extract_normalized_grayscale(rgb_image, circle)
        return self._hog.compute(normalized).reshape(-1)

    @staticmethod
    def _extract_normalized_grayscale(
        rgb_image: np.ndarray, circle: Circle
    ) -> np.ndarray:
        center_x, center_y, radius = circle
        margin = max(1, round(radius * 1.1))
        left = max(0, center_x - margin)
        top = max(0, center_y - margin)
        right = min(rgb_image.shape[1], center_x + margin + 1)
        bottom = min(rgb_image.shape[0], center_y + margin + 1)
        if right <= left or bottom <= top:
            raise ValueError("Area lingkaran berada di luar gambar.")

        crop = rgb_image[top:bottom, left:right]
        grayscale = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
        return cv2.resize(
            grayscale, (64, 64), interpolation=cv2.INTER_AREA
        )
