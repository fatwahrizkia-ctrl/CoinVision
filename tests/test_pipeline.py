"""Focused tests for the CoinVision processing pipeline."""

import json
import tempfile
import unittest
from pathlib import Path

import av
import cv2
import numpy as np

from src.coin_filter import CoinAppearanceClassifier
from src.classification import (
    classify_coin_radii,
    format_rupiah,
    summarize_predictions,
)
from src.detection import DetectionConfig
from src.live_camera import (
    DetectionImageSaver,
    LiveResultStore,
    create_video_frame_callback,
)
from src.main import process_image


class CoinVisionPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.project_root = Path(__file__).resolve().parents[1]
        cls.coin_classifier = CoinAppearanceClassifier(cls.project_root / "dataset")

    def setUp(self) -> None:
        self.config = DetectionConfig(
            dp=1.2,
            min_distance=40,
            hough_param1=100,
            hough_param2=25,
            min_radius=20,
            max_radius=45,
            blur_kernel_size=5,
            canny_threshold_low=40,
            canny_threshold_high=120,
        )

    def test_coin_classifier_follows_labeled_coin_and_non_coin_samples(
        self,
    ) -> None:
        dataset_dir = self.project_root / "dataset"
        annotations = json.loads(
            (dataset_dir / "coin_samples.json").read_text(encoding="utf-8")
        )

        for label, expected_coin in (("coin", True), ("non_coin", False)):
            for sample in annotations[label]:
                image_bgr = cv2.imread(str(dataset_dir / sample["image"]))
                self.assertIsNotNone(image_bgr)
                if image_bgr is None:
                    continue
                image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
                circle = tuple(sample["circle"])
                self.assertEqual(
                    self.coin_classifier.filter_circles(image_rgb, (circle,)),
                    (circle,) if expected_coin else (),
                    f"Label klasifikasi salah untuk {sample['image']} {circle}",
                )

    def test_coin_filter_accepts_coins_and_rejects_round_objects(self) -> None:
        dataset_dir = self.project_root / "dataset"
        image_cases = (
            ("koin 1.png", True),
            ("koin 2.png", True),
            ("koin 3.png", True),
            ("koin 4.png", True),
            ("non koin 1.png", False),
            ("non koin 2.png", False),
            ("non koin 3.png", False),
            ("non koin 4.png", False),
            ("non koin 5.png", False),
        )
        for filename, expect_coin in image_cases:
            image_bgr = cv2.imread(str(dataset_dir / filename))
            self.assertIsNotNone(image_bgr)
            if image_bgr is None:
                continue
            image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            circles = process_image(image_rgb, DetectionConfig()).circles
            accepted = self.coin_classifier.filter_circles(image_rgb, circles)
            if expect_coin:
                self.assertGreaterEqual(
                    len(accepted),
                    1,
                    f"Koin tidak lolos filter pada {filename}: {accepted}",
                )
            else:
                self.assertEqual(accepted, ())

    def test_coin_filter_rejects_circle_cut_off_by_image_edge(self) -> None:
        image_rgb = np.full((120, 120, 3), 127, dtype=np.uint8)

        accepted = self.coin_classifier.filter_circles(
            image_rgb, ((5, 60, 20),)
        )

        self.assertEqual(accepted, ())

    def test_recognizes_denomination_at_different_image_scales(self) -> None:
        dataset_dir = self.project_root / "dataset"
        annotations = json.loads(
            (dataset_dir / "coin_samples.json").read_text(encoding="utf-8")
        )
        denominations = (100, 200, 500, 1000)

        for denomination, sample in zip(denominations, annotations["coin"]):
            image_bgr = cv2.imread(str(dataset_dir / sample["image"]))
            self.assertIsNotNone(image_bgr)
            if image_bgr is None:
                continue
            for scale in (0.5, 0.75, 1.0, 1.25):
                scaled_image = cv2.resize(
                    image_bgr,
                    None,
                    fx=scale,
                    fy=scale,
                    interpolation=(
                        cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
                    ),
                )
                scaled_circle = tuple(
                    round(value * scale) for value in sample["circle"]
                )
                for gain, bias in ((0.7, 30), (1.0, 0), (1.3, -20)):
                    adjusted_image = np.clip(
                        scaled_image.astype(np.float32) * gain + bias,
                        0,
                        255,
                    ).astype(np.uint8)
                    rgb_image = cv2.cvtColor(
                        adjusted_image, cv2.COLOR_BGR2RGB
                    )
                    self.assertEqual(
                        self.coin_classifier.classify_coin_denominations(
                            rgb_image, (scaled_circle,)
                        ),
                        (denomination,),
                        "Pengenalan nominal gagal untuk "
                        f"Rp{denomination}, skala {scale}, cahaya {gain}.",
                    )

    def test_detects_and_reads_small_coin_without_fixed_radius(self) -> None:
        dataset_dir = self.project_root / "dataset"
        annotations = json.loads(
            (dataset_dir / "coin_samples.json").read_text(encoding="utf-8")
        )
        denominations = (100, 200, 500, 1000)

        for denomination, sample in zip(denominations, annotations["coin"]):
            image_bgr = cv2.imread(str(dataset_dir / sample["image"]))
            self.assertIsNotNone(image_bgr)
            if image_bgr is None:
                continue
            small_image = cv2.resize(
                image_bgr, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA
            )
            rgb_image = cv2.cvtColor(small_image, cv2.COLOR_BGR2RGB)
            circles = process_image(rgb_image, DetectionConfig()).circles
            accepted = self.coin_classifier.filter_circles(rgb_image, circles)
            predictions = self.coin_classifier.classify_coin_denominations(
                rgb_image, accepted
            )

            self.assertIn(
                denomination,
                predictions,
                f"Koin Rp{denomination} gagal dikenali pada ukuran kecil.",
            )

    def test_saves_one_jpeg_for_each_detection_event(self) -> None:
        image_rgb = np.full((64, 64, 3), (80, 140, 200), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_directory = Path(temporary_directory) / "hasil"
            saver = DetectionImageSaver(
                output_directory, stable_frames=2, reset_frames=2
            )

            self.assertIsNone(saver.save_if_detected(image_rgb, True))
            first_path = saver.save_if_detected(image_rgb, True)
            self.assertIsNotNone(first_path)
            self.assertIsNone(saver.save_if_detected(image_rgb, True))
            if first_path is not None:
                saved_image = cv2.imread(str(first_path))
                self.assertIsNotNone(saved_image)
                if saved_image is not None:
                    self.assertEqual(saved_image.shape, (64, 64, 3))

            saver.save_if_detected(image_rgb, False)
            saver.save_if_detected(image_rgb, False)
            self.assertIsNone(saver.save_if_detected(image_rgb, True))
            second_path = saver.save_if_detected(image_rgb, True)
            self.assertIsNotNone(second_path)
            if first_path is not None and second_path is not None:
                self.assertNotEqual(first_path, second_path)

    def test_live_callback_filters_and_saves_detected_coins(self) -> None:
        dataset_dir = self.project_root / "dataset"
        image_bgr = cv2.imread(str(dataset_dir / "koin 1.png"))
        self.assertIsNotNone(image_bgr)
        if image_bgr is None:
            return

        result_store = LiveResultStore()
        with tempfile.TemporaryDirectory() as temporary_directory:
            saver = DetectionImageSaver(
                Path(temporary_directory), stable_frames=2, reset_frames=2
            )
            callback = create_video_frame_callback(
                DetectionConfig(),
                {100: 100.0, 200: 80.0, 500: 51.0, 1000: 40.0},
                0.25,
                result_store,
                self.coin_classifier,
                saver,
            )
            for _ in range(2):
                video_frame = av.VideoFrame.from_ndarray(
                    image_bgr, format="bgr24"
                )
                callback(video_frame)

            snapshot = result_store.get_snapshot()
            self.assertEqual(snapshot.coin_count, 1)
            self.assertEqual(snapshot.counts_by_denomination[100], 1)
            self.assertEqual(snapshot.counts_by_denomination[500], 0)
            self.assertEqual(snapshot.estimated_total, 100)
            self.assertIsNotNone(snapshot.last_saved_path)
            if snapshot.last_saved_path is not None:
                saved_image = cv2.imread(snapshot.last_saved_path)
                self.assertIsNotNone(saved_image)
                if saved_image is not None:
                    self.assertEqual(saved_image.shape, image_bgr.shape)

    def test_detects_circles_in_synthetic_coin_scene(self) -> None:
        image = np.full((240, 360, 3), 245, dtype=np.uint8)
        cv2.circle(image, (95, 120), 35, (25, 25, 25), 3)
        cv2.circle(image, (255, 120), 35, (25, 25, 25), 3)

        result = process_image(image, self.config)

        self.assertGreaterEqual(len(result.circles), 2)
        self.assertEqual(result.grayscale_image.shape, (240, 360))
        self.assertEqual(result.blurred_image.shape, (240, 360))
        self.assertEqual(result.edge_image.shape, (240, 360))
        self.assertEqual(result.annotated_image.shape, image.shape)

    def test_blank_scene_has_no_detected_circles(self) -> None:
        image = np.full((180, 240, 3), 127, dtype=np.uint8)

        result = process_image(image, self.config)

        self.assertEqual(result.circles, ())
        np.testing.assert_array_equal(result.annotated_image, image)

    def test_detects_coin_with_moderate_image_noise(self) -> None:
        image = np.full((280, 280, 3), 210, dtype=np.uint8)
        cv2.circle(image, (140, 140), 42, (35, 35, 35), 4)
        noise = np.random.default_rng(42).normal(0, 8, image.shape)
        noisy_image = np.clip(image.astype(np.float32) + noise, 0, 255).astype(
            np.uint8
        )

        result = process_image(noisy_image, self.config)

        self.assertTrue(
            any(
                abs(center_x - 140) <= 8
                and abs(center_y - 140) <= 8
                and abs(radius - 42) <= 8
                for center_x, center_y, radius in result.circles
            ),
            f"Tidak ditemukan lingkaran dekat posisi koin: {result.circles}",
        )

    def test_rejects_invalid_image_array(self) -> None:
        with self.assertRaises(ValueError):
            process_image(np.zeros((10, 10), dtype=np.uint8), self.config)

    def test_classifies_calibrated_radii_and_ignores_outliers(self) -> None:
        references = {100: 25.0, 200: 35.0, 500: 45.0, 1000: 55.0}

        predictions = classify_coin_radii(
            (26, 34, 47, 90), references, max_relative_error=0.15
        )

        self.assertEqual(predictions, (100, 200, 500, None))
        counts, estimated_total, unknown_count = summarize_predictions(predictions)
        self.assertEqual(counts, {100: 1, 200: 1, 500: 1, 1000: 0})
        self.assertEqual(estimated_total, 800)
        self.assertEqual(unknown_count, 1)

    def test_rejects_duplicate_radius_calibration(self) -> None:
        with self.assertRaises(ValueError):
            classify_coin_radii(
                (20,), {100: 20.0, 200: 20.0, 500: 40.0, 1000: 50.0}
            )

    def test_formats_amount_with_indonesian_separator(self) -> None:
        self.assertEqual(format_rupiah(1100), "Rp1.100")

    def test_live_camera_callback_returns_frame_and_updates_summary(self) -> None:
        image_bgr = np.full((120, 160, 3), 127, dtype=np.uint8)
        video_frame = av.VideoFrame.from_ndarray(image_bgr, format="bgr24")
        result_store = LiveResultStore()
        with tempfile.TemporaryDirectory() as temporary_directory:
            image_saver = DetectionImageSaver(Path(temporary_directory))
            callback = create_video_frame_callback(
                self.config,
                {100: 25.0, 200: 35.0, 500: 45.0, 1000: 55.0},
                0.25,
                result_store,
                self.coin_classifier,
                image_saver,
            )
            output_frame = callback(video_frame)
        snapshot = result_store.get_snapshot()

        self.assertEqual(output_frame.to_ndarray(format="bgr24").shape, image_bgr.shape)
        self.assertEqual(snapshot.frames_processed, 1)
        self.assertEqual(snapshot.coin_count, 0)
        self.assertEqual(snapshot.estimated_total, 0)
        self.assertIsNotNone(snapshot.annotated_image)
        if snapshot.annotated_image is not None:
            self.assertEqual(snapshot.annotated_image.shape, image_bgr.shape)
            jpeg_encoded, jpeg_image = cv2.imencode(
                ".jpg",
                cv2.cvtColor(snapshot.annotated_image, cv2.COLOR_RGB2BGR),
            )
            self.assertTrue(jpeg_encoded)
            decoded_image = cv2.imdecode(jpeg_image, cv2.IMREAD_COLOR)
            self.assertEqual(decoded_image.shape, image_bgr.shape)


if __name__ == "__main__":
    unittest.main()
