"""Fast, deterministic tests for image transforms, text segmentation and metrics."""
import unittest

import numpy as np

from src.degrade import add_gaussian_noise, add_gaussian_blur, reduce_contrast
from src.evaluate import compute_metrics, normalize
from src.preprocess import TREATMENTS, apply_treatment
from src.render_pages import segment_text, word_count

PARAMS = {
    "adaptive_block_size": 31, "adaptive_c": 10, "bilateral_d": 9,
    "bilateral_sigma_color": 75, "bilateral_sigma_space": 75,
    "clahe_clip_limit": 2.0, "clahe_tile_grid": [8, 8],
    "unsharp_sigma": 1.5, "unsharp_amount": 1.5,
}


class CoreTests(unittest.TestCase):
    def test_preprocess_all_treatments_return_grayscale_uint8(self):
        image = np.full((120, 180), 255, np.uint8)
        image[25:95, 40:140] = 20
        image[50:55, 50:130] = 90
        for treatment in TREATMENTS:
            result = apply_treatment(image, treatment, PARAMS)
            self.assertEqual(result.shape, image.shape)
            self.assertEqual(result.dtype, np.uint8)

    def test_color_baseline_is_grayscale(self):
        color = np.zeros((32, 48, 3), dtype=np.uint8)
        result = apply_treatment(color, "P0_baseline", PARAMS)
        self.assertEqual(result.ndim, 2)
        self.assertEqual(result.dtype, np.uint8)

    def test_degradation_is_reproducible(self):
        image = np.full((80, 80), 220, dtype=np.uint8)
        self.assertTrue(np.array_equal(add_gaussian_noise(image, 20, 42), add_gaussian_noise(image, 20, 42)))
        self.assertEqual(add_gaussian_blur(image, 1.0).shape, image.shape)
        self.assertEqual(reduce_contrast(image, 0.5).dtype, np.uint8)

    def test_metrics_and_normalization(self):
        self.assertEqual(normalize(" A\n B "), "A B")
        values = compute_metrics("OCR test", "OCR test")
        self.assertEqual(values["cer_pct"], 0.0)
        self.assertEqual(values["wer_pct"], 0.0)
        self.assertGreater(compute_metrics("OCR test", "OCR miss")["cer_pct"], 0)
        with self.assertRaises(ValueError):
            compute_metrics("", "text")

    def test_segment_bounds(self):
        sentence = "This is a reproducible test sentence with clear words. "
        text = sentence * 80
        segments = segment_text(text, 300, 420, 360)
        self.assertGreaterEqual(len(segments), 1)
        for segment in segments:
            self.assertGreaterEqual(word_count(segment), 300)
            self.assertLessEqual(word_count(segment), 420)


if __name__ == "__main__":
    unittest.main()
