"""Unit tests for the standard JPEG-1 pipeline with Golin-Rote DP and bundled test photos."""

import unittest

from src.color_contexts import BUNDLED_PHOTO_SPECS, generate_color_context
from src.jpeg_pipeline import COLOR_MODES, compress_and_decompress_jpeg_golin_rote


class TestJpegPipeline(unittest.TestCase):
    def test_bundled_test_images_present_and_roundtrip(self) -> None:
        names = {s.image_path.name for s in BUNDLED_PHOTO_SPECS if s.image_path is not None}
        self.assertIn("WIN_20261107_13_21_02_Pro.jpg", names)
        self.assertIn("bilde.jpg", names)

        for spec in BUNDLED_PHOTO_SPECS:
            img = generate_color_context(spec.key, size=192)
            for w0, w1 in [(1, 1), (1, 3), (3, 1)]:
                res = compress_and_decompress_jpeg_golin_rote(
                    rgb_image=img, w0=w0, w1=w1, quality=75, color_mode="YCbCr 4:2:0"
                )
                self.assertTrue(res.exact_entropy_roundtrip, f"Roundtrip failed for {spec.name}, ({w0},{w1})")
                self.assertEqual(res.reconstructed_rgb.shape, img.shape)
                self.assertGreater(res.compression_ratio, 5.0)
                self.assertGreater(res.psnr_db, 28.0)

    def test_roundtrip_across_color_modes_and_weights(self) -> None:
        img = generate_color_context("high_chroma", size=96)
        for mode in COLOR_MODES:
            for w0, w1 in [(1, 1), (1, 3), (3, 1)]:
                res = compress_and_decompress_jpeg_golin_rote(
                    rgb_image=img, w0=w0, w1=w1, quality=75, color_mode=mode
                )
                self.assertTrue(res.exact_entropy_roundtrip)
                self.assertEqual(res.reconstructed_rgb.shape, img.shape)
                if w0 == 1 and w1 == 1:
                    self.assertAlmostEqual(res.compression_ratio, res.huffman_compression_ratio, places=6)
                else:
                    self.assertLessEqual(res.weighted_prefix_cost, res.huffman_weighted_prefix_cost + 1e-6)


if __name__ == "__main__":
    unittest.main()
