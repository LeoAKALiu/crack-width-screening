import unittest
from importlib.util import find_spec

available = all(find_spec(module) is not None for module in ("numpy", "cv2", "scipy", "skimage"))
if available:
    import numpy as np

    from crackwidth import optics
    from crackwidth.measurement import (
        compute_scale_and_uncertainty,
        measure_fwhm,
        measure_mask,
        otsu_mask,
    )


@unittest.skipUnless(available, "Install the imaging extra")
class ImagingTests(unittest.TestCase):
    def setUp(self):
        self.scale = compute_scale_and_uncertainty(3000, 3000)
        self.mask = np.zeros((192, 192), dtype=np.uint8)
        self.mask[:, 93:99] = 1
        self.gray = (190 - 100 * self.mask).astype(np.uint8)

    def test_native_width(self):
        self.assertEqual(self.scale["s_mm_px"], 0.05)
        for mask in (self.mask, self.mask.T, otsu_mask(self.gray, 0.05)):
            row = measure_mask(mask, 96, 96, self.scale)
            self.assertEqual(row["w_hat_mm"], 0.3)
            self.assertEqual(row["valid_transects"], 9)
            self.assertGreater(row["U95_mm"], 0)
        self.assertEqual(measure_fwhm(self.gray, 96, 96, self.scale)["w_hat_mm"], 0.3)

    def test_no_component(self):
        row = measure_mask(self.mask * 0, 96, 96, self.scale)
        self.assertFalse(row["measurable"])
        self.assertIsNone(row["w_hat_mm"])
        self.assertTrue(row["failure_reason"])

    def test_invalid_scale_or_site(self):
        with self.assertRaises(ValueError):
            compute_scale_and_uncertainty(0, 1)
        with self.assertRaises(ValueError):
            measure_mask(self.mask, -1, 96, self.scale)

    def test_slit(self):
        bg = optics.blur_background(np.full((64, 28), 185.0), 0, 0)
        image = optics.render_degraded_crack_patch(
            bg, 6, 0, 90, 0, 0, 0, 100, np.random.default_rng(0)
        )
        self.assertAlmostEqual(optics.measure_fwhm_subpixel_width(image), 6, delta=0.1)
        self.assertEqual(optics.measure_binary_otsu_width(image), 6)
        self.assertEqual(optics.analytic_blurred_slit_fwhm(5, 0), 5)
        self.assertGreater(optics.analytic_slit_with_pixel_box(1, 1), 1)
