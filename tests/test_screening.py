import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from crackwidth import Observation, fit_offset, screen
from crackwidth.__main__ import read_observations


class ScreeningTests(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parents[1] / "examples" / "synthetic.csv"
        self.obs, self.folds = read_observations(path)

    def test_equality_and_missing(self):
        rows = screen(self.obs, self.folds)
        first = rows[0]
        self.assertEqual(
            (first["lower_mm"], first["alert"], first["refer"], first["covered"]), (0.30, 0, 1, 1)
        )
        failure = next(r for r in rows if not r["measured"])
        self.assertIsNone(failure["lower_mm"])
        self.assertEqual((failure["covered"], failure["alert"], failure["refer"]), (0, 0, 1))
        self.assertTrue(all(r["alert"] + r["refer"] == 1 for r in rows))
        self.assertEqual(
            [sum(r[k] for r in rows) for k in ["covered", "measured", "alert", "refer"]],
            [11, 12, 5, 8],
        )

    def test_one_maximum_per_crack(self):
        calibration = [
            Observation(1, 1, 0.5, 0.4, 0.53),
            Observation(1, 2, 0.5, 0.4, 0.45),
            Observation(2, 1, 0.5, 0.4, 0.3),
            Observation(3, 1, 0.5, 0.4, None),
        ]
        self.assertEqual(fit_offset(calibration, 0.60), (2, 2, 0.13))
        self.assertEqual(fit_offset(calibration, 0.25), (2, 1, 0))
        self.assertTrue(math.isinf(fit_offset(calibration).offset_mm))

    def test_group_exclusion_and_distance(self):
        def offset(rows):
            return next(r["offset_mm"] for r in screen(rows, self.folds) if r["crack"] == "A")

        self.assertEqual(offset(self.obs), 0.16)
        self.assertEqual(offset(self.obs + [Observation("A", "right", 0.5, 0.2, 90)]), 0.16)
        self.assertEqual(offset(self.obs + [Observation("B", "right", 1, 0.2, 90)]), 0.16)
        self.assertEqual(offset(self.obs + [Observation("B", "third", 0.5, 0.2, 0.65)]), 0.45)
        self.folds["B"] = self.folds["A"]
        self.assertTrue(math.isinf(offset(self.obs)))

    def test_strictly_above(self):
        first = screen(self.obs, self.folds, limit_mm=0.2999)[0]
        self.assertEqual((first["alert"], first["refer"]), (1, 0))

    def test_bad_inputs(self):
        for bad in [float("nan"), -1, math.inf]:
            with self.assertRaises(ValueError):
                screen([self.obs[0]._replace(estimate_mm=bad), *self.obs[1:]], self.folds)
        with self.assertRaises(ValueError):
            screen([*self.obs, self.obs[0]], self.folds)
        with self.assertRaises(ValueError):
            screen(self.obs, self.folds, coverage=1)

    def test_split_crack_rejected(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "split.csv"
            path.write_text(
                "crack,site,distance_m,fold,reference_mm,estimate_mm\nA,1,.5,1,.4,.42\nA,1,1,2,.4,.36\n",
                encoding="utf8",
            )
            with self.assertRaisesRegex(ValueError, "multiple folds"):
                read_observations(path)
