import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from crackwidth.replay import replay
from examples.synthetic_bundle import generate


class ReplayTests(unittest.TestCase):
    def test_complete_replay(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            generate(root)
            path = root / "results"
            self.assertEqual(replay(root, path), 22)
            self.assertEqual(len(list(path.glob("*.csv"))), 22)
            with (path / "all_decisions.csv").open(encoding="utf8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 9 * 225)
            with (path / "ensemble_actions.csv").open(encoding="utf8") as f:
                self.assertTrue(
                    all(int(r["new_alerts"]) == int(r["returned"]) == 0 for r in csv.DictReader(f))
                )
            with self.assertRaises(FileExistsError):
                replay(root, path)

    def test_tampered_input(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            generate(root)
            (root / "data" / "manual.csv").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "checksum"):
                replay(root, root / "results")
            self.assertFalse((root / "results").exists())
