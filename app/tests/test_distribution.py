"""Check the two model sources and the packaged research version separately."""
import hashlib
import json
import unittest
from unittest.mock import patch
from io import StringIO

import demo
from predict import FIELDS, MODEL_FILE, ROOT, predict, read_models


class DistributionTests(unittest.TestCase):
    def test_release_hashes(self):
        checks = (ROOT / "windows" / "SHA256SUMS.txt").read_text(encoding="utf8").splitlines()
        self.assertEqual(len(checks), 2)
        for line in checks:
            digest, file = line.split()
            self.assertEqual(hashlib.sha256((ROOT / file).read_bytes()).hexdigest(), digest)

    def test_demo_is_separate(self):
        dummy = read_models(ROOT / "examples" / "demo_models.json")
        self.assertEqual(dummy["purpose"], "synthetic-demo")
        self.assertNotEqual(dummy["models"], read_models()["models"])
        row = dict(zip(FIELDS, [40, "F", "No", "Good", 0, 0]))
        out, _ = predict(row, dummy)
        self.assertAlmostEqual(out["Halitosis"], 0.26894142137)
        self.assertEqual(out["VSCs_ppb"], 53)
        stream = StringIO()
        with patch("sys.stdout", stream):
            demo.run()
        self.assertIn("Synthetic", stream.getvalue())
        self.assertIn("0.7311", stream.getvalue())

    def test_export_shape(self):
        data = json.loads(MODEL_FILE.read_bytes())
        for bounds in data["ranges"].values():
            self.assertEqual(len(bounds), 2)
            self.assertTrue(all(isinstance(v, (float, int)) for v in bounds))
        for spec in data["models"].values():
            self.assertEqual(len(spec["weights"]), 8)
            self.assertEqual(len(spec["mean"]), 2)
            self.assertEqual(len(spec["scale"]), 2)


if __name__ == "__main__":
    unittest.main()
