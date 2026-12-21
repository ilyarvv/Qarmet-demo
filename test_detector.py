"""Unit tests for synthetic, analytically constructed detector inputs."""
import unittest

import cv2
import numpy as np

from detector import SteelDetector


class DetectorTests(unittest.TestCase):
    def setUp(self):
        self.detector = SteelDetector()
        rng = np.random.default_rng(97)
        gray = (155 + rng.normal(0, 3, (360, 640))).astype(np.uint8)
        self.frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    def test_clean_including_marks_outside_roi(self):
        cv2.line(self.frame, (10, 36), (430, 36), (0, 0, 0), 4)
        self.assertEqual(self.detector.process(self.frame), {
            "status": "ok", "boxes": [], "roi": [40, 65, 560, 230],
        })

    def test_scratch_geometry(self):
        cv2.line(self.frame, (157, 185), (438, 146), (66, 66, 66), 4)
        result = self.detector.process(self.frame)
        self.assertEqual(result["status"], "suspect")
        self.assertEqual([box["label"] for box in result["boxes"]], ["scratch"])
        box = result["boxes"][0]
        self.assertLessEqual(box["x"], 157)
        self.assertGreaterEqual(box["x"] + box["w"], 438)

    def test_pits_cluster_as_one_box(self):
        for x, y in [(282, 162), (307, 174), (332, 184), (301, 204), (347, 159)]:
            cv2.circle(self.frame, (x, y), 6, (63, 63, 63), -1)
        result = self.detector.process(self.frame)
        self.assertEqual(result["status"], "suspect")
        self.assertEqual([box["label"] for box in result["boxes"]], ["pits"])
        box = result["boxes"][0]
        self.assertLessEqual(box["x"], 282)
        self.assertGreaterEqual(box["x"] + box["w"], 347)

    def test_overexposure_suppresses_defect_marks(self):
        cv2.line(self.frame, (157, 185), (438, 146), (66, 66, 66), 4)
        self.frame[95:240, 450:585] = 254
        result = self.detector.process(self.frame)
        self.assertEqual((result["status"], result["boxes"]), ("glare", []))

    def test_offline_includes_missing_and_simulated_frames(self):
        for frame in (None, np.zeros_like(self.frame)):
            result = self.detector.process(frame)
            self.assertEqual((result["status"], result["boxes"]), ("offline", []))


if __name__ == "__main__":
    unittest.main()
