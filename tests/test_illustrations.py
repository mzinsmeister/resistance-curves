import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from scripts.illustrations import ILLUSTRATED, prepare_illustrations


ROOT = Path(__file__).resolve().parents[1]


class IllustrationTests(unittest.TestCase):
    def test_published_sequences_match_recorded_poses(self):
        for slug in ILLUSTRATED:
            record = json.loads((ROOT / "catalog/machines" / f"{slug}.json").read_text())
            folder = ROOT / "site/static/evidence" / slug
            poses = record["observation"]["poses"]
            with self.subTest(slug=slug):
                self.assertEqual(sorted(folder.glob("pose-*.jpg")),
                                 [folder / f"pose-{i:03}.jpg" for i in range(1, len(poses) + 1)])
                sizes = set()
                for path in folder.glob("pose-*.jpg"):
                    with Image.open(path) as image:
                        sizes.add(image.size)
                self.assertEqual(len(sizes), 1)

    def test_background_follows_landmarks_before_annotations(self):
        # Include a moving camera, secondary stacks, and a swivel with the
        # photographed hub offset from the mechanically equivalent point.
        for slug in ("hammer-strength-plate-loaded-linear-leg-press",
                     "hammer-strength-iso-lateral-leg-press",
                     "steelflex-clpbc-plate-loaded-biceps-curl"):
            record = json.loads((ROOT / "catalog/machines" / f"{slug}.json").read_text())
            poses = record["observation"]["poses"]
            with tempfile.TemporaryDirectory() as tmp:
                views, (left, right, top, bottom) = prepare_illustrations(slug, poses, Path(tmp))
                for pose, view in zip(poses, views, strict=True):
                    with Image.open(view) as image:
                        for key in ("rail_low", "rail_high", "pivot", "grip", "pull_toward",
                                    "observed_plate_center", "plates", "secondary_plates"):
                            if key not in pose or (key == "plates" and "observed_plate_center" in pose):
                                continue
                            with self.subTest(slug=slug, view=view.name, key=key):
                                x, y = pose[key]
                                self.assertTrue(left < x < right and top < y < bottom)
                                self.assertNotEqual(image.getpixel((round(x), round(y))), (255, 255, 255))
