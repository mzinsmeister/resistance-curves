import json
from pathlib import Path
import shutil
import tempfile
import unittest

from PIL import Image

from scripts.illustrations import prepare_illustrations, register_illustrations
from scripts.photo_framing import PHOTO_FRAMES, align_photos


ROOT = Path(__file__).resolve().parents[1]


class IllustrationTests(unittest.TestCase):
    def test_published_sequences_match_recorded_poses(self):
        evidence = ROOT / "site/static/evidence"
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        stage = Path(tmp.name)
        for slug in PHOTO_FRAMES:
            shutil.copytree(evidence / slug, stage / slug)
        align_photos(stage)
        for file in (ROOT / "catalog/machines").glob("*.json"):
            slug = file.stem
            record = json.loads(file.read_text())
            folder = (stage if slug in PHOTO_FRAMES else evidence) / slug
            poses = record["observation"]["poses"]
            with self.subTest(slug=slug):
                self.assertEqual(sorted(folder.glob("pose-*.jpg")),
                                 [folder / f"pose-{i:03}.jpg" for i in range(1, len(poses) + 1)])
                sizes = set()
                for path in folder.glob("pose-*.jpg"):
                    with Image.open(path) as image:
                        sizes.add(image.size)
                self.assertEqual(len(sizes), 1)

    def test_registration_removes_camera_motion_only_in_display_coordinates(self):
        sleds = [
            dict(rail_low=[100, 550], rail_high=[400, 150], grip=[150, 400], plates=[200, 500]),
            dict(rail_low=[150, 375], rail_high=[300, 175], grip=[205, 260], plates=[230, 310]),
        ]
        start, end = register_illustrations(sleds)
        self.assertEqual(start["rail_low"], end["rail_low"])
        self.assertEqual(start["rail_high"], end["rail_high"])
        self.assertEqual(end["grip"], [210, 320])
        self.assertEqual(end["plates"], [260, 420])
        self.assertEqual(sleds[1]["plates"], [230, 310])
        levers = [dict(pivot=[400, 500], grip=[500, 500]),
                  dict(pivot=[435, 520], grip=[435, 420], pull_toward=[450, 440])]
        start, end = register_illustrations(levers)
        self.assertEqual(start["pivot"], end["pivot"])
        self.assertEqual(end["grip"], [400, 400])
        self.assertEqual(end["pull_toward"], [415, 420])

    def test_background_follows_landmarks_before_annotations(self):
        # Include a moving camera, secondary stacks, and a swivel with the
        # photographed hub offset from the mechanically equivalent point.
        for slug in ("hammer-strength-plate-loaded-linear-leg-press",
                     "hammer-strength-iso-lateral-leg-press",
                     "steelflex-clpbc-plate-loaded-biceps-curl"):
            record = json.loads((ROOT / "catalog/machines" / f"{slug}.json").read_text())
            poses = register_illustrations(record["observation"]["poses"])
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
