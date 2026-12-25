import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from resistance_curves.photometric import refine_pivot_photometric


def _render_synthetic_lever(pivot, angle_deg, shift=(0.0, 0.0)):
    """Render a synthetic 1000x1000 scene with static background + rigid lever rotating around pivot."""
    im = Image.new("L", (1000, 1000), 40)
    d = ImageDraw.Draw(im)
    sx, sy = shift
    # Static textured background grid shifted only by camera pan
    for x in range(80, 960, 110):
        d.rectangle([x + sx, 60 + sy, x + 22 + sx, 940 + sy], fill=68)
    for y in range(100, 920, 140):
        d.rectangle([60 + sx, y + sy, 940 + sx, y + 18 + sy], fill=58)

    # Rigid lever arm + textured weight plate rotating around (pivot + shift)
    px, py = pivot[0] + sx, pivot[1] + sy
    th = math.radians(angle_deg)
    c, s = math.cos(th), math.sin(th)

    def rot(dx, dy):
        return (px + c * dx - s * dy, py + s * dx + c * dy)

    # Two rigid arm segments (plate arm and grip arm) with thick bars + cross-studs
    arm_pts = [rot(-20, -14), rot(250, -14), rot(250, 14), rot(-20, 14)]
    d.polygon(arm_pts, fill=215)
    grip_pts = [rot(-14, -14), rot(-220, 160), rot(-202, 182), rot(10, 10)]
    d.polygon(grip_pts, fill=195)
    # Non-circular spokes on the plate so rotation is photometrically unambiguous
    pl = rot(230, 0)
    d.ellipse([pl[0] - 68, pl[1] - 68, pl[0] + 68, pl[1] + 68], fill=25, outline=235, width=6)
    for sp in (0, 60, 120):
        a = th + math.radians(sp)
        d.line(
            [pl[0] - 58 * math.cos(a), pl[1] - 58 * math.sin(a),
             pl[0] + 58 * math.cos(a), pl[1] + 58 * math.sin(a)],
            fill=220,
            width=8,
        )
    gr = rot(-210, 170)
    return im, [round(pl[0], 1), round(pl[1], 1)], [round(gr[0], 1), round(gr[1], 1)]


class PhotometricPivotTest(unittest.TestCase):
    def test_inconsistent_radius_prompts_independent_load_fit(self):
        from unittest.mock import patch

        rejected = {"pivot": [610, 540], "radius_ratio_after": 1.33,
                    "radii_consistent": False, "reliable": False}
        load = {"pivot": [538, 498], "radius_ratio_after": 1.03,
                "radii_consistent": True, "reliable": True}
        with patch("resistance_curves.photometric._fit_rotation",
                   side_effect=[rejected, load]) as fit:
            result = refine_pivot_photometric({"mechanism": "lever"}, [])
        self.assertEqual([c.kwargs["use_grip"] for c in fit.call_args_list], [True, False])
        self.assertEqual(result["pivot"], load["pivot"])
        self.assertEqual(result["rejected_pivot"], rejected["pivot"])

    def test_good_image_fit_cannot_override_impossible_measured_radii(self):
        pivot = (500, 480)
        with tempfile.TemporaryDirectory() as tmp:
            views, poses = [], []
            for idx, angle in enumerate([0, -18, -36]):
                im, plates, grip = _render_synthetic_lever(pivot, angle)
                path = Path(tmp) / f"pose-{idx}.png"
                im.save(path)
                views.append(path)
                if idx == 2:
                    grip = [(x + p) / 2 for x, p in zip(grip, pivot)]
                poses.append(dict(pivot=pivot, plates=plates, grip=grip))
            result = refine_pivot_photometric(dict(mechanism="lever", poses=poses), views,
                                              stabilize_camera=False, search_radius=30)
            self.assertLess(math.dist(result["pivot"], pivot), 2)
            self.assertFalse(result["radii_consistent"])
            self.assertFalse(result["reliable"])

    def test_cam_handle_position_does_not_change_load_axis_fit(self):
        pivot = (500, 480)
        with tempfile.TemporaryDirectory() as tmp:
            views, poses = [], []
            for idx, angle in enumerate([0, -18, -36]):
                im, plates, grip = _render_synthetic_lever(pivot, angle)
                path = Path(tmp) / f"pose-{idx}.png"
                im.save(path)
                views.append(path)
                poses.append(dict(pivot=pivot, plates=plates, grip=grip, cam_pivot=[350, 350]))

            obs = {"mechanism": "belt_cam", "poses": poses}
            first = refine_pivot_photometric(obs, views, search_radius=30, stabilize_camera=False)
            for pose, grip in zip(poses, [[200, 350], [260, 230], [350, 200]]):
                pose["grip"] = grip
            second = refine_pivot_photometric(obs, views, search_radius=30, stabilize_camera=False)
            self.assertLess(math.dist(first["pivot"], pivot), 2)
            self.assertEqual(first["samples"], second["samples"])
            self.assertEqual(first["pivot"], second["pivot"])

    def test_recovers_true_pivot_on_stable_camera(self):
        true_pivot = (500.0, 480.0)
        angles = [0.0, -18.0, -36.0]
        with tempfile.TemporaryDirectory() as tmp:
            views = []
            poses = []
            for idx, ang in enumerate(angles):
                im, pl, gr = _render_synthetic_lever(true_pivot, ang)
                path = Path(tmp) / f"pose-{idx + 1:03d}.png"
                im.save(path)
                views.append(path)
                # Deliberately perturb the initial pivot by (+24, -18) px
                poses.append({"pivot": [524.0, 462.0], "plates": pl, "grip": gr})

            obs = {"mechanism": "lever", "poses": poses}
            res = refine_pivot_photometric(obs, views, search_radius=45)
            err = math.hypot(res["pivot"][0] - true_pivot[0], res["pivot"][1] - true_pivot[1])
            self.assertTrue(res["camera_stable"])
            self.assertTrue(res["reliable"])
            self.assertLess(err, 2.0)
            self.assertGreater(res["improvement_pct"], 20.0)

    def test_flags_unstable_panning_camera(self):
        true_pivot = (500.0, 480.0)
        angles = [0.0, -25.0]
        shifts = [(0.0, 0.0), (18.0, -12.0)]
        with tempfile.TemporaryDirectory() as tmp:
            views = []
            poses = []
            for idx, (ang, sh) in enumerate(zip(angles, shifts)):
                im, pl, gr = _render_synthetic_lever(true_pivot, ang, shift=sh)
                path = Path(tmp) / f"pose-{idx + 1:03d}.png"
                im.save(path)
                views.append(path)
                poses.append({"pivot": [true_pivot[0] + sh[0], true_pivot[1] + sh[1]], "plates": pl, "grip": gr})

            obs = {"mechanism": "lever", "poses": poses}
            res = refine_pivot_photometric(obs, views, search_radius=40)
            self.assertFalse(res["camera_stable"])
            self.assertFalse(res["reliable"])
            self.assertGreater(res["max_camera_shift_px"], 10.0)

    def test_flags_small_sweep_as_unreliable(self):
        true_pivot = (500.0, 480.0)
        angles = [0.0, -7.0]
        with tempfile.TemporaryDirectory() as tmp:
            views = []
            poses = []
            for idx, ang in enumerate(angles):
                im, pl, gr = _render_synthetic_lever(true_pivot, ang)
                path = Path(tmp) / f"pose-{idx + 1:03d}.png"
                im.save(path)
                views.append(path)
                poses.append({"pivot": [500.0, 480.0], "plates": pl, "grip": gr})

            obs = {"mechanism": "lever", "poses": poses}
            res = refine_pivot_photometric(obs, views, search_radius=30)
            self.assertTrue(res["camera_stable"])
            self.assertFalse(res["reliable"])
            self.assertLess(res["sweep_deg"], 14.0)


if __name__ == "__main__":
    unittest.main()
