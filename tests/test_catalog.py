import json
from pathlib import Path
import unittest

from resistance_curves.catalog import check_pairs, machine_view

ROOT = Path(__file__).resolve().parents[1]


class CatalogTests(unittest.TestCase):
    def test_search_notes_combine_evidence_and_exclude_urls(self):
        from scripts.build_site import search_notes

        self.assertEqual(search_notes({
            "source": "Hinged yoke, https://example.com/counterweight",
            "model_evidence": "Two plates on a shared yoke.",
        }), "hinged plates shared yoke")

    def test_video_links_follow_the_pose_source(self):
        from scripts.build_site import pose_source

        url = "https://www.youtube.com/watch?v=buNrUoBzJH0"
        for source in (url + " @ 3.403 s", url + "&t=3.403s", "buNrUoBzJH0 @ 3.403 s"):
            self.assertEqual(pose_source(source), {"video": url + "&t=3s", "time": "3.403"})
        self.assertEqual(pose_source(url + " (frame 42)"), {"video": url})
        self.assertEqual(pose_source("illustrated side view at 42 s"), {})

    def test_unspecified_rating_is_visible_but_excluded_from_calculations(self):
        path = ROOT / "catalog/machines/hammer-strength-plate-loaded-abdominal-oblique-crunch.json"
        data = json.loads(path.read_text())
        site = machine_view(data)
        self.assertEqual(site["base_rating"]["user_weight_fraction"], .1)
        self.assertNotIn("base_resistance", site)
        self.assertAlmostEqual(site["grip_radius_m"], .591, delta=.001)
        data["base_resistance"]["reference_only"] = False
        with self.assertRaisesRegex(ValueError, "user weight fraction"):
            machine_view(data)

    def test_selectable_stations_preserve_the_reference_and_add_moments(self):
        examples = ["iso-lateral-leg-press", "ground-base-multi-squat",
                    "plate-loaded-belt-squat", "plate-loaded-reverse-v-squat",
                    "plate-loaded-reverse-v-squat-traditional"]
        for slug in (["hammer-strength-" + s for s in examples]
                     + ["gymleco-044-v-squat", "gymleco-044-hack-squat"]):
            with self.subTest(machine=slug):
                path = ROOT / "catalog/machines" / (slug + ".json")
                raw = json.loads(path.read_text())
                site = machine_view(raw)
                options = site["loading_options"]
                self.assertEqual(options[0]["points"], site["points"])
                self.assertEqual(options[0]["resistance_curve"], raw["resistance_curve"])
                by_share = {o["secondary_fraction"]: o["points"] for o in options}
                self.assertEqual(len(by_share), len(options))
                for share, points in by_share.items():
                    for (t, value), (t1, low), (t2, high) in zip(
                        points, by_share[0], by_share[1], strict=True
                    ):
                        self.assertEqual(t, t1)
                        self.assertEqual(t, t2)
                        self.assertAlmostEqual(value, low * (1 - share) + high * share)
                if slug == "hammer-strength-iso-lateral-leg-press":
                    self.assertAlmostEqual(by_share[0][-1][1] / raw["plate_kg"], .885, delta=.001)
                    self.assertAlmostEqual(by_share[1][-1][1] / raw["plate_kg"], 1.156, delta=.001)
                for names in (["Front"], ["Rear", "rear"], [None, "Upper"]):
                    with self.assertRaisesRegex(ValueError, "loading_stations"):
                        machine_view(dict(raw, loading_stations=names))

    def test_load_basis_defaults_only_for_legacy_records(self):
        data = json.loads((ROOT / "catalog/machines/single-arm-lever-curl.json").read_text())
        self.assertEqual(machine_view(data)["plate_basis"], "per_side")
        del data["plate_basis"]
        self.assertEqual(machine_view(data)["plate_basis"], "total")
        with self.assertRaisesRegex(ValueError, "plate_basis"):
            machine_view(dict(data, plate_basis="pair"))

    def test_squat_lunge_reprojects_into_both_camera_views(self):
        import numpy as np

        record = json.loads((ROOT / "catalog/machines/matrix-magnum-squat-lunge.json").read_text())
        observation = record["observation"]
        model = observation["model_source"]
        calibration = model["calibration"]
        self.assertEqual(len(calibration["views"]), 2)
        # A perfect circle in the reconstructed rendering says nothing about
        # whether the model agrees with the filmed hand and outboard plates.
        for camera in calibration["views"]:
            projection = np.array(camera["projection"])

            def check_mark(point, mark):
                u, v, w = projection @ np.append(point, 1)
                self.assertGreater(w, 0)
                self.assertLess(np.linalg.norm(np.array([u, v]) / w - mark), 2.5)

            for name, mark in camera["fixed"].items():
                side, feature = name.split("_", 1)
                point = np.array(calibration["fixed_world_m"][feature])
                if side == "far":
                    point[2] *= -1
                check_mark(point, mark)
            world = camera.get("world_m", model["world_m"])
            for pose, marks in zip(world, camera["marks"], strict=True):
                for key in ("pivot", "plates", "grip"):
                    check_mark(pose[key], marks[key])

        # Side view from inside the arm with world Y up.
        for pose, side in zip(model["world_m"], observation["poses"], strict=True):
            for name, point in pose.items():
                delta = np.subtract(point, model["center_m"])
                np.testing.assert_allclose(500 - model["px_per_m"] * delta[:2], side[name])

    def test_calibrated_tangent_and_angles(self):
        data = json.loads((ROOT / "catalog/machines/single-arm-lever-curl.json").read_text())
        v = machine_view(data)
        for (travel, angle, arm), expected in zip(v["geometry"], [20, 55, 90, 125]):
            self.assertAlmostEqual(angle, expected, places=2)
            self.assertAlmostEqual(arm, .30, places=4)
        del data["observation"]["poses"][0]["scale_source"]
        with self.assertRaisesRegex(ValueError, "scale_source"):
            machine_view(data)

    def test_all_catalog_machines_have_smooth_curves_and_no_social_refs(self):
        machines = sorted((ROOT / "catalog/machines").glob("*.json"))
        self.assertGreaterEqual(len(machines), 10)
        for path in machines:
            raw_text = path.read_text()
            self.assertNotIn("instagram", raw_text.lower(), f"Found instagram reference in {path.name}")
            self.assertNotIn("juandsamudio", raw_text.lower(), f"Found personal handle in {path.name}")
            record = json.loads(raw_text)
            view = machine_view(record)
            self.assertIn(record["plate_basis"], ("per_side", "total"), path.name)
            self.assertEqual(view["plate_basis"], record["plate_basis"])
            curve = view["resistance_curve"]
            self.assertIn(curve["type"], ("polynomial", "pchip"), f"{path.name} should have a smooth curve")

    def test_video_work_is_invariant_to_camera_translation(self):
        from resistance_curves.work_check import motion_work_check

        poses = [
            dict(anchor=[50, 60], plates=[10, 80], hand=[100, 30], handle_cap=[100, 30]),
            dict(anchor=[55, 70], plates=[15, 70], hand=[105, 15], handle_cap=[105, 10]),
        ]
        result = motion_work_check(poses)
        self.assertAlmostEqual(result["hand_kgf_per_kg"], 20/25)
        self.assertAlmostEqual(result["handle_cap_kgf_per_kg"], 20/30)

    def test_motion_intervals_preserve_total_work(self):
        from resistance_curves.curves import evaluate_curve

        record = {
            "name": "Interval work check test",
            "manufacturer": "Test",
            "movement": "elbow-flexion",
            "kind": "Video interval estimates",
            "plate_kg": 20.0,
            "source": "Unit test fixture for motion_intervals conservation of work.",
            "motion_observation": {
                "url": "https://example.invalid/demo",
                "uncertainty": "Fixture only.",
                "poses": [
                    {"anchor": [0, 0], "plates": [0, 100], "near_hand": [0, 0], "far_hand": [0, 0]},
                    {"anchor": [0, 0], "plates": [0, 80], "near_hand": [30, 0], "far_hand": [30, 0]},
                    {"anchor": [0, 0], "plates": [0, 40], "near_hand": [80, 0], "far_hand": [80, 0]},
                ],
            },
        }
        data = machine_view(record)
        curve = data["resistance_curve"]
        self.assertEqual(curve["type"], "interval_mean")
        mean = sum((b-a) * evaluate_curve(curve, (a+b)/2)
                   for a, b in zip(curve["knots"], curve["knots"][1:]))
        self.assertAlmostEqual(mean, 60/80)
        self.assertAlmostEqual(mean, data["motion_evidence"]["mean_kgf_per_kg"])
        record["motion_observation"]["poses"].reverse()
        with self.assertRaisesRegex(ValueError, "ascending"):
            machine_view(record)

    def test_catalog_starting_resistance_and_empirical_strength(self):
        record = json.loads((ROOT / "catalog/machines/hammer-strength-preacher-curl.json").read_text())
        self.assertEqual(machine_view(record)["base_resistance"]["starting_kgf"], 1.8)
        record["base_resistance"]["starting_kgf"] = -1
        with self.assertRaisesRegex(ValueError, "Base resistance"):
            machine_view(record)
        for sp in sorted((ROOT / "catalog/strength").glob("*.json")):
            s = json.loads(sp.read_text())
            self.assertNotIn("synthetic", s["source"].lower(), f"Synthetic strength profile {sp.name}")
            check_pairs(s["points"], 1e-6, 180)

    def test_belt_cam_kinematic_consistency_and_ui_strength_default(self):
        import math
        from resistance_curves.mechanics import estimate

        # Strength comparison must default to normalized shape comparison (% of peak) to avoid arbitrary Nm mismatch
        page_tpl = (ROOT / "site/layouts/page.html").read_text()
        self.assertIn('id="normalize-strength" type="checkbox" checked', page_tpl)

        # Every catalog belt_cam must agree with kinematic rotation ratio d(theta_load)/d(theta_cam)
        for path in sorted((ROOT / "catalog/machines").glob("*.json")):
            record = json.loads(path.read_text())
            obs = record.get("observation")
            if not obs or obs.get("mechanism") != "belt_cam":
                continue
            prof = estimate(obs, record["plate_kg"])
            poses = obs["poses"]
            th_load = [math.atan2(p["plates"][1] - p["pivot"][1], p["plates"][0] - p["pivot"][0]) for p in poses]
            th_cam = [math.atan2(p["grip"][1] - p["cam_pivot"][1], p["grip"][0] - p["cam_pivot"][0]) for p in poses]
            d_load = sum(abs(math.remainder(b - a, 2 * math.pi)) for a, b in zip(th_load, th_load[1:]))
            d_cam = sum(abs(math.remainder(b - a, 2 * math.pi)) for a, b in zip(th_cam, th_cam[1:]))
            kin_ratio = d_load / d_cam
            stat_ratio = sum(abs(m["cam_belt_arm_px"] / m["load_belt_arm_px"]) for m in prof["poses"]) / len(prof["poses"])
            self.assertLess(abs(kin_ratio - stat_ratio) / stat_ratio, 0.20,
                            f"{path.name}: kinematic ratio {kin_ratio:.3f} disagrees with static {stat_ratio:.3f}")

    def test_seated_biceps_belt_motion_and_hand_work(self):
        from itertools import pairwise
        import math
        import numpy as np
        from resistance_curves.mechanics import estimate
        from resistance_curves.work_check import motion_work_check, registered_paths

        record = json.loads((ROOT / "catalog/machines/hammer-strength-preacher-curl.json").read_text())
        obs = record["observation"]
        rows = estimate(obs)["poses"]
        paths = registered_paths([{**p, "anchor": p["pivot"]} for p in obs["poses"]],
                                 ("plates", "grip", "pull_toward"))

        # A wrong belt tangent can cancel out over the whole stroke.
        ratios = [r["cam_belt_arm_px"] / r["load_belt_arm_px"] for r in rows]
        for (start, end), (a, b) in zip(pairwise(rows), pairwise(ratios)):
            load = math.remainder(end["load_angle_deg"] - start["load_angle_deg"], 360)
            cam = math.remainder(end["grip_angle_deg"] - start["grip_angle_deg"], 360)
            predicted = (a + b) / 2
            self.assertAlmostEqual(load / cam, predicted, delta=0.05 * abs(predicted))

        # Project the two-force link onto each measured hand displacement.
        hands = np.array(paths["pull_toward"])
        pull = hands - paths["grip"]
        directions = pull / np.linalg.norm(pull, axis=1, keepdims=True)
        forces = directions * np.array([r["force_ratio"] for r in rows])[:, None]
        steps = np.diff(hands, axis=0)
        work = np.sum(steps * (forces[:-1] + forces[1:]) / 2)
        rise = paths["plates"][0][1] - paths["plates"][-1][1]
        self.assertAlmostEqual(work, rise, delta=0.05 * rise)
        distance = np.linalg.norm(steps, axis=1).sum()
        tracked = motion_work_check(record["motion_check"]["poses"])
        self.assertAlmostEqual(rise / distance, tracked["hand_kgf_per_kg"], delta=0.03)

    def test_rotary_photo_sequences_lift_the_load(self):
        from itertools import pairwise

        for path in sorted((ROOT / "catalog/machines").glob("*.json")):
            obs = json.loads(path.read_text()).get("observation", {})
            if obs.get("mechanism") not in ("lever", "belt_cam"):
                continue
            heights = []
            for pose in obs["poses"]:
                # Register the combined center of mass to the axle to remove camera pan.
                y = pose["plates"][1]
                if "secondary_plates" in pose:
                    y += obs["secondary_plate_fraction"] * (pose["secondary_plates"][1] - y)
                heights.append(pose["pivot"][1] - y)
            for index, (a, b) in enumerate(pairwise(heights), 1):
                with self.subTest(machine=path.stem, start=index):
                    self.assertGreater(b, a)

    def test_all_catalog_levers_have_consistent_individual_radii(self):
        import math

        for path in sorted((ROOT / "catalog/machines").glob("*.json")):
            record = json.loads(path.read_text())
            obs = record.get("observation")
            if not obs or obs.get("mechanism") != "lever":
                continue
            poses = obs.get("poses") or []
            if len(poses) < 2:
                continue
            rg = [math.dist(p["pivot"], p["grip"]) for p in poses]
            rp = [math.dist(p["pivot"], p["plates"]) for p in poses]
            self.assertLessEqual(max(rg) / min(rg), 1.18, f"{path.name}: grip radius varies too much (wrong pivot?)")
            self.assertLessEqual(max(rp) / min(rp), 1.18, f"{path.name}: plate radius varies too much (wrong pivot?)")

    def test_example_models_are_explicitly_labeled(self):
        import sys
        sys.path.insert(0, str(ROOT / "scripts"))
        from build_site import is_example_record

        self.assertFalse(is_example_record({
            "manufacturer": "Precor", "kind": "3D reconstruction",
            "source": "Use 10 kg as an example load.",
        }))
        self.assertTrue(is_example_record({"kind": "Synthetic model"}))
        self.assertTrue(is_example_record({"manufacturer": "Geometry example"}))
        self.assertTrue(is_example_record({"source": "Unbranded layout model."}))

        examples = []
        for path in sorted((ROOT / "catalog/machines").glob("*.json")):
            record = json.loads(path.read_text())
            detected = is_example_record(record)
            if detected:
                self.assertTrue(
                    record.get("example") is True,
                    f"{path.name} looks like a synthetic/unbranded example model and must set \"example\": true",
                )
                examples.append(path.stem)
        self.assertIn("innerscene-inclined-leg-press", examples)
        self.assertIn("single-arm-lever-curl", examples)
