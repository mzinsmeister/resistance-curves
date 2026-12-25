import json
import math
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from resistance_curves import estimate, moment_arm, tangential_force
from resistance_curves.__main__ import run_estimate
from resistance_curves.vision import prepare

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/belt-cam.json"


class MechanicsTests(unittest.TestCase):
    def test_two_rigid_stations_follow_arcs_even_with_only_two_photos(self):
        # A quarter turn lifts both hubs. With a linear interpolation the
        # higher force between these endpoints would disappear.
        poses = [
            dict(pivot=[400, 400], grip=[600, 400], plates=[500, 400], secondary_plates=[400, 600]),
            dict(pivot=[400, 400], grip=[400, 200], plates=[400, 300], secondary_plates=[600, 400]),
        ]
        result = estimate(dict(mechanism="lever", poses=poses, secondary_plate_fraction=1/3), 3)
        self.assertEqual(len(result["samples"]), 101)
        self.assertAlmostEqual(result["poses"][0]["secondary_plate_fraction"], 1/3)
        for i in (0, 50, 100):
            expected = math.sqrt(2) if i == 50 else 1
            self.assertAlmostEqual(result["samples"][i]["force_kgf"], expected)

    def test_inclined_axle_projects_gravity_for_both_lever_solutions(self):
        poses = [
            dict(pivot=[400, 400], plates=[500, 400], grip=[600, 400]),
            dict(pivot=[400, 400], plates=[480, 340], grip=[560, 280]),
        ]
        spec = dict(degrees=60, source="Surveyed axle in the reconstructed view")
        for handle in (False, True):
            if handle:
                for pose in poses:
                    x, y = pose["grip"]
                    pose["pull_toward"] = [x, y - 100]
            obs = dict(mechanism="lever", poses=poses)
            level = estimate(obs, 20)
            tilted = estimate(dict(obs, axle_inclination=spec), 20)
            for a, b in zip(level["samples"], tilted["samples"], strict=True):
                self.assertEqual(a["travel_pct"], b["travel_pct"])
                self.assertAlmostEqual(a["force_kgf"] / 2, b["force_kgf"])
            for a, b in zip(level["poses"], tilted["poses"], strict=True):
                self.assertEqual(b["axle_inclination_deg"], 60)
                self.assertAlmostEqual(a["contact_force_N"] / 2, b["contact_force_N"])
        for bad in (dict(degrees=5), dict(spec, degrees=-1), dict(spec, degrees=90), None):
            with self.assertRaisesRegex(ValueError, "axle inclination"):
                estimate(dict(obs, axle_inclination=bad))
        with self.assertRaisesRegex(ValueError, "axle inclination"):
            estimate(dict(json.loads(EXAMPLE.read_text()), axle_inclination=spec))

    def test_cam_stage_from_worked_example_in_metric(self):
        # Metric equivalents of the slide's tension and perpendicular arms.
        self.assertAlmostEqual(tangential_force(533.7865938, 0.1016, 0.254), 213.51463752)

    def test_belt_uses_perpendicular_distance(self):
        self.assertAlmostEqual(moment_arm((0, 0), (0, 10), (10, 20)), -10 / math.sqrt(2))
        profile = estimate(json.loads(EXAMPLE.read_text()), 20)
        self.assertAlmostEqual(profile["poses"][0]["tension_per_plate_weight"], 240 / 150)
        self.assertAlmostEqual(profile["samples"][0]["force_kgf"], 20 * 240 / 150 * 60 / 150)
        self.assertEqual(len(profile["samples"]), 2)

    def test_slack_belt(self):
        example = json.loads(EXAMPLE.read_text())
        example["poses"][0]["plates"][0] = 700
        with self.assertRaisesRegex(ValueError, "push"):
            estimate(example)

    def test_rigid_arm_has_interior_peak_and_zero_at_vertical(self):
        pose = lambda point: {"pivot": [500, 500], "plates": point, "grip": point}
        data = {"mechanism": "lever", "poses": [pose([570.71, 570.71]), pose([500, 400])]}
        profile = estimate(data)
        self.assertAlmostEqual(profile["samples"][100]["newtons_per_kg"], 0)
        self.assertGreater(profile["samples"][33]["newtons_per_kg"], 9.80)

    def test_sled_constant(self):
        pose = {"rail_low": [100, 500], "rail_high": [400, 100]}
        profile = estimate({"mechanism": "sled", "poses": [pose, pose]}, 15)
        self.assertEqual([p["force_kgf"] for p in profile["samples"]], [12, 12])

    def test_swivelling_pad_mount_only(self):
        poses = [dict(pivot=[500, 500], plates=[600, 500], grip=[300, 500]),
                 dict(pivot=[500, 500], plates=[580, 440], grip=[340, 620])]
        record = dict(mechanism="lever", poses=poses, mount_only=True)
        first, last = estimate(record, 20)["poses"]
        self.assertTrue(first["mount_only"])
        self.assertNotIn("contact_force_kgf", first)
        self.assertEqual(first["mount_force_kgf"], 10)
        self.assertEqual(last["mount_force_kgf"], 8)
        for bad in (dict(record, mount_only="no"),
                    dict(record, poses=[dict(p, joint=[100, 100]) for p in poses]),
                    dict(record, poses=[dict(p, pull_toward=[100, 100]) for p in poses])):
            with self.assertRaisesRegex(ValueError, "mount_only"):
                estimate(bad)

    def test_sled_documented_incline_keeps_projected_measurement(self):
        pose = dict(rail_low=[100, 500], rail_high=[400, 100])
        data = dict(mechanism="sled", poses=[pose, pose],
                    rail_inclination=dict(degrees=45, source="Inclinometer on guide"))
        profile = estimate(data, 20)
        for m in profile["poses"]:
            self.assertAlmostEqual(m["projected_rail_inclination_deg"], 53.1301, places=4)
            self.assertEqual(m["rail_inclination_deg"], 45)
            self.assertAlmostEqual(m["contact_force_kgf"], 20 / math.sqrt(2))
        for spec in (None, {}, dict(degrees=45, source=" "), dict(degrees=True, source="test"),
                     dict(degrees=100, source="test"), dict(degrees=math.nan, source="test")):
            with self.subTest(spec=spec), self.assertRaisesRegex(ValueError, "inclination"):
                estimate(dict(data, rail_inclination=spec))
        with self.assertRaisesRegex(ValueError, "straight sled"):
            estimate(dict(json.loads(EXAMPLE.read_text()), rail_inclination=data["rail_inclination"]))

    def test_sled_traces_hub_and_contact_relative_to_rail(self):
        poses = [dict(rail_low=[100 + dx, 500], rail_high=[400 + dx, 100],
                      grip=[150 + dx + 30*i, 300 - 40*i], plates=[250 + dx + 30*i, 400 - 40*i])
                 for i, dx in enumerate([0, -50, 30])]
        profile = estimate(dict(mechanism="sled", poses=poses))
        for m, pct in zip(profile["poses"], [0, 50, 100]):
            self.assertAlmostEqual(m["travel_pct"], pct)
        for key in ("plates", "grip"):
            bad = [poses[0], dict(poses[1]), poses[2]]
            bad[1][key] = [100, 500]
            with self.assertRaisesRegex(ValueError, "lifting order"):
                estimate(dict(mechanism="sled", poses=bad))
            del bad[1][key]
            with self.assertRaisesRegex(ValueError, key):
                estimate(dict(mechanism="sled", poses=bad))

    def test_two_sled_stations_follow_the_contact_after_zoom_and_pan(self):
        poses = [
            dict(rail_low=[100, 550], rail_high=[400, 150], grip=[150, 400],
                 plates=[200, 500], secondary_plates=[300, 450]),
            # Move by (60, -80) along the guide, then halve scale and pan.
            dict(rail_low=[150, 375], rail_high=[300, 175], grip=[205, 260],
                 plates=[230, 310], secondary_plates=[280, 285]),
        ]
        data = dict(mechanism="sled", poses=poses)
        self.assertAlmostEqual(estimate(data, 20)["samples"][-1]["force_kgf"], 16)
        for key, bad, error in [
            ("secondary_plates", [265, 305], "travel together"),
            ("plates", [250, 325], "parallel"),
            ("grip", [175, 300], "lifting order"),
        ]:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, error):
                estimate(dict(data, poses=[poses[0], {**poses[1], key: bad}]))
        del poses[0]["secondary_plates"]
        with self.assertRaisesRegex(ValueError, "secondary_plates"):
            estimate(data)

    def test_separate_lever_stop_does_not_invent_anatomy(self):
        obs = dict(mechanism="lever", poses=[
            dict(pivot=[400, 400], grip=[500, 500], plates=[500, 500], unoccupied=True),
            dict(pivot=[400, 400], grip=[541, 400], plates=[541, 400]),
            dict(pivot=[400, 400], grip=[500, 300], plates=[500, 300]),
        ])
        for p in obs["poses"][1:]:
            p.update(joint=[400, 400], proximal=[300, 400], distal=p["grip"],
                     scale_start=[0, 0], scale_end=[100, 0], scale_m=0.2, scale_source="Test scale")
        start, middle, finish = estimate(obs)["poses"]
        self.assertNotIn("angle_deg", start)
        self.assertGreater(start["force_ratio"], 0)
        self.assertAlmostEqual(middle["travel_pct"], 50)
        self.assertAlmostEqual(finish["angle_deg"], 45)
        with self.assertRaisesRegex(ValueError, "two occupied"):
            estimate(dict(obs, poses=obs["poses"][:2]))
        stop = obs["poses"][0]
        with self.assertRaisesRegex(ValueError, "setup_only"):
            estimate(dict(obs, poses=[dict(stop, setup_only=True), *obs["poses"][1:]]))
        stop["setup_only"] = stop.pop("unoccupied")
        self.assertEqual(estimate(obs)["poses"], [start, middle, finish])
        stop["unoccupied"] = stop.pop("setup_only")
        for p in obs["poses"][:2]:
            with self.subTest(pose=p), self.assertRaisesRegex(ValueError, "unoccupied"):
                estimate(dict(obs, poses=[obs["poses"][0], dict(p, unoccupied=True), obs["poses"][2]]))
        obs["poses"][0]["joint"] = [400, 400]
        with self.assertRaisesRegex(ValueError, "unoccupied"):
            estimate(obs)

    def test_lever_pickup_can_span_several_views_before_the_exercise(self):
        poses = [
            dict(pivot=[400, 400], grip=p, plates=p)
            for p in ([460, 480], [480, 460], [500, 400], [480, 340], [460, 320])
        ]
        poses[0]["unoccupied"] = True
        poses[1]["setup_only"] = poses[2]["setup_only"] = True
        obs = dict(mechanism="lever", poses=poses)
        self.assertEqual(len(estimate(obs)["poses"]), 5)
        # A setup segment cannot interrupt the exercise.
        del poses[1]["setup_only"]
        with self.assertRaisesRegex(ValueError, "setup_only"):
            estimate(obs)

    def test_chain_pulled_lever_uses_pull_line_and_both_plate_stations(self):
        start = {"pivot": [300, 300], "grip": [100, 400], "pull_toward": [100, 200],
                 "plates": [200, 340], "secondary_plates": [250, 320]}
        finish = {"pivot": [300, 300], "grip": [76, 300], "pull_toward": [76, 100],
                  "plates": [193, 291], "secondary_plates": [246, 295]}
        data = {"mechanism": "lever", "secondary_plate_fraction": 0.25,
                "poses": [start, finish]}
        profile = estimate(data, 20)
        self.assertAlmostEqual(profile["samples"][0]["force_kgf"], 20 * 87.5 / 200)
        self.assertAlmostEqual(profile["samples"][1]["force_kgf"], 20 * 93.75 / 224)
        for fraction, expected in ((0, 10), (1, 5)):
            test = estimate(dict(data, secondary_plate_fraction=fraction), 20)
            self.assertAlmostEqual(test["samples"][0]["force_kgf"], expected)
        for fraction in (None, True, 1.2, -0.5):
            with self.assertRaisesRegex(ValueError, "fraction"):
                estimate(dict(data, secondary_plate_fraction=fraction))
        with self.assertRaisesRegex(ValueError, "fraction"):
            estimate(dict(mechanism="lever", poses=data["poses"]))
        start["pull_toward"] = [100, 550]
        with self.assertRaisesRegex(ValueError, "opposing moment"):
            estimate(data)

    def test_belt_cam_with_pivoting_handle_pull_line_and_anatomy(self):
        example = json.loads(EXAMPLE.read_text())
        for pose in example["poses"]:
            # Add a pivoting handle line at 60 deg to the rigid cam arm (grip -> pull_toward)
            gx, gy = pose["grip"]
            pose["pull_toward"] = [gx + 50, gy - 86.6025403784]
            pose["joint"] = [pose["cam_pivot"][0] + 60, pose["cam_pivot"][1]]
            pose["proximal"] = [pose["cam_pivot"][0] + 60, pose["cam_pivot"][1] - 100]
            pose["distal"] = [gx + 50, gy - 86.6025403784]
            pose["scale_start"] = [0, 0]
            pose["scale_end"] = [100, 0]
            pose["scale_m"] = 0.2
            pose["scale_source"] = "Unit test scale"
        profile = estimate(example, 20)
        p0 = profile["poses"][0]
        # cam_arm = 60, tension = 240/150 = 1.6, pull_arm = moment_arm(cam_pivot, grip, pull_toward)
        expected_arm = moment_arm(example["poses"][0]["cam_pivot"], example["poses"][0]["grip"], example["poses"][0]["pull_toward"])
        self.assertAlmostEqual(p0["pull_arm_px"], expected_arm)
        self.assertAlmostEqual(p0["contact_force_kgf"], 20 * (240 / 150) * (60 / expected_arm))
        expected_joint_arm = abs(moment_arm(example["poses"][0]["joint"], example["poses"][0]["grip"], example["poses"][0]["pull_toward"])) * 0.2 / 100
        self.assertAlmostEqual(p0["joint_arm_m"], expected_joint_arm)
        # Reversed pull direction should fail
        example["poses"][0]["pull_toward"] = [example["poses"][0]["grip"][0] - 50, example["poses"][0]["grip"][1] + 86.6]
        with self.assertRaisesRegex(ValueError, "opposing moment"):
            estimate(example)

    def test_belt_cam_rejects_non_rigid_grip_and_drifting_plates(self):
        example = json.loads(EXAMPLE.read_text())
        # Inflate cam->grip radius by >15% (simulating a pivoting handle mistakenly marked as rigid)
        bad_grip = json.loads(json.dumps(example))
        bad_grip["poses"][1]["grip"] = [210, 210]
        with self.assertRaisesRegex(ValueError, "Cam-to-grip radius"):
            estimate(bad_grip)
        # Drift pivot->plates radius by >15% (simulating inconsistent plate-hub tracking / obliquity)
        bad_plates = json.loads(json.dumps(example))
        bad_plates["poses"][1]["plates"] = [150, 700]
        with self.assertRaisesRegex(ValueError, "Load-pivot-to-plates radius"):
            estimate(bad_plates)

    def test_lever_rejects_wrong_pivot_even_when_radius_ratio_stays_constant(self):
        # True pivot is [500, 500], arm swings 60 deg with r_grip=150, r_plates=150;
        # shifting pivot to a bogus [460, 460] keeps radius_ratio ~1.0 while both radii vary by >20%.
        poses = []
        for deg in (30, 0, -30):
            rad = math.radians(deg)
            pt = [500 + 150 * math.cos(rad), 500 + 150 * math.sin(rad)]
            poses.append({"pivot": [440, 440], "plates": pt, "grip": pt})
        with self.assertRaisesRegex(ValueError, "Lever arm radius varies"):
            estimate({"mechanism": "lever", "poses": poses})

    def test_photometric_pivot_recovers_true_axis_from_perturbed_init(self):
        import numpy as np
        from resistance_curves.photometric import refine_pivot_photometric

        true_piv = (520.0, 480.0)
        angles_deg = (0.0, 22.0, 45.0)
        yy, xx = np.mgrid[0:1000, 0:1000].astype(np.float32)

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            views = []
            poses = []
            for idx, deg in enumerate(angles_deg, 1):
                rad = math.radians(deg)
                c, s = math.cos(rad), math.sin(rad)
                # Inverse-rotate pixel coordinates into arm frame
                rx = c * (xx - true_piv[0]) + s * (yy - true_piv[1])
                ry = -s * (xx - true_piv[0]) + c * (yy - true_piv[1])
                bg = 30.0 + 10.0 * np.sin(xx / 40.0) * np.cos(yy / 40.0)
                # Rigid textured lever arm + circular weight plate with radial spokes
                bar = (rx >= -20) & (rx <= 210) & (np.abs(ry) <= 14)
                plate_r = np.hypot(rx - 170, ry)
                plate = plate_r <= 58
                spokes = plate & ((np.abs(ry) <= 7) | (np.abs(rx - 170) <= 7))
                grip_bar = (rx >= -15) & (rx <= 15) & (ry >= -210) & (ry <= 10)
                img = bg.copy()
                img[bar] = 170.0 + 35.0 * np.sin(rx[bar] / 9.0)
                img[grip_bar] = 185.0
                img[plate] = 95.0
                img[spokes] = 220.0
                out = root / f"pose-{idx:03d}.jpg"
                Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(out, quality=96)
                views.append(out)
                # Perturbed initial pivot (+30, -24) px away from true (520, 480)
                pl = [true_piv[0] + c * 170, true_piv[1] + s * 170]
                gr = [true_piv[0] - s * (-190), true_piv[1] + c * (-190)]
                poses.append({"pivot": [550.0, 456.0], "plates": pl, "grip": gr})

            res = refine_pivot_photometric({"mechanism": "lever", "poses": poses}, views, stabilize_camera=False)
            err = math.hypot(res["pivot"][0] - true_piv[0], res["pivot"][1] - true_piv[1])
            self.assertLess(err, 1.5, f"Photometric pivot {res['pivot']} missed true {true_piv} by {err:.2f} px")
            self.assertGreater(res["improvement_pct"], 25.0)

    def test_unresolved(self):
        with self.assertRaisesRegex(ValueError, "hidden pivot"):
            estimate({"mechanism": "unresolved", "evidence": "hidden pivot"})

    def test_vision_workflow(self):
        observation = json.loads(EXAMPLE.read_text())
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            src = root / "wide.jpg"
            Image.new("RGB", (600, 300), "red").save(src)
            views = prepare([src, src], root / "session")
            with Image.open(views[0]) as photo:
                self.assertEqual(photo.size, (1000, 1000))
                self.assertGreater(photo.getpixel((0, 0))[1], 250)
            run_estimate(observation, views, 10, root / "result")
            for name in ("profile.json", "profile.png", "landmarks-001.png", "landmarks-002.png"):
                self.assertTrue((root / "result" / name).is_file())
