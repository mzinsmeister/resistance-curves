import json
from pathlib import Path
import unittest

import numpy as np

from resistance_curves.mechanics import estimate, G


class TieRodTests(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parents[1] / "catalog/machines/gymleco-seated-chest-press.json"
        self.obs = json.loads(path.read_text())["observation"]
        self.model = self.obs["model_source"]
        self.world = self.model["world_m"]

    def test_force_follows_the_full_converging_path(self):
        profile = estimate(self.obs, 20)
        rows = profile["poses"]
        force = np.array([m["force_ratio"] for m in rows])
        direction = np.array([m["effort_direction"] for m in rows])
        hand = np.array([p["grip"] for p in self.world])
        rise = np.diff([p["plates"][1] for p in self.world])
        # Check each component of the analytic velocity against the actual
        # displacement, including the inward component hidden in a side view.
        delta = np.diff(hand, axis=0)
        np.testing.assert_allclose(np.linalg.norm(direction, axis=1), 1)
        tangent = delta / np.linalg.norm(delta, axis=1)[:, None]
        np.testing.assert_allclose((direction[1:] + direction[:-1]) / 2, tangent, atol=0.005)
        effort = force[:, None] * direction
        work = np.sum((effort[1:] + effort[:-1]) * delta / 2, axis=1)
        np.testing.assert_allclose(work, rise, rtol=0.005)
        self.assertAlmostEqual(rows[-1]["hand_travel_m"], 0.490, delta=0.001)
        self.assertAlmostEqual(rows[0]["contact_force_kgf"], 20.35, delta=0.02)
        self.assertAlmostEqual(rows[-1]["contact_force_kgf"], 13.03, delta=0.02)
        # The fore-aft plane accounts for only part of the grip velocity at lockout.
        self.assertAlmostEqual(force[-1] / np.linalg.norm(direction[-1, :2]), 0.836, delta=0.002)

    def test_requires_the_3d_observation_and_consistent_projection(self):
        self.obs["poses"][1]["plates"][1] += 5
        with self.assertRaisesRegex(ValueError, "side views"):
            estimate(self.obs)
        del self.obs["model_source"]
        with self.assertRaisesRegex(ValueError, "metric 3D"):
            estimate(self.obs)

    def test_rejects_an_inconsistent_arm_or_rod_in_depth(self):
        for key in ("plates", "grip", "rod_fixed", "rod_arm", "swivel_end", "pivot"):
            with self.subTest(key=key):
                self.world[1][key][2] += 0.02
                with self.assertRaisesRegex(ValueError, "rigid members"):
                    estimate(self.obs)
                self.world[1][key][2] -= 0.02

    def test_rejects_reversed_poses(self):
        self.obs["poses"].reverse()
        self.world.reverse()
        with self.assertRaisesRegex(ValueError, "lift the plates"):
            estimate(self.obs)


class LinkedLeverTests(unittest.TestCase):
    def setUp(self):
        machines = Path(__file__).resolve().parents[1] / "catalog/machines"
        self.obs = json.loads((machines / "panatta-super-pendulum-squat.json").read_text())["observation"]
        self.model = self.obs["model_source"]
        self.world = self.model["world_m"]

    def test_solved_stroke_agrees_with_plate_rise(self):
        profile = estimate(self.obs, 40)
        poses = profile["poses"]
        self.assertAlmostEqual(poses[-1]["arm_deg"], 17.9, delta=.01)
        self.assertAlmostEqual(poses[0]["force_ratio"], .6086, delta=.0001)
        self.assertAlmostEqual(poses[-1]["force_ratio"], .8746, delta=.0001)
        self.assertLess(poses[4]["lever_speed_ratio"], 1.94)
        self.assertGreater(poses[-1]["lever_speed_ratio"], 2.04)
        samples = profile["samples"]
        self.assertEqual(len(samples), 101)
        force = np.array([s["force_N"] for s in samples])
        self.assertTrue(np.all(np.diff(force) > 0))
        arm = np.array([p["grip"] for p in self.world])[:, :2]
        arc = np.linalg.norm(arm[0]) * np.diff(np.unwrap(np.arctan2(arm[:, 1], arm[:, 0])))
        height = np.diff([p["plates"][1] for p in self.world])
        self.assertAlmostEqual(arc.sum(), .513, delta=.001)
        work = np.mean((force[1:] + force[:-1]) / 2) * arc.sum()
        self.assertAlmostEqual(work, 40 * G * height.sum(), delta=.001)
        # Each measured pose must also agree with the continuous branch.
        pose_force = [p["contact_force_N"] for p in poses]
        interpolated = np.interp([p["travel_pct"] for p in poses], np.arange(101), force)
        np.testing.assert_allclose(interpolated, pose_force, atol=.002)

    def test_mirror_view_follows_the_other_circle_intersection(self):
        first = estimate(self.obs)
        self.model["center_m"][0] *= -1
        for xyz, photo in zip(self.world, self.obs["poses"], strict=True):
            for name in xyz:
                xyz[name][0] *= -1
                photo[name][0] = 1000 - photo[name][0]
        second = estimate(self.obs)
        np.testing.assert_allclose([s["newtons_per_kg"] for s in first["samples"]],
                                   [s["newtons_per_kg"] for s in second["samples"]])

    def test_requires_consistent_shafts_and_both_pins(self):
        for key in self.world[0]:
            with self.subTest(key=key):
                self.world[2][key][2] += .01
                with self.assertRaisesRegex(ValueError, "nonrigid arm"):
                    estimate(self.obs)
                self.world[2][key][2] -= .01
        self.obs["poses"].reverse()
        self.world.reverse()
        with self.assertRaisesRegex(ValueError, "raise the plates"):
            estimate(self.obs)

    def test_rejects_mismatched_closure_even_with_rigid_arms(self):
        # Translate the lower bearing, arm and hub together in every pose.
        for xyz, photo in zip(self.world, self.obs["poses"], strict=True):
            for k in ("lever_pivot", "plates", "rod_lower"):
                xyz[k][0] += .02
                photo[k][0] += .02 * self.model["px_per_m"]
        with self.assertRaisesRegex(ValueError, "rod length"):
            estimate(self.obs)


class CoupledCrankTests(unittest.TestCase):
    def setUp(self):
        machines = Path(__file__).resolve().parents[1] / "catalog/machines"
        path = machines / "hammer-strength-plate-loaded-abdominal-oblique-crunch.json"
        self.obs = json.loads(path.read_text())["observation"]
        self.world = self.obs["model_source"]["world_m"]

    def test_virtual_work_uses_both_arms(self):
        result = estimate(self.obs, 20)
        poses = result["poses"]
        upper = np.asarray([p["grip"] for p in self.world])
        seat = np.asarray([p["roller"] for p in self.world])
        # Derive angles from the grip and rollers independently of both rods.
        angles = [np.unwrap(np.arctan2(y, x)) for x, y, z in (upper.T, seat.T)]
        change = np.diff(angles[1] - angles[0])
        moment = np.array([p["closure_moment_Nm"] for p in poses])
        work = (moment[1:] + moment[:-1]) / 2 * change
        energy = np.diff([p["plates"][1] for p in self.world]) * 20 * G
        np.testing.assert_allclose(work, energy, rtol=.002)
        self.assertAlmostEqual(poses[-1]["closure_deg"], 76.15, delta=.01)
        self.assertAlmostEqual(poses[0]["force_ratio"], .4031, delta=.0001)
        self.assertAlmostEqual(poses[-1]["force_ratio"], .5209, delta=.0001)
        for p, sample in zip(poses, result["samples"], strict=True):
            self.assertNotIn("contact_force_kgf", p)
            self.assertAlmostEqual(p["equivalent_force_N"] * p["grip_radius_m"], p["closure_moment_Nm"])
            self.assertAlmostEqual(sample["closure_Nm_per_kg"] * 20, p["closure_moment_Nm"])
            self.assertLess(p["seat_to_upper_speed"], 0)

    def test_requires_fixed_bearings_and_both_rods(self):
        for key in self.world[0]:
            with self.subTest(key=key):
                self.world[2][key][2] += .02
                with self.assertRaisesRegex(ValueError, "nonrigid arm"):
                    estimate(self.obs)
                self.world[2][key][2] -= .02
        self.obs["poses"][3]["crank_lower"][0] += 5
        with self.assertRaisesRegex(ValueError, "side views"):
            estimate(self.obs)

    def test_rejects_falling_plates(self):
        self.obs["poses"].reverse()
        self.world.reverse()
        with self.assertRaisesRegex(ValueError, "raise the plates"):
            estimate(self.obs)
