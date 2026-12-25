import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from resistance_curves.mechanics import estimate
from resistance_curves.models3d import model_observation, prepare_models


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.manifest = {"center_m": [0, 0, 0], "px_per_m": 250,
                         "right": "x", "up": "y", "source": "test model",
                         "assets": [{"file": "pose.glb", "parts": []}]}

    def test_sled_uses_full_spatial_length(self):
        result = model_observation(self.manifest, {
            "mechanism": "sled", "evidence": "Rail direction known.",
            "poses": [{"rail_low": [0, 0, 0], "rail_high": [0, 0.6, 0.8]}]})
        self.assertAlmostEqual(estimate(result, 20)["samples"][0]["force_kgf"], 12)

    def test_sled_tracks_both_stacks_in_three_dimensions(self):
        manifest = dict(self.manifest, assets=self.manifest["assets"] * 3, right="-z", up="x")
        # Screen travel is vertical. The hidden component along Y still counts.
        poses = []
        for t in (0, .1, .4):
            poses.append(dict(
                rail_low=[0, 0, 0], rail_high=[.6, .8, 0],
                grip=[.6*t, .8*t, .4], plates=[.6*t, .8*t + .3, -.6],
                secondary_plates=[.6*t + .3, .8*t, -.5],
            ))
        marks = dict(mechanism="sled", poses=poses, evidence="Fixed inclined guide.")
        obs = model_observation(manifest, marks)
        result = estimate(obs, 20)
        for m, distance in zip(result["poses"], (0, .1, .4)):
            self.assertAlmostEqual(m["travel_pct"], 250*distance)
            self.assertAlmostEqual(m["travel_m"], distance)
            self.assertAlmostEqual(m["contact_force_kgf"], 12)
            self.assertAlmostEqual(m["projected_rail_inclination_deg"], 90)
        for key, point, error in (
            ("secondary_plates", poses[0]["secondary_plates"], "advance"),
            ("plates", [.06, .3, -.6], "parallel"),
            ("grip", [.12, .16, .4], "together"),
            ("rail_low", [0, .1, 0], "fixed"),
        ):
            bad = [poses[0], dict(poses[1], **{key: point}), poses[2]]
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, error):
                model_observation(manifest, dict(marks, poses=bad))
        obs["poses"][1]["plates"][1] += 5
        with self.assertRaisesRegex(ValueError, "disagree"):
            estimate(obs)

    def test_single_lever_requires_evidenced_sweep(self):
        marks = {"mechanism": "lever", "evidence": "Documented 60 degree CCW stroke.",
                 "poses": [{"pivot": [0, 0, 0], "plates": [1, 0, 0], "grip": [0.5, 0, 0]}]}
        with self.assertRaisesRegex(ValueError, "sweep_deg"):
            model_observation(self.manifest, marks)
        marks["sweep_deg"] = -60
        result = estimate(model_observation(self.manifest, marks), 10)
        self.assertAlmostEqual(result["samples"][0]["force_kgf"], 20)
        self.assertAlmostEqual(result["samples"][-1]["force_kgf"], 10)

    def test_cam_needs_distinct_geometry(self):
        marks = {"mechanism": "belt_cam", "evidence": "One static pose.", "space": "side_pixels",
                 "poses": [dict.fromkeys(("pivot", "plates", "cam_pivot", "grip", "belt_cam", "belt_load"), [100, 200])]}
        with self.assertRaisesRegex(ValueError, "two poses"):
            model_observation(self.manifest, marks)

    def test_counterweight_moves_opposite_the_working_load(self):
        manifest = dict(self.manifest, assets=self.manifest["assets"] * 2)
        poses = []
        for x, y in ((1, 0), (0.8, 0.6)):
            poses.append({"pivot": [0, 0, 0], "plates": [x, y, 0.15],
                          "secondary_plates": [-x * 0.25, -y * 0.25, 0.1],
                          "grip": [x * 0.75, y * 0.75, 0]})
        marks = {"mechanism": "lever", "evidence": "Two equal discs on opposite ends.",
                 "poses": poses, "secondary_plate_fraction": 0.5}
        obs = model_observation(manifest, marks)
        self.assertEqual(obs["model_source"]["world_m"], poses)
        result = estimate(obs, 20)
        self.assertAlmostEqual(result["poses"][0]["contact_force_kgf"], 10)
        self.assertAlmostEqual(result["poses"][-1]["contact_force_kgf"], 8)
        self.assertAlmostEqual(result["samples"][50]["force_kgf"], 10 * .9 ** .5)
        with self.assertRaisesRegex(ValueError, "fraction"):
            model_observation(manifest, dict(marks, secondary_plate_fraction=1.5))
        del poses[0]["secondary_plates"]
        with self.assertRaisesRegex(ValueError, "secondary_plates"):
            model_observation(manifest, marks)

    def test_spatial_pull_uses_only_the_transverse_force_for_torque(self):
        manifest = dict(self.manifest, assets=self.manifest["assets"] * 3)
        poses = []
        for x, y, depth in ((1, 0, .3), (.8, .6, 0), (.6, .8, -.3)):
            poses.append(dict(
                pivot=[0, 0, 0], plates=[x, y, -.2], grip=[.5*x, .5*y, .2],
                pull_toward=[.5*x - .4*y, .5*y + .4*x, .2 + depth],
            ))
        marks = dict(mechanism="lever", evidence="Spherical joint with lateral displacement.",
                     spatial_pull=True, poses=poses,
                     axle_inclination=dict(degrees=30, source="Test fixture"))
        obs = model_observation(manifest, marks)
        result = estimate(obs, 10)
        for pose, projection, x in zip(result["poses"], [.8, 1, .8], [1, .8, .6]):
            self.assertAlmostEqual(pose["pull_projection"], projection)
            self.assertAlmostEqual(pose["contact_force_kgf"], 20*x*np.cos(np.pi/6)/projection)
        self.assertAlmostEqual(result["samples"][-1]["force_kgf"], 15*np.cos(np.pi/6))
        with self.assertRaisesRegex(ValueError, "metric 3D"):
            estimate(dict(obs, model_source={}))
        with self.assertRaisesRegex(ValueError, "free pull line"):
            estimate(dict(obs, spatial_pull="yes"))
        obs["poses"][1]["pull_toward"][0] += 2
        with self.assertRaisesRegex(ValueError, "disagree"):
            estimate(obs)

    def test_project_anatomy_only_in_occupied_views(self):
        manifest = dict(self.manifest, assets=self.manifest["assets"] * 3)
        poses = []
        for x, y in ((1, 0), (0.8, 0.6), (0.6, 0.8)):
            poses.append(dict(pivot=[0, 0, 0], plates=[x, y, -0.2], grip=[0.4 * x, 0.4 * y, 0.3]))
        poses[0]["unoccupied"] = True
        for pose in poses[1:]:
            pose.update(joint=[0, 0, 0.3], proximal=[-0.4, 0, 0.3], distal=pose["grip"],
                        scale_start=[0, 0, 0], scale_end=pose["grip"])
        marks = dict(mechanism="lever", evidence="Rest and two lifts.", poses=poses)
        obs = model_observation(manifest, marks)
        self.assertTrue(obs["poses"][0]["unoccupied"])
        self.assertNotIn("joint", obs["model_source"]["world_m"][0])
        self.assertEqual(obs["model_source"]["world_m"][2]["joint"], [0, 0, 0.3])
        self.assertAlmostEqual(obs["poses"][1]["scale_m"], 0.4)
        self.assertEqual(obs["poses"][1]["scale_source"], manifest["source"])
        result = estimate(obs)
        self.assertNotIn("angle_deg", result["poses"][0])
        self.assertAlmostEqual(result["poses"][1]["joint_arm_m"], 0.4)
        poses[1]["scale_m"] = 0.5
        with self.assertRaisesRegex(ValueError, "in-plane"):
            model_observation(manifest, marks)
        del poses[1]["joint"]
        with self.assertRaisesRegex(ValueError, "joint"):
            model_observation(manifest, marks)

    @unittest.skipUnless(find_spec("trimesh"), "install the models extra for mesh import tests")
    def test_formats_and_instances(self):
        import trimesh

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            box = trimesh.creation.box(extents=[1, 2, 3])
            for ext in ("obj", "stl", "gltf", "glb"):
                with self.subTest(ext=ext):
                    scene = trimesh.Scene()
                    matrix = np.eye(4)
                    matrix[0, 3] = 2
                    scene.add_geometry(box, node_name="mover", transform=matrix)
                    path = root / f"machine.{ext}"
                    if ext in ("obj", "stl"):
                        box.export(path)
                        with self.assertRaisesRegex(ValueError, "units"):
                            prepare_models([path], root / "bad", source="fixture")
                    else:
                        scene.export(path)
                    out = root / ext
                    metric = ext in ("glb", "gltf")
                    manifest = prepare_models([path], out, source="fixture", units=None if metric else "mm")
                    self.assertTrue((out / "end-001.jpg").is_file())
                    self.assertEqual(json.loads((out / "model.json").read_text()), manifest)
                    if metric:
                        pose = {"rail_low": {"node": "mover", "local": [0, -1, 0]},
                                "rail_high": {"node": "mover", "local": [0, 1, 0]}}
                        obs = model_observation(manifest, {"mechanism": "sled", "evidence": "test",
                                                           "poses": [pose]})
                        self.assertEqual(obs["model_source"]["world_m"][0]["rail_low"], [2, -1, 0])
                    else:
                        self.assertAlmostEqual(manifest["assets"][0]["parts"][0]["bounds_m"][1][0], .0005)
