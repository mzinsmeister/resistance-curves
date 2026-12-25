"""Reproject the saved models onto measurements from the original footage.

An axial drawing of a solved model will always give concentric arcs. These
checks use the source camera and independently marked features instead.
"""

import json
import math
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from resistance_curves.mechanics import estimate

MACHINES = Path(__file__).resolve().parents[1] / "catalog" / "machines"


def observation(slug):
    return json.loads((MACHINES / (slug + ".json")).read_text())["observation"]


def project(camera, point):
    x, y, depth = np.asarray(camera) @ np.append(point, 1)
    if depth <= 0:
        raise AssertionError("Landmark is behind the camera")
    return np.array([x, y]) / depth


def clockwise(angle):
    return Rotation.from_euler("z", -angle, degrees=True)


def camera_errors(calibration, views):
    """Reproject reference geometry, leaving the frame and shaft stationary."""
    reference = calibration["reference_m"]
    errors = []
    for view in views:
        rotation = clockwise(view["clockwise_deg"])
        for key, mark in view["marks_px"].items():
            point = reference[key]
            if key in calibration["rotating"]:
                point = rotation.apply(point)
            errors.append(math.dist(project(view["projection"], point), mark))
    return errors


def disc_edge_errors(calibration):
    """Distances between the visible rim and the rotating polygon in the video."""
    ref = calibration["reference_m"]
    corners = [ref[f"rim{i}"] for i in range(12)]
    errors = []
    for frame, marks in calibration["rim_px"].items():
        i = calibration["frame"].index(int(frame))
        camera = calibration["projection"][i]
        points = clockwise(calibration["clockwise_deg"][i]).apply(corners)
        vertices = np.array([project(camera, point) for point in points])
        sides = np.roll(vertices, -1, axis=0) - vertices
        offsets = np.asarray(marks)[:, None] - vertices
        along = (offsets * sides).sum(axis=-1) / (sides * sides).sum(axis=-1)
        residual = offsets - np.clip(along, 0, 1)[..., None] * sides
        errors.extend(np.linalg.norm(residual, axis=-1).min(axis=1))
    return errors


def stroke_and_controls(cal):
    keys = ("frame", "clockwise_deg", "projection", "marks_px")
    poses = zip(*(cal[key] for key in keys), strict=True)
    return [dict(zip(keys, row)) for row in poses] + cal["controls"]


def disc_edges(centre, axis, radius, thickness):
    """Sample both rims in the sleeve's local plane."""
    axis = axis / np.linalg.norm(axis)
    radial = np.cross(axis, [0, 1, 0])
    radial *= radius / np.linalg.norm(radial)
    theta = np.linspace(0, 2 * np.pi, 720, endpoint=False)[:, None]
    ring = centre + np.cos(theta) * radial + np.sin(theta) * np.cross(axis, radial)
    offset = axis * thickness / 2
    return np.vstack((ring - offset, ring + offset))


def silhouette_extents(points, projection, marks, directions):
    xyw = np.column_stack((points, np.ones(len(points)))) @ np.transpose(projection)
    xy = xyw[:, :2] / xyw[:, 2:]
    angle = 2 * np.pi * np.array(list(marks), dtype=int) / directions
    return (xy @ np.stack((np.cos(angle), np.sin(angle)))).max(axis=0)


def silhouette_errors(points, projection, marks, directions):
    extent = silhouette_extents(points, projection, marks, directions)
    return abs(extent - list(marks.values()))


def lever_rim_errors(cal):
    """Reproject both edges of the moving disc onto the camera's scan lines."""
    ref = cal["reference_m"]
    disc = disc_edges(
        np.array(ref["plates"]), np.subtract(ref["face"], ref["inner"]),
        cal["disc_radius_m"], cal["disc_thickness_m"],
    )
    errors = []
    for i, view in enumerate(stroke_and_controls(cal)):
        marks = cal["rim"][i] if i < len(cal["rim"]) else view.get("rim")
        if marks:
            pts = clockwise(view["clockwise_deg"]).apply(disc)
            errors.extend(silhouette_errors(pts, view["projection"], marks, 96))
    return errors


class ReconstructionTests(unittest.TestCase):
    def test_iso_lateral_row_unequal_discs_and_reach(self):
        obs = observation("hammer-strength-iso-lateral-row")
        model = obs["model_source"]
        cal = model["calibration"]
        ref = cal["reference_m"]
        self.assertTrue(obs["poses"][0]["unoccupied"])
        self.assertEqual(cal["frame"][:2], [103, 439])
        self.assertEqual(cal["frame"][-1], 409)
        angles = cal["clockwise_deg"]
        self.assertAlmostEqual(angles[-1] - angles[0], 59.3, delta=.1)
        self.assertAlmostEqual(angles[1] - angles[0], 6.45, delta=.1)
        self.assertEqual(cal["disc_lb"], [45, 25])
        hubs = np.array([ref["hub45"], ref["hub25"]])
        centre = np.average(hubs, axis=0, weights=cal["disc_lb"])
        np.testing.assert_allclose(centre, ref["plates"], atol=1e-6)
        self.assertAlmostEqual(math.dist(centre, ref["tip"]), .165, delta=.002)
        for pose, angle in zip(model["world_m"], angles, strict=True):
            np.testing.assert_allclose(pose["plates"], clockwise(angle).apply(centre), atol=2e-6)

        views = stroke_and_controls(cal)
        for view, edges in zip(views[:len(angles)], cal["edges"], strict=True):
            view["edges"] = edges
        # A fist partly obscures the grip. Score the hardware separately.
        hardware = [dict(view, marks_px={k: p for k, p in view["marks_px"].items()
                                         if k != "grip"}) for view in views]
        errors = camera_errors(cal, hardware)
        self.assertEqual(len(errors), 129)
        self.assertLess(np.sqrt(np.mean(np.square(errors))), 3)
        self.assertLess(max(camera_errors(cal, views)), 23)
        self.assertLess(max(camera_errors(cal, cal["assemblies"])), 4)
        axis = np.subtract(ref["face"], ref["inner"])
        for i, hub in enumerate(hubs):
            disc = disc_edges(hub, axis, cal["disc_radius_m"][i], cal["disc_thickness_m"][i])
            rim = []
            for view in views:
                if "edges" in view:
                    points = clockwise(view["clockwise_deg"]).apply(disc)
                    rim.extend(silhouette_errors(points, view["projection"], view["edges"][i], 96))
            self.assertGreater(len(rim), 600)
            self.assertLess(np.median(rim), 1)
            self.assertLess(np.percentile(rim, 95), 3)

    def test_signature_calf_raise_seat_bearing_and_both_plate_outlines(self):
        obs = observation("life-fitness-signature-calf-raise")
        model = obs["model_source"]
        cal = model["calibration"]
        ref = cal["reference_m"]
        views = stroke_and_controls(cal)
        errors = camera_errors(cal, views)
        self.assertEqual(len(errors), 77)
        self.assertLess(np.sqrt(np.mean(np.square(errors))), .75)
        for view, limit in zip(cal["source_views"], [.2, .5, .65, 1.3, 2.6, 1.9, 3.8, .2, 3.4, 8.5],
                               strict=True):
            errors = camera_errors(view, [view])
            self.assertLess(np.sqrt(np.mean(np.square(errors))), limit)
        # Screen-space edge measurements were averaged over all registered tiles.
        residuals = []
        for key, marks in zip(("plates", "platesFar"), cal["rim_mean_px"], strict=True):
            rim = disc_edges(np.array(ref[key]), np.array([0., 0., 1.]),
                             cal["plates_radius_m"], cal["plate_thickness_m"])
            limits = [silhouette_extents(clockwise(v["clockwise_deg"]).apply(rim),
                                         cal["registered_projection"], marks, cal["rim_directions"])
                      for v in views]
            residuals.extend(np.mean(limits, axis=0) - list(marks.values()))
        self.assertEqual(len(residuals), 49)
        self.assertLess(np.sqrt(np.mean(np.square(residuals))), 1.2)
        np.testing.assert_allclose(ref["plates"], np.mean([ref["face"], ref["inner"]], axis=0), atol=1e-6)
        self.assertGreater(math.dist(ref["plates"], ref["sleeveHighlight"]), .12)
        for angle, pose in zip(cal["clockwise_deg"], model["world_m"], strict=True):
            for key in ("pivot", "plates", "grip"):
                np.testing.assert_allclose(pose[key], clockwise(angle).apply(ref[key]), atol=1e-6)
        angles = cal["clockwise_deg"]
        parked = next(v for v in views if v["frame"] == 69)
        self.assertAlmostEqual(angles[0] - parked["clockwise_deg"], 5.3, delta=.1)
        self.assertAlmostEqual(angles[0] - angles[-1], 11.14, delta=.01)

    def test_signature_linear_press_moves_both_hubs_and_board_up_one_guide(self):
        obs = observation("life-fitness-signature-linear-leg-press")
        model = obs["model_source"]
        cal = model["calibration"]
        axis = np.asarray(cal["slide_axis"])
        ref = cal["reference_m"]
        rail = np.subtract(ref["rail_low"], ref["rail_high"])
        np.testing.assert_allclose(axis, rail / np.linalg.norm(rail), atol=1e-6)
        np.testing.assert_allclose(np.mean([ref["face"], ref["inner"]], axis=0),
                                   ref["plates"], atol=1e-6)

        def position(view, key):
            point = np.array(ref[key])
            if key in cal["translating"]:
                point += axis * view["offset_m"]
            return point

        for views, count, limit in (
            (cal["views"][:3], 36, 3.6),  # Product, gym, parked plate and guide.
            (cal["views"][3:], 28, .8),  # Owner's plan and angled illustration.
            (cal["tiles"], 281, 1.1),
        ):
            errors = [math.dist(project(view["projection"], position(view, key)), mark)
                      for view in views for key, mark in view["marks_px"].items()]
            self.assertEqual(len(errors), count)
            self.assertLess(np.sqrt(np.mean(np.square(errors))), limit)
        tiles = {row["view"]: row for row in cal["tiles"]}
        for pose, tile in zip(model["world_m"], cal["pose_tiles"], strict=True):
            for name, point in pose.items():
                np.testing.assert_allclose(point, position(tiles[tile], name), atol=1e-6)
        bottom, top = model["world_m"][0], model["world_m"][-1]
        rise = top["plates"][1] - bottom["plates"][1]
        stroke = math.dist(bottom["grip"], top["grip"])
        self.assertAlmostEqual(stroke, .231, delta=.002)
        for pose in estimate(obs)["poses"]:
            self.assertAlmostEqual(pose["force_ratio"], rise / stroke, places=5)

    def test_reverse_v_squat_contacts_share_the_two_loading_stations(self):
        slug = "hammer-strength-plate-loaded-reverse-v-squat"
        geometry = None
        for suffix, contact, frames, radius in (
            ("", "reverse", (3340, 3363), 1.501),
            ("-traditional", "traditional", (5451, 5536), 1.222),
        ):
            obs = observation(slug + suffix)
            model = obs["model_source"]
            cal = model["calibration"]
            ref = cal["reference_m"]
            if geometry is None:
                geometry = ref
            self.assertEqual(ref, geometry)
            self.assertEqual(cal["contact"], contact)
            self.assertEqual((cal["frame"][0], cal["frame"][-1]), frames)
            self.assertAlmostEqual(math.hypot(*ref[contact][:2]), radius, delta=.001)
            self.assertAlmostEqual(obs["secondary_plate_fraction"], 25 / 70)
            views = stroke_and_controls(cal)
            for group, count, limit in (
                ([v for v in views if v["frame"] < 4000], 384, 1.4),
                ([v for v in views if v["frame"] > 4000], 310, 1.7),
                (cal["auxiliary"], 49, 4.1),
                (cal["drawings"], 79, 2.4),
            ):
                errors = camera_errors(cal, group)
                self.assertEqual(len(errors), count)
                self.assertLess(np.sqrt(np.mean(np.square(errors))), limit)
            for angle, pose in zip(cal["clockwise_deg"], model["world_m"], strict=True):
                turn = clockwise(angle)
                np.testing.assert_allclose(pose["pivot"], ref["axis"], atol=1e-6)
                np.testing.assert_allclose(pose["grip"], turn.apply(ref[contact]), atol=1e-6)
                for key, prefix in (("plates", "lo"), ("secondary_plates", "hi")):
                    hub = np.mean([ref[prefix + "Base"], ref[prefix + "Face"]], axis=0)
                    self.assertGreater(math.dist(hub, ref[prefix + "Tip"]), .23)
                    np.testing.assert_allclose(pose[key], turn.apply(hub), atol=1e-6)
            for key in ("hhub", "lhub", "hhubFar", "lhubFar"):
                self.assertNotIn(key, cal["rotating"])

    def test_belt_squat_chain_and_both_working_stations(self):
        obs = observation("hammer-strength-plate-loaded-belt-squat")
        model = obs["model_source"]
        cal = model["calibration"]
        ref = cal["reference_m"]
        stroke = stroke_and_controls(cal)
        for views, count, limit in (
            (stroke, 737, 1.4),
            (cal["auxiliary"], 46, 2.1),
            (cal["drawings"], 49, 1.6),
        ):
            errors = camera_errors(cal, views)
            self.assertEqual(len(errors), count)
            self.assertLess(np.sqrt(np.mean(np.square(errors))), limit)

        # The shin hides the hook at the bottom. Check the ring edges
        # visible in both repetitions against the same fixed chain span.
        chain = cal["chain"]
        start, end = chain["angle_range_deg"]

        def span(angle):
            x = (angle - start) / (end - start)
            a, b, c, d = chain["bezier_deg"]
            y = 1 - x
            deg = a * y**3 + 3 * b * x * y**2 + 3 * c * x**2 * y + d * x**3
            t = math.radians(deg)
            return chain["span_m"] * np.array([math.sin(t), math.cos(t), 0])

        by_frame = {view["frame"]: view for view in stroke}
        distances = []
        for mark in chain["marks"]:
            view = by_frame[mark["frame"]]
            angle = view["clockwise_deg"]
            centre = clockwise(angle).apply(ref["a3"]) + span(angle)
            edge = project(view["projection"], centre)
            edge[0] += mark["side"] * chain["edge_offset_px"]
            distances.append(math.dist(edge, mark["edge_px"]))
        self.assertEqual(len(distances), 19)
        self.assertLess(np.sqrt(np.mean(np.square(distances))), 4)
        for angle, pose in zip(cal["clockwise_deg"], model["world_m"], strict=True):
            turn = clockwise(angle)
            np.testing.assert_allclose(pose["grip"], turn.apply(ref["a3"]), atol=1e-6)
            ring = pose["grip"] + span(angle)
            np.testing.assert_allclose(pose["pull_toward"], ring, atol=1e-6)
            for key, collar, face in (("plates", "collar", "face"),
                                      ("secondary_plates", "rearCollar", "rearFace")):
                hub = np.mean([ref[collar], ref[face]], axis=0)
                np.testing.assert_allclose(pose[key], turn.apply(hub), atol=1e-6)

    def test_glute_drive_belt_pins_share_the_same_arc(self):
        obs = observation("hammer-strength-plate-loaded-glute-drive")
        model = obs["model_source"]
        cal = model["calibration"]
        ref = cal["reference_m"]
        self.assertTrue(obs["mount_only"])
        self.assertEqual((cal["frame"][0], cal["frame"][-1]), (577, 591))
        for views, count, limit in (
            (stroke_and_controls(cal), 476, 1.6),
            (cal["auxiliary"], 49, 5.5),
            (cal["photos"], 30, 3.5),
            (cal["drawings"], 19, 2.7),
        ):
            errors = camera_errors(cal, views)
            self.assertEqual(len(errors), count)
            self.assertLess(np.sqrt(np.mean(np.square(errors))), limit)

        # The upper storage stack partly hides the bearing in the side shot.
        # Its hub and the two flange bolts belong to the stationary frame.
        for name in ("hiFace", "loFace", "upperHole", "lowerHole"):
            self.assertNotIn(name, cal["rotating"])
        centre = np.mean([ref["upperHole"], ref["lowerHole"]], axis=0)
        np.testing.assert_allclose(centre, ref["pivot"], atol=.001)
        self.assertGreater(math.dist(ref["hiFace"][:2], ref["pivot"][:2]), .09)
        self.assertEqual(ref["grip"][:2], ref["gripFar"][:2])
        hub = np.mean([ref["collar"], ref["face"]], axis=0)
        self.assertGreater(math.dist(hub, ref["tip"]), .19)
        for angle, pose in zip(cal["clockwise_deg"], model["world_m"], strict=True):
            np.testing.assert_allclose(pose["plates"], clockwise(angle).apply(hub), atol=1e-6)
            np.testing.assert_allclose(pose["grip"], clockwise(angle).apply(ref["grip"]), atol=1e-6)

    def test_panatta_hip_thrust_locks_the_roller_for_the_lift(self):
        obs = observation("panatta-hip-thrust")
        model = obs["model_source"]
        cal = model["calibration"]
        ref = cal["reference_m"]
        self.assertTrue(obs["mount_only"])
        self.assertEqual(cal["frame"][:1] + cal["frame"][-2:], [798, 816, 748])
        errors = camera_errors(cal, stroke_and_controls(cal))
        self.assertEqual(len(errors), 319)
        self.assertLess(np.sqrt(np.mean(np.square(errors))), 1.9)
        checks = [e for rig in cal["other"] for e in camera_errors(rig, rig["views"])]
        self.assertEqual(len(checks), 86)
        self.assertLess(np.sqrt(np.mean(np.square(checks))), 3.3)

        # With the roller raised for entry, only the plate arm describes
        # the parked position. The moving disc remains on the same sleeve.
        parked = cal["other"][2]
        self.assertEqual(parked["views"][0]["frame"], 488)
        self.assertAlmostEqual(parked["views"][0]["clockwise_deg"], cal["clockwise_deg"][0], delta=.5)
        self.assertEqual(parked["reference_m"]["plates"], ref["plates"])
        self.assertGreater(math.dist(parked["reference_m"]["grip"], ref["grip"]), .5)
        centre = np.mean([ref["face"], ref["flange"]], axis=0)
        roller = np.mean([ref["inner"], ref["outer"]], axis=0)
        self.assertGreater(math.dist(centre, ref["tip"]), .2)
        for angle, pose in zip(cal["clockwise_deg"], model["world_m"], strict=True):
            np.testing.assert_allclose(pose["plates"], clockwise(angle).apply(centre), atol=1e-6)
            np.testing.assert_allclose(pose["grip"], clockwise(angle).apply(roller), atol=1e-6)

    def test_standing_hip_thrust_hubs_and_plate_outline(self):
        obs = observation("matrix-magnum-standing-hip-thrust")
        model = obs["model_source"]
        cal = model["calibration"]
        ref = cal["reference_m"]
        self.assertTrue(obs["mount_only"])
        self.assertEqual((cal["frame"][0], cal["frame"][-1]), (781, 742))
        centre = np.mean([ref["hubP"], ref["hubN"]], axis=0)
        self.assertAlmostEqual(math.dist(ref["hubP"], ref["tipP"]), .234, delta=.002)
        for angle, pose in zip(cal["clockwise_deg"], model["world_m"], strict=True):
            rotation = clockwise(angle)
            np.testing.assert_allclose(pose["plates"], rotation.apply(centre), atol=1e-6)
            np.testing.assert_allclose(pose["grip"], rotation.apply(ref["roller"]), atol=1e-6)

        self.assertAlmostEqual(cal["clockwise_deg"][0] - cal["clockwise_deg"][-1], 36.31, delta=.1)
        for camera, count, limit in zip(
            [cal["product"], *cal["other"]], (73, 17, 14), (3.4, 7.2, 5.7), strict=True
        ):
            errors = camera_errors(camera, camera["views"])
            self.assertEqual(len(errors), count)
            self.assertLess(np.sqrt(np.mean(np.square(errors))), limit)

        # Compare the projected silhouette of both circular edges to the
        # visible rim. The near sleeve tilts upwards relative to the shaft.
        rim = cal["plate_rim"]
        axis = np.subtract(ref["tipP"], ref["hubP"])
        edges = disc_edges(ref["hubP"], axis, rim["radius_m"], rim["thickness_m"])
        views = stroke_and_controls(cal)
        errors = camera_errors(cal, views)
        self.assertEqual(len(errors), 445)
        self.assertLess(np.sqrt(np.mean(np.square(errors))), 2.7)
        residuals = []
        for view in views:
            points = clockwise(view["clockwise_deg"]).apply(edges)
            marks = rim["samples_px"][str(view["frame"])]
            residuals.extend(silhouette_errors(points, view["projection"], marks, rim["directions"]))
        self.assertEqual(len(residuals), 1879)
        self.assertLess(np.median(residuals), .6)
        self.assertLess(np.percentile(residuals, 95), 2.2)

    def test_incline_row_parked_locked_and_floating_handle(self):
        def reproject(assembly):
            reference = {k: np.array(p) for k, p in assembly["reference_m"].items()}
            axis = np.array(assembly["yoke_axis"])
            bolt = reference["link"]
            errors, poses = [], []
            for view in assembly["views"]:
                swing = Rotation.from_rotvec(-view["swing_deg"] * axis, degrees=True)
                arm = clockwise(view["clockwise_deg"])
                pose = reference.copy()
                for key in assembly["rotating"]:
                    point = reference[key]
                    if key in assembly["yoke"]:
                        point = bolt + swing.apply(point - bolt)
                    pose[key] = arm.apply(point)
                for key, mark in view["marks_px"].items():
                    errors.append(math.dist(project(view["projection"], pose[key]), mark))
                poses.append(pose)
            return poses, errors

        for floating in (False, True):
            slug = "matrix-magnum-incline-lever-row" + ("-neutral" if floating else "")
            obs = observation(slug)
            model = obs["model_source"]
            cal = model["calibration"]
            photos = cal["product"]
            photo_errors = camera_errors(photos, photos["views"])
            self.assertEqual(len(photo_errors), 99)
            self.assertLess(np.mean(np.square(photo_errors)) ** .5, 2.71)
            parked, setup_errors = reproject(cal["parked"])
            self.assertLess(np.mean(np.square(setup_errors)) ** .5, 2.3)
            # The yoke can move while the loading sleeve remains parked.
            self.assertGreater(math.dist(parked[0]["topP"], parked[2]["topP"]), .08)
            self.assertAlmostEqual(math.dist(parked[0]["tip"], parked[2]["tip"]), 0)
            poses, errors = reproject(cal)
            self.assertEqual(len(errors), 47 if floating else 49)
            self.assertLess(max(errors), 1.8)
            self.assertLess(np.mean(np.square(errors)) ** .5, .77)
            self.assertEqual(len(poses), len(model["world_m"]))
            force_vectors, hands = [], []
            for pose, points, sample in zip(poses, model["world_m"], estimate(obs, 1)["poses"]):
                hand = .5 * (pose["palmP"] + pose["palmN"])
                np.testing.assert_allclose(pose["plates"], points["plates"], atol=2e-7)
                self.assertIn("pull_toward" if floating else "grip", points)
                np.testing.assert_allclose(
                    hand, points["pull_toward" if floating else "grip"], atol=2e-7
                )
                if floating:
                    np.testing.assert_allclose(pose["link"], points["grip"], atol=2e-7)
                    direction = hand[:2] - pose["link"][:2]
                else:
                    direction = np.array([hand[1], -hand[0]])
                hands.append(hand[:2])
                force_vectors.append(sample["force_ratio"] * direction / np.linalg.norm(direction))
            force = np.array(force_vectors)
            work = np.sum(.5 * (force[1:] + force[:-1]) * np.diff(hands, axis=0))
            rise = poses[-1]["plates"][1] - poses[0]["plates"][1]
            self.assertAlmostEqual(work / rise, 1., delta=.003)

    def test_magnum_glute_trainer_axle_carrier_and_independent_lifts(self):
        obs = observation("matrix-magnum-glute-trainer")
        model = obs["model_source"]
        cal = model["calibration"]
        ref = {k: np.array(p) for k, p in cal["reference_m"].items()}
        self.assertTrue(obs["mount_only"])
        setup = cal["setup"]
        bolt = project(setup["projection"], cal["static_m"]["Oi"])
        self.assertLess(math.dist(bolt, setup["bolt_px"]), .5)
        self.assertGreater(math.dist(ref["plate_centre"], ref["St"]), .2)
        self.assertGreater(ref["pad_axis_cap"][2] - ref["plate_centre"][2], .93)

        errors = []
        for view in cal["controls"]:
            arm = clockwise(view["angle_deg"])
            carrier = clockwise(view["carrier_deg"])
            for name, mark in view["marks_px"].items():
                if name in cal["static_m"]:
                    point = cal["static_m"][name]
                elif name in ("Pc", "Hk"):
                    point = arm.apply(ref["Mi"]) + carrier.apply(ref[name] - ref["Mi"])
                else:
                    point = arm.apply(ref[name])
                uv = project(view["projection"], point)
                if view["radial_k1"]:
                    delta = uv - view["principal_px"]
                    uv += delta * view["radial_k1"] * (delta @ delta) / view["focal_px"] ** 2
                errors.append(math.dist(uv, mark))
        self.assertEqual(len(errors), 179)
        self.assertLess(np.mean(np.square(errors)) ** .5, 1.11)

        errors = []
        for camera, angle, pose, marks in zip(
            cal["projection"], cal["angles_deg"], model["world_m"], cal["marks_px"], strict=True
        ):
            arm = clockwise(angle)
            np.testing.assert_allclose(pose["grip"], arm.apply(ref["pad_axis_mid"]), atol=1e-6)
            np.testing.assert_allclose(pose["plates"], arm.apply(ref["plate_centre"]), atol=1e-6)
            for name, mark in marks.items():
                errors.append(math.dist(project(camera, arm.apply(ref[name])), mark))
        self.assertEqual(len(errors), 26)
        self.assertLess(np.mean(np.square(errors)) ** .5, 2.1)
        errors = []
        for row in cal["pad_checks"]:
            for name in ("pad_axis_cap", "plate_centre"):
                point = clockwise(row["angle_deg"]).apply(ref[name])
                uv = project(cal["projection"][0], point) + row["shift_px"]
                errors.append(math.dist(uv, row[name]))
        self.assertEqual(len(errors), 50)
        self.assertLess(np.mean(np.square(errors)) ** .5, 2.9)

    def test_pure_row_both_grips_in_the_distorted_video_frames(self):
        for suffix, rms_limit, count in (("", 2.2, 49), ("-outer", 3.2, 156)):
            with self.subTest(grip=suffix or "neutral"):
                obs = observation("technogym-pure-row" + suffix)
                model = obs["model_source"]
                cal = model["calibration"]
                basis = np.array(cal["basis_m"])
                self.assertAlmostEqual(abs(basis[1, 2]), math.sin(math.radians(
                    obs["axle_inclination"]["degrees"])), places=4)
                ref = {k: np.array(x) for k, x in cal["reference_m"].items()}
                self.assertGreater(math.dist(ref["plate_centre"], ref["AP"]), .26)
                start, end, fraction = cal["contact"]
                hand = (1 - fraction) * ref[start] + fraction * ref[end]

                def reproject(view):
                    rotations = {s: clockwise(-view[k + "_deg"])
                                 for s, k in (("R", "right"), ("L", "left"))}
                    k1, k2 = view["radial_k1_k2"]
                    errors = []
                    for name, marked in view["marks_px"].items():
                        key, side = name[:-1], name[-1]
                        point = ref[key]
                        if key in cal["rotating"]:
                            point = rotations[side].apply(point)
                        point = basis @ point + cal["origin_m"]
                        if side == "L":
                            point[2] *= -1
                        uv = project(view["camera_m"], point)
                        r2 = uv @ uv
                        uv *= 1 + r2 * (k1 + k2 * r2)
                        pixel = np.array(view["intrinsics"]) @ np.append(uv, 1)
                        errors.append(math.dist(pixel[:2], marked))
                    return errors

                errors = []
                for pose, view in zip(model["world_m"], cal["views"], strict=True):
                    rotation = clockwise(-view["right_deg"])
                    np.testing.assert_allclose(pose["plates"], rotation.apply(ref["plate_centre"]), atol=1e-6)
                    np.testing.assert_allclose(pose["grip"], rotation.apply(hand), atol=1e-6)
                    errors.extend(reproject(view))
                self.assertEqual(len(errors), count)
                self.assertLess(np.mean(np.square(errors)) ** .5, rms_limit)
                self.assertTrue(obs["poses"][0]["unoccupied"])
                for name, view in cal.get("controls", {}).items():
                    self.assertLess(np.mean(np.square(reproject(view))) ** .5, 3.1, name)

    def test_pendulum_squat_bearings_and_pins_in_both_stills_and_four_shots(self):
        model = observation("panatta-super-pendulum-squat")["model_source"]
        cal = model["calibration"]
        reference = cal["reference_m"]
        lower = np.array(reference["lever_pivot"])
        self.assertGreater(math.dist(reference["plates"], reference["Tn"]), .26)
        errors, pins = [], []
        for name, view in cal["views"].items():
            points = {k: np.array(v) for k, v in reference.items()}
            for group, origin in [("upper", np.zeros(3)), ("lower", lower)]:
                rotation = clockwise(-view[group + "_deg"])
                for k in cal[group]:
                    points[k] = origin + rotation.apply(points[k] - origin)
            if name in cal["positions"]:
                pose = model["world_m"][cal["positions"].index(name)]
                for k, p in pose.items():
                    key = {"rod_upper": "An", "rod_lower": "Bn"}.get(k, k)
                    np.testing.assert_allclose(points[key], p, atol=2e-6)
            lens = cal["intrinsics"][name[0]]
            marks = dict(view["marks_px"])
            if "shoulder_px" in view:
                marks["grip"] = view["shoulder_px"]
            for k, mark in marks.items():
                ray = project(view["body_to_camera"], points[k])
                uv = lens["centre_px"] + lens["f"] * ray * (1 + lens["k1"] * (ray @ ray))
                error = np.linalg.norm(uv - mark)
                if k == "grip":
                    self.assertLess(error, 7)
                    continue
                errors.append(error)
                if k in ("P1n", "P2n", "P2f", "An", "Bn", "Bf", "Bo", "Tn"):
                    pins.append(error)
        self.assertEqual(len(errors), 628)
        self.assertLess(np.sqrt(np.mean(np.square(errors))), 1.1)
        self.assertEqual(len(pins), 206)
        self.assertLess(max(pins), 2.7)

    def test_high_row_sleeve_and_spatial_handle(self):
        obs = observation("matrix-magnum-high-row")
        model = obs["model_source"]
        cal = model["calibration"]
        ref = cal["reference_m"]
        basis = np.array(cal["world_to_axle"])
        gravity = basis @ [0., -1., 0.]
        reference = np.array(ref["S_N"]) + cal["sleeve_fraction"] * np.subtract(ref["N_N"], ref["S_N"])
        np.testing.assert_allclose(reference, ref["plates"], atol=1e-6)

        def image(point, camera, radial_k):
            uv = project(camera, point)
            delta = uv - [960, 540]
            return uv + delta * (delta @ delta) * radial_k / 1e6

        def errors(angle, camera, radial_k, marks):
            result = []
            for name, mark in marks.items():
                xyz = ref[name]
                if name in cal["rotating"]:
                    xyz = clockwise(angle).apply(xyz)
                result.append(np.linalg.norm(image(xyz, camera, radial_k) - mark))
            return result

        arm, handle, hands, loads, forces = [], [], [], [], []
        readings = estimate(obs)["poses"]
        for i, (row, pose) in enumerate(zip(readings, model["world_m"], strict=True)):
            angle, camera = cal["clockwise_deg"][i], cal["projection"][i]
            arm.extend(errors(angle, camera, cal["radial_k"], cal["marks_px"][i]))
            pivot, mount, load, hand = (np.array(pose[key]) for key in ("pivot", "grip", "plates", "pull_toward"))
            np.testing.assert_allclose(load, clockwise(angle).apply(reference), atol=1e-6)
            np.testing.assert_allclose(mount, clockwise(angle).apply(ref["M_N"]), atol=1e-6)
            points = {k: mount + np.array(cal["handle_rotation"][i]) @ point
                      for k, point in cal["handle_m"].items()}
            predicted = points["C"] + cal["grip_fraction"] * (points["R"] - points["C"])
            np.testing.assert_allclose(hand, predicted, atol=1e-6)
            for key, mark in cal["handle_marks_px"][i].items():
                if key != "H":  # The observed fist centre is an estimate of pressure.
                    handle.append(np.linalg.norm(image(points[key], camera, cal["radial_k"]) - mark))
            line = (hand - mount) / np.linalg.norm(hand - mount)
            force = line * row["force_ratio"]
            torque = np.cross(load - pivot, gravity) + np.cross(mount - pivot, force)
            self.assertAlmostEqual(torque[2], 0, places=6)
            hands.append(hand)
            loads.append(load)
            forces.append(force)
        self.assertEqual(len(arm), 134)
        self.assertLess(np.sqrt(np.mean(np.square(arm))), 1.5)
        self.assertLess(np.sqrt(np.mean(np.square(handle))), 2.4)
        self.assertLess(min(row["pull_projection"] for row in readings), .95)
        work = np.sum(np.diff(hands, axis=0) * (np.array(forces[1:]) + forces[:-1]) / 2)
        rise = (loads[0] - loads[-1]) @ gravity
        self.assertAlmostEqual(rise, .552, places=3)
        self.assertAlmostEqual(work / rise, 1, delta=.004)
        for control in cal["controls"]:
            projection = control["projection"]
            radial_k = control["radial_k"]
            err = errors(control["clockwise_deg"], projection, radial_k, control["marks_px"])
            self.assertLess(np.sqrt(np.mean(np.square(err))), 3.8)
            if control["frame"] == 900:
                # The seam between the two equal plates is clearest from behind.
                seam = image(reference, projection, radial_k)
                self.assertLess(np.linalg.norm(seam - cal["stack_seam_px_at_frame_900"]), 2)

    def test_pullover_belt_gearing_work_and_contact_torque(self):
        for slug in ("insight-fitness-sh035-pullover", "hammer-strength-plate-loaded-pullover"):
            obs = observation(slug)
            rows = estimate(obs, 20)["poses"]
            upper, lower = np.unwrap(np.deg2rad([
                [r["grip_angle_deg"], r["load_angle_deg"]] for r in rows]), axis=0).T
            gear = np.array([r["cam_belt_arm_px"] / r["load_belt_arm_px"] for r in rows])
            torque = np.array([r["cam_moment_Nm"] for r in rows])
            rise = np.ptp([w["plates"][1] for w in obs["model_source"]["world_m"]])
            predicted_turn = abs(np.diff(upper) @ ((gear[1:] + gear[:-1]) / 2))
            work = abs(np.diff(upper) @ ((torque[1:] + torque[:-1]) / 2))
            self.assertAlmostEqual(predicted_turn / np.ptp(lower), 1, delta=.001)
            self.assertAlmostEqual(work / (20 * 9.80665 * rise), 1, delta=.001)
            for p in rows:
                self.assertAlmostEqual(p["pad_force_kgf"] * p["pad_radius_m"] * 9.80665,
                                       p["cam_moment_Nm"])
                self.assertGreater(p["pad_force_kgf"], 2 * p["equivalent_force_kgf"])
                self.assertNotIn("contact_force_kgf", p)
            obs["model_source"]["world_m"][2]["arm_pad"][2] += .02
            with self.assertRaisesRegex(ValueError, "rotate together"):
                estimate(obs)

    def test_insight_pullover_belt_tangent_and_grip_in_source_frames(self):
        model = observation("insight-fitness-sh035-pullover")["model_source"]
        cal = model["calibration"]
        camera = cal["projection"]
        err = [np.linalg.norm(project(camera, row["m"]) - row["px"])
               for row in cal["fixed_hardware"].values()]
        self.assertEqual(len(err), 10)
        self.assertLess(np.mean(np.square(err)) ** .5, 1.74)
        tips = []
        a = math.radians(cal["horn_above_horizontal_at_g060_deg"])
        horn = np.array([math.cos(a), math.sin(a), 0])
        offset = np.array([-math.sin(a), math.cos(a), 0])
        center = (horn * cal["plate_center_along_horn_m"] +
                  offset * cal["horn_offset_from_load_axle_m"])
        for p, row in zip(model["world_m"], cal["poses"], strict=True):
            cam = np.array(p["cam_pivot"])
            grip = cam + clockwise(-row["cam_deg"]).apply(cal["bar_offset_m"])
            plates = p["pivot"] + clockwise(-row["load_deg"]).apply(center)
            np.testing.assert_allclose(p["grip"], grip, atol=6e-6)
            np.testing.assert_allclose(p["plates"], plates, atol=9e-6)
            start = project(camera, p["belt_load"])
            line = project(camera, p["belt_cam"]) - start
            normal = np.array([line[1], -line[0]]) / np.linalg.norm(line)
            errors = (np.array(row["marks_px"]["belt"]) - start) @ normal
            np.testing.assert_allclose(errors, 0, atol=.01)
            # The bar tip and label occupy different rows of a rolling-shutter image.
            if mark := row["marks_px"].get("front_grip_tip"):
                tip = cam + clockwise(-mark["cam_deg_at_row"]).apply(cal["front_grip_tip_offset_m"])
                tips.append(np.linalg.norm(project(camera, tip) - mark["px"]))
        self.assertEqual(len(tips), 9)
        self.assertLess(max(tips), 3)
        self.assertLess(max(abs(r["dh_ds"] / r["static"] - 1) for r in cal["work_intervals"]), .048)

    def test_hammer_pullover_disc_position_and_strap_in_the_source_camera(self):
        model = observation("hammer-strength-plate-loaded-pullover")["model_source"]
        cal = model["calibration"]
        camera = cal["projection"]
        refs = {k: np.array(v) for k, v in cal["reference_m"].items()}
        pivot = refs["pivot"]
        fixed = [project(camera, refs[k]) - p for k, p in cal["static_px"].items()]
        self.assertLess(np.mean(np.square(fixed)) ** .5, .9)
        # Check the two wrap circles and the centre of one disc seated against the ring.
        axis = refs["horn_tip"] - refs["ring"]
        center = refs["ring"] + axis / np.linalg.norm(axis) * cal["disc_thickness_m"] / 2
        for p, upper, lower in zip(model["world_m"], cal["arm_deg"], cal["load_deg"], strict=True):
            cam, load = clockwise(-upper), clockwise(-lower)
            np.testing.assert_allclose(p["plates"], pivot + load.apply(center - pivot), atol=2e-7)
            np.testing.assert_allclose(p["grip"], cam.apply(refs["grip"]), atol=2e-7)
            np.testing.assert_allclose(p["arm_pad"], cam.apply(refs["arm_pad"]), atol=2e-7)
            circles = [(cam.apply(refs["cam_offset"]), "belt_cam", "cam_radius_m"),
                       (pivot + load.apply(refs["spacer"] - pivot), "belt_load", "spacer_radius_m")]
            line = np.subtract(p["belt_cam"], p["belt_load"])[:2]
            for origin, key, radius in circles:
                arm = (p[key] - origin)[:2]
                self.assertAlmostEqual(arm @ line, 0, delta=2e-7)
                self.assertAlmostEqual(np.linalg.norm(arm), cal[radius] + cal["belt_thickness_m"] / 2,
                                       delta=2e-7)
        errors = []
        for control in cal["controls"]:
            for name, mark in control["marks_px"].items():
                if name in ("sticker", "S_near", "S_far"):
                    xyz = pivot + clockwise(-control["load_deg"]).apply(refs[name] - pivot)
                else:
                    xyz = clockwise(-control["arm_deg"]).apply(refs[name])
                uv = project(camera, xyz)
                if name in ("camA", "camB"):
                    uv += cal["cam_bolt_offset_px"]
                errors.append(np.linalg.norm(uv - mark))
        self.assertEqual(len(cal["controls"]), 50)
        self.assertLess(max(errors), 5.1)
        self.assertLess(max(abs(r[3] / r[5] - 1) for r in cal["rotation_intervals"]), .032)
        self.assertLess(max(abs(r[5] / r[4] - 1) for r in cal["work_intervals"]), .027)

    def test_crunch_rod_endpoints_and_pads_in_both_static_and_moving_views(self):
        model = observation("hammer-strength-plate-loaded-abdominal-oblique-crunch")["model_source"]
        cal = model["calibration"]
        reference = {k: np.array(v) for k, v in cal["reference_m"].items()}

        def errors(points, projection, marks):
            return [np.linalg.norm(project(projection, points[k]) - mark) for k, mark in marks.items()]

        rows = []
        for i, (world, camera, marks) in enumerate(zip(
                model["world_m"], cal["projection"], cal["marks_px"], strict=True)):
            points = reference.copy()
            for group in cal["groups"]:
                center = reference[group["origin"]]
                rotation = clockwise(group["clockwise_deg"][i])
                for k in group["names"]:
                    points[k] = rotation.apply(reference[k] - center) + center
            for k, value in world.items():
                np.testing.assert_allclose(value, points["roller_mid" if k == "roller" else k], atol=2e-7)
            rows.extend(errors(points, camera, marks))
        self.assertEqual(len(rows), 135)
        self.assertLess(np.mean(np.square(rows)) ** .5, 1.7)
        self.assertLess(max(rows), 4.7)
        for view in cal["controls"]:
            points = reference.copy()
            for k in ("roller", "roller_mid", "roller2"):
                points[k] = reference[k] + view["roller_change_m"]
            err = errors(points, view["projection"], view["marks_px"])
            self.assertLess(np.mean(np.square(err)) ** .5, 3.7)
            self.assertLess(max(err), 9.2)

    def test_preacher_curl_belts_predict_arm_rotation_and_plate_work(self):
        for slug in ("precor-discovery-biceps-curl", "hammer-strength-preacher-curl",
                     "life-fitness-signature-biceps-curl"):
            with self.subTest(slug=slug):
                obs = observation(slug)
                poses = obs["poses"]
                readings = estimate(obs)["poses"]
                # The hand can move across the pulling line as the grips
                # swivel. Only the component along that line does work.
                hands, loads, forces, gearing, angles = [], [], [], [], []
                for p, r in zip(poses, readings, strict=True):
                    hands.append(np.subtract(p["pull_toward"], p["cam_pivot"]))
                    loads.append(np.subtract(p["plates"], p["pivot"]))
                    line = np.subtract(p["pull_toward"], p["grip"])
                    forces.append(r["force_ratio"] * line / np.linalg.norm(line))
                    gearing.append(r["cam_belt_arm_px"] / r["load_belt_arm_px"])
                    angles.append([r["grip_angle_deg"], r["load_angle_deg"]])
                cam, load = np.unwrap(np.deg2rad(angles), axis=0).T
                turns, work = [], []
                for i, (da, dx) in enumerate(zip(np.diff(cam), np.diff(hands, axis=0), strict=True)):
                    turns.append(da * (gearing[i] + gearing[i + 1]) / 2)
                    work.append(dx @ (forces[i] + forces[i + 1]) / 2)
                self.assertGreater(min(work), 0)
                self.assertAlmostEqual(sum(turns) / (load[-1] - load[0]), 1, delta=.03)
                self.assertAlmostEqual(sum(work) / (loads[0][1] - loads[-1][1]), 1, delta=.035)

    def test_signature_curl_parked_yoke_plate_and_belt_tangent(self):
        model = observation("life-fitness-signature-biceps-curl")["model_source"]
        c = model["calibration"]
        refs = c["reference_m"]
        pivot = np.array([*refs["frame"]["lever_pivot"][:2], 0])
        axis = np.subtract(refs["load"]["face"], refs["load"]["inner"])
        edges = disc_edges(refs["load"]["plates"], axis, c["disc_radius_m"], np.linalg.norm(axis))
        poses = dict(zip(c["pose_tiles"], model["world_m"], strict=True))
        marks, limbs, rims = [], [], []
        views = {v["tile"]: v for v in c["views"]}
        for tile, v in views.items():
            camera = v["projection"]
            cam, load, yoke = map(clockwise, v["clockwise_deg"])
            points = dict(refs["frame"])
            points.update({k: cam.apply(x) for k, x in refs["cam"].items()})
            points.update({k: pivot + load.apply(x) for k, x in refs["load"].items()})
            points.update({k: points["pin"] + yoke.apply(x) for k, x in refs["yoke"].items()})
            marks.extend(math.dist(project(camera, points[k]), m) for k, m in v["marks_px"].items())
            rims.extend(silhouette_errors(pivot + load.apply(edges), camera, dict(v["rim_support_px"]), 96))
            if tile not in poses:
                continue
            p = poses[tile]
            for name, mark in zip(("proximal", "joint", "distal"), v["limb_px"], strict=True):
                limbs.append(math.dist(project(camera, p[name]), mark))
            np.testing.assert_allclose(p["plates"], points["plates"], atol=1e-6)
            np.testing.assert_allclose(p["grip"], points["pin"], atol=1e-6)
            hands = (points["hand"] + points["handFar"]) / 2
            np.testing.assert_allclose(p["pull_toward"], hands, atol=1e-6)
            span = np.subtract(p["belt_cam"], p["belt_load"])[:2]
            normal = np.array([span[1], -span[0]]) / np.linalg.norm(span)
            outline = c["cam_outline_m"] @ cam.as_matrix()[:2, :2].T
            depth = (p["belt_cam"][:2] - outline) @ normal
            self.assertAlmostEqual(min(depth), c["belt_offset_m"], delta=1e-6)
            offset = np.subtract(p["belt_load"], points["peg"])[:2] @ normal
            self.assertAlmostEqual(offset, c["belt_offset_m"] + c["lug_radius_m"], delta=1e-6)
        self.assertEqual((len(marks), len(limbs), len(rims)), (132, 36, 119))
        self.assertLess(np.sqrt(np.mean(np.square(marks))), 1.71)
        self.assertLess(max(limbs), 4.1)
        self.assertLess(np.percentile(rims, 95), 2)
        park, start, finish = (np.array(views[t]["clockwise_deg"]) for t in (43, 50, 55))
        self.assertLess(max(abs(park[:2] - start[:2])), .2)
        self.assertGreater(abs(park[2] - start[2]), 85)
        # A separate fit tracking only the disc gives a slightly larger turn.
        tracked = views[50]["plate_only_deg"] - views[55]["plate_only_deg"]
        self.assertAlmostEqual((start[1] - finish[1]) / tracked, 1, delta=.055)

    def test_hammer_curl_stack_tangent_and_free_yoke_in_the_source_camera(self):
        model = observation("hammer-strength-preacher-curl")["model_source"]
        c = model["calibration"]
        stack = c["stack"]
        heights = stack["plate_centres_above_arm_m"]
        height = (45 * heights["45 lb"] + 25 * heights["25 lb"]) / 70
        rows = zip(model["world_m"], c["projection"], c["marks_px"], c["cam_deg"],
                   c["load_deg"], c["grip_caps_m"], strict=True)
        forearms, hands = [], []
        for p, camera, marks, cam, load, cap in rows:
            for name, mark in marks["bolts"].items():
                error = project(camera, c["frame_bolts_m"][name]) - mark
                self.assertLess(np.linalg.norm(error), .15)

            arm = clockwise(-load - stack["arm_lead_deg"])
            mass = p["pivot"] + arm.apply([stack["along_arm_m"], -height, 0])
            np.testing.assert_allclose(mass, p["plates"], atol=2e-6)
            center = np.array(p["cam_pivot"][:2])
            radius = c["radii_m"]["silver_bushing"]
            bushing = center + clockwise(-cam).apply([radius, 0, 0])[:2]
            for key, xyz, tolerance in (
                ("silver_bushing", [*bushing, c["bushing_z_m"]], .3),
                ("clevis", [*p["belt_load"][:2], c["clevis_z_m"]], .3),
                ("yoke_bolt", [*p["grip"][:2], c["yoke_mark_z_m"]], 2.1),
                ("grip_cap", cap, 3.3),
            ):
                if key in marks:
                    self.assertLess(np.linalg.norm(project(camera, xyz) - marks[key]), tolerance)

            # The entire eccentric cam stays on one side of the strap.
            # Its closest point must just touch the offset belt line.
            rotation = clockwise(180 - cam).as_matrix()[:2, :2]
            outline = np.asarray(c["cam_outline_m"]) @ rotation.T + center
            belt = np.subtract(p["belt_cam"], p["belt_load"])[:2]
            dx, dy = belt / np.linalg.norm(belt)
            distances = (outline - p["belt_cam"][:2]) @ [-dy, dx]
            self.assertAlmostEqual(max(distances), -c["belt_offset_m"], delta=2e-6)
            self.assertAlmostEqual(math.dist(cap[:2], p["grip"][:2]),
                                   c["radii_m"]["pin_to_cap_in_plane"], delta=2e-6)
            hands.append(math.dist(p["grip"][:2], p["pull_toward"][:2]))
            forearms.append(math.dist(p["distal"], p["joint"]))
        self.assertLess(np.ptp(hands), 2e-6)
        self.assertLess(np.ptp(forearms), .004)

    def test_precor_cam_and_rotating_grips_in_the_source_camera(self):
        model = observation("precor-discovery-biceps-curl")["model_source"]
        cal = model["calibration"]
        for p, row in zip(model["world_m"], cal["marks_px"], strict=True):
            mount = np.array(p["grip"])
            line = (p["pull_toward"] - mount)[:2]
            cap = mount[:2] + line * cal["grip_cap_radius_m"] / np.linalg.norm(line)
            # The near disc face, the sleeve tip and the centre of mass
            # share an axis, but they project to different pixels.
            face = np.array(p["plates"])
            face[2] += cal["plate_thickness_m"] / 2
            points = dict(p, grip_cap=np.append(cap, cal["grip_cap_z_m"]),
                          face=face, tip=np.append(face[:2], cal["tip_z_m"]))
            for name, tol in (("face", 2), ("tip", 4.5), ("grip", 3), ("grip_cap", 2),
                              ("belt_load", .01), ("belt_cam", .01), ("pull_toward", 6)):
                error = project(cal["projection"], points[name]) - row[name]
                self.assertLess(np.linalg.norm(error), tol, name)
            for name, point in cal["fixed_px"].items():
                self.assertLess(np.linalg.norm(project(cal["projection"], p[name]) - point), 1)

    def test_swivelling_handle_and_near_plate_at_their_own_depths(self):
        obs = observation("steelflex-clpbc-plate-loaded-biceps-curl")
        cal = obs["reconstruction"]
        for i, pose in enumerate(obs["poses"]):
            pivot = np.array(pose["pivot"])
            grip = (pose["grip"] - pivot) / cal["side_view_px_per_mm"]
            disc = (pose["plates"] - pivot) / cal["side_view_px_per_mm"]
            ray = np.subtract(pose["pull_toward"], pose["grip"])
            cap = grip + ray * (cal["handle_cap_radius_mm"] / np.linalg.norm(ray))
            for key, xy, depth in (("handle_cap_px", cap, "near_handle_z_mm"),
                                   ("disc_px", disc, "near_disc_z_mm")):
                uv = project(cal["camera"], np.append(xy, cal[depth])) + cal["shift_px"][i]
                self.assertLess(np.linalg.norm(uv - cal[key][i]), 2.5)

    def test_shared_extension_roller_tracks_the_arm_label_and_shin(self):
        obs = observation("body-solid-glce365-leg-extension")
        cal = obs["reconstruction"]
        initial = None
        for i, pose in enumerate(obs["poses"]):
            pivot = np.array(pose["pivot"])
            roller = (pose["grip"] - pivot) / cal["side_view_px_per_mm"]
            angle = math.degrees(math.atan2(roller[1], roller[0]))
            if initial is None:
                initial = angle
            # The rectified image uses Y down. The label is much sharper than
            # the moving foam cap in this clip, especially at mid-stroke.
            label = clockwise(initial - angle).apply(cal["label_local_mm"])
            self.assertLess(np.linalg.norm(project(cal["camera"], label) - cal["label_px"][i]), .5)
            cap = project(cal["camera"], np.append(roller, cal["near_roller_z_mm"]))
            self.assertLess(np.linalg.norm(cap - cal["roller_cap_px"][i]), 10)
            for name, key in (("joint", "knee_px"), ("proximal", "thigh_px"), ("distal", "shin_px")):
                xy = (pose[name] - pivot) / cal["side_view_px_per_mm"]
                uv = project(cal["camera"], np.append(xy, cal["leg_z_mm"]))
                self.assertLess(np.linalg.norm(uv - cal[key][i]), .15)

    def test_precor_presses_match_the_other_arm_and_loaded_rest(self):
        for variant in ("chest", "incline", "shoulder"):
            with self.subTest(press=variant):
                obs = observation(f"precor-discovery-{variant}-press")
                model = obs["model_source"]
                cal = model["calibration"]
                ref = cal["reference_m"]
                first = model["world_m"][0]
                np.testing.assert_allclose(first["grip"], ref["hand"], atol=1e-6)
                np.testing.assert_allclose(first["plates"], ref["plates"], atol=1e-6)
                for key, mark in cal["front_marks_px"].items():
                    projected = project(cal["front_projection"], ref[key])
                    self.assertLess(np.linalg.norm(projected - mark), 5)

                # The same geometry must fit the independently moving opposite
                # lever. The second projection includes the mirror transform.
                other = cal["other_projection"]
                self.assertEqual(len(cal["other_marks_px"]), len(model["world_m"]))
                for angle, marks in zip(cal["other_clockwise_deg"], cal["other_marks_px"], strict=True):
                    for key in ("plates", "hand", "cap", "bend"):
                        projected = project(other, clockwise(angle).apply(ref[key]))
                        self.assertLess(np.linalg.norm(projected - marks[key]), 3.2 if key == "plates" else 7)

    def test_dy_row_rear_shafts_other_arm_and_loading_view(self):
        cal = observation("hammer-strength-iso-lateral-d-y-row")["model_source"]["calibration"]
        errors = []
        lines = [(cal["projection"][-1], cal["shaft_line_px"])]
        for control in cal["controls"]:
            camera = control["projection"]
            if "shaft_line_px" in control:
                lines.append((camera, control["shaft_line_px"]))
            for name, mark in control["marks_px"].items():
                point = cal["reference_m"][name]
                if name in cal["rotating"]:
                    point = clockwise(control["clockwise_deg"]).apply(point)
                errors.append(np.linalg.norm(project(camera, point) - mark))
        self.assertEqual(len(errors), 40)
        self.assertLess(np.sqrt(np.mean(np.square(errors))), 5.1)
        self.assertLess(max(errors), 13)
        # The shaft is exposed in the two rear views. Its ends are
        # obscured, so compare perpendicular distances to the visible line.
        self.assertEqual(len(lines), 4)
        for camera, marks in lines:
            origin = project(camera, [0, 0, 0])
            dx, dy = project(camera, [0, 0, .1]) - origin
            normal = np.array([dy, -dx]) / math.hypot(dx, dy)
            self.assertLess(np.max(np.abs((marks - origin) @ normal)), 2)

    def test_lever_controls_in_the_source_cameras(self):
        # Sweep, yaw, and (number of marks, maximum RMS in pixels) for
        # the profiled arm alone and for all views of both arms.
        pulls = {
            "hammer-strength-iso-lateral-high-row": (60, 26, (96, 2.4), (261, 2.6)),
            "hammer-strength-iso-lateral-low-row": (43.75, 15, (90, 3.1), (138, 2.8)),
            "hammer-strength-iso-lateral-wide-pulldown": (48.43, 10, (109, 2.4), (169, 4.1)),
        }
        # Sweep, shaft yaw, setup poses, video controls and independent drawing views.
        row_views = (("plan", 6, .6), ("photo", 14, 2.7), ("oblique", 9, 1.6))
        signature = {
            "hammer-strength-iso-lateral-front-lat-pulldown": (
                73.05, 0, 0, (134, 2.3), (("assemblies", 16, .6),)
            ),
            "hammer-strength-iso-lateral-decline-press": (
                -36.84, 22, 0, (256, 2.3), (("assemblies", 21, 3.7),)
            ),
            "hammer-strength-iso-lateral-horizontal-bench-press": (
                -39.27, 0, 0, (121, 3.41), (("assemblies", 10, .12),)
            ),
            "technogym-pure-hip-thrust": (
                31.20, 0, 0, (148, 1.2), (("photo", 17, 3.6),)
            ),
            "hammer-strength-plate-loaded-lateral-raise": (
                112.41, 7, 0, (144, 1.7), (("photo", 24, 1.95),)
            ),
            "life-fitness-signature-high-row": (
                52.74, 26, 4, (127, 3.2), (("plan", 9, .71), ("photo", 12, 4.5))
            ),
            "life-fitness-signature-front-pulldown": (
                72.26, .34, 4, (161, 2.4),
                (("plan", 9, 2.4), ("photo", 9, 3.3), ("rest", 4, .55)),
            ),
            "life-fitness-signature-shoulder-press": (
                31.42, -15.64, 0, (185, 2.3),
                (("plan", 11, 2.2), ("photo", 8, 5.1), ("illustration", 8, 5.5)),
            ),
            "life-fitness-signature-incline-press": (
                29.50, -24.13, 0, (115, 2.1),
                (("plan", 10, 2.6), ("photo", 9, 2.8), ("illustration", 19, 1.9)),
            ),
            "life-fitness-signature-decline-chest-press": (
                29.64, -22.04, 0, (182, 2.2),
                (("plan", 7, 7.1), ("photo", 11, 3.7), ("assemblies", 22, 2.7)),
            ),
            "life-fitness-signature-row": (51.12, -11.46, 3, (170, 2.7), row_views),
            "life-fitness-signature-row-neutral": (45.25, -11.46, 1, (170, 2.7), row_views),
            # The dip moves clockwise. The floor plan is less accurate than
            # the exploded arm drawings, particularly at the rear tube cap.
            "life-fitness-signature-seated-dip": (
                -27.50, 0, 1, (108, 3.5),
                (("plan", 11, 7.3), ("assemblies", 33, 3.5), ("photo", 15, 6.8)),
            ),
        }
        machines = [
            "technogym-pure-t-bar-row",
            "hammer-strength-plate-loaded-t-bar-row",
            "gymleco-044-v-squat",
            "gymleco-044-hack-squat",
            "gymleco-115-t-bar-row",
            "gymleco-116-incline-t-bar-row-wide",
            "gymleco-116-incline-t-bar-row-narrow",
            "matrix-magnum-pendulum-squat",
            "gymleco-055-dip-press",
            "panatta-1fw140-dips-press",
            "precor-discovery-leg-extension",
            "precor-discovery-leg-curl",
            "precor-discovery-seated-dip",
            "precor-discovery-calf-raise",
            "precor-icarian-seated-calf",
            "precor-discovery-pulldown-neutral",
            "precor-discovery-pulldown-wide",
            "precor-discovery-seated-row-neutral",
            "precor-discovery-seated-row-wide",
            "precor-discovery-low-row-neutral",
            "precor-discovery-low-row-wide",
            "precor-discovery-chest-press",
            "precor-discovery-incline-press",
            "precor-discovery-shoulder-press",
            "precor-icarian-incline-lever-row",
            "temple-of-gainz-seated-dip-longitudinal",
            "temple-of-gainz-seated-dip-transverse",
            "matrix-magnum-seated-calf",
            "technogym-pure-strength-seated-calf",
            "hammer-strength-ground-base-combo-incline",
            "hammer-strength-ground-base-combo-incline-high-row",
            "hammer-strength-ground-base-multi-squat",
            "hammer-strength-ground-base-multi-squat-row",
            "hammer-strength-plate-loaded-seated-shrug",
            "hammer-strength-plate-loaded-standing-shrug",
            "hammer-strength-plate-loaded-seated-calf",
            "hammer-strength-plate-loaded-gripper",
            "hammer-strength-plate-loaded-tibia-dorsi-flexion",
            "hammer-strength-plate-loaded-4-way-neck-extension",
            "hammer-strength-ground-base-squat-high-pull",
            "hammer-strength-ground-base-squat-high-pull-one-arm-pull",
            "hammer-strength-ground-base-squat-lunge",
            "hammer-strength-iso-lateral-leg-extension-two-horn",
            "hammer-strength-iso-lateral-incline-press",
            "hammer-strength-iso-lateral-kneeling-leg-curl",
            "hammer-strength-iso-lateral-d-y-row",
            "hammer-strength-iso-lateral-chest-back",
            "hammer-strength-iso-lateral-chest-back-press",
            *pulls,
            *signature,
            "steelflex-pl2500-leg-extension",
            "steelflex-pl2500-seated-leg-curl",
            "steelflex-plle-leg-extension",
            "steelflex-pllc-prone-leg-curl",
        ]
        for slug in machines:
            with self.subTest(machine=slug):
                model = observation(slug)["model_source"]
                cal = model["calibration"]
                reference = cal.get("reference_m") or cal.get("horizontal_m") or cal["rest_m"]
                moving = cal.get("rotating", reference)
                angles = cal.get("clockwise_deg") or cal["angles_deg"]
                if slug == "panatta-1fw140-dips-press":
                    angles = np.negative(angles)
                cameras = np.array(cal["projection"])
                errors = []
                first = model["world_m"][0]
                for i, (angle, pose, marks) in enumerate(zip(
                    angles, model["world_m"], cal["marks_px"], strict=True
                )):
                    camera = cameras if cameras.ndim == 2 else cameras[i]
                    # The calculation must use the same angles as the camera fit.
                    for key in ("plates", "grip"):
                        expected = clockwise(angle - angles[0]).apply(first[key])
                        np.testing.assert_allclose(pose[key], expected, atol=3e-6)
                    if "secondary_plates" in first:
                        expected = clockwise(angle - angles[0]).apply(first["secondary_plates"])
                        np.testing.assert_allclose(pose["secondary_plates"], expected, atol=3e-6)
                    for key, mark in marks.items():
                        if key in moving:
                            point = clockwise(angle).apply(reference[key])
                        elif key in cal.get("pad_offsets_m", {}):
                            pad = clockwise(cal["pad_clockwise_deg"][i])
                            point = pose["grip"] + pad.apply(cal["pad_offsets_m"][key])
                        elif key in reference:
                            point = reference[key]
                        elif key in pose:
                            point = pose[key]
                        else:
                            # A bounding box or silhouette is not a projected 3D point.
                            continue
                        image = project(camera, point)
                        if "radial_k" in cal:
                            delta = image - [960, 540]
                            image += delta * cal["radial_k"] * (delta @ delta) / 1e6
                        errors.append(np.linalg.norm(image - mark))
                self.assertGreaterEqual(len(errors), len(angles))
                rms = np.sqrt(np.mean(np.square(errors)))
                if slug.startswith("gymleco-044-"):
                    hack = slug.endswith("hack-squat")
                    self.assertEqual(len(errors), 36 if hack else 40)
                    self.assertLess(rms, 1.8 if hack else 3.6)
                    self.assertLess(max(errors), 3.6 if hack else 8.9)
                    self.assertGreater(angles[0] - angles[-1], 25)
                    for pose, angle in zip(model["world_m"], angles, strict=True):
                        for k in ("plates", "secondary_plates", "grip"):
                            ref = reference[cal["contact"] if k == "grip" else k]
                            np.testing.assert_allclose(pose[k], clockwise(angle).apply(ref), atol=2e-6)
                    # Loaded upper sleeves in the independent camera.
                    upper = [row for row in cal["controls"] if "upper" in row["marks_px"]]
                    self.assertEqual(len(upper), 2)
                    for row in upper:
                        rotation = clockwise(row["clockwise_deg"])
                        centre = project(row["projection"], rotation.apply(reference["upper"]))
                        self.assertLess(np.linalg.norm(centre - row["marks_px"]["upper"]), 6)
                    self.assertGreater(math.dist(reference["tip"], reference["plates"]), .2)
                    self.assertGreater(math.dist(reference["ut"], reference["secondary_plates"]), .2)
                elif slug.startswith("gymleco-116-"):
                    wide = slug.endswith("-wide")
                    self.assertEqual(len(errors), 58 if wide else 78)
                    self.assertLess(rms, 3.1 if wide else 4.1)
                    self.assertLess(max(errors), 7.5 if wide else 16)
                    centre = np.mean([reference["ring"], reference["face"]], axis=0)
                    np.testing.assert_allclose(centre, reference["plates"], atol=1e-6)
                    self.assertAlmostEqual(
                        np.linalg.norm(np.subtract(reference["face"], reference["ring"])),
                        cal["plate_thickness_m"] * cal["disc_count"], places=6,
                    )
                    # The grips share the beam. The contact depends on where
                    # the lifter holds it, and the parking hook is above reach.
                    self.assertLess(angles[-1], -31)
                    self.assertGreater(angles[0], cal["controls"]["clockwise_deg"][0] + 3)
                    for pose, angle in zip(model["world_m"], angles, strict=True):
                        np.testing.assert_allclose(
                            pose["grip"], clockwise(angle).apply(reference[cal["contact"]]), atol=2e-6,
                        )
                        np.testing.assert_allclose(pose["plates"], clockwise(angle).apply(centre), atol=2e-6)
                elif slug == "gymleco-115-t-bar-row":
                    self.assertEqual(len(errors), 22)
                    self.assertLess(rms, 2.3)
                    self.assertLess(max(errors), 4.6)
                    centre = np.mean([reference["face"], reference["hub"]], axis=0)
                    np.testing.assert_allclose(centre, reference["plates"], atol=1e-6)
                    self.assertGreater(np.linalg.norm(centre - reference["tip"]), .29)
                    self.assertTrue(observation(slug)["poses"][0]["setup_only"])
                    self.assertLess(angles[0], 1)
                    self.assertGreater(angles[-1] - angles[0], 32)
                    for field, limit in (("controls", 7.3), ("pickup", 3)):
                        checks = cal[field]
                        for angle, camera, marks in zip(
                            checks["clockwise_deg"], checks["projection"], checks["marks_px"], strict=True
                        ):
                            delta = []
                            for name, mark in marks.items():
                                xyz = reference[name]
                                if name in moving:
                                    xyz = clockwise(angle).apply(xyz)
                                delta.append(np.linalg.norm(project(np.array(camera), xyz) - mark))
                            self.assertLess(np.sqrt(np.mean(np.square(delta))), limit)
                elif slug.endswith("-one-arm-pull"):
                    # The 1920 px release close-up includes the hand wrapped
                    # around the bar and a second, smaller plate outside it.
                    self.assertGreaterEqual(len(errors), 83)
                    self.assertLess(rms, 5.3)
                    self.assertLess(max(errors), 18)
                elif "-iso-lateral-chest-back" in slug:
                    press = slug.endswith("-press")
                    self.assertEqual(len(errors), 39 if press else 60)
                    self.assertLess(rms, 4.6 if press else 3.9)
                    self.assertLess(max(errors), 14 if press else 11)
                    self.assertAlmostEqual(angles[0], 43, delta=.3)
                    self.assertAlmostEqual(angles[-1], 1.55 if press else -42.5, delta=.1)
                    # The same shaft and working hub serve two distinct contacts.
                    self.assertEqual(cal["contact"], "press" if press else "pull")
                    mid = np.mean([reference["inner"], reference["face"]], axis=0)
                    np.testing.assert_allclose(mid, reference["plates"], atol=1e-6)
                    self.assertGreater(math.dist(reference["tip"], mid), .15)
                    for pose, angle in zip(model["world_m"], angles, strict=True):
                        for k in ("plates", "grip"):
                            ref = reference[cal["contact"] if k == "grip" else k]
                            np.testing.assert_allclose(pose[k], clockwise(angle).apply(ref), atol=2e-6)
                    if not press:
                        photos = observation(slug)["poses"]
                        self.assertTrue(photos[0]["unoccupied"])
                        self.assertEqual([i for i, p in enumerate(photos) if p.get("setup_only")],
                                         [1, 2, 3, 4])
                elif slug in pulls:
                    sweep, yaw, main, all_views = pulls[slug]
                    self.assertTrue(observation(slug)["poses"][0]["unoccupied"])
                    self.assertAlmostEqual(angles[0] - angles[-1], sweep, delta=.2)
                    self.assertAlmostEqual(cal["yaw_deg"], yaw, delta=.2)
                    self.assertEqual(len(errors), main[0])
                    self.assertLess(rms, main[1])
                    if slug.endswith("-high-row"):
                        mid = np.mean([reference["face"], reference["inner"]], axis=0)
                        self.assertGreater(math.dist(reference["button"], mid), .1)
                        self.assertGreater(math.dist(reference["tip"], mid), .24)
                    else:
                        wide = slug.endswith("-wide-pulldown")
                        if wide:
                            self.assertEqual(observation(slug)["axle_inclination"]["degrees"], 10)
                        discs = [45, 25 if wide else 10]
                        self.assertEqual(cal["assumed_disc_lb"], discs)
                        mid = np.average([reference["big"], reference["small"]], weights=discs, axis=0)
                        self.assertGreater(math.dist(reference["tip"], mid), .149 if wide else .18)
                    np.testing.assert_allclose(reference["plates"], mid, atol=1e-6)
                    # The other arm exposes the hub and chrome pin.
                    errors.extend(camera_errors(cal, cal["controls"]))
                    self.assertEqual(len(errors), all_views[0])
                    self.assertLess(np.sqrt(np.mean(np.square(errors))), all_views[1])
                elif slug in signature:
                    sweep, yaw, setup, video, views = signature[slug]
                    self.assertAlmostEqual(angles[0] - angles[-1], sweep, delta=.1)
                    self.assertAlmostEqual(cal["yaw_deg"], yaw, delta=.1)
                    self.assertEqual([i for i, p in enumerate(observation(slug)["poses"])
                                      if p.get("setup_only")], list(range(setup)))
                    if "handP" in reference:
                        key = "handN" if slug.endswith("-neutral") else "handP"
                        self.assertEqual(reference["grip"], reference[key])
                        self.assertAlmostEqual(math.dist(reference["plates"], reference["tip"]),
                                               .197, delta=.005)
                    elif "rim0" in reference:
                        if slug == "life-fitness-signature-front-pulldown":
                            endpoints, inset = (2404, 2566), .233
                            self.assertAlmostEqual(cal["rest"][0]["clockwise_deg"], angles[0], delta=.6)
                        elif slug == "life-fitness-signature-shoulder-press":
                            endpoints, inset = (1791, 2200), .215
                            parked, first_peak = (
                                next(v["clockwise_deg"] for v in cal["controls"] if v["frame"] == f)
                                for f in (1712, 1883)
                            )
                            self.assertAlmostEqual(parked, angles[0], delta=.25)
                            self.assertAlmostEqual(first_peak, angles[-1], delta=.7)
                        elif slug in ("life-fitness-signature-incline-press",
                                      "life-fitness-signature-decline-chest-press"):
                            if slug.endswith("incline-press"):
                                endpoints, inset, count, limit = (2402, 2487), .209, 37, 7.1
                            else:
                                endpoints, inset, count, limit = (2302, 2378), .193, 31, 8.4
                                # The bearings are cropped during the working set.
                                # Check it against the earlier loaded stop.
                                parked = next(v for v in cal["controls"]
                                              if v["frame"] == 1820 and "axis" in v["marks_px"])
                                self.assertAlmostEqual(parked["clockwise_deg"], angles[0], delta=.5)
                            self.assertNotIn("storageTip", cal["rotating"])
                            self.assertNotIn("lowTip", cal["rotating"])
                            rim = disc_edge_errors(cal)
                            self.assertEqual(len(rim), count)
                            self.assertLess(np.median(rim), 1.9)
                            self.assertLess(max(rim), limit)
                        else:
                            self.fail(f"Missing disc controls for {slug}")
                        self.assertEqual((cal["frame"][0], cal["frame"][-1]), endpoints)
                        corners = [reference[f"rim{i}"] for i in range(12)]
                        np.testing.assert_allclose(np.mean(corners, axis=0), reference["face"], atol=1e-6)
                        for point in corners:
                            self.assertAlmostEqual(math.dist(point, reference["face"]),
                                                   cal["disc_radius_m"], delta=1e-6)
                        self.assertAlmostEqual(math.dist(reference["plates"], reference["tip"]),
                                               inset, delta=.002)
                    elif slug == "hammer-strength-iso-lateral-front-lat-pulldown":
                        self.assertTrue(observation(slug)["poses"][0]["unoccupied"])
                        self.assertEqual(cal["frame"][:2], [116, 603])
                        self.assertEqual(cal["frame"][-1], 630)
                        self.assertEqual(observation(slug)["axle_inclination"]["degrees"], 10)
                        self.assertNotIn("store", moving)
                        self.assertAlmostEqual(math.dist(reference["plates"], reference["tip"]),
                                               .199, delta=.002)
                        # The loaded and empty rest angles agree. The user
                        # reverses well before that stop on the next rep.
                        for view in cal["controls"]:
                            if view["frame"] == 739:
                                self.assertAlmostEqual(view["clockwise_deg"], angles[0], delta=.4)
                        self.assertAlmostEqual(angles[0] - angles[1], 7.74, delta=.1)
                        rim = lever_rim_errors(cal)
                        self.assertEqual(len(rim), 837)
                        self.assertLess(np.median(rim), .8)
                        self.assertLess(np.percentile(rim, 95), 2.4)
                    elif slug == "hammer-strength-iso-lateral-decline-press":
                        self.assertTrue(observation(slug)["poses"][0]["unoccupied"])
                        self.assertEqual(cal["frame"][0:2], [110, 602])
                        self.assertEqual(cal["frame"][-2:], [620, 512])
                        self.assertEqual(cal["assumed_disc_lb"], [45, 45])
                        # The bearing is centred between the two through
                        # bolts. The other hole is behind the bearing.
                        mid = np.mean([reference["fwd"], reference["aft"]], axis=0)
                        np.testing.assert_allclose(mid[:2], [0, 0], atol=1e-6)
                        self.assertGreater(reference["spare"][0], reference["aft"][0])
                        self.assertAlmostEqual(math.dist(reference["plates"], reference["tip"]),
                                               .184, delta=.002)
                        rim = lever_rim_errors(cal)
                        self.assertEqual(len(rim), 1300)
                        self.assertLess(np.median(rim), .8)
                        self.assertLess(np.percentile(rim, 95), 4.8)
                    elif slug.endswith("horizontal-bench-press"):
                        self.assertEqual((cal["frame"][0], cal["frame"][-1]), (386, 400))
                        self.assertEqual(observation(slug)["axle_inclination"]["degrees"], 20)
                        self.assertNotIn("storage", moving)
                        self.assertAlmostEqual(math.dist(reference["plates"], reference["tip"]),
                                               .207, delta=.002)
                        for view in cal["controls"]:
                            if view["frame"] == 80:
                                self.assertAlmostEqual(view["clockwise_deg"], angles[0], delta=.7)
                        rim = lever_rim_errors(cal)
                        self.assertEqual(len(rim), 635)
                        self.assertLess(np.median(rim), .8)
                        self.assertLess(np.percentile(rim, 95), 3.3)
                    elif slug == "technogym-pure-hip-thrust":
                        self.assertTrue(observation(slug)["mount_only"])
                        self.assertEqual((cal["frame"][0], cal["frame"][-1]), (696, 718))
                        self.assertAlmostEqual(math.hypot(*reference["grip"][:2]), .659, delta=.002)
                        # The half-metre depth difference is lost in a direct
                        # reading of the oblique view of the loaded stroke.
                        self.assertAlmostEqual(reference["plates"][2] - reference["grip"][2],
                                               .507, delta=.003)
                        np.testing.assert_allclose(
                            reference["grip"], np.mean([reference["near"], reference["outer"]], axis=0),
                            atol=1e-6,
                        )
                    elif slug.endswith("lateral-raise"):
                        self.assertEqual((cal["frame"][0], cal["frame"][-1]), (376, 414))
                        self.assertAlmostEqual(math.dist(reference["plates"], reference["tip"]),
                                               .135, delta=.002)
                        self.assertAlmostEqual(math.hypot(*reference["grip"][:2]), .294, delta=.003)
                        design = cal["nominal"]
                        drawing = camera_errors(design, design["views"])
                        self.assertEqual(len(drawing), 31)
                        self.assertLess(np.sqrt(np.mean(np.square(drawing))), .16)
                        # The full lift comes from the side shot. The front
                        # shot begins after the pad has already moved.
                        for cam, pose, marks in zip(cameras, model["world_m"],
                                                    cal["limb_marks_px"], strict=True):
                            for key, target in marks.items():
                                self.assertLess(math.dist(project(cam, pose[key]), target), 8)
                            self.assertAlmostEqual(math.dist(pose["joint"], pose["distal"]),
                                                   .273, delta=.002)
                    elif slug.endswith("seated-dip"):
                        self.assertEqual(cal["frame"][0], 1700)
                        self.assertAlmostEqual(math.dist(reference["plates"], reference["tip"]),
                                               .209, delta=.005)
                        self.assertAlmostEqual(math.hypot(*reference["grip"][:2]), .786, delta=.006)
                    else:
                        self.assertGreater(math.dist(reference["plates"], reference["tip"]), .23)
                    mid = np.mean([reference["face"], reference["inner"]], axis=0)
                    np.testing.assert_allclose(reference["plates"], mid, atol=1e-6)
                    for angle, pose in zip(angles, model["world_m"], strict=True):
                        for k in ("plates", "grip"):
                            np.testing.assert_allclose(
                                pose[k], clockwise(angle).apply(reference[k]), atol=2e-6
                            )
                    errors.extend(camera_errors(cal, cal["controls"]))
                    self.assertEqual(len(errors), video[0])
                    self.assertLess(np.sqrt(np.mean(np.square(errors))), video[1])
                    for source, count, limit in views:
                        residuals = camera_errors(cal, cal[source])
                        self.assertEqual(len(residuals), count)
                        self.assertLess(np.sqrt(np.mean(np.square(residuals))), limit)
                elif slug.endswith("-d-y-row"):
                    self.assertEqual(len(errors), 86)
                    self.assertLess(rms, 4)
                    self.assertLess(max(errors), 11)
                    # Several shots show the end cap clearly. On this horn
                    # the centre of mass sits inside the second large disc.
                    centre = np.average(
                        [reference[k] for k in ("inner", "first", "outer")],
                        axis=0, weights=cal["assumed_disc_lb"],
                    )
                    np.testing.assert_allclose(centre, reference["plates"], atol=1e-6)
                    self.assertGreater(np.linalg.norm(centre - reference["tip"]), .14)
                    self.assertGreater(angles[0] - angles[1], 8)
                    self.assertLess(angles[-2] - angles[-1], 1.2)
                elif "-ground-base-multi-squat" in slug:
                    self.assertGreaterEqual(len(errors), 63)
                    self.assertLess(rms, 3.8)
                    self.assertLess(max(errors), 11.5)
                elif slug.endswith("-shrug"):
                    self.assertEqual(len(errors), 63)
                    self.assertLess(rms, 5 if "standing" in slug else 4)
                    self.assertLess(max(errors), 15)
                    # Two plates sit flush against the collar. The long
                    # exposed end of the sleeve constrains orientation.
                    centre = (np.array(reference["collar"]) + reference["face"]) / 2
                    np.testing.assert_allclose(first["plates"], centre, atol=1e-6)
                    np.testing.assert_allclose(first["grip"], reference["hand"], atol=1e-6)
                    self.assertGreater(np.linalg.norm(centre - reference["tip"]), .12)
                elif slug.endswith("-ground-base-squat-lunge"):
                    # Near and far caps are both measured across the moving
                    # camera. Check the hub at the middle of the disc as well.
                    self.assertEqual(len(errors), 95)
                    self.assertLess(rms, 4.5)
                    self.assertLess(max(errors), 10)
                    middle = (np.array(reference["inner_face"]) + reference["outer_face"]) / 2
                    np.testing.assert_allclose(first["plates"], middle, atol=1e-6)
                elif slug.endswith("-gripper"):
                    self.assertEqual(len(errors), 89)
                    self.assertLess(rms, 4.3)
                    self.assertLess(max(errors), 21)
                    # The forward-facing sleeve adds leverage as the stack
                    # grows. The recorded disc rests against the collar.
                    middle = np.mean([reference["collar"], reference["face"]], axis=0)
                    np.testing.assert_allclose(middle, reference["plates"], atol=1e-6)
                    self.assertNotIn("tnear", moving)
                    self.assertIn("near", moving)
                    self.assertAlmostEqual(max(cal["front_clockwise_deg"]), angles[-1], delta=.5)
                elif slug.endswith("-neck-extension"):
                    self.assertEqual(len(errors), 165)
                    self.assertLess(rms, 3.6)
                    self.assertLess(max(errors), 15)
                    self.assertGreater(angles[0] - angles[1], 30)
                    self.assertAlmostEqual(angles[2], cal["control_clockwise_deg"], delta=.2)
                    self.assertGreater(abs(cal["pad_clockwise_deg"][2] -
                                           cal["control_pad_clockwise_deg"]), 4)
                    centre = np.average([reference["inner"], reference["outer"]], axis=0,
                                        weights=cal["assumed_disc_lb"])
                    np.testing.assert_allclose(centre, reference["plates"], atol=1e-6)
                elif slug.endswith("-tibia-dorsi-flexion"):
                    self.assertEqual(len(errors), 96)
                    self.assertLess(rms, 2.5)
                    self.assertLess(max(errors), 9)
                    self.assertGreater(angles[1] - angles[0], 32)
                    self.assertLess(abs(angles[0] - cal["control_clockwise_deg"][0]), 1.5)
                    # The two tilted sleeves share one cradle. Both discs
                    # have exactly the same height and gravitational arm.
                    np.testing.assert_allclose(
                        reference["plates2"], np.array(reference["plates"]) * [1, 1, -1],
                        atol=1e-6,
                    )
                    middle = np.mean([reference["collar"], reference["face"]], axis=0)
                    np.testing.assert_allclose(middle, reference["plates"], atol=1e-6)
                    np.testing.assert_allclose(reference["pad"][:2], reference["grip"][:2])
                else:
                    self.assertLess(rms, 3.0)
                    self.assertLess(max(errors), 12)

    def test_kneeling_curl_hidden_roller_matches_unloaded_views(self):
        obs = observation("hammer-strength-iso-lateral-kneeling-leg-curl")
        model = obs["model_source"]
        cal = model["calibration"]
        reference = cal["reference_m"]
        start = cal["clockwise_deg"][0]
        self.assertTrue(obs["poses"][0]["unoccupied"])
        self.assertNotIn("joint", model["world_m"][0])
        self.assertGreater(start - cal["clockwise_deg"][1], 13)
        # The spindle bolt is hidden by the 25 lb plate in the side lift.
        # The rear view locates its axis at both collars.
        centre = np.mean([reference["rod1"], reference["rod2"]], axis=0)
        np.testing.assert_allclose(centre, reference["grip"], atol=1e-6)
        errors = []
        for camera, marks in zip(cal["empty_projection"], cal["empty_marks_px"], strict=True):
            for key, mark in marks.items():
                point = reference[key]
                if key in cal["rotating"]:
                    point = clockwise(start).apply(point)
                distance = np.linalg.norm(project(camera, point) - mark)
                if key in ("roller", "rod1", "rod2", "tip"):
                    self.assertLess(distance, 5)
                errors.append(distance)
        self.assertEqual(len(errors), 36)
        self.assertLess(np.sqrt(np.mean(np.square(errors))), 3.6)

    def test_seated_calf_restraint_and_moving_seat(self):
        model = observation("hammer-strength-plate-loaded-seated-calf")["model_source"]
        cal = model["calibration"]
        ref = cal["reference_m"]
        self.assertIn("seat_rear", cal["rotating"])
        self.assertNotIn("axis", cal["rotating"])
        # A second angle shows the contact under the pad, hidden behind
        # the outer edge in the side view. Track the same loaded arm.
        errors = []
        for camera, angle, marks in zip(
            cal["oblique_projection"], cal["oblique_clockwise_deg"],
            cal["oblique_marks_px"], strict=True
        ):
            for key, mark in marks.items():
                point = ref[key]
                if key in cal["rotating"]:
                    point = clockwise(angle).apply(point)
                error = np.linalg.norm(project(camera, point) - mark)
                if key in ("axis", "face", "grip"):
                    self.assertLess(error, 10)
                errors.append(error)
        self.assertEqual(len(errors), 135)
        self.assertLess(np.sqrt(np.mean(np.square(errors))), 5.2)

    def test_multi_squat_both_hubs_and_grips_in_the_side_shot(self):
        slug = "hammer-strength-ground-base-multi-squat"
        obs = observation(slug)
        row = observation(slug + "-row")
        self.assertAlmostEqual(obs["secondary_plate_fraction"], 25 / 70)
        self.assertTrue(obs["poses"][0]["unoccupied"])
        self.assertTrue(row["poses"][0]["unoccupied"])
        model = obs["model_source"]
        cal = model["calibration"]
        ref = cal["reference_m"]
        # A larger disc replaces the small upper plate for the row.
        self.assertEqual(ref, row["model_source"]["calibration"]["reference_m"])
        for source, mapping in (
            (model, {"plates": "plates", "secondary_plates": "secondary_plates", "grip": "grip"}),
            (row["model_source"], {"plates": "mass", "grip": "hand"}),
        ):
            for key, name in mapping.items():
                np.testing.assert_allclose(source["world_m"][0][key], ref[name], atol=1e-6)
        # The side cut starts partway up. Its camera must still recover the
        # same assembly as the front view, including the empty upper grips.
        self.assertGreater(cal["side_clockwise_deg"][0], 10)
        errors = []
        for matrix, angle, marks in zip(
            cal["side_projection"], cal["side_clockwise_deg"], cal["side_marks_px"], strict=True
        ):
            for key, xy in marks.items():
                point = clockwise(angle).apply(ref[key])
                errors.append(np.linalg.norm(project(matrix, point) - xy))
        self.assertEqual(len(errors), 70)
        self.assertLess(np.sqrt(np.mean(np.square(errors))), 4)
        self.assertLess(max(errors), 10)

    def test_leg_curl_stationary_bearing_and_roller_path(self):
        model = observation("precor-discovery-leg-curl")["model_source"]
        cal = model["calibration"]
        for end, mark in zip(cal["bearing_ends_m"], cal["bearing_ends_px"], strict=True):
            point = project(cal["projection"], end)
            self.assertLess(np.linalg.norm(point - mark), 1)
        for pose, mark in zip(model["world_m"], cal["roller_estimates_px"], strict=True):
            point = project(cal["projection"], pose["grip"])
            self.assertLess(np.linalg.norm(point - mark), 8)

    def test_opposite_arm_has_its_own_timing(self):
        for slug in ("precor-discovery-leg-extension", "precor-discovery-seated-dip"):
            with self.subTest(slug=slug):
                self.check_opposite_arm(observation(slug)["model_source"]["calibration"])

    def check_opposite_arm(self, cal):
        errors = []
        for deg, row in zip(cal["far_clockwise_deg"], cal["far_marks_px"], strict=True):
            for name, mark in row.items():
                world = clockwise(deg).apply(cal["far_reference_m"][name])
                errors.append(np.linalg.norm(project(cal["projection"], world) - mark))
        self.assertLess(np.sqrt(np.mean(np.square(errors))), 3)
        self.assertLess(max(errors), 7)
        np.testing.assert_allclose(
            cal["far_reference_m"]["plates"],
            np.asarray(cal["reference_m"]["plates"]) * [1, 1, -1],
            atol=1e-6,
        )

    def test_indexed_leg_curl_and_extension_share_one_camera(self):
        camera = None
        for movement in ("seated-leg-curl", "leg-extension"):
            model = observation("body-solid-gcec340-" + movement)["model_source"]
            cal = model["calibration"]
            if camera is not None:
                np.testing.assert_allclose(camera, cal["projection"])
            camera = cal["projection"]
            for pose, marks in zip(model["world_m"], cal["marks_px"], strict=True):
                x, y = pose["grip"][:2]
                k = cal["knob_factor"]
                points = dict(plates=pose["plates"], cap=[x, y, cal["cap_z_m"]],
                              knob=[k * x, k * y, cal["knob_z_m"]])
                for key, mark in marks.items():
                    projected = project(camera, points[key]) + cal["registration_px"]
                    self.assertLess(np.linalg.norm(projected - mark), 4.0)

    def test_jammer_on_stop_and_during_both_lifts(self):
        model = observation("hammer-strength-ground-base-jammer")["model_source"]
        cal = model["calibration"]
        for view in ("stop", "front", "side"):
            camera = cal[view]
            marks = camera["marks_px"]
            if view == "stop":
                angles, marks = [camera["angle_deg"]], [marks]
            else:
                angles = camera["angles_deg"]
            errors = []
            for deg, row in zip(angles, marks, strict=True):
                for name, mark in zip(("plates", "tip", "grip"), row):
                    point = clockwise(deg).apply(cal["reference_m"][name])
                    errors.append(np.linalg.norm(project(camera["projection"], point) - mark))
            self.assertLess(np.mean(errors), 3)
            self.assertLess(max(errors), 9)

    def test_inclined_press_axes_and_distinct_grip_lengths(self):
        ratios = []
        for version in ("bench-press", "shoulder-press", "shoulder-press-short-bracket"):
            obs = observation("hammer-strength-iso-lateral-" + version)
            cal = obs.get("reconstruction") or obs["model_source"]["calibration"]
            axle = cal["axle_dir"]
            ratio = (np.linalg.norm(np.cross(axle, cal["plate_center"])) /
                     np.linalg.norm(np.cross(axle, cal["grip"])))
            ratios.append(ratio)
            for pose in estimate(obs)["poses"]:
                self.assertAlmostEqual(pose["radius_ratio"], ratio, delta=.001)
        self.assertGreater(ratios[2] - ratios[1], .1)

    def test_incline_press_stack_and_hand_from_the_original_3d_fit(self):
        obs = observation("hammer-strength-iso-lateral-incline-press")
        cal = obs["model_source"]["calibration"]
        world = cal["machine_frame"]
        axle = np.array(world["axle_dir"])
        start = np.array(world["axle_point"])
        arm = world["moving_at_stop"]
        # The stack is behind the outer disc face. Use the same two discs
        # even where a three-disc lift supplies the angle of the working arm.
        center = .53 * np.array(arm["sleeve_inner_cap"]) + .47 * np.array(arm["sleeve_cap"])
        palm = .26 * np.array(arm["handle_elbow"]) + .74 * np.array(arm["handle_tip"])
        radius = np.linalg.norm(np.cross(axle, palm - start))
        for deg, pose in zip(cal["clockwise_deg"], estimate(obs)["poses"], strict=True):
            load = Rotation.from_rotvec(-math.radians(deg) * axle).apply(center - start)
            gravity_moment = np.cross(load, [0, 1, 0]) @ axle
            self.assertAlmostEqual(abs(gravity_moment) / radius, pose["force_ratio"], delta=.0001)

    def test_rotary_press_sleeve_and_footboard_marks(self):
        obs = observation("hammer-strength-iso-lateral-leg-press")
        cal = obs["reconstruction"]
        origin, axis = np.asarray(cal["centre_in"]), np.asarray(cal["direction"])
        self.assertAlmostEqual(math.degrees(math.asin(abs(axis[2]))),
                               obs["axle_inclination"]["degrees"], delta=.01)
        errors = []
        for frame in cal["frames"]:
            arm = Rotation.from_rotvec(-math.radians(frame["arm_deg"]) * axis)
            camera = Rotation.from_rotvec(frame["rotation_rad"])
            for key, mark in frame.get("check_px", {}).items():
                world = origin + arm.apply(cal["reference_in"][key] - origin)
                x, y, z = camera.apply(world) + frame["translation_in"]
                uv = np.array([x, y]) * frame["focal_px"] / z + [640, 360]
                errors.append(np.linalg.norm(uv - mark))
        self.assertGreaterEqual(len(errors), 10)
        self.assertLess(max(errors), 6.5)

    def test_leg_extension_outer_hubs_in_both_videos(self):
        cal = observation("hammer-strength-iso-lateral-leg-extension")["reconstruction"]
        g = cal["geometry"]
        toe = math.radians(g["toe_out_deg"])
        # The visible outer face lies 0.75 inches outboard of the mass centre.
        slope = np.array([g["horn_axis_slope_dx_dw"], 1, g["horn_axis_slope_dz_dw"]])
        face = g["loaded_plate_centre_xwz"] + .75 * slope
        for frames in (cal["frames"], cal["comparison"]):
            errors = []
            for frame in frames:
                if "outer_hub_px" not in frame:
                    continue
                arm = Rotation.from_euler("y", -frame["arm_deg_user_right"], degrees=True)
                x, w, z = arm.apply(face)
                world = [x * math.sin(toe) - w * math.cos(toe) - g["half_distance_between_shafts"],
                         x * math.cos(toe) + w * math.sin(toe), z]
                ray = np.array(frame["world_to_camera"]) @ np.subtract(world, frame["centre_in"])
                xy = ray[:2] / ray[2]
                uv = xy * (1 + frame["radial_k1"] * (xy @ xy)) * frame["focal_px"]
                errors.append(np.linalg.norm(uv + frame["principal_point_px"] - frame["outer_hub_px"]))
            self.assertGreaterEqual(len(errors), 3)
            self.assertLess(max(errors), 4.5)
