"""Quasi-static mechanics. Side-view points use image coordinates (y down)."""

from math import asin, atan2, cos, degrees, dist, hypot, isfinite, radians, remainder, sin

from .curves import fit_curve

G = 9.80665
FIELDS = {
    "lever": ("pivot", "plates", "grip"),
    "belt_cam": ("pivot", "plates", "belt_load", "belt_cam", "cam_pivot", "grip"),
    "sled": ("rail_low", "rail_high"),
    "tie_rod": ("pivot", "plates", "grip", "rod_fixed", "rod_arm", "swivel_start", "swivel_end"),
    "linked_lever": ("pivot", "grip", "rod_upper", "lever_pivot", "rod_lower", "plates"),
    "coupled_crank": ("pivot", "plates", "grip", "roller", "crank",
                      "upper_pin", "crank_upper", "crank_lower", "lower_pin"),
}


def vector(start, end):
    return end[0] - start[0], end[1] - start[1]


def direction(start, end):
    dx, dy = vector(start, end)
    if hypot(dx, dy) < 5:
        raise ValueError("Landmarks less than 5 pixels apart cannot establish a direction.")
    return degrees(atan2(dy, dx))


def moment_arm(pivot, start, end):
    """Signed perpendicular distance to the oriented line start -> end."""
    dx, dy = vector(start, end)
    direction(start, end)
    rx, ry = vector(pivot, start)
    return (rx * dy - ry * dx) / hypot(dx, dy)


def tangential_force(tension, cam_arm, grip_radius):
    """Cam output in the input force unit, using a common length unit."""
    if grip_radius <= 0:
        raise ValueError("Grip radius must be positive.")
    return tension * abs(cam_arm) / grip_radius


def _measure(kind, points, rail_3d=None, up="y", secondary_fraction=0):
    if kind == "sled":
        if rail_3d is not None:
            if not isinstance(rail_3d, dict) or not all(
                isinstance(rail_3d.get(key), (tuple, list)) and len(rail_3d[key]) == 3
                and all(type(x) in (float, int) and isfinite(x) for x in rail_3d[key])
                for key in FIELDS["sled"]
            ):
                raise ValueError("Supply both 3D rail supports in metres.")
            low, high = rail_3d["rail_low"], rail_3d["rail_high"]
            vertical = "xyz".index(up[-1])
            rise = (high[vertical] - low[vertical]) * (-1 if up.startswith("-") else 1)
            length = dist(low, high)
            if length <= 0 or rise < 0:
                raise ValueError("Check the direction of the 3D rail landmarks.")
            ratio = rise / length
            result = {"force_ratio": ratio, "rail_inclination_deg": degrees(asin(min(1, ratio)))}
            dx, dy = vector(points["rail_low"], points["rail_high"])
            if hypot(dx, dy) > 0:
                projected = degrees(atan2(-dy, abs(dx)))
                if abs(projected - result["rail_inclination_deg"]) > 0.05:
                    result["projected_rail_inclination_deg"] = projected
            return result
        direction(points["rail_low"], points["rail_high"])
        rise = points["rail_low"][1] - points["rail_high"][1]
        if rise < 0:
            raise ValueError("rail_low must be at or below rail_high.")
        length = dist(points["rail_low"], points["rail_high"])
        return {"rail_inclination_deg": degrees(atan2(rise, abs(points["rail_high"][0] - points["rail_low"][0]))),
                "force_ratio": rise / length}

    pivot, plates, grip = (points[k] for k in ("pivot", "plates", "grip"))
    axis = points.get("cam_pivot", pivot)
    grip_angle = direction(axis, grip)
    load_angle = direction(pivot, plates)
    radius = dist(axis, grip)
    gravity_arm = plates[0] - pivot[0]
    result = {"grip_angle_deg": grip_angle, "load_angle_deg": load_angle,
              "gravity_arm_px": gravity_arm, "grip_radius_px": radius}
    if kind == "lever":
        result.update(radius_ratio=dist(pivot, plates) / radius, force_ratio=abs(gravity_arm) / radius)
        if "secondary_plates" in points:
            secondary = points["secondary_plates"]
            gravity_arm += secondary_fraction * (secondary[0] - plates[0])
            result.update(gravity_arm_px=gravity_arm, force_ratio=abs(gravity_arm) / radius,
                          secondary_plate_fraction=secondary_fraction,
                          secondary_radius_ratio=dist(pivot, secondary) / radius,
                          secondary_load_angle_deg=direction(pivot, secondary))
        if "pull_toward" in points:
            pull_arm = moment_arm(pivot, grip, points["pull_toward"])
            if abs(pull_arm) < 5 or gravity_arm * pull_arm > 0:
                raise ValueError("The pull line must supply an opposing moment about the pivot.")
            result.update(pull_arm_px=pull_arm, force_ratio=-gravity_arm / pull_arm)
    else:
        start, end = points["belt_load"], points["belt_cam"]
        load_arm = moment_arm(pivot, start, end)
        cam_arm = moment_arm(axis, start, end)
        if abs(load_arm) < 5:
            raise ValueError("Load-side belt moment arm is too small to resolve.")
        tension_ratio = -gravity_arm / load_arm
        if tension_ratio < 0:
            raise ValueError("These landmarks would require the belt to push. Check the belt span and pivots.")
        result.update(load_belt_arm_px=load_arm, cam_belt_arm_px=cam_arm,
                      load_radius_px=dist(pivot, plates),
                      tension_per_plate_weight=tension_ratio,
                      force_ratio=tangential_force(tension_ratio, cam_arm, radius))
        if "pull_toward" in points:
            pull_arm = moment_arm(axis, grip, points["pull_toward"])
            if abs(pull_arm) < 5 or cam_arm * pull_arm <= 0:
                raise ValueError("The pull line must supply an opposing moment about the cam pivot.")
            result.update(pull_arm_px=pull_arm, force_ratio=tension_ratio * cam_arm / pull_arm)
    return result


def _points(pose, kind, extra_fields=()):
    if not isinstance(pose, dict):
        raise ValueError("Each pose must contain named landmark coordinates.")
    points = {}
    for field in (*FIELDS[kind], *extra_fields):
        pair = pose.get(field)
        if not (isinstance(pair, (list, tuple)) and len(pair) == 2 and
                all(type(n) in (int, float) and 0 <= n <= 1000 for n in pair)):
            raise ValueError(f"Expected {field} as [x, y] on the 1000-pixel square.")
        points[field] = pair
    return points


def rail_coordinates(pose, point):
    """Along and across the guide, in units of the distance between fixed marks."""
    dx, dy = vector(pose["rail_low"], pose["rail_high"])
    x, y = vector(pose["rail_low"], point)
    squared = dx * dx + dy * dy
    return (x * dx + y * dy) / squared, (y * dx - x * dy) / squared


def _sled_positions(poses, measurements):
    """Check that the pad and loaded hubs travel together on a straight guide."""
    paths = {}
    length = dist(poses[0]["rail_low"], poses[0]["rail_high"])
    for key in ("grip", "plates", "secondary_plates"):
        if key not in poses[0]:
            continue
        along, across = zip(*(rail_coordinates(p, p[key]) for p in poses))
        if any(end <= start for start, end in zip(along, along[1:])):
            raise ValueError(f"Sled {key} must advance up the same rail in lifting order.")
        paths[key] = [s - along[0] for s in along]
        # Allow a few pixels of marking error and modest perspective differences
        # between a near plate and an inboard contact on the same carriage.
        if max(across) - min(across) > max(6 / length, 0.1 * paths[key][-1]):
            raise ValueError(f"Sled {key} must move parallel to the guide.")
        if key != "grip" and any(abs(s - g) > max(6 / length, 0.2 * paths["grip"][-1])
                                 for s, g in zip(paths[key], paths["grip"])):
            raise ValueError(f"Sled {key} and contact must travel together.")
    for m, position in zip(measurements, paths["grip"]):
        m["travel_pct"] = 100 * (position / paths["grip"][-1])


def estimate(observation, plate_kg=None):
    """Estimate contact force magnitude over the observed stroke, ordered start to finish."""
    if plate_kg is not None and (not isfinite(plate_kg) or plate_kg < 0):
        raise ValueError("Plate mass must be finite and nonnegative.")
    if not isinstance(observation, dict):
        raise ValueError("Expected a JSON object.")
    kind = observation.get("mechanism")
    if kind == "unresolved":
        raise ValueError(f"Insufficient evidence. {observation.get('evidence', '')}")
    if not isinstance(kind, str) or kind not in FIELDS:
        raise ValueError("Unknown mechanism.")
    poses = observation.get("poses")
    static_model = bool(observation.get("model_source")) and isinstance(poses, list) and len(poses) == 1
    sweep = observation.get("sweep_deg")
    if sweep is not None and not (static_model and kind == "lever"):
        raise ValueError("A declared sweep is only valid for a single rigid lever model.")
    if static_model and kind == "lever":
        if type(sweep) not in (float, int) or not 1 <= abs(sweep) < 175:
            raise ValueError("A static lever requires an evidenced signed sweep_deg (1 to <175 degrees).")
    if not isinstance(poses, list) or not poses or (len(poses) < 2 and not (static_model and kind in ("lever", "sled"))):
        raise ValueError("Supply at least two poses in movement order.")
    model = observation.get("model_source", {})
    metric_poses = model.get("world_m", [None] * len(poses))
    if len(metric_poses) != len(poses):
        raise ValueError("Each model pose requires its own metric landmarks.")
    extra_fields = tuple(key for key in ("pull_toward", "secondary_plates", "arm_pad")
                         if any(isinstance(pose, dict) and key in pose for pose in poses))
    dual_contact = "arm_pad" in extra_fields
    if dual_contact and (kind != "belt_cam" or "pull_toward" in extra_fields or
                         any(isinstance(p, dict) and "joint" in p for p in poses)):
        raise ValueError("Arm pads require a rigid belt-cam bar without a pull line or joint estimate.")
    secondary_fraction = observation.get("secondary_plate_fraction")
    if "secondary_plates" in extra_fields:
        if kind not in ("lever", "sled") or static_model:
            raise ValueError("Secondary plate stacks require multiple poses of a rigid lever or sled.")
        # All stations on the same straight sled have the same vertical rise.
        if kind == "lever" and (type(secondary_fraction) not in (int, float) or not 0 <= secondary_fraction <= 1):
            raise ValueError("Give the fraction of added mass on the secondary loading station.")
    elif secondary_fraction is not None:
        raise ValueError("A secondary plate fraction needs a second loading station.")
    if "pull_toward" in extra_fields and (kind not in ("lever", "belt_cam") or static_model):
        raise ValueError("Pull lines require multiple poses of a rigid lever or belt cam.")
    if kind == "sled" and (extra_fields or any(isinstance(p, dict) and ("plates" in p or "grip" in p)
                                               for p in poses)):
        extra_fields = ("plates", "grip", *extra_fields)
    points = [_points(p, kind, extra_fields) for p in poses]
    # A swivelling pad can hang freely at the stop. The rigid pin still
    # follows a known arc, even when there is no user force line to measure.
    mount_only = observation.get("mount_only", False)
    if type(mount_only) is not bool or mount_only and (
        kind != "lever" or "pull_toward" in extra_fields or any("joint" in p for p in poses)
    ):
        raise ValueError("mount_only marks a rigid lever pin without a contact line or joint estimate.")
    if kind == "linked_lever":
        from .linkage import linked_lever_profile

        measured, linked_curve = linked_lever_profile(model, points)
    elif kind == "tie_rod":
        from .linkage import tie_rod_profile

        measured = tie_rod_profile(model, points)
    elif kind == "coupled_crank":
        from .linkage import coupled_crank_profile

        measured = coupled_crank_profile(model, points)
    else:
        measured = [_measure(kind, p, metric, model.get("up", "y"), secondary_fraction)
                    for p, metric in zip(points, metric_poses)]
    spatial_pull = observation.get("spatial_pull", False)
    if type(spatial_pull) is not bool or spatial_pull and (
        "pull_toward" not in extra_fields or any("joint" in p for p in poses)
    ):
        raise ValueError("spatial_pull requires a free pull line without planar joint geometry.")
    if spatial_pull:
        from .linkage import pull_projections

        # A spherical joint transmits force along the 3D link. Only the
        # component perpendicular to the shaft produces a turning moment.
        for m, fraction in zip(measured, pull_projections(model, points)):
            m["pull_projection"] = float(fraction)
            m["force_ratio"] /= float(fraction)
    # A stop can be visible only during setup. Neither an empty machine nor
    # the operator positioning the handle gives a joint angle for the rep.
    exercise = [i for i, pose in enumerate(poses) if not (pose.get("unoccupied") or pose.get("setup_only"))]
    for i, pose in enumerate(poses):
        flags = [key for key in ("unoccupied", "setup_only") if key in pose]
        if flags and (
            len(flags) != 1 or pose[flags[0]] is not True or kind != "lever"
            or ("unoccupied" in pose and i not in (0, len(poses) - 1))
            or ("setup_only" in pose and (not exercise or exercise[0] < i < exercise[-1]))
            or any(k in pose for k in ("joint", "proximal", "distal", "scale_start", "scale_end",
                                       "scale_m", "scale_source"))
        ):
            raise ValueError("Use unoccupied only for a lever endpoint and setup_only only before "
                             "or after the exercise. Neither can include anatomy.")
    if any("joint" in pose for pose in poses):
        from .anatomy import joint_geometry

        if kind not in ("lever", "belt_cam"):
            raise ValueError("Rotary joint geometry requires a lever or belt cam.")
        axis = "cam_pivot" if kind == "belt_cam" else "pivot"
        for pose, measurement in zip(poses, measured):
            if not (pose.get("unoccupied") or pose.get("setup_only")):
                measurement.update(joint_geometry(pose, axis))
        if not static_model and sum("angle_deg" in m for m in measured) < 2:
            raise ValueError("Joint geometry needs at least two occupied views.")
    if "rail_inclination" in observation and (kind != "sled" or model):
        raise ValueError("A documented incline requires views of a straight sled without a 3D model.")
    if kind == "linked_lever":
        curve = linked_curve
    elif kind in ("tie_rod", "coupled_crank"):
        curve = [(m["travel_pct"], m["force_ratio"]) for m in measured]
    elif kind == "sled":
        if extra_fields and not static_model:
            if "world_m" in model:
                from .linkage import sled_travel

                travel = sled_travel(model, points)
                for m, distance in zip(measured, travel):
                    m.update(travel_m=float(distance), travel_pct=float(100 * distance / travel[-1]))
            else:
                _sled_positions(poses, measured)
        inclines = [m["rail_inclination_deg"] for m in measured]
        if max(inclines) - min(inclines) > 5:
            raise ValueError("Rail inclinations disagree by over 5 degrees. Check camera alignment.")
        if "rail_inclination" in observation:
            spec = observation["rail_inclination"]
            if (not isinstance(spec, dict) or type(spec.get("degrees")) not in (int, float)
                    or not 0 <= spec["degrees"] <= 90
                    or not isinstance(spec.get("source"), str) or not spec["source"].strip()):
                raise ValueError("Document rail inclination in degrees from horizontal (0 to 90) and its source.")
            # The photos establish that the contact and load share the carriage.
            # An independently measured rail angle takes precedence over perspective.
            for m in measured:
                m["projected_rail_inclination_deg"] = m["rail_inclination_deg"]
                m["rail_inclination_deg"] = spec["degrees"]
                m["force_ratio"] = sin(radians(spec["degrees"]))
        ratio = sum(m["force_ratio"] for m in measured) / len(measured)
        curve = [(0, ratio), (100, ratio)]
    else:
        angles = [m["grip_angle_deg"] for m in measured]
        travel = [0.0]
        for a, b in zip(angles, angles[1:]):
            step = remainder(b - a, 360)
            if abs(step) < 1 or abs(step) >= 175 or travel[-1] * step < 0:
                raise ValueError("Grip positions must progress in one direction with an unambiguous sweep.")
            travel.append(travel[-1] + step)
        if static_model:
            travel.append(sweep)
        for m, position in zip(measured, travel):
            m["travel_pct"] = (position / travel[-1]) * 100
        curve = [(m["travel_pct"], m["force_ratio"]) for m in measured]
        if kind == "lever":
            prefixes = ("", "secondary_") if "secondary_plates" in extra_fields else ("",)
            for prefix in prefixes:
                ratios = [m[prefix + "radius_ratio"] for m in measured]
                offsets = [m[prefix + "load_angle_deg"] - m["grip_angle_deg"] for m in measured]
                if max(ratios) > 1.15 * min(ratios) or any(abs(remainder(o - offsets[0], 360)) > 8 for o in offsets):
                    raise ValueError("Landmarks disagree with one rigid lever. Check projection and pivot selection.")
            grip_radii = [m["grip_radius_px"] for m in measured]
            load_radii = [m["radius_ratio"] * m["grip_radius_px"] for m in measured]
            if max(grip_radii) > 1.18 * min(grip_radii) or max(load_radii) > 1.18 * min(load_radii):
                raise ValueError(
                    "Lever arm radius varies too much across poses. Check pivot bearing location and camera obliquity."
                )
            if "pull_toward" not in extra_fields:
                # All hubs on this rigid arm turn through the same angle.
                # Sum signed moments before taking the magnitude, so loads
                # on opposite ends of the arm counterbalance one another.
                fractions = (1,) if len(prefixes) == 1 else (1 - secondary_fraction, secondary_fraction)
                stations = []
                for prefix, share in zip(prefixes, fractions):
                    ratio = sum(m[prefix + "radius_ratio"] for m in measured) / len(measured)
                    stations.append((share * ratio, measured[0][prefix + "load_angle_deg"]))
                curve = []
                for i in range(101):
                    turn = travel[-1] * i / 100
                    moment = sum(r * cos(radians(start + turn)) for r, start in stations)
                    curve.append((i, abs(moment)))
        elif kind == "belt_cam":
            grip_radii = [m["grip_radius_px"] for m in measured]
            if max(grip_radii) > 1.15 * min(grip_radii):
                raise ValueError(
                    "Cam-to-grip radius varies too much across poses. If the handle pivots on a cam arm, "
                    "mark grip at the rigid handle mount and pull_toward at the hand."
                )
            load_radii = [m["load_radius_px"] for m in measured]
            if max(load_radii) > 1.15 * min(load_radii):
                raise ValueError(
                    "Load-pivot-to-plates radius varies too much across poses. Check plate hub COM and camera obliquity."
                )
    if "axle_inclination" in observation:
        # In a view along a tilted shaft, only the component of gravity
        # perpendicular to the shaft has a moment about it. This applies to
        # both the continuous lever solution and a measured yoke force line.
        spec = observation["axle_inclination"]
        if (kind != "lever" or not isinstance(spec, dict)
                or type(spec.get("degrees")) not in (int, float)
                or not 0 <= spec["degrees"] < 90
                or not isinstance(spec.get("source"), str) or not spec["source"].strip()):
            raise ValueError("A lever axle inclination needs degrees above horizontal (0 to <90) and a source.")
        factor = cos(radians(spec["degrees"]))
        for m in measured:
            m["axle_inclination_deg"] = spec["degrees"]
            m["force_ratio"] *= factor
        curve = [(pct, ratio * factor) for pct, ratio in curve]
    if mount_only:
        for m in measured:
            m["mount_only"] = True
    if dual_contact:
        from .linkage import cam_contact_radii

        grip_radius, pad_radius = cam_contact_radii(model, points)
        for m in measured:
            m.update(grip_radius_m=grip_radius, pad_radius_m=pad_radius,
                     pad_force_ratio=m["force_ratio"] * grip_radius / pad_radius)
    if plate_kg is not None:
        force_key = "mount_force" if mount_only else "contact_force"
        if kind == "coupled_crank" or dual_contact:
            force_key = "equivalent_force"
        for m in measured:
            m[force_key + "_kgf"] = m["force_ratio"] * plate_kg
            m[force_key + "_N"] = m[force_key + "_kgf"] * G
            if kind == "belt_cam":
                m["belt_tension_N"] = m["tension_per_plate_weight"] * plate_kg * G
            if kind == "coupled_crank":
                m["closure_moment_Nm"] = m["closure_moment_arm_m"] * plate_kg * G
            if dual_contact:
                m["cam_moment_Nm"] = m["equivalent_force_N"] * grip_radius
                m["pad_force_kgf"] = m["pad_force_ratio"] * plate_kg
    samples = []
    for pct, ratio in curve:
        sample = {"travel_pct": pct, "newtons_per_kg": ratio * G}
        if kind == "coupled_crank":
            sample["closure_Nm_per_kg"] = ratio * G * measured[0]["grip_radius_m"]
            if plate_kg is not None:
                sample["closure_moment_Nm"] = sample["closure_Nm_per_kg"] * plate_kg
        if plate_kg is not None:
            sample["force_kgf"] = ratio * plate_kg
            sample["force_N"] = sample["force_kgf"] * G
        samples.append(sample)
    return {"mechanism": kind, "evidence": observation.get("evidence", ""), "plate_kg": plate_kg,
            "poses": measured, "samples": samples,
            "resistance_curve": fit_curve([(pct / 100, ratio) for pct, ratio in curve])}
