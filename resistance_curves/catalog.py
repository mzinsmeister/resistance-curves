"""Convert versioned machine records to the static site's view model."""

from math import isfinite
from .work_check import motion_work_check, motion_intervals
from .curves import fit_curve
from .mechanics import estimate, G


def number(value, low, high=float("inf")):
    return type(value) in (float, int) and isfinite(value) and low <= value <= high


def check_pairs(points, y_min, x_max):
    if not isinstance(points, list) or len(points) < 2:
        raise ValueError("Expected at least two ordered coordinate pairs.")
    prev = -1
    for pair in points:
        if not (isinstance(pair, list) and len(pair) == 2 and number(pair[0], 0, x_max)
                and number(pair[1], y_min) and prev < pair[0]):
            raise ValueError("Invalid coordinate or unordered curve.")
        prev = pair[0]


def loading_options(record, profile):
    """Recalculate the same two resisting stations at other mass splits."""
    stations = record["loading_stations"]
    obs = record.get("observation", {})
    if (not isinstance(stations, list) or len(stations) != 2 or
            not all(isinstance(s, str) and s.strip() for s in stations) or
            stations[0].strip().lower() == stations[1].strip().lower() or
            obs.get("mechanism") != "lever" or "secondary_plate_fraction" not in obs):
        raise ValueError("loading_stations must name two different stations on one lever.")
    # A counterweight cannot be treated as an alternative resisting load.
    for pose in obs["poses"]:
        origin = pose["pivot"][0]
        if (pose["plates"][0] - origin) * (pose["secondary_plates"][0] - origin) <= 0:
            raise ValueError("Both selectable stations must resist the stroke.")
    first, second = stations
    reference = obs["secondary_plate_fraction"]
    choices = [(reference, "Reference"), (0, first + " only"),
               (0.5, "Equal split"), (1, second + " only")]
    options = []
    for fraction, label in choices:
        if options and fraction == reference:
            continue
        result = profile if not options else estimate(
            dict(obs, secondary_plate_fraction=fraction), record["plate_kg"]
        )
        options.append(dict(label=label, secondary_fraction=fraction,
                            resistance_curve=result["resistance_curve"],
                            points=[[r["travel_pct"], r["force_kgf"]] for r in result["samples"]]))
    return options


def machine_view(record):
    for key in ("name", "manufacturer", "source", "kind", "movement"):
        if not isinstance(record.get(key), str) or not record[key].strip():
            raise ValueError(f"Missing machine field {key}.")
    mass = record.get("plate_kg")
    if not number(mass, 0.000001):
        raise ValueError("plate_kg must be positive.")
    view = {key: record[key] for key in ("name", "manufacturer", "source", "kind", "movement", "plate_kg")}
    basis = record.get("plate_basis", "total")
    if basis not in ("total", "per_side"):
        raise ValueError("plate_basis must be total or per_side.")
    view["plate_basis"] = basis
    if "loading_stations" in record and "observation" not in record:
        raise ValueError("loading_stations requires lever observations.")
    if sum(key in record for key in ("observation", "reference_kgf", "motion_observation")) != 1:
        raise ValueError("Choose one geometry observation, motion observation or reported curve.")
    geometry = []
    if "observation" in record:
        profile = estimate(record["observation"], mass)
        view["mechanism"] = profile["mechanism"]
        if record["observation"].get("mount_only"):
            view["mount_only"] = True
        if profile["mechanism"] == "coupled_crank":
            view["grip_radius_m"] = profile["poses"][0]["grip_radius_m"]
            view["closure_deg"] = profile["poses"][-1]["closure_deg"]
        if "pad_radius_m" in profile["poses"][0]:
            first = profile["poses"][0]
            view["grip_radius_m"] = first["grip_radius_m"]
            view["pad_radius_m"] = first["pad_radius_m"]
        if "loading_stations" in record:
            view["loading_stations"] = record["loading_stations"]
            view["loading_options"] = loading_options(record, profile)
        if "model_source" in record["observation"]:
            view["model_origin"] = record["observation"]["model_source"]["source"]
            view["model_evidence"] = record["observation"]["evidence"]
        elif record["observation"].get("evidence"):
            view["observation_evidence"] = record["observation"]["evidence"]
        points = [[s["travel_pct"], s["force_kgf"]] for s in profile["samples"]]
        for p in profile["poses"]:
            if "angle_deg" in p:
                geometry.append([p["travel_pct"], p["angle_deg"], p["joint_arm_m"]])
    elif "motion_observation" in record:
        motion = record["motion_observation"]
        result = motion_intervals(motion["poses"])
        curve = result.pop("resistance_curve")
        view.update(mechanism="motion_intervals", motion_evidence=dict(result, url=motion["url"],
                    uncertainty=motion["uncertainty"], projection_check=motion.get("projection_check", "")))
        points = []
    else:
        points = record["reference_kgf"]
        view["mechanism"] = "reported"
        includes_base = record.get("reference_includes_base", True)
        if type(includes_base) is not bool:
            raise ValueError("reference_includes_base must be a JSON boolean.")
        view["reference_includes_base"] = includes_base
    if "motion_observation" not in record:
        check_pairs(points, 0, 100)
        if points[0][0] != 0 or points[-1][0] != 100:
            raise ValueError("Travel must span 0 to 100 percent.")
    if geometry:
        angles = [row[1] for row in geometry]
        if not (all(a < b for a, b in zip(angles, angles[1:])) or
                all(a > b for a, b in zip(angles, angles[1:]))):
            raise ValueError("Joint angle must progress monotonically through the lifting stroke.")
    if "observation" in record:
        curve = profile["resistance_curve"]
    elif "reference_kgf" in record:
        curve = fit_curve([(pct / 100, force / mass) for pct, force in points])
    if "resistance_curve" in record and record["resistance_curve"] != curve:
        raise ValueError("Stored curve differs from the source. Refresh it with the fit command.")
    view.update(resistance_curve=curve, points=points, geometry=geometry, gravity=G)
    if "base_resistance" in record:
        base = record["base_resistance"]
        if not isinstance(base, dict) or not number(base.get("starting_kgf"), 0) or not base.get("source"):
            raise ValueError("Base resistance needs nonnegative starting_kgf and a source.")
        if "finish_kgf" in base and not number(base["finish_kgf"], 0):
            raise ValueError("finish_kgf must be finite and nonnegative.")
        if type(base.get("reference_only", False)) is not bool:
            raise ValueError("reference_only must be a JSON boolean.")
        if "user_weight_fraction" in base and (
            not base.get("reference_only") or not number(base["user_weight_fraction"], 0, 1)
        ):
            raise ValueError("A user weight fraction needs a reference-only rating between 0 and 1.")
        view["base_rating" if base.get("reference_only") else "base_resistance"] = base
    if "motion_check" in record:
        check = record["motion_check"]
        view["motion_check"] = dict(motion_work_check(check["poses"]), url=check["url"],
                                    uncertainty=check["uncertainty"], frame_count=len(check["poses"]))
    return view
