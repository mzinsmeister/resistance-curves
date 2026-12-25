"""Forces and virtual work in metric reconstructions."""

import numpy as np


def _metric_landmarks(model, poses, mechanism, *, screen=None):
    if screen is None:
        if model.get("right") != "x" or model.get("up") != "y" or not model.get("world_m"):
            raise ValueError(f"A {mechanism} requires metric 3D poses with X right and Y up.")
        if len(poses) < 3:
            raise ValueError(f"Supply at least three {mechanism} poses to check the path.")
        screen = np.array([[1, 0, 0], [0, -1, 0]])
    world = model["world_m"]
    center = np.asarray(model.get("center_m"), dtype=float)
    scale = model.get("px_per_m")
    if (center.shape != (3,) or not np.isfinite(center).all() or
            type(scale) not in (int, float) or not np.isfinite(scale) or scale <= 0):
        raise ValueError("Supply the metric model's center and projection scale.")

    def landmarks(key):
        if not all(isinstance(p, dict) for p in world):
            raise ValueError("Each model pose needs named metric landmarks.")
        xyz = np.asarray([p.get(key) for p in world], dtype=float)
        if xyz.shape != (len(poses), 3) or not np.isfinite(xyz).all():
            raise ValueError(f"Expected a metric 3D point for each {key}.")
        projected = 500 + scale * ((xyz - center) @ screen.T)
        if not np.allclose(projected, [p[key] for p in poses], atol=0.5):
            raise ValueError(f"The side views disagree with the 3D {key} marks.")
        return xyz

    return landmarks


def sled_travel(model, poses):
    """Signed displacement of a rigid carriage along a fixed spatial guide."""
    from .models3d import AXES

    screen = np.stack((AXES[model["right"]], -AXES[model["up"]]))
    point = _metric_landmarks(model, poses, "sled", screen=screen)
    low, high = point("rail_low"), point("rail_high")
    if any(not np.allclose(p, p[0], atol=0.0001, rtol=0) for p in (low, high)):
        raise ValueError("Both sled rail supports must stay fixed.")
    direction = high[0] - low[0]
    direction /= np.linalg.norm(direction)
    travel = None
    for key in ("grip", "plates", "secondary_plates"):
        if key not in poses[0]:
            continue
        path = point(key)
        delta = path - path[0]
        along = delta @ direction
        if np.any(np.diff(along) <= 0):
            raise ValueError(f"Sled {key} must advance up the same rail in lifting order.")
        if not np.allclose(delta, along[:, None] * direction, atol=0.0001, rtol=0):
            raise ValueError(f"Sled {key} must move parallel to the guide.")
        if travel is None:
            travel = along
        elif not np.allclose(along, travel, atol=0.0001, rtol=0):
            raise ValueError(f"Sled {key} and contact must travel together.")
    return travel


def pull_projections(model, poses):
    """Fraction of a free two-force link's tension perpendicular to the shaft."""
    point = _metric_landmarks(model, poses, "spatial pull")
    line = point("pull_toward") - point("grip")
    projected = np.hypot(line[:, 0], line[:, 1])
    if np.any(projected < 1e-5):
        raise ValueError("A spatial pull needs a measurable component in the rotation plane.")
    return projected / np.linalg.norm(line, axis=1)


def cam_contact_radii(model, poses):
    """Return radii for two tangential contacts rigidly fixed to the same cam."""
    point = _metric_landmarks(model, poses, "bar and pad model")
    cam, bar, pad = map(point, ("cam_pivot", "grip", "arm_pad"))
    if not np.allclose(cam, cam[0], atol=0.0001):
        raise ValueError("The bar and pad need a fixed cam axis.")
    x, y, z = (bar - cam).T
    r = np.hypot(x, y)
    if np.any(r < 1e-5):
        raise ValueError("The bar must be separated from its cam axis.")
    c, s = x / r, y / r
    u, v, w = (pad - cam).T
    local = np.column_stack([r, z, c*u + s*v, c*v - s*u, w])
    if np.any(np.hypot(u, v) < 1e-5) or not np.allclose(local, local[0], atol=0.0001):
        raise ValueError("The arm pad and hand bar must rotate together about the cam axis.")
    return float(np.mean(r)), float(np.mean(np.hypot(u, v)))


def tie_rod_profile(model, poses):
    """Return tangential force per hand and per equally loaded side.

    The cradle turns about world Z. A second shaft on the cradle carries
    the hand arm. Both the grip and the moving rod eye are rigid on that
    arm. The other rod eye is fixed to the frame. World Y points up.
    """
    landmarks = _metric_landmarks(model, poses, "tie rod")

    def length(a):
        return np.linalg.norm(a, axis=1)

    def dot(a, b):
        return np.sum(a * b, axis=1)

    pivot, load, grip = map(landmarks, ("pivot", "plates", "grip"))
    fixed, eye = map(landmarks, ("rod_fixed", "rod_arm"))
    origin, tip = map(landmarks, ("swivel_start", "swivel_end"))
    rod = eye - fixed
    axis = tip - origin
    if np.any(length(axis) < 1e-5) or np.any(length(rod) < 1e-5):
        raise ValueError("The tie rod and the swivel axis must have measurable length.")
    axis = axis / length(axis)[:, None]

    def rigid(values):
        if not np.allclose(values, values[0], atol=0.0001, rtol=0.0001):
            raise ValueError("The tie-rod length, bearings or rigid members changed between poses.")

    rigid(pivot)
    rigid(fixed)
    rigid(length(rod))
    # Undo the measured cradle rotation. Both bearings and the plate
    # must return to the same positions, including their depth offsets.
    arm = load - pivot
    angles = np.unwrap(np.arctan2(arm[:, 1], arm[:, 0]))
    steps = np.diff(angles)
    if (np.any(np.diff(load[:, 1]) <= 0) or np.any(steps * steps[0] <= 0)
            or np.any(abs(steps) >= np.pi / 2)):
        raise ValueError("The tie-rod cradle must turn consistently and lift the plates.")
    c, s = np.cos(angles), np.sin(angles)
    for point in (load, origin, tip):
        x, y, z = (point - pivot).T
        rigid(np.column_stack([c*x + s*y, c*y - s*x, z]))
    for point in (origin, tip):
        rigid(length(eye - point))
        rigid(length(grip - point))
    rigid(length(grip - eye))
    rigid(dot(axis, np.cross(eye - origin, grip - origin)))

    # Differentiate |eye - fixed|² = const to get the swivel speed for
    # unit cradle speed. Only gravity and the applied hand force do work.
    shaft = np.array([0, 0, np.sign(steps[0])])
    denominator = dot(rod, np.cross(axis, eye - origin))
    if np.any(abs(denominator) < 1e-6) or np.any(denominator * denominator[0] <= 0):
        raise ValueError("The tie rod cannot resolve swivel velocity through a dead center.")
    swivel = -dot(rod, np.cross(shaft, eye - pivot)) / denominator
    velocity = np.cross(shaft, grip - pivot) + swivel[:, None] * np.cross(axis, grip - origin)
    speed = length(velocity)
    rise = np.cross(shaft, arm)[:, 1]
    if np.any(speed <= 1e-6) or np.any(rise < 0):
        raise ValueError("The tie rod must move the grip against gravity throughout the lift.")
    ratio = rise / speed
    distance = length(np.diff(grip, axis=0))
    # A branch jump or too few poses can invalidate chord-length travel.
    work = (ratio[1:] + ratio[:-1]) * 0.5 * distance
    if not np.allclose(work, np.diff(load[:, 1]), rtol=0.02, atol=1e-7):
        raise ValueError("Hand work disagrees with plate rise. Check the tie rod and add closer poses.")
    travel = np.r_[0, np.cumsum(distance)]
    return [dict(travel_pct=float(t / travel[-1] * 100), force_ratio=float(f),
                 hand_travel_m=float(t), effort_direction=(v / magnitude).tolist())
            for t, f, v, magnitude in zip(travel, ratio, velocity, speed)]


def _fixed(values):
    if not np.allclose(values, values[0], atol=0.0001, rtol=0.0001):
        raise ValueError("The linkage has a moving bearing, changing rod length or nonrigid arm.")


def _rotation(origin, first, *others):
    arm = first - origin
    angles = np.unwrap(np.arctan2(arm[:, 1], arm[:, 0]))
    steps = np.diff(angles)
    if np.any(steps * steps[0] <= 0) or np.any(abs(steps) >= np.pi / 2):
        raise ValueError("Each coupled arm must turn consistently through unambiguous steps.")
    c, s = np.cos(angles), np.sin(angles)
    for marker in (first, *others):
        x, y, z = (marker - origin).T
        if np.any(np.hypot(x, y) < 1e-5):
            raise ValueError("A crank or workarm radius is too small to resolve.")
        _fixed(np.column_stack([c*x + s*y, c*y - s*x, z]))
    return angles - angles[0]


def _rod_speed(origin, start, end, other):
    # A fixed-length rod has equal velocity along its axis at each end.
    rod = end - start
    _fixed(np.linalg.norm(rod, axis=1))

    def cross(arm):
        return arm[:, 0]*rod[:, 1] - arm[:, 1]*rod[:, 0]

    num, den = cross(start - origin), cross(end - other)
    for arm in (num, den):
        if np.any(abs(arm) < 1e-6) or np.any(arm * arm[0] <= 0):
            raise ValueError("A connecting rod cannot resolve velocity through a dead center.")
    return num / den


def _linked_sweep(pivot, upper, lower, other, load, sweep):
    """Follow the observed four-bar branch between the end poses, in the XY plane."""
    def rotate(v, angles):
        c, s = np.cos(angles), np.sin(angles)
        return np.column_stack([c*v[0] - s*v[1], s*v[0] + c*v[1]])

    # The lower pin is the intersection of two circles. Their radii are
    # the output arm and the rod projected perpendicular to the shafts.
    # Constant depth offsets cancel only after the 3D rigidity checks.
    turn = np.linspace(0, sweep, 101)
    pin = pivot + rotate(upper - pivot, turn)
    d = pin - other
    a = lower - other
    radius = np.linalg.norm(a)
    rod = np.linalg.norm(upper - lower)
    distance = np.linalg.norm(d, axis=1)
    if np.any(distance <= abs(radius - rod)) or np.any(distance >= radius + rod):
        raise ValueError("The linked lever cannot complete this stroke without a dead center.")
    cosine = (distance**2 + radius**2 - rod**2) / (2 * radius * distance)
    branch = np.sign(d[0, 0]*a[1] - d[0, 1]*a[0])
    angle = np.arctan2(d[:, 1], d[:, 0]) + branch * np.arccos(np.clip(cosine, -1, 1))
    angle -= np.arctan2(a[1], a[0])
    speed = _rod_speed(pivot, pin, other + rotate(a, angle), other)
    moving = rotate(load - other, angle)
    rise = np.sign(sweep) * moving[:, 0] * speed
    if np.any(rise < 0) or np.any(np.diff(moving[:, 1]) <= 0):
        raise ValueError("The linked lever must raise the plates throughout the stroke.")
    return rise


def linked_lever_profile(model, poses):
    """Two parallel fixed shafts and one connecting rod, with plates on the output arm."""
    point = _metric_landmarks(model, poses, "linked lever")
    pivot, grip, upper = map(point, ("pivot", "grip", "rod_upper"))
    other, load, lower = map(point, ("lever_pivot", "plates", "rod_lower"))
    _fixed(pivot)
    _fixed(other)
    if np.linalg.norm((pivot - other)[0, :2]) < 1e-5:
        raise ValueError("The two lever shafts must be distinct.")
    alpha = _rotation(pivot, grip, upper)
    beta = _rotation(other, lower, load)
    speed = _rod_speed(pivot, upper, lower, other)
    if np.any(alpha[-1] * beta[-1] * speed <= 0):
        raise ValueError("The measured lever directions disagree with the connecting rod.")

    # dy_plate / d|alpha| = x_plate (relative to its shaft) * d(beta) / d|alpha|.
    radius = np.linalg.norm((grip - pivot)[0, :2])
    rise = np.sign(alpha[-1]) * (load - other)[:, 0] * speed
    if np.any(rise < 0) or np.any(np.diff(load[:, 1]) <= 0):
        raise ValueError("The linked lever must raise the plates throughout the stroke.")
    turn = abs(alpha)
    work = (rise[1:] + rise[:-1]) * 0.5 * np.diff(turn)
    if not np.allclose(work, np.diff(load[:, 1]), rtol=0.02, atol=1e-7):
        raise ValueError("Arm work disagrees with plate rise. Check the rod and add closer poses.")
    measured = [dict(travel_pct=float(t / turn[-1] * 100), force_ratio=float(r / radius),
                     arm_deg=float(np.degrees(t)), lever_speed_ratio=float(v),
                     grip_radius_m=float(radius), effective_arm_m=float(r))
                for t, r, v in zip(turn, rise, speed)]
    start = [p[0, :2] for p in (pivot, upper, lower, other, load)]
    sweep = _linked_sweep(*start, alpha[-1])
    return measured, [(i, float(r / radius)) for i, r in enumerate(sweep)]


def coupled_crank_profile(model, poses):
    """Solve two opposing workarms on a common shaft, linked by a bell crank.

    Each rigid rod joins one workarm to a pin on the crank. The added
    plates ride on the upper arm. All shafts are parallel to world Z.
    Equal opposite moments M do work M d(upper angle - lower angle).
    Dividing M by the grip radius gives a convenient equivalent force.
    """
    point = _metric_landmarks(model, poses, "coupled crank")
    pivot, crank, load, grip, roller = map(point, ("pivot", "crank", "plates", "grip", "roller"))
    upper, a, b, lower = map(point, ("upper_pin", "crank_upper", "crank_lower", "lower_pin"))

    _fixed(pivot)
    _fixed(crank)
    alpha = _rotation(pivot, load, grip, upper)
    gamma = _rotation(crank, a, b)
    beta = _rotation(pivot, roller, lower)
    crank_speed = _rod_speed(pivot, upper, a, crank)
    seat_speed = crank_speed * _rod_speed(crank, b, lower, pivot)
    if (np.any(seat_speed >= 0) or alpha[-1]*beta[-1] >= 0 or
            np.any(alpha[-1]*gamma[-1]*crank_speed <= 0)):
        raise ValueError("The two workarms must move in opposite directions on one crank branch.")

    sign = np.sign(alpha[-1])
    closure = abs(alpha - beta)
    rise = sign * (load - pivot)[:, 0]
    if np.any(rise < 0) or np.any(np.diff(load[:, 1]) <= 0):
        raise ValueError("The upper arm must raise the plates throughout the stroke.")
    arm = rise / (1 - seat_speed)
    radius = np.linalg.norm((grip - pivot)[0, :2])
    work = (arm[:-1] + arm[1:]) * 0.5 * np.diff(closure)
    if not np.allclose(work, np.diff(load[:, 1]), rtol=0.02, atol=1e-7):
        raise ValueError("Closure work disagrees with plate rise. Check the rods and add closer poses.")
    return [dict(travel_pct=float(t / closure[-1] * 100), force_ratio=float(r / radius),
                 closure_deg=float(np.degrees(t)), closure_moment_arm_m=float(r),
                 grip_radius_m=float(radius), seat_to_upper_speed=float(speed))
            for t, r, speed in zip(closure, arm, seat_speed)]
