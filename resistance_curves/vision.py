"""Prepare consistent square views for automatic or human-reviewed landmark extraction."""

from PIL import Image, ImageOps

PROMPT = """Inspect these ordered, level side views of one plate-loaded machine at successive positions.
Trace the load path before choosing a model. Return one JSON object with mechanism, evidence (a string
explaining what is visible, assumptions and sources of error), and poses (one object per image in order).
Use absolute [x,y] coordinates on each provided 1000 by 1000 padded image. Origin is top left.
Do not infer mass, use published resistance values, or calculate force. Identify the SAME moving parts throughout.
lever: one rigid rotating arm. Each pose needs pivot (fixed axle center), plates (center of mass
of the actual stacked plates at their hub midpoint — NEVER the tip or middle of an empty protruding loading pin), and grip (center of hand/pad contact on that arm).
If a handle yoke pivots freely on the lever, place grip at its rigid mounting pin on the lever
and pull_toward at the hand contact. Check that the yoke transmits force along this line.
If a ball joint lets the pull leave the rotation plane, use spatial_pull: true only
with metric 3D poses that locate the joint and hand in depth.
For a swivelling pad or flexible belt with unknown contact direction, mark grip at the mounting
pin and use mount_only: true on the observation. This gives tangential pin force only.
For a chain pulling directly on a rigid lever, place grip at the chain anchor and supply pull_toward
at a second point along the taut line toward the lifter. If two distinct stations carry plates on the
same lever, mark secondary_plates at the second stack's hub and record secondary_plate_fraction
(the fraction of total modeled plate mass at that station) at the observation level.
Only in a calibrated view along a tilted lever shaft, supply axle_inclination with degrees
above horizontal and a source for the physical tilt. This cannot correct an oblique camera.
belt_cam: two fixed axles coupled by one taut, directly connecting belt span. Each pose needs pivot
(load axle), plates, belt_load and belt_cam (two distinct points ON THE SAME straight belt span,
ordered from load side toward hand side), cam_pivot (output axle), grip (rigid output contact or
handle-mount pin on the cam arm; if a handle yoke pivots freely on that pin, place grip at the
rigid mounting pin and supply pull_toward at the hand contact).
Use the straight line tangent to the cam, not the outer cam radius. Check that belt tension lifts the load.
For a rigid pullover bar and pads on the same cam, use a calibrated metric model and mark
arm_pad at the pad centre as well as grip at the hand bar. The contact split is unknown.
sled: plates and contact surface translate together along one straight fixed rail. Use rail_low and rail_high
(two widely separated points on its centerline, ordered low to high). Exclude leg presses with moving seats
unless the added plates and user contact actually move together. Where visible, also mark plates and grip
at the same loaded hub and pad contact throughout, using the same two fixed rail landmarks in each view.
Mark another loaded station on the same carriage as secondary_plates. Its mass fraction is unnecessary
on a straight sled because both stacks rise by the same amount.
If an independent rail angle is known, include rail_inclination with degrees from horizontal and source.
For a cradle with tie-rod driven swivels use a 3D model with metric points on each arm and rod.
One side view cannot establish the inward motion. Do not model this as a planar lever.
For two fixed parallel shafts joined by a rigid rod, use a calibrated metric linked_lever
model. Mark pivot, grip and rod_upper on the user arm, lever_pivot, plates and rod_lower
on the loaded arm. Locate both rod pins in depth, including any offset from visible caps.
For two opposing arms sharing one shaft and coupled through two rods and a bell crank,
use a calibrated metric coupled_crank model. Mark pivot, plates, grip, roller, crank and
the four rod endpoints upper_pin, crank_upper, crank_lower and lower_pin in every pose.
If linkage, belt routing, gravity direction, changing camera side, moving pivots, plate center or grip
are unclear, or photos show the same pose on a rotating machine, return mechanism "unresolved", poses [],
and explain which specific view or landmark is needed. Reject oblique views, independent unseen load paths,
multi-link, idler-routed and variable-gearing devices outside the models above. For a rigid lever a separate
view of the arm on its mechanical stop can be marked unoccupied: true for an empty machine, or
setup_only: true if the operator is positioning the arm outside the exercise posture. An unoccupied
view must be an endpoint. Setup views may precede or follow the exercise in a continuous block.
Verify the setup and match the scale across views. For a rotary isolation exercise
optionally add to EVERY exercise pose (exclude unoccupied and setup_only views):
joint, proximal, distal (joint axis, proximal and distal segment landmarks in the motion plane; full extension = 0 degrees),
scale_start and scale_end (endpoints of an in-plane length reference), scale_m (positive length in meters),
and scale_source (how it was measured or estimated). If no defensible metric reference or visible joint exists,
omit these fields and keep a force-only analysis. Review the overlays before recording the result. No markdown."""


def prepare(paths, folder):
    if len(paths) < 2:
        raise ValueError("Supply two or more photos in movement order.")
    folder.mkdir(parents=True, exist_ok=False)
    views = []
    for index, path in enumerate(paths, 1):
        with Image.open(path) as source:
            upright = ImageOps.exif_transpose(source).convert("RGB")
            square = ImageOps.pad(upright, (1000, 1000), color="white")
            view = folder / f"pose-{index:03}.jpg"
            square.save(view, quality=94)
            views.append(view)
    (folder / "prompt.txt").write_text(PROMPT)
    return views
