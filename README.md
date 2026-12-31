# LoadCurve (Resistance Atlas)

A Git catalog of plate-loaded gym machines, rendered as a static website by **Hugo**. Each machine has one reviewable JSON file under `catalog/machines/`. Each strength profile has one under `catalog/strength/`. A coding agent handles image interpretation and landmark placement. The Python library handles geometry, units and force calculations.

## Build and browse

Use Python 3.10+, Node for the browser logic tests, and Hugo 0.146 or newer. Run from the repository root:

```sh
python -m pip install .
python -m unittest discover -s tests
node --test tests/*.test.cjs
python scripts/build_site.py
python -m http.server 8080 --directory site/public
```

Open <http://localhost:8080/>. Deploy the contents of `site/public/` to any static host, including a subdirectory. Each machine page ships HTML, a reference chart, sample table and the source record. JavaScript adjusts load, overlays strength and estimates the limiting position entirely in the browser. The build uses a temporary Hugo content tree and checks all records. Set `HUGO` to an executable path if needed.

Search accepts words in any order, including brand, model code, exercise,
movement and curve shape. Try `hammer biceps`, `hammer preacher` or `PLBI`.
When direct matches run out, search checks for single-letter typos and then
looks for words in the source and evidence notes. Filters apply before search.

## GitHub Pages

Select **GitHub Actions** as the source under **Settings → Pages**. Pushes to `main` build and publish the catalog. To redeploy the current revision, run **Publish Resistance Atlas** from the Actions tab. The workflow reads the site URL from Pages, including any custom domain configured there.

## Agent workflow

Give a vision-capable coding agent the photos, the loaded plate mass, the stroke order and any known dimensions. Ask it to follow [AGENTS.md](AGENTS.md) and add the machine to the catalog. Take level side views with the pivots, contact, plates and any belt span visible. A middle photo matters for cams. The agent prepares the images, marks landmarks, estimates scale, reviews overlays, records its evidence and rebuilds the site. All commands run locally.

```sh
python -m resistance_curves prepare bottom.jpg top.jpg --out work/poses
# The coding agent inspects the two prepared images and writes observation.json.
python -m resistance_curves estimate work/poses/observation.json --plate-kg 31.75 --out work/review
python -m resistance_curves record work/poses/observation.json --slug machine-id \
  --name 'Machine name' --manufacturer 'Manufacturer' --movement elbow-flexion \
  --plate-kg 31.75 --plate-basis per_side --source 'Photo identifiers, setup and uncertainties'
python scripts/build_site.py
```

Keep the views ordered from the full stretched position to peak contraction. On a
rigid lever, flag an empty stop at either end with `"unoccupied": true`. If
the lifter moves the arm into position before sitting down, mark each of
those views with `"setup_only": true`. Setup views can also follow the last
exercise pose. Keep them outside the continuous exercise sequence. Leave
anatomical landmarks out of those views. The force curve covers the whole
stroke. A measured strength comparison covers only the poses with the lifter
in position and needs at least two of them.

For a swivelling pad or a flexible belt whose pressure direction is unknown,
mark `grip` at its mounting pin and put `"mount_only": true` on the lever
observation. The curve shows the tangential component of force at the pin.
Actual contact force depends on the angle and fit. For a belt spanning two
parallel pins, check that they follow the same path in side view and report
the combined force. Omit joint geometry in these cases.

Inspect the magnified hub, contact and bearing in every landmark overlay.
Compare the bearing against the start and finish in `pivot-check.png`.
On a sled, mark the same two fixed rail points and, when available, the
moving `plates` and `grip` in every pose. The estimator registers to the
guide and checks that both points advance together. Inspect `rail-check.png`
for alignment. A documented physical rail angle can be supplied as
`"rail_inclination": {"degrees": 45, "source": "…"}`. The output retains
the apparent camera angle for comparison. For a metric model with multiple
poses, keep the guide fixed in world coordinates. The solver checks that
the contact and each marked stack translate together in 3D and reports
their displacement in metres (`travel_m`) and percent of the stroke.

To publish a path diagram from registered poses, run
`python scripts/render_evidence.py --paths --schematic MACHINE-ID`.
The dotted paths connect the recorded positions. All poses share one crop
and scale. Keep the camera and projection fixed when preparing model views.
For the older photo diagrams listed in `scripts/photo_framing.py`, the site
build aligns the published crops on their marked bearings. Remove a sequence
from that list when replacing it with fixed-camera renders.

Profiles listed in
`scripts/illustrations.py` always render a side-view illustration from the
saved landmarks. The hardware outlines provide context only. Verify the
points against the original footage before publishing. To regenerate all
illustrated profiles, pass the IDs in `ILLUSTRATED` to the same command.

For other profiles, omit `--schematic` only for views cleared for
redistribution. The renderer looks in
`work/MACHINE-ID/reviewed-poses` first. Keep original footage, identifying
photos and private review overlays in the ignored work directory.

## Manufacturer 3D models

Install `python -m pip install '.[models]'` for GLB, glTF 2.0, OBJ and STL, or `python -m pip install '.[step]'` to also read STEP/STP assemblies. Supply the model downloaded from the manufacturer or a local export from its CAD viewer. Keep glTF sidecar buffers alongside the main file. Keep licensed assets in the ignored work directory.

```sh
python -m resistance_curves prepare-model work/leg-press.step --up z --right y --source 'Manufacturer product URL' --out work/cad
python -m resistance_curves model-observation work/cad/model.json work/landmarks.json --out work/cad/observation.json
python -m resistance_curves estimate work/cad/observation.json --plate-kg 20 --out work/cad-review
```

Use the existing `record` command on that observation to add a **3D model estimate**. The generated record preserves the source, asset and geometry hashes, coordinate frame, landmark selections, and projected points. The static site builds without the optional import dependencies. A redistributable side-view image can be included at `site/static/model-views/<machine-slug>.jpg`.

The preparer makes three clean orthographic views per pose, all at one scale. The side image is `pose-001.jpg`; `end-001.jpg` and `top-001.jpg` help identify obscured parts. The manifest lists each mesh instance's transformed metric bounds and local-to-world matrix. Verify the bounds against published dimensions. Imported STEP and glTF geometry use metres; provide `--units mm`, `cm`, `m` or `in` for unitless OBJ/STL. Select the actual vertical and side-view horizontal axes, for example `--right=-x --up=z`.

For the included Innerscene leg press, the agent's landmark file can be written as:

```json
{
  "mechanism": "sled",
  "evidence": "End-face centers of the inclined press rail, Z up; the footplate and plates move together.",
  "poses": [{"rail_low": [-0.44, -0.45, 0.45], "rail_high": [-0.44, 0.76, 1.48]}]
}
```

These points are in metres in the imported world frame. A landmark can instead identify a mesh node and a point in native mesh-local coordinates, e.g. `{"node":"rail","local":[0,0,0]}`. If only image landmarks can be identified, set `"space":"side_pixels"` and use the 1000-pixel side images and the same landmark names as the photo workflow.

A straight sled requires one pose. With metric points the solver uses vertical rise divided by full 3D rail length. For a single rigid lever, supply `pivot`, `plates`, `grip`, and a signed `sweep_deg` at the top level with its justification in `evidence`. The model pose is the start of the lift and positive sweep is clockwise in the side view. For multiple poses, give `prepare-model` one mesh file per pose in movement order with consistent gravity and camera axes. A belt cam requires at least two distinct poses and the belt landmarks in each. The importer reads static triangle geometry and node transforms; export animation keyframes or CAD configurations as separate files. Meshes alone do not establish masses, counterweights, kinematic constraints or hidden cam profiles.

The sample leg press is an unbranded layout model. The catalog contains its derived curve and a side render under its public-domain license. [Original model and STEP download](https://www.innerscene.com/tools/library/3d-parts/leg-press-gym-equipment-75e948fb)

### Reconstructed mechanisms

An oblique photograph can place an outboard loading sleeve well away from
the plane of the hand or pad. For these records, first solve a common 3D
mechanism using the camera views, fixed bearings, measured outlines and
available drawings. Check that the solution projects back onto the footage,
including the loaded disc centre and the start and finish. A pivot check
on the computed axial views only verifies the rendering. The machine JSON
stores the geometry and, where available, source camera measurements under
`observation.reconstruction` or `observation.model_source.calibration`.
The reconstruction tests use these points without loading video files.

For a lever viewed along an inclined axle, record `axle_inclination` with
`degrees` above horizontal and a `source`. The component of gravity in the
rotation plane is multiplied by the cosine of this angle. Camera yaw and
roll must be corrected separately. With metric anatomy, `model-observation`
derives scale from the projected length between `scale_start` and `scale_end`.

When a free handle hangs from a ball joint, mark `grip` at the joint and
`pull_toward` at the palm. If the pull leaves the rotation plane, set
`"spatial_pull": true` and supply at least three metric poses in an axle
view with X right, Y up. The solver divides the in-plane force by the
ratio of projected to actual link length to recover total hand force.
The arrow shows its projection. Use this only for a two-force link with
negligible weight and wrist moment. A pinned yoke can also support lateral
moments. Planar anatomy is unavailable for a spatial pull.

The earlier single-grip Gymleco 021 uses a `tie_rod` mechanism. Supply at
least three metric poses with X right, Y up and the cradle shaft along Z.
Each pose needs `pivot`, `plates`, `grip`, the two points `swivel_start` and
`swivel_end` on the moving bearing axis, and the rod eyes `rod_fixed` on the
frame and `rod_arm` on the hand arm. The solver differentiates the fixed
rod length to obtain the swivel speed, then checks the rigid members and
hand work against the rise of the plates on each interval.

For a four-bar mechanism such as the Panatta 1FW080, use `linked_lever`
with at least three metric poses. The two fixed shafts run parallel to Z.
Mark `pivot`, `grip` and `rod_upper` on the contact arm. Mark `lever_pivot`,
`plates` and `rod_lower` on the loaded arm. Both ends of the connecting
rod have the same velocity along the rod. This determines the relative
angular speeds, which can vary through the lift. The solver checks the
rod length and rigid members in 3D, then checks work at the contact
against the rise of the plates on each interval. For the fitted curve
it solves the linkage at 101 positions along the contact arc using
the branch seen in the first pose. Springs and friction are excluded.

A pullover can have a rigid bar and two upper-arm pads on the same
`belt_cam` output shaft. Supply `grip` at the hand bar and `arm_pad`
at the pad centre in every metric pose. The two assumed contact
settings each apply the entire cam moment to one radius. Their forces
are alternatives and must not be added together. The catalog curve
uses the bar. The calculator converts between radii and shows the
common shaft torque for both settings. An unloaded force entered at
the bar scales by the same radius ratio.

For the centred Hammer Strength PL-AB crunch, `coupled_crank` models a
pair of opposing workarms on a common shaft. Use the same metric axes.
Mark the common `pivot`, the upper arm's `plates` and `grip`, the seat's
`roller` and the fixed bell-crank shaft `crank`. One rod connects
`upper_pin` to `crank_upper` and the other connects `crank_lower` to
`lower_pin`. The two rod lengths constrain the relative speeds of the
arms. Travel is the change in angle between them. The solver divides
the plates' change in potential energy by the change in closing angle
in radians to obtain the equal and opposite moments on the two arms.
It reports this torque in N·m and an equivalent tangential force at the
grip radius. The distribution of forces on the back, arms and legs
cannot be measured from these poses.

## Resistance functions

Every new machine record and estimate includes a `resistance_curve` object. Its input `t` is lifting travel divided by 100%, from bottom (0) to top (1) for a bottom-to-top lift. Its output is contact force in kgf per kilogram of plates. Multiply by plate mass for kgf, then by 9.80665 for newtons. Evaluate only inside the fitted stroke.

The fitter tries an endpoint-preserving polynomial of degree 0 through 3 in order of increasing complexity. At every reference sample the absolute error must be at most 1% of peak resistance and 5% of the sampled range, allowing for floating-point roundoff. The range limit preserves small peaks in nearly constant profiles, for example when a short lever stroke crosses horizontal. The fitter also checks interior extrema for negative resistance and overshoot beyond neighboring samples by more than that tolerance. If those checks fail, it uses a shape-preserving piecewise cubic Hermite interpolator (PCHIP) through the samples. The tolerance describes approximation of the input data. Photo error and uncertainty between sparse observations are separate.

Polynomial coefficients are ordered constant first. For a spline, interval `i` has its own coefficient array in powers of `t - knots[i]`. The record includes the domain, units, sample count and maximum residual at the reference positions. A rigid lever’s samples come from its geometry model. A cam’s samples come from photographed positions. Two endpoints yield at most a line, with no independent evidence about the middle.

```python
import json
from pathlib import Path
from resistance_curves import evaluate_curve

machine = json.loads(Path("catalog/machines/hammer-strength-preacher-curl.json").read_text())
midpoint_kgf = machine["plate_kg"] * evaluate_curve(machine["resistance_curve"], 0.5)
```

Use `python -m resistance_curves fit catalog/machines/MACHINE-ID.json` to inspect a fit. Add `--write` to refresh it after editing source data. Hugo builds also derive fits for older records and flag stale stored coefficients.

## Custom plates and unloaded resistance

Enter kilograms or list individual plates on the machine page (for example,
`20, 10, 2.5`). The `plate_basis` field fixes the meaning of the input and
the resulting contact force. The same basis applies to unloaded resistance.

| Record value | Enter | Force shown | Default share for one limb |
| --- | --- | --- | --- |
| `total` (default) | All plates on the shared assembly | Combined contact force | 50% |
| `per_side` | Plates on one side | Force for that side | 100% |

For the coupled Gymleco 021, load both sides equally and enter one side.
Zero plates shows the assumed unloaded resistance.

On a lever with two resisting stations, use **Plate placement** to compare
the reference distribution with equal loading or all the mass on either
station. The graph and reverse calculator use the selected distribution.
The source diagrams, sample table and saved curve describe the reference.
For a custom distribution set `secondary_plate_fraction` in the observation
to the fraction of plate mass on the second station, from 0 to 1, then rerun
`estimate`. Set `loading_stations` on the machine record to two labels in
the order `plates`, `secondary_plates` to enable the selector. Leave it out
for counterweights and for sleds, where all stations travel the same distance.

The optional machine record field `base_resistance` holds `starting_kgf`, a `source` and optionally `url` and `finish_kgf`. One value assumes constant unloaded force. A different finish value gives a linear estimate between the two. The site starts unknown machines at zero and allows either endpoint to be edited. Hammer Strength specifies approximately 2 kg starting resistance per workarm for the PL-BI. Its change across travel is unknown. [Manufacturer specifications](https://shop.lifefitness.com/products/hammer-strength-plate-loaded-seated-biceps)

Set `reference_only` to true inside `base_resistance` when the quoted
rating has an unspecified contact point or includes a contribution from
the user's weight. Record that proportion as `user_weight_fraction` if
known. The site displays the source and excludes the rating from the
calculation until the user supplies a compatible measurement.

For a plate-only reference force R, total force at each position is B + R × L/Lref, with unloaded handle force B and custom plate mass L. For a reported force that already includes B, use B + (R − B) × L/Lref. Reported records may set the boolean `reference_includes_base`. The default for records without this field preserves the reference values by assuming the base was included. The Git record and its fitted coefficients always describe the original reference.

## Comparing resistance and strength

For a single-joint movement, the site compares external joint torque to an angle-specific capacity in N·m. It multiplies contact force in newtons by the limb’s share of the load and the perpendicular joint-to-force-line distance in metres. A scaled side view determines this arm for tangential rotary contact. Joint flexion is zero at full extension. Without calibrated anatomy the controls expose an assumed angle range and constant arm. The reported preacher curl has this limitation.

Add measurements as ordered `[flexion_degrees, torque_Nm]` pairs in a strength record with matching `movement`, `name`, and `source`. A lifter can also enter personal readings directly in the browser. Use the same joint action, posture, grip, and unilateral or bilateral basis. The study profile uses group-mean maximum elbow-flexion torque at 56°, 70° and 84°. The other included profile is explicitly synthetic. [Yang et al., Table 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC4135202/)

The first position at which demand reaches available capacity estimates a quasi-static limit for the selected load and strength settings. Highest demand divided by capacity identifies the likeliest sticking position under proportional strength loss. Available strength (%) is a scenario input. The model does not forecast fatigue over repetitions. It compares only overlapping angles. For sparse reports and cam poses it evaluates recorded positions by default. Enabling the fitted resistance function estimates demand between poses. For the crossing calculation the browser samples this function, includes the anatomical and strength knots, and linearly locates the crossing between adjacent compared positions. A crossing already exceeded at the beginning of the covered interval is reported as reached by that position. Compound movements have a force view only.

## Reading the result

Plate mass is in kg. Contact force is a magnitude in N and kgf (1 kgf = 9.80665 N). Omit the mass for N per kg of added plates. Supply the mass carried by the modeled assembly. For independent arms use the plates on one arm. A shared bar yields total contact force across both hands. Each pose uses its own pixel scale, which cancels in the force ratios.

| Mechanism | Calculation | Positions reported |
| --- | --- | --- |
| Rigid lever | Plate weight times horizontal pivot-to-plate offset divided by pivot-to-contact radius | Continuous model over the photographed grip-angle sweep |
| Two fixed axles with a single belt span | Balance gravity torque at the loading axle to find belt tension. Multiply tension by the perpendicular distance from the output axle to the belt line and divide by grip radius. | Observed grip angles only. Each pose has its own belt tangent. |
| Straight sled | Plate weight times the vertical rise per unit travel along the rail | Constant along the rail |
| Cradle with tie rods | Plate weight per side times the vertical speed of its hub divided by the full 3D hand speed | Travel along the converging hand path |

Rotary results describe force tangent to the grip path unless the observation specifies a direct pull line, as on a chain-actuated belt squat. When two loading stations share a lever, their gravity moments are weighted by their fractions of the added plate mass. Sled results describe force along the rail. Zero and 100% refer to the first and last photos. The solver assumes quasi-static balance, a level side projection and ideal bearings and belt. Machine self-weight, counterweights, friction and acceleration require additional measurements. Anatomical joint torque also requires the user's joint positions and force direction.

Pixel landmarks are estimates. Small changes to a short perpendicular moment arm can greatly change the result. Compare overlays with the original photos and rerun with plausible alternative points to see how much the result moves. Geometry checks reject evidently inconsistent rigid arms, reversed sequences within a sweep and impossible negative belt tension. They cannot validate hidden mechanisms or compensate for a tilted camera.

## Hammer Strength Seated Biceps (PL-BI)

The catalog models the Hammer Strength Plate-Loaded Seated Biceps (PL-BI) directly from side-view frames of the manufacturer's demonstration video, tracing the load arm, belt span, cam pivot, and grip across the stroke. [Original footage](https://www.youtube.com/watch?v=B27-cHMnlPE&t=17s)

An independent metric reference example is in `examples/hammer-strength-preacher-reference.json` for cross-checking against photo runs. Check that added load, contact point, side, and treatment of the unloaded mechanism match before comparing.

## Library

```python
import json
from pathlib import Path
from resistance_curves import estimate

observation = json.loads(Path("examples/belt-cam.json").read_text())
profile = estimate(observation, plate_kg=20)
print(profile["samples"][0]["force_kgf"])
```

The package also exports `moment_arm(pivot, start, end)` and `tangential_force(tension, cam_arm, grip_radius)`. Landmark coordinates use the square 1000-pixel frame with y increasing downward. Angles increase clockwise. The signed load-side balance uses a belt directed from the loading lever toward the output cam. All lengths in a moment-arm ratio must use the same unit.
