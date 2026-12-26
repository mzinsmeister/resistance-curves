"""Side-view illustrations for records without a distributable photograph.

Coordinates are in the observation's 1000 px square. Complex numbers represent
x + y*j (y down), so multiplying by a unit direction rotates a part in plane.
Only the recorded landmarks are measurements. Context such as upholstery,
tube widths, supports and disc outlines is illustrative and never enters the fit.
"""

from cmath import rect
from dataclasses import dataclass
from math import pi

from PIL import Image, ImageDraw, ImageOps

from scripts.glce365 import side_view

STEEL = "#8498aa", "#c5d2dc"
BEAM = "#31485e", "#597489"
PAD = "#1f2c40", "#3b4d65"
CHROME = "#778fa3", "#edf3f7"


def unit(vector):
    return vector / abs(vector)


class Assembly:
    def __init__(self):
        self.image = Image.new("RGB", (2000, 2000), "white")
        self.draw = ImageDraw.Draw(self.image)

    def disc(self, p, radius, color):
        x, y = p.real, p.imag
        self.draw.ellipse(tuple(round(2 * v) for v in
                                (x - radius, y - radius, x + radius, y + radius)), color)

    def tube(self, width, *points, finish=STEEL):
        for size, color in zip((width, width * .72), finish):
            self.draw.line([(round(2 * p.real), round(2 * p.imag)) for p in points],
                           color, round(2 * size), joint="curve")
            for p in points:
                self.disc(p, size / 2, color)

    def pin(self, center, radius):
        for scale, color in ((1, BEAM[0]), (.82, STEEL[0]), (.61, CHROME[1]), (.34, PAD[1])):
            self.disc(center, radius * scale, color)

    def plate(self, hub, radius):
        for scale, color in ((1, "#435466"), (.96, "#697d8b"), (.88, "#536776"), (.83, "#718490")):
            self.disc(hub, radius * scale, color)
        for k in range(3):
            a = 2 * pi * k / 3
            slot = [hub + rect(.68 * radius, a + offset) for offset in (-.24, 0, .24)]
            self.tube(.14 * radius, *slot, finish=PAD)
        self.pin(hub, radius * .32)

    def finish(self):
        return self.image.resize((1000, 1000), Image.Resampling.LANCZOS)


# Fixed context in the first pose. The rail transform follows small framing
# changes between video frames. The moving equipment follows the contact.
@dataclass(frozen=True)
class Sled:
    contact: str
    disc_radius: int
    width: int
    base: tuple
    supports: tuple
    pads: tuple


SLEDS = {
    "arsenal-strength-linear-hack-squat": Sled(
        "shoulder", 91, 28, (60+748j, 913+748j),
        ((95+748j, 95+426j), (531+675j, 588+748j), (877+748j, 783+578j)),
        ((620+709j, 857+508j),)),
    "hammer-strength-plate-loaded-hack-squat": Sled(
        "shoulder", 56, 16, (322+698j, 700+698j),
        ((665+698j, 634+438j), (419+660j, 419+698j), (330+698j, 283+610j)),
        ((283+583j, 358+654j),)),
    "hammer-strength-plate-loaded-linear-leg-press": Sled(
        "foot", 54, 17, (236+669j, 712+669j),
        ((275+669j, 301+607j, 446+582j), (446+582j, 446+669j), (699+669j, 658+411j)),
        ((210+516j, 315+605j), (315+605j, 386+575j))),
    "panatta-1hp586-leg-press-45": Sled(
        "foot", 68, 23, (210+706j, 901+706j),
        ((233+706j, 245+594j, 382+671j, 477+607j), (405+706j, 477+607j),
         (833+706j, 872+624j, 878+522j, 846+397j, 777+323j, 691+356j)),
        ((154+481j, 342+635j), (342+635j, 421+583j))),
    "precor-discovery-angled-leg-press": Sled(
        "foot", 78, 28, (32+672j, 877+672j),
        ((53+672j, 64+276j), (392+589j, 456+672j), (540+672j, 576+583j, 801+528j, 820+672j)),
        ((550+567j, 657+576j), (657+576j, 861+426j))),
    "precor-discovery-hack-squat": Sled(
        "hip", 91, 25, (109+741j, 921+741j),
        ((265+741j, 307+630j), (355+710j, 355+741j), (837+741j, 768+237j), (176+741j, 63+459j)),
        ((60+424j, 190+573j, 328+640j),)),
    "technogym-pure-strength-calf": Sled(
        "seat", 50, 16, (249+698j, 709+698j),
        ((286+698j, 355+467j), (535+640j, 566+698j), (698+698j, 657+615j)),
        ((615+678j, 680+611j),)),
    "technogym-pure-strength-linear-leg-press": Sled(
        "foot", 53, 16, (264+677j, 747+677j),
        ((297+677j, 326+593j, 478+591j), (478+591j, 478+677j), (736+677j, 693+409j)),
        ((233+495j, 346+598j), (346+598j, 425+569j))),
}


def draw_sled(canvas, spec, pose, start):
    low, high = complex(*pose["rail_low"]), complex(*pose["rail_high"])
    origin = complex(*start["rail_low"])
    transform = (high - low) / (complex(*start["rail_high"]) - origin)
    width = spec.width * abs(transform)
    uphill = unit(high - low)
    above = uphill * (1j if uphill.real < 0 else -1j)

    def fixed(line):
        return [low + (point - origin) * transform for point in line]

    beam = canvas.tube
    beam(width, *fixed(spec.base))
    for support in spec.supports:
        beam(width, *fixed(support))
    for pad in spec.pads:
        beam(width * 1.5, *fixed(pad), finish=PAD)
    beam(width * 1.7, low - width * above, high - width * above)
    beam(width * .65, low, high, finish=CHROME)
    for stop in (low, high):
        canvas.pin(stop, width * .72)

    contact = complex(*pose["grip"])
    hub = complex(*pose["plates"])
    bearing = low + uphill * ((hub - low) / uphill).real
    beam(width * 1.6, bearing - 2 * width * uphill, bearing + 2 * width * uphill, finish=BEAM)
    beam(width, bearing, hub, contact, finish=BEAM)
    if spec.contact == "foot":
        beam(width, contact - 2.5 * width * above, bearing, finish=BEAM)
    elif spec.contact == "shoulder":
        back = contact - 6 * width * uphill
        beam(width, bearing, back, finish=BEAM)
        beam(1.7 * width, back, contact, finish=PAD)
        beam(1.8 * width, contact - width * above, contact + 1.7 * width * above, finish=PAD)
    else:
        # The Precor hip cushion has an upright back. The calf sled carries
        # a short horizontal seat with the footrest fixed across the base.
        beam(1.28 * width, contact - 2.1 * spec.width * transform, contact + 1.6 * spec.width * transform, finish=PAD)
        if spec.contact == "hip":
            corner = contact + 1.5 * spec.width * transform
            beam(1.45 * width, corner, corner - 4.7j * spec.width * transform, finish=PAD)
    if "secondary_plates" in pose:
        other = complex(*pose["secondary_plates"])
        beam(width * 1.4, hub, other, finish=BEAM)
        canvas.plate(other, spec.disc_radius * abs(transform))
    canvas.plate(hub, spec.disc_radius * abs(transform))
    if spec.contact == "foot":
        # Show the contact face even when a nearer stack obscures the shoe.
        beam(1.1 * width, contact - 3.2 * width * above, contact + 3.2 * width * above, finish=PAD)


@dataclass(frozen=True)
class Lever:
    contact: str
    disc_radius: int
    width: int
    supports: tuple
    pads: tuple = ()


LEVERS = {
    "body-solid-gscr349-seated-calf-raise": Lever(
        "thigh", 63, 14, ((252+651j, 628+651j), (618+651j, 615+538j), (432+651j, 462+611j)),
        ((567+533j, 652+533j), (442+609j, 482+594j))),
    "gmwd-wj32-biceps-curl": Lever(
        "indexed", 69, 13, ((361+695j, 646+695j), (491+695j, 493+461j), (603+695j, 603+550j)),
        ((493+468j, 542+414j), (561+554j, 635+554j))),
    "gmwd-wj32-triceps-extension": Lever(
        "indexed", 157, 30, ((271+960j, 813+960j), (450+446j, 450+960j), (450+446j, 296+952j), (709+950j, 709+677j)),
        ((449+455j, 578+340j), (617+682j, 807+682j))),
    "hammer-strength-iso-lateral-bench-press": Lever(
        "bench", 124, 36, ((679+655j, 752+655j), (891+990j, 789+450j, 700+450j), (789+450j, 688+990j)),
        ((635+985j, 679+655j),)),
    "hammer-strength-iso-lateral-leg-curl": Lever(
        "roller", 43, 13, ((279+695j, 707+695j), (673+695j, 644+521j, 598+515j), (301+695j, 327+544j)),
        ((305+538j, 515+480j, 616+505j),)),
    "hammer-strength-iso-lateral-leg-extension": Lever(
        "shin", 70, 24, ((22+977j, 232+977j), (200+977j, 200+735j), (35+977j, 35+747j)),
        ((12+754j, 165+742j),)),
    "hammer-strength-iso-lateral-leg-press": Lever(
        "board", 125, 38, ((671+971j, 983+971j), (966+971j, 902+884j), (725+971j, 843+584j, 770+345j),
                          (968+971j, 843+584j)), ((902+884j, 999+636j),)),
    "hammer-strength-iso-lateral-shoulder-press": Lever(
        "shoulder", 124, 40, ((921+990j, 851+573j, 700+430j), (851+573j, 583+836j, 648+990j)),
        ((516+660j, 655+985j),)),
    "hammer-strength-seated-dip": Lever(
        "dip", 118, 34, ((110+910j, 963+910j), (141+910j, 358+557j, 507+440j),
                        (507+440j, 617+910j), (786+910j, 786+643j), (507+440j, 912+319j)),
        ((695+647j, 919+647j), (890+605j, 912+310j))),
    "single-arm-lever-curl": Lever(
        "example", 74, 34, ((172+921j, 743+921j), (500+921j, 500+500j), (172+921j, 500+500j)),
        ((360+426j, 462+513j),)),
    "steelflex-clpbc-plate-loaded-biceps-curl": Lever(
        "yoke", 148, 32, ((288+958j, 955+958j), (680+958j, 680+431j, 615+493j),
                         (680+657j, 502+667j), (859+958j, 859+694j)),
        ((528+536j, 730+331j), (792+697j, 960+697j))),
    "steelflex-plbc-biceps-curl": Lever(
        "yoke", 170, 37, ((20+912j, 642+912j), (152+912j, 152+430j, 200+430j)),
        ((27+288j, 157+440j),)),
}


def draw_lever(canvas, spec, pose, start):
    pivot, grip = complex(*pose["pivot"]), complex(*pose["grip"])
    hub = complex(*pose.get("observed_plate_center", pose["plates"]))
    shift = pivot - complex(*start["pivot"])
    radial = unit(grip - pivot)
    rotation = radial / unit(complex(*start["grip"]) - complex(*start["pivot"]))
    width = spec.width
    kind = spec.contact
    beam = canvas.tube
    for line in spec.supports:
        beam(width, *(p + shift for p in line))
    for pad in spec.pads:
        beam(1.7 * width, *(p + shift for p in pad), finish=PAD)

    if kind == "board":
        # IL-LP: the loading pins run obliquely across the axle view.
        # Show discs edge-on along each sleeve, centred on the recorded stack.
        outer = complex(*pose["secondary_plates"])
        direction = rotation * unit(1 + .35j)
        join = outer + direction * 53
        beam(width, pivot, join, finish=BEAM)
        beam(width, pivot, grip - direction * 164, grip, finish=BEAM)
        for center in (hub, outer):
            beam(width * .55, center - 132 * direction, center + 65 * direction, finish=CHROME)
            extent = direction * 1j * spec.disc_radius
            beam(width * .78, center - extent, center + extent, finish=PAD)
            canvas.pin(center, width * .46)
        face = rotation * unit(.56 + 1j)
        beam(width, grip - 111 * face, grip + 111 * face, finish=PAD)
    else:
        if kind == "thigh":
            beam(width, pivot, hub, finish=BEAM)
            beam(width, pivot + .42 * (hub - pivot), grip, grip + rotation * (6 - 61j), finish=BEAM)
        elif kind == "bench":
            beam(width, pivot, hub, grip, finish=BEAM)
        elif kind == "dip":
            beam(width, hub, pivot + rotation * (-156 - 9j), pivot, grip, finish=BEAM)
        elif kind == "shin":
            beam(width * 1.25, pivot - .8 * (hub - pivot), pivot, hub, finish=BEAM)
            beam(width * .52, pivot, grip, finish=CHROME)
        else:
            beam(width, hub, pivot, grip, finish=BEAM)
        if kind == "indexed":
            canvas.disc(pivot, width * 2.45, BEAM[0])
            canvas.disc(pivot, width * 2.22, BEAM[1])
            for i in range(12):
                canvas.disc(pivot + rect(width * 1.86, i * pi / 6), width * .15, CHROME[1])
        canvas.plate(hub, spec.disc_radius)
        if "pull_toward" in pose:
            hand = complex(*pose["pull_toward"])
            beam(width * .68, grip, hand, finish=CHROME)
            canvas.disc(hand, width * .72, PAD[0])
            canvas.pin(grip, width * .67)
        elif kind == "thigh":
            beam(width * 1.8, grip - 31 * rotation, grip + 31 * rotation, finish=PAD)
        elif kind == "roller":
            canvas.disc(grip, width * 2, PAD[0])
            canvas.pin(grip, width)
        elif kind == "shin":
            beam(width * 1.3, grip - 27 * radial, grip + 27 * radial, finish=PAD)
        elif kind == "dip":
            beam(width * 1.2, grip - 55 * radial, grip + 52 * radial, finish=PAD)
        else:
            canvas.disc(grip, width * .72, PAD[0])
            canvas.pin(grip, width * .44)
    canvas.pin(pivot, width * .92)


GLCE = {"body-solid-glce365-leg-extension", "body-solid-glce365-lying-leg-curl"}
ILLUSTRATED = GLCE | SLEDS.keys() | LEVERS.keys()


def illustrate(slug, pose, start):
    if slug in GLCE:
        return side_view(pose, seated=slug.endswith("extension"))
    canvas = Assembly()
    if slug in SLEDS:
        draw_sled(canvas, SLEDS[slug], pose, start)
    else:
        draw_lever(canvas, LEVERS[slug], pose, start)
    return canvas.finish()

def prepare_illustrations(slug, poses, directory):
    """Use one crop across the stroke so the viewer doesn't zoom between poses."""
    views = []
    boxes = []
    for i, pose in enumerate(poses):
        image = illustrate(slug, pose, poses[0])
        path = directory / f"assembly-{i}.png"
        image.save(path)
        views.append(path)
        boxes.append(ImageOps.invert(image).getbbox())
        for key in ("joint", "distal", "proximal", "scale_start", "scale_end"):
            if key in pose:
                x, y = pose[key]
                boxes.append((x, y, x, y))
    left, top, right, bottom = zip(*boxes)
    span = min(max(right) - min(left), max(bottom) - min(top))
    # Reserve room for arrows across the entire stroke. A swivel's force
    # arrow lies between the mount and the hand, already inside the drawing.
    reach = .22 * span
    for pose in poses:
        if "pull_toward" not in pose:
            x, y = pose["grip"]
            boxes.append((x - reach, y - reach, x + reach, y + reach))
        for key in ("plates", "secondary_plates", "observed_plate_center"):
            if key in pose:
                x, y = pose[key]
                boxes.append((x, y, x, y + reach))
    left, top, right, bottom = zip(*boxes)
    margin = .06 * span
    viewport = (min(left) - margin, max(right) + margin,
                min(top) - 2 * margin, max(bottom) + 2 * margin)
    return views, viewport
