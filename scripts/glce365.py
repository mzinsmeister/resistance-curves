"""Axial illustration for the two GLCE365 setups, in rectified pose pixels."""

from math import atan2, cos, radians, sin

from PIL import Image, ImageDraw


def side_view(pose, seated):
    """Keep the observed contacts exact. Other hardware illustrates the load path."""
    image = Image.new("RGB", (2000, 2000), "#fafbfd")
    draw = ImageDraw.Draw(image)
    pivot, hub, roller = (pose[key] for key in ("pivot", "plates", "grip"))
    x, y = pivot
    angle = atan2(hub[1] - y, hub[0] - x)

    def point(distance, degrees=0):
        a = angle + radians(degrees)
        return x + distance * cos(a), y + distance * sin(a)

    def disc(p, r, color):
        a, b = p
        draw.ellipse(tuple(round(2 * v) for v in (a-r, b-r, a+r, b+r)), fill=color)

    def tube(a, b, width, color, highlight):
        for size, fill in ((width, color), (width * .67, highlight)):
            draw.line([(round(2*i), round(2*j)) for i, j in (a, b)], fill, round(2*size))
            for p in (a, b):
                disc(p, size/2, fill)

    # Fixed bench and pivot support. The roller on the unused arm rotates too.
    steel = "#9cabb8", "#c5cfd7"
    pads = "#455469", "#617084"
    frame = "#344658", "#53667a"
    tube((x-180, 953), (995, 953), 39, *steel)
    tube((x+159, 940), pivot, 42, *steel)
    tube((x+42, y+127), (998, y+174), 26, *steel)
    tube((x+87, y+89), (985, y+(158 if seated else 89)), 70, *pads)
    if seated:
        tube((932, y+110), (998, y-209), 68, *pads)
    lower = roller if seated else point(310, -36.5)
    upper = point(285, 65) if seated else roller
    # The sleeve crosses the lower roller arm at a right angle.
    dx, dy = lower[0] - x, lower[1] - y
    length = (dx**2 + dy**2)**.5
    ux, uy = -dy / length, dx / length

    def sleeve(offset):
        return hub[0] + offset * ux, hub[1] + offset * uy

    collar = sleeve(-73)
    tube(lower, pivot, 36, *frame)
    tube(pivot, upper, 36, *frame)
    tube(point(68, 65), collar, 34, *frame)
    tube(sleeve(-213), sleeve(205), 17, *steel)
    for offset, radius in ((-7, 144), (17, 81), (35, 67)):
        a, b = sleeve(offset)
        dx, dy = radius * uy, -radius * ux
        tube((a-dx, b-dy), (a+dx, b+dy), 18, *pads)
    for p in (upper, lower):
        for r, color in ((46, "#283948"), (40, "#4e6175"), (30, "#394d60"), (11, "#b4c2cd")):
            disc(p, r, color)
    disc(pivot, 25, "#2c3949")
    disc(pivot, 15, "#b9c9d6")
    return image.resize((1000, 1000), Image.Resampling.LANCZOS)
