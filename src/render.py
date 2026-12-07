"""Turn stroke data into a grayscale image.

Quick, Draw! "simplified" strokes are already scaled to a 0-255 box. We draw
them at 4x resolution and downsample, which gives smooth (anti-aliased) lines.
This is the only place strokes become pixels: training, evaluation and the
drawing UI all use it.
"""
import numpy as np
from PIL import Image, ImageDraw

from .config import IMG_SIZE


def normalize(strokes):
    """Apply Quick, Draw!'s own preprocessing to raw strokes (e.g. from the UI canvas):
    shift so the minimum x and y are 0, then scale uniformly so the largest value is 255."""
    xs = [x for s in strokes for x in s[0]]
    ys = [y for s in strokes for y in s[1]]
    x0, y0 = min(xs), min(ys)
    span = max(max(xs) - x0, max(ys) - y0) or 1.0
    k = 255.0 / span
    return [[[(x - x0) * k for x in sx], [(y - y0) * k for y in sy]] for sx, sy in strokes]


def truncate(strokes, fraction):
    """The first `fraction` of the points in drawing order (the doodle part-way through)."""
    total = sum(len(xs) for xs, _ in strokes)
    budget = max(1, round(fraction * total))
    out = []
    for xs, ys in strokes:
        if budget <= 0:
            break
        out.append([xs[:budget], ys[:budget]])  # cuts the last stroke mid-way if needed
        budget -= len(xs)
    return out


def render(strokes, size=IMG_SIZE, fraction=1.0):
    """strokes: list of [xs, ys] in 0..255. Returns uint8 array (size, size), ink = 255.

    fraction < 1 keeps only the first part of the drawing (see truncate) and re-scales
    it to fill the box, the same way the app handles a drawing that isn't finished yet.
    """
    if fraction < 1:
        strokes = normalize(truncate(strokes, fraction))
    big = size * 4
    scale = (big - 1) / 255.0
    img = Image.new("L", (big, big), 0)
    draw = ImageDraw.Draw(img)
    for xs, ys in strokes:
        pts = [(x * scale, y * scale) for x, y in zip(xs, ys)]
        if len(pts) == 1:
            pts = pts * 2
        draw.line(pts, fill=255, width=8, joint="curve")
    return np.asarray(img.resize((size, size), Image.LANCZOS), dtype=np.uint8)


RAMP_MIN = 0.25  # dimmest ink in channels 1 and 2, so early ink is still visible


def render3(strokes, size=IMG_SIZE, fraction=1.0):
    """3-channel version of render, which also keeps *how* the drawing was made.

    A plain bitmap forgets the drawing order and the pen direction, e.g. which way
    someone draws a circle (a habit that differs by country). So:
      channel 0: the ink, exactly the same image as render()
      channel 1: drawing order, from dim (first ink) to bright (last ink)
      channel 2: stroke direction, every stroke from dim (start) to bright (end)
    Channels 1 and 2 go by the length of the line, not by the number of points, so
    the dataset's simplified strokes and the app's dense canvas strokes look alike.
    Returns a uint8 array (3, size, size).
    """
    if fraction < 1:
        strokes = normalize(truncate(strokes, fraction))
    ink = render(strokes, size)  # channel 0

    big = size * 4
    scale = (big - 1) / 255.0
    strokes = [np.column_stack([xs, ys]).astype(np.float64) * scale for xs, ys in strokes if len(xs)]
    # length of every line segment, per stroke
    seg_lens = [np.hypot(*np.diff(s, axis=0).T) for s in strokes]
    total = sum(lens.sum() for lens in seg_lens) or 1.0

    order_img = Image.new("L", (big, big), 0)
    direction_img = Image.new("L", (big, big), 0)
    order_draw = ImageDraw.Draw(order_img)
    direction_draw = ImageDraw.Draw(direction_img)
    r = 4  # half the line width (8), for round ends so segments join without gaps
    done = 0.0  # ink length drawn before this stroke
    for s, lens in zip(strokes, seg_lens):
        if len(s) == 1:  # a dot: one zero-length segment
            s, lens = np.vstack([s, s]), np.zeros(1)
        stroke_len = lens.sum() or 1.0
        along = 0.0  # ink length drawn before this segment, within the stroke
        for i in range(len(s) - 1):
            mid = along + lens[i] / 2  # brightness at the middle of the segment
            order = int(255 * (RAMP_MIN + (1 - RAMP_MIN) * (done + mid) / total))
            direction = int(255 * (RAMP_MIN + (1 - RAMP_MIN) * mid / stroke_len))
            (x0, y0), (x1, y1) = s[i], s[i + 1]
            for draw, value in ((order_draw, order), (direction_draw, direction)):
                draw.line([(x0, y0), (x1, y1)], fill=value, width=8)
                draw.ellipse([x1 - r, y1 - r, x1 + r, y1 + r], fill=value)
            along += lens[i]
        done += lens.sum()

    small = [np.asarray(img.resize((size, size), Image.LANCZOS), dtype=np.uint8)
             for img in (order_img, direction_img)]
    return np.stack([ink, *small])
