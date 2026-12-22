#!/usr/bin/env python3
"""Generate podcast cover art candidates.

Apple wants square art, 1400x1400 minimum, 3000x3000 max, RGB JPEG or PNG.
We render at 2000x2000 — comfortably above the floor, sane file size.
"""
import math
import pathlib
import random

from PIL import Image, ImageDraw, ImageFont

SIZE = 2000
OUT = pathlib.Path(__file__).parent / "art"
OUT.mkdir(exist_ok=True)

TITLE = "MORNING"
TITLE2 = "BRIEF"
SUB = "A DAILY PERSONAL BRIEFING"


def font(path: str, size: int, index: int = 0):
    try:
        return ImageFont.truetype(path, size, index=index)
    except Exception:
        return ImageFont.load_default(size)


AVENIR = "/System/Library/Fonts/Avenir Next.ttc"
AVENIR_COND = "/System/Library/Fonts/Avenir Next Condensed.ttc"
FUTURA = "/System/Library/Fonts/Supplemental/Futura.ttc"
GEORGIA = "/System/Library/Fonts/Supplemental/Georgia.ttf"


def centered(d, y, text, f, fill, letterspace=0):
    if not letterspace:
        w = d.textbbox((0, 0), text, font=f)[2]
        d.text(((SIZE - w) / 2, y), text, font=f, fill=fill)
        return
    widths = [d.textbbox((0, 0), c, font=f)[2] for c in text]
    total = sum(widths) + letterspace * (len(text) - 1)
    x = (SIZE - total) / 2
    for c, w in zip(text, widths):
        d.text((x, y), c, font=f, fill=fill)
        x += w + letterspace


# ---------------------------------------------------------------- A: bold type
def option_a():
    bg = (16, 18, 24)
    accent = (255, 122, 69)
    img = Image.new("RGB", (SIZE, SIZE), bg)
    d = ImageDraw.Draw(img)

    big = font(AVENIR_COND, 430, index=4)   # heavy condensed
    sub = font(AVENIR, 62, index=0)

    centered(d, 620, TITLE, big, (245, 245, 240))
    centered(d, 1030, TITLE2, big, accent)

    # thin rule under the wordmark
    d.rectangle([560, 1520, SIZE - 560, 1528], fill=(90, 95, 108))
    centered(d, 1600, SUB, sub, (150, 156, 168), letterspace=10)

    img.save(OUT / "cover_A_bold.png")


# ------------------------------------------------------------------ B: signal
def option_b():
    top, bottom = (10, 12, 20), (28, 22, 44)
    img = Image.new("RGB", (SIZE, SIZE), top)
    d = ImageDraw.Draw(img)
    for y in range(SIZE):                      # vertical gradient
        t = y / SIZE
        d.line([(0, y), (SIZE, y)],
               fill=tuple(int(top[i] + (bottom[i] - top[i]) * t) for i in range(3)))

    # centred waveform bars
    random.seed(7)
    n, cy = 46, 880
    bw, gap = 22, 16
    total = n * bw + (n - 1) * gap
    x = (SIZE - total) / 2
    for i in range(n):
        env = math.sin(math.pi * i / (n - 1)) ** 0.75      # tall in middle
        h = int((90 + random.random() * 520) * env) + 18
        t = i / (n - 1)
        col = (int(90 + 165 * t), int(190 - 60 * t), 255)
        d.rounded_rectangle([x, cy - h, x + bw, cy + h], radius=bw // 2, fill=col)
        x += bw + gap

    big = font(AVENIR, 200, index=6)
    sub = font(AVENIR, 54, index=0)
    centered(d, 1290, "Morning Brief", big, (240, 242, 250))
    centered(d, 1560, SUB, sub, (128, 138, 168), letterspace=9)

    img.save(OUT / "cover_B_signal.png")


# --------------------------------------------------------------------- C: map
def option_c():
    bg = (247, 244, 236)
    ink = (26, 32, 44)
    accent = (196, 82, 48)
    img = Image.new("RGB", (SIZE, SIZE), bg)
    d = ImageDraw.Draw(img)

    # node graph — the show's job is building a map of the field
    random.seed(3)
    nodes = []
    for _ in range(26):
        nodes.append((random.uniform(180, SIZE - 180), random.uniform(180, 1180)))
    for i, (x1, y1) in enumerate(nodes):
        dists = sorted(
            ((math.dist((x1, y1), (x2, y2)), j) for j, (x2, y2) in enumerate(nodes) if j != i)
        )[:2]
        for _, j in dists:
            d.line([nodes[i], nodes[j]], fill=(196, 190, 176), width=3)
    for i, (x, y) in enumerate(nodes):
        r = 16 if i % 5 else 30
        col = accent if i % 5 == 0 else ink
        d.ellipse([x - r, y - r, x + r, y + r], fill=col)

    big = font(GEORGIA, 235)
    sub = font(AVENIR, 52, index=0)
    centered(d, 1330, "Morning Brief", big, ink)
    d.rectangle([700, 1680, SIZE - 700, 1686], fill=accent)
    centered(d, 1760, SUB, sub, (120, 116, 106), letterspace=9)

    img.save(OUT / "cover_C_map.png")


# ------------------------------------------------------- D: mark (wordless)
# The node graph from option C with the wordmark removed, rendered from one
# function at any size. A podcast cover is read at thumbnail size in a feed
# list, and the app icon is read at about 180px on a home screen; set type
# small enough to survive both and it is unreadable in either. So the mark
# carries the identity and the words are dropped entirely.
MARK_BG, MARK_INK, MARK_ACCENT, MARK_LINE = (247, 244, 236), (26, 32, 44), (196, 82, 48), (196, 190, 176)


def mark(size: int, n: int = 11, seed: int = 3) -> Image.Image:
    """The wordless node-graph mark. Geometry scales with `size`."""
    k = size / 512.0                      # tuned at icon size, scaled from there
    r_small, r_big = 13 * k, 26 * k
    width, margin = max(1, round(6 * k)), 70 * k

    img = Image.new("RGB", (size, size), MARK_BG)
    d = ImageDraw.Draw(img)
    random.seed(seed)
    pts, tries = [], 0
    min_gap = (size - 2 * margin) / (n ** 0.5) * 0.85
    while len(pts) < n and tries < 4000:
        tries += 1
        pt = (random.uniform(margin, size - margin), random.uniform(margin, size - margin))
        if all(math.dist(pt, q) > min_gap for q in pts):
            pts.append(pt)

    for i, (x1, y1) in enumerate(pts):
        near = sorted((math.dist((x1, y1), (x2, y2)), j)
                      for j, (x2, y2) in enumerate(pts) if j != i)[:2]
        for _, j in near:
            d.line([pts[i], pts[j]], fill=MARK_LINE, width=width)
    for i, (x, y) in enumerate(pts):
        big = (i % 4 == 0)
        r = r_big if big else r_small
        d.ellipse([x - r, y - r, x + r, y + r], fill=MARK_ACCENT if big else MARK_INK)
    return img


def option_d():
    mark(SIZE).save(OUT / "cover_D_mark.png")


def write_icons():
    """The home-screen icons, from the same mark as the cover."""
    web = pathlib.Path(__file__).resolve().parent.parent / "web"
    art = mark(512)
    art.save(web / "icon-512.png")
    art.resize((192, 192), Image.LANCZOS).save(web / "icon-192.png")
    print(f"wrote {web.name}/icon-192.png and icon-512.png")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Generate podcast cover art candidates.")
    ap.add_argument("--icons", action="store_true",
                    help="also regenerate the web app icons from the same mark")
    args = ap.parse_args()

    option_a(); option_b(); option_c(); option_d()
    for p in sorted(OUT.glob("cover_*.png")):
        print(f"{p.name}  {p.stat().st_size // 1024} KB")
    if args.icons:
        write_icons()
