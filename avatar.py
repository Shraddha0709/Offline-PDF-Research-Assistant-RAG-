"""Sumi - the cartoon face of Sumago AI. Drawn with Pillow (no internet / no image file needed)."""
import os
from PIL import Image, ImageDraw

AVATAR_PATH = os.path.join("assets", "sumi.png")


def _draw(size=256):
    S = 4                      # supersampling for smooth edges
    W = size * S
    img = Image.new("RGBA", (W, W), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)

    def p(x):                  # 0..100 -> pixels
        return x * W / 100.0

    def ell(cx, cy, rx, ry, **kw):
        d.ellipse([p(cx - rx), p(cy - ry), p(cx + rx), p(cy + ry)], **kw)

    # background circle (soft purple)
    ell(50, 50, 49, 49, fill=(189, 167, 245, 255))
    # sparkles
    for (sx, sy, r) in [(16, 20, 3.2), (86, 28, 2.4), (80, 84, 2.8)]:
        d.polygon([(p(sx), p(sy - r * 1.6)), (p(sx + r * .5), p(sy - r * .5)),
                   (p(sx + r * 1.6), p(sy)), (p(sx + r * .5), p(sy + r * .5)),
                   (p(sx), p(sy + r * 1.6)), (p(sx - r * .5), p(sy + r * .5)),
                   (p(sx - r * 1.6), p(sy)), (p(sx - r * .5), p(sy - r * .5))],
                  fill=(255, 255, 255, 230))

    hair = (58, 36, 92, 255)
    skin = (255, 218, 190, 255)
    # back hair
    ell(50, 50, 33, 36, fill=hair)
    d.rounded_rectangle([p(17), p(48), p(83), p(82)], radius=p(10), fill=hair)
    # neck + shoulders (top)
    d.rounded_rectangle([p(40), p(70), p(60), p(90)], radius=p(4), fill=skin)
    d.pieslice([p(20), p(80), p(80), p(135)], 180, 360, fill=(120, 90, 200, 255))
    # face
    ell(50, 52, 26, 28, fill=skin)
    # fringe
    d.pieslice([p(22), p(18), p(78), p(70)], 180, 360, fill=hair)
    d.polygon([(p(24), p(44)), (p(36), p(30)), (p(50), p(44)), (p(62), p(30)), (p(76), p(44)),
               (p(76), p(36)), (p(50), p(20)), (p(24), p(36))], fill=hair)
    # eyes
    for ex in (39, 61):
        ell(ex, 54, 5.2, 6.4, fill=(40, 30, 60, 255))
        ell(ex + 1.6, 51.6, 1.9, 2.1, fill=(255, 255, 255, 255))
        ell(ex - 1.5, 56.5, 1.0, 1.0, fill=(255, 255, 255, 200))
    # blush
    for bx in (30, 70):
        ell(bx, 63, 4.6, 2.8, fill=(255, 150, 160, 150))
    # smile
    d.arc([p(42), p(58), p(58), p(72)], 20, 160, fill=(150, 60, 80, 255), width=int(p(1.6)))
    # headset
    d.arc([p(18), p(22), p(82), p(78)], 195, 345, fill=(235, 235, 250, 255), width=int(p(3)))
    for hx in (19, 81):
        d.rounded_rectangle([p(hx - 4), p(46), p(hx + 4), p(62)], radius=p(3), fill=(235, 235, 250, 255))
    d.line([p(81), p(60), p(72), p(74)], fill=(235, 235, 250, 255), width=int(p(1.6)))
    ell(71, 75, 2.6, 2.6, fill=(255, 255, 255, 255))

    return img.resize((size, size), Image.LANCZOS)


def ensure_avatar(path=AVATAR_PATH):
    """Create assets/sumi.png the first time and return its path."""
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        _draw(256).save(path)
    return path
