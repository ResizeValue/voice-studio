"""Draw the app icon: orange voice bars on a dark rounded tile. Writes assets/icon.ico + icon.png.

    python tools/make_icon.py
Drawn at 1024 px and downsampled per size, so small sizes stay crisp.
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
BG_TOP, BG_BOTTOM = (34, 40, 49), (12, 14, 17)
ORANGE = (240, 138, 36)
BARS = [0.20, 0.42, 0.70, 0.92, 0.70, 0.42, 0.20]  # bar heights, symmetric like a spoken syllable


def draw(size: int = 1024) -> Image.Image:
    image = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    tile = Image.new("RGBA", (size, size))
    gradient = ImageDraw.Draw(tile)
    for y in range(size):
        k = y / (size - 1)
        gradient.line([(0, y), (size, y)], fill=tuple(round(a + (b - a) * k) for a, b in zip(BG_TOP, BG_BOTTOM)) + (255,))
    mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, size - 1, size - 1], radius=size * 0.22, fill=255)
    image.paste(tile, (0, 0), mask)
    # a thin inner rim gives the tile an edge on dark taskbars
    rim = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    ImageDraw.Draw(rim).rounded_rectangle([size * .012] * 2 + [size * .988] * 2, radius=size * 0.21,
                                          outline=(255, 255, 255, 28), width=max(2, size // 128))
    image.alpha_composite(rim)
    bars = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    pen = ImageDraw.Draw(bars)
    width, gap = size * 0.075, size * 0.035
    total = len(BARS) * width + (len(BARS) - 1) * gap
    x = (size - total) / 2
    for height in BARS:
        h = size * 0.62 * height
        top, bottom = size / 2 - h / 2, size / 2 + h / 2
        pen.rounded_rectangle([x, top, x + width, bottom], radius=width / 2, fill=ORANGE + (255,))
        x += width + gap
    glow = bars.filter(ImageFilter.GaussianBlur(size * 0.03))
    glow.putalpha(glow.getchannel("A").point(lambda a: a * 0.45))
    image.alpha_composite(glow)
    image.alpha_composite(bars)
    return image


def main() -> None:
    assets = ROOT / "assets"
    assets.mkdir(exist_ok=True)
    big = draw()
    big.resize((512, 512), Image.LANCZOS).save(assets / "icon.png")
    # the window serves files from ui/ only: its own copy for the side bar
    big.resize((96, 96), Image.LANCZOS).save(ROOT / "ui" / "icon.png")
    sizes = [16, 20, 24, 32, 40, 48, 64, 128, 256]
    frames = [big.resize((s, s), Image.LANCZOS) for s in sizes]
    frames[-1].save(assets / "icon.ico", sizes=[(s, s) for s in sizes], append_images=frames[:-1])
    print("icon:", assets / "icon.ico")


if __name__ == "__main__":
    main()
