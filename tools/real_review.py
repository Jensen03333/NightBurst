"""Prepare anonymous, native-resolution crops. No mapping or named PNG is read here."""
from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from nightburst.real import REAL, frozen_config


def patch(image, point, width, height):
    x, y = point
    if image.width < width or image.height < height:
        raise ValueError("The review crop is larger than the input")
    left = min(max(x - width//2, 0), image.width-width)
    top = min(max(y - height//2, 0), image.height-height)
    return image.crop((left, top, left+width, top+height))


def sheet(folder: Path, spec):
    grid = Image.new("RGB", (3*250, 3*280), "#12191b")
    draw = ImageDraw.Draw(grid)
    for i in range(9):
        x, y = 250*(i%3), 280*(i//3)
        label = f"P{i+1:02}"
        draw.text((x+5,y+2), label, fill="white", font=ImageFont.load_default(16))
        with Image.open(folder / "blind" / (label + ".png")) as tile:
            if tile.size != tuple(spec["roi"][2:]):
                raise ValueError("Unexpected review image dimensions")
            grid.paste(patch(tile, spec["points"]["detail"], 244, 162), (x,y+23))
            grid.paste(patch(tile, spec["points"]["shadow"], 244, 86), (x,y+188))
    grid.save(folder / "blind" / "grid.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=REAL)
    args = parser.parse_args()
    for spec in frozen_config()["scenes"]:
        sheet(args.folder/spec["id"], spec)


if __name__ == "__main__":
    main()
