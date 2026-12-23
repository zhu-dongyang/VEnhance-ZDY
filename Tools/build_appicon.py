#!/usr/bin/env python3
"""Generate the iOS AppIcon.appiconset from a 1024+ px square source image.

Usage:
    python Tools/build_appicon.py Tools/icon_source/VEnhanceIcon.png
"""
import json
import sys
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
ICONSET = ROOT / "VEnhance-ZDY" / "Resources" / "Assets.xcassets" / "AppIcon.appiconset"

# (destination filename, point size, scale)
IPHONE_ENTRIES = [
    ("Icon-20@2x.png", 20, 2),
    ("Icon-20@3x.png", 20, 3),
    ("Icon-29@2x.png", 29, 2),
    ("Icon-29@3x.png", 29, 3),
    ("Icon-40@2x.png", 40, 2),
    ("Icon-40@3x.png", 40, 3),
    ("Icon-60@2x.png", 60, 2),
    ("Icon-60@3x.png", 60, 3),
]


def main() -> int:
    if len(sys.argv) != 2:
        print("Usage: python Tools/build_appicon.py <source.png>", file=sys.stderr)
        return 2
    src = Path(sys.argv[1])
    if not src.is_file():
        print(f"Source not found: {src}", file=sys.stderr)
        return 2

    with Image.open(src) as im:
        im = im.convert("RGB")
        if im.width != im.height:
            print("Source icon must be square", file=sys.stderr)
            return 2
        if im.width < 1024:
            print("Source icon must be at least 1024x1024", file=sys.stderr)
            return 2
        if im.width > 1024:
            im = im.resize((1024, 1024), Image.Resampling.LANCZOS)

        ICONSET.mkdir(parents=True, exist_ok=True)
        images = []
        for filename, point_size, scale in IPHONE_ENTRIES:
            px = point_size * scale
            out = im.resize((px, px), Image.Resampling.LANCZOS)
            out.save(ICONSET / filename, format="PNG", optimize=True)
            images.append({
                "filename": filename,
                "idiom": "iphone",
                "scale": f"{scale}x",
                "size": f"{point_size}x{point_size}",
            })
            print(f"wrote {filename} ({px}x{px})")

        im.save(ICONSET / "Icon-1024.png", format="PNG", optimize=True)
        images.append({
            "filename": "Icon-1024.png",
            "idiom": "ios",
            "platform": "ios",
            "size": "1024x1024",
        })
        print("wrote Icon-1024.png (1024x1024)")

        contents = {
            "images": images,
            "info": {
                "author": "xcode",
                "version": 1,
            },
        }
        (ICONSET / "Contents.json").write_text(
            json.dumps(contents, indent=2) + "\n", encoding="utf-8"
        )
        print(f"wrote Contents.json ({len(images)} entries)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
