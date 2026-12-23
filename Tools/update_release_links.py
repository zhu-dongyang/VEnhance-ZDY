#!/usr/bin/env python3
"""Keep click-to-download links in docs in sync with the versioned IPA asset.

The CI release step renames the IPA to `VEnhance-ZDY-v<major>.<minor>.<patch>.ipa`
on every publish (version auto-increments). This script rewrites every
`VEnhance-ZDY.ipa` / `VEnhance-ZDY-vX.Y.Z.ipa` reference, including the
shields.io badge where a literal hyphen is encoded as `--`, so README's
one-click link always points at the asset that actually exists in the
`latest-build` Release.
"""
import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_FILES = ["README.md", "docs/构建与安装说明.md"]

FILE_RE = re.compile(r"VEnhance-ZDY(?:-v\d+\.\d+\.\d+)?\.ipa")
BADGE_RE = re.compile(r"Download-VEnhance--ZDY(?:-v\d+\.\d+\.\d+)?\.ipa")


def update_text(text: str, asset: str) -> str:
    text = FILE_RE.sub(asset, text)
    badge = "Download-" + asset.replace("VEnhance-ZDY", "VEnhance--ZDY", 1)
    text = BADGE_RE.sub(badge, text)
    return text


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--asset", required=True, help="new IPA asset name, e.g. VEnhance-ZDY-v1.0.1.ipa")
    parser.add_argument("--version", help="version without leading v (informational)")
    parser.add_argument("files", nargs="*", default=DEFAULT_FILES)
    args = parser.parse_args()

    if not re.fullmatch(r"VEnhance-ZDY-v\d+\.\d+\.\d+\.ipa", args.asset):
        print(f"invalid asset name: {args.asset}", file=sys.stderr)
        return 2

    changed = []
    for rel in args.files:
        path = ROOT / rel
        if not path.exists():
            continue
        old = path.read_text(encoding="utf-8")
        new = update_text(old, args.asset)
        if new != old:
            path.write_text(new, encoding="utf-8", newline="\n")
            changed.append(rel)

    if changed:
        print("Updated release links in: " + ", ".join(changed))
    else:
        print("Release links already point at " + args.asset)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
