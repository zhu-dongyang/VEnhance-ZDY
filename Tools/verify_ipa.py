#!/usr/bin/env python3
"""Verify that a built IPA contains all required model weights and frameworks."""
import argparse
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("ipa", type=Path)
    p.add_argument("--set", choices=["core", "balanced", "all"], default="core")
    args = p.parse_args()

    manifest = json.loads((ROOT / "Tools" / "model_manifest.json").read_text(encoding="utf-8"))
    with zipfile.ZipFile(args.ipa) as z:
        names = set(z.namelist())
        # A manually zipped IPA stores entries as "Payload/App.app/..."; Xcode's
        # -exportArchive may prefix them. Accept both forms.
        app = "Payload/VEnhance-ZDY.app/"
        if not any(n.startswith(app) for n in names):
            match = next((n for n in names if "/Payload/VEnhance-ZDY.app/" in n), None)
            if not match:
                print("FATAL: Payload/VEnhance-ZDY.app not found", file=sys.stderr)
                return 1
            app = match.split("/Payload/VEnhance-ZDY.app/")[0] + "/Payload/VEnhance-ZDY.app/"

        missing = []
        for item in manifest["sets"][args.set]:
            expected = app + "Models/" + item["dest"]
            if expected not in names:
                missing.append(item["dest"])
        # ncnn / glslang / openmp / MoltenVK are STATIC libraries linked into the
        # main executable, so they do not appear as separate files in Frameworks/.
        critical = [
            app + "VEnhance-ZDY",
            app + "Info.plist",
        ]
        # Xcode may name the compiled Metal library default.metallib or Anime4K.metallib.
        has_metallib = (app + "default.metallib" in names) or (app + "Anime4K.metallib" in names)
        has_assets = (app + "Assets.car" in names) or any(
            n.startswith(app + "Assets.xcassets/") for n in names)
        missing_frameworks = [c for c in critical if c not in names]
        if not has_metallib:
            missing_frameworks.append("default.metallib or Anime4K.metallib")
        if not has_assets:
            missing_frameworks.append("Assets.car (compiled AppIcon catalog)")

        print(f"IPA: {args.ipa} ({args.ipa.stat().st_size / 1048576:.2f} MiB)")
        print(f"Checked model set '{args.set}': {len(manifest['sets'][args.set])} files")
        if missing:
            print("MISSING MODELS:", ", ".join(missing[:20]), file=sys.stderr)
        if missing_frameworks:
            print("MISSING FRAMEWORKS:", ", ".join(missing_frameworks), file=sys.stderr)
        if missing or missing_frameworks:
            return 1
        print("IPA contents OK: all required models and native frameworks present.")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
