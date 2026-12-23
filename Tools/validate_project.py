#!/usr/bin/env python3
"""Static self-check for the VEnhance-ZDY source tree.

This is a structural check only. It never claims GPU execution or inference
correctness; those require compiling on macOS and running on iPhone 15 Pro.
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REQUIRED = [
    "project.yml",
    ".github/workflows/build-ios.yml",
    "README.md",
    "LICENSES.md",
    "VEnhance-ZDY/App/VEnhanceZDYApp.swift",
    "VEnhance-ZDY/App/Info.plist",
    "VEnhance-ZDY/Resources/Assets.xcassets/AppIcon.appiconset/Contents.json",
    "VEnhance-ZDY/Resources/Assets.xcassets/AppIcon.appiconset/Icon-1024.png",
    "VEnhance-ZDY/Native/VEnhance-ZDY-Bridging-Header.h",
    "VEnhance-ZDY/Native/NCVulkanEngine.h",
    "VEnhance-ZDY/Native/NCVulkanEngine.mm",
    "VEnhance-ZDY/Native/rife_warp_layer.h",
    "VEnhance-ZDY/Native/rife_warp_layer.cpp",
    "VEnhance-ZDY/Core/ProcessingPipeline.swift",
    "VEnhance-ZDY/Services/VideoReaderService.swift",
    "VEnhance-ZDY/Services/VideoWriterService.swift",
    "VEnhance-ZDY/Views/ContentView.swift",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    errors = []
    for rel in REQUIRED:
        p = ROOT / rel
        if not p.exists() or p.stat().st_size == 0:
            errors.append(f"missing or empty: {rel}")

    # All source files must be valid UTF-8 (avoids Xcode encoding issues)
    for ext in ("*.swift", "*.h", "*.m", "*.mm", "*.cpp", "*.metal", "*.yml", "*.json"):
        for p in (ROOT / "VEnhance-ZDY").rglob(ext):
            if "Resources/Models" in str(p):
                continue
            try:
                p.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                errors.append(f"not UTF-8: {p.relative_to(ROOT)}")

    spec = (ROOT / "project.yml").read_text(encoding="utf-8")
    if "ASSETCATALOG_COMPILER_APPICON_NAME: AppIcon" not in spec:
        errors.append("project.yml missing ASSETCATALOG_COMPILER_APPICON_NAME: AppIcon")
    if "Vendor/MoltenVK/MoltenVK/MoltenVK/static/MoltenVK.xcframework/ios-arm64" not in spec:
        errors.append("project.yml LIBRARY_SEARCH_PATHS points at a non-existent MoltenVK.xcframework location")

    vendor = ROOT / "Vendor"
    ncnn_bin = vendor / "ncnn" / "ncnn.framework" / "Versions" / "A" / "ncnn"
    if ncnn_bin.exists() and ncnn_bin.read_bytes()[:8] != b"!<arch>\n":
        errors.append("ncnn.framework binary is a symlink placeholder; re-run Tools/fetch_vendor.py on macOS")
    for rel in [
        "ncnn/ncnn.framework/Versions/A/ncnn",
        "ncnn/ncnn.framework/Versions/A/Headers/ncnn/net.h",
        "MoltenVK/MoltenVK/MoltenVK/static/MoltenVK.xcframework/ios-arm64/libMoltenVK.a",
        "MoltenVK/MoltenVK/MoltenVK/include/vulkan/vulkan.h",
    ]:
        if not (vendor / rel).exists():
            errors.append(f"vendor dependency missing: {rel} (run Tools/fetch_vendor.py)")

    manifest = json.loads((ROOT / "Tools" / "model_manifest.json").read_text(encoding="utf-8"))
    models_dir = ROOT / "VEnhance-ZDY" / "Resources" / "Models"
    missing_core = []
    for item in manifest["sets"]["core"]:
        p = models_dir / item["dest"]
        if not p.exists() or p.stat().st_size != item["size"]:
            missing_core.append(item["dest"])
        elif item.get("sha256") and sha256(p) != item["sha256"]:
            errors.append(f"model hash mismatch: {item['dest']}")
    if missing_core:
        errors.append(f"core models missing: {len(missing_core)} files (run Tools/fetch_models.py --set core)")

    if errors:
        print("VALIDATION FAILED:")
        for e in errors:
            print("  -", e)
        return 1
    print("Static project validation passed.")
    print("Reminder: Swift/C++/Metal compilation and GPU inference correctness require macOS + iPhone 15 Pro.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
