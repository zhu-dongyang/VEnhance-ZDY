#!/usr/bin/env python3
"""Fetch pinned ncnn (iOS Vulkan) and MoltenVK binary dependencies.

Versions are pinned to releases that include the iOS Metal threadgroup fix
(ncnn >= 20250916, see Tencent/ncnn#6082).
"""
import hashlib
import shutil
import stat
import subprocess
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / "Vendor"
CACHE = ROOT / "Tools" / "vendor"

ASSETS = [
    {
        "name": "ncnn-20261020-ios-vulkan.zip",
        "url": "https://github.com/Tencent/ncnn/releases/download/20261020/ncnn-20261020-ios-vulkan.zip",
        "size": 4877656,
        "sha256": None,
    },
    {
        "name": "MoltenVK-ios.tar",
        "url": "https://github.com/KhronosGroup/MoltenVK/releases/download/v1.4.2/MoltenVK-ios.tar",
        "size": 34535424,
        "sha256": "b5d947b1660e6e9fed40b9cd2387e160aaab9e80b775c0cef7e14059405178c1",
    },
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(asset: dict) -> Path:
    CACHE.mkdir(parents=True, exist_ok=True)
    target = CACHE / asset["name"]
    if not target.exists() or target.stat().st_size != asset["size"]:
        print(f"Downloading {asset['name']} ...")
        req = urllib.request.Request(asset["url"], headers={"User-Agent": "VEnhance-ZDY-vendor/1.0"})
        with urllib.request.urlopen(req, timeout=180) as resp, target.open("wb") as out:
            shutil.copyfileobj(resp, out)
    actual_hash = sha256(target)
    if asset["sha256"] and actual_hash != asset["sha256"]:
        raise RuntimeError(f"sha256 mismatch for {asset['name']}: {actual_hash}")
    print(f"OK {asset['name']} size={target.stat().st_size} sha256={actual_hash[:16]}...")
    return target


def main() -> int:
    VENDOR.mkdir(parents=True, exist_ok=True)
    ncnn_zip = fetch(ASSETS[0])
    mvk_tar = fetch(ASSETS[1])

    ncnn_dir = VENDOR / "ncnn"
    binary = ncnn_dir / "ncnn.framework" / "Versions" / "A" / "ncnn"
    if not binary.exists() or binary.read_bytes()[:8] != b"!<arch>\n":
        print("Extracting ncnn.framework (preserving symlinks) ...")
        if sys.platform == "darwin":
            # ditto preserves framework symlinks; Python's zipfile.extract does not.
            subprocess.run(["ditto", "-xk", str(ncnn_zip), str(ncnn_dir)], check=True)
        else:
            with zipfile.ZipFile(ncnn_zip) as z:
                for info in z.infolist():
                    if not info.filename.startswith(("ncnn.framework/", "glslang.framework/", "openmp.framework/")):
                        continue
                    z.extract(info, ncnn_dir)
                    out = ncnn_dir / info.filename
                    if stat.S_ISLNK(info.external_attr >> 16) and sys.platform != "win32":
                        target = z.read(info.filename).decode("utf-8")
                        out.unlink(missing_ok=True)
                        out.symlink_to(target)
        # Sanity check: the real binary must be a static archive, not a symlink text file.
        if not binary.exists() or binary.read_bytes()[:8] != b"!<arch>\n":
            raise RuntimeError("ncnn.framework binary was not extracted correctly")

    mvk_dir = VENDOR / "MoltenVK"
    xc = mvk_dir / "MoltenVK" / "MoltenVK" / "static" / "MoltenVK.xcframework"
    if not xc.exists():
        print("Extracting MoltenVK.xcframework ...")
        with tarfile.open(mvk_tar) as t:
            for member in t.getmembers():
                if member.name.startswith(("MoltenVK/MoltenVK/static/", "MoltenVK/MoltenVK/include/", "MoltenVK/LICENSE")):
                    if sys.version_info >= (3, 12):
                        t.extract(member, mvk_dir, filter="data")
                    else:
                        t.extract(member, mvk_dir)

    required = [
        ncnn_dir / "ncnn.framework" / "ncnn",
        ncnn_dir / "ncnn.framework" / "Versions" / "A" / "Headers" / "ncnn" / "net.h",
        xc / "ios-arm64" / "libMoltenVK.a",
        mvk_dir / "MoltenVK" / "MoltenVK" / "include" / "vulkan" / "vulkan.h",
    ]
    for p in required:
        if not p.exists():
            print(f"MISSING {p}", file=sys.stderr)
            return 1
    print("Vendor dependencies ready under", VENDOR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
