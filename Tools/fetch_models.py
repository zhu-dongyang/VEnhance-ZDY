#!/usr/bin/env python3
"""Download and verify model weights listed in model_manifest.json.

No video data is ever uploaded. This script only downloads public model files.
Usage:
    python Tools/fetch_models.py --set core
    python Tools/fetch_models.py --set balanced --verify
    python Tools/fetch_models.py --fill-hashes   # compute sha256 for downloaded core files
"""
import argparse
import hashlib
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "Tools" / "model_manifest.json"
OUT_DIR = ROOT / "VEnhance-ZDY" / "Resources" / "Models"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_one(item: dict, force: bool = False) -> tuple[str, str]:
    dest = OUT_DIR / item["dest"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    expected_size = item["size"]
    expected_hash = item.get("sha256")

    if dest.exists() and not force:
        actual_size = dest.stat().st_size
        if actual_size == expected_size:
            if expected_hash and sha256_file(dest) != expected_hash:
                dest.unlink()
            else:
                return item["dest"], "cached"

    tmp = dest.with_suffix(dest.suffix + ".part")
    last_err = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(
                item["url"], headers={"User-Agent": "VEnhance-ZDY-model-fetcher/1.0"}
            )
            with urllib.request.urlopen(req, timeout=90) as resp, tmp.open("wb") as out:
                while True:
                    chunk = resp.read(256 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
            actual_size = tmp.stat().st_size
            if actual_size != expected_size:
                raise RuntimeError(
                    f"size mismatch for {item['dest']}: got {actual_size}, expected {expected_size}"
                )
            actual_hash = sha256_file(tmp)
            if expected_hash and actual_hash != expected_hash:
                raise RuntimeError(
                    f"sha256 mismatch for {item['dest']}: got {actual_hash}, expected {expected_hash}"
                )
            os.replace(tmp, dest)
            return item["dest"], f"downloaded sha256={actual_hash[:16]}..."
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            if tmp.exists():
                tmp.unlink()
            if attempt < 2:
                time.sleep(1.5 * (attempt + 1))
    return item["dest"], f"ERROR: {last_err}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", choices=["core", "balanced", "all"], default="core")
    parser.add_argument("--verify", action="store_true", help="Verify hashes without downloading")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--fill-hashes", action="store_true", help="Write sha256 of cached files into manifest")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    items = manifest["sets"][args.set]

    if args.fill_hashes:
        changed = 0
        for item in manifest["sets"]["all"]:
            p = OUT_DIR / item["dest"]
            if p.exists() and p.stat().st_size == item["size"] and not item.get("sha256"):
                item["sha256"] = sha256_file(p)
                changed += 1
        MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Filled {changed} sha256 entries")
        return 0

    if args.verify:
        failures = []
        for item in items:
            p = OUT_DIR / item["dest"]
            if not p.exists():
                failures.append(f"missing {item['dest']}")
                continue
            if p.stat().st_size != item["size"]:
                failures.append(f"size mismatch {item['dest']}")
                continue
            if item.get("sha256"):
                actual = sha256_file(p)
                if actual != item["sha256"]:
                    failures.append(f"hash mismatch {item['dest']} ({actual})")
        if failures:
            print("\n".join(failures), file=sys.stderr)
            return 1
        print(f"Verified {len(items)} files in set '{args.set}'")
        return 0

    total = sum(i["size"] for i in items)
    print(f"Fetching set '{args.set}': {len(items)} files, {total / 1048576:.2f} MiB -> {OUT_DIR}")
    errors = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(download_one, item, args.force): item for item in items}
        for fut in as_completed(futures):
            name, status = fut.result()
            print(f"  {name}: {status}")
            if status.startswith("ERROR"):
                errors.append(status)
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
