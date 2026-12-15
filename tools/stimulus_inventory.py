"""List image wheels and verify their numbered stimulus files."""
import argparse
import csv
import hashlib
import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".webp"}


def inventory(root, hashes=False):
    rows = []
    issues = []
    for collection in ("exemplar-state", "morph"):
        files = sorted((root / collection).rglob("*"))
        wheels = {}
        for path in files:
            if not path.is_file() or path.suffix.lower() not in IMAGE_TYPES:
                continue
            if re.fullmatch(r"[0-9]+", path.stem):
                wheels.setdefault(path.parent, []).append(path)
        if not wheels:
            issues.append(f"{collection}: no image wheels found")
        for wheel, paths in wheels.items():
            empty = sorted(p.name for p in paths if not p.stat().st_size)
            if empty:
                print(f"{wheel.relative_to(root)}: empty files {empty}", file=sys.stderr)
            indices = sorted(int(path.stem) for path in paths)
            if indices != list(range(10)):
                issues.append(f"{wheel.relative_to(root)}: expected image indices 0–9; found {indices}")
            for path in sorted(paths, key=lambda p: (int(p.stem), p.name)):
                rows.append(dict(collection=collection, wheel=wheel.relative_to(root).as_posix(),
                                 image_index=int(path.stem), path=path.relative_to(root).as_posix(),
                                 bytes=path.stat().st_size,
                                 sha256=hashlib.sha256(path.read_bytes()).hexdigest() if hashes else ""))
    return rows, issues


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sha256", action="store_true", help="Hash each image file")
    args = parser.parse_args()
    rows, issues = inventory(args.root.resolve(), args.sha256)
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("collection", "wheel", "image_index", "path", "bytes", "sha256"))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} paths in {len({row['wheel'] for row in rows})} folders, "
          f"{sum(row['bytes'] == 0 for row in rows)} empty files")
    for issue in issues:
        print(issue, file=sys.stderr)
    return bool(issues)


if __name__ == "__main__":
    raise SystemExit(main())
