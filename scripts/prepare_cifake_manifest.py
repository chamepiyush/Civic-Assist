"""Build a CivicAssist authenticity manifest from a CIFAKE folder tree."""

from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path


def _class_folders(split_dir: Path) -> dict[str, Path]:
    if not split_dir.is_dir():
        return {}
    folders = {entry.name.lower(): entry for entry in split_dir.iterdir() if entry.is_dir()}
    real = folders.get("real")
    fake = folders.get("fake")
    if not real or not fake:
        return {}
    return {"authentic": real, "suspicious": fake}


def create_manifest(root: Path, validation_percent: int = 10) -> Path:
    train_folders = _class_folders(root / "train")
    test_folders = _class_folders(root / "test")
    if not train_folders or not test_folders:
        raise ValueError("Expected train/REAL, train/FAKE, test/REAL, and test/FAKE folders.")
    if not 1 <= validation_percent <= 30:
        raise ValueError("validation-percent must be from 1 to 30.")
    manifest_path = root / "manifest.csv"
    rows = []
    for split_name, folders in (("train", train_folders), ("test", test_folders)):
        for label, folder in folders.items():
            for image in sorted(path for path in folder.rglob("*") if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}):
                relative = image.relative_to(root).as_posix()
                if split_name == "train":
                    digest = hashlib.sha256(relative.encode("utf-8")).hexdigest()
                    split = "validation" if int(digest[:8], 16) % 100 < validation_percent else "train"
                else:
                    split = "test"
                rows.append({"image_path": relative, "split": split,
                             "group_id": f"cifake:{relative}", "authenticity": label, "severity": ""})
    counts = {split: sum(row["split"] == split for row in rows) for split in ("train", "validation", "test")}
    if not all(counts.values()):
        raise ValueError(f"Not enough images to form all splits: {counts}")
    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("image_path", "split", "group_id", "authenticity", "severity"))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {manifest_path}")
    print(f"Images: {counts}")
    print("This manifest trains authenticity only; it contains no civic severity labels.")
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_root", type=Path, help="Extracted CIFAKE root containing train/ and test/ folders")
    parser.add_argument("--validation-percent", type=int, default=10)
    args = parser.parse_args()
    try:
        create_manifest(args.dataset_root, args.validation_percent)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"CIFAKE setup error: {exc}\n")


if __name__ == "__main__":
    main()
