#!/usr/bin/env python3
"""Verify the frozen FoodFormer V5 files and basic dataset structure."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "v5"
EXPECTED = {"train": 62040, "validation": 7431, "test": 7452}


def rows(path: Path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as handle:
        yield from csv.DictReader(handle)


def verify_checksums() -> None:
    entries = (DATA / "checksums.sha256").read_text(encoding="utf-8").splitlines()
    assert len(entries) == 19, f"Expected 19 files, found {len(entries)}"
    for entry in entries:
        expected, relative = entry.split("  ", 1)
        path = ROOT / relative
        assert path.is_file(), f"Missing file: {relative}"
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        assert digest.hexdigest() == expected, f"Checksum mismatch: {relative}"


def main() -> None:
    verify_checksums()
    manifest = json.loads((DATA / "processed" / "build_manifest.json").read_text())
    split = json.loads((DATA / "splits" / "splits.json").read_text())
    assert manifest["dataset_version"] == split["version"]
    assert manifest["profiles"] == sum(EXPECTED.values()) == 76923

    profiles = list(rows(DATA / "processed" / "food_profiles.csv.gz"))
    assert len(profiles) == manifest["profiles"]
    assert len({row["source_key"] for row in profiles}) == manifest["sources"] == 25
    assert Counter(row["partition"] for row in profiles) == EXPECTED
    by_id = {row["profile_id"]: row["partition"] for row in profiles}
    assert len(by_id) == len(profiles)
    for partition, expected in EXPECTED.items():
        ids = split[partition]
        assert len(ids) == len(set(ids)) == expected
        assert all(by_id.get(profile_id) == partition for profile_id in ids)

    axes = list(rows(DATA / "processed" / "axis_registry.csv"))
    assert len(axes) == manifest["active_axes"] == 229
    assert sum(row["loss_eligible"].lower() == "true" for row in axes) == 187
    masks = list(rows(DATA / "dependency_mask" / "target_mask_policy.csv"))
    assert len(masks) == 187

    measurements = sum(1 for _ in rows(DATA / "processed" / "source_native_axis_tokens.csv.gz"))
    assert measurements == 2265310, measurements
    print("V5 verified: 19 files, 76,923 profiles, 2,265,310 measurements, 229 variables, 187 targets")


if __name__ == "__main__":
    main()
