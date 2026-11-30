# FoodFormer composition dataset V5

This is the frozen dataset used for FoodFormer's 25-source composition benchmark.
It contains 76,923 source-native food profiles, 2,265,310 retained measurements,
229 composition variables, and 187 prediction targets. The fixed split contains
62,040 training profiles, 7,431 internal validation profiles, and 7,452
profiles in the first evaluation panel. The separate Taiwan transfer dataset is
not included here.

## Files

- `processed/food_profiles.csv.gz`: one row per food profile, including source,
  original name, identity group, and partition.
- `processed/source_native_axis_tokens.csv.gz`: one row per retained measurement,
  including profile ID, variable ID, normalized value, unit provenance, and
  observation status. This file is stored with Git LFS.
- `processed/axis_registry.csv`: variable vocabulary, roles, and training scales.
- `processed/build_manifest.json`: version lineage, counts, split policy, and
  data checks.
- `processed/`: the remaining crosswalk, coverage, source balance, and audit
  files used to document the construction.
- `splits/splits.json`: fixed profile IDs for each partition.
- `dependency_mask/`: accepted component relations and the frozen target mask
  policy used in prediction tasks.
- `checksums.sha256`: SHA-256 hashes of the 19 original dataset files.
- `SOURCES.md`: names and identifiers of all 25 contributing databases.

Values are in grams per 100 grams of edible fresh weight after compatible mass
conversion. Missing measurements have no row. An explicit measured zero remains
an observed row. Food names, categories, and source IDs are provenance fields,
not FoodFormer predictors.

## Download and verify

Install Git LFS, clone this repository, and run `git lfs pull`. Then verify the
files from the repository root with `python scripts/verify_v5_dataset.py`.
The checksum file covers the unmodified V5 data, split, and dependency mask
files, not this README.

## Source terms

The 25 databases have different publishers and reuse terms. This repository
does not assign a single license to their combined measurements. Retain source
attribution when using or redistributing the data. In particular, FooDB states
that its database is available under CC BY-NC 4.0 and requires permission for
commercial redistribution: <https://foodb.ca/downloads>. Source identifiers
and profile counts appear in `processed/source_partition_balance.csv`.
