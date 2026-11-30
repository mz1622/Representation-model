# FoodFormer repository guide

## Current data

`data/v5/` is the frozen FoodFormer composition dataset used by the current
paper. It contains 76,923 profiles from 25 sources, 229 composition variables,
187 prediction targets, and a fixed train/internal-validation/evaluation split.
The dependency mask is versioned alongside the data. Read `data/v5/README.md`
and verify `data/v5/checksums.sha256` before using the files.

Do not modify the V5 files or their split in place. Create a new version for
changes to source records, variables, identity grouping, or partitioning.
Missing measurements are absent. Reported zero is an observed value. Keep
source provenance and distinguish database overlap from independent analyses.

The dataset combines upstream sources with different reuse terms. Preserve
attribution and review the source terms before redistributing a modified copy.
Do not infer a single license for the combined data.

Historical scripts and reports remain for reproducibility. They do not change
which data version is current.
