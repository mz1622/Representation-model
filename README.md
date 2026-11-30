# FoodFormer

FoodFormer learns food composition representations from sparse measurements.

## Dataset

The current dataset is [V5](data/v5/README.md). It contains 76,923 food profiles
from 25 sources and 2,265,310 measurements across 229 composition variables.
FoodFormer predicts 187 of these variables. Measurements are expressed in grams
per 100 grams of edible fresh weight when a compatible mass conversion is
available. Missing measurements are absent, while reported zeros remain observed.

The dataset provides 62,040 training profiles, 7,431 internal validation
profiles, and 7,452 profiles for the first evaluation panel. The directory also
contains the dependency mask used to define each prediction task. Taiwan data
used for the separate transfer evaluation are not part of this V5 archive.

The [data guide](data/v5/README.md) describes the files, source terms, Git LFS
download, and SHA-256 verification. Earlier V8 release instructions have been
removed because they describe a different corpus and split.

## Code

Research code and experiment records are retained in this repository. The
[`codex/dependency-mask-v1`](https://github.com/mz1622/Representation-model/tree/codex/dependency-mask-v1)
branch contains the dependency mask experiments associated with the current
paper. Historical experiment folders do not define the V5 release.
