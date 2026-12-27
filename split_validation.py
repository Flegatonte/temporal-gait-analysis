"""Validate CASIA-B identity coverage and split integrity."""

import json
import warnings

EXPECTED_IDS = {
    "train": {f"{i:03d}" for i in range(1, 75)},
    "test": {f"{i:03d}" for i in range(75, 125)},
}
CONDITIONS = {f"nm-{i:02d}" for i in range(1, 7)} | {
    f"{cond}-{i:02d}" for cond in ("bg", "cl") for i in range(1, 3)
}
VIEWS = {f"{angle:03d}" for angle in range(0, 181, 18)}


def validate_lt_split(splits, allow_partial=False):
    """Check identity separation, path format and duplicate entries.

    This checks manifest contents, not file existence or sequence completeness.
    """
    if not isinstance(splits, dict) or set(splits) != set(EXPECTED_IDS):
        raise ValueError("Expected a manifest with train and test lists")
    missing = []
    for key, expected in EXPECTED_IDS.items():
        paths = splits[key]
        if not isinstance(paths, list) or not paths:
            raise ValueError(f"{key} must contain a non-empty sequence list")
        seen = set()
        identities = set()
        for path in paths:
            if not isinstance(path, str) or len(path.split("/")) != 3:
                raise ValueError(f"Invalid sequence path in {key}: {path!r}")
            identity, condition, view = path.split("/")
            if identity not in expected or condition not in CONDITIONS or view not in VIEWS:
                raise ValueError(f"Invalid {key} sequence: {path!r}")
            if path in seen:
                raise ValueError(f"Duplicate {key} sequence: {path!r}")
            seen.add(path)
            identities.add(identity)
        absent = expected - identities
        if absent:
            missing.append(f"{key}: {len(identities)}/{len(expected)} identities; missing {', '.join(sorted(absent))}")
    if missing:
        detail = "Incomplete CASIA-B LT identity coverage: " + "; ".join(missing)
        if not allow_partial:
            raise ValueError(detail + ". Regenerate from the full dataset.")
        warnings.warn(detail + ". Partial split is for development only.", stacklevel=2)


def load_lt_split(path, allow_partial=False):
    with open(path, encoding="utf-8") as file:
        splits = json.load(file)
    validate_lt_split(splits, allow_partial=allow_partial)
    return splits
