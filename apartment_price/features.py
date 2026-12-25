import pandas as pd

from .schema import CAT_FEATURES, CATEGORIES, FEATURES


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derived columns + fixed categorical dtypes (so training and API see identical encodings)."""
    out = df.copy()
    out["floor_ratio"] = out["floor"] / out["floors_total"]
    out["is_first"] = (out["floor"] == 1).astype(int)
    out["is_last"] = (out["floor"] == out["floors_total"]).astype(int)
    out["area_per_room"] = out["area_m2"] / out["rooms"]
    for c in CAT_FEATURES:
        out[c] = pd.Categorical(out[c], categories=CATEGORIES[c])
    return out


def make_X(df: pd.DataFrame) -> pd.DataFrame:
    return add_features(df)[FEATURES]
