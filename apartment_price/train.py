"""Baseline + gradient boosting (median and 10/90% price range). CLI: python -m apartment_price.train"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

from .features import make_X
from .schema import CATEGORIES, FEATURES, UZS_PER_USD


def split(df, test_size=0.2, seed=42):
    return train_test_split(df, test_size=test_size, random_state=seed)


def metrics(y_true, y_pred):
    ape = np.abs(y_pred - y_true) / y_true
    return {
        "mae_usd": float(mean_absolute_error(y_true, y_pred)),
        "mape_pct": float(ape.mean() * 100),
        "median_ape_pct": float(np.median(ape) * 100),
        "r2": float(r2_score(y_true, y_pred)),
    }


class DistrictMedianBaseline:
    """Predict: median price per m2 of the district x area. The 'simple rule' to beat."""

    def fit(self, df):
        self.by_district_ = (df["price_usd"] / df["area_m2"]).groupby(df["district"]).median()
        self.global_ = float((df["price_usd"] / df["area_m2"]).median())
        return self

    def predict(self, df):
        ppm2 = df["district"].map(self.by_district_).fillna(self.global_)
        return (ppm2 * df["area_m2"]).to_numpy()


def _gbm(**kw):
    return HistGradientBoostingRegressor(
        categorical_features="from_dtype", learning_rate=0.06, max_iter=600,
        early_stopping=True, validation_fraction=0.15, n_iter_no_change=30,
        random_state=42, **kw)


def fit_models(train: pd.DataFrame, target_coverage=0.8):
    """Boosted models on log(price): median + 10th/90th percentile, then calibrate the range.

    Raw quantile models usually give ranges that are too narrow. We hold out 15% of the
    training data and widen the range by the amount needed to cover `target_coverage`
    of those unseen listings (split conformal prediction, CQR variant).
    """
    fit_df, cal_df = train_test_split(train, test_size=0.15, random_state=7)
    X, y = make_X(fit_df), np.log(fit_df["price_usd"])
    models = {
        "point": _gbm(loss="squared_error").fit(X, y),
        "low": _gbm(loss="quantile", quantile=0.1).fit(X, y),
        "high": _gbm(loss="quantile", quantile=0.9).fit(X, y),
    }
    Xc, yc = make_X(cal_df), np.log(cal_df["price_usd"].to_numpy())
    score = np.maximum(models["low"].predict(Xc) - yc, yc - models["high"].predict(Xc))
    n = len(score)
    level = min(1.0, np.ceil((n + 1) * target_coverage) / n)
    models["margin"] = float(np.quantile(score, level))
    return models


def predict_models(models, df):
    X = make_X(df)
    pt, lo, hi = (models[k].predict(X) for k in ("point", "low", "high"))
    m = models["margin"]
    lo, hi = np.minimum(lo - m, pt), np.maximum(hi + m, pt)
    return np.exp(pt), np.exp(lo), np.exp(hi)


def train_and_save(clean_df: pd.DataFrame, out_dir="models", data_source="unspecified",
                   uzs_per_usd=UZS_PER_USD):
    train, test = split(clean_df)
    base = DistrictMedianBaseline().fit(train)
    models = fit_models(train)
    pt, lo, hi = predict_models(models, test)
    y = test["price_usd"].to_numpy()
    result = {
        "baseline": metrics(y, base.predict(test)),
        "model": metrics(y, pt),
        "range_coverage_pct": float(((y >= lo) & (y <= hi)).mean() * 100),
    }
    meta = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_train": len(train), "n_test": len(test), "data_source": data_source,
        "uzs_per_usd": uzs_per_usd, "features": FEATURES, "categories": CATEGORIES,
        "sklearn": sklearn.__version__, "metrics": result,
    }
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump({"models": models, "meta": meta}, out / "model.joblib")
    (out / "metrics.json").write_text(json.dumps(meta, indent=2))
    # pickled models only load safely with the same library versions -> pin them for Docker
    (out / "requirements-model.txt").write_text(
        f"scikit-learn=={sklearn.__version__}\nnumpy=={np.__version__}\n"
        f"pandas=={pd.__version__}\njoblib=={joblib.__version__}\n")
    return result, meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/listings_clean.csv")
    ap.add_argument("--out", default="models")
    ap.add_argument("--source", default="unspecified")
    a = ap.parse_args()
    res, meta = train_and_save(pd.read_csv(a.data), a.out, a.source)
    print(json.dumps(res, indent=2))
