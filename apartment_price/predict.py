from pathlib import Path

import joblib
import pandas as pd

from .train import predict_models


def _r(x, step=100):
    return int(round(float(x) / step) * step)


class PricePredictor:
    def __init__(self, path="models/model.joblib"):
        bundle = joblib.load(Path(path))
        self.models, self.meta = bundle["models"], bundle["meta"]

    def predict_one(self, apt: dict) -> dict:
        df = pd.DataFrame([apt])
        pt, lo, hi = (float(a[0]) for a in predict_models(self.models, df))
        rate = self.meta["uzs_per_usd"]
        return {
            "price_usd": _r(pt), "price_low_usd": _r(lo), "price_high_usd": _r(hi),
            "price_uzs": _r(pt * rate, 100_000),
            "price_per_m2_usd": _r(pt / apt["area_m2"], 10),
            "uzs_per_usd": rate,
            "trained_at": self.meta["trained_at"],
        }
