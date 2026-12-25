import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


@pytest.fixture(scope="session")
def trained_model(tmp_path_factory):
    from make_synthetic_data import make
    from apartment_price.cleaning import clean
    from apartment_price.train import train_and_save
    out = tmp_path_factory.mktemp("model")
    df, _ = clean(make(2500))
    result, _ = train_and_save(df, out, data_source="synthetic (tests)")
    return out / "model.joblib", result
