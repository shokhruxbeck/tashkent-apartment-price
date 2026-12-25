import pandas as pd

from apartment_price.cleaning import clean
from apartment_price.schema import UZS_PER_USD


def row(**kw):
    base = dict(listing_id=1, price=60_000, currency="USD", area_m2=50.0, rooms=2, floor=3,
                floors_total=9, district="Chilanzar", building_type="new",
                renovation="good", posted_date="2026-12-01")
    base.update(kw)
    return base


def test_uzs_converted_to_usd():
    df, _ = clean(pd.DataFrame([row(price=60_000 * UZS_PER_USD, currency="UZS")]))
    assert abs(df.price_usd.iloc[0] - 60_000) < 1


def test_district_spelling_normalised():
    df, _ = clean(pd.DataFrame([row(district="Chilonzor"), row(listing_id=2, district="Чиланзар", price=61_000)]))
    assert set(df.district) == {"Chilanzar"}


def test_duplicates_and_impossible_rows_dropped():
    rows = [row(), row(), row(listing_id=3, floor=12), row(listing_id=4, area_m2=5),
            row(listing_id=5, price=100, price_x=0)]
    df, rep = clean(pd.DataFrame(rows).drop(columns="price_x"))
    assert len(df) == 1
    assert rep["rows"].is_monotonic_decreasing


def test_missing_renovation_becomes_unknown():
    df, _ = clean(pd.DataFrame([row(renovation=None)]))
    assert df.renovation.iloc[0] == "unknown"
