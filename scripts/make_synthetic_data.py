"""Generate a FAKE listings file with the same columns as the real collector output.

ONLY for testing the pipeline (cleaning, training, API) when real data is not available.
Never report model scores from this file as real results.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from apartment_price.schema import UZS_PER_USD  # noqa: E402

BASE_PPM2 = {"Mirabad": 1700, "Yakkasaray": 1600, "Shaykhantakhur": 1500, "Yunusabad": 1450,
             "Mirzo-Ulugbek": 1250, "Chilanzar": 1150, "Almazar": 1100, "Yashnobod": 1050,
             "Uchtepa": 1000, "Sergeli": 900, "Bektemir": 800}
SPELL = {"Chilanzar": ["Chilonzor", "Чиланзар"], "Yunusabad": ["Yunusobod"],
         "Mirabad": ["Mirobod"], "Almazar": ["Olmazor"]}


def make(n=4000, seed=0):
    r = np.random.default_rng(seed)
    d = r.choice(list(BASE_PPM2), n)
    area = np.clip(r.lognormal(4.1, 0.35, n), 22, 250).round(1)
    rooms = np.clip(np.round(area / 28 + r.normal(0, 0.5, n)), 1, 6).astype(int)
    total = r.choice([5, 9, 12, 16, 20], n)
    floor = np.array([r.integers(1, t + 1) for t in total])
    new = r.random(n) < 0.45
    reno = r.choice(["needs_repair", "average", "good", "designer"], n, p=[.15, .35, .38, .12])
    mult = (np.where(new, 1.15, 1.0)
            * pd.Series(reno).map({"needs_repair": .86, "average": 1.0, "good": 1.07, "designer": 1.18}).values
            * np.where((floor == 1) | (floor == total), .94, 1.0)
            * np.exp(-0.0007 * (area - 60)))
    price = area * np.array([BASE_PPM2[x] for x in d]) * mult * np.exp(r.normal(0, .12, n))
    usd = r.random(n) < 0.55
    cur = np.where(usd, "USD", "UZS")
    shown = np.where(usd, price, price * UZS_PER_USD * r.uniform(.98, 1.02, n)).round()
    df = pd.DataFrame({
        "listing_id": np.arange(n), "price": shown, "currency": cur, "area_m2": area,
        "rooms": rooms, "floor": floor, "floors_total": total, "district": d,
        "building_type": np.where(new, "new", "secondary"), "renovation": reno,
        "posted_date": "2026-12-01"})
    # realistic mess
    for k, alts in SPELL.items():
        m = (df.district == k) & (r.random(n) < .3)
        df.loc[m, "district"] = r.choice(alts, m.sum())
    df.loc[r.random(n) < .15, "renovation"] = np.nan
    bad = r.random(n) < .02
    df.loc[bad, "price"] *= r.choice([1000, .001], bad.sum())          # typo'd prices
    df.loc[r.random(n) < .01, "area_m2"] = r.choice([5, 900], (r.random(n) < .01).sum() or 1)[0]
    df.loc[r.random(n) < .01, "price"] = np.nan
    df = pd.concat([df, df.sample(int(n * .03), random_state=1)])        # duplicates
    return df.sample(frac=1, random_state=2).reset_index(drop=True)


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "data/raw/listings_SYNTHETIC.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    make().to_csv(out, index=False)
    print(f"SYNTHETIC test data written to {out} -- not real listings.")
