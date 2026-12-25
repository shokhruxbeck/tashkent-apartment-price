"""Turn messy scraped listings into a clean modelling table, and report what was dropped."""
import numpy as np
import pandas as pd

from .schema import BUILDING_TYPES, DISTRICTS, RENOVATIONS, UZS_PER_USD

USD_ALIASES = {"USD", "UYE", "$", "YE", "У.Е.", "У.Е", "DOLLAR"}
UZS_ALIASES = {"UZS", "SUM", "SO'M", "СУМ", "СУММ", "СУМОВ"}

# district spellings seen in listings -> canonical name
DISTRICT_ALIASES = {
    "chilonzor": "Chilanzar", "чиланзар": "Chilanzar", "chilanzar": "Chilanzar",
    "yunusobod": "Yunusabad", "юнусабад": "Yunusabad", "yunusabad": "Yunusabad",
    "mirobod": "Mirabad", "мирабад": "Mirabad", "mirabad": "Mirabad",
    "mirzo ulugbek": "Mirzo-Ulugbek", "mirzo-ulugbek": "Mirzo-Ulugbek",
    "mirzo ulug'bek": "Mirzo-Ulugbek", "мирзо-улугбек": "Mirzo-Ulugbek",
    "shayxontohur": "Shaykhantakhur", "shaykhantakhur": "Shaykhantakhur",
    "шайхантахур": "Shaykhantakhur",
    "yakkasaroy": "Yakkasaray", "yakkasaray": "Yakkasaray", "яккасарай": "Yakkasaray",
    "yashnobod": "Yashnobod", "yashnabad": "Yashnobod", "яшнабад": "Yashnobod",
    "uchtepa": "Uchtepa", "учтепа": "Uchtepa",
    "sergeli": "Sergeli", "сергели": "Sergeli",
    "olmazor": "Almazar", "almazar": "Almazar", "алмазар": "Almazar",
    "bektemir": "Bektemir", "бектемир": "Bektemir",
    "yangihayot": "Yangihayot", "янгихаёт": "Yangihayot",
    # OLX.uz Russian adjective forms ("Чиланзарский район")
    "чиланзарский": "Chilanzar", "юнусабадский": "Yunusabad", "мирабадский": "Mirabad",
    "мирзо-улугбекский": "Mirzo-Ulugbek", "шайхантахурский": "Shaykhantakhur",
    "яккасарайский": "Yakkasaray", "яшнабадский": "Yashnobod", "учтепинский": "Uchtepa",
    "алмазарский": "Almazar", "бектемирский": "Bektemir", "сергелийский": "Sergeli",
    "янгихаётский": "Yangihayot", "янгихаетский": "Yangihayot",
}

# OLX "Ремонт" labels -> our renovation categories (English/Uzbek-free; Russian site labels)
RENOVATION_ALIASES = {
    "требует ремонта": "needs_repair", "средний": "average", "евроремонт": "good",
    "авторский проект": "designer", "черновая отделка": "unfinished",
    "предчистовая отделка": "unfinished",
}


def _norm_district(x):
    if pd.isna(x):
        return np.nan
    key = str(x).strip().lower().replace("tumani", "").replace("район", "").strip()
    return DISTRICT_ALIASES.get(key, np.nan)


def clean(raw: pd.DataFrame, uzs_per_usd: float = UZS_PER_USD, max_age_days: int = 180):
    """Return (clean_df, report). `report` lists every step with rows kept/dropped."""
    df = raw.copy()
    report = []

    def log(step):
        report.append({"step": step, "rows": len(df)})

    log("raw")

    df = df.dropna(subset=["price", "area_m2", "district", "currency"])
    log("drop rows missing price/area/district/currency")

    cur = df["currency"].astype(str).str.strip().str.upper()
    df = df[cur.isin(USD_ALIASES | UZS_ALIASES)].copy()
    cur = df["currency"].astype(str).str.strip().str.upper()
    df["price_usd"] = np.where(cur.isin(USD_ALIASES), df["price"], df["price"] / uzs_per_usd)
    log("keep USD/UZS listings, convert price to USD")

    df["district"] = df["district"].map(_norm_district)
    df = df.dropna(subset=["district"])
    log("normalise district names, drop unknown districts")

    df["building_type"] = df["building_type"].astype(str).str.strip().str.lower()
    df = df[df["building_type"].isin(BUILDING_TYPES)]
    df["renovation"] = df["renovation"].astype(str).str.strip().str.lower()
    df["renovation"] = df["renovation"].replace(RENOVATION_ALIASES)
    df.loc[~df["renovation"].isin(RENOVATIONS), "renovation"] = "unknown"
    log("validate building type, fill unknown renovation")

    for c in ["rooms", "floor", "floors_total"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["rooms", "floor", "floors_total"])
    df = df[
        df["area_m2"].between(15, 400)
        & df["rooms"].between(1, 8)
        & df["floors_total"].between(1, 60)
        & (df["floor"] >= 1)
        & (df["floor"] <= df["floors_total"])
        & df["price_usd"].between(5_000, 2_000_000)
    ]
    log("remove impossible values (area, rooms, floors, price)")

    # old ads carry old prices: keep listings posted within `max_age_days` of the newest one
    posted = pd.to_datetime(df["posted_date"], errors="coerce")
    df = df[(posted.max() - posted).dt.days <= max_age_days]
    log(f"remove stale listings (older than {max_age_days} days)")

    df["ppm2"] = df["price_usd"] / df["area_m2"]
    df = df[df["ppm2"].between(300, 6_000)]
    log("remove implausible price per m2 (<300 or >6000 USD)")

    # robust per-district outlier fence on log price/m2 (median +- 4 MAD)
    lp = np.log(df["ppm2"])
    med = lp.groupby(df["district"]).transform("median")
    mad = (lp - med).abs().groupby(df["district"]).transform("median") * 1.4826
    df = df[((lp - med).abs() <= 4 * mad.clip(lower=0.05))]
    log("remove price/m2 outliers within each district")

    df = df.drop_duplicates(
        subset=["district", "area_m2", "rooms", "floor", "floors_total",
                "building_type", "price_usd"])
    log("drop duplicate listings")

    df = df.reset_index(drop=True)
    rep = pd.DataFrame(report)
    rep["dropped"] = (rep["rows"].shift(1) - rep["rows"]).fillna(0).astype(int)
    return df, rep
