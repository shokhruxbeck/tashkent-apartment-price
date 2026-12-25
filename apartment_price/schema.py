"""Single source of truth for column names and allowed values (used by training AND the API)."""

# OLX.uz lists these 11 districts for Tashkent city (it has no separate Yangihayot).
DISTRICTS = [
    "Almazar", "Bektemir", "Chilanzar", "Mirabad", "Mirzo-Ulugbek", "Sergeli",
    "Shaykhantakhur", "Uchtepa", "Yakkasaray", "Yashnobod", "Yunusabad",
]
BUILDING_TYPES = ["new", "secondary"]
RENOVATIONS = ["needs_repair", "unfinished", "average", "good", "designer", "unknown"]

# columns the data collector must produce
RAW_COLUMNS = [
    "listing_id", "price", "currency", "area_m2", "rooms", "floor",
    "floors_total", "district", "building_type", "renovation", "posted_date",
]

NUM_FEATURES = ["area_m2", "rooms", "floor", "floors_total",
                "floor_ratio", "is_first", "is_last", "area_per_room"]
CAT_FEATURES = ["district", "building_type", "renovation"]
FEATURES = NUM_FEATURES + CAT_FEATURES
CATEGORIES = {"district": DISTRICTS, "building_type": BUILDING_TYPES, "renovation": RENOVATIONS}

# Listings mix USD and UZS. We model in USD and convert back for display.
# Update to the current market rate before training on fresh data.
UZS_PER_USD = 12_070   # OLX.uz rate on 2026-12-25 (UZS value / USD value of listings)
