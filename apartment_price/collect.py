"""Collect Tashkent apartment-for-sale listings from OLX.uz's public listings API.

Polite by design: honest User-Agent, one request every `delay` seconds, stops (instead of
hammering) when the site pushes back, and resumes from the CSV it already wrote.
OLX returns at most 1000 results per query, so we slice by district and by apartment area,
and split a slice further whenever it hits that cap.

NOTE: check OLX's terms of use before collecting or redistributing data. Raw listing data
is NOT committed to the repo (see .gitignore); only the code and the trained model are.

Run:  python -m apartment_price.collect --out data/raw/listings.csv
"""
import argparse
import csv
import json
import subprocess
import time
from pathlib import Path

from .schema import RAW_COLUMNS

API = "https://www.olx.uz/api/v1/offers/"
USER_AGENT = "tashkent-apartment-price-portfolio/0.1 (educational ML project)"
CATEGORY_APARTMENTS_FOR_SALE = 13
CITY_TASHKENT = 4
CAP = 1000          # max results OLX gives for one query
PAGE = 50

# OLX district ids (Tashkent). id 27 (Yangihayot) returns no listings, so it is not used.
DISTRICT_IDS = {12: "Mirzo-Ulugbek", 13: "Mirabad", 18: "Bektemir", 19: "Sergeli",
                20: "Almazar", 21: "Uchtepa", 22: "Yashnobod", 23: "Chilanzar",
                24: "Shaykhantakhur", 25: "Yunusabad", 26: "Yakkasaray"}
AREA_EDGES = [15, 30, 35, 40, 45, 50, 55, 60, 65, 70, 80, 90, 110, 150, 400]

EXTRA = ["renovation_key", "year_built", "lat", "lon", "url"]
COLUMNS = RAW_COLUMNS + EXTRA


class Blocked(RuntimeError):
    pass


def _get(params, delay, retries=2):
    """GET via curl (identifies itself honestly). Raises Blocked if the site refuses."""
    cmd = ["curl", "-s", "-m", "30", "-A", USER_AGENT, "-G", API]
    for k, v in params.items():
        cmd += ["--data-urlencode", f"{k}={v}"]
    for attempt in range(retries + 1):
        time.sleep(delay)
        out = subprocess.run(cmd, capture_output=True, text=True).stdout
        try:
            return json.loads(out)
        except json.JSONDecodeError:
            time.sleep(30 * (attempt + 1))        # back off, do not hammer
    raise Blocked("OLX did not return JSON (blocked or rate-limited). Stop and try later.")


def parse(o):
    """One API offer -> one row (dict) or None if essential fields are missing."""
    P = {p["key"]: p["value"] for p in o.get("params", [])}
    try:
        price = P["price"]
        cur = "USD" if price["currency"] == "UYE" else price["currency"]
        row = {
            "listing_id": o["id"],
            "price": price["value"],
            "currency": cur,
            "area_m2": float(P["total_area"]["key"]),
            "rooms": int(float(P["number_of_rooms"]["key"])),
            "floor": int(float(P["floor"]["key"])),
            "floors_total": int(float(P["total_floors"]["key"])),
            "district": o["location"]["district"]["name"],
            "building_type": {"primary": "new", "secondary": "secondary"}.get(
                P.get("type_of_market", {}).get("key")),
            "renovation": P.get("repairs", {}).get("label"),
            "posted_date": o["created_time"][:10],
            "renovation_key": P.get("repairs", {}).get("key"),
            "year_built": P.get("year_of_construction_sale", {}).get("key"),
            "lat": (o.get("map") or {}).get("lat"),
            "lon": (o.get("map") or {}).get("lon"),
            "url": o.get("url"),
        }
    except (KeyError, ValueError, TypeError):
        return None
    return row


def collect_slice(district_id, lo, hi, delay, limit=None):
    """Listings of one district with lo <= area < hi. Returns (rows, capped).

    limit=None -> everything OLX will give (up to 1000); `capped` is True if OLX hit its cap.
    limit=N    -> stop after about N listings (a polite sample); never reports capped.
    """
    rows, offset, total = [], 0, None
    while total is None or offset < min(total, CAP):
        if limit and len(rows) >= limit:
            return rows, False
        d = _get({"offset": offset, "limit": PAGE, "category_id": CATEGORY_APARTMENTS_FOR_SALE,
                  "city_id": CITY_TASHKENT, "district_id": district_id,
                  "filter_float_total_area:from": lo, "filter_float_total_area:to": hi}, delay)
        total = d["metadata"]["total_elements"]
        if not d["data"]:
            break
        rows += [r for r in map(parse, d["data"]) if r]
        offset += PAGE
    return rows, total >= CAP


def collect(out="data/raw/listings.csv", delay=1.5, districts=None, edges=AREA_EDGES,
            max_slices=None, per_slice=150):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    if out.exists():
        with out.open(newline="", encoding="utf-8") as f:
            seen = {int(r["listing_id"]) for r in csv.DictReader(f)}
    new_file = not out.exists()
    f = out.open("a", newline="", encoding="utf-8")
    w = csv.DictWriter(f, fieldnames=COLUMNS)
    if new_file:
        w.writeheader()

    todo = [(d, lo, hi) for d in (districts or DISTRICT_IDS)
            for lo, hi in zip(edges[:-1], edges[1:])]
    n_slices = added = 0
    while todo:
        d, lo, hi = todo.pop(0)
        rows, capped = collect_slice(d, lo, hi, delay, per_slice)
        if capped and hi - lo > 2:                      # too many results: split the slice
            mid = (lo + hi) / 2
            todo[:0] = [(d, lo, mid), (d, mid, hi)]
            continue
        fresh = [r for r in rows if r["listing_id"] not in seen and not seen.add(r["listing_id"])]
        w.writerows(fresh); f.flush()
        added += len(fresh); n_slices += 1
        print(f"district {d} area {lo:g}-{hi:g}: {len(rows)} fetched, {len(fresh)} new, "
              f"{len(seen)} total", flush=True)
        if max_slices and n_slices >= max_slices:
            break
    f.close()
    return added


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw/listings.csv")
    ap.add_argument("--delay", type=float, default=1.5)
    ap.add_argument("--max-slices", type=int, default=None)
    ap.add_argument("--per-slice", type=int, default=150,
                    help="listings to keep per district x area-band slice (0 = everything)")
    a = ap.parse_args()
    try:
        print("new listings:", collect(a.out, a.delay, max_slices=a.max_slices, per_slice=a.per_slice or None))
    except Blocked as e:
        print("STOPPED:", e)
