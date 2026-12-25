"""FastAPI service: POST /predict -> fair price range for a Tashkent apartment."""
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field, model_validator

from apartment_price.predict import PricePredictor
from apartment_price.schema import BUILDING_TYPES, DISTRICTS, RENOVATIONS

MODEL_PATH = os.getenv("MODEL_PATH", "models/model.joblib")

District = Literal.__getitem__(tuple(DISTRICTS))
Building = Literal.__getitem__(tuple(BUILDING_TYPES))
Renovation = Literal.__getitem__(tuple(RENOVATIONS))


class Apartment(BaseModel):
    district: District
    area_m2: float = Field(ge=15, le=400, description="Total area, m²")
    rooms: int = Field(ge=1, le=8)
    floor: int = Field(ge=1, le=60)
    floors_total: int = Field(ge=1, le=60)
    building_type: Building
    renovation: Renovation = "unknown"

    @model_validator(mode="after")
    def floor_inside_building(self):
        if self.floor > self.floors_total:
            raise ValueError("floor cannot be higher than floors_total")
        return self


class Prediction(BaseModel):
    price_usd: int
    price_low_usd: int
    price_high_usd: int
    price_uzs: int
    price_per_m2_usd: int
    uzs_per_usd: float
    trained_at: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.predictor = PricePredictor(MODEL_PATH) if Path(MODEL_PATH).exists() else None
    yield


app = FastAPI(title="Tashkent Apartment Price API", version="0.1.0", lifespan=lifespan)


def _predictor():
    p = app.state.predictor
    if p is None:
        raise HTTPException(503, f"Model file not found at {MODEL_PATH}. Train it first.")
    return p


@app.get("/health")
def health():
    return {"status": "ok" if app.state.predictor else "no_model"}


@app.get("/meta")
def meta():
    m = _predictor().meta
    return {k: m[k] for k in ("trained_at", "n_train", "n_test", "data_source", "metrics")}


@app.post("/predict", response_model=Prediction)
def predict(apt: Apartment):
    return _predictor().predict_one(apt.model_dump())


def _options(values):
    return "".join(f'<option value="{v}">{v.replace("_", " ")}</option>' for v in values)


PAGE = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Tashkent apartment price</title>
<style>
:root{--bg:#fafaf7;--fg:#1d1d1b;--muted:#6b6b66;--card:#fff;--line:#e4e2da;--accent:#0b6b57}
@media (prefers-color-scheme:dark){:root{--bg:#161614;--fg:#eeeeea;--muted:#9a9a93;--card:#20201d;--line:#34332f;--accent:#4fc3a6}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.5 system-ui,sans-serif}
main{max-width:520px;margin:0 auto;padding:28px 16px}
h1{font-size:1.4rem;margin:0 0 4px}p.sub{color:var(--muted);margin:0 0 20px}
form{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px;display:grid;grid-template-columns:1fr 1fr;gap:12px}
label{display:flex;flex-direction:column;font-size:.85rem;color:var(--muted);gap:4px}
input,select{font:inherit;padding:8px;border:1px solid var(--line);border-radius:8px;background:var(--bg);color:var(--fg)}
.full{grid-column:1/-1}button{font:inherit;padding:11px;border:0;border-radius:8px;background:var(--accent);color:#fff;cursor:pointer}
#out{margin-top:16px;background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px;display:none}
#out b{font-size:1.8rem}#out small{color:var(--muted)}
</style>
<main><h1>Tashkent apartment price</h1>
<p class="sub">Estimated asking price from listing features.</p>
<form id="f">
<label class="full">District<select name="district">__D__</select></label>
<label>Area, m²<input name="area_m2" type="number" step="0.1" value="60" min="15" max="400" required></label>
<label>Rooms<input name="rooms" type="number" value="2" min="1" max="8" required></label>
<label>Floor<input name="floor" type="number" value="4" min="1" max="60" required></label>
<label>Floors in building<input name="floors_total" type="number" value="9" min="1" max="60" required></label>
<label>Building<select name="building_type">__B__</select></label>
<label>Renovation<select name="renovation">__R__</select></label>
<button class="full">Estimate price</button></form>
<div id="out" aria-live="polite"></div>
<p class="sub" style="margin-top:16px">Model trained on listing (asking) prices, not final sale prices. Estimate only.</p></main>
<script>
const f=document.getElementById('f'),out=document.getElementById('out');
const fmt=n=>n.toLocaleString('en-US');
f.addEventListener('submit',async e=>{e.preventDefault();
const d=Object.fromEntries(new FormData(f));
for(const k of['area_m2','rooms','floor','floors_total'])d[k]=Number(d[k]);
const r=await fetch('/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(d)});
const j=await r.json();out.style.display='block';
if(!r.ok){out.textContent=(j.detail&&j.detail[0]&&j.detail[0].msg)||j.detail||'Error';return}
out.innerHTML='<b>$'+fmt(j.price_usd)+'</b><br><small>likely range $'+fmt(j.price_low_usd)+' – $'+fmt(j.price_high_usd)+'</small><br>≈ '+fmt(j.price_uzs)+' UZS · $'+fmt(j.price_per_m2_usd)+' per m²';});
</script></html>"""


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def index():
    return (PAGE.replace("__D__", _options(DISTRICTS))
            .replace("__B__", _options(BUILDING_TYPES))
            .replace("__R__", _options(RENOVATIONS)))
