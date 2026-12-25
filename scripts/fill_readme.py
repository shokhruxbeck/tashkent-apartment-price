"""Copy the real test-set results from models/metrics.json into README.md.

Usage:  python scripts/fill_readme.py
Refuses to run if the model was trained on synthetic (fake) data.
"""
import json
import re
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
meta = json.loads((root / "models" / "metrics.json").read_text())
if "synthetic" in meta["data_source"].lower():
    sys.exit("This model was trained on SYNTHETIC data. Retrain on real listings first.")

m = meta["metrics"]
b, g = m["baseline"], m["model"]
table = f"""| Model | Median error | Mean error (MAPE) | MAE (USD) | R² |
|---|---|---|---|---|
| Baseline: district median price/m² × area | {b['median_ape_pct']:.1f}% | {b['mape_pct']:.1f}% | ${b['mae_usd']:,.0f} | {b['r2']:.2f} |
| **Gradient boosting** | **{g['median_ape_pct']:.1f}%** | **{g['mape_pct']:.1f}%** | **${g['mae_usd']:,.0f}** | **{g['r2']:.2f}** |

Evaluated on {meta['n_test']:,} held-out listings (trained on {meta['n_train']:,}). The 10–90% price range contains the
true asking price for **{m['range_coverage_pct']:.0f}%** of held-out listings. Data: {meta['data_source']}."""

readme = root / "README.md"
text = readme.read_text()
new = re.sub(r"(<!-- METRICS:START -->).*?(<!-- METRICS:END -->)",
             lambda _: f"<!-- METRICS:START -->\n{table}\n<!-- METRICS:END -->", text, flags=re.S)
readme.write_text(new)
print("README updated with real metrics.")
