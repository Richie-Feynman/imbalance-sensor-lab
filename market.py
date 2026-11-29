"""Market advisor: off-the-shelf MEMS accelerometers evaluated against our application.

Specs and prices were collected from manufacturer product pages and distributor
listings on 29 Nov 2026 (see `source` of each part). Prices change often:
use the live links in the app to check current stock and price.
"""
from __future__ import annotations

import urllib.parse

import numpy as np

import sensor_model as sm

SNAPSHOT_DATE = "29 Nov 2026"

# price_usd: qty-1 distributor price converted to USD where needed (approx.);
# None = no current price found (end-of-life / last-time-buy).
PARTS = [
    dict(part="ADXL355BEZ", dk_query="ADXL355BEZ", maker="Analog Devices", kind="3-axis digital, low noise",
         range_g=8, noise=22.5, bw_hz=1500, axes=3, interface="SPI / I²C, 20-bit",
         tmax=125, status="Active", price_usd=60.0,
         price_note="€55.73 qty 1 (Digi-Key IE) ≈ $60; ADI 1k list from $46.03",
         notes="Lowest noise in the list, but ±8 g max range and 1.5 kHz bandwidth.",
         source="https://www.analog.com/en/products/adxl355.html"),
    dict(part="ADXL357BBEZ", dk_query="ADXL357BBEZ", maker="Analog Devices", kind="3-axis digital, low noise, wide range",
         range_g=40, noise=75.0, bw_hz=5300, axes=3, interface="SPI / I²C, 20-bit",
         tmax=125, status="Active", price_usd=72.92,
         price_note="$72.92 qty 1 (Digi-Key US); ADI 1k list from $61.16",
         notes="Same family as the on-shaft module of Meng et al.; ±10/20/40 g, -40…125 °C.",
         source="https://www.analog.com/en/products/adxl357.html"),
    dict(part="IIS3DWB", dk_query="IIS3DWBTR", maker="STMicroelectronics", kind="3-axis digital vibration sensor",
         range_g=16, noise=75.0, bw_hz=6000, axes=3, interface="SPI, 16-bit, 26.7 kHz ODR",
         tmax=105, status="Active", price_usd=20.41,
         price_note="$20.41 qty 1 (Digi-Key US)",
         notes="Purpose-built for condition monitoring: flat DC–6 kHz, ±2…16 g.",
         source="https://www.st.com/en/mems-and-sensors/iis3dwb.html"),
    dict(part="ISM330DHCX", dk_query="ISM330DHCXTR", maker="STMicroelectronics", kind="6-axis industrial IMU",
         range_g=16, noise=60.0, bw_hz=2000, axes=3, interface="SPI / I²C, 16-bit, ML core",
         tmax=105, status="Active", price_usd=7.82,
         price_note="$7.82 qty 1 (Digi-Key US)",
         notes="Cheap, 60 µg/√Hz, ML core on chip. Usable band ≈ 2 kHz: bandwidth = ODR/2, but ST warns of sensor resonance at 2.6 kHz (X, Y) and 2.17 kHz (Z).",
         source="https://www.st.com/en/mems-and-sensors/ism330dhcx.html"),
    dict(part="ADXL1002BCPZ", dk_query="ADXL1002BCPZ", maker="Analog Devices", kind="1-axis analog, wide band",
         range_g=50, noise=25.0, bw_hz=11000, axes=1, interface="Analog (needs external ADC)",
         tmax=125, status="Active", price_usd=64.40,
         price_note="≈$64 qty 1 (Digi-Key US); ADI 1k list from $44.97",
         notes="Very low noise and 11 kHz bandwidth, but single axis: two parts for two radial axes.",
         source="https://www.analog.com/en/products/adxl1002.html"),
    dict(part="KX134-1211", dk_query="KX134-1211", maker="ROHM / Kionix", kind="3-axis digital, high g",
         range_g=64, noise=300.0, bw_hz=8500, axes=3, interface="SPI / I²C, 16-bit",
         tmax=105, status="Last time buy", price_usd=None,
         price_note="No current list price – end of life announced",
         notes="Built-in RMS/filter engine for machine monitoring, but noisy and being discontinued.",
         source="https://www.rohm.com/products/sensors-mems/accelerometer-ics/kx134-1211-product"),
    dict(part="ADXL345", dk_query="ADXL345BCCZ", maker="Analog Devices", kind="3-axis digital, general purpose",
         range_g=16, noise=410.0, bw_hz=1600, axes=3, interface="SPI / I²C, 13-bit",
         tmax=85, status="Active", price_usd=3.74,
         price_note="ADI 1k list from $3.74 (qty-1 higher)",
         notes="Noise derived from datasheet (0.75 LSB rms at 100 Hz ODR, 3.9 mg/LSB); 85 °C max.",
         source="https://www.analog.com/en/products/adxl345.html"),
    dict(part="MPU-6050", dk_query="MPU-6050", maker="TDK InvenSense", kind="6-axis consumer IMU",
         range_g=16, noise=400.0, bw_hz=260, axes=3, interface="I²C, 16-bit",
         tmax=85, status="End of life", price_usd=None,
         price_note="EOL (TDK recommends ICM-42670-P); hobby modules still sold",
         notes="Common in student projects, but 260 Hz low-pass limit and EOL.",
         source="https://invensense.tdk.com/?p=559"),
]


def with_live(part: dict, live: dict | None) -> dict:
    """Overlay live Digi-Key price / stock / status on a curated part (fallback: snapshot)."""
    q = dict(part)
    q["stock"] = None
    q["price_source"] = "snapshot"
    if live and not live.get("error"):
        if live.get("price"):
            q["price_usd"] = float(live["price"])
            q["price_source"] = "live"
        q["stock"] = live.get("stock")
        if live.get("status"):
            q["status"] = live["status"]
        q["price_note"] = (f"Digi-Key live: ${live['price']:.2f} qty 1" if live.get("price") else "Digi-Key live: no qty-1 price") \
            + (f", {live['stock']:,} in stock" if live.get("stock") is not None else "") + f", status {q['status']}"
        if live.get("url"):
            q["dk_url"] = live["url"]
    return q


def search_links(part: str) -> dict:
    q = urllib.parse.quote(part)
    return {
        "Digi-Key": f"https://www.digikey.com/en/products/result?keywords={q}",
        "Mouser": f"https://www.mouser.com/c/?q={q}",
        "Octopart": f"https://octopart.com/search?q={q}",
    }


def evaluate(part: dict, p: dict) -> dict:
    """Run the datasheet numbers through the same application model as our design."""
    p = sm.p_full(p)
    f_hi = 10 * p["rpm_max"] / 60
    f1 = p["rpm_min"] / 60
    a1 = sm.imbalance_accel_mg(p["u_gmm"], p["rpm_min"], p["meff_kg"])
    nbin = part["noise"] * np.sqrt(f1 / p["nrev"]) * 1e-3
    snr = 20 * np.log10(a1 / nbin)
    an = part["noise"] * 1e-6 * sm.G0
    fhi_v = min(1000.0, part["bw_hz"])
    vel = an / (2 * np.pi) * np.sqrt(max(1 / 10 - 1 / fhi_v, 0)) * 1e3
    n_units = 2 if part["axes"] == 1 else 1        # two radial axes needed
    cost = None if part["price_usd"] is None else part["price_usd"] * n_units
    checks = {
        "Range ≥ ±a_max": part["range_g"] >= p["amax_g"],
        "Bandwidth ≥ 10X": part["bw_hz"] >= f_hi,
        "1X SNR ≥ 20 dB": snr >= sm.REQ["snr_db"],
        "Velocity noise ≤ 0.07 mm/s": vel <= sm.REQ["vnoise_mms"],
        "Temperature rating": part["tmax"] >= p["temp_c"] + 10,
        "In production": part["status"] == "Active",
    }
    return dict(snr=snr, vel=vel, minU=3 * nbin / a1 * p["u_gmm"], f_hi=f_hi, n_units=n_units,
                cost=cost, checks=checks, n_pass=sum(checks.values()), all_pass=all(checks.values()))


def score(ev: dict, part: dict, w_perf: float, w_cost: float, w_int: float, budget: float) -> float:
    """0-100 score: hard-requirement failures are penalised, then weighted preferences."""
    perf = np.clip((ev["snr"] - 20) / 40, 0, 1) * 0.5 + np.clip(np.log10(part["bw_hz"] / ev["f_hi"]) / 1.3, 0, 1) * 0.3 \
        + np.clip((0.07 - ev["vel"]) / 0.07, 0, 1) * 0.2
    if ev["cost"] is None:
        cst = 0.0
    else:
        cst = float(np.clip(1 - np.log10(max(ev["cost"], 1)) / np.log10(max(budget, 2) * 1.5), 0, 1))
    integ = (1.0 if "SPI" in part["interface"] else 0.4) * (1.0 if part["axes"] == 3 else 0.6)
    tot = (w_perf * perf + w_cost * cst + w_int * integ) / max(w_perf + w_cost + w_int, 1e-9)
    penalty = 0.6 ** (len(ev["checks"]) - ev["n_pass"])
    if ev["cost"] is not None and ev["cost"] > budget:
        penalty *= 0.5
    return float(100 * tot * penalty)


def advise(rows: list[dict], budget: float) -> dict:
    """Build the advisor's recommendation text from evaluated rows (sorted by score)."""
    ok = [r for r in rows if r["ev"]["all_pass"]]
    ok_budget = [r for r in ok if r["ev"]["cost"] is not None and r["ev"]["cost"] <= budget]
    out = {}
    if ok_budget:
        best = max(ok_budget, key=lambda r: r["score"])
        cheapest = min(ok_budget, key=lambda r: r["ev"]["cost"])
        perf = max(ok, key=lambda r: r["ev"]["snr"] + 10 * np.log10(r["part"]["bw_hz"] / r["ev"]["f_hi"]))
        out["best"] = best
        out["budget"] = cheapest
        out["performance"] = perf
    else:
        out["best"] = None
    out["avoid"] = [r for r in rows if not r["ev"]["all_pass"]]
    return out


def failed(ev: dict) -> list[str]:
    return [k for k, v in ev["checks"].items() if not v]


def discovered_to_parts(found: list[dict], noise_by_part: dict) -> list[dict]:
    """Turn Digi-Key discoveries with a user-entered noise density into advisor parts."""
    out = []
    for f in found:
        nz = noise_by_part.get(f["part"])
        try:
            nz = float(nz)
        except (TypeError, ValueError):
            continue
        if not np.isfinite(nz) or nz <= 0 or not all(f.get(k) for k in ("range_g", "bw_hz", "axes")):
            continue
        out.append(dict(f, noise=nz, tmax=f.get("tmax") or 85, kind=(f.get("kind") or "accelerometer")[:40],
                        interface=f.get("interface") or "see datasheet", price_source="Digi-Key live",
                        price_note=(f"Digi-Key live: ${f['price_usd']:.2f} qty 1" if f.get("price_usd") else "no qty-1 price"),
                        notes="Discovered on Digi-Key; noise density entered from the datasheet.",
                        source=f.get("datasheet") or f.get("url") or "", dk_query=f["part"], dk_url=f.get("url")))
    return out
