"""Minimal Digi-Key Product Information API v4 client (2-legged OAuth).

Endpoints used (from ProductSearch v4 swagger):
  POST {host}/v1/oauth2/token                    – client-credentials token
  POST {host}/products/v4/search/keyword         – KeywordSearch (StandardPricing, stock, status, parameters)

KeywordSearch is used for both price look-ups and discovery because, unlike
ProductDetails/ProductPricing, it does not require X-DIGIKEY-Account-Id with
2-legged OAuth.

Credentials are never hard-coded: they come from Streamlit secrets
([digikey] client_id / client_secret / sandbox) or environment variables
DIGIKEY_CLIENT_ID / DIGIKEY_CLIENT_SECRET.
"""
from __future__ import annotations

import os
import re
import time

import requests

PROD = "https://api.digikey.com"
SANDBOX = "https://sandbox-api.digikey.com"
TIMEOUT = 15


class DigiKeyError(RuntimeError):
    pass


class DigiKeyClient:
    def __init__(self, client_id: str, client_secret: str, sandbox: bool = False,
                 site: str = "US", currency: str = "USD", session: requests.Session | None = None):
        if not client_id or not client_secret:
            raise DigiKeyError("missing client_id / client_secret")
        self.client_id, self.client_secret = client_id, client_secret
        # DIGIKEY_BASE_URL is only for local testing against a mock server
        self.host = os.environ.get("DIGIKEY_BASE_URL") or (SANDBOX if sandbox else PROD)
        self.site, self.currency = site, currency
        self.s = session or requests.Session()
        self._token, self._exp = None, 0.0

    # ---- auth --------------------------------------------------------------
    def token(self) -> str:
        if self._token and time.time() < self._exp - 60:
            return self._token
        try:
            r = self.s.post(f"{self.host}/v1/oauth2/token", timeout=TIMEOUT,
                            data={"client_id": self.client_id, "client_secret": self.client_secret,
                                  "grant_type": "client_credentials"})
        except requests.RequestException:
            raise DigiKeyError("could not connect to Digi-Key") from None
        if r.status_code != 200:
            raise DigiKeyError("invalid API credentials" if r.status_code in (400, 401) else f"token request failed ({r.status_code})")
        j = r.json()
        self._token = j["access_token"]
        self._exp = time.time() + float(j.get("expires_in", 600))
        return self._token

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self.token()}", "X-DIGIKEY-Client-Id": self.client_id,
                "X-DIGIKEY-Locale-Site": self.site, "X-DIGIKEY-Locale-Currency": self.currency,
                "X-DIGIKEY-Locale-Language": "en", "Content-Type": "application/json"}

    # ---- KeywordSearch ------------------------------------------------------
    def keyword_search(self, keywords: str, limit: int = 10, in_stock: bool = False,
                       exclude_marketplace: bool = True, sort_by_price: bool = False) -> dict:
        body = {"Keywords": keywords[:250], "Limit": max(1, min(int(limit), 50)), "Offset": 0,
                "FilterOptionsRequest": {}}
        if in_stock:
            body["FilterOptionsRequest"]["SearchOptions"] = ["InStock"]
        if exclude_marketplace:
            body["FilterOptionsRequest"]["MarketPlaceFilter"] = "ExcludeMarketPlace"
        if sort_by_price:
            body["SortOptions"] = {"Field": "Price", "SortOrder": "Ascending"}
        try:
            r = self.s.post(f"{self.host}/products/v4/search/keyword", json=body,
                            headers=self._headers(), timeout=TIMEOUT)
        except requests.RequestException:
            raise DigiKeyError("could not connect to Digi-Key") from None
        if r.status_code == 429:
            raise DigiKeyError("rate limit exceeded (429)")
        if r.status_code != 200:
            raise DigiKeyError(f"keyword search failed ({r.status_code})")
        return r.json()


# ---------------------------------------------------------------------------
# Parsing helpers (pure functions, unit-tested with spec-shaped mock data)
# ---------------------------------------------------------------------------
def qty1_price(product: dict) -> float | None:
    """Lowest qty-1 standard price across non-marketplace package variations."""
    best = None
    for v in product.get("ProductVariations") or []:
        if v.get("MarketPlace"):
            continue
        for pb in v.get("StandardPricing") or []:
            if pb.get("BreakQuantity") == 1 and pb.get("UnitPrice"):
                best = pb["UnitPrice"] if best is None else min(best, pb["UnitPrice"])
    if best is None and not (product.get("ProductVariations") or []) and product.get("UnitPrice"):
        best = float(product["UnitPrice"])          # no variation data at all
    return best


def status_of(product: dict) -> str:
    if product.get("EndOfLife"):
        return "End of life"
    if product.get("Discontinued"):
        return "Discontinued at Digi-Key"
    st = (product.get("ProductStatus") or {}).get("Status") or "Unknown"
    return st


def pick_match(resp: dict, mpn: str) -> dict | None:
    cands = (resp.get("ExactMatches") or []) + (resp.get("Products") or [])
    up = mpn.upper()
    exact = [p for p in cands if (p.get("ManufacturerProductNumber") or "").upper() == up]
    starts = [p for p in cands if (p.get("ManufacturerProductNumber") or "").upper().startswith(up)]
    pool = [p for p in (exact or starts) if qty1_price(p) is not None] or (exact or starts)
    if not pool:
        return None
    # prefer active, in-stock, cheapest
    return sorted(pool, key=lambda p: (status_of(p) != "Active", -(p.get("QuantityAvailable") or 0),
                                       qty1_price(p) or 1e9))[0]


def product_summary(p: dict) -> dict:
    return dict(mpn=p.get("ManufacturerProductNumber"),
                maker=(p.get("Manufacturer") or {}).get("Name"),
                description=(p.get("Description") or {}).get("ProductDescription"),
                detailed=(p.get("Description") or {}).get("DetailedDescription"),
                price=qty1_price(p), stock=p.get("QuantityAvailable"), status=status_of(p),
                url=p.get("ProductUrl"), datasheet=p.get("DatasheetUrl"),
                lead=p.get("ManufacturerLeadWeeks"), params=params_of(p))


def params_of(p: dict) -> dict:
    return {(x.get("ParameterText") or ""): (x.get("ValueText") or "") for x in p.get("Parameters") or []}


_NUM = r"(\d+(?:\.\d+)?)"


def parse_range_g(txt: str) -> float | None:
    vals = [float(v) for v in re.findall(_NUM + r"\s*g", txt or "", flags=re.I)]
    return max(vals) if vals else None


def parse_bandwidth_hz(txt: str) -> float | None:
    vals = []
    for num, unit in re.findall(_NUM + r"\s*(k?Hz)", txt or "", flags=re.I):
        vals.append(float(num) * (1000 if unit.lower().startswith("k") else 1))
    return max(vals) if vals else None


def parse_axes(txt: str) -> int | None:
    if not txt:
        return None
    n = len(set(re.findall(r"\b([XYZ])\b", txt.upper())))
    return n or None


def parse_tmax(txt: str) -> float | None:
    m = re.findall(r"(-?\d+(?:\.\d+)?)\s*°?\s*C", txt or "")
    return max(float(v) for v in m) if m else None


def discovered_part(p: dict) -> dict:
    """Map a KeywordSearch product into the advisor's part format (noise unknown)."""
    s = product_summary(p)
    pr = s["params"]
    get = lambda *keys: next((pr[k] for k in pr for kk in keys if kk.lower() in k.lower()), "")
    return dict(part=s["mpn"], maker=s["maker"] or "", kind=s["description"] or "accelerometer",
                range_g=parse_range_g(get("Acceleration Range")),
                bw_hz=parse_bandwidth_hz(get("Bandwidth")),
                axes=parse_axes(get("Axis")), interface=get("Output Type") or "",
                tmax=parse_tmax(get("Operating Temperature")), status=s["status"],
                price_usd=s["price"], stock=s["stock"], url=s["url"], datasheet=s["datasheet"],
                noise=None)


def credentials(secrets=None) -> tuple[str, str, bool] | None:
    """Return (client_id, client_secret, sandbox) from Streamlit secrets or env, else None."""
    cid = sec = None
    sandbox = False
    try:
        if secrets is not None and "digikey" in secrets:
            d = secrets["digikey"]
            cid, sec = d.get("client_id"), d.get("client_secret")
            sandbox = bool(d.get("sandbox", False))
    except Exception:
        pass
    cid = cid or os.environ.get("DIGIKEY_CLIENT_ID")
    sec = sec or os.environ.get("DIGIKEY_CLIENT_SECRET")
    if os.environ.get("DIGIKEY_SANDBOX", "").lower() in ("1", "true", "yes"):
        sandbox = True
    return (cid, sec, sandbox) if cid and sec else None
