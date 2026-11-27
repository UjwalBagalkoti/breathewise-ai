"""Measured readings from official monitoring stations via OpenAQ v3 (needs OPENAQ_API_KEY)."""
import os
import time
from datetime import datetime, timezone
from math import cos, hypot, radians

import httpx

from aqi import compute

API = "https://api.openaq.org/v3"
KEYS = {"pm25": "pm2_5", "pm10": "pm10", "no2": "nitrogen_dioxide", "so2": "sulphur_dioxide", "o3": "ozone", "co": "carbon_monoxide"}
_cache = {}


def _get(path, **params):
    r = httpx.get(API + path, params=params, headers={"X-API-Key": os.environ["OPENAQ_API_KEY"]}, timeout=15)
    r.raise_for_status()
    return r.json()["results"]


def stations(lat, lon, radius=25000, limit=8):
    if not os.getenv("OPENAQ_API_KEY"):
        return []
    key = (round(lat, 2), round(lon, 2))
    if key in _cache and time.time() - _cache[key][0] < 900:
        return _cache[key][1]
    out = []
    try:
        for loc in _get("/locations", coordinates=f"{lat},{lon}", radius=radius, limit=limit):
            params = {s["id"]: s["parameter"] for s in loc["sensors"]}
            vals, seen = {}, ""
            for x in _get(f"/locations/{loc['id']}/latest"):
                p = params.get(x["sensorsId"])
                if not p or p["name"] not in KEYS or x["value"] is None:
                    continue
                v = x["value"]
                if p["name"] == "co" and p["units"] == "ppm":
                    v *= 1145  # ppm -> ug/m3
                elif p["units"] != "µg/m³":
                    continue  # never guess unit conversions
                vals[KEYS[p["name"]]] = v
                seen = max(seen, x["datetime"]["utc"])
            if not vals:
                continue
            age = (datetime.now(timezone.utc) - datetime.fromisoformat(seen.replace("Z", "+00:00"))).total_seconds() // 60
            g, c = compute(vals) or {}, loc["coordinates"]
            out.append({"name": loc.get("name") or "Station", "lat": c["latitude"], "lon": c["longitude"],
                        "km": round(hypot((c["latitude"] - lat) * 111, (c["longitude"] - lon) * 111 * cos(radians(lat))), 1),
                        "observed_at": seen, "age_min": int(age), "stale": age > 180,
                        "aqi": g.get("aqi"), "level": g.get("level"), "category": g.get("category")})
    except (httpx.HTTPError, KeyError):
        return []
    out.sort(key=lambda s: s["km"])
    _cache[key] = (time.time(), out)
    return out
