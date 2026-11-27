"""CPCB (India) AQI: sub-index per pollutant via linear interpolation; overall AQI = worst sub-index."""
# Upper concentration edges for bands Good..Very Poor (above last edge = Severe). CO in mg/m3, rest ug/m3.
EDGES = {
    "pm2_5": [30, 60, 90, 120, 250],
    "pm10": [50, 100, 250, 350, 430],
    "nitrogen_dioxide": [40, 80, 180, 280, 400],
    "sulphur_dioxide": [40, 80, 380, 800, 1600],
    "ozone": [50, 100, 168, 208, 748],
    "carbon_monoxide": [1, 2, 10, 17, 34],
}
INDEX = [(0, 50), (50, 100), (100, 200), (200, 300), (300, 400), (400, 500)]
CATEGORIES = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]


def sub_index(pollutant, c):
    # Negative model values are not physically meaningful and can produce
    # negative AQI values with the linear interpolation below.
    c = max(0.0, float(c))
    lo = 0
    for level, hi in enumerate(EDGES[pollutant]):
        if c <= hi:
            i_lo, i_hi = INDEX[level]
            return round(i_lo + (i_hi - i_lo) * (c - lo) / (hi - lo))
        lo = hi
    return 500


def compute(readings):
    """readings: Open-Meteo style names, CO in ug/m3. Returns None when CPCB minimum data rules aren't met."""
    subs = {}
    for p in EDGES:
        v = readings.get(p)
        if v is not None:
            subs[p] = sub_index(p, v / 1000 if p == "carbon_monoxide" else v)
    if len(subs) < 3 or not {"pm2_5", "pm10"} & subs.keys():
        return None
    dominant = max(subs, key=subs.get)
    value = subs[dominant]
    level = min(int(value > 50) + int(value > 100) + int(value > 200) + int(value > 300) + int(value > 400), 5)
    return {"aqi": value, "subs": subs, "dominant": dominant, "level": level, "category": CATEGORIES[level]}

GUIDANCE = [
    "Air is good. Enjoy outdoor activities.",
    "Very sensitive people may notice minor breathing discomfort. Outdoor activity is fine for most.",
    "Children, older adults and people with lung or heart conditions should reduce prolonged outdoor exertion.",
    "Prefer indoor exercise. Sensitive groups should stay indoors; consider an N95 mask outside.",
    "Avoid outdoor exertion, keep windows closed, and wear an N95 mask if you must go out.",
    "Serious risk: stay indoors, avoid all exertion, and wear an N95 mask if you must go out.",
]
