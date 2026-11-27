from aqi import compute, sub_index


def test_breakpoints():
    assert sub_index("pm2_5", 30) == 50
    assert sub_index("pm2_5", 60) == 100
    assert sub_index("pm2_5", 90) == 200
    assert sub_index("pm10", 600) == 500


def test_dominant_and_category():
    r = compute({"pm2_5": 92, "pm10": 145, "nitrogen_dioxide": 38})
    assert r["dominant"] == "pm2_5" and r["category"] == "Poor"


def test_co_unit_conversion():
    assert compute({"pm2_5": 10, "pm10": 10, "carbon_monoxide": 5000})["dominant"] == "carbon_monoxide"


def test_insufficient_data_returns_none():
    assert compute({"pm2_5": 50, "ozone": 20}) is None
    assert compute({"nitrogen_dioxide": 1, "ozone": 1, "sulphur_dioxide": 1}) is None


def test_guidance_covers_every_level():
    from aqi import CATEGORIES, GUIDANCE
    assert len(GUIDANCE) == len(CATEGORIES)


def test_best_time_ignores_missing():
    from main import best_time
    s = [{"forecast": True, "aqi": None}, {"forecast": True, "aqi": 40}, {"forecast": True, "aqi": 30}, {"forecast": False, "aqi": 1}]
    assert best_time(s)["aqi"] == 30
