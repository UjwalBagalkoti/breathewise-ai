from fastapi.testclient import TestClient

from main import app

c = TestClient(app)
PLACE = {"name": "Home", "lat": 12.9, "lon": 77.6, "alert_at": 100}


_tok = {}


def signup(email):
    if email not in _tok:
        r = c.post("/api/signup", json={"email": email, "password": "password123"})
        assert r.status_code == 200
        _tok[email] = {"Authorization": "Bearer " + r.json()["token"]}
    return _tok[email]


def test_requires_auth():
    assert c.get("/api/places").status_code == 401


def test_places_are_private():
    a, b = signup("a@x.io"), signup("b@x.io")
    pid = c.post("/api/places", headers=a, json=PLACE).json()["id"]
    assert c.get("/api/places", headers=b).json() == []
    assert c.delete(f"/api/places/{pid}", headers=b).status_code == 404


def test_duplicate_email_and_bad_login():
    signup("c@x.io")
    assert c.post("/api/signup", json={"email": "c@x.io", "password": "password123"}).status_code == 409
    assert c.post("/api/login", json={"email": "c@x.io", "password": "wrongpass1"}).status_code == 401


def test_alert_job_notifies_once_per_cooldown(monkeypatch):
    import alerts
    monkeypatch.setattr(alerts, "fetch", lambda *a, **k: [{"current": {"pm2_5": 200, "pm10": 300, "ozone": 10}}])
    h = signup("d@x.io")
    c.post("/api/places", headers=h, json=PLACE)
    alerts.run()
    alerts.run()
    assert len(c.get("/api/notes", headers=h).json()) == 1


def test_station_units_and_staleness(monkeypatch):
    import openaq
    monkeypatch.setenv("OPENAQ_API_KEY", "k")
    openaq._cache.clear()
    sensors = [{"id": i, "parameter": {"name": n, "units": u}} for i, n, u in
               [(1, "pm25", "µg/m³"), (2, "pm10", "µg/m³"), (3, "no2", "ppb"), (4, "o3", "µg/m³")]]
    latest = [{"sensorsId": i, "value": v, "datetime": {"utc": "2020-01-01T00:00:00Z"}} for i, v in [(1, 92), (2, 145), (3, 50), (4, 30)]]
    monkeypatch.setattr(openaq, "_get", lambda path, **p: [{"id": 9, "name": "S", "coordinates": {"latitude": 1, "longitude": 1}, "sensors": sensors}] if path == "/locations" else latest)
    s = openaq.stations(1, 1)[0]
    assert s["stale"] and s["category"] == "Poor"


def test_history_daily_stats():
    from main import daily_stats
    d = daily_stats(["2026-01-01T00:00", "2026-01-01T01:00", "2026-01-02T00:00"], [100, 200, None])
    assert d == [{"day": "2026-01-01", "avg": 150, "max": 200}]


def test_community_reports_moderation_and_admin():
    u, boss = signup("norm@x.io"), signup("boss@x.io")
    rep = {"category": "smoke", "text": "Smoke from a burning pile", "lat": 12.97, "lon": 77.59}
    assert c.post("/api/reports", json=rep).status_code == 401
    rid = c.post("/api/reports", headers=u, json=rep).json()["id"]
    assert c.post("/api/reports", headers=boss, json=rep).status_code == 409
    assert c.post("/api/reports", headers=boss, json={**rep, "category": "dust", "text": "see http://spam.io"}).status_code == 400
    assert len(c.get("/api/reports?lat=12.97&lon=77.59").json()) == 1
    assert c.get("/api/me", headers=u).json()["admin"] is False
    assert c.get("/api/admin/health", headers=u).status_code == 403
    assert c.get("/api/admin/health", headers=boss).status_code == 200
    assert c.post(f"/api/admin/reports/{rid}/reject", headers=boss).status_code == 200
    assert c.get("/api/reports?lat=12.97&lon=77.59").json() == []


def test_news_keeps_only_https_links(monkeypatch):
    import main
    rss = b"<rss><channel><item><title>A</title><link>https://x.io/a</link><source>X</source></item><item><title>B</title><link>javascript:alert(1)</link></item></channel></rss>"
    monkeypatch.setattr(main.httpx, "get", lambda *a, **k: type("R", (), {"content": rss, "raise_for_status": lambda s: None})())
    assert [n["title"] for n in c.get("/api/news?city=Testville").json()] == ["A"]


def test_cron_requires_secret():
    assert c.get("/api/cron/alerts").status_code == 401
