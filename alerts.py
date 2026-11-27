"""Server-side alert job. Run every 15 min: python alerts.py"""
import os
import smtplib
import time
from email.message import EmailMessage

from sqlalchemy import select
from sqlalchemy.orm import Session

from aqi import compute
from db import Note, Place, User, engine
from main import VARS, fetch

COOLDOWN = 3 * 3600


def send(to, text):
    if not os.getenv("SMTP_HOST"):
        return
    m = EmailMessage()
    m["From"], m["To"], m["Subject"] = os.getenv("SMTP_FROM", os.getenv("SMTP_USER")), to, "BreatheWise AI air quality alert"
    m.set_content(text)
    with smtplib.SMTP(os.environ["SMTP_HOST"], 587) as s:
        s.starttls()
        s.login(os.environ["SMTP_USER"], os.environ["SMTP_PASS"])
        s.send_message(m)


def run():
    with Session(engine) as db:
        for p in db.scalars(select(Place).where(Place.alert_at.is_not(None))):
            if time.time() - p.last_sent < COOLDOWN:
                continue
            try:
                g = compute(fetch([(p.lat, p.lon)], current=",".join(VARS))[0]["current"])
                if g and g["aqi"] >= p.alert_at:
                    text = f"AQI {g['aqi']} ({g['category']}) at {p.name} reached your alert level {p.alert_at}."
                    db.add(Note(user_id=p.user_id, text=text, ts=time.time()))
                    p.last_sent = time.time()
                    db.commit()
                    send(db.get(User, p.user_id).email, text)
            except Exception as e:  # one failing place must not stop the others
                db.rollback()
                print(f"alert check failed for place {p.id}: {e}")


if __name__ == "__main__":
    run()
