import re
import time
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from db import Report, User, current_user, get_db, limited

router = APIRouter(prefix="/api")
BLOCKED = re.compile(r"https?://|www\.|<|>", re.I)


class ReportIn(BaseModel):
    category: Literal["smoke", "waste_burning", "industrial", "construction_dust", "dust", "other"]
    text: str = Field(min_length=3, max_length=300)
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)


@router.post("/reports")
def submit(b: ReportIn, user: User = Depends(current_user), db: Session = Depends(get_db)):
    if limited(("report", user.id), 5):
        raise HTTPException(429, "Too many reports")
    if BLOCKED.search(b.text):
        raise HTTPException(400, "Links and markup are not allowed")
    dup = db.scalar(select(Report).where(
        Report.category == b.category, Report.status != "rejected", Report.ts > time.time() - 7200,
        Report.lat.between(b.lat - .005, b.lat + .005), Report.lon.between(b.lon - .005, b.lon + .005)))
    if dup:
        raise HTTPException(409, "Similar report already exists nearby")
    r = Report(user_id=user.id, ts=time.time(), **b.model_dump())
    db.add(r)
    db.commit()
    return {"id": r.id}


@router.get("/reports")
def nearby(lat: float, lon: float, db: Session = Depends(get_db)):
    q = select(Report).where(
        Report.status == "approved", Report.ts > time.time() - 172800,
        Report.lat.between(lat - .25, lat + .25), Report.lon.between(lon - .25, lon + .25)).order_by(Report.ts.desc()).limit(50)
    return [{"id": r.id, "category": r.category, "text": r.text, "lat": r.lat, "lon": r.lon, "ts": r.ts} for r in db.scalars(q)]
