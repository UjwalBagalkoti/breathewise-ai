import os
import time

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from db import STATS, Note, Place, Report, User, current_user, get_db

router = APIRouter(prefix="/api")
ADMINS = {e.strip().lower() for e in os.getenv("ADMIN_EMAILS", "").split(",") if e.strip()}


def admin_user(user: User = Depends(current_user)):
    if user.email not in ADMINS:
        raise HTTPException(403, "Admins only")
    return user


@router.get("/me")
def me(user: User = Depends(current_user)):
    return {"email": user.email, "admin": user.email in ADMINS}


@router.get("/admin/health")
def health(_: User = Depends(admin_user), db: Session = Depends(get_db)):
    from main import fetch  # lazy: main imports this module
    start = time.time()
    try:
        fetch([(12.97, 77.59)], current="pm2_5")
        ok = True
    except HTTPException:
        ok = False

    def count(model):
        return db.scalar(select(func.count()).select_from(model))

    return {"users": count(User), "saved_places": count(Place), "alerts_sent": count(Note), "reports": count(Report),
            "providers": {"open_meteo": ok, "open_meteo_ms": round((time.time() - start) * 1000),
                          "openaq_configured": bool(os.getenv("OPENAQ_API_KEY")), "gemini_configured": bool(os.getenv("GEMINI_API_KEY"))},
            "ai_requests_this_instance": STATS["chat"]}


@router.get("/admin/reports")
def reports(_: User = Depends(admin_user), db: Session = Depends(get_db)):
    q = select(Report).where(Report.status != "rejected").order_by(Report.ts.desc()).limit(50)
    return [{"id": r.id, "category": r.category, "text": r.text, "status": r.status} for r in db.scalars(q)]


@router.post("/admin/reports/{rid}/reject")
def reject(rid: int, _: User = Depends(admin_user), db: Session = Depends(get_db)):
    r = db.get(Report, rid)
    if not r:
        raise HTTPException(404, "Not found")
    r.status = "rejected"
    db.commit()
    return {"ok": True}


@router.post("/admin/reports/{rid}/approve")
def approve(rid: int, _: User = Depends(admin_user), db: Session = Depends(get_db)):
    r = db.get(Report, rid)
    if not r:
        raise HTTPException(404, "Not found")
    r.status = "approved"
    db.commit()
    return {"ok": True}
