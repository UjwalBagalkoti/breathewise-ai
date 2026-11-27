from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field
from sqlalchemy import delete, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from db import Note, Place, Report, User, check_pw, current_user, get_db, hash_pw, limited, make_token

router = APIRouter(prefix="/api")


class Cred(BaseModel):
    email: str = Field(pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$", max_length=120)
    password: str = Field(min_length=8, max_length=100)


class PlaceIn(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    alert_at: int | None = Field(None, ge=50, le=500)


class AlertIn(BaseModel):
    alert_at: int | None = Field(None, ge=50, le=500)


def guard(req):
    if limited(("auth", req.client.host)):
        raise HTTPException(429, "Too many attempts")


@router.post("/signup")
def signup(c: Cred, req: Request, db: Session = Depends(get_db)):
    guard(req)
    if db.scalar(select(User).where(User.email == c.email.lower())):
        raise HTTPException(409, "Email already registered")
    user = User(email=c.email.lower(), pw=hash_pw(c.password))
    db.add(user)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(409, "Email already registered")
    return {"token": make_token(user.id)}


@router.post("/login")
def login(c: Cred, req: Request, db: Session = Depends(get_db)):
    guard(req)
    user = db.scalar(select(User).where(User.email == c.email.lower()))
    if not user or not check_pw(c.password, user.pw):
        raise HTTPException(401, "Invalid credentials")
    return {"token": make_token(user.id)}


def row(p):
    return {"id": p.id, "name": p.name, "lat": p.lat, "lon": p.lon, "alert_at": p.alert_at}


def own(db, user, pid):
    p = db.scalar(select(Place).where(Place.id == pid, Place.user_id == user.id))
    if not p:
        raise HTTPException(404, "Not found")
    return p


@router.get("/places")
def places(user: User = Depends(current_user), db: Session = Depends(get_db)):
    return [row(p) for p in db.scalars(select(Place).where(Place.user_id == user.id))]


@router.post("/places")
def add_place(b: PlaceIn, user: User = Depends(current_user), db: Session = Depends(get_db)):
    if len(db.scalars(select(Place).where(Place.user_id == user.id)).all()) >= 10:
        raise HTTPException(400, "Up to 10 saved places")
    p = Place(user_id=user.id, **b.model_dump())
    db.add(p)
    db.commit()
    return row(p)


@router.put("/places/{pid}")
def set_alert(pid: int, b: AlertIn, user: User = Depends(current_user), db: Session = Depends(get_db)):
    p = own(db, user, pid)
    p.alert_at, p.last_sent = b.alert_at, 0
    db.commit()
    return row(p)


@router.delete("/places/{pid}")
def del_place(pid: int, user: User = Depends(current_user), db: Session = Depends(get_db)):
    db.delete(own(db, user, pid))
    db.commit()
    return {"ok": True}


@router.get("/notes")
def notes(user: User = Depends(current_user), db: Session = Depends(get_db)):
    q = select(Note).where(Note.user_id == user.id).order_by(Note.ts.desc()).limit(20)
    return [{"text": n.text, "ts": n.ts, "read": n.read} for n in db.scalars(q)]


@router.post("/notes/read")
def read_notes(user: User = Depends(current_user), db: Session = Depends(get_db)):
    db.execute(update(Note).where(Note.user_id == user.id).values(read=True))
    db.commit()
    return {"ok": True}


@router.delete("/me")
def delete_me(user: User = Depends(current_user), db: Session = Depends(get_db)):
    for t in (Note, Place, Report):
        db.execute(delete(t).where(t.user_id == user.id))
    db.delete(user)
    db.commit()
    return {"ok": True}
