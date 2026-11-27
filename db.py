"""Database models, password hashing, JWT auth and a tiny rate limiter."""
import hashlib, hmac, os, secrets, time

import jwt
from fastapi import Depends, Header, HTTPException
from sqlalchemy import ForeignKey, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

DATABASE_URL = os.getenv("DATABASE_URL")
SECRET_KEY = os.getenv("SECRET_KEY")
if os.getenv("VERCEL") and not DATABASE_URL:
    raise RuntimeError("Set DATABASE_URL to a persistent PostgreSQL database on Vercel; serverless disk is temporary.")
if os.getenv("VERCEL") and (not SECRET_KEY or len(SECRET_KEY) < 32 or SECRET_KEY in {
        "change-me", "replace-with-a-unique-random-secret"}):
    raise RuntimeError("Set a unique SECRET_KEY in the Vercel project environment.")
SECRET = SECRET_KEY or hashlib.sha256((DATABASE_URL or secrets.token_hex(32)).encode()).hexdigest()
engine = create_engine((DATABASE_URL or "sqlite:///breathewise.db").replace("postgres://", "postgresql://", 1), pool_pre_ping=True)


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(primary_key=True)
    email: Mapped[str] = mapped_column(unique=True)
    pw: Mapped[str]


class Place(Base):
    __tablename__ = "saved_locations"
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True)
    name: Mapped[str]
    lat: Mapped[float]
    lon: Mapped[float]
    alert_at: Mapped[int | None]
    last_sent: Mapped[float] = mapped_column(default=0)


class Note(Base):
    __tablename__ = "notifications"
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True)
    text: Mapped[str]
    ts: Mapped[float]
    read: Mapped[bool] = mapped_column(default=False)


class Report(Base):
    __tablename__ = "community_reports"
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True)
    category: Mapped[str]
    text: Mapped[str]
    lat: Mapped[float] = mapped_column(index=True)
    lon: Mapped[float]
    ts: Mapped[float] = mapped_column(index=True)
    status: Mapped[str] = mapped_column(default="pending")


STATS = {"chat": 0}
Base.metadata.create_all(engine)


def _scrypt(password, salt):
    return hashlib.scrypt(password.encode(), salt=salt.encode(), n=2**14, r=8, p=1).hex()


def hash_pw(password):
    salt = secrets.token_hex(8)
    return f"{salt}${_scrypt(password, salt)}"


def check_pw(password, stored):
    salt, digest = stored.split("$")
    return hmac.compare_digest(_scrypt(password, salt), digest)


def make_token(uid):
    return jwt.encode({"sub": str(uid), "exp": time.time() + 7 * 86400}, SECRET, "HS256")


def get_db():
    with Session(engine) as s:
        yield s


def current_user(authorization: str = Header(""), db: Session = Depends(get_db)):
    try:
        uid = int(jwt.decode(authorization.removeprefix("Bearer "), SECRET, algorithms=["HS256"])["sub"])
    except (jwt.PyJWTError, ValueError):
        raise HTTPException(401, "Not authenticated")
    user = db.get(User, uid)
    if not user:
        raise HTTPException(401, "Not authenticated")
    return user


_hits = {}
_last_prune = 0


def limited(key, per_minute=10):
    global _last_prune
    now = time.time()
    # Drop inactive keys periodically so random client IPs cannot grow this
    # per-process limiter without bound.
    if now - _last_prune > 300:
        _hits.clear()
        _last_prune = now
    _hits[key] = [t for t in _hits.get(key, []) if now - t < 60] + [now]
    return len(_hits[key]) > per_minute
