"""
auth.py
───────
JWT-based authentication for HelloHospital.

Flow:
  1. User POSTs credentials to /auth/login
  2. Server verifies credentials, returns a signed JWT token
  3. All protected endpoints require  Authorization: Bearer <token>
  4. Token expires after JWT_EXPIRE_MINUTES (set in .env)

Libraries used:
  • python-jose  — JWT signing/verification  (free, open source)
  • passlib      — bcrypt password hashing   (free, open source)

No OAuth service, no billing, no external auth provider needed.
"""

import os
import logging
from datetime import datetime, timedelta, timezone
from typing import Optional

from dotenv import load_dotenv
from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from jose import JWTError, jwt
from passlib.context import CryptContext
from pydantic import BaseModel

load_dotenv()

logger = logging.getLogger(__name__)

# ── Config from .env ──────────────────────────────────────────
SECRET_KEY      = os.getenv("JWT_SECRET_KEY", "change-me-in-production")
ALGORITHM       = os.getenv("JWT_ALGORITHM", "HS256")
EXPIRE_MINUTES  = int(os.getenv("JWT_EXPIRE_MINUTES", "60"))

# ── Demo user store (in production: replace with a real DB) ───
# Passwords are stored as bcrypt hashes — never plain text
_pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

DEMO_USERNAME = os.getenv("DEMO_USERNAME", "hellohospital")
DEMO_PASSWORD = os.getenv("DEMO_PASSWORD", "Care@2025")

# Pre-hash the demo password at startup
_USERS_DB = {
    DEMO_USERNAME: {
        "username": DEMO_USERNAME,
        "hashed_password": _pwd_context.hash(DEMO_PASSWORD),
        "role": "staff",
    }
}

# ── FastAPI OAuth2 scheme (reads Bearer token from headers) ───
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/login")


# ── Pydantic models ───────────────────────────────────────────
class Token(BaseModel):
    access_token: str
    token_type: str
    expires_in: int      # seconds


class TokenData(BaseModel):
    username: Optional[str] = None


# ── Helper functions ──────────────────────────────────────────

def _verify_password(plain: str, hashed: str) -> bool:
    return _pwd_context.verify(plain, hashed)


def _authenticate_user(username: str, password: str) -> Optional[dict]:
    user = _USERS_DB.get(username)
    if not user:
        return None
    if not _verify_password(password, user["hashed_password"]):
        return None
    return user


def _create_access_token(data: dict) -> str:
    payload = data.copy()
    expire = datetime.now(timezone.utc) + timedelta(minutes=EXPIRE_MINUTES)
    payload.update({"exp": expire, "iat": datetime.now(timezone.utc)})
    return jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)


# ── FastAPI dependency — use on every protected route ─────────

async def get_current_user(token: str = Depends(oauth2_scheme)) -> dict:
    """
    Validates the JWT from the Authorization header.
    Raises 401 if token is missing, expired, or tampered.
    """
    credentials_exc = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Session expired or invalid. Please log in again.",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        username: str = payload.get("sub")
        if username is None:
            raise credentials_exc
    except JWTError:
        raise credentials_exc

    user = _USERS_DB.get(username)
    if user is None:
        raise credentials_exc
    return user


# ── Login handler — called from main.py ───────────────────────

async def login_handler(form_data: OAuth2PasswordRequestForm) -> Token:
    """
    Validate credentials and return a JWT token.
    Rate limiting should be added in production (e.g. slowapi).
    """
    user = _authenticate_user(form_data.username, form_data.password)
    if not user:
        logger.warning("Failed login attempt for user: %s", form_data.username)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    token = _create_access_token({"sub": user["username"], "role": user["role"]})
    logger.info("Successful login: %s", user["username"])
    return Token(
        access_token=token,
        token_type="bearer",
        expires_in=EXPIRE_MINUTES * 60,
    )
