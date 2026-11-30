"""
JWT token creation/verification and password hashing utilities.
"""
from datetime import datetime, timedelta, timezone
from typing import Optional

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from jose import JWTError, jwt
from passlib.context import CryptContext

from bson import ObjectId
from config import SECRET_KEY, ALGORITHM, ACCESS_TOKEN_EXPIRE_MINUTES
from database import get_db

import re

# Password hashing
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

# Bearer token extractor
security = HTTPBearer(auto_error=False)

# bcrypt only uses the first 72 bytes of a password
MAX_PASSWORD_BYTES = 72


def validate_password_strength(password: str) -> tuple[bool, str]:
    """
    Validates password complexity:
    - At least 8 characters
    - At least 1 uppercase letter
    - At least 1 lowercase letter
    - At least 1 number
    - At least 1 special character
    """
    if not password or len(password) < 8:
        return False, "Password must be at least 8 characters long."
    # bcrypt silently ignores everything after the first 72 bytes
    if len(password.encode("utf-8")) > MAX_PASSWORD_BYTES:
        return False, f"Password must be at most {MAX_PASSWORD_BYTES} characters long."
    if not re.search(r"[A-Z]", password):
        return False, "Password must contain at least one uppercase letter (A-Z)."
    if not re.search(r"[a-z]", password):
        return False, "Password must contain at least one lowercase letter (a-z)."
    if not re.search(r"[0-9]", password):
        return False, "Password must contain at least one number (0-9)."
    if not re.search(r"[!@#$%^&*(),.?\":{}|<>\-_=+\[\]\\/~`';]", password):
        return False, "Password must contain at least one special character (!@#$%^&* etc.)."
    return True, ""


def hash_password(password: str) -> str:
    """Hash a password using bcrypt."""
    return pwd_context.hash(password)


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verify a plain password against a hashed one."""
    return pwd_context.verify(plain_password, hashed_password)


def create_access_token(data: dict, expires_delta: Optional[timedelta] = None) -> str:
    """Create a JWT access token."""
    to_encode = data.copy()
    now = datetime.now(timezone.utc)
    expire = now + (expires_delta or timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES))
    to_encode.update({"exp": expire, "iat": int(now.timestamp())})
    return jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)


def is_token_revoked(payload: dict, user_doc: dict) -> bool:
    """
    A token is revoked if it was issued before the user's last password change.
    Tokens without an "iat" claim (issued before this check existed) are revoked
    only for users who have changed their password since.
    """
    changed_at = user_doc.get("password_changed_at")
    if not changed_at:
        return False
    try:
        changed_ts = int(datetime.fromisoformat(changed_at).timestamp())
    except (ValueError, TypeError):
        return False
    issued_at = payload.get("iat") or 0
    return int(issued_at) < changed_ts


async def get_current_user(credentials: HTTPAuthorizationCredentials = Depends(security)):
    """
    Dependency: Extract and validate JWT token, query MongoDB directly.
    """
    if credentials is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Not authenticated",
            headers={"WWW-Authenticate": "Bearer"},
        )

    token = credentials.credentials
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        user_id: str | None = payload.get("sub")
        if user_id is None:
            raise HTTPException(status_code=401, detail="Invalid token")
    except JWTError:
        raise HTTPException(status_code=401, detail="Invalid or expired token")

    db = get_db()
    try:
        # Search by ObjectId or string ID
        query = {"$or": [{"_id": ObjectId(user_id)}]} if ObjectId.is_valid(user_id) else {"_id": user_id}
    except Exception:
        query = {"_id": user_id}

    user_doc = await db.users.find_one(query)
    if not user_doc:
        raise HTTPException(status_code=401, detail="User not found")
    if is_token_revoked(payload, user_doc):
        raise HTTPException(status_code=401, detail="Session expired after password change. Please log in again.")

    return {
        "id": str(user_doc["_id"]),
        "name": user_doc["name"],
        "email": user_doc["email"],
        "created_at": user_doc["created_at"],
    }


async def get_optional_current_user(credentials: Optional[HTTPAuthorizationCredentials] = Depends(security)) -> Optional[dict]:
    """
    Dependency: Optional user extractor. Returns user dict from MongoDB if token is valid, else None.
    """
    if credentials is None:
        return None
    try:
        token = credentials.credentials
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        user_id = payload.get("sub")
        if not user_id:
            return None

        db = get_db()
        try:
            query = {"$or": [{"_id": ObjectId(user_id)}]} if ObjectId.is_valid(user_id) else {"_id": user_id}
        except Exception:
            query = {"_id": user_id}

        user_doc = await db.users.find_one(query)
        if user_doc and not is_token_revoked(payload, user_doc):
            return {
                "id": str(user_doc["_id"]),
                "name": user_doc["name"],
                "email": user_doc["email"],
                "created_at": user_doc["created_at"],
            }
        return None
    except Exception:
        return None



