"""JWT token authentication for the attendance system."""

import hashlib
import hmac
import logging
import os
import secrets
from datetime import datetime, timedelta, timezone
from typing import Optional

import jwt

from app.auth.roles import Role
from app.utils.db import get_connection
from app import config

logger = logging.getLogger(__name__)

# Secret key for JWT signing — in production, load from environment variable
JWT_SECRET = os.environ.get("JWT_SECRET", secrets.token_hex(32))
JWT_ALGORITHM = "HS256"
JWT_EXPIRY_HOURS = 8


def _hash_password(password: str, salt: str) -> str:
    """Hash a password with salt using SHA-256."""
    return hashlib.sha256(f"{salt}{password}".encode()).hexdigest()


def create_user(
    db_path: str,
    username: str,
    password: str,
    role: Role,
    display_name: str = "",
) -> bool:
    """Create a new system user.

    Args:
        db_path: Database path.
        username: Unique username.
        password: Plain-text password (will be hashed).
        role: User role (admin, faculty, student).
        display_name: Human-readable name.

    Returns:
        True if created successfully.
    """
    salt = secrets.token_hex(16)
    password_hash = _hash_password(password, salt)

    with get_connection(db_path) as conn:
        try:
            conn.execute(
                """
                INSERT INTO users (username, password_hash, salt, role, display_name)
                VALUES (?, ?, ?, ?, ?)
                """,
                (username, password_hash, salt, role.value, display_name),
            )
            logger.info("User created: %s (%s)", username, role.value)
            return True
        except Exception as e:
            logger.error("Failed to create user %s: %s", username, e)
            return False


def authenticate(db_path: str, username: str, password: str) -> Optional[dict]:
    """Authenticate a user and return a JWT token.

    Args:
        db_path: Database path.
        username: Username.
        password: Plain-text password.

    Returns:
        Dict with 'token', 'username', 'role', 'display_name' on success,
        None on failure.
    """
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT username, password_hash, salt, role, display_name FROM users WHERE username = ?",
            (username,),
        ).fetchone()

    if row is None:
        return None

    db_username, db_hash, salt, role, display_name = row
    provided_hash = _hash_password(password, salt)

    if not hmac.compare_digest(provided_hash, db_hash):
        return None

    # Generate JWT
    payload = {
        "sub": db_username,
        "role": role,
        "name": display_name,
        "iat": datetime.now(timezone.utc),
        "exp": datetime.now(timezone.utc) + timedelta(hours=JWT_EXPIRY_HOURS),
    }
    token = jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)

    logger.info("User authenticated: %s (%s)", username, role)
    return {
        "token": token,
        "username": db_username,
        "role": role,
        "display_name": display_name,
    }


def verify_token(token: str) -> Optional[dict]:
    """Verify and decode a JWT token.

    Args:
        token: JWT token string.

    Returns:
        Decoded payload dict with 'sub', 'role', 'name',
        or None if invalid/expired.
    """
    try:
        payload = jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])
        return {
            "username": payload["sub"],
            "role": payload["role"],
            "display_name": payload.get("name", ""),
        }
    except jwt.ExpiredSignatureError:
        logger.warning("JWT token expired")
        return None
    except jwt.InvalidTokenError:
        logger.warning("Invalid JWT token")
        return None


def change_password(
    db_path: str, username: str, old_password: str, new_password: str
) -> bool:
    """Change a user's password.

    Returns:
        True if password changed successfully.
    """
    # Verify old password first
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT password_hash, salt FROM users WHERE username = ?",
            (username,),
        ).fetchone()

    if row is None:
        return False

    db_hash, salt = row
    if not hmac.compare_digest(_hash_password(old_password, salt), db_hash):
        return False

    new_salt = secrets.token_hex(16)
    new_hash = _hash_password(new_password, new_salt)

    with get_connection(db_path) as conn:
        conn.execute(
            "UPDATE users SET password_hash = ?, salt = ? WHERE username = ?",
            (new_hash, new_salt, username),
        )

    logger.info("Password changed for user: %s", username)
    return True
