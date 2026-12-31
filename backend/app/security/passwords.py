"""Secure password hashing using bcrypt (no plaintext storage or custom crypto)."""

from __future__ import annotations

import bcrypt


def hash_password(plain_password: str, *, rounds: int = 12) -> str:
    """Hash a plaintext password using bcrypt with per-user salt."""
    if not isinstance(plain_password, str) or len(plain_password) < 8:
        raise ValueError("Password must be a string of at least 8 characters.")
    if rounds < 4 or rounds > 16:
        raise ValueError("bcrypt rounds must be between 4 and 16.")
    hashed = bcrypt.hashpw(plain_password.encode("utf-8"), bcrypt.gensalt(rounds=rounds))
    return hashed.decode("ascii")


def verify_password(plain_password: str, password_hash: str) -> bool:
    """Verify a plaintext password against a stored bcrypt hash (constant-time)."""
    if not isinstance(plain_password, str) or not isinstance(password_hash, str):
        return False
    try:
        return bcrypt.checkpw(
            plain_password.encode("utf-8"),
            password_hash.encode("ascii"),
        )
    except (ValueError, UnicodeEncodeError):
        return False

