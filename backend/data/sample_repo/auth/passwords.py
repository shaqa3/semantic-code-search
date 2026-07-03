"""Password hashing with a salted, stretched digest.

A deliberately small stand-in for bcrypt/argon2 so the sample repo stays
dependency-free — PBKDF2-HMAC-SHA256 from the standard library.
"""

import hashlib
import hmac
import os

_ITERATIONS = 120_000


def hash_password(password: str) -> str:
    """Hash a plaintext password with a random per-user salt.

    Returns a `salt$digest` string safe to store in the users table. Never store
    or log the plaintext.
    """
    salt = os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, _ITERATIONS)
    return f"{salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    """Constant-time check of a plaintext password against a stored hash."""
    try:
        salt_hex, digest_hex = stored.split("$")
    except ValueError:
        return False
    salt = bytes.fromhex(salt_hex)
    computed = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, _ITERATIONS)
    return hmac.compare_digest(computed.hex(), digest_hex)
