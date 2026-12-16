"""SQLite-backed accounts and revocable cookie sessions for CivicAssist."""

from __future__ import annotations

import base64
import hashlib
import hmac
import re
import secrets
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterator

PASSWORD_ITERATIONS = 600_000
SESSION_TTL_SECONDS = 8 * 60 * 60
LOGIN_WINDOW_SECONDS = 15 * 60
MAX_LOGIN_ATTEMPTS = 10
_EMAIL_RE = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$")


class AuthError(ValueError):
    """Expected account or credential error safe to return to a client."""


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(microsecond=0)


def _iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat()


def _digest_token(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _normalize_email(email: str) -> str:
    normalized = (email or "").strip().casefold()
    if len(normalized) > 254 or not _EMAIL_RE.fullmatch(normalized):
        raise AuthError("Enter a valid email address.")
    return normalized


def _hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    derived = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt, PASSWORD_ITERATIONS, dklen=32
    )
    encode = lambda value: base64.urlsafe_b64encode(value).decode("ascii").rstrip("=")
    return f"pbkdf2_sha256${PASSWORD_ITERATIONS}${encode(salt)}${encode(derived)}"


def _verify_password(password: str, stored: str) -> bool:
    try:
        algorithm, rounds_text, salt_text, digest_text = stored.split("$", 3)
        rounds = int(rounds_text)
        if algorithm != "pbkdf2_sha256" or not 100_000 <= rounds <= 2_000_000:
            return False
        decode = lambda value: base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))
        actual = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), decode(salt_text), rounds, dklen=32
        )
        return hmac.compare_digest(actual, decode(digest_text))
    except (ValueError, TypeError):
        return False


class AuthStore:
    """Account, password-hash, login-throttle, and session storage."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=15)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON")
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """CREATE TABLE IF NOT EXISTS users (
                    id TEXT PRIMARY KEY,
                    email TEXT NOT NULL UNIQUE COLLATE NOCASE,
                    full_name TEXT NOT NULL,
                    contact TEXT NOT NULL DEFAULT '',
                    password_hash TEXT NOT NULL,
                    role TEXT NOT NULL CHECK(role IN ('user', 'admin')),
                    is_active INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )"""
            )
            conn.execute(
                """CREATE TABLE IF NOT EXISTS user_sessions (
                    token_hash TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    csrf_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL
                )"""
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_user_sessions_user ON user_sessions(user_id)"
            )
            conn.execute(
                """CREATE TABLE IF NOT EXISTS auth_login_attempts (
                    identity_hash TEXT PRIMARY KEY,
                    attempts INTEGER NOT NULL,
                    window_started_at TEXT NOT NULL
                )"""
            )

    @staticmethod
    def _safe_user(row: sqlite3.Row) -> dict[str, str]:
        return {
            "id": row["id"],
            "email": row["email"],
            "full_name": row["full_name"],
            "contact": row["contact"],
            "role": row["role"],
        }

    def _create_user(
        self,
        *,
        full_name: str,
        email: str,
        contact: str,
        password: str,
        role: str,
    ) -> dict[str, str]:
        name = " ".join((full_name or "").split())
        if len(name) < 2 or len(name) > 100:
            raise AuthError("Enter a name between 2 and 100 characters.")
        normalized_email = _normalize_email(email)
        if len(password) < 12 or len(password) > 128:
            raise AuthError("Password must be between 12 and 128 characters.")
        clean_contact = (contact or "").strip()
        if len(clean_contact) > 120:
            raise AuthError("Contact details must be 120 characters or fewer.")
        now = _iso(_now())
        user_id = str(uuid.uuid4())
        password_hash = _hash_password(password)
        try:
            with self._connect() as conn:
                conn.execute(
                    """INSERT INTO users
                       (id,email,full_name,contact,password_hash,role,created_at,updated_at)
                       VALUES (?,?,?,?,?,?,?,?)""",
                    (user_id, normalized_email, name, clean_contact, password_hash, role, now, now),
                )
                row = conn.execute("SELECT * FROM users WHERE id=?", (user_id,)).fetchone()
        except sqlite3.IntegrityError as exc:
            raise AuthError("An account with that email address already exists.") from exc
        return self._safe_user(row)

    def register_citizen(
        self, *, full_name: str, email: str, contact: str, password: str
    ) -> dict[str, str]:
        """Create a citizen account. Public registration can never choose the admin role."""
        return self._create_user(
            full_name=full_name, email=email, contact=contact, password=password, role="user"
        )

    def create_admin(
        self, *, full_name: str, email: str, contact: str, password: str
    ) -> dict[str, str]:
        """Create an administrator for the trusted local provisioning command."""
        return self._create_user(
            full_name=full_name, email=email, contact=contact, password=password, role="admin"
        )

    @staticmethod
    def _login_identity(email: str, client_ip: str) -> str:
        normalized = (email or "").strip().casefold()
        return _digest_token(f"{normalized}\n{client_ip or 'unknown'}")

    def login_is_limited(self, email: str, client_ip: str) -> bool:
        identity = self._login_identity(email, client_ip)
        with self._connect() as conn:
            row = conn.execute(
                "SELECT attempts,window_started_at FROM auth_login_attempts WHERE identity_hash=?",
                (identity,),
            ).fetchone()
        if not row:
            return False
        started = datetime.fromisoformat(row["window_started_at"])
        if (_now() - started).total_seconds() >= LOGIN_WINDOW_SECONDS:
            with self._connect() as conn:
                conn.execute("DELETE FROM auth_login_attempts WHERE identity_hash=?", (identity,))
            return False
        return int(row["attempts"]) >= MAX_LOGIN_ATTEMPTS

    def record_login_failure(self, email: str, client_ip: str) -> None:
        identity = self._login_identity(email, client_ip)
        now = _now()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT attempts,window_started_at FROM auth_login_attempts WHERE identity_hash=?",
                (identity,),
            ).fetchone()
            if row and (now - datetime.fromisoformat(row["window_started_at"])).total_seconds() < LOGIN_WINDOW_SECONDS:
                conn.execute(
                    "UPDATE auth_login_attempts SET attempts=attempts+1 WHERE identity_hash=?",
                    (identity,),
                )
            else:
                conn.execute(
                    """INSERT INTO auth_login_attempts(identity_hash,attempts,window_started_at)
                       VALUES(?,1,?) ON CONFLICT(identity_hash) DO UPDATE SET
                       attempts=1,window_started_at=excluded.window_started_at""",
                    (identity, _iso(now)),
                )

    def clear_login_failures(self, email: str, client_ip: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM auth_login_attempts WHERE identity_hash=?",
                (self._login_identity(email, client_ip),),
            )

    def authenticate(self, email: str, password: str) -> dict[str, str] | None:
        normalized = (email or "").strip().casefold()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM users WHERE email=? AND is_active=1", (normalized,)
            ).fetchone()
        stored = row["password_hash"] if row else (
            "pbkdf2_sha256$600000$MDEyMzQ1Njc4OWFiY2RlZg$"
            "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        )
        valid = _verify_password(password, stored)
        return self._safe_user(row) if row and valid else None

    def create_session(self, user_id: str) -> tuple[str, str]:
        token = secrets.token_urlsafe(32)
        csrf_token = secrets.token_urlsafe(32)
        now = _now()
        with self._connect() as conn:
            conn.execute("DELETE FROM user_sessions WHERE expires_at<=?", (_iso(now),))
            conn.execute(
                """INSERT INTO user_sessions(token_hash,user_id,csrf_hash,created_at,expires_at)
                   VALUES(?,?,?,?,?)""",
                (_digest_token(token), user_id, _digest_token(csrf_token), _iso(now),
                 _iso(now + timedelta(seconds=SESSION_TTL_SECONDS))),
            )
        return token, csrf_token

    def get_session_user(self, token: str | None) -> dict[str, str] | None:
        if not token:
            return None
        with self._connect() as conn:
            row = conn.execute(
                """SELECT u.* FROM user_sessions s JOIN users u ON u.id=s.user_id
                   WHERE s.token_hash=? AND s.expires_at>? AND u.is_active=1""",
                (_digest_token(token), _iso(_now())),
            ).fetchone()
        return self._safe_user(row) if row else None

    def validate_csrf(self, session_token: str, cookie_token: str, header_token: str) -> bool:
        if not cookie_token or not header_token or not hmac.compare_digest(cookie_token, header_token):
            return False
        with self._connect() as conn:
            row = conn.execute(
                "SELECT csrf_hash FROM user_sessions WHERE token_hash=? AND expires_at>?",
                (_digest_token(session_token), _iso(_now())),
            ).fetchone()
        return bool(row and hmac.compare_digest(row["csrf_hash"], _digest_token(cookie_token)))

    def revoke_session(self, token: str | None) -> None:
        if not token:
            return
        with self._connect() as conn:
            conn.execute("DELETE FROM user_sessions WHERE token_hash=?", (_digest_token(token),))
