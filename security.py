"""Security helpers shared by app.py and main.py (no new dependencies)."""

from __future__ import annotations

import hmac
import os
import re
import threading
import time

from werkzeug.security import check_password_hash, generate_password_hash

# ----------------------------------------------------------------------
# Passwords (lazy migration from legacy plaintext)
# ----------------------------------------------------------------------

_HASH_METHODS = ("scrypt", "pbkdf2")


def is_password_hash(value) -> bool:
    if not isinstance(value, str) or value.count("$") != 2:
        return False
    method = value.split("$", 1)[0].split(":", 1)[0]
    return method in _HASH_METHODS


def hash_password(password: str) -> str:
    return generate_password_hash(password)


_DUMMY_HASH = None


def verify_password(stored, supplied):
    """Return (matches, needs_rehash).

    Werkzeug hashes are checked normally.  A legacy plaintext value is compared
    once in constant time; the caller must then replace it with a hash.
    """
    global _DUMMY_HASH
    if stored is None or supplied is None:
        if _DUMMY_HASH is None:
            _DUMMY_HASH = generate_password_hash("timing-equaliser")
        check_password_hash(_DUMMY_HASH, str(supplied or ""))
        return False, False
    if is_password_hash(stored):
        try:
            return check_password_hash(stored, supplied), False
        except (ValueError, TypeError):
            return False, False
    matches = hmac.compare_digest(
        str(stored).encode("utf-8"), str(supplied).encode("utf-8")
    )
    return matches, matches


def secrets_equal(expected, supplied) -> bool:
    """Constant-time comparison that never raises on non-ASCII input."""
    if not expected or supplied is None:
        return False
    return hmac.compare_digest(
        str(expected).encode("utf-8"), str(supplied).encode("utf-8")
    )


# ----------------------------------------------------------------------
# Usernames
# ----------------------------------------------------------------------

USERNAME_PATTERN = re.compile(r"^[a-z0-9_.-]{3,32}$")
RESERVED_USERNAMES = frozenset({
    "__hospital__", "admin", "administrator", "root", "system", "hospital",
    "support", "staff", "clinician", "doctor", "api", "null", "none",
    "undefined", "anonymous", "patient", "patients", "con", "prn", "aux", "nul",
})


def username_problem(username) -> str | None:
    value = str(username or "")
    if not USERNAME_PATTERN.match(value):
        return (
            "Username must be 3-32 characters using lowercase letters, digits, "
            "dot, underscore or hyphen."
        )
    if not value[0].isalnum() or ".." in value:
        return "Username must start with a letter or digit and cannot contain '..'."
    if value in RESERVED_USERNAMES or value.startswith("__"):
        return "That username is reserved. Choose another."
    return None


# ----------------------------------------------------------------------
# Login rate limiting (in-memory, per process)
# ----------------------------------------------------------------------

class LoginRateLimiter:
    """Locks a (ip, username) pair after repeated failures.

    Also caps total failures per IP so one client cannot spray many usernames.
    In-memory by design: it resets when the process restarts and is per worker.
    """

    def __init__(self, max_attempts=None, window_seconds=None, lockout_seconds=None,
                 max_ip_failures=None, clock=time.monotonic):
        self.max_attempts = max_attempts or _env_int("LOGIN_MAX_ATTEMPTS", 5)
        self.window = window_seconds or _env_int("LOGIN_WINDOW_SECONDS", 900)
        self.lockout = lockout_seconds or _env_int("LOGIN_LOCKOUT_SECONDS", 900)
        self.max_ip_failures = max_ip_failures or _env_int("LOGIN_MAX_IP_FAILURES", 50)
        self._clock = clock
        self._lock = threading.Lock()
        self._failures = {}
        self._locked_until = {}

    def _prune(self, key, now):
        attempts = [stamp for stamp in self._failures.get(key, []) if now - stamp < self.window]
        if attempts:
            self._failures[key] = attempts
        else:
            self._failures.pop(key, None)
        return attempts

    def retry_after(self, ip, username) -> int:
        """Seconds until a new attempt is allowed (0 = allowed)."""
        now = self._clock()
        with self._lock:
            waits = []
            for key in (("user", ip, _norm(username)), ("ip", ip)):
                until = self._locked_until.get(key)
                if until and until > now:
                    waits.append(until - now)
                elif until:
                    self._locked_until.pop(key, None)
            return int(max(waits) + 0.999) if waits else 0

    def record_failure(self, ip, username) -> bool:
        """Record a failure; returns True when this failure triggers a lockout."""
        now = self._clock()
        locked = False
        with self._lock:
            for key, limit in (
                (("user", ip, _norm(username)), self.max_attempts),
                (("ip", ip), self.max_ip_failures),
            ):
                attempts = self._prune(key, now)
                attempts.append(now)
                self._failures[key] = attempts
                if len(attempts) >= limit:
                    self._locked_until[key] = now + self.lockout
                    self._failures.pop(key, None)
                    locked = True
        return locked

    def record_success(self, ip, username):
        with self._lock:
            key = ("user", ip, _norm(username))
            self._failures.pop(key, None)
            self._locked_until.pop(key, None)

    def reset(self):
        with self._lock:
            self._failures.clear()
            self._locked_until.clear()


def _norm(username):
    return str(username or "").strip().lower()


def _env_int(name, default):
    try:
        return max(1, int(os.getenv(name, str(default))))
    except ValueError:
        return default


# ----------------------------------------------------------------------
# HTTP security headers
# ----------------------------------------------------------------------

# Templates use inline <script>/<style> and inline event handlers, so
# 'unsafe-inline' is required until they are moved to static files.
CONTENT_SECURITY_POLICY = "; ".join([
    "default-src 'self'",
    "script-src 'self' 'unsafe-inline'",
    "style-src 'self' 'unsafe-inline'",
    "img-src 'self' data: blob:",
    "font-src 'self' data:",
    "connect-src 'self'",
    "object-src 'none'",
    "base-uri 'self'",
    "form-action 'self'",
    "frame-ancestors 'none'",
])

SECURITY_HEADERS = {
    "X-Frame-Options": "DENY",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "strict-origin-when-cross-origin",
}


def env_flag(name, default=False) -> bool:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}
