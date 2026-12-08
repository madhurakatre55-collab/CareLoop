"""Encrypted, session-scoped local state storage with atomic writes and TTL expiry."""

from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any

from cryptography.fernet import Fernet, InvalidToken

_EPHEMERAL_SERVER_KEYS: dict[str, bytes] = {}


def get_or_create_session_fernet_key(session_id: str) -> bytes:
    """Resolve an out-of-session Fernet key stored strictly on server memory, never in st.session_state."""
    sid = "".join(c for c in session_id if c.isalnum() or c in {"-", "_"})[:64] or "default"
    raw = os.getenv("CARELOOP_STATE_KEY", "").strip()
    if raw:
        key_bytes = raw.encode("utf-8")
        Fernet(key_bytes)
        return key_bytes
    if sid not in _EPHEMERAL_SERVER_KEYS:
        _EPHEMERAL_SERVER_KEYS[sid] = Fernet.generate_key()
    return _EPHEMERAL_SERVER_KEYS[sid]


def revoke_session_fernet_key(session_id: str) -> None:
    """Erase server-side ephemeral encryption key when session expires or clears."""
    sid = "".join(c for c in session_id if c.isalnum() or c in {"-", "_"})[:64] or "default"
    _EPHEMERAL_SERVER_KEYS.pop(sid, None)


def resolve_state_dir() -> Path:
    """Resolve an out-of-repo directory for encrypted runtime state."""
    override = os.getenv("CARELOOP_STATE_DIR", "").strip()
    if override:
        return Path(override)
    return Path(tempfile.gettempdir()) / "careloop_runtime_state"


def resolve_fernet_key() -> bytes:
    """Load configured Fernet key from environment or generate an ephemeral per-process key."""
    raw = os.getenv("CARELOOP_STATE_KEY", "").strip()
    if raw:
        key_bytes = raw.encode("utf-8")
        # Validate Fernet key structure
        Fernet(key_bytes)
        return key_bytes
    return Fernet.generate_key()


def _state_file_path(session_id: str, state_dir: Path | None = None) -> Path:
    safe_sid = "".join(c for c in session_id if c.isalnum() or c in {"-", "_"})[:64] or "default"
    base = state_dir or resolve_state_dir()
    return base / f"session_{safe_sid}.enc"


def save_encrypted_session_state(
    session_id: str,
    patients: list[dict[str, Any]],
    fernet_key: bytes,
    state_dir: Path | None = None,
) -> Path:
    """Encrypt and atomically write session patient state outside the source tree."""
    target = _state_file_path(session_id, state_dir)
    target.parent.mkdir(parents=True, exist_ok=True)
    envelope = {
        "saved_at": time.time(),
        "patients": patients,
    }
    plaintext = json.dumps(envelope, ensure_ascii=False).encode("utf-8")
    ciphertext = Fernet(fernet_key).encrypt(plaintext)

    fd, tmp_path = tempfile.mkstemp(dir=str(target.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(ciphertext)
        os.replace(tmp_path, target)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise
    return target


def load_encrypted_session_state(
    session_id: str,
    fernet_key: bytes,
    state_dir: Path | None = None,
    ttl_seconds: int = 3600,
) -> list[dict[str, Any]] | None:
    """Decrypt session state if present and within TTL; remove expired or invalid files."""
    target = _state_file_path(session_id, state_dir)
    if not target.is_file():
        return None
    try:
        ciphertext = target.read_bytes()
        plaintext = Fernet(fernet_key).decrypt(ciphertext, ttl=ttl_seconds)
        envelope = json.loads(plaintext.decode("utf-8"))
        saved_at = float(envelope.get("saved_at", 0))
        if time.time() - saved_at > ttl_seconds:
            delete_encrypted_session_state(session_id, state_dir)
            return None
        patients = envelope.get("patients")
        return patients if isinstance(patients, list) else None
    except (InvalidToken, ValueError, OSError):
        return None


def delete_encrypted_session_state(session_id: str, state_dir: Path | None = None) -> None:
    """Securely remove session state file and server key if present."""
    revoke_session_fernet_key(session_id)
    target = _state_file_path(session_id, state_dir)
    if target.is_file():
        try:
            target.unlink()
        except OSError:
            pass
