"""Input validation, output encoding, vital-sign range checks, and PII redaction."""

from __future__ import annotations

import html
import re

_BP_RE = re.compile(r"^(\d{2,3})/(\d{2,3})$")
_NUM_RE = re.compile(r"^\d+(?:\.\d{1,2})?$")
_MD_LINK_OR_IMG_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)|\[([^\]]+)\]\([^)]*\)")
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[^>]+>")

_PHONE_RE = re.compile(r"(?:\+?\d[\d\s\-]{8,14}\d)")
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_ID_DIGITS_RE = re.compile(r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}\b")
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_PAN_RE = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
_NON_DIGIT_RE = re.compile(r"\D")

_SECRET_RE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"),
    re.compile(r"AIza[0-9A-Za-z\-_]{16,}"),
    re.compile(r"GOCSPX-[0-9A-Za-z\-_]{12,}"),
    re.compile(r"\bBearer\s+[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE),
)
_SECRET_KV_RE = re.compile(
    r"(?i)\b(GEMINI_API_KEY|GOOGLE_API_KEY|api[_-]?key|client[_-]?secret|password|access[_-]?token)\b['\"]?\s*[:=]\s*['\"]?([^\s'\",;}{]+)['\"]?"
)


def scrub_secrets(text: str) -> str:
    """Redact API keys, OAuth secrets, Bearer tokens, PEM blocks, and secret assignments."""
    cleaned = str(text or "")
    for pattern in _SECRET_RE_PATTERNS:
        cleaned = pattern.sub("[REDACTED_SECRET]", cleaned)
    cleaned = _SECRET_KV_RE.sub(r"\1=[REDACTED_SECRET]", cleaned)
    return cleaned


def sanitize_plain_text(value: str, max_len: int = 300) -> str:
    """Normalize user text, remove Markdown links/URLs/HTML tags, and escape HTML entities."""
    text = " ".join((value or "").split())[:max_len]
    text = _MD_LINK_OR_IMG_RE.sub(lambda m: m.group(1) or "", text)
    text = _URL_RE.sub("[link removed]", text)
    text = _HTML_TAG_RE.sub("", text)
    return html.escape(text, quote=False)


def sanitize_markdown_text(value: str, max_len: int = 300) -> str:
    """Neutralize Markdown link/image injection and HTML tags in exported or rendered text."""
    text = " ".join((value or "").split())[:max_len]
    text = _MD_LINK_OR_IMG_RE.sub(lambda m: m.group(1) or "", text)
    text = _URL_RE.sub("[link removed]", text)
    text = _HTML_TAG_RE.sub("", text)
    for ch in ("[", "]", "`"):
        text = text.replace(ch, "")
    return text


def redact_pii(text: str) -> str:
    """Mask phone numbers, email addresses, and government IDs prior to cloud AI transmission."""
    masked = _EMAIL_RE.sub("[REDACTED_EMAIL]", text or "")
    masked = _ID_DIGITS_RE.sub("[REDACTED_ID]", masked)
    masked = _SSN_RE.sub("[REDACTED_ID]", masked)
    masked = _PAN_RE.sub("[REDACTED_ID]", masked)
    masked = _PHONE_RE.sub("[REDACTED_PHONE]", masked)
    return masked


def mask_sensitive_identifiers(text: str) -> str:
    """Mask phone numbers, emails, and government IDs for safe UI display and handoff exports."""
    val = scrub_secrets(text or "")
    val = _EMAIL_RE.sub(
        lambda m: f"{m.group(0)[0]}***@***.{m.group(0).rsplit('.', 1)[-1]}",
        val,
    )
    val = _ID_DIGITS_RE.sub(lambda m: f"****-****-{_NON_DIGIT_RE.sub('', m.group(0))[-4:]}", val)
    val = _SSN_RE.sub(lambda m: f"***-**-{m.group(0)[-4:]}", val)
    val = _PAN_RE.sub(lambda m: f"*****{m.group(0)[-4:]}", val)
    val = _PHONE_RE.sub(lambda m: f"***-**{_NON_DIGIT_RE.sub('', m.group(0))[-2:]}", val)
    return val


def mask_person_initials(name: str) -> str:
    """Convert a full person name into minimal initials (e.g. 'Ramesh Kulkarni' -> 'R. K.')."""
    parts = [p.strip() for p in (name or "").split() if p.strip()]
    if not parts:
        return "Session Patient"
    return " ".join(f"{p[0].upper()}." for p in parts[:3])


def mask_emergency_contact_display(name: str, relationship: str = "", channel: str = "") -> str:
    """Mask emergency contact name and communication channel for safe UI rendering."""
    masked_name = mask_person_initials(name)
    clean_rel = sanitize_plain_text(relationship, max_len=40)
    clean_chan = mask_sensitive_identifiers(sanitize_plain_text(channel, max_len=60)) if channel else "In-app circle"
    rel_part = f" ({clean_rel})" if clean_rel else ""
    return f"{masked_name}{rel_part} — {clean_chan}"


def validate_bp(bp_str: str) -> str:
    """Validate blood pressure as SYS/DIA within physiological bounds."""
    val = (bp_str or "").strip()
    if not val:
        return ""
    match = _BP_RE.match(val)
    if not match:
        raise ValueError("Blood pressure must use SYS/DIA format (for example, 124/78).")
    sys_v, dia_v = int(match.group(1)), int(match.group(2))
    if not (50 <= sys_v <= 280 and 30 <= dia_v <= 180 and sys_v > dia_v):
        raise ValueError("Blood pressure values are outside expected physiological limits (50-280 / 30-180).")
    return f"{sys_v}/{dia_v}"


def validate_sugar(sugar_str: str) -> str:
    """Validate blood glucose reading in mg/dL (20 - 900)."""
    val = (sugar_str or "").strip()
    if not val:
        return ""
    if not _NUM_RE.match(val):
        raise ValueError("Blood sugar must be a number in mg/dL (for example, 136).")
    num = float(val)
    if not (20.0 <= num <= 900.0):
        raise ValueError("Blood sugar reading must be between 20 and 900 mg/dL.")
    return val


def validate_temp(temp_str: str) -> str:
    """Validate body temperature in Fahrenheit (90.0 - 110.0)."""
    val = (temp_str or "").strip()
    if not val:
        return ""
    if not _NUM_RE.match(val):
        raise ValueError("Temperature must be a numeric value in °F (for example, 98.4).")
    num = float(val)
    if not (90.0 <= num <= 110.0):
        raise ValueError("Temperature must be between 90.0 and 110.0 °F.")
    return val


def validate_spo2(spo2_str: str) -> str:
    """Validate oxygen saturation percentage (50 - 100)."""
    val = (spo2_str or "").strip().rstrip("%").strip()
    if not val:
        return ""
    if not _NUM_RE.match(val):
        raise ValueError("SpO2 must be a percentage between 50 and 100.")
    num = float(val)
    if not (50.0 <= num <= 100.0):
        raise ValueError("SpO2 must be between 50% and 100%.")
    return f"{val}%"
