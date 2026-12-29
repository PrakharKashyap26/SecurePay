"""Offline QR and payment-payload parsing. No URL is fetched or opened."""
from __future__ import annotations

from decimal import Decimal, InvalidOperation
import ipaddress
import io
import re
from typing import Any, Mapping
from urllib.parse import parse_qsl, urlsplit

from PIL import Image, UnidentifiedImageError

MAX_IMAGE_BYTES = 4 * 1024 * 1024
MAX_IMAGE_DIMENSION = 4096
ALLOWED_FORMATS = {"PNG", "JPEG", "WEBP"}
SUSPICIOUS_TLDS = {"zip", "mov", "top", "xyz", "click", "link", "work", "country", "gq", "tk"}
SUSPICIOUS_TOKENS = {"verify", "secure", "wallet", "login", "update", "claim", "bonus", "urgent", "support"}


def _norm(value: Any) -> str:
    return "" if value is None else str(value).strip().casefold()


def _same_amount(left: Any, right: Any) -> bool:
    try:
        return Decimal(str(left)).normalize() == Decimal(str(right)).normalize()
    except (InvalidOperation, ValueError):
        return _norm(left) == _norm(right)


def _url_details(value: str) -> dict[str, Any]:
    result: dict[str, Any] = {
        "url": value, "scheme": "", "host": "", "host_ascii": "", "is_ip_host": False,
        "is_punycode": False, "tld": "", "suspicious_tld": False, "suspicious_tokens": [],
        "duplicate_params": [], "malformed_params": [], "query_params": {},
    }
    try:
        parsed = urlsplit(value)
        host = parsed.hostname or ""
        result["scheme"] = parsed.scheme.casefold()
        result["host"] = host
        try:
            host_ascii = host.encode("idna").decode("ascii").casefold()
        except UnicodeError:
            host_ascii = ""
        result["host_ascii"] = host_ascii
        result["is_punycode"] = "xn--" in host_ascii
        try:
            ipaddress.ip_address(host.strip("[]"))
            result["is_ip_host"] = True
        except ValueError:
            pass
        labels = host_ascii.rstrip(".").split(".") if host_ascii else []
        tld = labels[-1] if len(labels) > 1 else ""
        result["tld"] = tld
        result["suspicious_tld"] = tld in SUSPICIOUS_TLDS
        lowered = value.casefold()
        result["suspicious_tokens"] = sorted(token for token in SUSPICIOUS_TOKENS if token in lowered)

        pairs = []
        malformed = []
        for component in parsed.query.split("&") if parsed.query else []:
            if not component:
                continue
            if "=" not in component:
                malformed.append(component[:128])
            else:
                pairs.append(component)
        params = parse_qsl(parsed.query, keep_blank_values=True, strict_parsing=False)
        counts: dict[str, int] = {}
        values: dict[str, list[str]] = {}
        for key, val in params:
            k = key.casefold()
            counts[k] = counts.get(k, 0) + 1
            values.setdefault(k, []).append(val)
        result["duplicate_params"] = sorted(k for k, n in counts.items() if n > 1)
        result["malformed_params"] = malformed
        result["query_params"] = {k: vals[-1] for k, vals in values.items()}
        result["query_param_count"] = len(params)
    except (ValueError, UnicodeError):
        result["malformed_url"] = True
    return result


def parse_payment_payload(payload: str, confirmation: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Parse a URL/UPI payload and compare only fields the user confirmed."""
    text = str(payload or "").strip()
    if not text:
        return {"qrStatus": "UNREADABLE", "decoded": False, "payloadMismatch": False,
                "mismatchFlags": {}, "quishingReasons": ["No QR payload was decoded."], "payment": {}}

    details = _url_details(text)
    try:
        parsed = urlsplit(text)
    except ValueError:
        parsed = urlsplit("")
    is_upi = parsed.scheme.casefold() == "upi" and parsed.netloc.casefold() == "pay"
    params = details.get("query_params", {})
    payment = {
        "kind": "upi" if is_upi else "url",
        "payee": params.get("pn", "") if is_upi else "",
        "upi_id": params.get("pa", "") if is_upi else "",
        "amount": params.get("am", "") if is_upi else "",
        "currency": params.get("cu", "") if is_upi else "",
        "url": text if not is_upi else "",
    }
    expected = dict(confirmation or {})
    flags: dict[str, bool] = {}
    for key, decoded_key in (("payee", "payee"), ("upi_id", "upi_id"), ("amount", "amount"), ("url", "url")):
        if key not in expected or expected[key] is None:
            continue
        if key == "amount":
            mismatch = not _same_amount(expected[key], payment[decoded_key])
        else:
            mismatch = _norm(expected[key]) != _norm(payment[decoded_key])
        flags[key] = mismatch

    reasons = []
    if details.get("is_ip_host"):
        reasons.append("The URL uses a direct IP address instead of a domain name.")
    if details.get("is_punycode"):
        reasons.append("The domain uses punycode/IDN encoding; check for lookalike characters.")
    if details.get("suspicious_tld"):
        reasons.append("The URL uses a higher-risk top-level domain.")
    if details.get("suspicious_tokens"):
        reasons.append("The URL contains urgency or account-verification terms.")
    if details.get("duplicate_params"):
        reasons.append("The URL has duplicate query parameters.")
    if details.get("malformed_params"):
        reasons.append("The URL has malformed query parameters.")
    if any(flags.values()):
        reasons.append("The decoded payment details do not match the confirmation screen.")
    details.pop("query_params", None)
    return {"qrStatus": "MISMATCH" if any(flags.values()) else "DECODED_OK", "decoded": True,
            "payloadMismatch": any(flags.values()), "mismatchFlags": flags,
            "payment": payment, "urlDetails": details, "quishingReasons": reasons}


def _decode_locally(data: bytes) -> str | None:
    """Use an installed local decoder, if available; never perform network I/O."""
    try:
        import cv2  # type: ignore[import-not-found]
        import numpy as np
        image = Image.open(io.BytesIO(data)).convert("RGB")
        detector = cv2.QRCodeDetector()
        decoded, points, _ = detector.detectAndDecode(np.asarray(image))
        return decoded or None
    except ImportError:
        pass
    try:
        from pyzbar.pyzbar import decode  # type: ignore[import-not-found]
        from PIL import Image as PILImage
        found = decode(PILImage.open(io.BytesIO(data)))
        return found[0].data.decode("utf-8", errors="strict") if found else None
    except ImportError:
        return None
    except (UnicodeDecodeError, ValueError):
        return None


def parse_qr_image(data: bytes | bytearray | memoryview | None,
                   confirmation: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Validate image bytes, decode locally, then discard the in-memory buffer."""
    if data is None:
        return {"qrStatus": "NOT_PROVIDED", "decoded": False, "payloadMismatch": False,
                "mismatchFlags": {}, "quishingReasons": [], "payment": {}}
    raw = bytes(data)
    if not raw or len(raw) > MAX_IMAGE_BYTES:
        raw = b""
        return {"qrStatus": "INVALID_FILE", "decoded": False, "payloadMismatch": False,
                "mismatchFlags": {}, "quishingReasons": ["Image is empty or exceeds the 4 MiB limit."], "payment": {}}
    try:
        with Image.open(io.BytesIO(raw)) as image:
            image_format = (image.format or "").upper()
            width, height = image.size
            if image_format not in ALLOWED_FORMATS or width < 21 or height < 21 or max(width, height) > MAX_IMAGE_DIMENSION:
                raw = b""
                return {"qrStatus": "INVALID_FILE", "decoded": False, "payloadMismatch": False,
                        "mismatchFlags": {}, "quishingReasons": ["Unsupported image type or dimensions."], "payment": {}}
            image.verify()
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        raw = b""
        return {"qrStatus": "INVALID_FILE", "decoded": False, "payloadMismatch": False,
                "mismatchFlags": {}, "quishingReasons": ["Input is not a valid supported image."], "payment": {}}
    payload = _decode_locally(raw)
    raw = b""
    if not payload:
        return {"qrStatus": "UNREADABLE", "decoded": False, "payloadMismatch": False,
                "mismatchFlags": {}, "quishingReasons": ["No QR payload could be decoded locally."], "payment": {}}
    result = parse_payment_payload(payload, confirmation)
    result["decodedPayload"] = payload
    return result


def url_only_details(url: str) -> dict[str, Any]:
    """Public helper for URL model reasons; this function does not resolve hosts."""
    return _url_details(url)
