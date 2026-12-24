"""Shared SSRF allowlist, origin/path validation, and optional auth guards for WebUI."""
from __future__ import annotations

import hmac
import ipaddress
import os
import socket
from collections.abc import Mapping, Sequence
from typing import Optional, Tuple
from urllib.parse import unquote, urlparse

from omni_flow.deploy.webui.defaults import AUTH_TOKEN_HEADER

_METADATA_BLOCKED_HOSTS = frozenset(
    {
        "metadata.google.internal",
        "metadata.goog",
        "metadata.azure.internal",
    }
)
_METADATA_BLOCKED_NETWORKS = (
    ipaddress.ip_network("169.254.0.0/16"),
    ipaddress.ip_network("fe80::/10"),
    ipaddress.ip_network("fd00:ec2::254/128"),
)
_FORBIDDEN_HOST_CHARS = frozenset("/\\@#?")


def parse_bool_env(name: str, *, default: bool) -> bool:
    raw = (os.environ.get(name) or "").strip().lower()
    if not raw:
        return default
    if raw in {"1", "true", "yes", "on", "y"}:
        return True
    if raw in {"0", "false", "no", "off", "n"}:
        return False
    return default


def parse_allowlist(raw: Optional[str], *, default: Sequence[str] = ()) -> list[str]:
    source = raw if (raw is not None and raw.strip()) else ",".join(default)
    return [item.strip().lower() for item in source.split(",") if item.strip()]


def _parse_ip(host: str) -> Optional[ipaddress.IPv4Address | ipaddress.IPv6Address]:
    try:
        parsed = ipaddress.ip_address(host)
    except ValueError:
        return None
    if isinstance(parsed, ipaddress.IPv6Address) and parsed.ipv4_mapped is not None:
        return parsed.ipv4_mapped
    return parsed


def canonicalize_host(host: str) -> str:
    cleaned = str(host or "").strip().lower()
    if not cleaned:
        raise ValueError("Host is required")
    if cleaned.startswith("[") and cleaned.endswith("]"):
        cleaned = cleaned[1:-1]
    if any(ord(ch) <= 32 or ch in _FORBIDDEN_HOST_CHARS for ch in cleaned):
        raise ValueError("Host contains invalid characters")
    if cleaned.endswith("."):
        if cleaned.endswith(".."):
            raise ValueError("Host is invalid")
        cleaned = cleaned[:-1]
    if not cleaned or ".." in cleaned:
        raise ValueError("Host is invalid")
    parsed_ip = _parse_ip(cleaned)
    if parsed_ip is not None:
        return str(parsed_ip)
    if ":" in cleaned:
        raise ValueError("Host contains invalid colon outside IPv6 literal")
    try:
        socket.inet_aton(cleaned)
    except OSError:
        pass
    else:
        raise ValueError("Non-canonical IPv4 host encodings are not allowed")
    return cleaned


def is_metadata_or_link_local(host: str) -> bool:
    if host in _METADATA_BLOCKED_HOSTS:
        return True
    parsed_ip = _parse_ip(host)
    if parsed_ip is None:
        return False
    return any(parsed_ip in network for network in _METADATA_BLOCKED_NETWORKS)


def _format_origin(scheme: str, canonical_host: str, explicit_port: Optional[int]) -> str:
    host_text = f"[{canonical_host}]" if ":" in canonical_host else canonical_host
    if explicit_port is not None:
        return f"{scheme}://{host_text}:{explicit_port}"
    return f"{scheme}://{host_text}"


def _parse_http_target(target: str) -> Tuple[str, str, Optional[int], int, str]:
    parsed = urlparse(str(target or "").strip())
    if parsed.scheme not in {"http", "https"}:
        raise ValueError("URL must use http or https")
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise ValueError("URL must not contain embedded credentials")
    try:
        explicit_port = parsed.port
    except ValueError as exc:
        raise ValueError("URL has an invalid port") from exc
    if explicit_port is not None and not (1 <= explicit_port <= 65535):
        raise ValueError("URL port is out of range")
    canonical_host = canonicalize_host(parsed.hostname or "")
    effective_port = explicit_port if explicit_port is not None else (443 if parsed.scheme == "https" else 80)
    return parsed.scheme, canonical_host, explicit_port, effective_port, parsed.path


def validate_origin_url(value: str, *, allow_port_shorthand: bool = False) -> str:
    raw = str(value or "").strip().rstrip("/")
    if not raw:
        raise ValueError("Entry URL is required")
    if allow_port_shorthand:
        if raw.isdigit():
            port_number = int(raw)
            if not (1 <= port_number <= 65535):
                raise ValueError("Entry port must be between 1 and 65535")
            raw = f"http://127.0.0.1:{port_number}"
        elif raw.startswith(":") and raw[1:].isdigit():
            port_number = int(raw[1:])
            if not (1 <= port_number <= 65535):
                raise ValueError("Entry port must be between 1 and 65535")
            raw = f"http://127.0.0.1:{port_number}"
        elif "://" not in raw:
            raw = f"http://{raw}"
    parsed = urlparse(raw)
    if parsed.query or parsed.fragment:
        raise ValueError("Entry URL must not contain credentials, query, or fragment")
    if parsed.path not in {"", "/"}:
        raise ValueError("Entry URL must be an origin without a path")
    scheme, canonical_host, explicit_port, _, _ = _parse_http_target(raw)
    return _format_origin(scheme, canonical_host, explicit_port)


def _parse_rule_host_port(entry: str) -> Tuple[str, Optional[int]]:
    text = entry.strip().lower()
    if not text:
        raise ValueError("Empty allowlist entry")
    if text.startswith("["):
        closing = text.find("]")
        if closing == -1:
            raise ValueError("Malformed bracketed IPv6 allowlist entry")
        host_part = text[1:closing]
        rest = text[closing + 1 :]
        if not rest:
            return canonicalize_host(host_part), None
        if not rest.startswith(":") or not rest[1:].isdigit():
            raise ValueError("Malformed IPv6 port allowlist entry")
        port_number = int(rest[1:])
        if not (1 <= port_number <= 65535):
            raise ValueError("Allowlist port out of range")
        return canonicalize_host(host_part), port_number
    if _parse_ip(text) is not None:
        return canonicalize_host(text), None
    if text.count(":") == 1:
        host_part, port_part = text.rsplit(":", 1)
        if port_part.isdigit():
            port_number = int(port_part)
            if not (1 <= port_number <= 65535):
                raise ValueError("Allowlist port out of range")
            return canonicalize_host(host_part), port_number
    return canonicalize_host(text), None


def _entry_matches_host(entry: str, canonical_host: str, effective_port: int) -> bool:
    rule = str(entry or "").strip().lower()
    if not rule:
        return False
    if rule == "*":
        return not is_metadata_or_link_local(canonical_host)
    if "/" in rule:
        if is_metadata_or_link_local(canonical_host):
            return False
        target_ip = _parse_ip(canonical_host)
        if target_ip is None:
            return False
        try:
            network = ipaddress.ip_network(rule, strict=False)
        except ValueError:
            return False
        return target_ip.version == network.version and target_ip in network
    if rule.startswith("*."):
        if is_metadata_or_link_local(canonical_host):
            return False
        suffix = rule[2:].rstrip(".")
        if not suffix or "*" in suffix:
            return False
        return canonical_host.endswith("." + suffix)
    try:
        rule_host, rule_port = _parse_rule_host_port(rule)
    except ValueError:
        return False
    if canonical_host != rule_host:
        return False
    if rule_port is not None and effective_port != rule_port:
        return False
    return True


def is_target_allowed(target: str, allowed_entries: Sequence[str]) -> bool:
    """Check whether an HTTP(S) target matches a startup-configured host allowlist."""
    try:
        _, canonical_host, _, effective_port, _ = _parse_http_target(target)
    except ValueError:
        return False
    return any(
        _entry_matches_host(entry, canonical_host, effective_port)
        for entry in allowed_entries
    )


def _decode_multi(raw: str, rounds: int = 3) -> str:
    value = raw.strip()
    for _ in range(rounds):
        decoded = unquote(value)
        if decoded == value:
            break
        value = decoded
    return value.strip()


def resolve_fixed_path_target(
    raw_url: Optional[str],
    *,
    entry_base: str,
    endpoint_path: str,
    accepted_paths: Sequence[str],
) -> str:
    """Resolve a proxy URL while constraining it strictly to an allowed fixed path."""
    target = _decode_multi(str(raw_url or ""))
    allowed_set = {(path.rstrip("/") or "/") for path in accepted_paths}
    normalized_endpoint = "/" + endpoint_path.lstrip("/")
    if not target:
        return f"{entry_base.rstrip('/')}{normalized_endpoint}"
    if target.startswith("//"):
        raise ValueError("Protocol-relative proxy URLs are not allowed")
    if target.startswith("/"):
        if "\\" in target or ".." in target.split("/"):
            raise ValueError("Proxy path traversal is not allowed")
        parsed = urlparse(f"http://placeholder{target}")
        if parsed.query or parsed.fragment:
            raise ValueError("Proxy URL must not contain query or fragment")
        normalized_path = parsed.path.rstrip("/") or "/"
        if normalized_path not in allowed_set:
            raise ValueError("Proxy path is not allowed")
        return f"{entry_base.rstrip('/')}{normalized_endpoint}"
    parsed = urlparse(target)
    if parsed.query or parsed.fragment:
        raise ValueError("Proxy URL must not contain query or fragment")
    if "\\" in parsed.path or ".." in parsed.path.split("/"):
        raise ValueError("Proxy path traversal is not allowed")
    scheme, canonical_host, explicit_port, _, path = _parse_http_target(target)
    normalized_path = path.rstrip("/") or "/"
    if normalized_path not in allowed_set:
        raise ValueError("Proxy path is not allowed")
    origin = _format_origin(scheme, canonical_host, explicit_port)
    return f"{origin}{normalized_endpoint}"


def _header_get(headers: Mapping[str, str], target_key: str) -> str:
    direct = headers.get(target_key)
    if direct is not None:
        return str(direct)
    lowered = target_key.lower()
    for key, value in headers.items():
        if str(key).lower() == lowered:
            return str(value)
    return ""


def extract_auth_token(
    headers: Mapping[str, str],
    query_params: Optional[Mapping[str, str]] = None,
    *,
    allow_query: bool = False,
) -> str:
    header_token = _header_get(headers, AUTH_TOKEN_HEADER).strip()
    if header_token:
        return header_token
    auth_header = _header_get(headers, "authorization").strip()
    if auth_header.lower().startswith("bearer "):
        return auth_header[7:].strip()
    if allow_query and query_params is not None:
        return str(query_params.get("token") or "").strip()
    return ""


def is_auth_valid(provided: str, expected: str) -> bool:
    if not expected:
        return True
    if not provided:
        return False
    return hmac.compare_digest(provided, expected)


def is_cross_site_request(headers: Mapping[str, str]) -> bool:
    return _header_get(headers, "sec-fetch-site").strip().lower() == "cross-site"
