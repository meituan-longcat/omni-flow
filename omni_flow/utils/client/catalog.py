"""Stateless URL and response adapters for OpenAI model discovery."""

from urllib.parse import urlsplit, urlunsplit


def models_url(endpoint: str) -> str:
    """Preserve a reverse-proxy prefix when deriving the model-list endpoint."""
    parsed = urlsplit(endpoint)
    path = parsed.path.rstrip("/")
    if "/v1/" in path:
        prefix = path.rsplit("/v1/", 1)[0]
    elif path.endswith("/v1"):
        prefix = path[:-3]
    else:
        prefix = path
    return urlunsplit((parsed.scheme, parsed.netloc, prefix + "/v1/models", "", ""))


def first_model_id(payload: object) -> str:
    """Reject absent/malformed declarations instead of inventing a model ID."""
    rows = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(rows, list) or not rows:
        raise ValueError("model catalog has no declared models")
    for row in rows:
        model_id = row.get("id") if isinstance(row, dict) else None
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("model catalog contains an invalid model ID")
    return rows[0]["id"]
