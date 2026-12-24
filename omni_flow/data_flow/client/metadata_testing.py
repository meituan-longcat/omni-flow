"""Offline CI evidence readers for the native metadata identity format.

These functions inspect saved records; they perform no MM IO or lifecycle work.
"""
import base64
import json


def _fragment(value):
    if not isinstance(value, str) or len(value) > 64 * 1024:
        raise ValueError('metadata identity length/type')
    raw = base64.b64decode(value + '=' * (-len(value) % 4), altchars=b'-_', validate=True)
    if base64.urlsafe_b64encode(raw).decode().rstrip('=') != value:
        raise ValueError('noncanonical metadata identity')
    return raw


def decode_identity(value):
    return json.loads(_fragment(value))


def resource_identity(key):
    """Return the exact namespace and three resource fields from a saved key."""
    if not key.startswith('dfv2:{'):
        raise ValueError('metadata key prefix')
    tag, suffix = key[len('dfv2:{'):].split('}', 1)
    kind, namespace, scope = tag.split(':')
    namespace = _fragment(namespace).decode()
    if kind == 'd':
        if not _fragment(scope).decode():
            raise ValueError('metadata domain')
        if not suffix.startswith(':resource:'):
            raise ValueError('metadata resource scope')
        resource = suffix[len(':resource:'):].split(':', 1)[0]
    elif kind == 'r':
        resource = scope
    else:
        raise ValueError('metadata scope kind')
    fields = decode_identity(resource)
    if not namespace or not isinstance(fields, list) or len(fields) != 3 or any(not isinstance(v, str) or not v for v in fields):
        raise ValueError('metadata resource identity')
    return namespace, tuple(fields)
