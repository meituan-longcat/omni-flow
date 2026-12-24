"""Freeze file-backed Ray CLI authentication before crossing a process boundary.

The caller owns credential distribution. This adapter exposes only mode/path,
never token contents, and does not start or own another runtime.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Mapping


def ray_auth_environment(environ: Mapping[str, str], *, default_token_path: Path | None = None) -> dict[str, str]:
    path = Path(environ.get('RAY_AUTH_TOKEN_PATH') or default_token_path or Path.home() / '.ray/auth_token')
    mode = environ.get('RAY_AUTH_MODE', '').strip().lower()
    # Ray CLI enables token auth when an existing token is available. Resolve
    # that once on the coordinator rather than separately in each user's HOME.
    if not mode:
        mode = 'token' if environ.get('RAY_AUTH_TOKEN') or path.is_file() else 'disabled'
    if mode not in {'token', 'disabled'}:
        raise ValueError('RAY_AUTH_MODE must be token or disabled')
    if mode == 'disabled':
        return {'RAY_AUTH_MODE': mode}
    if environ.get('RAY_AUTH_TOKEN'):
        raise ValueError('Cross-process Ray startup requires a token file via RAY_AUTH_TOKEN_PATH; inline tokens are not exported')
    path = path.resolve(strict=True)
    if not path.is_file() or not os.access(path, os.R_OK) or path.stat().st_size == 0:
        raise ValueError('Ray token file must be readable and nonempty')
    return {'RAY_AUTH_MODE': mode, 'RAY_AUTH_TOKEN_PATH': str(path)}


def main() -> None:
    import shlex
    for name, value in ray_auth_environment(os.environ).items():
        print(f'export {name}={shlex.quote(value)}')


if __name__ == '__main__':
    main()
