"""Thin SDK for native media IO; no Python file reads or worker executor."""
from functools import lru_cache

from omni_flow.control_flow import native
from omni_flow.utils.native_runtime.asyncio import call_native_owned


async def load_media(candidates, types, *, default_mime=None):
    module = native()
    return await call_native_owned(
        module.load_entry_media_async, module.NativeCompletionPort,
        candidates=list(candidates), types=dict(types), default_mime=default_mime,
    )


@lru_cache(maxsize=1)
def default_media_policy():
    """Freeze the default MIME declaration at startup; HTTP keeps an Arc copy."""
    import mimetypes
    import os
    mimetypes.init()
    return dict(types={extension: mime for extension, mime in mimetypes.types_map.items()
                       if mime.startswith(("image/", "video/"))},
                suffixes=dict(mimetypes.suffix_map), encodings=list(mimetypes.encodings_map),
                homes={"": os.path.expanduser("~")})
