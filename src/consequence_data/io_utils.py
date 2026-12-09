"""Reliable atomic file writes for concurrent desktop environments."""

from __future__ import annotations

import errno
import os
import tempfile
import time
from pathlib import Path


_RETRYABLE_WINERRORS = {5, 32}
_RETRYABLE_ERRNOS = {errno.EACCES, errno.EBUSY, errno.EPERM}


def _retryable_replace_error(error: OSError) -> bool:
    if isinstance(error, PermissionError):
        return True
    if getattr(error, "winerror", None) in _RETRYABLE_WINERRORS:
        return True
    return error.errno in _RETRYABLE_ERRNOS


def replace_with_retry(
    source: str | Path,
    target: str | Path,
    *,
    max_retries: int = 10,
    initial_delay_s: float = 0.02,
    max_delay_s: float = 0.5,
) -> None:
    """Atomically replace a target, retrying transient Windows file locks.

    max_retries is the maximum number of total os.replace attempts.
    Backoff is deterministic and capped, which keeps retry timing testable.
    """
    if max_retries < 1:
        raise ValueError("max_retries must be >= 1")
    if initial_delay_s < 0 or max_delay_s < 0:
        raise ValueError("retry delays must be non-negative")
    delay = initial_delay_s
    for attempt in range(max_retries):
        try:
            os.replace(source, target)
            return
        except OSError as error:
            if not _retryable_replace_error(error) or attempt + 1 >= max_retries:
                raise
            time.sleep(min(delay, max_delay_s))
            delay = min(max_delay_s, max(delay * 2, initial_delay_s))


def atomic_write_bytes(
    path: str | Path,
    content: bytes,
    *,
    max_retries: int = 10,
    initial_delay_s: float = 0.02,
    max_delay_s: float = 0.5,
) -> Path:
    """Write bytes through a same-directory temporary file and atomic replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=target.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        replace_with_retry(
            temporary, target, max_retries=max_retries,
            initial_delay_s=initial_delay_s, max_delay_s=max_delay_s,
        )
    except BaseException:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return target


def atomic_write_text(
    path: str | Path,
    content: str,
    *,
    encoding: str = "utf-8",
    max_retries: int = 10,
    initial_delay_s: float = 0.02,
    max_delay_s: float = 0.5,
) -> Path:
    """Write text atomically using the requested encoding."""
    return atomic_write_bytes(
        path, content.encode(encoding), max_retries=max_retries,
        initial_delay_s=initial_delay_s, max_delay_s=max_delay_s,
    )
