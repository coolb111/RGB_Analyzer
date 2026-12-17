"""Bounded file retries and atomic writes shared by both caches."""

import logging
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import sleep

RETRY_DELAYS = (0.1, 0.25, 0.5, 1.0, 2.0)
logger = logging.getLogger(__name__)


class CacheOperationError(OSError):
    def __init__(self, operation, cause, retries=0):
        self.cause = cause
        # OSError.strerror omits the local path added by str(OSError).
        text = (cause.strerror or str(cause)) if isinstance(cause, OSError) else str(cause)
        code = getattr(cause, 'winerror', None)
        if code is not None:
            text = f'{text} (WinError {code})'
        super().__init__(f'{operation} · {type(cause).__name__}: {text} · повторов {retries}')


def cache_io(operation, action, *args, **kwargs):
    for retries in range(len(RETRY_DELAYS) + 1):
        try:
            result = action(*args, **kwargs)
        except OSError as error:
            can_retry = isinstance(error, PermissionError) or getattr(error, 'winerror', None) in (32, 33)
            if not can_retry or retries == len(RETRY_DELAYS):
                raise CacheOperationError(operation, error, retries) from error
            sleep(RETRY_DELAYS[retries])
        else:
            if retries:
                logger.info('%s · выполнено после повторов %d', operation, retries)
            return result


def atomic_cache_write(path, kind, write):
    """Retry the failed file operation, keeping the previous entry until replacement."""
    cache_io(f'создание каталога {kind}', path.parent.mkdir, parents=True, exist_ok=True)
    stream = cache_io(f'создание временного файла {kind}', NamedTemporaryFile,
                      dir=path.parent, suffix='.tmp', delete=False)
    temporary = Path(stream.name)

    def write_to_stream():
        stream.seek(0)
        stream.truncate()
        write(stream)
        stream.flush()

    try:
        try:
            cache_io(f'запись временного файла {kind}', write_to_stream)
        finally:
            active_error = sys.exc_info()[1]
            try:
                cache_io(f'закрытие временного файла {kind}', stream.close)
            except CacheOperationError as error:
                if active_error is None:
                    raise
                logger.warning('%s · не выполнено', error)
        cache_io(f'замена файла {kind}', temporary.replace, path)
        temporary = None
    finally:
        if temporary is not None:
            active_error = sys.exc_info()[1]
            try:
                cache_io(f'удаление временного файла {kind}', temporary.unlink, missing_ok=True)
            except CacheOperationError as error:
                if active_error is None:
                    raise
                logger.warning('%s · не выполнено', error)
