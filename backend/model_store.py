"""Process-local active pipeline and a lock for concurrent training."""
import math
import os
from pathlib import Path
import threading
import uuid

import numpy as np
import pandas as pd


def _json_safe(value):
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)  # e.g. XGBoost's missing=np.nan configuration sentinel
    return value


class ModelStore:
    def __init__(self, directory):
        self.directory = Path(directory)
        self._lock = threading.Lock()
        self._cached = None

    def save(self, pipeline, metadata):
        # Publication is atomic within this process; disk artifacts are never read or written.
        metadata = _json_safe(dict(metadata, model_version=uuid.uuid4().hex))
        with self._lock:
            self._cached = {'pipeline': pipeline, 'metadata': metadata}
        return metadata

    def load(self):
        with self._lock:
            return self._cached

    def predict(self, features):
        saved = self.load()
        if saved is None:
            return None
        frame = pd.DataFrame([features]).reindex(columns=saved['metadata']['features'])
        if frame.isna().any().any():
            raise ValueError('Не удалось извлечь полный набор входных признаков.')
        prediction = saved['pipeline'].predict(frame)[0]
        if not np.isfinite(prediction).all():
            raise ValueError('Модель вернула некорректный прогноз.')
        return prediction.tolist(), saved['metadata']


class TrainingLock:
    """OS lock released even if a process exits; also protects multiple workers."""
    def __init__(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = path.open('a+b')
        self.file.seek(0, 2)
        if self.file.tell() == 0:
            self.file.write(b'0')
            self.file.flush()
        self.file.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(self.file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.file.close()
            raise RuntimeError('Сейчас уже обрабатывается датасет. Дождитесь завершения текущего запуска.')

    def release(self):
        if not self.file.closed:
            self.file.seek(0)
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(self.file.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.file, fcntl.LOCK_UN)
            self.file.close()
