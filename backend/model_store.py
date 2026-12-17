"""Process-local prediction models and training synchronization."""
import logging
import os
import threading
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from .cache_io import atomic_cache_write
from .dataset import aggregate_features, parse_diff_date
from .depth import DEFAULT_DEPTH, DEPTH_MODELS, DEPTH_STAT_COLUMNS, DepthEngine, rgbd_specs
from .features import DINOV2_MODEL, DINOV2_PARTIAL_DTYPES, DINOV2_REVISION, FeatureCache, _dinov2_schema, dinov2_rgb_values
from .rgb_features import pixel_digest
from .neural_networks import (DINO_LETTERBOX, DINOV2_MODELS, IMAGE_PREPROCESSING, LETTERBOX, SEQUENCE_MODELS, TEMPORAL_MODEL,
                              TRANSFORMER_MODELS, TRANSFORMER_TUNED, DinoSequences, FittedNetwork,
                              PhotoSequences, TemporalTransformer, fitted_state, require_history_time,
                              restore_fitted_state, torch)

logger = logging.getLogger(__name__)


class ModelStore:
    def __init__(self, directory: str, cache=None):
        self.directory = Path(directory)
        self.cache = cache if cache is not None else FeatureCache()
        self._lock = threading.Lock()
        self._models = {}
        self._checkpoints = None

    def save(self, model_id: str, model, name: str, label: str, plan: dict):
        settings, spec = plan['settings'], plan['spec']
        if spec is not None or settings.get('representation') is not None:
            if (spec is None or spec['depth'] not in DEPTH_MODELS
                    or spec['id'] != settings.get('representation')
                    or not any(current['id'] == spec['id'] and current['features'] == spec['features']
                               for current in rgbd_specs(spec['depth']))):
                raise ValueError('Представление модели устарело. Выберите конфигурацию из текущего каталога.')
        metadata = {'model_version': model_id, 'name': name, 'method_label': label,
                    'temporal': settings['model'] in SEQUENCE_MODELS,
                    'requires_single_date': settings['model'] == TEMPORAL_MODEL or settings['parameters'].get('use_diff_date', False)}
        with self._lock:
            if settings['model'] in TRANSFORMER_MODELS:
                if model.initialization is not None:
                    metadata['initialization'] = model.initialization
                payload = {'version': 2, 'metadata': metadata, 'settings': settings, 'best_epoch': model.best_epoch,
                           'mean': model.mean.tolist(), 'scale': model.scale.tolist(),
                           'evaluation_precision': model.evaluation_precision, 'state': fitted_state(model.network)}
                atomic_cache_write(self._checkpoint(model_id), 'модели DINOv2',
                                   lambda stream: torch.save(payload, stream))
                if self._checkpoints is not None:
                    self._checkpoints[model_id] = metadata
            self._models[model_id] = model, metadata, settings, spec

    def _checkpoint(self, model_id):
        return self.directory / f'transformer-{sha256(model_id.encode()).hexdigest()}.pt'

    def _read_checkpoint(self, path):
        payload = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
        settings = payload['settings']
        if (payload['version'] != 2 or settings['model'] not in TRANSFORMER_MODELS
                or settings.get('image_preprocessing') != IMAGE_PREPROCESSING
                or self._checkpoint(payload['metadata']['model_version']) != path):
            raise ValueError('Контрольная точка несовместима с текущей предобработкой Letterbox.')
        dino = settings['model'] in (*DINOV2_MODELS, TRANSFORMER_TUNED)
        if settings.get('letterbox') != (DINO_LETTERBOX if dino else LETTERBOX):
            raise ValueError('Контрольная точка использует другую геометрию Letterbox.')
        if dino:
            expected = {'model': DINOV2_MODEL, 'revision': DINOV2_REVISION, 'preprocessing': _dinov2_schema()}
            visual = settings['visual_encoder'].copy()
            dtype = visual.pop('dtype', None)
            if visual != expected or dtype not in DINOV2_PARTIAL_DTYPES:
                raise ValueError('Контрольная точка использует несовместимую схему патчей DINOv2.')
        require_history_time(settings['history_time'])
        if payload.get('evaluation_precision', 'float32') not in ('float32', 'float16', 'bfloat16'):
            raise ValueError('Некорректная точность оценки в контрольной точке DINOv2.')
        return payload

    def available(self) -> list[dict]:
        with self._lock:
            if self._checkpoints is None:
                self._checkpoints = {}
                if torch is not None:
                    for path in self.directory.glob('transformer-*.pt'):
                        try:
                            metadata = self._read_checkpoint(path)['metadata']
                            self._checkpoints[metadata['model_version']] = metadata
                        except Exception:
                            logger.warning('Не удалось прочитать контрольную точку DINOv2', exc_info=True)
            return list({**self._checkpoints, **{key: entry[1] for key, entry in self._models.items()}}.values())

    def has(self, model_id: str) -> bool:
        with self._lock:
            return model_id in self._models

    def _saved(self, model_id):
        with self._lock:
            saved = self._models.get(model_id)
            if saved is not None:
                return saved
            path = self._checkpoint(model_id)
            if torch is None or not path.is_file():
                legacy = self.directory / f'dinov2-{sha256(model_id.encode()).hexdigest()}.pt'
                if legacy.is_file():
                    raise ValueError('Модель сохранена со старой предобработкой CLS. Обучите конфигурацию с Letterbox заново.')
                raise ValueError('Выберите обученную модель.')
            try:
                payload = self._read_checkpoint(path)
                settings = payload['settings']
                parameters = settings['parameters']
                network = TemporalTransformer(settings['model'], parameters)
                restore_fitted_state(network, payload['state'])
                model = FittedNetwork(network.eval(), np.asarray(payload['mean']), np.asarray(payload['scale']),
                                      parameters['batch_size'], history_time=settings['history_time'],
                                      best_epoch=payload['best_epoch'],
                                      evaluation_precision=payload.get('evaluation_precision', 'float32'),
                                      initialization=payload['metadata'].get('initialization'))
            except Exception as error:
                raise ValueError(f'Не удалось восстановить модель DINOv2: {error}') from error
            saved = model, payload['metadata'], settings, None
            self._models[model_id] = saved
            return saved

    def metadata(self, model_id):
        return self._saved(model_id)[1]

    def _photo(self, image, settings, spec, engine, *, statistics=True, identity=None):
        parameters = settings.get('parameters', {})
        dino = settings.get('model') in (*DINOV2_MODELS, TRANSFORMER_TUNED)
        tensor = parameters.get('depth_cnn') if dino else bool(parameters.get('depth_source'))
        if not (statistics or spec or tensor or dino):
            return {}, None
        identity = identity or pixel_digest(image).hexdigest()
        need_rgb = statistics or (spec and spec['family'] == 'heuristic') or (dino and parameters['rgb'])
        base = self.cache.base(image, identity) if need_rgb else {}
        key = spec['depth'] if spec else parameters.get('depth_source', DEFAULT_DEPTH)
        depth_stats, representations, inputs = self.cache.prepare(
            identity, lambda: image, base, engine, key, [spec] if spec else (),
            statistics=statistics or (dino and parameters['depth_stats']), tensor=tensor)
        if dino:
            rgb = base if parameters['rgb'] else None
            depth = [depth_stats[name] for name in DEPTH_STAT_COLUMNS] if parameters['depth_stats'] else None
            inputs = inputs, rgb, depth
        return {**base, **depth_stats}, representations[spec['id']] if spec else inputs

    def _tokens(self, settings, images):
        tuned = settings['model'] == TRANSFORMER_TUNED
        patches, prefix = self.cache.dinov2_features(
            images, dtype=settings['visual_encoder']['dtype'], final=not tuned,
            unfrozen_blocks=settings['parameters']['unfrozen_blocks'] if tuned else None)
        return prefix if tuned else patches

    def analyze_history(self, model_id, count, load_photo, gap_seconds, absolute_seconds, engine):
        model, metadata, settings, spec = self._saved(model_id)
        photos = []
        tokens = None
        if settings['parameters'].get('visual'):
            def images():
                for index in range(count):
                    image = load_photo(index)
                    identity = pixel_digest(image).hexdigest()
                    photos.append(self._photo(image, settings, spec, engine, statistics=False, identity=identity)[1])
                    yield identity, lambda image=image: image

            tokens = self._tokens(settings, images())
        else:
            photos = [self._photo(load_photo(index), settings, spec, engine, statistics=False)[1]
                      for index in range(count)]
        data = self._observation(photos, gap_seconds, absolute_seconds, metadata, settings, spec, tokens)
        return self._prediction(model, data), metadata

    @staticmethod
    def _observation(photos, gaps, seconds, metadata, settings, spec, tokens):
        participant = {'indices': list(range(len(photos))), 'gap_seconds': gaps, 'absolute_seconds': seconds}
        if spec:
            statistics = settings['preprocessing'].get('participant_statistics', ())
            return aggregate_features(pd.DataFrame(photos), [participant], spec['features'], statistics)
        if metadata['temporal']:
            require_history_time(settings.get('history_time'))
            if not len(gaps) == len(seconds) == len(photos):
                raise ValueError('Ожидается один diff_date на фотографию.')
        if settings['model'] in (*DINOV2_MODELS, TRANSFORMER_TUNED):
            inputs, rgb, depth = zip(*photos, strict=True)
            values, masks = (map(np.stack, zip(*inputs, strict=True)) if inputs[0] is not None else (None, None))
            return DinoSequences(values, [participant], masks,
                                 None if rgb[0] is None else dinov2_rgb_values(pd.DataFrame(rgb)),
                                 None if depth[0] is None else np.asarray(depth, dtype=np.float32), tokens)
        if settings.get('parameters', {}).get('depth_source'):
            inputs, masks = map(np.stack, zip(*photos, strict=True))
            return PhotoSequences(inputs, [participant], masks)
        return np.zeros((1, 1))

    @staticmethod
    def _prediction(model, data):
        values = np.asarray(model.predict(data))
        if values.shape != (1, 5) or not np.isfinite(values).all():
            raise ValueError('Модель вернула некорректный прогноз пяти шкал OCEAN.')
        return values[0].tolist()

    def analyze_image(self, model_id: str, image: Image.Image, engine: DepthEngine, *, diff_date=None) -> tuple:
        if not model_id:
            return self._photo(image, {}, None, engine)[0], None, None
        model, metadata, settings, spec = self._saved(model_id)
        seconds = []
        gaps = []
        if metadata['temporal']:
            seconds = [parse_diff_date(diff_date) if metadata['requires_single_date'] or diff_date is not None else None]
            gaps = [0.]
        identity = pixel_digest(image).hexdigest()
        tokens = (self._tokens(settings, [(identity, lambda: image)])
                  if settings['parameters'].get('visual') else None)
        features, representation = self._photo(image, settings, spec, engine, identity=identity)
        observation = self._observation([representation], gaps, seconds, metadata, settings, spec, tokens)
        return features, self._prediction(model, observation), metadata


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
