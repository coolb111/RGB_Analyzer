"""Local, lazy relative-depth inference and aligned RGBD features."""
import json
import logging
import os
import re
from collections import OrderedDict
from math import prod
from pathlib import Path
from threading import RLock
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
from unittest.mock import patch
from zipfile import BadZipFile, ZipFile

import numpy as np
from PIL import Image

from .cache_io import CacheOperationError, atomic_cache_write, cache_io
from .color_parameterization import COLOR_FEATURE_COLUMNS, distribution_features, specifications
from .rgb_features import _safe_resize, letterbox, pixel_digest

MIDAS_SOURCE = 'isl-org/MiDaS:1645b7e1675301fdfac03640738fe5a6531e17d6'
DEPTH_MODELS = {
    'midas': ('MiDaS Small', MIDAS_SOURCE+'/midas_v21_small_256'),
    'anything': ('Depth Anything V2 Small', 'depth-anything/Depth-Anything-V2-Small-hf@5426e4f'),
}
DEFAULT_DEPTH = 'anything'
RUNTIME_PACKAGES = ('torch', 'torchvision', 'numpy', 'opencv-python', 'transformers', 'timm')
DEPTH_STAGES = {'disk': 'Загрузка карты глубины с диска', 'memory': 'Загрузка карты глубины из памяти',
                'inference': 'Вычисление глубины'}
CACHE_ROOT = Path(__file__).resolve().parents[1] / 'data' / 'depth'
CACHE_FOLDERS = {'anything': 'depth_anything', 'midas': 'midas'}
logger = logging.getLogger(__name__)
SIZE = 50
PIXEL_BUDGET = 192 * 1024**2
DEPTH_STAT_COLUMNS = ['depth_mean', 'depth_std', 'depth_median', 'depth_q10', 'depth_q25', 'depth_q75',
                      'depth_q90', 'depth_entropy', 'depth_near', 'depth_far', 'depth_gradient',
                      *[f'{zone}_{stat}_{channel}' for zone in ('near', 'far') for stat in ('mean', 'std')
                        for channel in 'rgb']]
DEPTH_METHODS = {'rgbd_distance': 'Расстояние RGBD', 'rgbd_morton': 'Morton RGBD', 'rgbd_hilbert': 'Гильберт RGBD'}


def normalized_depth(values):
    values = np.asarray(values, dtype=np.float32)
    finite = np.isfinite(values)
    if not finite.any() or values.ndim != 2:
        raise ValueError('Модель не вернула конечную двумерную карту глубины.')
    low, high = values[finite].min(), values[finite].max()
    if high == low:
        return np.zeros_like(values)
    filled = np.where(finite, values, np.median(values[finite]))
    return np.clip((filled.astype(np.float64)-low)/(float(high)-low), 0, 1).astype(np.float32)


@lru_cache(maxsize=1)
def depth_versions():
    packages = {}
    for name in RUNTIME_PACKAGES:
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            pass
    return packages


def depth_metadata(key, runtime=None):
    label, weights = DEPTH_MODELS[key]
    return {'model': key, 'label': label, 'weights': weights, 'runtime': depth_versions() if runtime is None else runtime,
            'preprocessing': 'EXIF transpose; model resize preserving proportions; no crop; align corners false; per-image min–max',
            'scale': 'relative: 0 = far, 1 = near; constant map = 0', 'units': 'relative'}


def legacy_depth_runtime(path):
    """Read the exact package-version dictionary from a known previous environment."""
    if not path:
        return None
    with Path(path).open(encoding='utf-8-sig') as stream:
        runtime = json.load(stream)
    if (not isinstance(runtime, dict) or not {'torch', 'numpy'} <= runtime.keys()
            or runtime.keys() - set(RUNTIME_PACKAGES)
            or any(not isinstance(value, str) or not value.strip() for value in runtime.values())):
        raise ValueError('Нужен JSON с точными версиями библиотек прежнего окружения глубины.')
    return runtime


def depth_identity(digest, metadata):
    legacy = digest.copy()
    legacy.update(json.dumps({'format': 1, **metadata}, sort_keys=True).encode())
    return legacy.hexdigest()


class DepthEngine:
    """Local inference with a persistent float32 cache and a bounded memory cache."""
    def __init__(self, budget=128*1024**2):
        self.directory = Path(os.environ.get('RGB_DEPTH_CACHE') or CACHE_ROOT)
        self.budget = budget
        self.bytes = 0
        self.models = {}
        self.cache = OrderedDict()
        self.lock = RLock()
        self.runtime = depth_versions()
        self.legacy_runtime = legacy_depth_runtime(os.environ.get('RGB_DEPTH_LEGACY_RUNTIME'))

    def _load(self, key):
        import torch
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        if key == 'midas':
            # The upstream release commit is pinned; no GitHub API lookup is needed.
            transform = torch.hub.load(MIDAS_SOURCE, 'transforms', trust_repo=True, skip_validation=True).small_transform
            import timm
            from midas import blocks
            from midas.midas_net_custom import MidasNet_small

            def efficientnet(_use_pretrained, exportable=False):
                # timm carries the same Lite3 architecture. Its stem activation is fused into bn1.
                backbone = timm.create_model('tf_efficientnet_lite3', pretrained=False, exportable=exportable)
                if not hasattr(backbone, 'act1'):
                    backbone.act1 = torch.nn.Identity()
                return blocks._make_efficientnet_backbone(backbone)

            # Full official MiDaS weights include the backbone. Constructing it locally
            # avoids MiDaS making a second request for an unpinned ImageNet hub model.
            with patch.object(blocks, '_make_pretrained_efficientnet_lite3', efficientnet):
                model = MidasNet_small(None, features=64, backbone='efficientnet_lite3', exportable=True,
                                       non_negative=True, blocks={'expand': True})
            checkpoint = 'https://github.com/isl-org/MiDaS/releases/download/v2_1/midas_v21_small_256.pt'
            weights = torch.hub.load_state_dict_from_url(checkpoint, map_location='cpu', weights_only=True)
            model.load_state_dict(weights, strict=True)
            def run(image, device):
                return model(transform(np.asarray(image)).to(device))[0]
        else:
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation
            repo, revision = DEPTH_MODELS[key][1].split('@')
            processor = AutoImageProcessor.from_pretrained(repo, revision=revision, keep_aspect_ratio=True, use_fast=False)
            model = AutoModelForDepthEstimation.from_pretrained(repo, revision=revision, use_safetensors=True)
            def run(image, device):
                inputs = processor(images=image, return_tensors='pt').to(device)
                return model(**inputs).predicted_depth[0]
        model.eval()
        try:
            model.to(device)
        except torch.OutOfMemoryError:
            device = torch.device('cpu')
            model.to(device)
        return model, run, device

    @staticmethod
    def _read_map(path, shape):
        def read():
            cells = prod(shape)
            if not 0 < path.stat().st_size - 4 * cells <= 10240:
                raise ValueError('Неверный размер файла карты.')
            with ZipFile(path) as archive, archive.open('depth.npy') as stream:
                if np.lib.format.read_magic(stream) != (1, 0):
                    raise ValueError('Неизвестная версия массива глубины.')
                stored_shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
                if stored_shape != shape or fortran or dtype != np.float32:
                    raise ValueError('Форма, порядок или тип массива глубины не совпадают.')
                raw = stream.read(4 * cells + 1)
            if len(raw) != 4 * cells:
                raise ValueError('Неполный массив глубины.')
            depth = np.frombuffer(raw, dtype=np.float32).reshape(shape)
            if not np.isfinite(depth).all() or depth.min() < 0 or depth.max() > 1:
                raise ValueError('Значения глубины вне диапазона [0, 1].')
            return depth

        try:
            return cache_io('чтение карты глубины', read)
        except (ValueError, EOFError, OverflowError, BadZipFile, KeyError, RuntimeError) as error:
            raise CacheOperationError('проверка карты глубины', error) from error

    @staticmethod
    def _write_map(path, depth):
        atomic_cache_write(path, 'карты глубины', lambda stream: np.savez(stream, depth=depth))

    def _path(self, key, identity):
        return self.directory / CACHE_FOLDERS[key] / f'{identity}.npz'

    @staticmethod
    def _stamp(path):
        info = cache_io('проверка файла карты глубины', path.stat)
        return [info.st_size, info.st_mtime_ns, info.st_ctime_ns]

    def reference_valid(self, key, reference):
        if not isinstance(reference, dict):
            return False
        identity = reference.get('id')
        runtime = reference.get('runtime')
        if (not isinstance(identity, str) or re.fullmatch(r'[0-9a-f]{64}', identity) is None
                or runtime is None or runtime not in (self.runtime, self.legacy_runtime)
                or reference.get('model') != depth_metadata(key, runtime)):
            return False
        try:
            return self._stamp(self._path(key, identity)) == reference.get('stamp')
        except CacheOperationError as error:
            if isinstance(error.cause, FileNotFoundError):
                return False
            raise

    def get(self, image, key):
        depth, metadata, _ = self.get_with_reference(image, key)
        return depth, metadata

    def get_with_reference(self, image, key, *, event=None):
        if key not in DEPTH_MODELS:
            raise ValueError('Неизвестная модель глубины.')
        event = event or (lambda _: None)
        with self.lock:
            digest = pixel_digest(image)
            default = depth_metadata(key, self.runtime)
            runtimes = [self.runtime]
            if self.legacy_runtime is not None and self.legacy_runtime != self.runtime:
                runtimes.append(self.legacy_runtime)
            rejected = False
            for runtime in runtimes:
                metadata = depth_metadata(key, runtime)
                identity = depth_identity(digest, metadata)
                path = self._path(key, identity)
                if identity in self.cache:
                    aligned, reference = self.cache[identity]
                    if reference is None:
                        reference = self._persist_map(path, identity, aligned, metadata)
                        self._remember(identity, aligned, reference)
                    if reference is None or self.reference_valid(key, reference):
                        self.cache.move_to_end(identity)
                        event('memory')
                        return aligned, metadata, reference
                    self.bytes -= self.cache.pop(identity)[0].nbytes
                try:
                    stamp = self._stamp(path)
                    aligned = self._read_map(path, image.size[::-1])
                    if self._stamp(path) != stamp:
                        # A concurrent writer may have replaced the file after we opened it.
                        stamp = self._stamp(path)
                        aligned = self._read_map(path, image.size[::-1])
                        if self._stamp(path) != stamp:
                            raise CacheOperationError('чтение карты глубины',
                                                      OSError('Карта менялась в процессе чтения.'), 1)
                    reference = {'id': identity, 'runtime': runtime, 'stamp': stamp, 'model': metadata}
                except CacheOperationError as error:
                    if isinstance(error.cause, FileNotFoundError):
                        continue
                    if isinstance(error.cause, OSError):
                        raise
                    rejected = True
                    event('rejected')
                else:
                    event('disk')
                    return self._remember(identity, aligned, reference), metadata, reference

            if not rejected:
                event('missing')
            identity = depth_identity(digest, default)
            path = self._path(key, identity)
            event('inference')
            try:
                aligned = self._infer(image, key, default)
            except (RuntimeError, ValueError) as error:
                raise CacheOperationError('вычисление карты глубины', error) from error
            reference = self._persist_map(path, identity, aligned, default)
            return self._remember(identity, aligned, reference), default, reference

    def _persist_map(self, path, identity, aligned, metadata):
        try:
            self._write_map(path, aligned)
            return {'id': identity, 'runtime': metadata['runtime'], 'stamp': self._stamp(path), 'model': metadata}
        except CacheOperationError as error:
            logger.warning('%s · карта сохранена только в памяти', error)
            return None

    def _remember(self, identity, aligned, reference):
        aligned.setflags(write=False)
        if aligned.nbytes <= self.budget:
            if identity in self.cache:
                self.bytes -= self.cache.pop(identity)[0].nbytes
            self.cache[identity] = aligned, reference
            self.bytes += aligned.nbytes
            while self.bytes > self.budget:
                _, (stale, _) = self.cache.popitem(last=False)
                self.bytes -= stale.nbytes
        return aligned

    def _infer(self, image, key, metadata):
        try:
            import torch
            if key not in self.models:
                self.models[key] = self._load(key)
            model, run, device = self.models[key]
            with torch.inference_mode():
                try:
                    predicted = run(image, device)
                except torch.OutOfMemoryError:
                    device = torch.device('cpu')
                    model.to(device)
                    self.models[key] = model, run, device
                    predicted = run(image, device)
                relative = normalized_depth(predicted.float().cpu().numpy())
                # A direct resize reverses the model's full-frame resize; neither adapter crops or pads.
                aligned = normalized_depth(np.asarray(Image.fromarray(relative).resize(image.size, Image.Resampling.BILINEAR)))
        except Exception as error:
            raise ValueError(f"{metadata['label']}: {type(error).__name__}: {error}") from error
        return aligned


def depth_statistics(rgb, values):
    aggregate = distribution_features(values.ravel())
    result = {name.replace('t_', 'depth_', 1): value for name, value in aggregate.items() if 'hist' not in name}
    differences = [np.abs(np.diff(values, axis=axis)).ravel() for axis in (0, 1)]
    edges = np.concatenate(differences)
    result['depth_gradient'] = float(edges.mean()) if len(edges) else 0.
    for zone, mask in [('near', values >= 2/3), ('far', values <= 1/3)]:
        result[f'depth_{zone}'] = float(mask.mean())
        # Empty regions use global RGB statistics and have an explicit zero area fraction.
        colors = (rgb[mask] if mask.any() else rgb.reshape(-1, 3))/255
        for stat, values_by_channel in [('mean', colors.mean(axis=0)), ('std', colors.std(axis=0))]:
            result.update({f'{zone}_{stat}_{c}': float(v) for c, v in zip('rgb', values_by_channel)})
    return result


def aligned_pixels(image, depth):
    prepared = _safe_resize(image, 256)
    values = np.asarray(Image.fromarray(depth).resize(prepared.size, Image.Resampling.BILINEAR))
    return np.asarray(prepared), values


def image_tensor(image: Image.Image, depth: np.ndarray):
    if depth.shape != image.size[::-1]:
        raise ValueError('Карта глубины должна соответствовать исходной фотографии.')
    rgb, geometry, mask = letterbox(image, (SIZE, SIZE))
    disparity, _, _ = letterbox(Image.fromarray(depth), (SIZE, SIZE), geometry=geometry)
    return np.dstack((np.asarray(rgb), np.rint(np.asarray(disparity)*255).astype(np.uint8))), mask


def rgbd_specs(key: str):
    metadata = depth_metadata(key)
    for spec in specifications():
        method = spec['id']
        yield {**spec, 'id': f'{method}:{key}', 'method': method,
               'depth': key, 'depth_info': metadata, 'color_spec': spec,
               'features': [*spec['features'], *DEPTH_STAT_COLUMNS]}
    for method, label in DEPTH_METHODS.items():
        yield {'id': f'{method}:{key}', 'method': method, 'label': label,
               'family': 'color_parameterization', 'depth': key, 'depth_info': metadata,
               'features': COLOR_FEATURE_COLUMNS}
