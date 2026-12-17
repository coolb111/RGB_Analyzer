"""Persistent, per-image deterministic RGB and RGBD inputs."""
import base64
import json
import logging
import math
import os
from struct import Struct
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from itertools import islice
from pathlib import Path
from threading import RLock

import numpy as np
from PIL import __version__ as pillow_version

from .cache_io import CacheOperationError, atomic_cache_write, cache_io
from .color_parameterization import extract_colors, rgbd_features
from .depth import DEPTH_STAT_COLUMNS, DEPTH_STAGES, SIZE, aligned_pixels, depth_statistics, image_tensor
from .preprocessing import RGB_DERIVED, expand_rgb
from .rgb_features import RGB_FEATURE_COLUMNS, RGB_PARAMETERS, extract_rgb_features, letterbox, letterbox_geometry

FEATURE_ROOT = Path(__file__).resolve().parents[1] / 'data' / 'features'
# Bump when deterministic extraction or the stored data format changes.
FEATURE_VERSION = 1
CACHE_STAGE = 'Загрузка кешированных признаков'
EXTRACT_STAGE = 'Извлечение признаков'
TENSOR_SHAPE = (SIZE, SIZE, 4)
MAX_ENTRY_BYTES = 1024**2
DINOV2_MODEL = 'facebook/dinov2-small'
DINOV2_REVISION = 'ed25f3a31f01632728cabb09d1542f84ab7b0056'
DINOV2_WIDTH = 384
DINOV2_PARAMETERS = 22_056_576
DINOV2_BLOCKS = 12
DINOV2_IMAGE_SIZE = 224
DINOV2_PATCH_SIZE = 14
DINOV2_GRID = DINOV2_IMAGE_SIZE // DINOV2_PATCH_SIZE
DINOV2_PATCH_SHAPE = (DINOV2_GRID**2, DINOV2_WIDTH)
DINOV2_PREFIX_SHAPE = (1 + DINOV2_PATCH_SHAPE[0], DINOV2_WIDTH)
DINOV2_CANVAS = (DINOV2_IMAGE_SIZE, DINOV2_IMAGE_SIZE)
DINOV2_GEOMETRY = Struct('<6I')
DINOV2_RGB_COLUMNS = tuple(column for column in RGB_FEATURE_COLUMNS if column != 'dominant_channel') + tuple(RGB_DERIVED)
DINOV2_PARTIAL_DTYPES = ('float16', 'float32')
DINOV2_PARTIAL_BATCH_SIZE = 4
DINOV2_PARTIAL_RAM_FALLBACK = 256 * 1024**2
logger = logging.getLogger(__name__)


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def _signature(value):
    return sha256(_canonical(value)).hexdigest()


SCHEMA = _signature({'version': FEATURE_VERSION, 'numpy': np.__version__, 'pillow': pillow_version,
                     'rgb_parameters': RGB_PARAMETERS})


def _dinov2_schema():
    try:
        runtime = version('transformers')
    except PackageNotFoundError:
        runtime = None
    return _signature({
        'version': 2, 'model': DINOV2_MODEL, 'revision': DINOV2_REVISION,
        'processor': 'pinned mean/std; RGB8; centered bilinear Letterbox; mean RGB fill; no resize or center crop',
        'transformers': runtime, 'pillow': pillow_version, 'size': DINOV2_CANVAS,
        'patch_grid': (DINOV2_GRID, DINOV2_GRID),
    })


def dinov2_rgb_values(frame):
    rgb = expand_rgb(frame.loc[:, RGB_FEATURE_COLUMNS])
    return rgb.loc[:, list(DINOV2_RGB_COLUMNS)].to_numpy(dtype=np.float32)


def patch_coverage(geometry):
    # Row-major patch grid, as produced by ViT patch embeddings.
    _, _, x, y, width, height = geometry
    starts = np.arange(DINOV2_GRID) * DINOV2_PATCH_SIZE
    ends = starts + DINOV2_PATCH_SIZE
    cols = np.maximum(0, np.minimum(ends, x+width) - np.maximum(starts, x))
    rows = np.maximum(0, np.minimum(ends, y+height) - np.maximum(starts, y))
    return (np.outer(rows, cols).reshape(-1) / DINOV2_PATCH_SIZE**2).astype(np.float32)


def dinov2_inputs(processor, images):
    fill = tuple(round(float(m)*255) for m in processor.image_mean)
    prepared = [letterbox(image.convert('RGB'), DINOV2_CANVAS, fill=fill) for image in images]
    pixels = processor(images=[item[0] for item in prepared], do_resize=False, do_center_crop=False,
                       return_tensors='pt')['pixel_values']
    if tuple(pixels.shape) != (len(images), 3, *DINOV2_CANVAS):
        raise ValueError('Предобработка DINOv2 вернула неожиданное разрешение.')
    return pixels, [item[1] for item in prepared]


def patch_tokens(tokens):
    if tuple(tokens.shape[1:]) != DINOV2_PREFIX_SHAPE:
        raise ValueError('DINOv2 должен вернуть один специальный токен и 256 пространственных патчей.')
    return tokens[:, 1:, :]


def _load_dinov2_model():
    from transformers import AutoModel

    model = AutoModel.from_pretrained(DINOV2_MODEL, revision=DINOV2_REVISION, use_safetensors=True)
    if (model.config.hidden_size != DINOV2_WIDTH or model.config.patch_size != DINOV2_PATCH_SIZE
            or getattr(model.config, 'num_register_tokens', 0)):
        raise ValueError('Структура патчей DINOv2 не соответствует схеме кеша.')
    if DINOV2_IMAGE_SIZE % DINOV2_PATCH_SIZE:
        raise ValueError('Разрешение должно делиться на размер патча DINOv2.')
    return model.requires_grad_(False).eval()


def _load_dinov2():
    from transformers import AutoImageProcessor

    processor = AutoImageProcessor.from_pretrained(DINOV2_MODEL, revision=DINOV2_REVISION, use_fast=False)
    return processor, _load_dinov2_model()


def dinov2_blocks(model):
    blocks = getattr(getattr(model, 'encoder', None), 'layer', None)
    if blocks is None or len(blocks) != model.config.num_hidden_layers or len(blocks) != DINOV2_BLOCKS:
        raise ValueError('Не удалось определить 12 блоков визуального энкодера DINOv2.')
    return blocks


def forward_dinov2_blocks(tokens, blocks):
    for block in blocks:
        result = block(tokens, None)
        tokens = result[0] if isinstance(result, tuple) else result
    return tokens


def dinov2_partial_dtype():
    dtype = os.environ.get('RGB_DINOV2_PARTIAL_DTYPE', 'float16')
    if dtype not in DINOV2_PARTIAL_DTYPES:
        raise ValueError('RGB_DINOV2_PARTIAL_DTYPE должен быть float16 или float32.')
    return dtype


def _available_ram():
    if os.name == 'nt':
        import ctypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [('size', ctypes.c_uint32), ('load', ctypes.c_uint32),
                        *[(field, ctypes.c_uint64) for field in (
                            'total_physical', 'available_physical', 'total_page_file', 'available_page_file',
                            'total_virtual', 'available_virtual', 'available_extended_virtual')]]

        status = MemoryStatus()
        status.size = ctypes.sizeof(status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return status.available_physical
    else:
        try:
            return os.sysconf('SC_AVPHYS_PAGES') * os.sysconf('SC_PAGE_SIZE')
        except (AttributeError, OSError, ValueError):
            pass
    return None


def _fields(values, columns):
    if not isinstance(values, list) or len(values) != len(columns):
        return None
    for column, value in zip(columns, values, strict=True):
        if column == 'dominant_channel':
            if value not in ('R', 'G', 'B'):
                return None
        else:
            try:
                if type(value) not in (int, float) or not math.isfinite(value):
                    return None
            except OverflowError:
                return None
    return dict(zip(columns, values, strict=True))


def _tensor(value):
    if not isinstance(value, str):
        return None
    try:
        data = base64.b64decode(value, validate=True)
    except ValueError:
        return None
    pixels = math.prod(TENSOR_SHAPE)
    if len(data) == pixels + SIZE**2:
        rgbd = np.frombuffer(data, dtype=np.uint8, count=pixels).reshape(TENSOR_SHAPE)
        mask = np.frombuffer(data, dtype=bool, offset=pixels).reshape(SIZE, SIZE)
        return (rgbd, mask) if mask.any() else None
    return None


def _count(stats, key, amount=1):
    if stats is not None:
        stats[key] = stats.get(key, 0) + amount


def _bundle(path, schema=SCHEMA):
    return {'schema': schema, 'image': path.stem, 'group': path.parent.name, 'entries': {}}


def _extract(label, extract, *args):
    try:
        return extract(*args)
    except (OSError, ValueError, RuntimeError, ArithmeticError) as error:
        raise CacheOperationError(f'извлечение {label}', error) from error


class DinoTokens:
    """Checksummed Letterbox tokens and geometry, optionally streamed from disk."""
    def __init__(self, directory, unfrozen_blocks, dtype, *, final=False):
        if type(unfrozen_blocks) is not int or not 0 <= unfrozen_blocks <= DINOV2_BLOCKS:
            raise ValueError(f'Можно разморозить от 0 до {DINOV2_BLOCKS} последних блоков DINOv2.')
        if dtype not in DINOV2_PARTIAL_DTYPES:
            raise ValueError('Кеш DINOv2 поддерживает float16 и float32.')
        self.frozen_blocks = DINOV2_BLOCKS - unfrozen_blocks
        self.dtype = np.dtype(dtype).newbyteorder('<')
        self.shape = DINOV2_PATCH_SHAPE if final else DINOV2_PREFIX_SHAPE
        self.kind = 'dinov2_patches' if final else 'dinov2_prefix'
        schema = _signature({'version': 2, 'preprocessing': _dinov2_schema(),
                             'frozen_blocks': self.frozen_blocks, 'position': self.kind,
                             'geometry': 'source width,height,x,y,width,height (uint32-le)',
                             'shape': self.shape, 'dtype': self.dtype.str})
        self.directory = directory / self.kind / schema
        self.record_bytes = math.prod(self.shape) * self.dtype.itemsize + DINOV2_GEOMETRY.size
        free = _available_ram()
        self.ram_bytes = min(free // 12, 384 * 1024**2) if free is not None else DINOV2_PARTIAL_RAM_FALLBACK
        self.entries = []
        self.coverages = []

    def _path(self, identity):
        return self.directory / (identity + '.bin')

    def _checksum(self, identity, payload):
        digest = sha256((self.directory.name + identity).encode('ascii'))
        digest.update(payload)
        return digest.digest()

    def read(self, identity, stats=None):
        def read():
            with self._path(identity).open('rb') as stream:
                return stream.read(33 + self.record_bytes)

        try:
            raw = cache_io('чтение кеша токенов DINOv2', read)
        except CacheOperationError as error:
            if isinstance(error.cause, FileNotFoundError):
                return None
            raise
        payload = memoryview(raw)[32:]
        if len(payload) == self.record_bytes and raw[:32] == self._checksum(identity, payload):
            geometry = DINOV2_GEOMETRY.unpack_from(payload)
            tokens = np.frombuffer(payload, dtype=self.dtype, offset=DINOV2_GEOMETRY.size).reshape(self.shape)
            if min(geometry[:2]) > 0 and geometry == letterbox_geometry(geometry[:2], DINOV2_CANVAS) and np.isfinite(tokens).all():
                _count(stats, self.kind + '_hits')
                return tokens, geometry
        _count(stats, self.kind + '_rejected')
        return None

    def write(self, identity, record, stats):
        tokens, geometry = record
        if tokens.shape != self.shape or not np.isfinite(tokens).all():
            raise ValueError('Некорректные токены DINOv2.')
        payload = DINOV2_GEOMETRY.pack(*geometry) + tokens.tobytes()
        content = self._checksum(identity, payload) + payload
        try:
            atomic_cache_write(self._path(identity), 'кеша токенов DINOv2', lambda stream: stream.write(content))
        except CacheOperationError as error:
            _count(stats, self.kind + '_write_errors')
            logger.warning('%s', error)
            return False
        _count(stats, self.kind + '_writes')
        return True

    def append(self, identity, record, *, persisted):
        tokens, geometry = record
        if self.ram_bytes >= self.record_bytes:
            self.entries.append(tokens)
            self.ram_bytes -= self.record_bytes
        elif persisted:
            self.entries.append(identity)
        else:
            raise OSError('Недостаточно памяти для токенов DINOv2, которые не удалось записать на диск.')
        self.coverages.append(patch_coverage(geometry))

    def batch(self, positions):
        tensors = []
        for position in positions:
            value = self.entries[position]
            if isinstance(value, str):
                record = self.read(value)
                if record is None:
                    raise ValueError('Кеш DINOv2 изменился во время работы. Повторите обработку.')
                value = record[0]
            tensors.append(value)
        return np.stack(tensors)


class FeatureCache:
    def __init__(self):
        self.directory = Path(os.environ.get('RGB_FEATURE_CACHE') or FEATURE_ROOT)
        self.lock = RLock()
        self._dinov2_lock = RLock()
        self._dinov2 = None

    def _file(self, group, identity):
        return self.directory / group / f'{identity}.json'

    @staticmethod
    def _read(path, stats, schema=SCHEMA):
        def read():
            with path.open('rb') as stream:
                return stream.read(MAX_ENTRY_BYTES + 1)

        try:
            raw = cache_io('чтение кеша признаков', read)
        except CacheOperationError as error:
            if isinstance(error.cause, FileNotFoundError):
                return _bundle(path, schema)
            raise
        try:
            if len(raw) > MAX_ENTRY_BYTES:
                raise ValueError('Превышен размер записи.')
            checksum, payload = raw.split(b'\n', 1)
            if sha256(payload).hexdigest().encode() != checksum:
                raise ValueError('Контрольная сумма не совпадает.')
            bundle = json.loads(payload)
            if (not isinstance(bundle, dict) or bundle.get('schema') != schema
                    or bundle.get('image') != path.stem or bundle.get('group') != path.parent.name
                    or not isinstance(bundle.get('entries'), dict)):
                raise ValueError('Схема записи не совпадает.')
            return bundle
        except (ValueError, OverflowError, RecursionError):
            _count(stats, 'feature_rejected')
            return _bundle(path, schema)

    def _write(self, path, bundle, stats):
        payload = _canonical(bundle)
        if len(payload) + 65 > MAX_ENTRY_BYTES:
            raise CacheOperationError('проверка кеша признаков',
                                      ValueError('Запись превышает допустимый размер.'))
        content = sha256(payload).hexdigest().encode() + b'\n' + payload
        try:
            atomic_cache_write(path, 'кеша признаков', lambda stream: stream.write(content))
            _count(stats, 'feature_writes')
            return True
        except CacheOperationError as error:
            logger.warning('%s · признаки доступны только в памяти', error)
            return False

    def dinov2_features(self, images, *, dtype, final=False, unfrozen_blocks=None, retain=True,
                        notify=None, stats=None):
        """Prepare both cache stages in one pass; final uses the canonical ten-block prefix."""
        import torch

        requested = unfrozen_blocks is not None
        unfrozen_blocks = 2 if unfrozen_blocks is None else unfrozen_blocks
        if final and unfrozen_blocks != 2:
            raise ValueError('Для финального кеша используется стандартный префикс из десяти блоков.')
        prefix = DinoTokens(self.directory, unfrozen_blocks, dtype)
        patches = DinoTokens(self.directory, 2, dtype, final=True) if final else None
        items = iter(images)
        active_model = None
        seen = 0
        with self._dinov2_lock:
            try:
                while entries := list(islice(items, DINOV2_PARTIAL_BATCH_SIZE)):
                    records, finals, pending = {}, {}, {}
                    for identity, decode in dict(entries).items():
                        output = patches.read(identity, stats) if patches else None
                        if output is not None:
                            finals[identity] = output, True
                        if not requested and output is not None:
                            continue
                        record = prefix.read(identity, stats)
                        if record is None:
                            pending[identity] = decode
                            _count(stats, prefix.kind + '_misses')
                        else:
                            records[identity] = record, True

                    suffix = [identity for identity, _ in dict(entries).items() if patches and identity not in finals]
                    if pending or suffix:
                        if self._dinov2 is None:
                            self._dinov2 = _load_dinov2()
                        processor, model = self._dinov2
                        if active_model is None:
                            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
                            active_model = model
                            model.to(device).eval()
                            blocks = dinov2_blocks(model)
                        with torch.inference_mode():
                            if pending:
                                pixels, geometry = dinov2_inputs(processor, [load() for load in pending.values()])
                                hidden = forward_dinov2_blocks(model.embeddings(pixels.to(device)),
                                                               blocks[:prefix.frozen_blocks])
                                encoded = hidden.float().cpu().numpy().astype(prefix.dtype)
                                for identity, tokens, box in zip(pending, encoded, geometry, strict=True):
                                    record = tokens, box
                                    records[identity] = record, prefix.write(identity, record, stats)
                            if suffix:
                                tensor = torch.from_numpy(np.stack([records[key][0][0] for key in suffix]))
                                hidden = forward_dinov2_blocks(tensor.to(device, dtype=torch.float32),
                                                               blocks[prefix.frozen_blocks:])
                                encoded = patch_tokens(model.layernorm(hidden)).float().cpu().numpy().astype(patches.dtype)
                                for identity, tokens in zip(suffix, encoded, strict=True):
                                    record = tokens, records[identity][0][1]
                                    finals[identity] = record, patches.write(identity, record, stats)

                    if retain:
                        for identity, _ in entries:
                            if requested:
                                record, saved = records[identity]
                                prefix.append(identity, record, persisted=saved)
                            if patches:
                                record, saved = finals[identity]
                                patches.append(identity, record, persisted=saved)
                    seen += len(entries)
                    if notify:
                        notify(seen)
            finally:
                if active_model is not None:
                    active_model.cpu()
        return patches, prefix if requested else None

    def base(self, image, identity, *, notify=None, stats=None):
        path = self._file('rgb', identity)
        base_key = _signature({'kind': 'rgb', 'columns': RGB_FEATURE_COLUMNS})
        notify = notify or (lambda _: None)
        with self.lock:
            bundle = self._read(path, stats)
            features = _fields(bundle['entries'].get(base_key), RGB_FEATURE_COLUMNS)
            if features is not None:
                _count(stats, 'feature_hits')
                notify(CACHE_STAGE)
                return features
            _count(stats, 'feature_misses')
            notify(EXTRACT_STAGE)
            features = _extract('базовых RGB-признаков', extract_rgb_features, image)
            bundle['entries'][base_key] = [features[column] for column in RGB_FEATURE_COLUMNS]
            self._write(path, bundle, stats)
            return features

    def prepare(self, identity, load_image, base, engine, key, specs=(), *, tensor=False,
                statistics=True, notify=None, stats=None):
        """Resolve requested components. A warm bundle needs only a depth file stat."""
        notify = notify or (lambda _: None)
        image = None

        def load():
            nonlocal image
            if image is None:
                image = load_image()
            return image

        def event(kind):
            _count(stats, 'depth_' + kind)
            if kind in DEPTH_STAGES:
                notify(DEPTH_STAGES[kind])

        colored = {spec['id']: spec['color_spec'] for spec in specs if 'color_spec' in spec}
        direct = {
            spec['id']: (spec, _signature({'method': spec['method'], 'columns': spec['features'],
                                           'parameters': spec.get('parameters')}))
            for spec in specs if 'color_spec' not in spec
        }
        rgb_path = self._file('rgb', identity)
        depth_path = self._file(key, identity)
        depth_key = _signature({'kind': 'depth-statistics', 'columns': DEPTH_STAT_COLUMNS})
        tensor_key = _signature({'kind': 'tensor', 'shape': TENSOR_SHAPE, 'dtype': 'uint8', 'channels': 'RGBD', 'mask': 'Letterbox rectangle v1'})

        with self.lock:
            rgb_bundle = self._read(rgb_path, stats) if colored else {'entries': {}}
            depth_bundle = self._read(depth_path, stats)
            reference = depth_bundle.get('depth')
            if reference is not None and not engine.reference_valid(key, reference):
                _count(stats, 'feature_rejected')
                reference = None
            if reference is None:
                depth_bundle = _bundle(depth_path)

            color_values, representations, missing_colors, missing_direct = {}, {}, {}, {}
            for spec_id, spec in colored.items():
                if spec['id'] == 'rgb_hard':
                    color_values[spec_id] = base
                    continue
                signature = _signature(spec)
                found = _fields(rgb_bundle['entries'].get(signature), spec['features'])
                if found is None:
                    missing_colors[spec_id] = (spec, signature)
                else:
                    color_values[spec_id] = found
            for spec_id, (spec, signature) in direct.items():
                found = _fields(depth_bundle['entries'].get(signature), spec['features'])
                if found is None:
                    missing_direct[spec_id] = (spec, signature)
                else:
                    representations[spec_id] = found

            needs_stats = statistics or bool(colored)
            fields = _fields(depth_bundle['entries'].get(depth_key), DEPTH_STAT_COLUMNS) if needs_stats else None
            inputs = _tensor(depth_bundle['entries'].get(tensor_key)) if tensor else None
            needs_depth = bool(missing_direct or (needs_stats and fields is None) or (tensor and inputs is None))
            hits = (sum(colored[spec_id]['id'] != 'rgb_hard' for spec_id in color_values)
                    + len(representations) + int(fields is not None) + int(inputs is not None))
            if hits:
                _count(stats, 'feature_hits', hits)
                notify(CACHE_STAGE)

            if missing_colors:
                notify(EXTRACT_STAGE)
                _count(stats, 'feature_misses', len(missing_colors))
                result = _extract('цветовых представлений', extract_colors,
                                  load(), [spec for spec, _ in missing_colors.values()], base)
                for spec_id, (spec, signature) in missing_colors.items():
                    values = result[spec['id']]
                    color_values[spec_id] = values
                    rgb_bundle['entries'][signature] = [values[column] for column in spec['features']]
                self._write(rgb_path, rgb_bundle, stats)

            if needs_depth:
                depth, _, active = engine.get_with_reference(load(), key, event=event)
                # A different map invalidates the entire depth-dependent bundle.
                if active != reference:
                    depth_bundle = _bundle(depth_path)
                    fields = inputs = None
                    missing_direct = direct
                notify(EXTRACT_STAGE)
                if missing_direct or (needs_stats and fields is None):
                    rgb, values = _extract('совмещённых RGBD-пикселей', aligned_pixels, load(), depth)
                    if needs_stats and fields is None:
                        fields = _extract('статистик глубины', depth_statistics, rgb, values)
                        depth_bundle['entries'][depth_key] = [fields[column] for column in DEPTH_STAT_COLUMNS]
                        _count(stats, 'feature_misses')
                    for spec_id, (spec, signature) in missing_direct.items():
                        data = _extract(spec['label'], rgbd_features, rgb, values, spec['method'])
                        depth_bundle['entries'][signature] = [data[column] for column in spec['features']]
                        representations[spec_id] = data
                        _count(stats, 'feature_misses')
                if tensor and inputs is None:
                    inputs = _extract('RGBD-тензора', image_tensor, load(), depth)
                    depth_bundle['entries'][tensor_key] = base64.b64encode(inputs[0].tobytes()+inputs[1].tobytes()).decode('ascii')
                    _count(stats, 'feature_misses')
                if active is not None:
                    depth_bundle['depth'] = active
                    self._write(depth_path, depth_bundle, stats)

            for spec_id, color in color_values.items():
                representations[spec_id] = {**color, **fields}
            return fields if statistics else {}, representations, inputs
