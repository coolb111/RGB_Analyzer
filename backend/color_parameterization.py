"""Colour mappings and the shared research/inference extraction path."""
from functools import lru_cache

import numpy as np

from .rgb_features import (RGB_DELTA, _safe_resize, extract_rgb_features,
                           rgb_metadata, rgb_soft_overrides)

QUANTILES = (.1, .25, .75, .9)


COLOR_FEATURE_COLUMNS = [f't_hist_{i:02d}' for i in range(32)] + [
    't_mean', 't_std', 't_median', 't_q10', 't_q25', 't_q75', 't_q90', 't_entropy']


MOMENT_COLUMNS = COLOR_FEATURE_COLUMNS[-8:-1]


def continuous_statistics(values):
    return dict(zip(MOMENT_COLUMNS, [float(values.mean()), float(values.std()),
                    float(np.median(values)), *map(float, np.quantile(values, QUANTILES))]))


def distribution_features(values, bins=32, upper=1.0):
    histogram, _ = np.histogram(values, bins=bins, range=(0, upper))
    probabilities = histogram.astype(np.float64) / values.size
    positive = probabilities[probabilities > 0]
    entropy = float(-np.sum(positive * np.log2(positive)) / np.log2(bins))
    return {**dict(zip([f't_hist_{i:02d}' for i in range(bins)], map(float, probabilities))),
            **continuous_statistics(values), 't_entropy': entropy}


LINEAR_WEIGHTS = (.2126, .7152, .0722)


BEZIER_POINTS = ((0., 0., 0.), (1/3, 5/12, 1/3), (2/3, 7/12, 2/3), (1., 1., 1.))


BISECTION_ITERATIONS = 32


BLOCK_SIZE = 16384


@lru_cache(maxsize=1)
def _bezier_lookup():
    """A global minimum, not a coarse curve sample; <= 1 MiB persistent lookup.

    Half the squared-distance second derivative is
    2+g'(t)^2+(g(t)-G)*g''(t) >= 2+.875²-1.5 > 0 on the cube.
    Thus the objective is strictly convex. Its unique minimiser depends only
    on R+B and G; monotone derivative bisection bounds t error by 2**-33.
    The declared tie convention is smallest t (there are no ties for this curve).
    """
    table = np.empty(511*256, dtype=np.float64)
    for start in range(0, table.size, BLOCK_SIZE):
        indices = np.arange(start, min(start+BLOCK_SIZE, table.size))
        rb, green = (indices // 256) / 255., (indices % 256) / 255.
        low, high = np.zeros(indices.size), np.ones(indices.size)
        for _ in range(BISECTION_ITERATIONS):
            t = (low+high)/2
            g = 1.25*t - .75*t*t + .5*t*t*t
            derivative = 2*t-rb+(g-green)*(1.25-1.5*t+1.5*t*t)
            high = np.where(derivative >= 0, t, high)
            low = np.where(derivative < 0, t, low)
        table[start:start+indices.size] = (low+high)/2
    table[0], table[-1] = 0., 1.
    table = table.reshape(511, 256)
    table.flags.writeable = False
    return table


def morton_batch(points, bits=8):
    """Interleave coordinates along the last axis, with the scalar encoder's ordering."""
    values = np.asarray(points, dtype=np.uint64)
    dimensions = values.shape[-1]
    code = np.zeros(values.shape[:-1], dtype=np.uint64)
    for bit in range(bits):
        for axis in range(dimensions):
            code |= ((values[..., axis] >> bit) & 1) << (bit*dimensions+axis)
    return code


def _hilbert_exchange(values, axis, bit):
    mask = bit-1
    invert = (values[..., axis] & bit) != 0
    exchange = np.where(invert, 0, (values[..., 0] ^ values[..., axis]) & mask)
    values[..., 0] ^= np.where(invert, mask, exchange)
    values[..., axis] ^= exchange


def hilbert_encode(points, bits=8):
    """Skilling's Hilbert transpose, vectorized over all points."""
    points = np.asarray(points)
    if (points.ndim == 0 or not 2 <= points.shape[-1] <= 4 or not 1 <= bits <= 16
            or points.dtype.kind not in 'iu' or np.any(points < 0) or np.any(points >= 2**bits)):
        raise ValueError('Гильберт: ожидаются целые координаты на 2–4 осях в пределах разрядности.')
    values = points.astype(np.uint64)
    dimensions = values.shape[-1]
    for shift in range(bits-1, 0, -1):
        for axis in range(dimensions):
            _hilbert_exchange(values, axis, 1 << shift)
    for axis in range(1, dimensions):
        values[..., axis] ^= values[..., axis-1]
    tail = values[..., -1]
    correction = np.zeros_like(tail)
    for shift in range(bits-1, 0, -1):
        bit = 1 << shift
        correction ^= np.where((tail & bit) != 0, bit-1, 0).astype(np.uint64)
    values ^= correction[..., None]
    return morton_batch(values[..., ::-1], bits)


def angular_coordinates(rgb):
    """Undefined azimuth on the B axis and inclination at black use zero."""
    r, g, b = np.moveaxis(np.asarray(rgb, dtype=np.float64)/255, -1, 0)
    radius = np.hypot(r, g)
    azimuth = np.arctan2(g, r)/(np.pi/2)
    inclination = np.arctan2(radius, b)/(np.pi/2)
    return radius/np.sqrt(2), azimuth, b, inclination


HELIX_RADIUS = .35


def helix_parameter(rgb, turns):
    """Find minima on all convex intervals of squared distance, plus endpoints."""
    r, g, b = np.moveaxis(np.asarray(rgb, dtype=np.float64)/255, -1, 0)
    x, y = r-.5, g-.5
    omega = 2*np.pi*turns
    amplitude = HELIX_RADIUS*np.hypot(x, y)
    angle = np.arctan2(y, x)
    curvature = amplitude*omega**2
    half_width = np.arccos(-1/np.maximum(1, curvature))
    def distance(t):
        return (t-b)**2 - 2*amplitude*np.cos(omega*t-angle)
    best = np.where(distance(0) <= distance(1), 0., 1.)
    error = distance(best)
    for k in range(-1, turns+2):
        center = angle+2*np.pi*k
        low = np.clip((center-half_width)/omega, 0, 1)
        high = np.clip((center+half_width)/omega, 0, 1)
        if k == 0:
            low, high = np.where(curvature <= 1, 0, low), np.where(curvature <= 1, 1, high)
        for _ in range(22):
            t = (low+high)/2
            right = t-b + amplitude*omega*np.sin(omega*t-angle) >= 0
            low, high = np.where(right, low, t), np.where(right, t, high)
        t = (low+high)/2
        value = distance(t)
        better = (value < error) | ((value == error) & (t < best))
        best, error = np.where(better, t, best), np.where(better, value, error)
    return best


COMPONENTS = {'polar': ('rho', 'theta'),
              'cylindrical': ('rho', 'theta', 'b'), 'spherical_angles': ('theta', 'phi')}
MAPPINGS = {'polar': 'Полярные координаты',
                'cylindrical': 'Цилиндрические координаты', 'spherical_angles': 'Сферические углы',
                **{f'helix_{n}': f'Винтовая кривая · {n}' for n in (1, 2, 4)}}


def component_distributions(rgb, components):
    parts = dict(zip(('rho', 'theta', 'b', 'phi'), angular_coordinates(rgb)))
    return {component: distribution_features(parts[component].ravel()) for component in components}


def mapping_features(rgb, method, *, components=None, distributions=None):
    if components:
        parts = distributions if distributions is not None else component_distributions(rgb, components)
        return {f'{component}_{name}': value for component in components
                for name, value in parts[component].items()}
    values = point_coordinates(rgb, method)
    return distribution_features(values)


def rgbd_features(rgb, depth, method):
    if method == 'rgbd_distance':
        values = np.sqrt(np.square(rgb.astype(np.float64)/255).sum(axis=-1)+depth**2)/2
    else:
        quantized = np.dstack((rgb, np.rint(depth*255).astype(np.uint8)))
        indices = hilbert_encode(quantized) if method == 'rgbd_hilbert' else morton_batch(quantized)
        values = indices.astype(np.float64)/(2**32-1)
    return distribution_features(values.ravel())


def point_coordinates(rgb, method):
    values = np.asarray(rgb)
    if values.dtype != np.uint8 or values.ndim < 1 or values.shape[-1] != 3 or not values.size:
        raise ValueError('Нужен непустой массив RGB8 с последней осью 3.')
    pixels = values.reshape(-1, 3)
    if method.startswith('helix_'):
        return helix_parameter(pixels, int(method.rsplit('_', 1)[1]))
    if method == 'linear':
        return (pixels.astype(np.float64) / 255.) @ np.array(LINEAR_WEIGHTS)
    if method == 'bezier':
        return _bezier_lookup()[pixels[:, 0].astype(np.int16)+pixels[:, 2], pixels[:, 1]]
    raise ValueError(f'Неизвестное отображение: {method}')


def mapping_metadata(method):
    common = {'t_range': [0., 1.], 'aggregation_reversible': False}
    if method == 'linear':
        return dict(common, formula='t = 0.2126r + 0.7152g + 0.0722b',
                    weights=list(LINEAR_WEIGHTS), point_mapping='continuous, noninjective; onto [0,1] on real RGB cube')
    if method == 'bezier':
        return dict(common, formula='t* = argmin₀≤t≤₁ ||p−(t,1.25t−0.75t²+0.5t³,t)||²',
                    control_points=[list(p) for p in BEZIER_POINTS], iterations=BISECTION_ITERATIONS,
                    block_size=BLOCK_SIZE, tie_rule='smallest t',
                    global_minimum='strictly convex squared distance on the RGB cube',
                    point_mapping='projection noninjective; curve injective, invertible only on curve; not onto RGB cube')
    raise ValueError(method)


def specifications():
    """Colour components and fixed parameters used by the RGBD representations."""
    rgb = rgb_metadata()
    soft = 'w₊(x,T,δ)=clip((x−T+δ)/(2δ),0,1); w₋=1−w₊; conjunction=min'
    entries = []
    for method, label, parameters, description in [
        ('rgb_hard', 'RGB · жёсткие пороги', rgb,
         'RGB: 35 исходных признаков. Яркость <70 и >185, средний диапазон 85–175; разброс >78 и <26; преобладание канала +8; энтропия 16 интервалов, палитра 8 уровней на канал.'),
        ('rgb_soft', 'RGB · мягкие пороги', dict(rgb, delta=RGB_DELTA, soft_formula=soft),
         'RGB: 35 признаков; восемь пороговых долей сглажены кусочно-линейной функцией с δ=8. Пороги яркости 70/185 и 85–175, разброса 78/26, преобладания канала +8; остальные статистики сохранены.'),
    ]:
        entries.append({'id': method, 'family': 'heuristic', 'label': label, 'features': list(rgb['features']),
                        'formula': soft if method == 'rgb_soft' else 'original RGB-35 statistics',
                        'parameters': parameters, 'description': description})
    for method, label in [('linear', 'Линейная проекция'), ('bezier', 'Проекция на Безье')]:
        mapping = mapping_metadata(method)
        entries.append({'id': method, 'family': 'color_parameterization',
                        'label': label,
                        'mapping': method, 'features': COLOR_FEATURE_COLUMNS, 'formula': mapping['formula'],
                        'parameters': dict(mapping, max_image_side=700)})
    for method, label in MAPPINGS.items():
        components = COMPONENTS.get(method)
        if components:
            features = [f'{part}_{name}' for part in components for name in COLOR_FEATURE_COLUMNS]
            description = f'{len(components)} компоненты, по 40 статистик на компоненту.'
        else:
            features = COLOR_FEATURE_COLUMNS
            description = 'Параметр ближайшей точки на винтовой кривой внутри RGB-куба.'
        entries.append({'id': method, 'family': 'color_parameterization', 'label': label, 'mapping': method,
                        'features': features, 'description': description,
                        'parameters': {'max_image_side': 160 if method.startswith('helix_') else 700}})
    return entries


def extract_representation(image, spec, base_features=None, *, rgb=None, components=None):
    method = spec['id']
    if rgb is None or method.startswith('helix_'):
        rgb = np.asarray(_safe_resize(image, spec.get('parameters', {}).get('max_image_side', 700)))
    if method in ('rgb_hard', 'rgb_soft'):
        base = base_features if base_features is not None else extract_rgb_features(image)
        return {**base, **rgb_soft_overrides(rgb)} if method == 'rgb_soft' else base
    return mapping_features(rgb, spec['mapping'], components=COMPONENTS.get(method), distributions=components)


def extract_colors(image, specs, base):
    if not specs:
        return {}
    rgb = np.asarray(_safe_resize(image))
    axes = tuple(dict.fromkeys(axis for spec in specs for axis in COMPONENTS.get(spec['id'], ())))
    components = component_distributions(rgb, axes) if axes else None
    return {spec['id']: extract_representation(image, spec, base, rgb=rgb, components=components) for spec in specs}
