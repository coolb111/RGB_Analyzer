"""RGBD and tabular neural architectures, training and inference."""
import logging
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from itertools import islice
from math import ceil, gcd, log, prod
from threading import Lock
from time import perf_counter

import numpy as np

from .auto_training import MIN_DELTA, MIN_STEPS, PATIENCE, SEED, ValidationStop, fit_boosting, mae_point, metric_table, subset
from .dataset import TARGETS, TIME_COLUMN
from .depth import DEFAULT_DEPTH, DEPTH_MODELS, DEPTH_STAT_COLUMNS, SIZE, depth_metadata
from .features import (DINOV2_BLOCKS, DINOV2_MODEL, DINOV2_PARAMETERS, DINOV2_PARTIAL_BATCH_SIZE, DINOV2_REVISION, DINOV2_WIDTH,
                       DINOV2_CANVAS, DINOV2_GRID, DINOV2_PATCH_SHAPE, DINOV2_RGB_COLUMNS, patch_tokens,
                       DinoTokens, _available_ram, _dinov2_schema, _load_dinov2_model, dinov2_blocks, dinov2_partial_dtype,
                       forward_dinov2_blocks)
from .manual_experiments import build_preprocessing, validate_parameter

try:
    import torch
    from torch import nn
    from torch.utils.checkpoint import checkpoint
    from torch.utils.data import DataLoader
except Exception as error:
    torch = nn = None
    logging.getLogger(__name__).warning('PyTorch unavailable: %s', error)

logger = logging.getLogger(__name__)
CALIBRATION_FRACTION = .2
CATBOOST_PARAMETERS = {
    'iterations': 60, 'depth': 2, 'learning_rate': .05, 'l2_leaf_reg': 3,
    'loss_function': 'MAE', 'random_seed': SEED, 'verbose': False,
    'allow_writing_files': False, 'allow_const_label': True, 'thread_count': 1,
}
GRADIENT_PARAMETERS = {'n_estimators': 60, 'learning_rate': .05, 'max_depth': 2, 'loss': 'absolute_error', 'random_state': SEED}
UNAVAILABLE = 'Библиотека нейросетей недоступна. Установите зависимости backend и перезапустите сервер.'
TRAINING_FIELDS = {
    'optimizer': ('adamw', 'enum', ['adamw', 'adam', 'sgd', 'momentum'], None, 'Оптимизатор; AdamW по умолчанию'),
    'learning_rate': (.001, 'number', 0, None, 'Шаг оптимизатора'),
    'batch_size': (32, 'integer', 1, None, 'Количество участников в батче'),
    'weight_decay': (.0001, 'number', 0, None, 'Коэффициент weight decay'),
    'seed': (SEED, 'integer', 0, 2**64 - 1, 'Seed весов и батчей'),
    'max_epochs': (50, 'integer', 1, None, 'Максимальное число эпох'),
    'min_epochs': (MIN_STEPS, 'integer', 1, None, 'Число эпох до начала отсчёта patience'),
    'early_stopping': (True, 'boolean', None, None, 'Останавливать обучение по Validation MAE'),
    'patience': (PATIENCE, 'integer', 1, None, 'Число эпох без существенного улучшения'),
    'min_delta': (MIN_DELTA, 'number', 0., None, 'Существенное улучшение Validation MAE в пунктах OCEAN'),
}
# Layer fields hold the default and the inclusive bounds.
MLP_LAYERS = {
    'Linear': {'out_features': (64, 1, None)}, 'ReLU': {}, 'Tanh': {}, 'Sigmoid': {},
    'Dropout': {'p': (.2, 0, 1)}, 'BatchNorm1d': {},
}
CNN_LAYERS = {
    'Conv2d': {'out_channels': (16, 1, None), 'kernel_size': (3, 1, None),
               'stride': (1, 1, None), 'padding': (1, 0, None)},
    'MaxPool2d': {'kernel_size': (2, 1, None), 'stride': (2, 1, None)},
    'AvgPool2d': {'kernel_size': (2, 1, None), 'stride': (2, 1, None)},
    **MLP_LAYERS, 'Dropout2d': MLP_LAYERS['Dropout'], 'BatchNorm2d': {},
    'AdaptiveAvgPool2d': {'output_size': (1, 1, None)}, 'Flatten': {},
}
TEMPORAL_MODEL = 'LSTM'
HISTORY_TIME = {'field': TIME_COLUMN, 'unit': 'seconds', 'order': 'descending', 'tie_break': 'photo_name'}
TRANSFORMER_CNN = 'CNN + Transformer Encoder'
TRANSFORMER_DECODER = 'DINOv2 + Transformer Encoder-Decoder'
TRANSFORMER_TUNED = 'Fine-tuned DINOv2 + Transformer Encoder-Decoder'
TRANSFORMER_DINO_ENCODER = 'DINOv2 + Transformer Encoder'
TRANSFORMER_MULTI = 'Multi-Feature Transformer'
TRANSFORMER_COMPACT = 'Compact Multi-Feature Transformer'
MULTI_MODELS = (TRANSFORMER_MULTI, TRANSFORMER_COMPACT)
DINOV2_MODELS = (TRANSFORMER_DINO_ENCODER, TRANSFORMER_DECODER, *MULTI_MODELS)
TRANSFORMER_MODELS = (TRANSFORMER_CNN, TRANSFORMER_DINO_ENCODER, TRANSFORMER_DECODER,
                      TRANSFORMER_TUNED, *MULTI_MODELS)
DECODER_MODELS = (TRANSFORMER_DECODER, TRANSFORMER_TUNED, *MULTI_MODELS)
SEQUENCE_MODELS = (TEMPORAL_MODEL, *TRANSFORMER_MODELS)
IMAGE_MODELS = ('CNN', TEMPORAL_MODEL, *TRANSFORMER_MODELS)
# Parameter count of one ViT-S block at DINOV2_REVISION, used for offline previews.
DINOV2_BLOCK_PARAMETERS = 1_775_232
IMAGE_INPUT = (4, SIZE, SIZE)
IMAGE_PREPROCESSING = 'aligned-rgbd-letterbox-mask-v1'
LETTERBOX = {'rgbd': [SIZE, SIZE], 'rgbd_padding': 0, 'placement': 'center', 'resampling': 'bilinear'}
DINO_LETTERBOX = {**LETTERBOX, 'dinov2': list(DINOV2_CANVAS), 'dinov2_padding': 'processor_rgb_mean',
                  'patch_grid': [DINOV2_GRID, DINOV2_GRID]}
DINO_BRANCHES = ('visual', 'rgb', 'depth_cnn', 'depth_stats')
TEMPORAL_INPUTS = ('use_diff_date', 'time_gaps')
NEURAL_MODELS = (*IMAGE_MODELS, 'MLP')
IMAGE_FIELDS = {
    'depth_source': (DEFAULT_DEPTH, 'enum', list(DEPTH_MODELS), None, 'Источник глубины для RGBD 4×50×50'),
    'flip': (0., 'number', 0, 1, 'Вероятность горизонтального отражения'),
    'rotation': (0., 'number', 0, None, 'Максимальный поворот в градусах'),
    'shift': (0., 'number', 0, None, 'Доля сдвига от размера изображения'),
    'zoom': (0., 'number', 0, 1, 'Относительное изменение масштаба', 'exclusive_max'),
    'noise': (0., 'number', 0, None, 'Стандартное отклонение RGB-шума'),
    'brightness': (.08, 'number', 0, None, 'Максимальное изменение яркости RGB'),
    'contrast': (.1, 'number', 0, 1, 'Максимальное изменение контраста RGB'),
    'saturation': (.1, 'number', 0, 1, 'Максимальное изменение насыщенности RGB'),
    'brightness_enabled': (False, 'boolean', None, None, 'Менять яркость RGB'),
    'contrast_enabled': (False, 'boolean', None, None, 'Менять контраст RGB'),
    'saturation_enabled': (False, 'boolean', None, None, 'Менять насыщенность RGB'),
}
HEADS = ( 'linear', 'features_gradient', 'features_catboost', 'residual_gradient', 'residual_catboost')
HEAD_FIELDS = {'head': ('linear', 'enum', list(HEADS), None, 'Решающая голова CNN')}
TEMPORAL_FIELDS = {
    'hidden_size': (64, 'integer', 1, None, 'Размер скрытого состояния'),
    'num_layers': (1, 'integer', 1, None, 'Количество рекуррентных слоёв'),
    'bidirectional': (False, 'boolean', None, None, 'Два направления обхода'),
    'dropout': (0., 'number', 0, 1, 'Dropout между рекуррентными слоями и перед Linear'),
    'encoder_pool': (2, 'integer', 1, None, 'Сторона выхода адаптивного CNN-пулинга'),
    'time_gaps': (False, 'boolean', None, None, 'Добавлять log1p разности соседних diff_date в секундах'),
}


TRANSFORMER_FIELDS = {
    'd_model': (128, 'integer', 1, None, 'Размерность пространства Transformer'),
    'nhead': (4, 'integer', 1, None, 'Число голов Attention'),
    'encoder_layers': (2, 'integer', 1, None, 'Число слоёв Transformer Encoder'),
    'dim_feedforward': (256, 'integer', 1, None, 'Размер скрытого слоя Feed Forward'),
    'dropout': (.1, 'number', 0, 1, 'Dropout в слоях Transformer'),
    'time_gaps': (True, *TEMPORAL_FIELDS['time_gaps'][1:]),
    'use_diff_date': (True, 'boolean', None, None, 'Добавлять log1p(diff_date)'),
    'position_encoding': (True, 'boolean', None, None, 'Использовать позиции фотографий и пространственных токенов'),
}
DECODER_FIELDS = {'decoder_layers': (1, 'integer', 1, None, 'Число слоёв Transformer Decoder')}
DINO_FIELDS = {
    'visual': (True, 'boolean', None, None, 'Использовать patch-токены DINOv2'),
    'rgb': (True, 'boolean', None, None, 'Использовать вектор цветовых признаков RGB'),
    'depth_cnn': (True, 'boolean', None, None, 'Использовать CNN карты глубины'),
    'depth_stats': (True, 'boolean', None, None, 'Использовать статистики глубины'),
    'pool_queries': (1, 'integer', 1, None, 'Число обучаемых запросов Attention Pooling на группу'),
    'rgb_width': (32, 'integer', 1, None, 'Ширина скрытого слоя RGB-проекции'),
    'depth_width': (32, 'integer', 1, None, 'Ширина скрытого слоя проекции статистик глубины'),
    'depth_base_channels': (8, 'integer', 1, None, 'Каналы первой свёртки глубины'),
    'depth_channels': (16, 'integer', 1, None, 'Каналы второй свёртки глубины'),
    'depth_pool': (4, 'integer', 1, None, 'Сторона пространственной сетки CNN глубины'),
}
DINO_AUTOMATIC = {
    'visual': True, 'rgb': True, 'depth_cnn': True, 'depth_stats': True, 'pool_queries': 1,
    'rgb_width': 32, 'depth_width': 32, 'depth_base_channels': 8, 'depth_channels': 16, 'depth_pool': 4,
}
COMPACT_AUTOMATIC = {'d_model': 64, 'nhead': 4, 'encoder_layers': 1, 'decoder_layers': 1,
                     'dim_feedforward': 128, 'dropout': .2, 'weight_decay': .001}



def training_fields(model):
    if model == 'CNN':
        return {**TRAINING_FIELDS, **IMAGE_FIELDS, **HEAD_FIELDS}
    if model not in IMAGE_MODELS:
        return TRAINING_FIELDS
    fields = {**TRAINING_FIELDS, 'depth_source': IMAGE_FIELDS['depth_source']}
    if model == TEMPORAL_MODEL:
        return {**fields, **TEMPORAL_FIELDS}
    fields.update(TRANSFORMER_FIELDS)
    if model != TRANSFORMER_CNN:
        fields.update(DINO_FIELDS)
    if model in DECODER_MODELS:
        fields.update(DECODER_FIELDS)
    if model == TRANSFORMER_COMPACT:
        for name, value in COMPACT_AUTOMATIC.items():
            fields[name] = (value, *fields[name][1:])
    if model == TRANSFORMER_TUNED:
        fields.update(
            optimizer=('adamw', 'enum', ['adamw'], None, 'AdamW с двумя группами параметров'),
            batch_size=(8, 'integer', 1, None, 'Количество участников в микробатче'),
            max_epochs=(15, *TRAINING_FIELDS['max_epochs'][1:]),
            min_epochs=(5, *TRAINING_FIELDS['min_epochs'][1:]),
            patience=(5, *TRAINING_FIELDS['patience'][1:]),
            unfrozen_blocks=(2, 'integer', 0, DINOV2_BLOCKS, 'Количество последних обучаемых блоков DINOv2'),
            visual_learning_rate=(.00001, 'number', 0, None, 'Шаг оптимизатора для блоков DINOv2'),
            accumulation_steps=(4, 'integer', 1, None, 'Число микробатчей на шаг AdamW'),
        )
    return fields


def boosting_configuration(parameters: dict) -> dict | None:
    head = parameters['head']
    if head == 'linear':
        return None
    mode, estimator = head.split('_', 1)
    catboost = estimator == 'catboost'
    return {
        'mode': mode,
        'estimator': 'CatBoostRegressor' if catboost else 'GradientBoostingRegressor',
        'parameters': CATBOOST_PARAMETERS.copy() if catboost else GRADIENT_PARAMETERS.copy(),
        'calibration_fraction': CALIBRATION_FRACTION,
    }


MLP_LAYERS_DEFAULT = [{'type': 'Linear', 'out_features': 64}, {'type': 'ReLU'}]
CNN_ENCODER_POOL = 2
CNN_SPATIAL_LAYERS = [
    {'type': 'Conv2d', 'out_channels': 16, 'kernel_size': 3, 'stride': 1, 'padding': 1},
    {'type': 'ReLU'}, {'type': 'MaxPool2d', 'kernel_size': 2, 'stride': 2},
    {'type': 'Conv2d', 'out_channels': 32, 'kernel_size': 3, 'stride': 1, 'padding': 1},
    {'type': 'ReLU'}, {'type': 'MaxPool2d', 'kernel_size': 2, 'stride': 2},
]
CNN_LAYERS_DEFAULT = [
    *CNN_SPATIAL_LAYERS, {'type': 'AdaptiveAvgPool2d', 'output_size': 2},
    {'type': 'Flatten'}, {'type': 'Dropout', 'p': .1},
]


def require_history_time(value):
    if value != HISTORY_TIME:
        raise ValueError('У модели или эксперимента другая временная схема. Запустите новое обучение с diff_date в секундах.')


def catalog(model: str) -> dict:
    editor = {'name': model, 'parameters': training_fields(model),
              'available': torch is not None, 'reason': UNAVAILABLE if torch is None else None,
              'kind': 'tabular-network' if model == 'MLP' else 'image'}
    if model == 'MLP':
        editor.update(layer_fields=MLP_LAYERS, default_layers=MLP_LAYERS_DEFAULT)
    elif model == 'CNN':
        editor.update(layer_fields=CNN_LAYERS, default_layers=[layer.copy() for layer in CNN_LAYERS_DEFAULT])
    elif model in SEQUENCE_MODELS:
        editor['history_time'] = HISTORY_TIME.copy()
    return editor


def normalize_manual(config: dict, *, spec: dict | None = None) -> dict:
    if torch is None:
        raise ValueError(UNAVAILABLE)
    if not isinstance(config, dict) or set(config) - {'model', 'layers', 'parameters', 'preprocessing', 'representation', 'history_time'}:
        raise ValueError('Некорректные настройки нейросети.')
    model = config.get('model')
    raw = config.get('parameters')
    if model not in NEURAL_MODELS or not isinstance(raw, dict) or (model == 'MLP') != (spec is not None):
        raise ValueError('Некорректные настройки нейросети.')
    if model in SEQUENCE_MODELS:
        require_history_time(config.get('history_time'))
    fields = training_fields(model)
    if set(raw) - fields.keys():
        raise ValueError('Некорректные параметры конструктора.')
    if model == TEMPORAL_MODEL and raw.get('encoder_pool') in ('1', '2'):
        # Saved experiments used two string options for this parameter.
        raw = {**raw, 'encoder_pool': int(raw['encoder_pool'])}
    parameters = {key: validate_parameter(key, raw.get(key, default), kind, lower, upper, *options)
                  for key, (default, kind, lower, upper, _, *options) in fields.items()}
    layers = config.get('layers', [])
    if not isinstance(layers, list) or (model not in ('CNN', 'MLP') and layers):
        raise ValueError('Список скрытых слоёв доступен для MLP и CNN.')
    settings = {'model': model, 'parameters': parameters, 'layers': layers}
    if model in TRANSFORMER_MODELS and parameters['d_model'] % parameters['nhead']:
        raise ValueError('d_model должен делиться на nhead без остатка.')
    if model in (*DINOV2_MODELS, TRANSFORMER_TUNED) and not any(parameters[key] for key in (*DINO_BRANCHES, *TEMPORAL_INPUTS)):
        raise ValueError('Оставьте хотя бы один источник признаков.')
    if model in SEQUENCE_MODELS:
        settings['history_time'] = HISTORY_TIME.copy()
    if spec is not None:
        _, prep = build_preprocessing(config, model, spec)
        settings.update(preprocessing=prep, representation=spec['id'])
    else:
        settings['depth'] = depth_metadata(parameters['depth_source'])
        settings['image_preprocessing'] = IMAGE_PREPROCESSING
        settings['letterbox'] = LETTERBOX.copy()
        if model in (*DINOV2_MODELS, TRANSFORMER_TUNED):
            settings['letterbox'] = DINO_LETTERBOX.copy()
            settings['target_columns'] = TARGETS.copy()
            settings['visual_encoder'] = {'model': DINOV2_MODEL, 'revision': DINOV2_REVISION,
                                          'preprocessing': _dinov2_schema(), 'dtype': dinov2_partial_dtype()}
        if model == 'CNN':
            correction = boosting_configuration(parameters)
            if correction:
                settings['boosting'] = correction
    return settings


def automatic_networks() -> tuple:
    # Study presets supply every parameter independently of the laboratory's form defaults.
    training = {
        'optimizer': 'adamw', 'learning_rate': .001, 'batch_size': 32, 'weight_decay': .0001,
        'seed': SEED, 'max_epochs': 50, 'min_epochs': MIN_STEPS, 'early_stopping': True,
        'patience': PATIENCE, 'min_delta': MIN_DELTA, 'depth_source': DEFAULT_DEPTH,
    }
    cnn = {
        **training, 'flip': .5, 'rotation': 8., 'shift': 0., 'zoom': 0., 'noise': 0.,
        'brightness': .08, 'contrast': .1, 'saturation': .1,
        'brightness_enabled': False, 'contrast_enabled': False, 'saturation_enabled': False,
    }
    lstm = {
        **training, 'hidden_size': 64, 'num_layers': 1, 'bidirectional': False,
        'dropout': 0., 'encoder_pool': CNN_ENCODER_POOL, 'time_gaps': False,
    }
    encoder = {
        **training, 'd_model': 128, 'nhead': 4, 'encoder_layers': 2,
        'dim_feedforward': 256, 'dropout': .1, 'time_gaps': True,
        'use_diff_date': True, 'position_encoding': True,
    }
    visual_encoder = {**encoder, **DINO_AUTOMATIC}
    decoder = {**visual_encoder, 'decoder_layers': 1}
    tuned = {
        **decoder, 'batch_size': 8, 'max_epochs': 5, 'min_epochs': 2, 'patience': 2,
        'unfrozen_blocks': 2, 'visual_learning_rate': .00001, 'accumulation_steps': 4,
    }
    transformers = {
        TRANSFORMER_CNN: encoder, TRANSFORMER_DINO_ENCODER: visual_encoder, TRANSFORMER_DECODER: decoder,
        TRANSFORMER_TUNED: tuned, TRANSFORMER_MULTI: decoder, TRANSFORMER_COMPACT: {**decoder, **COMPACT_AUTOMATIC},
    }
    return (
        *((label, 'cnn', {'model': 'CNN', 'layers': [layer.copy() for layer in CNN_LAYERS_DEFAULT],
                          'parameters': {**cnn, 'head': head}})
          for label, head in (('CNN', 'linear'), ('CNN + CatBoost', 'residual_catboost'))),
        ('LSTM', 'lstm', {'model': TEMPORAL_MODEL, 'parameters': lstm, 'history_time': HISTORY_TIME.copy()}),
        ('Двунаправленная LSTM', 'lstm', {'model': TEMPORAL_MODEL,
            'parameters': {**lstm, 'bidirectional': True, 'num_layers': 2, 'dropout': .1, 'time_gaps': True},
            'history_time': HISTORY_TIME.copy()}),
        *((model, 'transformer', {'model': model, 'parameters': transformers[model].copy(),
                                  **({'history_time': HISTORY_TIME.copy()} if model in SEQUENCE_MODELS else {})})
          for model in TRANSFORMER_MODELS),
    )


def layer_plan(layers, input_shape):
    """Validate shapes and count parameters before allocating modules."""
    if min(input_shape) < 1:
        raise ValueError('Предобработка не оставила входных признаков.')
    fields = CNN_LAYERS if len(input_shape) == 3 else MLP_LAYERS
    plan, shape, parameters = [], tuple(input_shape), 0
    positions = []
    receptive, stride = 1, 1
    accept = {
        'Conv2d': 3, 'MaxPool2d': 3, 'AvgPool2d': 3, 'AdaptiveAvgPool2d': 3,
        'Flatten': 3, 'BatchNorm2d': 3, 'Dropout2d': 3, 'Linear': 1, 'BatchNorm1d': 1,
    }
    for layer in layers:
        kind = layer.get('type') if isinstance(layer, dict) else None
        schema = fields.get(kind) if isinstance(kind, str) else None
        if schema is None or set(layer) != {'type', *schema}:
            raise ValueError('Неизвестный слой или его параметры.')
        args = {key: validate_parameter(f'{kind}.{key}', layer[key],
                                        'integer' if type(default) is int else 'number', lower, upper)
                for key, (default, lower, upper) in schema.items()}
        if len(shape) != accept.get(kind, len(shape)):
            raise ValueError(f'{kind} ожидает {"карту C×H×W до Flatten" if accept[kind] == 3 else "вектор после Flatten"}.')
        channels = shape[0]
        if kind in ('Conv2d', 'MaxPool2d', 'AvgPool2d'):
            spatial = tuple((dim + 2*args.get('padding', 0) - args['kernel_size'])//args['stride'] + 1 for dim in shape[1:])
            if min(spatial) < 1:
                raise ValueError(f'После {kind} пространственный размер станет нулевым.')
            if kind == 'Conv2d':
                args['in_channels'] = channels
                channels = args['out_channels']
                parameters += channels*(args['in_channels']*args['kernel_size']**2 + 1)
            shape = (channels, *spatial)
            if stride is not None:
                receptive += (args['kernel_size']-1)*stride
                stride *= args['stride']
            else:
                receptive = None  # no uniform jump after adaptive pooling
        elif kind == 'AdaptiveAvgPool2d':
            output = args['output_size']
            if stride is not None:
                # Pooling starts at floor(i*S/O) and ends at ceil((i+1)*S/O).
                smallest = min(-(-side // output) for side in shape[1:])
                largest = max(-(-(side + output - gcd(side, output)) // output) for side in shape[1:])
                receptive = [receptive+(smallest-1)*stride, receptive+(largest-1)*stride]
            else:
                receptive = None
            stride = None
            shape = (channels, output, output)
        elif kind == 'Flatten':
            shape = (prod(shape),)
        elif kind == 'Linear':
            args['in_features'] = channels
            shape = (args['out_features'],)
            parameters += (channels + 1)*shape[0]
        elif kind in ('BatchNorm1d', 'BatchNorm2d'):
            args['num_features'] = channels
            parameters += 2*channels
        plan.append((kind, args, shape))
        if len(shape) == 3:
            positions.append({'layer': len(plan), 'channels': shape[0], 'positions': prod(shape[1:]),
                              'receptive_field': receptive, 'stride': stride})
    if len(shape) != 1:
        raise ValueError('Перед выходным Linear(5) добавьте Flatten.')
    parameters += (shape[0] + 1)*len(TARGETS)
    plan.append(('Linear', {'in_features': shape[0], 'out_features': len(TARGETS)}, (len(TARGETS),)))
    return plan, {'input_shape': input_shape, 'shapes': [shape for _, _, shape in plan],
                  'output_shape': (len(TARGETS),), 'parameter_count': parameters,
                  'feature_vector': shape[0], 'spatial_layers': positions}


class FeedForward(nn.Module if nn is not None else object):
    def __init__(self, layers, shape=IMAGE_INPUT):
        if nn is None:
            raise ValueError(UNAVAILABLE)
        super().__init__()
        plan, self.architecture = layer_plan(layers, shape)
        self.network = nn.Sequential(*(getattr(nn, kind)(**args) for kind, args, _ in plan))

    def features(self, inputs):
        for layer in list(self.network.children())[:-1]:
            inputs = layer(inputs)
        return inputs

    def forward(self, inputs):
        return self.network(inputs)

def encode_photos(encoder, images, masks, parameters, device, training, checkpointing=True):
    def encode(part, valid, device_marker):
        layout = torch.channels_last if device.type == 'cpu' else torch.contiguous_format
        batch = part.permute(0, 3, 1, 2).to(device, dtype=torch.float32, memory_format=layout).div_(255)
        if training and parameters is not None:
            batch = augment(batch, parameters, valid.to(device)[:, None])
        return encoder(batch)

    sizes = [len(part) for part in images.split(64)]
    if len(sizes) > 1 and sizes[-1] == 1:
        sizes[-2:] = [sizes[-2] + 1]
    marker = torch.empty(0, device=device)
    return torch.cat([checkpoint(encode, part, mask, marker, use_reentrant=False)
                      if training and checkpointing else encode(part, mask, marker)
                      for part, mask in zip(images.split(sizes), masks.split(sizes), strict=True)])


class ParticipantCNN(FeedForward):
    def __init__(self, parameters, layers, shape):
        super().__init__(layers, shape)
        self.parameters_config = parameters
        self.checkpointing = not any(layer['type'].startswith('BatchNorm') for layer in layers)

    def features(self, batch):
        images, lengths, _, masks = batch
        encoded = encode_photos(super().features, images, masks, self.parameters_config,
                                next(self.parameters()).device, self.training, self.checkpointing)
        return torch.stack([part.mean(0) for part in encoded.split(lengths)])

    def forward(self, batch):
        return self.network[-1](self.features(batch))


@dataclass
class ParticipantSequences:
    values: np.ndarray | None
    histories: list[dict]

    def __len__(self):
        return len(self.histories)

    def __getitem__(self, indices):
        return replace(self, histories=[self.histories[index] for index in indices])

    def _select(self, indices):
        histories = [self.histories[index] for index in indices]
        lengths = [len(history['indices']) for history in histories]
        positions = [index for history in histories for index in history['indices']]
        time = [] if not histories or not histories[0].get('gap_seconds') else [
            (date, gap) for history in histories for date, gap in
            zip(history['absolute_seconds'], history['gap_seconds'], strict=True)]
        return positions, lengths, np.log1p(np.asarray(time, dtype=np.float32)).reshape(-1, 2)


@dataclass
class PhotoSequences(ParticipantSequences):
    masks: np.ndarray

    def batch(self, indices, device):
        positions, lengths, time = self._select(indices.tolist())
        return (torch.from_numpy(self.values[positions]), lengths,
                torch.as_tensor(time, device=device), torch.from_numpy(self.masks[positions]))


@dataclass
class DinoSequences(ParticipantSequences):
    masks: np.ndarray | None
    rgb: np.ndarray | None
    depth_stats: np.ndarray | None
    tokens: DinoTokens | None

    def batch(self, indices, device):
        positions, lengths, time = self._select(indices.tolist())
        return (positions, lengths, torch.as_tensor(time, device=device), self)


def photo_encoder(pooling):
    layers = [*CNN_SPATIAL_LAYERS, {'type': 'AdaptiveAvgPool2d', 'output_size': pooling}, {'type': 'Flatten'}]
    return FeedForward(layers).network[:-1]


class TemporalLSTM(nn.Module if nn is not None else object):
    def __init__(self, parameters):
        super().__init__()
        pooling = int(parameters['encoder_pool'])
        self.encoder = photo_encoder(pooling)
        self.use_gaps = parameters['time_gaps']
        self.directions = 2 if parameters['bidirectional'] else 1
        hidden = parameters['hidden_size']
        layers = parameters['num_layers']
        dropout = parameters['dropout']
        width = 32 * pooling**2 + int(self.use_gaps)
        self.recurrent = nn.LSTM(width, hidden, layers, batch_first=True,
                                 bidirectional=parameters['bidirectional'],
                                 dropout=dropout if layers > 1 else 0.)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden*self.directions, len(TARGETS)))
        self.architecture = {'input_shape': IMAGE_INPUT, 'feature_vector': width,
                             'output_shape': (len(TARGETS),),
                             'parameter_count': sum(p.numel() for p in self.parameters())}

    def forward(self, batch):
        images, lengths, time, masks = batch
        encoded = encode_photos(self.encoder, images, masks, None, next(self.parameters()).device, self.training)
        if self.use_gaps:
            encoded = torch.cat((encoded, time[:, 1:]), dim=1)
        padded = nn.utils.rnn.pad_sequence(encoded.split(lengths), batch_first=True)
        packed = nn.utils.rnn.pack_padded_sequence(padded, lengths, batch_first=True, enforce_sorted=False)
        _, (hidden, _) = self.recurrent(packed)
        return self.head(hidden[-self.directions:].transpose(0, 1).flatten(1))


def sinusoidal_positions(inputs):
    width = inputs.shape[-1]
    steps = torch.arange(inputs.shape[1], device=inputs.device, dtype=torch.float32)
    frequencies = torch.exp(torch.arange(0, width, 2, device=inputs.device) * (-log(10000.) / width))
    angles = steps[:, None] * frequencies
    return torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(1)[:, :width].to(inputs.dtype)


def padded_features(encoded, lengths):
    padded = nn.utils.rnn.pad_sequence(encoded.split(lengths), batch_first=True)
    lengths = torch.as_tensor(lengths, device=encoded.device)
    padding = torch.arange(padded.shape[1], device=encoded.device)[None, :] >= lengths[:, None]
    return padded, padding


def masked_mean(values, padding):
    return values.masked_fill(padding[..., None], 0).sum(1) / (~padding).sum(1, keepdim=True)


class FineTunedDINOv2(nn.Module if nn is not None else object):
    def __init__(self, unfrozen_blocks):
        super().__init__()
        validate_parameter('unfrozen_blocks', unfrozen_blocks, 'integer', 0, DINOV2_BLOCKS)
        self.backbone = _load_dinov2_model()
        blocks = dinov2_blocks(self.backbone)
        self.unfrozen = tuple(blocks[len(blocks) - unfrozen_blocks:])
        self.backbone.requires_grad_(False)
        for block in self.unfrozen:
            block.requires_grad_(True)
        self.checkpointing = False
        self.cuda_train_photo_batch = 8
        self.train(False)

    def configure_training(self, device, max_photos):
        cuda = device.type == 'cuda'
        free = torch.cuda.mem_get_info(device)[0] if cuda else _available_ram()
        budget = free // 3 if free is not None else 768 * 1024**2
        # Budget for saved activations across all photo chunks in one backward pass.
        activation_bytes = max_photos * len(self.unfrozen) * 12 * 1024**2
        self.checkpointing = bool(self.unfrozen) and (activation_bytes > budget or len(self.unfrozen) > 2)
        if self.checkpointing:
            self.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        if cuda:
            self.cuda_train_photo_batch = 4 if self.checkpointing else 16 if free >= 4 * 1024**3 else 8

    def photo_batch_size(self, device, *, training):
        if device.type == 'cuda':
            return self.cuda_train_photo_batch if training else 16
        return DINOV2_PARTIAL_BATCH_SIZE

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        for block in self.unfrozen:
            block.train(mode)
        return self

    def forward(self, tokens, storage_dtype):
        features = forward_dinov2_blocks(tokens, self.unfrozen)
        # Match the rounding of the frozen patch cache, including at Warm Start epoch 0.
        return patch_tokens(self.backbone.layernorm(features)).to(storage_dtype).float()


def spatial_positions(tokens, side):
    # Split the embedding dimensions between row and column coordinates.
    first = tokens.shape[-1] // 2
    row = sinusoidal_positions(tokens[:, :side, :first]) if first else tokens.new_zeros((side, 0))
    col = sinusoidal_positions(tokens[:, :side, first:])
    return torch.cat((row[:, None, :].expand(side, side, -1), col[None, :, :].expand(side, side, -1)), dim=-1).flatten(0, 1)


class DepthPhotoEncoder(nn.Module if nn is not None else object):
    def __init__(self, parameters):
        super().__init__()
        first, second = parameters['depth_base_channels'], parameters['depth_channels']
        self.layers = nn.ModuleList((nn.Conv2d(1, first, 3, padding=1), nn.Conv2d(first, second, 3, padding=1)))
        self.pool = nn.AdaptiveAvgPool2d(parameters['depth_pool'])

    def forward(self, values, mask):
        for layer in self.layers:
            values = layer(values).relu() * mask
            values = nn.functional.max_pool2d(values, 2)
            mask = nn.functional.max_pool2d(mask, 2)
        coverage = self.pool(mask)
        values = self.pool(values) / coverage.clamp_min(1e-6)
        return values.flatten(2).transpose(1, 2), coverage.flatten(1)


class TemporalTransformer(nn.Module if nn is not None else object):
    def __init__(self, model, parameters, *, preview=False):
        super().__init__()
        cnn = model == TRANSFORMER_CNN
        tuned = model == TRANSFORMER_TUNED
        self.multi = model in MULTI_MODELS
        self.position_encoding = parameters['position_encoding']
        self.temporal_columns = [i for i, key in enumerate(TEMPORAL_INPUTS) if parameters[key]]
        self.photo_encoder = photo_encoder(CNN_ENCODER_POOL) if cnn else None
        width = parameters['d_model']
        self.use_visual = False
        self.visual_projection = self.rgb_projection = self.stats_projection = self.depth_encoder = None
        if cnn:
            input_width = 32 * CNN_ENCODER_POOL**2
            self.fusion = nn.Linear(input_width, width) if width != input_width else nn.Identity()
        else:
            dropout = parameters['dropout']
            self.use_visual = parameters['visual']
            self.depth_pool = parameters['depth_pool']
            self.pool_queries = parameters['pool_queries']
            if self.use_visual:
                self.visual_projection = nn.Linear(DINOV2_WIDTH, width)
            if parameters['rgb']:
                self.rgb_projection = self._vector_branch('rgb', len(DINOV2_RGB_COLUMNS), parameters['rgb_width'], width, dropout)
            if parameters['depth_stats']:
                self.stats_projection = self._vector_branch('depth_stats', len(DEPTH_STAT_COLUMNS), parameters['depth_width'], width, dropout)
            if parameters['depth_cnn']:
                self.depth_encoder = DepthPhotoEncoder(parameters)
                self.depth_projection = nn.Linear(parameters['depth_channels'], width)
            groups = self.use_visual + bool(self.rgb_projection) + bool(self.depth_encoder or self.stats_projection)
            self.has_modalities = bool(groups)
            if (self.multi and groups) or self.use_visual or self.depth_encoder:
                self.local_attention = nn.MultiheadAttention(width, parameters['nhead'], dropout=dropout, batch_first=True)
                queries = self.pool_queries * (groups if self.multi else 1)
                self.local_queries = nn.Parameter(torch.empty(queries, width))
                nn.init.normal_(self.local_queries, std=width**-.5)
            if self.multi and groups:
                self.modality = nn.Parameter(torch.empty(3, width))
                nn.init.normal_(self.modality, std=width**-.5)
            else:
                branches = self.use_visual + bool(self.rgb_projection) + bool(self.depth_encoder) + bool(self.stats_projection)
                if branches:
                    self.fusion = nn.Sequential(nn.Linear(branches*width, width), nn.GELU(), nn.Dropout(dropout))
        self.time_projection = (self._vector_branch('time', len(self.temporal_columns), width, width, parameters['dropout'])
                                if self.temporal_columns else None)
        layer = {'d_model': width, 'nhead': parameters['nhead'], 'dim_feedforward': parameters['dim_feedforward'],
                 'dropout': parameters['dropout'], 'batch_first': True}
        self.encoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(**layer),
                                             num_layers=parameters['encoder_layers'], enable_nested_tensor=False)
        self.decoder = None
        if model in DECODER_MODELS:
            self.decoder = nn.TransformerDecoder(nn.TransformerDecoderLayer(**layer), num_layers=parameters['decoder_layers'])
            self.queries = nn.Parameter(torch.empty(len(TARGETS), width))
            nn.init.normal_(self.queries, std=width**-.5)
            self.heads = nn.ModuleList(nn.Linear(width, 1) for _ in TARGETS)
        else:
            self.head = nn.Linear(width, len(TARGETS))
        head_parameters = sum(parameter.numel() for parameter in self.parameters())
        self.visual = None
        if tuned and self.use_visual and not preview:
            with torch.random.fork_rng(devices=[]):
                self.visual = FineTunedDINOv2(parameters['unfrozen_blocks'])
        visual_trainable = (sum(p.numel() for p in self.visual.parameters() if p.requires_grad) if self.visual else
                            parameters['unfrozen_blocks'] * DINOV2_BLOCK_PARAMETERS if tuned and self.use_visual else 0)
        visual_total = (sum(p.numel() for p in self.visual.parameters()) if self.visual else
                        0 if cnn or not self.use_visual else DINOV2_PARAMETERS)
        shape = IMAGE_INPUT if cnn else (DINOV2_PATCH_SHAPE if self.use_visual else
                (1, SIZE, SIZE) if self.depth_encoder else
                (len(DINOV2_RGB_COLUMNS) if self.rgb_projection else len(DEPTH_STAT_COLUMNS) if self.stats_projection
                 else len(self.temporal_columns),))
        self.architecture = {'input_shape': shape, 'feature_vector': width, 'output_shape': (len(TARGETS),),
                             'parameter_count': head_parameters + visual_trainable,
                             'frozen_parameter_count': visual_total - visual_trainable}

    def _vector_branch(self, name, source, hidden, width, dropout):
        self.register_buffer(name + '_mean', torch.zeros(source))
        self.register_buffer(name + '_scale', torch.ones(source))
        return nn.Sequential(nn.Linear(source, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, width))

    def fit_normalization(self, data, indices):
        positions, _, time = data._select(indices.tolist())
        for name, matrix in (
                ('time', time[:, self.temporal_columns] if self.time_projection else None),
                ('rgb', data.rgb[positions] if self.rgb_projection else None),
                ('depth_stats', data.depth_stats[positions] if self.stats_projection else None)):
            if matrix is not None:
                scale = matrix.std(axis=0)
                getattr(self, name+'_mean').copy_(torch.as_tensor(matrix.mean(axis=0)))
                getattr(self, name+'_scale').copy_(torch.as_tensor(np.where(scale > 0, scale, 1)))

    def _normalize(self, name, values):
        return (values-getattr(self, name+'_mean'))/getattr(self, name+'_scale')

    def _local_positions(self, tokens, side):
        return tokens + spatial_positions(tokens, side) if self.position_encoding else tokens

    def _attention(self, tokens, coverage, queries):
        return self.local_attention(queries.expand(len(tokens), -1, -1), tokens, tokens,
                                    key_padding_mask=coverage.to(tokens.dtype).log(), need_weights=False)[0]

    def _modalities(self, data, positions, time, device):
        groups = []
        if self.visual_projection:
            storage = data.tokens
            cached = torch.from_numpy(storage.batch(positions)).to(device, non_blocking=device.type=='cuda')
            encoded = self.visual(cached.float(), cached.dtype) if self.visual else cached.float()
            coverage = torch.as_tensor(np.stack([storage.coverages[i] for i in positions]), device=device)
            groups.append((0, self._local_positions(self.visual_projection(encoded), DINOV2_GRID), coverage))
        if self.rgb_projection:
            colors = torch.as_tensor(data.rgb[positions], device=device)
            vector = self.rgb_projection(self._normalize('rgb', colors))[:, None, :]
            groups.append((1, vector, vector.new_ones((len(vector), 1))))
        if self.depth_encoder:
            values = torch.from_numpy(data.values[positions, None, :, :, 3]).to(device).float().div_(255)
            mask = torch.as_tensor(data.masks[positions, None], device=device).float()
            spatial, coverage = self.depth_encoder(values, mask)
            groups.append((2, self._local_positions(self.depth_projection(spatial), self.depth_pool), coverage))
        if self.stats_projection:
            stats = torch.as_tensor(data.depth_stats[positions], device=device)
            vector = self.stats_projection(self._normalize('depth_stats', stats))[:, None, :]
            groups.append((2, vector, vector.new_ones((len(vector), 1))))
        if self.multi:
            tokens = torch.cat([vector+self.modality[kind]+time[:, None, :] for kind,vector,_ in groups], dim=1)
            coverage = torch.cat([amount for _,_,amount in groups], dim=1)
            ids = list(dict.fromkeys(kind for kind,_,_ in groups))
            queries = self.local_queries + self.modality[ids].repeat_interleave(self.pool_queries, dim=0)
            return self._attention(tokens, coverage, queries)
        pooled = [self._attention(vector, coverage, self.local_queries).mean(1) if kind == 0 or (kind == 2 and self.depth_encoder and vector.shape[1] > 1)
                  else vector[:, 0, :] for kind,vector,coverage in groups]
        return (self.fusion(torch.cat(pooled, dim=-1)) + time)[:, None, :]

    def _time(self, observations):
        if self.time_projection is None:
            return 0
        return self.time_projection(self._normalize('time', observations[:, self.temporal_columns]))

    def forward(self, batch):
        device = next(self.parameters()).device
        if self.photo_encoder is not None:
            observations, lengths, time, masks = batch
            encoded = encode_photos(self.photo_encoder, observations, masks, None, device, self.training)
            encoded = self.fusion(encoded) + self._time(time)
            local = None
        else:
            positions, lengths, time, data = batch
            time_vectors = self._time(time)
            if not self.time_projection:
                time_vectors = next(self.parameters()).new_zeros((len(positions), self.architecture['feature_vector']))
            local = None
            encoded = time_vectors
            if self.has_modalities:
                size = self.visual.photo_batch_size(device, training=self.training) if self.visual else DINOV2_PARTIAL_BATCH_SIZE
                def encode(chunk, batch_time, device_marker):
                    return self._modalities(data, chunk, batch_time, device)
                marker = torch.empty(0, device=device)
                local = torch.cat([
                    checkpoint(encode, positions[start:start+size], time_vectors[start:start+size], marker, use_reentrant=False)
                    if self.training and self.multi else encode(positions[start:start+size], time_vectors[start:start+size], marker)
                    for start in range(0, len(positions), size)
                ])
                encoded = local.mean(1)
        padded, padding = padded_features(encoded, lengths)
        if self.position_encoding:
            padded = padded + sinusoidal_positions(padded)
        memory = self.encoder(padded, src_key_padding_mask=padding)
        if self.decoder is not None:
            if self.multi and local is not None:
                summaries, summary_padding = padded_features(local.flatten(0, 1), [n*local.shape[1] for n in lengths])
                if self.position_encoding:
                    summaries = summaries + sinusoidal_positions(summaries)
                memory = torch.cat((memory, summaries), dim=1)
                padding = torch.cat((padding, summary_padding), dim=1)
            queries = self.queries.unsqueeze(0).expand(padded.shape[0], -1, -1)
            decoded = self.decoder(queries, memory, memory_key_padding_mask=padding)
            return torch.cat([head(decoded[:, index]) for index, head in enumerate(self.heads)], dim=1)
        return self.head(masked_mean(memory, padding))


def _device():
    if torch is None:
        raise ValueError(UNAVAILABLE)
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def _batch(images, indices, device):
    if isinstance(images, ParticipantSequences):
        return images.batch(indices, device)
    return images.index_select(0, indices).to(device)


def _evaluation_batch_size(batch_size, device, amp_dtype):
    return min(batch_size * 2, 16) if device.type == 'cuda' and amp_dtype is not None else batch_size


def _forward(network, images, indices, batch_size, device, *, features=False, amp_dtype=None):
    network.eval()
    indices = torch.as_tensor(indices)
    operation = network.features if features else network
    with torch.inference_mode(), torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
        outputs = [operation(_batch(images, batch, device)).float() for batch in indices.split(batch_size)]
        return torch.cat(outputs).cpu().numpy()


def _predict(network, images, indices, batch_size, device, mean, scale, boosting=None, *, amp_dtype=None):
    if boosting is not None and boosting[0] == 'features':
        hidden = _forward(network, images, indices, batch_size, device, features=True)
        return boosting[1].predict(hidden)
    linear = _forward(network, images, indices, batch_size, device, amp_dtype=amp_dtype)*scale + mean
    if boosting is None:
        return linear
    hidden = _forward(network, images, indices, batch_size, device, features=True)
    return linear + boosting[1].predict(hidden)


def calibration_split(training: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    if len(training) < 3:
        raise ValueError('Для CNN и калибровки нужны минимум три участника в Train.')
    order = np.random.default_rng(seed).permutation(training)
    count = max(2, ceil(len(training) * CALIBRATION_FRACTION))
    return order[count:], order[:count]


def _boosting_estimator(config):
    from sklearn.multioutput import MultiOutputRegressor

    if config['estimator'] == 'CatBoostRegressor':
        from catboost import CatBoostRegressor

        estimator = CatBoostRegressor(**config['parameters'])
    else:
        from sklearn.ensemble import GradientBoostingRegressor

        estimator = GradientBoostingRegressor(**config['parameters'])
    return MultiOutputRegressor(estimator, n_jobs=1)


def augment(batch, parameters, mask):
    """One geometric transform for every channel; RGB magnitudes only for RGB."""
    random = lambda *shape: torch.rand(shape, device=batch.device)
    def magnitude(name):
        return parameters.get(name, 0) if parameters.get(name+'_enabled', True) else 0

    def strength(name):
        return (random(len(batch))*2-1)*magnitude(name)
    if any(parameters.get(name, 0) for name in ('rotation', 'shift', 'zoom', 'flip')):
        angle = strength('rotation')*np.pi/180
        scale = 1/(1+strength('zoom'))
        flip = torch.where(random(len(batch)) < parameters.get('flip', 0), -1, 1)
        cosine, sine = scale*angle.cos(), scale*angle.sin()
        transform = torch.stack((flip*cosine, -sine, strength('shift')*2,
                                 flip*sine, cosine, strength('shift')*2), dim=1).reshape(-1, 2, 3)
        grid = nn.functional.affine_grid(transform, batch.shape, align_corners=False)
        weight = nn.functional.grid_sample(mask.float(), grid, align_corners=False)
        batch = nn.functional.grid_sample(batch * mask, grid, align_corners=False) / weight.clamp_min(1e-6)
        mask = weight > 1e-6
    if batch.shape[1] >= 3 and any(magnitude(name) for name in ('brightness', 'contrast', 'saturation', 'noise')):
        rgb = batch[:, :3]
        gray = (rgb[:, 0:1]*.2126+rgb[:, 1:2]*.7152+rgb[:, 2:3]*.0722)
        column = lambda name: strength(name)[:, None, None, None]
        rgb = gray+(rgb-gray)*(1+column('saturation'))
        center = (rgb*mask).sum(dim=(1, 2, 3), keepdim=True) / (3*mask.sum(dim=(1, 2, 3), keepdim=True).clamp_min(1))
        rgb = center+(rgb-center)*(1+column('contrast'))
        rgb = rgb+column('brightness')
        if parameters.get('noise'):
            rgb = rgb+torch.randn_like(rgb)*parameters['noise']
        batch = torch.cat((rgb.clamp(0, 1), batch[:, 3:]), dim=1)
    return batch * mask


def _optimizer(network, parameters):
    algorithms = {'adamw': torch.optim.AdamW, 'adam': torch.optim.Adam,
                  'sgd': torch.optim.SGD, 'momentum': torch.optim.SGD}
    opt = parameters['optimizer']
    momentum = {'momentum': .9} if opt == 'momentum' else {}
    trainable = {name: p for name, p in network.named_parameters() if p.requires_grad}
    groups = [{'params': [p for name, p in trainable.items() if not name.startswith('visual.')]}]
    visual = [p for name, p in trainable.items() if name.startswith('visual.')]
    if visual:
        groups.append({'params': visual, 'lr': parameters['visual_learning_rate']})
    return algorithms[opt](groups, lr=parameters['learning_rate'], weight_decay=parameters['weight_decay'], **momentum)


def fitted_state(network):
    frozen = {name for name, parameter in network.named_parameters() if not parameter.requires_grad}
    return {name: value.detach().to('cpu', copy=True) for name, value in network.state_dict().items() if name not in frozen}


def restore_fitted_state(network, state):
    missing, unexpected = network.load_state_dict(state, strict=False)
    frozen = {name for name, parameter in network.named_parameters() if not parameter.requires_grad}
    if set(missing) != frozen or unexpected:
        raise ValueError('Контрольная точка не соответствует состоянию обученной модели.')


def _optimize(network, images, training, validation, train_y, validation_y, mean, scale, parameters,
              progress, layers, amp_dtype=None, *, retain_best_predictions=False, warm_start=False):
    device = next(network.parameters()).device
    normalized = torch.as_tensor((train_y-mean)/scale, dtype=torch.float32, device=device)
    indices = torch.as_tensor(training)
    batch_size = parameters['batch_size']
    loader = DataLoader(torch.arange(len(training)), batch_size=batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(parameters['seed']), num_workers=0)
    optimizer = _optimizer(network, parameters)
    tuned = isinstance(images, DinoSequences) and network.visual is not None
    cuda = device.type == 'cuda'
    evaluate_batch = _evaluation_batch_size(batch_size, device, amp_dtype)
    # Loss is in OCEAN points. A smaller initial scale avoids overflow on the first FP16 steps.
    scaler = torch.amp.GradScaler('cuda', init_scale=1024., enabled=amp_dtype == torch.float16)
    diagnostics = {}
    if tuned:
        photo_counts = sorted((len(images.histories[i]['indices']) for i in training), reverse=True)
        network.visual.configure_training(device, sum(photo_counts[:batch_size]))
        cached = sum(isinstance(entry, np.ndarray) for entry in images.tokens.entries)
        diagnostics = {'device': str(device), 'precision': str(amp_dtype or torch.float32).split('.')[-1],
                       'checkpointing': network.visual.checkpointing,
                       'train_photo_batch': network.visual.photo_batch_size(device, training=True),
                       'eval_photo_batch': network.visual.photo_batch_size(device, training=False),
                       'train_participant_batch': batch_size, 'eval_participant_batch': evaluate_batch,
                       'token_records_in_ram': cached, 'token_records_on_disk': len(images.tokens.entries) - cached}
        logger.info('Fine-tuned DINOv2 · %s', diagnostics)
    max_epochs = parameters['max_epochs']
    min_epochs = parameters['min_epochs']
    stopping = (ValidationStop(min_epochs, parameters['patience'], parameters['min_delta'])
                if parameters.get('early_stopping', True) else None)
    accumulation = parameters.get('accumulation_steps', 1)
    criterion = nn.L1Loss()
    target_scale = torch.as_tensor(scale, dtype=torch.float32, device=device)
    uses_batch_norm = layers and any(layer['type'].startswith('BatchNorm') for layer in layers)
    if uses_batch_norm and not isinstance(images, ParticipantSequences) and min(len(training), batch_size) < 2:
        raise ValueError('Для BatchNorm1d в MLP нужны минимум два участника в обучающем батче.')
    merge_last = uses_batch_norm and batch_size > 1 and len(training) > 1 and len(training) % batch_size == 1
    history = []
    best_mae = float('inf')
    best_state = None
    best_predictions = None
    best_epoch = 0
    if warm_start:
        progress(0)
        train_prediction = _predict(network, images, training, evaluate_batch, device, mean, scale, amp_dtype=amp_dtype)
        val_prediction = _predict(network, images, validation, evaluate_batch, device, mean, scale, amp_dtype=amp_dtype)
        initial = mae_point(0, train_y, train_prediction, validation_y, val_prediction)
        if not np.isfinite([initial['train_mae'], initial['validation_mae']]).all():
            raise ValueError('Warm Start вернул нечисловое значение MAE.')
        history.append(initial)
        best_mae = initial['validation_mae']
        best_state = fitted_state(network)
        if retain_best_predictions:
            best_predictions = (train_prediction, val_prediction)
        if stopping is not None:
            stopping.update(0, best_mae)
    for epoch in range(1, max_epochs + 1):
        progress(epoch)
        if tuned and cuda:
            torch.cuda.reset_peak_memory_stats(device)
        started = perf_counter()
        network.train()
        batches = loader
        if merge_last:
            batches = list(batches)
            batches[-2:] = [torch.cat(batches[-2:])]
        orders = iter(batches)
        while group := list(islice(orders, accumulation)):
            optimizer.zero_grad(set_to_none=True)
            count = sum(len(order) for order in group)
            for order in group:
                batch = _batch(images, indices[order], device)
                with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                    prediction = network(batch)
                error = (prediction.float() - normalized[order.to(device)]) * target_scale
                loss = criterion(error, torch.zeros_like(error)) * (len(order) / count)
                scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        if tuned and cuda:
            torch.cuda.synchronize(device)
        training_finished = perf_counter()
        train_prediction = _predict(network, images, training, evaluate_batch, device, mean, scale, amp_dtype=amp_dtype)
        train_finished = perf_counter()
        val_prediction = _predict(network, images, validation, evaluate_batch, device, mean, scale, amp_dtype=amp_dtype)
        point = mae_point(epoch, train_y, train_prediction, validation_y, val_prediction)
        validation_finished = perf_counter()
        score = point['validation_mae']
        if not np.isfinite(score) or not np.isfinite(point['train_mae']):
            raise ValueError('Нейросеть вернула нечисловое значение MAE.')
        history.append(point)
        if score < best_mae:
            best_mae, best_epoch = score, epoch
            best_state = fitted_state(network)
            if retain_best_predictions:
                best_predictions = (train_prediction, val_prediction)
        stop = stopping is not None and stopping.update(epoch, score)
        if tuned:
            timings = {'train_seconds': training_finished - started,
                       'train_mae_seconds': train_finished - training_finished,
                       'validation_mae_seconds': validation_finished - train_finished,
                       'epoch_seconds': perf_counter() - started,
                       'peak_vram_bytes': torch.cuda.max_memory_allocated(device) if cuda else None}
            point['timings'] = timings
            logger.info('Fine-tuned DINOv2 · epoch=%d · %s', epoch, timings)
        if stop:
            break
    restore_fitted_state(network, best_state)
    return {'axis': 'epochs', 'points': history, 'best_epoch': best_epoch, 'best_validation_mae': best_mae,
            'stopped_epoch': epoch, 'early_stopped': epoch < max_epochs, 'max_epochs': max_epochs,
            'min_epochs': min_epochs, 'patience': parameters['patience'], 'min_delta': parameters['min_delta'],
            'early_stopping': stopping is not None,
            **({'runtime': diagnostics} if tuned else {})}, best_predictions


@dataclass
class FittedNetwork:
    network: object
    mean: np.ndarray
    scale: np.ndarray
    batch_size: int
    boosting: tuple | None = None
    transformer: object | None = None
    history_time: dict | None = None
    best_epoch: int | None = None
    evaluation_precision: str = 'float32'
    initialization: dict | None = None
    prediction_lock: object = field(default_factory=Lock, repr=False, compare=False)

    def predict(self, data) -> np.ndarray:
        if isinstance(data, ParticipantSequences):
            if isinstance(self.network, (TemporalLSTM, TemporalTransformer)):
                require_history_time(self.history_time)
            images = data
        elif self.transformer is None:
            images = torch.from_numpy(np.ascontiguousarray(data))
        else:
            images = torch.as_tensor(self.transformer.transform(data), dtype=torch.float32)
        indices = np.arange(len(images))
        if (isinstance(images, DinoSequences) and self.evaluation_precision in ('float16', 'bfloat16')
                and torch.cuda.is_available()
                and (self.evaluation_precision == 'float16' or torch.cuda.is_bf16_supported(including_emulation=False))):
            with self.prediction_lock:
                device = torch.device('cuda')
                amp_dtype = getattr(torch, self.evaluation_precision)
                try:
                    self.network.to(device)
                    batch = _evaluation_batch_size(self.batch_size, device, amp_dtype)
                    return _predict(self.network, images, indices, batch, device, self.mean, self.scale, amp_dtype=amp_dtype)
                except torch.OutOfMemoryError:
                    logger.warning('Для прогноза DINOv2 недостаточно VRAM. Повтор на CPU в float32.')
                finally:
                    self.network.cpu()
                return _predict(self.network, images, indices, self.batch_size,
                                torch.device('cpu'), self.mean, self.scale, self.boosting)
        return _predict(self.network, images, indices, self.batch_size,
                        torch.device('cpu'), self.mean, self.scale, self.boosting)


@dataclass(frozen=True)
class DecoderWarmStart:
    model: FittedNetwork
    settings: dict
    histories: list[dict]
    split: dict[str, np.ndarray]
    row_id: str
    training_seconds: float


def _initialize_tuned_decoder(network, settings, candidate, data, training, validation, mean, scale,
                             fallback_reason):
    if candidate is None:
        return {'mode': 'standard', 'reason': fallback_reason}
    source = candidate.model
    source_settings = candidate.settings
    selections = {'train': training, 'validation': validation}
    if candidate.histories is not data.histories or any(
            not np.array_equal(candidate.split.get(key), indices) for key, indices in selections.items()):
        return {'mode': 'standard', 'reason': 'Другой датасет или разбиение участников.'}
    backbone = settings['visual_encoder']
    if (source_settings.get('model') != TRANSFORMER_DECODER or source.best_epoch is None
            or not isinstance(source.network, TemporalTransformer) or source.network.visual is not None):
        return {'mode': 'standard', 'reason': 'Недоступны восстановленные веса Frozen Decoder.'}
    if (any(source_settings.get(key) != settings[key] for key in ('depth', 'history_time', 'target_columns', 'layers', 'image_preprocessing', 'letterbox'))
            or any(source_settings.get('visual_encoder', {}).get(key) != backbone[key]
                   for key in ('model', 'revision', 'preprocessing', 'dtype'))
            or not np.array_equal(source.mean, mean) or not np.array_equal(source.scale, scale)):
        return {'mode': 'standard', 'reason': 'Несовместимые признаки или порядок целевых шкал.'}
    if any(source_settings.get('parameters', {}).get(key) != settings['parameters'][key]
           for key in (*TRANSFORMER_FIELDS, *DECODER_FIELDS, *DINO_FIELDS)):
        return {'mode': 'standard', 'reason': 'Несовместимые настройки Encoder-Decoder.'}
    weights = source.network.state_dict()
    comparable = {key: tensor for key, tensor in network.state_dict().items() if not key.startswith('visual.')}
    if weights.keys() != comparable.keys() or any(
            weights[key].shape != tensor.shape or weights[key].dtype != tensor.dtype for key, tensor in comparable.items()):
        return {'mode': 'standard', 'reason': 'Несовместимая структура весов Encoder-Decoder.'}
    normalizers = {key for key in comparable if key.endswith(('_mean', '_scale'))}
    if any(not torch.equal(weights[key].cpu(), comparable[key].cpu()) for key in normalizers):
        return {'mode': 'standard', 'reason': 'Несовместимая нормализация входов по Train.'}
    network.load_state_dict(weights, strict=False, assign=False)
    return {'mode': 'warm_start', 'source_model': TRANSFORMER_DECODER, 'source_row_id': candidate.row_id,
            'source_best_epoch': source.best_epoch, 'source_training_seconds': candidate.training_seconds}


def fit_network(settings: dict, data, targets: np.ndarray, training: np.ndarray, validation: np.ndarray,
                progress, *, spec: dict | None = None, calibration=None,
                warm_start: DecoderWarmStart | None = None,
                fallback_reason='Независимый запуск в лаборатории.') -> tuple[FittedNetwork, dict]:
    if not len(validation):
        raise ValueError('Для выбора лучших весов нужна выборка Validation.')
    parameters = settings['parameters']
    layers = settings['layers']
    correction = settings.get('boosting')
    if calibration is None:
        training, calibration = (calibration_split(training, parameters['seed'])
                                 if correction else (training, np.empty(0, dtype=int)))
    train_y = targets[training]
    validation_y = targets[validation]
    mean, scale = train_y.mean(axis=0), train_y.std(axis=0)
    scale[scale == 0] = 1
    transformer = None
    if settings['model'] == 'MLP':
        transformer, _ = build_preprocessing(settings, 'MLP', spec)
        fitted = transformer.fit_transform(subset(data, training), train_y)
        validated = transformer.transform(subset(data, validation))
        images = torch.as_tensor(np.vstack((fitted, validated)), dtype=torch.float32)
        training = np.arange(len(train_y))
        validation = np.arange(len(train_y), len(train_y) + len(validation))
        shape = (images.shape[1],)
    elif isinstance(data, ParticipantSequences):
        if settings['model'] in SEQUENCE_MODELS:
            require_history_time(settings.get('history_time'))
        images = data
        shape = IMAGE_INPUT
    else:
        raise ValueError('Ожидается одна последовательность фотографий или векторов на участника.')

    device = _device()
    batch = parameters['batch_size']
    amp_dtype = None
    if isinstance(data, DinoSequences) and device.type == 'cuda':
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    metrics = {}
    model_type = settings['model']
    initialization = None
    training_started = perf_counter()
    with training_runtime():
        torch.manual_seed(parameters['seed'])
        if model_type == TEMPORAL_MODEL:
            network = TemporalLSTM(parameters)
        elif model_type in TRANSFORMER_MODELS:
            sequence_type = PhotoSequences if model_type == TRANSFORMER_CNN else DinoSequences
            if not isinstance(images, sequence_type):
                raise ValueError('Тип представления фотографий не соответствует архитектуре Transformer.')
            network = TemporalTransformer(model_type, parameters)
            network.fit_normalization(images, training)
        elif model_type == 'CNN':
            network = ParticipantCNN(parameters, layers, shape)
        else:
            network = FeedForward(layers, shape)
        if model_type == TRANSFORMER_TUNED:
            initialization = _initialize_tuned_decoder(network, settings, warm_start, images, training,
                                                       validation, mean, scale, fallback_reason)
        network = network.to(device)
        curve, best = _optimize(network, images, training, validation, train_y, validation_y, mean, scale,
                                parameters, progress, layers, amp_dtype=amp_dtype,
                                retain_best_predictions=model_type in DECODER_MODELS,
                                warm_start=initialization is not None and initialization['mode']=='warm_start')
        training_seconds = perf_counter() - training_started
        if initialization is not None:
            initialization['fine_tuning_seconds'] = training_seconds
            if initialization['mode'] == 'warm_start':
                initial_mae = curve['points'][0]['validation_mae']
                trained_mae = min(point['validation_mae'] for point in curve['points'][1:])
                initialization.update(initial_validation_mae=initial_mae, best_validation_mae=curve['best_validation_mae'],
                                      best_fine_tuned_validation_mae=trained_mae,
                                      selected_epoch=curve['best_epoch'],
                                      mae_improvement=initial_mae-curve['best_validation_mae'],
                                      fine_tuning_improved=curve['best_epoch'] != 0,
                                      combined_training_seconds=initialization['source_training_seconds'] + training_seconds)
        if best is not None:
            metrics = {'train': metric_table(train_y, best[0]), 'validation': metric_table(validation_y, best[1])}
    model = FittedNetwork(network.cpu(), mean, scale, batch, transformer=transformer,
                          history_time=settings.get('history_time'), best_epoch=curve['best_epoch'],
                          evaluation_precision=str(amp_dtype or torch.float32).split('.')[-1],
                          initialization=initialization)
    curves = [curve]
    if correction:
        model, boosting_curve = calibrate_network(model, correction, data, targets, calibration, validation)
        curves.append(boosting_curve)
    return model, {'network': network.architecture, 'curves': curves, 'calibration_rows': len(calibration),
                   **({'metrics': metrics, 'training_seconds': training_seconds} if metrics else {}),
                   **({'initialization': initialization} if initialization is not None else {})}


def calibrate_network(model, correction, data, targets, calibration, validation):
    with training_runtime():
        device = torch.device('cpu')
        def inputs(indices):
            x = _forward(model.network, data, indices, model.batch_size, device, features=True)
            offset = model.predict(data[indices]) if correction['mode'] == 'residual' else 0
            return x, offset

        train_x, train_offset = inputs(calibration)
        if correction['estimator'] == 'CatBoostRegressor' and not np.any(np.ptp(train_x, axis=0)):
            raise ValueError('Для калибровки CatBoost нужны различающиеся признаки участников.')
        val_x, val_offset = inputs(validation)
        booster, curve = fit_boosting(_boosting_estimator(correction), train_x, targets[calibration],
                                      val_x, targets[validation], train_offset=train_offset, val_offset=val_offset)
        curve['calibration'] = True
        return replace(model, boosting=(correction['mode'], booster)), curve


@contextmanager
def training_runtime():
    threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.set_num_threads(min(threads, 2))
        torch.use_deterministic_algorithms(True, warn_only=True)
        yield
    except RuntimeError as error:
        if isinstance(error, torch.OutOfMemoryError) or 'out of memory' in str(error).lower():
            raise ValueError('Недостаточно памяти для нейросети. Уменьшите сеть или размер батча.') from error
        raise
    finally:
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
        torch.set_num_threads(threads)


def manual_preview(config):
    model = config['model']
    if model in SEQUENCE_MODELS:
        with torch.device('meta'):
            if model == TEMPORAL_MODEL:
                return TemporalLSTM(config['parameters']).architecture
            return TemporalTransformer(model, config['parameters'], preview=True).architecture
    _, info = layer_plan(config['layers'], IMAGE_INPUT)
    return info
