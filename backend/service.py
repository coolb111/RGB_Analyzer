"""Process-local datasets, training jobs and prediction."""
import base64
import io
import logging
import os
import threading
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from fastapi import APIRouter, File, Form, UploadFile
from fastapi.responses import JSONResponse, Response
from PIL import Image
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.pipeline import Pipeline

from . import neural_networks
from .auto_training import (BOOSTERS, SEED, evaluate, fit_tabular, fit_tabular_boosting,
                            participant_curve, regularization_candidate, split_dataset, tabular_curve)
from .dataset import (FEATURE_COLUMNS, TRAITS, aggregate_features, build_dataset, group_participants, export_csv, open_matched_images, matched_rows,
                      order_history, parse_diff_date, photo_key)
from .depth import DEFAULT_DEPTH, DEPTH_MODELS, DEPTH_STAT_COLUMNS, PIXEL_BUDGET, SIZE, DepthEngine, rgbd_specs
from .features import FeatureCache, dinov2_rgb_values
from .manual_experiments import build_tabular, catalog, feature_sets
from .model_store import ModelStore, TrainingLock
from .rgb_features import prepare_rgb

logger = logging.getLogger(__name__)


def image_representation(settings):
    if settings['model'] in (*neural_networks.DINOV2_MODELS, neural_networks.TRANSFORMER_TUNED):
        parameters = settings['parameters']
        branches = [label for key,label in (
            ('visual', 'DINOv2 Patch'), ('rgb', 'RGB'), ('depth_cnn', 'Depth CNN'),
            ('depth_stats', 'Статистики глубины')) if parameters.get(key)]
        return ' · '.join(branches) or 'Временные признаки'
    return 'RGBD 4×50×50'


# Complete study parameters. Laboratory defaults can be changed without altering these presets.
AUTO_MODELS = {
    'Ridge': {'alpha': 10., 'fit_intercept': True, 'solver': 'auto'},
    'ElasticNet': {'alpha': .25, 'l1_ratio': .35, 'max_iter': 8000},
    'RandomForestRegressor': {'n_estimators': 40, 'max_depth': 5, 'min_samples_split': 2,
                              'min_samples_leaf': 3, 'max_features': .7, 'bootstrap': True},
    'ExtraTreesRegressor': {'n_estimators': 40, 'max_depth': 5, 'min_samples_split': 2,
                            'min_samples_leaf': 3, 'max_features': .7, 'bootstrap': False},
    'GradientBoostingRegressor': {'n_estimators': 40, 'max_depth': 2, 'min_samples_leaf': 3,
                                  'learning_rate': .05, 'subsample': 1},
    'CatBoostRegressor': {'iterations': 40, 'depth': 3, 'l2_leaf_reg': 5, 'learning_rate': .05,
                          'random_seed': SEED, 'verbose': False, 'one_hot_max_size': 2},
    'XGBRegressor': {'n_estimators': 40, 'max_depth': 2, 'reg_lambda': 5, 'subsample': .8,
                     'learning_rate': .05, 'colsample_bytree': 1, 'reg_alpha': 0},
    'SVR': {'kernel': 'rbf', 'C': 2., 'epsilon': 1., 'gamma': 'scale', 'degree': 3},
}


class RGBDInputs:
    """One feature table and tensor batch in matched row order per depth source."""

    def __init__(self, content: bytes, frame: pd.DataFrame, participants, engine: DepthEngine, cache, identities, stats):
        self.content = content
        self.frame = frame
        self.participants = participants
        self.targets = np.asarray([user['target'] for user in participants], dtype=float)
        self.engine = engine
        self.cache = cache
        self.identities = identities
        self.stats = stats
        self.specs = {spec['id']: spec for key in DEPTH_MODELS for spec in rgbd_specs(key)}
        self.matrices = {}
        self.tensors = {}
        self.depth_fields = {}
        self.dinov2_tokens = {}
        self.tensor_masks = {}
        self.aggregates = {}
        self.temporal_available = False

    def observations(self, plan, progress):
        spec = plan['spec']
        if spec:
            statistics = tuple(plan['settings']['preprocessing'].get('participant_statistics', ()))
            key = (spec['id'], statistics)
            if spec['id'] not in self.matrices:
                self.prepare(spec['depth'], progress, selected=(spec,), with_tensor=False)
            if statistics or key not in self.aggregates:
                matrix = aggregate_features(self.matrices[spec['id']], self.participants, spec['features'], statistics)
                if statistics:
                    return matrix, self.targets
                self.aggregates[key] = matrix
            return self.aggregates[key], self.targets
        settings = plan['settings']
        depth = settings['parameters'].get('depth_source')
        model = settings['model']
        if model in (*neural_networks.DINOV2_MODELS, neural_networks.TRANSFORMER_TUNED):
            parameters = settings['parameters']
            if ((parameters['depth_cnn'] and depth not in self.tensors)
                    or (parameters['depth_stats'] and depth not in self.depth_fields)):
                self.prepare(depth, progress, selected=(), with_tensor=parameters['depth_cnn'],
                             with_depth_stats=parameters['depth_stats'])
            tokens = None
            if parameters['visual']:
                unfrozen = parameters['unfrozen_blocks'] if model == neural_networks.TRANSFORMER_TUNED else None
                dtype = settings['visual_encoder']['dtype']
                key = unfrozen, dtype
                if key not in self.dinov2_tokens:
                    self.dinov2_tokens[key] = self._dinov2(progress, dtype, unfrozen)
                tokens = self.dinov2_tokens[key]
            rgb = dinov2_rgb_values(self.frame) if parameters['rgb'] else None
            return neural_networks.DinoSequences(
                self.tensors[depth] if parameters['depth_cnn'] else None, self.participants,
                self.tensor_masks[depth] if parameters['depth_cnn'] else None, rgb,
                self.depth_fields[depth] if parameters['depth_stats'] else None, tokens), self.targets
        if depth:
            if depth not in self.tensors:
                self.prepare(depth, progress, selected=())
            return neural_networks.PhotoSequences(self.tensors[depth], self.participants, self.tensor_masks[depth]), self.targets
        return np.zeros((len(self.participants), 1)), self.targets

    def _dinov2(self, progress, dtype, unfrozen):
        names = self.frame['photo_name'].tolist()
        with open_matched_images(self.content) as load_image:
            images = ((self.identities[name], lambda name=name: load_image(name)) for name in names)
            patches, prefix = self.cache.dinov2_features(
                images, dtype=dtype, final=unfrozen is None, unfrozen_blocks=unfrozen,
                stats=self.stats, notify=lambda count: progress(f'Токены DINOv2 · {count}/{len(names)}'))
        return patches if unfrozen is None else prefix

    def prepare(self, key, progress, *, rows=None, selected=None, with_tensor=True, with_depth_stats=False):
        count = len(self.frame)
        with_tensor = with_tensor and key not in self.tensors
        if with_tensor and count * SIZE**2 * 5 > PIXEL_BUDGET:
            raise ValueError('Тензоры RGBD превышают лимит памяти задания.')
        wanted = selected if selected is not None else self.specs.values()
        specs = [spec for spec in wanted if spec['depth'] == key and spec['id'] not in self.matrices] if count else []
        tables = {spec['id']: [None] * count for spec in specs}
        positions = {name: index for index, name in enumerate(self.frame.get('photo_name', []))}
        tensor = np.empty((count, SIZE, SIZE, 4), dtype=np.uint8) if with_tensor else None
        masks = np.empty((count, SIZE, SIZE), dtype=bool) if with_tensor else None
        source_rows = rows if rows is not None else self.frame.to_dict('records')
        statistics = []
        depth_fields = (np.empty((count, len(DEPTH_STAT_COLUMNS)), dtype=np.float32)
                        if count and (rows is not None or with_depth_stats) else None)
        with open_matched_images(self.content) as load_image:
            for index, row in enumerate(source_rows, 1):
                name = row['photo_name']
                position = positions.get(name)

                def status(stage):
                    progress(f'{stage} · {index}/{len(source_rows)}')

                fields, representations, inputs = self.cache.prepare(
                    self.identities[name], lambda: load_image(name), row, self.engine, key,
                    specs if position is not None else (), tensor=with_tensor and position is not None,
                    statistics=rows is not None or with_depth_stats, notify=status, stats=self.stats)
                if rows is not None:
                    statistics.append({**row, **fields})
                if position is not None:
                    if tensor is not None:
                        tensor[position], masks[position] = inputs
                    if depth_fields is not None:
                        depth_fields[position] = [fields[name] for name in DEPTH_STAT_COLUMNS]
                    for spec_id, values in representations.items():
                        tables[spec_id][position] = values
        for spec in specs:
            self.matrices[spec['id']] = pd.DataFrame(tables[spec['id']], columns=spec['features'])
        if tensor is not None:
            self.tensors[key] = tensor
            self.tensor_masks[key] = masks
        if depth_fields is not None:
            self.depth_fields[key] = depth_fields
        return statistics if rows is not None else None


class AnalysisService:
    def __init__(self, directory: str):
        self.features = FeatureCache()
        self.store = ModelStore(directory, self.features)
        self.depth = DepthEngine()
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='rgb-training')
        self.jobs = {}
        self.manual = {}
        self.lock = threading.Lock()

    def _enqueue(self, task, *args):
        guard = TrainingLock(self.store.directory / '.training.lock')
        try:
            self.executor.submit(task, *args, guard)
        except Exception:
            guard.release()
            raise

    def submit(self, content: bytes) -> str:
        job_id = uuid.uuid4().hex
        with self.lock:
            self.jobs[job_id] = {'id': job_id, 'status': 'running', 'progress': 1, 'message': 'Проверка архива'}
            try:
                self._enqueue(self._run, job_id, content)
            except Exception:
                self.jobs.pop(job_id)
                raise
        return job_id

    def _update(self, job_id: str, **changes):
        with self.lock:
            self.jobs[job_id].update(changes)

    def _run(self, job_id: str, content: bytes, guard: TrainingLock):
        def progress(percent, message):
            self._update(job_id, progress=percent, message=message)

        completion = {'status': 'failed', 'message': 'Обработка не завершена.'}
        stats, identities = Counter(), {}
        try:
            dataset = build_dataset(content, progress, cache=self.features, identities=identities, stats=stats)
            self._update(job_id, dataset=dataset)
            matched = matched_rows(dataset)
            participants, counts, issues = group_participants(matched, timed_only=True)
            split_error = dataset['summary']['csv_error']
            if not split_error and not dataset['summary']['grouped']:
                split_error = 'Для обучения укажите participant_id у каждой фотографии в CSV.'
            temporal_available = len(participants) >= 5
            if not temporal_available:
                participants, counts, issues = group_participants(matched, timed_only=False)
            dataset = {**dataset, 'participants': counts, 'issues': [*dataset['issues'], *issues]}
            split = None
            if not split_error:
                try:
                    split = split_dataset(len(participants))
                except ValueError as error:
                    split_error = str(error)
            # Compact the photo table to precisely the cohort used for modeling.
            used = sorted({i for user in participants for i in user['indices']}) if split else []
            offsets = {index: offset for offset, index in enumerate(used)}
            frame = pd.DataFrame([matched[i] for i in used])
            if split:
                for user in participants:
                    user['indices'] = [offsets[i] for i in user['indices']]
            source = RGBDInputs(content, frame, participants, self.depth, self.features, identities, stats)
            rows = source.prepare(DEFAULT_DEPTH, lambda message: progress(26, message), rows=dataset['rows'])
            dataset = {**dataset, 'rows': rows, 'features': [*FEATURE_COLUMNS, *DEPTH_STAT_COLUMNS]}
            self._update(job_id, dataset=dataset)
            if split_error:
                raise ValueError(split_error)
            source.temporal_available = temporal_available
            progress(28, 'Обучение моделей')
            experiments, plans = self._automatic(source, split, progress)
            report = {'rows_used': len(frame), 'participants_used': len(participants),
                      'split': {name: len(indices) for name, indices in split.items()},
                      'seed': SEED, 'regressors': list(AUTO_MODELS), 'experiments': experiments,
                      'conflicting_participants': sum(row['conflicting_scores'] for row in counts),
                      'cohort_warning': None if temporal_available else
                      'LSTM и Transformer недоступны: нужно пять участников с корректным diff_date. Остальные модели используют расширенный набор участников и фото.'}
            dataset = {**dataset, 'study': {key: report[key] for key in ('participants_used', 'rows_used', 'split')}}
            self._update(job_id, dataset=dataset)
            completion = {'status': 'completed', 'progress': 100, 'result': report, 'plans': plans,
                          'source': source, 'split': split, 'rows_used': len(frame), 'message': 'Сравнение завершено.',
                          'completed_at': datetime.now().astimezone()}
        except Exception as error:
            logger.exception('Dataset analysis failed for job %s', job_id)
            completion['message'] = str(error)
        finally:
            keys = ('feature_hits', 'feature_misses', 'feature_writes', 'feature_rejected',
                    'depth_memory', 'depth_disk', 'depth_missing', 'depth_rejected', 'depth_inference',
                    'dinov2_patches_hits', 'dinov2_patches_writes', 'dinov2_patches_rejected', 'dinov2_patches_write_errors',
                    'dinov2_prefix_hits', 'dinov2_prefix_misses', 'dinov2_prefix_writes',
                    'dinov2_prefix_rejected', 'dinov2_prefix_write_errors')
            completion['cache_stats'] = {key: stats[key] for key in keys}
            logger.info('Dataset cache: %s', completion['cache_stats'])
            with self.lock:
                self.jobs[job_id].update(completion)
                for key, job in self.jobs.items():
                    if key != job_id:
                        for field in ('source', 'split', 'plans'):
                            job.pop(field, None)
                while len(self.jobs) > 5:
                    del self.jobs[next(iter(self.jobs))]
                self.manual.clear()
                guard.release()

    def _automatic(self, source: RGBDInputs, split: dict, progress) -> tuple[list, dict]:
        candidates = [('DummyRegressor', 'baseline', None, None)]
        for spec in source.specs.values():
            if spec['depth'] != DEFAULT_DEPTH:
                continue
            for name, parameters in AUTO_MODELS.items():
                config = {'model': name, 'parameters': parameters, 'representation': spec['id'],
                          'preprocessing': {'scaling': 'standard' if name in ('Ridge', 'ElasticNet', 'SVR') else 'none',
                                            'encoding': 'native' if name == 'CatBoostRegressor' else 'onehot',
                                            'missing': 'median', 'constant': 0, 'outliers': 'none',
                                            'feature_set': 'manual', 'features': spec['features'],
                                            'participant_statistics': []}}
                candidates.append((name, spec['family'], spec, config))
        candidates.extend((name, family, None, config) for name, family, config in neural_networks.automatic_networks())
        rows, plans = [], {}
        cnn_base = None
        decoder_source = None
        for index, (name, family, spec, config) in enumerate(candidates):
            row_id = str(index + 1)
            label = spec['label'] if spec else ('Предсказание медианы' if config is None else image_representation(config))
            row = {'id': row_id, 'name': name, 'family': family, 'method_label': label}
            if spec:
                row['representation'] = spec['id']
            depth = spec['depth'] if spec else (config or {}).get('parameters', {}).get('depth_source')
            if depth in DEPTH_MODELS:
                row['depth_label'] = DEPTH_MODELS[depth][0]
            started = perf_counter()
            def status(message):
                progress(28 + int(67 * index / len(candidates)), f'Обучение моделей · {name} · {label} · {message}')

            try:
                plan = (self._plan(source, split, config, automatic=True) if config else
                        {'spec': None, 'settings': {'model': name, 'parameters': {}},
                         'pipeline': Pipeline([('model', DummyRegressor(strategy='median'))])})
                if name == 'CNN':
                    try:
                        training, calibration = neural_networks.calibration_split(
                            split['train'], plan['settings']['parameters']['seed'])
                    except ValueError:
                        # The plain CNN can still train when no calibration is possible.
                        training, calibration = split['train'], np.empty(0, dtype=int)
                    plan['training_override'] = (training, calibration)
                if family == 'cnn' and plan['settings'].get('boosting'):
                    if cnn_base is None or not len(cnn_base[2]):
                        raise ValueError('Нет обученной общей CNN или достаточной калибровочной выборки Train.')
                    model, details, calibration = cnn_base
                    status('Коррекция на калибровочной части Train')
                    data, targets = source.observations(plan, status)
                    corrected, curve = neural_networks.calibrate_network(
                        model, plan['settings']['boosting'], data, targets, calibration, split['validation'])
                    plan['shared_fit'] = (corrected, {**details, 'curves': [*details['curves'], curve]})
                model_type = plan['settings']['model']
                model, result = self._evaluate(
                    source, split, plan, status, automatic=True,
                    warm_start=decoder_source if model_type == neural_networks.TRANSFORMER_TUNED else None)
                if model_type == neural_networks.TRANSFORMER_DECODER:
                    decoder_source = neural_networks.DecoderWarmStart(
                        model, plan['settings'], source.participants,
                        {key: split[key].copy() for key in ('train', 'validation')},
                        row_id, result['training_seconds'])
                if name == 'CNN':
                    cnn_base = (model, {key: result[key] for key in ('network', 'curves', 'calibration_rows')},
                                calibration)
                plan['trained'] = model
                plan.pop('shared_fit', None)
                row.update(result, seconds=perf_counter() - started)
                plans[row_id] = plan
            except Exception as error:
                logger.exception('Configuration %s / %s failed', label, name)
                row.update(error=f'{type(error).__name__}: {error}', seconds=perf_counter() - started)
            rows.append(row)

        for index, row in enumerate(rows):
            plan = plans.get(row['id'])
            if plan is None:
                continue

            def test_progress(message):
                progress(95 + int(4 * index / len(rows)), f"Итоговая оценка Test · {row['name']} · {message}")

            try:
                test_progress('Прогноз на отложенной выборке')
                data, targets = source.observations(plan, test_progress)
                row['metrics'].update(evaluate(plan['trained'], data, targets, {'test': split['test']}))
            except Exception as error:
                logger.exception('Test evaluation failed for configuration %s', row['id'])
                row['test_error'] = f'{type(error).__name__}: {error}'
        return rows, plans

    def snapshot(self, job_id: str) -> dict | None:
        with self.lock:
            job = self.jobs.get(job_id)
            return None if job is None else deepcopy({key: value for key, value in job.items()
                if key not in ('dataset', 'source', 'plans', 'split')})

    def dataset(self, job_id: str) -> dict | None:
        with self.lock:
            return self.jobs.get(job_id, {}).get('dataset')

    def report_input(self, job_id):
        with self.lock:
            job = self.jobs.get(job_id)
            if job is None:
                raise LookupError('Запуск не найден. Возможно, сервер был перезапущен.')
            if job['status'] != 'completed':
                raise ValueError('Excel-отчёт доступен после успешного завершения анализа.')
            return job['result']['experiments'], job['completed_at']

    def _ready_job(self, job_id: str) -> dict:
        job = self.jobs.get(job_id)
        if not job or 'source' not in job or job['status'] != 'completed':
            raise ValueError('Сначала загрузите датасет с разметкой Big Five.')
        return job

    @staticmethod
    def _plan(source: RGBDInputs, split: dict, config: dict, *, automatic=False) -> dict:
        if not isinstance(config, dict) or not isinstance(config.get('model'), str):
            raise ValueError('Выберите модель.')
        model = config['model']
        if model in neural_networks.SEQUENCE_MODELS and not source.temporal_available:
            raise ValueError(f'Для {model} нужны пять участников с корректным diff_date.')
        spec = None
        if model not in neural_networks.IMAGE_MODELS:
            representation = config.get('representation', f'rgb_hard:{DEFAULT_DEPTH}')
            spec = source.specs.get(representation) if isinstance(representation, str) else None
            if spec is None:
                raise ValueError('Представление недоступно для текущего датасета.')
        if model in neural_networks.NEURAL_MODELS:
            return {'settings': neural_networks.normalize_manual(config, spec=spec), 'spec': spec}
        pipeline, settings = build_tabular(config, spec)
        if model == 'KNeighborsRegressor' and settings['parameters']['n_neighbors'] > len(split['train']):
            raise ValueError('Число соседей превышает размер Train.')
        plan = {'pipeline': pipeline, 'settings': settings, 'spec': spec}
        alternative = regularization_candidate(model, settings['parameters'],
                                              () if automatic else config.get('parameters', {}).keys(),
                                              len(split['train']))
        if alternative is not None:
            plan['alternative'] = build_tabular({**settings, 'parameters': alternative}, spec)
        return plan

    @staticmethod
    def _fit(split: dict, plan: dict, data, targets, progress, *, automatic=False, warm_start=None):
        settings = plan['settings']
        if 'pipeline' in plan:
            base = (plan['pipeline'], settings)
            alternative = plan.pop('alternative', None)
            if alternative is None and settings['model'] not in BOOSTERS:
                progress('Обучение на Train')
                return fit_tabular(clone(plan['pipeline']), data, targets, split['train']), {}
            candidates = (base, alternative) if alternative is not None else (base,)
            tried, best, best_score, last_error = [], None, float('inf'), None
            for index, (pipeline, candidate) in enumerate(candidates, 1):
                progress(f'Настройка сложности · {index}/{len(candidates)}' if alternative else 'Обучение на Train')
                try:
                    if candidate['model'] in BOOSTERS:
                        model, curve = fit_tabular_boosting(pipeline, data, targets, split, candidate['parameters'])
                        details = {'curves': [curve]}
                        score = curve['points'][curve['best_iteration']-1]['validation_mae']
                    else:
                        model = fit_tabular(clone(pipeline), data, targets, split['train'])
                        result = evaluate(model, data, targets, {'validation': split['validation']})
                        score = float(np.mean([metric['mae'] for metric in result['validation']]))
                        details = {}
                except Exception as error:
                    if alternative is None:
                        raise
                    logger.exception('Complexity candidate %s failed', candidate['model'])
                    last_error = error
                    tried.append({'parameters': candidate['parameters'], 'error': str(error)})
                    continue
                tried.append({'parameters': candidate['parameters'], 'validation_mae': score})
                if score < best_score:
                    best_score, best = score, (pipeline, candidate, model, details)
            if best is None:
                raise ValueError('Не удалось обучить ни одного варианта сложности.') from last_error
            plan['pipeline'], plan['settings'], model, details = best
            if alternative is not None:
                details['regularization_candidates'] = tried
            return model, details
        training, calibration = plan.get('training_override', (split['train'], None))
        return neural_networks.fit_network(settings, data, targets, training, split['validation'],
            lambda epoch: progress(f"Эпоха {epoch}/{settings['parameters']['max_epochs']}"),
            spec=plan['spec'], calibration=calibration,
            warm_start=warm_start,
            fallback_reason=('В текущем анализе нет обученного Frozen Decoder.' if automatic
                             else 'Независимый запуск в лаборатории.'))

    def _evaluate(self, source: RGBDInputs, split: dict, plan: dict, progress, *, automatic=False, warm_start=None):
        started = perf_counter()
        data, targets = source.observations(plan, progress)
        model, details = (plan['shared_fit'] if 'shared_fit' in plan
                          else self._fit(split, plan, data, targets, progress, automatic=automatic, warm_start=warm_start))
        selections = {key: split[key] for key in ('train', 'validation')}
        metrics = details.pop('metrics', {})
        remaining = {name: indices for name, indices in selections.items() if name not in metrics}
        if remaining:
            metrics.update(evaluate(model, data, targets, remaining))
        if 'pipeline' in plan and 'curves' not in details and plan['spec'] is not None:
            curve = tabular_curve(model, data, targets, split)
            if curve:
                details['curves'] = [curve]
            else:
                details['curve_on_request'] = True
        if plan['settings']['model'] in neural_networks.TRANSFORMER_MODELS:
            details.update(family='transformer', method_label=image_representation(plan['settings']))
        return model, {'metrics': metrics, 'seconds': perf_counter() - started,
                       'settings': plan['settings'], **(
                           {'method_label': plan['spec']['label'],
                            'extraction': {key: plan['spec'][key] for key in ('features', 'depth_info', 'description', 'formula')
                                           if key in plan['spec']}}
                           if plan['spec'] else {}), **details}

    def learning_curve(self, job_id, row_id):
        with self.lock:
            job = self._ready_job(job_id)
            plan = job['plans'].get(row_id)
            if plan is None:
                plan = self._manual_result(job_id, row_id)['plan']
            if 'pipeline' not in plan:
                raise ValueError('Для этой модели кривая доступна в результате обучения.')
            if 'participant_curve' in plan:
                return plan['participant_curve']
            guard = TrainingLock(self.store.directory / '.training.lock')
        try:
            data, targets = job['source'].observations(plan, lambda _: None)
            curve = participant_curve(plan['pipeline'], data, targets, job['split'])
            with self.lock:
                plan['participant_curve'] = curve
            return curve
        except RuntimeError as error:
            logger.exception('Participant learning curve failed')
            raise ValueError(f'Не удалось построить кривую MAE: {error}') from error
        finally:
            guard.release()

    def preview_manual(self, job_id: str, config: dict) -> dict:
        with self.lock:
            job = self._ready_job(job_id)
            plan = self._plan(job['source'], job['split'], config)
        if plan['settings']['model'] not in neural_networks.IMAGE_MODELS:
            raise ValueError('Выберите нейросеть для обработки фотографий.')
        return neural_networks.manual_preview(plan['settings'])

    def submit_manual(self, job_id: str, config: dict) -> str:
        experiment_id = uuid.uuid4().hex
        with self.lock:
            job = self._ready_job(job_id)
            plan = self._plan(job['source'], job['split'], config)
            self.manual[experiment_id] = {'id': experiment_id, 'dataset_id': job_id, 'config': config,
                                          'status': 'running', 'message': 'Ожидание запуска'}
            try:
                self._enqueue(self._manual_run, experiment_id, job, plan)
            except Exception:
                self.manual.pop(experiment_id)
                raise
        return experiment_id

    def _manual_run(self, experiment_id: str, job: dict, plan: dict, guard: TrainingLock):
        def progress(message):
            with self.lock:
                self.manual[experiment_id]['message'] = message

        completion = {'status': 'failed', 'message': 'Эксперимент не завершён.'}
        try:
            model, result = self._evaluate(job['source'], job['split'], plan, progress)
            completion = {'status': 'completed', 'message': 'Эксперимент завершён.',
                          'result': result, 'model': model, 'plan': plan}
        except Exception as error:
            logger.exception('Manual experiment failed')
            completion['message'] = str(error)
            cause = error
            oom_types = ((MemoryError, neural_networks.torch.OutOfMemoryError)
                         if neural_networks.torch is not None else (MemoryError,))
            while cause is not None:
                message = str(cause).lower()
                if isinstance(cause, oom_types) or any(marker in message for marker in (
                        'out of memory', 'unable to allocate', "can't allocate memory",
                        'cannot allocate memory', 'not enough memory', 'alloc_failed', 'bad_alloc')):
                    completion['message'] = ('Недостаточно RAM или VRAM для выбранной конфигурации. '
                                             'Уменьшите модель или размер батча и повторите запуск.')
                    break
                cause = cause.__cause__ or cause.__context__
        finally:
            with self.lock:
                self.manual[experiment_id].update(completion)
                guard.release()

    def manual_snapshot(self, job_id: str) -> list[dict]:
        with self.lock:
            return [{key: value for key, value in item.items() if key not in ('model', 'plan')}
                    for item in self.manual.values() if item['dataset_id'] == job_id]

    def _manual_result(self, job_id: str, row_id: str) -> dict:
        row = self.manual.get(row_id)
        if not row or row['dataset_id'] != job_id or row['status'] != 'completed':
            raise ValueError('Выберите завершённый ручной эксперимент.')
        return row

    def test_manual(self, job_id: str, row_id: str) -> list[dict]:
        with self.lock:
            job = self._ready_job(job_id)
            row = self._manual_result(job_id, row_id)
            metrics = row['result']['metrics']
            if 'test' not in metrics:
                source = job['source']
                data, targets = source.observations(row['plan'], lambda _: None)
                split = job['split']
                metrics['test'] = evaluate(row['model'], data, targets, {'test': split['test']})['test']
            return metrics['test']

    def submit_prediction_fit(self, job_id: str, row_id: str) -> bool:
        with self.lock:
            job = self._ready_job(job_id)
            model_id = f'{job_id}:{row_id}'
            if self.store.has(model_id):
                return True
            plan = job['plans'].get(row_id)
            if plan is None:
                row = self._manual_result(job_id, row_id)
                plan = row['plan']
                settings = plan['settings']
                label = plan['spec']['label'] if plan['spec'] else image_representation(settings)
                name = settings['model']
                if name == 'CNN' and settings.get('boosting', {}).get('estimator') == 'CatBoostRegressor':
                    name = 'CNN + CatBoost'
                self.store.save(model_id, row['model'], name, label, plan)
            else:
                row = next(row for row in job['result']['experiments'] if row['id'] == row_id)
                self.store.save(model_id, plan['trained'], row['name'], row['method_label'], plan)
            return True


def create_router(service):
    router = APIRouter()

    @router.get('/api/manual/catalog')
    def manual_catalog():
        specs = [spec for key in (DEFAULT_DEPTH, 'midas') for spec in rgbd_specs(key)]
        return {'models': [*catalog(), *(neural_networks.catalog(name) for name in neural_networks.NEURAL_MODELS)],
                'representations': [
                    {'id': spec['id'], 'label': spec['label']+' · '+DEPTH_MODELS[spec['depth']][0],
                     'features': feature_sets(spec)['C'],
                     'mean_features': [name for name in spec['features'] if name != 'dominant_channel']}
                    for spec in specs]}

    @router.post('/api/manual/architecture')
    def manual_architecture(body: dict):
        try:
            return service.preview_manual(body.get('dataset_id'), body.get('config'))
        except ValueError as error:
            return JSONResponse(status_code=422, content={'error': str(error)})

    @router.post('/api/manual', status_code=202)
    def manual_submit(body: dict):
        try:
            return {'id':service.submit_manual(body.get('dataset_id'),body.get('config'))}
        except ValueError as error:
            return JSONResponse(status_code=422,content={'error':str(error)})
        except RuntimeError as error:
            return JSONResponse(status_code=409,content={'error':str(error)})

    @router.post('/api/jobs/{job_id}/curves/{row_id}')
    def learning_curve(job_id: str, row_id: str):
        try:
            return service.learning_curve(job_id, row_id)
        except ValueError as error:
            return JSONResponse(status_code=422, content={'error': str(error)})
        except RuntimeError as error:
            return JSONResponse(status_code=409, content={'error': str(error)})

    @router.post('/api/manual/{row_id}/test')
    def manual_test(row_id: str, body: dict):
        try:
            return service.test_manual(body.get('dataset_id'), row_id)
        except ValueError as error:
            return JSONResponse(status_code=422, content={'error': str(error)})


    @router.get('/api/manual')
    def manual_history(dataset_id: str):
        return service.manual_snapshot(dataset_id)

    def read_photo(file):
        content = file.file.read(30 * 1024**2 + 1)
        if len(content) > 30 * 1024**2:
            raise ValueError('Изображение больше 30 МБ.')
        with Image.open(io.BytesIO(content)) as opened:
            return prepare_rgb(opened).copy()

    @router.get('/api/model')
    def model_status():
        models = service.store.available()
        return {'available': bool(models), 'models': models}

    @router.post('/api/predict-image')
    def predict_image(file: UploadFile = File(...), model_id: str = Form(''), diff_date: str | None = Form(None)):
        try:
            image = read_photo(file)
            features, predicted, model = service.store.analyze_image(model_id, image, service.depth, diff_date=diff_date)
            return {'features': features, 'feature_columns': [*FEATURE_COLUMNS, *DEPTH_STAT_COLUMNS],
                    'prediction': dict(zip(TRAITS, predicted)) if predicted is not None else None, 'model': model,
                    'message': ('Экспериментальный прогноз по изображению, не психологический диагноз.'
                                if model and not model.get('temporal') else
                                'История из одного фото. Разность между соседними снимками отсутствует.'
                                if model else 'Признаки RGBD готовы. Для прогноза нужна выбранная обученная модель.')}
        except (ValueError, OSError) as error:
            logger.exception('Photo analysis failed')
            return JSONResponse(status_code=422, content={'error': str(error)})

    @router.post('/api/predict-history')
    def predict_history(files: list[UploadFile] = File(...), diff_dates: list[str] | None = Form(None),
                        model_id: str = Form(...)):
        try:
            if not 1 <= len(files) <= 100:
                raise ValueError('Загрузите от 1 до 100 фотографий одного участника.')
            if sum(file.size or 0 for file in files) > 200 * 1024**2:
                raise ValueError('Общий размер фотографий должен быть не больше 200 МБ.')
            metadata = service.store.metadata(model_id)
            if metadata['temporal'] and (len(files) > 1 or metadata['requires_single_date'] or diff_dates):
                if len(files) != len(diff_dates or []):
                    raise ValueError('Укажите diff_date в секундах для каждого фото.')
                order, gaps, seconds = order_history((index, photo_key(file.filename), parse_diff_date(value))
                                            for index, (file, value) in enumerate(zip(files, diff_dates, strict=True)))
            else:
                order = range(len(files))
                gaps, seconds = ([0.], [None]) if metadata['temporal'] else ([], [])
            prediction, model = service.store.analyze_history(
                model_id, len(files), lambda index: read_photo(files[order[index]]), gaps, seconds, service.depth)
            return {'prediction': dict(zip(TRAITS, prediction)), 'model': model, 'photos': len(files),
                    'message': f'Экспериментальный прогноз · {len(files)} фото.'}
        except (ValueError, OSError) as error:
            return JSONResponse(status_code=422, content={'error': str(error)})

    @router.post('/api/depth-preview')
    def depth_preview(file: UploadFile = File(...), method: str = Form(...)):
        try:
            image = read_photo(file)
            depth, metadata = service.depth.get(image, method)
            preview = Image.fromarray(np.rint(depth*255).astype(np.uint8))
            preview.thumbnail((900, 900), Image.Resampling.BILINEAR)
            output = io.BytesIO()
            preview.save(output, format='PNG')
            return {'png': base64.b64encode(output.getvalue()).decode('ascii'), 'depth': metadata,
                    'shape': list(depth.shape)}
        except (ValueError, OSError) as error:
            logger.exception('Depth preview failed')
            return JSONResponse(status_code=422, content={'error': str(error)})

    @router.post('/api/datasets', status_code=202)
    def submit_dataset(file: UploadFile = File(...)):
        content = file.file.read(200 * 1024**2 + 1)
        if len(content) > 200 * 1024**2:
            return JSONResponse(status_code=413, content={'error': 'ZIP должен быть не больше 200 МБ.'})
        try:
            job_id = service.submit(content)
        except ValueError as error:
            return JSONResponse(status_code=422, content={'error': str(error)})
        except RuntimeError as error:
            return JSONResponse(status_code=409, content={'error': str(error)})
        except OSError:
            logger.exception('Could not start ZIP analysis')
            return JSONResponse(status_code=503, content={'error': 'Нет доступа к локальному хранилищу моделей. Проверьте права на каталог RGB_MODEL_DIR.'})
        return {'job_id': job_id}

    @router.get('/api/jobs/{job_id}')
    def job_status(job_id: str):
        job = service.snapshot(job_id)
        return job if job else JSONResponse(status_code=404, content={'error': 'Запуск не найден. Возможно, сервер был перезапущен.'})

    @router.post('/api/jobs/{job_id}/models/{row_id}', status_code=202)
    def fit_model(job_id: str, row_id: str):
        try:
            ready = service.submit_prediction_fit(job_id, row_id)
            return {'model_id': f'{job_id}:{row_id}', 'ready': ready}
        except ValueError as error:
            return JSONResponse(status_code=422, content={'error': str(error)})
        except RuntimeError as error:
            return JSONResponse(status_code=409, content={'error': str(error)})

    @router.get('/api/jobs/{job_id}/dataset')
    def job_dataset(job_id: str):
        dataset = service.dataset(job_id)
        if dataset is None:
            return JSONResponse(status_code=404, content={'error': 'Статистика пока недоступна.'})
        return dataset

    @router.get('/api/jobs/{job_id}/report.xlsx')
    def job_report(job_id: str):
        try:
            experiments, completed_at = service.report_input(job_id)
        except LookupError as error:
            return JSONResponse(status_code=404, content={'error': str(error)})
        except ValueError as error:
            return JSONResponse(status_code=409, content={'error': str(error)})
        try:
            from .ocean_report import ocean_xlsx

            content = ocean_xlsx(experiments)
        except Exception:
            logger.exception('Could not generate Excel report for job %s', job_id)
            return JSONResponse(status_code=500, content={'error': 'Не удалось сформировать Excel-отчёт.'})
        filename = f'OCEAN_Results_{completed_at:%Y-%m-%d_%H-%M-%S}.xlsx'
        return Response(content, media_type='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
                        headers={'Content-Disposition': f'attachment; filename="{filename}"'})

    @router.get('/api/jobs/{job_id}/csv')
    def job_csv(job_id: str):
        dataset = service.dataset(job_id)
        if dataset is None:
            return JSONResponse(status_code=404, content={'error': 'Таблица пока недоступна.'})
        return Response(export_csv(dataset), media_type='text/csv; charset=utf-8',
                        headers={'Content-Disposition': 'attachment; filename="rgbd_dataset.csv"'})

    return router


service = AnalysisService(os.environ.get('RGB_MODEL_DIR', str(Path(__file__).resolve().parent.parent / 'artifacts' / 'models')))
router = create_router(service)
