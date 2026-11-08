"""Background dataset jobs and inference API, independent of legacy endpoints."""
import io
import json
import csv
import logging
import os
from pathlib import Path
import threading
import time
import uuid
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor

from fastapi import APIRouter, File, UploadFile
from fastapi.responses import JSONResponse, Response
from PIL import Image
from sklearn.multioutput import MultiOutputRegressor

from .auto_training import train_best
from .dataset import FEATURE_COLUMNS, TRAITS, build_dataset, export_csv
from .model_store import ModelStore, TrainingLock, _json_safe
from .rgb_features import extract_rgb_features
from .manual_experiments import catalog, build_manual, run_cv, run_test

logger = logging.getLogger(__name__)


def public_metadata(metadata):
    return {k: v for k, v in metadata.items() if k not in ('comparisons', 'split_indices', 'parameters')}


class AnalysisService:
    def __init__(self, directory):
        self.store = ModelStore(directory)
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='rgb-training')
        self.jobs = {}
        self.manual = {}
        self.manual_completion_sequence = 0
        self.lock = threading.Lock()

    def submit(self, content):
        guard = TrainingLock(self.store.directory / '.training.lock')
        job_id = uuid.uuid4().hex
        try:
            with self.lock:
                while len(self.jobs) >= 5:
                    oldest = next((key for key, value in self.jobs.items() if value['status'] in ('completed', 'failed')), None)
                    if oldest is None:
                        raise RuntimeError('Дождитесь завершения текущих задач.')
                    del self.jobs[oldest]
                self.jobs[job_id] = {'id': job_id, 'status': 'running', 'progress': 1, 'message': 'Проверка архива'}
            self.executor.submit(self._run, job_id, content, guard)
        except Exception:
            guard.release()
            raise
        return job_id

    def _update(self, job_id, **changes):
        with self.lock:
            self.jobs[job_id].update(changes)

    def _run(self, job_id, content, guard):
        def progress(percent, message):
            self._update(job_id, progress=percent, message=message)
        try:
            dataset = build_dataset(content, progress)
            self._update(job_id, dataset=dataset)
            summary = dataset['summary']
            if summary['csv_error'] or summary['matched'] < 10:
                reason = summary['csv_error'] or 'Для обучения нужны минимум 10 сопоставленных изображений. Статистика доступна.'
                self._update(job_id, status='completed', progress=100, message=reason, result=None)
                return
            try:
                pipeline, metadata = train_best(dataset, progress)
            except ValueError as error:
                self._update(job_id, status='failed', message=str(error))
                return
            progress(97, 'Активация модели и предобработки')
            metadata = self.store.save(pipeline, metadata)
            experiment_log = {
                'created_at': metadata['created_at'], 'model_version': metadata['model_version'],
                'seed': metadata['seed'], 'folds': metadata['folds'], 'grouped': metadata['grouped'],
                'rows_used': metadata['rows_used'], 'train_rows': metadata['train_rows'], 'test_rows': metadata['test_rows'],
                'selection_metric': metadata['selection_metric'], 'winner': metadata['name'],
                'winner_settings': metadata['settings'], 'winner_cv_mae': metadata['selection_cv_mae'],
                'winner_cv_metrics': metadata['cv_metrics'], 'winner_test_metrics': metadata['test_metrics'],
                'baseline_test_metrics': metadata['baseline_test_metrics'],
                'comparisons': metadata['comparisons'], 'unavailable': metadata['unavailable'],
                'feature_set_comparison': metadata['feature_set_comparison'], 'feature_set_pairwise': metadata['feature_set_pairwise'],
            }
            try:
                # Aggregate metrics and settings only: no photos, targets, IDs or model pickle.
                log_dir = self.store.directory / 'experiment_logs'
                log_dir.mkdir(parents=True, exist_ok=True)
                temporary = log_dir / f'{job_id}.tmp'
                temporary.write_text(json.dumps(experiment_log, ensure_ascii=False, allow_nan=False, indent=2), encoding='utf-8')
                os.replace(temporary, log_dir / f'{job_id}.json')
                saved_log = True
            except (OSError, TypeError, ValueError):
                logger.exception('Unable to save aggregated experiment log')
                saved_log = False
            result = public_metadata(metadata)
            result['experiment_log_saved'] = saved_log
            message = 'Модель обучена и активна до остановки сервера' if saved_log else 'Модель активна; журнал доступен только до остановки сервера.'
            self._update(job_id, status='completed', progress=100, message=message, result=result, experiment_log=experiment_log, split_indices=metadata['split_indices'])
        except ValueError as error:
            self._update(job_id, status='failed', message=str(error))
        except Exception:
            logger.exception('Automatic RGB job failed')
            self._update(job_id, status='failed', message='Не удалось завершить обработку. Предыдущая активная модель не изменена.')
        finally:
            guard.release()

    def snapshot(self, job_id, include_dataset=False):
        with self.lock:
            job = self.jobs.get(job_id)
            if job is None:
                return None
            return {k: v for k, v in job.items() if include_dataset or k not in ('dataset', 'experiment_log', 'split_indices')}

    def submit_manual(self, dataset_id, config):
        job = self.snapshot(dataset_id, include_dataset=True)
        if not job or job.get('status') != 'completed' or not job.get('result') or 'dataset' not in job or 'split_indices' not in job:
            raise ValueError('Сначала успешно обучите модель на ZIP-датасете.')
        pipeline, normalized = build_manual(config)  # Validate before submitting a background task.
        if normalized['model'] == 'KNeighborsRegressor':
            smallest = min(len(fold['train']) for fold in job['split_indices']['cv'])
            if normalized['parameters']['n_neighbors'] > smallest:
                raise ValueError(f'Число соседей не должно превышать {smallest}: это размер наименьшего обучающего фолда.')
        experiment_id=uuid.uuid4().hex
        split=job['split_indices']
        model=pipeline.named_steps['model']
        inner=model.estimator if isinstance(model,MultiOutputRegressor) else model
        model_params=inner.get_params(deep=False)
        split_info={'dataset_id':dataset_id,'train_rows':len(split['train']),'test_rows':len(split['test']),
                    'folds':len(split['cv']),'grouped':bool(job['result'].get('grouped',any('participant_id' in row for row in job['dataset']['rows']))),
                    'seed':job['result'].get('seed',42),
                    'fold_sizes':[{'train':len(f['train']),'validation':len(f['validation'])} for f in split['cv']]}
        with self.lock:
            self.manual[experiment_id]={'id':experiment_id,'dataset_id':dataset_id,'dataset':job['dataset'],
                'split_indices':split,'split':split_info,'config':_json_safe(normalized),
                'random_state':model_params.get('random_state',model_params.get('random_seed')),
                'created_at':datetime.now(timezone.utc).isoformat(),'status':'running','message':'Ожидание запуска'}
        self.executor.submit(self._manual_run,experiment_id,normalized)
        return experiment_id

    def _manual_run(self, experiment_id, config):
        started=time.perf_counter()
        def progress(message):
            with self.lock: self.manual[experiment_id]['message']=message
        try:
            result=run_cv(self.manual[experiment_id]['dataset'],config,progress,self.manual[experiment_id]['split_indices'])
            result['id']=experiment_id
            with self.lock:
                self.manual_completion_sequence+=1
                self.manual[experiment_id].update(status='completed',message='Кросс-валидация завершена',
                    result=_json_safe(result),completed_at=datetime.now(timezone.utc).isoformat(),
                    completion_order=self.manual_completion_sequence,duration_seconds=time.perf_counter()-started)
        except Exception as error:
            logger.exception('Manual experiment failed')
            with self.lock: self.manual[experiment_id].update(status='failed',message=str(error),
                completed_at=datetime.now(timezone.utc).isoformat(),duration_seconds=time.perf_counter()-started)

    def submit_final(self, experiment_id):
        with self.lock:
            item=self.manual.get(experiment_id)
            if not item or item['status']!='completed': raise ValueError('Эксперимент ещё не завершён.')
            if item.get('test_status')=='running': raise ValueError('Финальная оценка уже выполняется.')
            item.update(test_status='running',test_message='Оценка на независимой тестовой части')
        self.executor.submit(self._manual_final,experiment_id)

    def _manual_final(self, experiment_id):
        try:
            item=self.manual[experiment_id]; result=run_test(item['dataset'],item['result'],item['split_indices'])
            with self.lock: item.update(test_status='completed',test_result=_json_safe(result),test_message='Финальная оценка завершена')
        except Exception as error:
            logger.exception('Final evaluation failed')
            with self.lock: self.manual[experiment_id].update(test_status='failed',test_message=str(error))

    def manual_snapshot(self, experiment_id=None):
        with self.lock:
            items=[self.manual[experiment_id]] if experiment_id in self.manual else ([] if experiment_id else list(self.manual.values()))
            return [{k:v for k,v in item.items() if k not in ('dataset','split_indices')} for item in items]


def create_router(service):
    router = APIRouter()

    @router.get('/api/manual/catalog')
    def manual_catalog():
        return catalog()

    @router.post('/api/manual', status_code=202)
    def manual_submit(body: dict):
        try:
            return {'id':service.submit_manual(body.get('dataset_id'),body.get('config'))}
        except ValueError as error:
            return JSONResponse(status_code=422,content={'error':str(error)})

    @router.get('/api/manual')
    def manual_history(dataset_id: str = ''):
        return [item for item in service.manual_snapshot() if not dataset_id or item['dataset_id']==dataset_id]

    @router.get('/api/manual/{experiment_id}')
    def manual_status(experiment_id: str):
        items=service.manual_snapshot(experiment_id)
        return items[0] if items else JSONResponse(status_code=404,content={'error':'Эксперимент не найден.'})

    @router.post('/api/manual/{experiment_id}/test', status_code=202)
    def manual_final(experiment_id: str):
        try: service.submit_final(experiment_id); return {'status':'running'}
        except ValueError as error: return JSONResponse(status_code=422,content={'error':str(error)})

    @router.get('/api/manual/{experiment_id}/csv')
    def manual_csv(experiment_id: str, source: str = 'cv'):
        items=service.manual_snapshot(experiment_id)
        if not items or source not in ('cv','test'): return JSONResponse(status_code=404,content={'error':'Результат не найден.'})
        item=items[0]; result=item.get('result',{}) if source=='cv' else item.get('test_result',{})
        if not result.get('predictions'): return JSONResponse(status_code=404,content={'error':'Прогнозы пока недоступны.'})
        output=io.StringIO();writer=csv.writer(output,delimiter=';');writer.writerow(['source','row','photo_name','fold',*[f'{t}_test' for t in TRAITS],*[f'{t}_predicted' for t in TRAITS]])
        for row in result['predictions']:
            photo=row.get('photo_name','')
            if photo.lstrip().startswith(('=','+','-','@','\t','\r')): photo="'"+photo
            writer.writerow([row['source'],row['row'],photo,row.get('fold',''),*row['actual'],*row['predicted']])
        return Response(output.getvalue().encode('utf-8-sig'),media_type='text/csv; charset=utf-8',headers={'Content-Disposition':'attachment; filename="manual_predictions.csv"'})

    @router.get('/api/model')
    def model_status():
        try:
            saved = service.store.load()
            return {'available': saved is not None, 'model': public_metadata(saved['metadata']) if saved else None}
        except Exception:
            return {'available': False, 'model': None, 'message': 'Сохранённую модель не удалось загрузить. Требуется повторное обучение.'}

    @router.post('/api/predict-image')
    def predict_image(file: UploadFile = File(...)):
        if service.store.load() is None:
            return JSONResponse(status_code=409, content={'error': 'Нет активной обученной модели. Сначала загрузите датасет с изображениями и результатами опросника для обучения.'})
        try:
            content = file.file.read(30 * 1024**2 + 1)
            if len(content) > 30 * 1024**2:
                raise ValueError('Изображение больше 30 МБ.')
            with Image.open(io.BytesIO(content)) as image:
                features = extract_rgb_features(image)
        except Exception:
            return JSONResponse(status_code=422, content={'error': 'Не удалось прочитать изображение. Поддерживаются PNG, JPEG, WEBP, BMP и GIF до 30 МБ.'})
        try:
            result = service.store.predict(features)
        except Exception:
            result = None
            message = 'Сохранённую модель не удалось применить. Загрузите обучающий датасет. RGB-признаки доступны.'
        else:
            message = 'Модель пока не обучена. Загрузите ZIP с изображениями и результатами опросника.' if result is None else 'Экспериментальный прогноз по изображению, не психологический диагноз.'
        return {'features': features, 'feature_columns': FEATURE_COLUMNS, 'prediction': dict(zip(TRAITS, result[0])) if result else None,
                'model': public_metadata(result[1]) if result else None, 'message': message}

    @router.post('/api/datasets', status_code=202)
    def submit_dataset(file: UploadFile = File(...)):
        content = file.file.read(200 * 1024**2 + 1)
        if len(content) > 200 * 1024**2:
            return JSONResponse(status_code=413, content={'error': 'ZIP должен быть не больше 200 МБ.'})
        try:
            job_id = service.submit(content)
        except RuntimeError as error:
            return JSONResponse(status_code=409, content={'error': str(error)})
        except OSError:
            return JSONResponse(status_code=503, content={'error': 'Нет доступа к локальному хранилищу моделей. Проверьте права на каталог RGB_MODEL_DIR.'})
        return {'job_id': job_id}

    @router.get('/api/jobs/{job_id}')
    def job_status(job_id: str):
        job = service.snapshot(job_id)
        return job if job else JSONResponse(status_code=404, content={'error': 'Запуск не найден. Возможно, сервер был перезапущен.'})

    @router.get('/api/jobs/{job_id}/dataset')
    def job_dataset(job_id: str):
        job = service.snapshot(job_id, include_dataset=True)
        if not job or 'dataset' not in job:
            return JSONResponse(status_code=404, content={'error': 'Статистика пока недоступна.'})
        return job['dataset']

    @router.get('/api/jobs/{job_id}/experiments')
    def job_experiments(job_id: str):
        job = service.snapshot(job_id, include_dataset=True)
        if not job or 'experiment_log' not in job:
            return JSONResponse(status_code=404, content={'error': 'Журнал экспериментов пока недоступен.'})
        return job['experiment_log']

    @router.get('/api/jobs/{job_id}/csv')
    def job_csv(job_id: str):
        job = service.snapshot(job_id, include_dataset=True)
        if not job or 'dataset' not in job:
            return JSONResponse(status_code=404, content={'error': 'Таблица пока недоступна.'})
        return Response(export_csv(job['dataset']['rows']), media_type='text/csv; charset=utf-8',
                        headers={'Content-Disposition': 'attachment; filename="rgb_dataset.csv"'})

    return router


service = AnalysisService(os.environ.get('RGB_MODEL_DIR', str(Path(__file__).resolve().parent.parent / 'artifacts' / 'models')))
router = create_router(service)
