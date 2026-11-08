"""Synthetic browser fixture; intentional Ridge failure tests error history."""
import backend.service as service_module
from manual_test_server import app, service

service.jobs['fixture2'] = dict(service.jobs['fixture'], id='fixture2')
_original_run_cv = service_module.run_cv

def _run_with_test_failure(dataset, config, progress, splits):
    if config.get('model') == 'Ridge' and config.get('parameters', {}).get('alpha') == 777:
        raise ValueError('Искусственная ошибка проверки')
    return _original_run_cv(dataset, config, progress, splits)

service_module.run_cv = _run_with_test_failure
