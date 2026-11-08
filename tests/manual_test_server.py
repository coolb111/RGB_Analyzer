"""Synthetic seeded server for manual_map_browser.cjs; no personal data."""
from test_automatic import fixture, small_candidates
from backend.app import app
from backend.service import service, public_metadata
from backend.dataset import build_dataset
from backend.auto_training import train_best

dataset = build_dataset(fixture(groups=True))
pipeline, metadata = train_best(dataset, candidate_list=small_candidates())
metadata = service.store.save(pipeline, metadata)
service.jobs['fixture'] = {
    'id': 'fixture', 'status': 'completed', 'progress': 100, 'message': 'Готово',
    'result': public_metadata(metadata), 'dataset': dataset, 'split_indices': metadata['split_indices'],
}
