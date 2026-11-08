"""History stores every run and replays only the selected dataset's settings."""
import tempfile
import time
import threading
from concurrent.futures import ThreadPoolExecutor
import unittest
from unittest.mock import patch

import pandas as pd
from fastapi import FastAPI
from fastapi.testclient import TestClient

from test_automatic import fixture
from backend.auto_training import split_dataset
from backend.dataset import build_dataset
from backend.service import AnalysisService, create_router


class ManualHistoryTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.service=AnalysisService(self.tmp.name)
        dataset=build_dataset(fixture(groups=True));train,test,folds=split_dataset(pd.DataFrame(dataset['rows']))
        splits={'train':train.tolist(),'test':test.tolist(),'cv':[{'train':a.tolist(),'validation':b.tolist()} for a,b in folds]}
        for ident in ('dataset-a','dataset-b'):
            self.service.jobs[ident]={'id':ident,'status':'completed','result':{'grouped':True,'seed':42},'dataset':dataset,'split_indices':splits}
        self.marker=object();self.service.store._cached=self.marker
        app=FastAPI();app.include_router(create_router(self.service));self.client=TestClient(app)

    def tearDown(self):
        self.service.executor.shutdown(wait=True);self.client.close();self.tmp.cleanup()

    def run_job(self,config,dataset='dataset-a'):
        response=self.client.post('/api/manual',json={'dataset_id':dataset,'config':config});self.assertEqual(response.status_code,202,response.text)
        ident=response.json()['id']
        for _ in range(600):
            item=self.client.get('/api/manual/'+ident).json()
            if item['status']!='running':return item
            time.sleep(.05)
        self.fail('Experiment timed out')

    def test_history_replay_failure_isolation_and_restart(self):
        config={'model':'RandomForestRegressor','parameters':{'n_estimators':10,'max_depth':3},
                'preprocessing':{'feature_set':'manual','features':['mean_r','mean_g','dominant_channel'],
                                 'scaling':'minmax','encoding':'drop','missing':'constant','constant':7,'outliers':'iqr'}}
        first=self.run_job(config);self.assertEqual(first['status'],'completed',first);self.assertEqual(first['random_state'],42);self.assertEqual(first['result']['id'],first['id'])
        config['parameters']['max_depth']=6;second=self.run_job(config);self.assertEqual(second['status'],'completed',second)
        svr=self.run_job({'model':'SVR','parameters':{'kernel':'linear'},'preprocessing':{'encoding':'onehot','feature_set':'C'}})
        self.assertEqual(svr['status'],'completed',svr)
        replay=self.run_job(first['result']['settings']);self.assertEqual(replay['status'],'completed',replay)
        self.assertEqual(first['result']['settings'],replay['result']['settings'])
        self.assertEqual(first['result']['settings']['preprocessing']['features'],['mean_r','mean_g','dominant_channel'])
        self.assertEqual(first['result']['settings']['preprocessing']['effective_features'],['mean_r','mean_g'])
        self.assertEqual(first['result']['predictions'],replay['result']['predictions'])
        with patch('backend.service.run_cv',side_effect=RuntimeError('synthetic failure')):
            failed=self.run_job(config)
        self.assertEqual(failed['status'],'failed');self.assertIn('synthetic failure',failed['message'])
        self.assertEqual(failed['config']['parameters']['max_depth'],6)
        history=self.client.get('/api/manual?dataset_id=dataset-a').json()
        self.assertEqual(len(history),5);self.assertEqual(len({x['id'] for x in history}),5)
        self.assertTrue(all(x['dataset_id']=='dataset-a' and x['created_at'] and x['split']['grouped'] for x in history))
        self.assertEqual([x['completion_order'] for x in history if x['status']=='completed'],[1,2,3,4])
        self.assertNotIn('result',failed);self.assertEqual(len(history[0]['result']['cv_metrics']),5)
        other=self.run_job(config,dataset='dataset-b');self.assertEqual(other['status'],'completed')
        self.assertEqual(len(self.client.get('/api/manual?dataset_id=dataset-a').json()),5)
        self.assertEqual(len(self.client.get('/api/manual?dataset_id=dataset-b').json()),1)
        self.assertIs(self.service.store._cached,self.marker)
        self.service.jobs.pop('dataset-a');response=self.client.post('/api/manual',json={'dataset_id':'dataset-a','config':first['result']['settings']})
        self.assertEqual(response.status_code,422)
        restarted=AnalysisService(self.tmp.name)
        try:self.assertEqual(restarted.manual_snapshot(),[])
        finally:restarted.executor.shutdown(wait=True)


    def test_completion_order_follows_actual_completion(self):
        self.service.executor.shutdown(wait=True)
        self.service.executor=ThreadPoolExecutor(max_workers=2)
        started=threading.Event();release=threading.Event()
        def fake_cv(dataset,config,progress,splits):
            if config['parameters']['alpha']==1:
                started.set()
                if not release.wait(10):raise RuntimeError('test timeout')
            return {'settings':config,'cv_mae':float(config['parameters']['alpha']),'cv_metrics':[],
                    'seconds':0,'feature_count':1,'folds':len(splits['cv']),'predictions':[]}
        def submit(alpha):
            response=self.client.post('/api/manual',json={'dataset_id':'dataset-a','config':{'model':'Ridge','parameters':{'alpha':alpha}}})
            self.assertEqual(response.status_code,202,response.text);return response.json()['id']
        def wait(ident):
            for _ in range(200):
                item=self.client.get('/api/manual/'+ident).json()
                if item['status']!='running':return item
                time.sleep(.05)
            self.fail('Experiment timed out')
        with patch('backend.service.run_cv',side_effect=fake_cv):
            try:
                first=submit(1);self.assertTrue(started.wait(5));second=submit(2)
                finished_second=wait(second);self.assertEqual(finished_second['completion_order'],1)
                release.set();finished_first=wait(first);self.assertEqual(finished_first['completion_order'],2)
                self.assertEqual(finished_first['status'],'completed')
            finally:release.set()


if __name__=='__main__':unittest.main()
