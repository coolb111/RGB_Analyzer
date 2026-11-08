import csv
import io
import tempfile
import time
import unittest

import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient

from test_automatic import fixture
from backend.dataset import build_dataset
from backend.service import AnalysisService, create_router
from backend.manual_experiments import build_manual
from backend.auto_training import split_dataset


class ManualTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.service=AnalysisService(self.tmp.name)
        self.dataset=build_dataset(fixture(groups=True))
        import pandas as pd
        train,test,folds=split_dataset(pd.DataFrame(self.dataset['rows']))
        splits={'train':train.tolist(),'test':test.tolist(),'cv':[{'train':a.tolist(),'validation':b.tolist()} for a,b in folds]}
        self.service.jobs['synthetic']={'id':'synthetic','status':'completed','result':{'ok':True},'dataset':self.dataset,'split_indices':splits}
        self.marker=object();self.service.store._cached=self.marker
        app=FastAPI();app.include_router(create_router(self.service));self.client=TestClient(app)

    def tearDown(self):
        self.service.executor.shutdown(wait=True);self.client.close();self.tmp.cleanup()

    def wait(self,ident,field='status'):
        for _ in range(400):
            item=self.client.get('/api/manual/'+ident).json()
            if item.get(field) not in (None,'running'):return item
            time.sleep(.05)
        self.fail('Timeout')

    def test_catalog_and_validation(self):
        cat=self.client.get('/api/manual/catalog').json()
        self.assertEqual(len(cat['models']),17)
        self.assertNotIn('O_test',cat['numeric']+cat['categorical'])
        self.assertEqual(cat['feature_sets']['C'],cat['numeric']+cat['categorical'])
        self.assertEqual(self.client.post('/api/manual',json={'dataset_id':'synthetic','config':{'model':'Ridge','parameters':{'alpha':-1}}}).status_code,422)
        self.assertEqual(self.client.post('/api/manual',json={'dataset_id':'synthetic','config':{'model':'Ridge','preprocessing':{'feature_set':'manual','features':['O_test']}}}).status_code,422)
        self.assertEqual(self.client.post('/api/manual',json={'dataset_id':'synthetic','config':{'model':'KNeighborsRegressor','parameters':{'n_neighbors':100}}}).status_code,422)

    def test_cv_final_history_and_active_model(self):
        config={'model':'Ridge','parameters':{'alpha':4.0},'preprocessing':{'feature_set':'manual','features':['mean_r','mean_g','channel_order'],'scaling':'minmax','encoding':'ordinal','outliers':'quantile','missing':'constant','constant':3}}
        ids=[]
        maes=[]
        for alpha in (4.0,8.0):
            config['parameters']['alpha']=alpha
            response=self.client.post('/api/manual',json={'dataset_id':'synthetic','config':config});self.assertEqual(response.status_code,202,response.text)
            ident=response.json()['id'];ids.append(ident);item=self.wait(ident);self.assertEqual(item['status'],'completed',item)
            self.assertEqual(len(item['result']['cv_metrics']),5);self.assertNotIn('test_result',item)
            self.assertEqual(item['result']['settings']['parameters']['alpha'],alpha)
            maes.append(item['result']['cv_mae'])
        self.assertNotEqual(maes[0],maes[1])
        self.assertEqual(len(self.client.get('/api/manual?dataset_id=synthetic').json()),2)
        cv=self.client.get('/api/manual/'+ids[0]+'/csv?source=cv');rows=list(csv.DictReader(io.StringIO(cv.text.lstrip('\ufeff')),delimiter=';'))
        self.assertTrue(rows);self.assertEqual({row['source'] for row in rows},{'cv'})
        self.assertTrue(all(row['photo_name'].startswith('fake_') for row in rows))
        original=self.service.jobs['synthetic']['split_indices']
        self.assertEqual({int(row['row']) for row in rows},set(original['train']))
        for fold_number,fold in enumerate(original['cv'],1):
            expected={original['train'][i] for i in fold['validation']}
            self.assertEqual({int(row['row']) for row in rows if int(row['fold'])==fold_number},expected)
        self.assertEqual(self.client.get('/api/manual/'+ids[0]+'/csv?source=test').status_code,404)
        self.assertEqual(self.client.post('/api/manual/'+ids[0]+'/test').status_code,202)
        item=self.wait(ids[0],'test_status');self.assertEqual(item['test_status'],'completed',item)
        test=self.client.get('/api/manual/'+ids[0]+'/csv?source=test');test_rows=list(csv.DictReader(io.StringIO(test.text.lstrip('\ufeff')),delimiter=';'))
        self.assertEqual({row['source'] for row in test_rows},{'test'})
        self.assertEqual({int(row['row']) for row in test_rows},set(original['test']))
        self.assertFalse({row['row'] for row in rows}&{row['row'] for row in test_rows})
        self.assertIs(self.service.store._cached,self.marker)
        restarted=AnalysisService(self.tmp.name)
        try:self.assertEqual(restarted.manual_snapshot(),[])
        finally:restarted.executor.shutdown(wait=True)

    def test_fold_fitted_constant_and_missing_guard(self):
        config={'model':'Ridge','preprocessing':{'missing':'none'}}
        pipe,_=build_manual(config)
        import pandas as pd
        from backend.dataset import FEATURE_COLUMNS,TARGETS
        frame=pd.DataFrame(self.dataset['rows']);X=frame[FEATURE_COLUMNS].copy();y=frame[TARGETS].to_numpy()
        X.loc[0,'mean_r']=np.nan
        with self.assertRaises(ValueError):pipe.fit(X,y)
        pipe,_=build_manual({'model':'Ridge','preprocessing':{'missing':'constant','constant':17,'outliers':'iqr'}})
        pipe.fit(X,y)
        self.assertEqual(pipe.named_steps['statistics'].fill_values_['mean_r'],17)

    def test_cv_does_not_consult_held_out_targets(self):
        from backend.manual_experiments import run_cv
        config={'model':'Ridge','parameters':{'alpha':3},'preprocessing':{'feature_set':'C','encoding':'onehot'}}
        split=self.service.jobs['synthetic']['split_indices']
        first=run_cv(self.dataset,config,lambda _:None,split)
        changed={'rows':[dict(row) for row in self.dataset['rows']],'summary':self.dataset['summary']}
        from backend.dataset import TARGETS
        for index in split['test']:
            for col in TARGETS: changed['rows'][index][col]=100-changed['rows'][index][col]
        second=run_cv(changed,config,lambda _:None,split)
        self.assertEqual(first['cv_mae'],second['cv_mae'])
        self.assertEqual(first['predictions'],second['predictions'])


if __name__=='__main__':unittest.main()
