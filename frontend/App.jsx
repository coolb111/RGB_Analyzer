import {useCallback, useEffect, useRef, useState} from 'react';
import {createRoot} from 'react-dom/client';
import {Analysis} from './Analysis.jsx';
import {Laboratory} from './Laboratory.jsx';
import {Statistics} from './Statistics.jsx';
import {request} from './api.js';
import {approaches, splitNames} from './report.js';
import './styles.css';

function readTheme() {
  try { return localStorage.getItem('rgb-theme') === 'dark' ? 'dark' : 'light'; }
  catch { return 'light'; }
}

const workspaceKey = 'rgb-active-analysis';
const attemptedDownloads = new Set();
const defaultWorkspace = {
  jobId: null, datasetName: '', page: 'analysis', comparisonView: 'overview',
  comparisonSplit: 'validation', labSplit: 'validation',
};

function readWorkspace() {
  try {
    const saved = JSON.parse(localStorage.getItem(workspaceKey));
    if (typeof saved?.jobId !== 'string' || !saved.jobId) return defaultWorkspace;
    return {
      jobId: saved.jobId,
      datasetName: typeof saved.datasetName === 'string' ? saved.datasetName : '',
      page: ['analysis','statistics','lab'].includes(saved.page) ? saved.page : 'analysis',
      comparisonView: Object.hasOwn(approaches,saved.comparisonView) ? saved.comparisonView : 'overview',
      comparisonSplit: Object.hasOwn(splitNames,saved.comparisonSplit) ? saved.comparisonSplit : 'validation',
      labSplit: Object.hasOwn(splitNames,saved.labSplit) ? saved.labSplit : 'validation',
    };
  } catch { return defaultWorkspace; }
}

function App() {
  const [theme, setTheme] = useState(readTheme);
  const [workspace, setWorkspace] = useState(readWorkspace);
  const latestWorkspace = useRef(workspace);
  const [analysis, setAnalysis] = useState(null);
  const [jobError, setJobError] = useState('');
  const [photoStatistics, setPhotoStatistics] = useState(null);
  const [models, setModels] = useState([]);
  const [modelBusy, setModelBusy] = useState(false);
  const {jobId,datasetName,comparisonView,comparisonSplit,labSplit} = workspace;
  const current = analysis?.id===jobId ? analysis : null;
  const job = current?.job;
  const jobPending = Boolean(jobId && (!job || job.status==='running'));
  const dataset = job?.status==='completed' && job.result && job.rows_used
    ? {id:jobId, report:job.result, excelUrl:`/api/jobs/${encodeURIComponent(jobId)}/report.xlsx`}
    : null;
  const excelUrl = dataset?.excelUrl;
  const statistics = photoStatistics || current?.stats;
  const page = (workspace.page==='statistics' && !statistics) || (workspace.page==='lab' && !dataset)
    ? 'analysis' : workspace.page;

  const saveWorkspace = useCallback(patch=>{
    const next = {...latestWorkspace.current,...patch};
    latestWorkspace.current = next;
    try {
      if (next.jobId) localStorage.setItem(workspaceKey,JSON.stringify(next));
      else localStorage.removeItem(workspaceKey);
    } catch {}
    setWorkspace(next);
  },[]);

  async function refreshModels() {
    const data = await request('/api/model');
    setModels(data.models);
  }

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    try { localStorage.setItem('rgb-theme', theme); } catch {}
  }, [theme]);
  useEffect(() => { refreshModels().catch(() => {}); }, []);
  useEffect(() => {
    if (!jobId) return;
    const controller = new AbortController();
    const {signal} = controller;
    const inactive = ()=>signal.aborted || latestWorkspace.current.jobId!==jobId;
    const path = `/api/jobs/${encodeURIComponent(jobId)}`;
    let timer;
    async function poll() {
      try {
        const snapshot = await request(path,{signal});
        if (inactive()) return;
        setAnalysis(previous=>({id:jobId,job:snapshot,stats:previous?.id===jobId ? previous.stats : null}));
        if (snapshot.status==='running') {
          setJobError('');
          timer=setTimeout(poll,700);
          return;
        }
        const data = await request(`${path}/dataset`,{signal}).catch(error=>{
          if (error.status===404) return null;
          throw error;
        });
        if (inactive()) return;
        setAnalysis({id:jobId,job:snapshot,stats:data && {...data,label:datasetName,csv:`${path}/csv`}});
        setJobError('');
      } catch (error) {
        if (inactive()) return;
        if (error.status===404) {
          saveWorkspace(defaultWorkspace);
          setAnalysis(null);
          setJobError('Сохранённый анализ недоступен. Загрузите датасет заново.');
          return;
        }
        setJobError('Связь с анализом прервана. Повторяем запрос…');
        timer=setTimeout(poll,2000);
      }
    }
    poll();
    return ()=>{controller.abort();clearTimeout(timer);};
  },[jobId,datasetName,saveWorkspace]);

  useEffect(()=>{
    if (!excelUrl || attemptedDownloads.has(jobId)) return;
    attemptedDownloads.add(jobId);
    try {
      const key = `rgb-excel-requested:${jobId}`;
      if (localStorage.getItem(key)) return;
      localStorage.setItem(key,'1');
    } catch {}
    const link = document.createElement('a');
    link.href = excelUrl;
    link.download = '';
    document.body.append(link);
    link.click();
    link.remove();
  },[excelUrl,jobId]);

  function startJob(id,name) {
    saveWorkspace({...defaultWorkspace,jobId:id,datasetName:name});
    setPhotoStatistics(null);
    setJobError('');
  }

  function navigate(next) {
    saveWorkspace({page:next});
    window.scrollTo(0,0);
  }

  return <>
    <header className="topbar">
      <div className="shell topbar-inner">
        <button type="button" className="brand" onClick={() => navigate('analysis')}>
          <span className="brand-mark" aria-hidden="true"><i/><i/><i/></span>
          <span>RGB Avatar Analyzer</span>
        </button>
        <nav aria-label="Разделы приложения">
          {[['analysis','Анализ'],['statistics','Статистика'],['lab','Лаборатория']].map(([key,label]) =>
            <button type="button" key={key} aria-current={page===key ? 'page' : undefined}
              disabled={(key==='statistics' && !statistics) || (key==='lab' && !dataset?.id)}
              onClick={() => navigate(key)}>{label}</button>)}
        </nav>
        <button type="button" className="theme-btn" aria-label="Переключить тему" aria-pressed={theme==='dark'}
          onClick={() => setTheme(current => current==='dark' ? 'light' : 'dark')}>
          <span aria-hidden="true">{theme==='dark' ? '☾' : '☼'}</span> {theme==='dark' ? 'Тёмная' : 'Светлая'}
        </button>
      </div>
    </header>
    <main className="shell main">
      <div hidden={page!=='analysis'}>
        <Analysis {...{dataset,datasetName,job,jobPending,jobError,startJob,navigate,models,refreshModels,modelBusy,setModelBusy}}
          setStatistics={setPhotoStatistics} view={comparisonView} setView={view=>saveWorkspace({comparisonView:view})}
          selection={comparisonSplit} setSelection={value=>saveWorkspace({comparisonSplit:value})}/>
      </div>
      {page==='statistics' && statistics && <Statistics data={statistics}/>}
      {dataset && <div hidden={page!=='lab'}>
        <Laboratory key={dataset.id} {...{dataset,refreshModels,modelBusy,setModelBusy}} selection={labSplit}
          setSelection={value=>{
            if (latestWorkspace.current.jobId===dataset.id) saveWorkspace({labSplit:value});
          }}/>
      </div>}
    </main>
  </>;
}

createRoot(document.getElementById('root')).render(<App/>);
